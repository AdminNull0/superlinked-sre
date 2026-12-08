import { z } from 'zod';
import {
  CURATED_REPOS,
  fetchLiveGitHubIncidents,
  validateRepoSlug,
  type GitHubFeedResult,
} from '../src/core/githubFeed';
import {
  RECENCY_HALF_LIFE_HOURS,
  TEXT_VECTOR_DIM,
  rankIncidentsMultiSpace,
} from '../src/core/superlinkedEngine';
import {
  SIE_EXTRACT_LABELS,
  extractEntitiesFromIncident,
  extractSreEntitiesLocal,
  validateUpstreamSieUrl,
} from '../src/core/sieAdapter';

export interface Env {
  ASSETS: Fetcher;
  NULL_AI_GATEWAY: Fetcher;
  GATEWAY_TOKEN?: string;
  GITHUB_TOKEN?: string;
  PUBLIC_APP_URL?: string;
  SIE_BASE_URL?: string;
}

const REPO_REGEX = /^[a-zA-Z0-9_.-]{1,64}\/[a-zA-Z0-9_.-]{1,100}$/;

const SieExtractSchema = z
  .object({
    repo: z.string().trim().regex(REPO_REGEX).optional(),
    issueNumber: z.number().int().positive().optional(),
    text: z.string().trim().min(3).max(4000).optional(),
  })
  .strict()
  .refine((d) => Boolean(d.repo) || Boolean(d.text), {
    message: 'Provide either repo (+ optional issueNumber) or text for SIE entity extraction.',
  });

const MultiSpaceSearchSchema = z
  .object({
    query: z.string().trim().min(1).max(240),
    repo: z.string().trim().regex(REPO_REGEX),
    textWeight: z.number().finite().min(0).max(5),
    recencyWeight: z.number().finite().min(0).max(5),
    severityWeight: z.number().finite().min(0).max(5),
    limit: z.number().int().min(1).max(35).optional(),
  })
  .strict();

const AiSreTriageSchema = z
  .object({
    query: z.string().trim().min(1).max(240),
    repo: z.string().trim().regex(REPO_REGEX),
    textWeight: z.number().finite().min(0).max(5),
    recencyWeight: z.number().finite().min(0).max(5),
    severityWeight: z.number().finite().min(0).max(5),
    focusIssueNumber: z.number().int().positive().optional(),
  })
  .strict();

const ALLOWED_ORIGINS = new Set([
  'https://supersre.admin-null0.workers.dev',
  'http://localhost:5173',
  'http://127.0.0.1:5173',
  'http://127.0.0.1:8787',
]);

// Sliding-window edge rate limit (per isolate)
const RATE_BUCKET = new Map<string, number[]>();
function isRateLimited(ip: string, limit = 60, windowMs = 60_000): boolean {
  const now = Date.now();
  const prev = RATE_BUCKET.get(ip) ?? [];
  const fresh = prev.filter((ts) => now - ts < windowMs);
  if (fresh.length >= limit) {
    RATE_BUCKET.set(ip, fresh);
    return true;
  }
  fresh.push(now);
  RATE_BUCKET.set(ip, fresh);
  return false;
}

// Short 120s isolate + edge cache to avoid exhausting GitHub API quota on slider updates
const FEED_CACHE = new Map<string, { expiresAt: number; data: GitHubFeedResult }>();
const FEED_TTL_MS = 120_000;

async function getLiveFeed(
  rawRepo: string,
  env: Env,
  forceRefresh = false,
): Promise<GitHubFeedResult> {
  const repo = validateRepoSlug(rawRepo);
  const now = Date.now();
  const hit = FEED_CACHE.get(repo);
  if (!forceRefresh && hit && hit.expiresAt > now) {
    return {
      ...hit.data,
      trace: {
        ...hit.data.trace,
        cached: true,
      },
    };
  }

  const edgeCache = (caches as unknown as { default?: Cache }).default;
  const cacheKey = new Request(`https://api.github.com/repos/${repo}/issues?supersre_cache=v1`);
  if (!forceRefresh && edgeCache) {
    const edgeHit = await edgeCache.match(cacheKey);
    if (edgeHit) {
      const cachedPayload = (await edgeHit.json()) as GitHubFeedResult;
      const result: GitHubFeedResult = {
        ...cachedPayload,
        trace: { ...cachedPayload.trace, cached: true },
      };
      FEED_CACHE.set(repo, { expiresAt: now + FEED_TTL_MS, data: result });
      return result;
    }
  }

  const fresh = await fetchLiveGitHubIncidents(repo, 35, fetch, env.GITHUB_TOKEN);
  if (FEED_CACHE.size >= 12) {
    const oldestKey = FEED_CACHE.keys().next().value;
    if (oldestKey) FEED_CACHE.delete(oldestKey);
  }
  FEED_CACHE.set(repo, { expiresAt: now + FEED_TTL_MS, data: fresh });

  if (edgeCache) {
    const cacheResp = new Response(JSON.stringify(fresh), {
      headers: {
        'Content-Type': 'application/json',
        'Cache-Control': 'public, max-age=120',
      },
    });
    await edgeCache.put(cacheKey, cacheResp);
  }

  return fresh;
}

function buildSecurityHeaders(origin: string | null): Record<string, string> {
  const headers: Record<string, string> = {
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'DENY',
    'Referrer-Policy': 'strict-origin-when-cross-origin',
    'Permissions-Policy': 'camera=(), microphone=(), geolocation=()',
    'Content-Security-Policy':
      "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none';",
    Vary: 'Origin',
  };
  if (origin && ALLOWED_ORIGINS.has(origin)) {
    headers['Access-Control-Allow-Origin'] = origin;
    headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS';
    headers['Access-Control-Allow-Headers'] = 'Content-Type';
  }
  return headers;
}

function jsonResponse(
  body: unknown,
  status: number,
  secHeaders: Record<string, string>,
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      ...secHeaders,
    },
  });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const origin = request.headers.get('Origin');
    const secHeaders = buildSecurityHeaders(origin);

    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: secHeaders });
    }

    const clientIp = request.headers.get('CF-Connecting-IP') ?? 'local';
    if (url.pathname.startsWith('/api/') && isRateLimited(clientIp)) {
      return jsonResponse({ error: 'RATE_LIMITED', message: 'Too many requests' }, 429, secHeaders);
    }

    try {
      if (url.pathname === '/api/health' && request.method === 'GET') {
        const requestedRepo = url.searchParams.get('repo') ?? CURATED_REPOS[0];
        const feed = await getLiveFeed(requestedRepo, env);
        return jsonResponse(
          {
            status: 'ok',
            service: 'SuperSRE',
            track: 'Infer-a-thon with Superlinked · Track 2: Agentic Engineering',
            repo: feed.repo,
            indexedIncidentsCount: feed.incidents.length,
            vectorSpaces: [
              { name: 'TextSimilaritySpace', dimensions: TEXT_VECTOR_DIM, metric: 'cosine' },
              { name: 'RecencySpace', halfLifeHours: RECENCY_HALF_LIFE_HOURS, metric: 'exp_decay' },
              { name: 'NumberSpace', signal: 'severity_and_comment_log', range: [0, 1] },
            ],
            upstreamLatencyMs: feed.trace.latencyMs,
            rateLimitRemaining: feed.trace.rateLimitRemaining,
            cached: feed.trace.cached,
            sieRuntimeMode: env.SIE_BASE_URL ? 'upstream-sie-cluster' : 'edge-sie-compatible',
            siePrimitives: ['/v1/encode/:model', '/v1/score/:model', '/v1/extract/:model'],
            aiGatewayConfigured: Boolean(env.GATEWAY_TOKEN && env.GATEWAY_TOKEN.trim().length > 0),
          },
          200,
          secHeaders,
        );
      }

      if (url.pathname === '/api/sie/extract' && request.method === 'POST') {
        const rawBody = await request.json().catch(() => null);
        const parsed = SieExtractSchema.safeParse(rawBody);
        if (!parsed.success) {
          return jsonResponse(
            {
              error: 'INVALID_PAYLOAD',
              message: 'Invalid SIE extraction request payload',
              issues: parsed.error.issues,
            },
            400,
            secHeaders,
          );
        }

        let targetText = parsed.data.text ?? '';
        let incidentNumber = parsed.data.issueNumber;
        if (!targetText && parsed.data.repo) {
          const feed = await getLiveFeed(parsed.data.repo, env);
          const match = parsed.data.issueNumber
            ? feed.incidents.find((i) => i.number === parsed.data.issueNumber)
            : feed.incidents[0];
          if (!match) {
            return jsonResponse(
              { error: 'ISSUE_NOT_FOUND', message: `No matching live issue in ${parsed.data.repo}` },
              404,
              secHeaders,
            );
          }
          incidentNumber = match.number;
          if (!env.SIE_BASE_URL) {
            return jsonResponse(extractEntitiesFromIncident(match), 200, secHeaders);
          }
          targetText = `${match.title}\n${match.labels.join(' ')}\n${match.bodySnippet}`;
        }

        if (env.SIE_BASE_URL) {
          const base = validateUpstreamSieUrl(env.SIE_BASE_URL);
          const upstreamRes = await fetch(
            new URL('/v1/extract/urchade/gliner_multi-v2.1', base).toString(),
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ text: targetText, labels: SIE_EXTRACT_LABELS }),
            },
          );
          if (!upstreamRes.ok) {
            return jsonResponse(
              { error: 'SIE_UPSTREAM_ERROR', message: `SIE cluster returned ${upstreamRes.status}` },
              502,
              secHeaders,
            );
          }
          const sieJson = (await upstreamRes.json()) as { entities?: unknown[] };
          return jsonResponse(
            {
              sieRuntimeMode: 'upstream-sie-cluster',
              endpoint: '/v1/extract/urchade/gliner_multi-v2.1',
              model: 'urchade/gliner_multi-v2.1',
              labels: SIE_EXTRACT_LABELS,
              entities: sieJson.entities ?? [],
              incidentNumber,
            },
            200,
            secHeaders,
          );
        }

        return jsonResponse(
          {
            sieRuntimeMode: 'edge-sie-compatible',
            endpoint: '/v1/extract/urchade/gliner_multi-v2.1',
            model: 'urchade/gliner_multi-v2.1 (edge-deterministic)',
            labels: SIE_EXTRACT_LABELS,
            entities: extractSreEntitiesLocal(targetText),
            incidentNumber,
          },
          200,
          secHeaders,
        );
      }

      if (url.pathname === '/api/incidents' && request.method === 'GET') {
        const requestedRepo = url.searchParams.get('repo') ?? CURATED_REPOS[0];
        const defaultQuery = url.searchParams.get('q') ?? 'memory leak crash regression';
        const forceRefresh = url.searchParams.get('refresh') === '1';
        const feed = await getLiveFeed(requestedRepo, env, forceRefresh);
        const search = rankIncidentsMultiSpace(
          feed.incidents,
          defaultQuery,
          { textWeight: 0.55, recencyWeight: 0.25, severityWeight: 0.2 },
          35,
        );
        return jsonResponse(
          {
            repo: feed.repo,
            curatedRepos: CURATED_REPOS,
            totalCount: feed.incidents.length,
            trace: feed.trace,
            search,
          },
          200,
          secHeaders,
        );
      }

      if (url.pathname === '/api/search/multi-space' && request.method === 'POST') {
        const rawBody = await request.json().catch(() => null);
        const parsed = MultiSpaceSearchSchema.safeParse(rawBody);
        if (!parsed.success) {
          return jsonResponse(
            {
              error: 'INVALID_PAYLOAD',
              message: 'Invalid multi-space search request payload',
              issues: parsed.error.issues,
            },
            400,
            secHeaders,
          );
        }

        const feed = await getLiveFeed(parsed.data.repo, env);
        const search = rankIncidentsMultiSpace(
          feed.incidents,
          parsed.data.query,
          {
            textWeight: parsed.data.textWeight,
            recencyWeight: parsed.data.recencyWeight,
            severityWeight: parsed.data.severityWeight,
          },
          parsed.data.limit ?? 20,
        );

        return jsonResponse(
          {
            repo: feed.repo,
            trace: feed.trace,
            search,
          },
          200,
          secHeaders,
        );
      }

      if (url.pathname === '/api/ai/sre-triage' && request.method === 'POST') {
        if (!env.GATEWAY_TOKEN || !env.GATEWAY_TOKEN.trim()) {
          return jsonResponse(
            {
              error: 'AI_UNAVAILABLE',
              message: 'GATEWAY_TOKEN is not configured on Worker; AI triage failed closed.',
            },
            503,
            secHeaders,
          );
        }

        const rawBody = await request.json().catch(() => null);
        const parsed = AiSreTriageSchema.safeParse(rawBody);
        if (!parsed.success) {
          return jsonResponse(
            {
              error: 'INVALID_PAYLOAD',
              message: 'Invalid AI SRE triage request payload',
              issues: parsed.error.issues,
            },
            400,
            secHeaders,
          );
        }

        const feed = await getLiveFeed(parsed.data.repo, env);
        const search = rankIncidentsMultiSpace(
          feed.incidents,
          parsed.data.query,
          {
            textWeight: parsed.data.textWeight,
            recencyWeight: parsed.data.recencyWeight,
            severityWeight: parsed.data.severityWeight,
          },
          20,
        );

        let topMatches = search.ranked.slice(0, 4);
        if (parsed.data.focusIssueNumber) {
          const focused = search.ranked.find((r) => r.incident.number === parsed.data.focusIssueNumber);
          if (focused) {
            topMatches = [
              focused,
              ...search.ranked.filter((r) => r.incident.number !== focused.incident.number).slice(0, 3),
            ];
          }
        }

        if (topMatches.length === 0) {
          return jsonResponse(
            { error: 'NO_INCIDENTS', message: `No open issues returned for ${feed.repo}` },
            404,
            secHeaders,
          );
        }

        const evidenceLines = topMatches.map((m, idx) => {
          const inc = m.incident;
          return `${idx + 1}. #${inc.number} [${inc.severity}] Composite=${m.compositeScore} (Text=${m.textContrib}, Recency=${m.recencyContrib}, Severity=${m.severityContrib}) | Comments=${inc.comments} | Title: ${inc.title} | Snippet: ${inc.bodySnippet.slice(0, 160)}`;
        });

        const prompt = [
          `Repository: ${feed.repo}`,
          `SRE Query: "${parsed.data.query}"`,
          `Active Superlinked Space Weights: Text=${search.weights.text}, Recency=${search.weights.recency}, Severity=${search.weights.severity}`,
          parsed.data.focusIssueNumber ? `Focus Issue: #${parsed.data.focusIssueNumber}` : '',
          `Top Superlinked Multi-Space Retrieved Incidents:`,
          ...evidenceLines,
          `Write a concise Agentic Engineering Root-Cause & Patch Plan in plain text only (NO LaTeX, NO dollar math delimiters, NO markdown tables).`,
          `Include exactly 3 short labeled paragraphs: ROOT CAUSE HYPOTHESIS, VERIFICATION CHECKLIST, and TARGETED PATCH STRATEGY. Cite exact #issue numbers. Keep under 140 words.`,
        ]
          .filter(Boolean)
          .join('\n');

        const gwReq = new Request('https://null-ai-gateway.internal/v1/chat/completions', {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${env.GATEWAY_TOKEN.trim()}`,
            'Content-Type': 'application/json',
            'x-null-route': 'code',
            'x-null-fallback': 'true',
          },
          body: JSON.stringify({
            model: 'code',
            messages: [
              {
                role: 'system',
                content:
                  'You are SuperSRE, a principal reliability and systems engineering agent. Respond strictly in clean plain text without LaTeX or markdown code fences.',
              },
              { role: 'user', content: prompt },
            ],
            temperature: 0.2,
            max_tokens: 280,
          }),
        });

        const gwRes = await env.NULL_AI_GATEWAY.fetch(gwReq);
        if (!gwRes.ok) {
          return jsonResponse(
            {
              error: 'AI_GATEWAY_ERROR',
              message: `Null AI Gateway returned status ${gwRes.status}`,
            },
            502,
            secHeaders,
          );
        }

        const gwJson = (await gwRes.json()) as {
          model?: string;
          choices?: Array<{ message?: { content?: string } }>;
          _null_gateway?: { route?: string; provider?: string; model?: string };
        };
        const rawText = gwJson.choices?.[0]?.message?.content?.trim();
        if (!rawText) {
          return jsonResponse(
            { error: 'AI_EMPTY_RESPONSE', message: 'Null AI Gateway returned empty content' },
            502,
            secHeaders,
          );
        }

        // Strip any accidental LaTeX or markdown heading noise for clean plain-text rendering
        const triagePlan = rawText.replace(/\$\$/g, '').replace(/\$/g, '');

        return jsonResponse(
          {
            repo: feed.repo,
            query: parsed.data.query,
            model: gwJson._null_gateway?.model ?? gwJson.model ?? 'null-ai-gateway/code',
            provider: gwJson._null_gateway?.provider ?? 'null-ai-gateway',
            route: gwJson._null_gateway?.route ?? 'code',
            weights: search.weights,
            topIncidents: topMatches.map((m) => ({
              number: m.incident.number,
              title: m.incident.title,
              severity: m.incident.severity,
              compositeScore: m.compositeScore,
              htmlUrl: m.incident.htmlUrl,
            })),
            triagePlan,
          },
          200,
          secHeaders,
        );
      }

      if (url.pathname.startsWith('/api/')) {
        return jsonResponse({ error: 'NOT_FOUND', message: 'Unknown API endpoint' }, 404, secHeaders);
      }

      // Serve built SPA static assets with security headers attached
      const assetRes = await env.ASSETS.fetch(request);
      const nextHeaders = new Headers(assetRes.headers);
      for (const [k, v] of Object.entries(secHeaders)) {
        nextHeaders.set(k, v);
      }
      return new Response(assetRes.body, {
        status: assetRes.status,
        statusText: assetRes.statusText,
        headers: nextHeaders,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Upstream GitHub feed unavailable';
      const isBadInput = msg.startsWith('Invalid GitHub') || msg.startsWith('Outbound host');
      const safeDetail = msg.startsWith('GitHub upstream returned') ? msg : 'Unable to fetch live GitHub issue corpus';
      return jsonResponse(
        {
          error: isBadInput ? 'BAD_REQUEST' : 'UPSTREAM_ERROR',
          message: isBadInput ? msg : safeDetail,
        },
        isBadInput ? 400 : 502,
        secHeaders,
      );
    }
  },
};
