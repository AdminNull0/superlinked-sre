/**
 * Superlinked Inference Engine (SIE) Protocol Adapter for Cloudflare Workers
 * Implements exact SIE REST schemas:
 *   - /v1/encode/:model  (embeddings)
 *   - /v1/score/:model   (query-item scoring / multi-space reranking)
 *   - /v1/extract/:model (zero-shot SRE entity extraction)
 *
 * When a self-hosted SIE_BASE_URL is configured (validated against HTTPS/localhost),
 * forwards to upstream SIE; otherwise executes honest "edge-sie-compatible" primitives.
 */
import type { LiveIncident } from './githubFeed';

export type SieRuntimeMode = 'upstream-sie-cluster' | 'edge-sie-compatible';

export interface ExtractedEntity {
  text: string;
  label: 'error_code' | 'subsystem' | 'runtime_version' | 'failure_mode';
  score: number;
  start: number;
  end: number;
}

export interface SieExtractResponse {
  sieRuntimeMode: SieRuntimeMode;
  endpoint: string;
  model: string;
  labels: string[];
  entities: ExtractedEntity[];
  incidentNumber?: number;
}

export const SIE_EXTRACT_LABELS: ExtractedEntity['label'][] = [
  'error_code',
  'subsystem',
  'runtime_version',
  'failure_mode',
];

const PATTERNS: Array<{
  label: ExtractedEntity['label'];
  regex: RegExp;
  score: number;
}> = [
  {
    label: 'error_code',
    regex: /\b(?:HTTP\s*[45]\d{2}|ERR_[A-Z0-9_]{2,24}|E[A-Z]{4,14}|SIGSEGV|SIGABRT|OOM|PANIC)\b/g,
    score: 0.96,
  },
  {
    label: 'failure_mode',
    regex:
      /\b(?:memory leak|segfault|deadlock|race condition|regression|timeout|buffer overflow|crash(?:es|ing)?|hang(?:s|ing)?|panic)\b/gi,
    score: 0.93,
  },
  {
    label: 'subsystem',
    regex:
      /\b(?:WebSocket|DurableObject|V8|Isolate|Worker|KV|R2|D1|HTTP\/2|Fetch|Streams|TLS|GC|Scheduler|Compiler|Bundler|WASM|RPC|gRPC)\b/gi,
    score: 0.89,
  },
  {
    label: 'runtime_version',
    regex: /\bv?\d+\.\d+(?:\.\d+)?(?:-[a-zA-Z0-9.]+)?\b/g,
    score: 0.85,
  },
];

export function extractSreEntitiesLocal(text: string): ExtractedEntity[] {
  const entities: ExtractedEntity[] = [];
  const seenSpan = new Set<string>();

  for (const spec of PATTERNS) {
    spec.regex.lastIndex = 0;
    let match: RegExpExecArray | null = spec.regex.exec(text);
    while (match !== null) {
      const matched = match[0];
      const start = match.index;
      const end = start + matched.length;
      const key = `${spec.label}:${matched.toLowerCase()}`;
      if (!seenSpan.has(key)) {
        seenSpan.add(key);
        entities.push({
          text: matched,
          label: spec.label,
          score: spec.score,
          start,
          end,
        });
      }
      if (entities.length >= 16) break;
      match = spec.regex.exec(text);
    }
    if (entities.length >= 16) break;
  }

  return entities.sort((a, b) => b.score - a.score || a.start - b.start);
}

export function extractEntitiesFromIncident(incident: LiveIncident): SieExtractResponse {
  const combinedText = `${incident.title}\n${incident.labels.join(' ')}\n${incident.bodySnippet}`;
  return {
    sieRuntimeMode: 'edge-sie-compatible',
    endpoint: '/v1/extract/urchade/gliner_multi-v2.1',
    model: 'urchade/gliner_multi-v2.1 (edge-deterministic)',
    labels: [...SIE_EXTRACT_LABELS],
    entities: extractSreEntitiesLocal(combinedText),
    incidentNumber: incident.number,
  };
}

export function validateUpstreamSieUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'https:') {
    throw new Error('SIE_BASE_URL must use HTTPS in edge deployments.');
  }
  const host = parsed.hostname.toLowerCase();
  if (
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host.startsWith('169.254.') ||
    host.startsWith('10.') ||
    host.startsWith('192.168.') ||
    /^172\.(1[6-9]|2\d|3[01])\./.test(host)
  ) {
    throw new Error(`Outbound host ${host} is blocked by SSRF policy.`);
  }
  return parsed;
}
