export type IncidentSeverity = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW';

export interface LiveIncident {
  id: number;
  number: number;
  repo: string;
  title: string;
  bodySnippet: string;
  labels: string[];
  comments: number;
  reactionsCount: number;
  createdAt: string;
  updatedAt: string;
  ageHours: number;
  severity: IncidentSeverity;
  htmlUrl: string;
  authorLogin: string;
}

export interface GitHubFeedTrace {
  host: string;
  url: string;
  status: number;
  latencyMs: number;
  rateLimitRemaining: number | null;
  fetchedAt: string;
  cached: boolean;
}

export interface GitHubFeedResult {
  repo: string;
  incidents: LiveIncident[];
  trace: GitHubFeedTrace;
}

export const CURATED_REPOS = [
  'cloudflare/workerd',
  'facebook/react',
  'solana-labs/solana',
] as const;

const ALLOWED_GITHUB_HOSTS = new Set(['api.github.com']);
const REPO_PATTERN = /^[a-zA-Z0-9_.-]{1,64}\/[a-zA-Z0-9_.-]{1,100}$/;

export function validateRepoSlug(rawRepo: string): string {
  const trimmed = rawRepo.trim();
  if (!REPO_PATTERN.test(trimmed)) {
    throw new Error('Invalid GitHub repository slug. Expected <owner>/<repo>.');
  }
  const [owner, name] = trimmed.split('/');
  if (!owner || !name || owner === '.' || owner === '..' || name === '.' || name === '..') {
    throw new Error('Invalid GitHub repository path segment.');
  }
  return `${owner}/${name}`;
}

export function assertSafeGitHubUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'https:') {
    throw new Error(`Disallowed outbound protocol: ${parsed.protocol}`);
  }
  if (!ALLOWED_GITHUB_HOSTS.has(parsed.hostname)) {
    throw new Error(`Outbound host blocked by strict allowlist: ${parsed.hostname}`);
  }
  return parsed;
}

export function inferIncidentSeverity(
  title: string,
  labels: string[],
  bodySnippet: string,
  comments: number,
  reactionsCount: number,
): IncidentSeverity {
  const text = `${title} ${labels.join(' ')} ${bodySnippet}`.toLowerCase();

  const criticalMarkers = [
    'crash',
    'panic',
    'segfault',
    'oom',
    'out of memory',
    'security',
    'vulnerability',
    'cve-',
    'data loss',
    'corruption',
    'p0',
    'blocker',
    'fatal',
    'abort',
  ];
  if (criticalMarkers.some((m) => text.includes(m)) || (comments >= 25 && reactionsCount >= 15)) {
    return 'CRITICAL';
  }

  const highMarkers = [
    'regression',
    'memory leak',
    'deadlock',
    'race condition',
    'timeout',
    'hang',
    'freeze',
    '500',
    '502',
    '503',
    'p1',
    'bug',
    'error',
    'exception',
    'fail',
    'broken',
  ];
  if (highMarkers.some((m) => text.includes(m)) || comments >= 10 || reactionsCount >= 8) {
    return 'HIGH';
  }

  const mediumMarkers = ['slow', 'latency', 'flaky', 'degraded', 'warn', 'p2', 'mismatch'];
  if (mediumMarkers.some((m) => text.includes(m)) || comments >= 3) {
    return 'MEDIUM';
  }

  return 'LOW';
}

interface RawGitHubIssue {
  id: number;
  number: number;
  title?: string;
  body?: string | null;
  comments?: number;
  created_at?: string;
  updated_at?: string;
  html_url?: string;
  user?: { login?: string } | null;
  labels?: Array<{ name?: string } | string>;
  reactions?: { total_count?: number };
  pull_request?: unknown;
}

function cleanSnippet(rawBody: string | null | undefined): string {
  if (!rawBody) return 'No additional diagnostic trace provided in issue body.';
  const compact = rawBody
    .replace(/```[\s\S]*?```/g, ' [code-block] ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!compact) return 'No additional diagnostic trace provided in issue body.';
  return compact.length > 320 ? `${compact.slice(0, 317)}...` : compact;
}

export async function fetchLiveGitHubIncidents(
  rawRepo: string,
  perPage = 35,
  fetchImpl: typeof fetch = fetch,
  githubToken?: string,
): Promise<GitHubFeedResult> {
  const repo = validateRepoSlug(rawRepo);
  const clampedLimit = Math.min(50, Math.max(10, Math.floor(perPage)));
  const targetUrl = assertSafeGitHubUrl(
    `https://api.github.com/repos/${repo}/issues?state=open&per_page=${clampedLimit}&sort=updated`,
  );

  const startedAt = Date.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 9_000);
  const reqHeaders: Record<string, string> = {
    Accept: 'application/vnd.github+json',
    'User-Agent': 'SuperSRE/1.0 (+https://supersre.admin-null0.workers.dev)',
    'X-GitHub-Api-Version': '2022-11-28',
  };
  if (githubToken && githubToken.trim().length > 0) {
    reqHeaders.Authorization = `Bearer ${githubToken.trim()}`;
  }
  let response: Response;
  try {
    response = await fetchImpl(targetUrl.toString(), {
      method: 'GET',
      headers: reqHeaders,
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
  }
  const latencyMs = Math.max(1, Date.now() - startedAt);
  const remainingHeader = response.headers.get('x-ratelimit-remaining');
  const rateLimitRemaining = remainingHeader !== null ? Number(remainingHeader) : null;

  if (!response.ok) {
    throw new Error(`GitHub upstream returned HTTP ${response.status} for ${repo}`);
  }

  const rawItems = (await response.json()) as RawGitHubIssue[];
  if (!Array.isArray(rawItems)) {
    throw new Error('Unexpected payload shape from GitHub issues API');
  }

  const nowMs = Date.now();
  const incidents: LiveIncident[] = [];

  for (const item of rawItems) {
    if (item.pull_request) continue;
    const title = (item.title ?? '').trim();
    if (!title) continue;

    const labels = (item.labels ?? [])
      .map((lbl) => (typeof lbl === 'string' ? lbl : lbl.name ?? ''))
      .map((s) => s.trim())
      .filter(Boolean);

    const bodySnippet = cleanSnippet(item.body);
    const comments = Math.max(0, Number(item.comments ?? 0));
    const reactionsCount = Math.max(0, Number(item.reactions?.total_count ?? 0));
    const createdAt = item.created_at ?? new Date(nowMs).toISOString();
    const updatedAt = item.updated_at ?? createdAt;
    const updatedMs = Date.parse(updatedAt);
    const ageHours = Number.isFinite(updatedMs)
      ? Math.max(0, Number(((nowMs - updatedMs) / 3_600_000).toFixed(2)))
      : 0;

    incidents.push({
      id: item.id,
      number: item.number,
      repo,
      title,
      bodySnippet,
      labels,
      comments,
      reactionsCount,
      createdAt,
      updatedAt,
      ageHours,
      severity: inferIncidentSeverity(title, labels, bodySnippet, comments, reactionsCount),
      htmlUrl: item.html_url ?? `https://github.com/${repo}/issues/${item.number}`,
      authorLogin: item.user?.login ?? 'unknown',
    });
  }

  return {
    repo,
    incidents,
    trace: {
      host: targetUrl.hostname,
      url: targetUrl.toString(),
      status: response.status,
      latencyMs,
      rateLimitRemaining: Number.isFinite(rateLimitRemaining) ? rateLimitRemaining : null,
      fetchedAt: new Date().toISOString(),
      cached: false,
    },
  };
}
