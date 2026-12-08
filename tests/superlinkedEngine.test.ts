import { describe, expect, it } from 'vitest';
import {
  assertSafeGitHubUrl,
  fetchLiveGitHubIncidents,
  validateRepoSlug,
  type LiveIncident,
} from '../src/core/githubFeed';
import {
  RECENCY_HALF_LIFE_HOURS,
  TEXT_VECTOR_DIM,
  computeRecencySpaceScore,
  computeSeveritySpaceScore,
  embedTextSpace,
  rankIncidentsMultiSpace,
} from '../src/core/superlinkedEngine';

const SAMPLE_INCIDENTS: LiveIncident[] = [
  {
    id: 101,
    number: 4001,
    repo: 'cloudflare/workerd',
    title: 'Memory leak in isolate heap during WebSocket reconnect',
    bodySnippet: 'Observed continuous RSS growth and OOM crash under reconnect storm.',
    labels: ['bug', 'memory'],
    comments: 14,
    reactionsCount: 9,
    createdAt: '2026-12-01T00:00:00Z',
    updatedAt: '2026-12-06T00:00:00Z',
    ageHours: 48,
    severity: 'CRITICAL',
    htmlUrl: 'https://github.com/cloudflare/workerd/issues/4001',
    authorLogin: 'eng1',
  },
  {
    id: 102,
    number: 4002,
    repo: 'cloudflare/workerd',
    title: 'Improve TypeScript types for KV namespace',
    bodySnippet: 'Minor typings enhancement for optional expirationTtl field.',
    labels: ['enhancement'],
    comments: 1,
    reactionsCount: 0,
    createdAt: '2026-11-01T00:00:00Z',
    updatedAt: '2026-11-10T00:00:00Z',
    ageHours: 650,
    severity: 'LOW',
    htmlUrl: 'https://github.com/cloudflare/workerd/issues/4002',
    authorLogin: 'eng2',
  },
  {
    id: 103,
    number: 4003,
    repo: 'cloudflare/workerd',
    title: 'Docs typo in wrangler configuration guide',
    bodySnippet: 'Small spelling correction in docs.',
    labels: ['docs'],
    comments: 2,
    reactionsCount: 1,
    createdAt: '2026-12-07T18:00:00Z',
    updatedAt: '2026-12-07T23:00:00Z',
    ageHours: 2,
    severity: 'LOW',
    htmlUrl: 'https://github.com/cloudflare/workerd/issues/4003',
    authorLogin: 'eng3',
  },
];

describe('Superlinked Multi-Space Vector Engine', () => {
  it('embeds engineering text into a 256-dim L2-normalized vector', () => {
    const res = embedTextSpace([{ text: 'memory leak isolate crash oom', boost: 1.5 }]);
    expect(res.vector.length).toBe(TEXT_VECTOR_DIM);
    expect(res.nonZeroBins).toBeGreaterThan(5);
    let normSq = 0;
    for (const v of res.vector) normSq += v * v;
    expect(Math.sqrt(normSq)).toBeCloseTo(1.0, 5);
  });

  it('computes exponential recency decay accurately at half-life', () => {
    expect(computeRecencySpaceScore(0)).toBeCloseTo(1.0, 5);
    expect(computeRecencySpaceScore(RECENCY_HALF_LIFE_HOURS)).toBeCloseTo(0.5, 4);
    expect(computeRecencySpaceScore(RECENCY_HALF_LIFE_HOURS * 2)).toBeCloseTo(0.25, 4);
  });

  it('computes severity space monotonically with severity and comments', () => {
    const low = computeSeveritySpaceScore('LOW', 0, 0);
    const crit = computeSeveritySpaceScore('CRITICAL', 20, 10);
    expect(crit).toBeGreaterThan(low);
    expect(crit).toBeLessThanOrEqual(1);
    expect(low).toBeGreaterThanOrEqual(0);
  });

  it('decomposes compositeScore accurately and re-ranks on query-time weight shifts', () => {
    const textFocused = rankIncidentsMultiSpace(
      SAMPLE_INCIDENTS,
      'memory leak isolate crash',
      { textWeight: 0.9, recencyWeight: 0.05, severityWeight: 0.05 },
      10,
    );
    expect(textFocused.ranked[0]?.incident.number).toBe(4001);

    const top = textFocused.ranked[0]!;
    const sum = Number((top.textContrib + top.recencyContrib + top.severityContrib).toFixed(2));
    expect(Math.abs(top.compositeScore - sum)).toBeLessThanOrEqual(0.05);

    const recencyFocused = rankIncidentsMultiSpace(
      SAMPLE_INCIDENTS,
      'docs typo',
      { textWeight: 0.1, recencyWeight: 0.9, severityWeight: 0.0 },
      10,
    );
    expect(recencyFocused.ranked[0]?.incident.number).toBe(4003);
  });

  it('enforces strict GitHub host allowlist and repo slug validation', () => {
    expect(validateRepoSlug('cloudflare/workerd')).toBe('cloudflare/workerd');
    expect(() => validateRepoSlug('../secret/repo')).toThrow();
    expect(() => validateRepoSlug('invalid')).toThrow();
    expect(() => assertSafeGitHubUrl('http://api.github.com/repos/a/b')).toThrow();
    expect(() => assertSafeGitHubUrl('https://10.0.0.1/latest/meta-data')).toThrow();
    expect(assertSafeGitHubUrl('https://api.github.com/repos/cloudflare/workerd/issues').hostname).toBe(
      'api.github.com',
    );
  });

  it(
    'fetches live open GitHub issues from api.github.com without PRs',
    async () => {
      const feed = await fetchLiveGitHubIncidents('cloudflare/workerd', 10);
      expect(feed.repo).toBe('cloudflare/workerd');
      expect(feed.trace.status).toBe(200);
      expect(feed.incidents.length).toBeGreaterThan(0);
      expect(feed.incidents[0]?.htmlUrl.startsWith('https://github.com/cloudflare/workerd/issues/')).toBe(
        true,
      );
    },
    15_000,
  );
});
