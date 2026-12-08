import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Code2,
  Command,
  Copy,
  Database,
  ExternalLink,
  Layers,
  RefreshCw,
  Search,
  Sliders,
  Sparkles,
  Terminal,
} from 'lucide-react';
import type { GitHubFeedTrace } from '../core/githubFeed';
import type { MultiSpaceSearchResponse, RankedIncident } from '../core/superlinkedEngine';
import { CommandPalette, type CommandItem } from './components/CommandPalette';
import { ScoreDecompositionChart } from './components/ScoreDecompositionChart';

type ViewId = 'overview' | 'desk' | 'corpus' | 'schema';
type CorpusFilter = 'all' | 'high' | 'recent';

interface IncidentsApiResponse {
  repo: string;
  curatedRepos: string[];
  totalCount: number;
  trace: GitHubFeedTrace;
  search: MultiSpaceSearchResponse;
}

interface SearchApiResponse {
  repo: string;
  trace: GitHubFeedTrace;
  search: MultiSpaceSearchResponse;
}

interface AiTriageResponse {
  repo: string;
  query: string;
  model: string;
  provider: string;
  route: string;
  weights: { text: number; recency: number; severity: number };
  topIncidents: Array<{
    number: number;
    title: string;
    severity: string;
    compositeScore: number;
    htmlUrl: string;
  }>;
  triagePlan: string;
}

interface HealthApiResponse {
  status: string;
  service: string;
  repo: string;
  indexedIncidentsCount: number;
  upstreamLatencyMs: number;
  rateLimitRemaining: number | null;
  aiGatewayConfigured: boolean;
}

const SIE_PYTHON_CLIENT_CODE = `"""SuperSRE — Official Superlinked Inference Engine (SIE) Agent Client"""
from sie_sdk import SIEClient
from sie_sdk.types import Item

client = SIEClient("http://localhost:8080")

# 1. Encode incident telemetry into dense multi-vector representations
emb = client.encode("sentence-transformers/all-MiniLM-L6-v2", Item(text=issue_text))

# 2. Rerank candidate incidents via cross-encoder scoring
scores = client.score(
    model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    query=Item(text=sre_query),
    items=[Item(text=doc) for doc in candidate_docs],
)

# 3. Extract structured SRE entities (errors, subsystems, versions, failure modes)
entities = client.extract(
    model="urchade/gliner_multi-v2.1",
    item=Item(text=issue_text),
    labels=["error_code", "subsystem", "runtime_version", "failure_mode"],
)`;

const CURATED_REPOS = ['cloudflare/workerd', 'facebook/react', 'solana-labs/solana'];

const VIEW_LABELS: Record<ViewId, string> = {
  overview: 'Overview',
  desk: 'Multi-Space Query Desk',
  corpus: 'Live Issue Corpus',
  schema: 'SIE Protocol & Schema',
};

function severityBadgeClass(sev: string): string {
  switch (sev) {
    case 'CRITICAL':
      return 'badge badge-critical';
    case 'HIGH':
      return 'badge badge-high';
    case 'MEDIUM':
      return 'badge badge-medium';
    default:
      return 'badge badge-low';
  }
}

function formatAge(ageHours: number): string {
  if (ageHours < 1) return `${Math.max(1, Math.round(ageHours * 60))}m`;
  if (ageHours < 48) return `${Math.round(ageHours)}h`;
  return `${Math.round(ageHours / 24)}d`;
}

export function App() {
  const [activeView, setActiveView] = useState<ViewId>('overview');
  const [cmdOpen, setCmdOpen] = useState(false);

  const [repo, setRepo] = useState('cloudflare/workerd');
  const [customRepoInput, setCustomRepoInput] = useState('cloudflare/workerd');
  const [query, setQuery] = useState('memory leak crash regression');
  const [textWeight, setTextWeight] = useState(0.55);
  const [recencyWeight, setRecencyWeight] = useState(0.25);
  const [severityWeight, setSeverityWeight] = useState(0.2);

  const [loadingFeed, setLoadingFeed] = useState(true);
  const [searching, setSearching] = useState(false);
  const [aiLoading, setAiLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [trace, setTrace] = useState<GitHubFeedTrace | null>(null);
  const [searchResult, setSearchResult] = useState<MultiSpaceSearchResponse | null>(null);
  const [aiTriage, setAiTriage] = useState<AiTriageResponse | null>(null);
  const [healthData, setHealthData] = useState<HealthApiResponse | null>(null);
  const [sieExtract, setSieExtract] = useState<{
    sieRuntimeMode: string;
    endpoint: string;
    model: string;
    entities: Array<{ text: string; label: string; score: number }>;
    incidentNumber?: number;
  } | null>(null);
  const [extractingSie, setExtractingSie] = useState(false);

  const [corpusFilter, setCorpusFilter] = useState<CorpusFilter>('all');
  const [corpusSearch, setCorpusSearch] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [triageViewMode, setTriageViewMode] = useState<'operator' | 'agent'>('operator');

  const loadCorpus = useCallback(
    async (targetRepo: string, forceRefresh = false) => {
      setLoadingFeed(true);
      setErrorMsg(null);
      try {
        const params = new URLSearchParams({
          repo: targetRepo,
          q: query,
          ...(forceRefresh ? { refresh: '1' } : {}),
        });
        const res = await fetch(`/api/incidents?${params.toString()}`);
        const json = (await res.json()) as IncidentsApiResponse & { message?: string };
        if (!res.ok) {
          throw new Error(json.message ?? `HTTP ${res.status}`);
        }
        setRepo(json.repo);
        setCustomRepoInput(json.repo);
        setTrace(json.trace);
        setSearchResult(json.search);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Unable to fetch live GitHub incidents');
      } finally {
        setLoadingFeed(false);
      }
    },
    [query],
  );

  const runMultiSpaceSearch = useCallback(
    async (
      nextRepo: string,
      nextQuery: string,
      wText: number,
      wRecency: number,
      wSeverity: number,
    ) => {
      setSearching(true);
      setErrorMsg(null);
      try {
        const res = await fetch('/api/search/multi-space', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            repo: nextRepo,
            query: nextQuery.trim() || 'crash',
            textWeight: wText,
            recencyWeight: wRecency,
            severityWeight: wSeverity,
            limit: 30,
          }),
        });
        const json = (await res.json()) as SearchApiResponse & { message?: string };
        if (!res.ok) {
          throw new Error(json.message ?? `HTTP ${res.status}`);
        }
        setRepo(json.repo);
        setTrace(json.trace);
        setSearchResult(json.search);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Multi-space query failed');
      } finally {
        setSearching(false);
      }
    },
    [],
  );

  const runAiScreen = useCallback(
    async (focusIssueNumber?: number) => {
      setAiLoading(true);
      setErrorMsg(null);
      try {
        const res = await fetch('/api/ai/sre-triage', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            repo,
            query: query.trim() || 'crash regression',
            textWeight,
            recencyWeight,
            severityWeight,
            ...(focusIssueNumber ? { focusIssueNumber } : {}),
          }),
        });
        const json = (await res.json()) as AiTriageResponse & { message?: string };
        if (!res.ok) {
          throw new Error(json.message ?? `AI Triage returned HTTP ${res.status}`);
        }
        setAiTriage(json);
        if (focusIssueNumber) {
          setActiveView('overview');
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'AI SRE triage failed');
      } finally {
        setAiLoading(false);
      }
    },
    [repo, query, textWeight, recencyWeight, severityWeight],
  );

  const runHealthProbe = useCallback(async () => {
    try {
      const res = await fetch(`/api/health?repo=${encodeURIComponent(repo)}`);
      const json = (await res.json()) as HealthApiResponse;
      if (res.ok) setHealthData(json);
    } catch {
      // ignore passive probe errors
    }
  }, [repo]);

  const runSieExtract = useCallback(
    async (targetIssue?: number) => {
      setExtractingSie(true);
      try {
        const res = await fetch('/api/sie/extract', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            repo,
            ...(targetIssue ? { issueNumber: targetIssue } : {}),
          }),
        });
        const json = (await res.json()) as {
          sieRuntimeMode: string;
          endpoint: string;
          model: string;
          entities: Array<{ text: string; label: string; score: number }>;
          incidentNumber?: number;
        };
        if (res.ok) setSieExtract(json);
      } catch {
        // ignore extract probe errors
      } finally {
        setExtractingSie(false);
      }
    },
    [repo],
  );

  useEffect(() => {
    void loadCorpus('cloudflare/workerd');
  }, [loadCorpus]);

  useEffect(() => {
    void runHealthProbe();
  }, [runHealthProbe]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const rankedItems: RankedIncident[] = searchResult?.ranked ?? [];
  const topMatch = rankedItems[0];

  const filteredCorpus = useMemo(() => {
    return rankedItems.filter((item) => {
      const inc = item.incident;
      if (corpusFilter === 'high' && inc.severity !== 'CRITICAL' && inc.severity !== 'HIGH') {
        return false;
      }
      if (corpusFilter === 'recent' && inc.ageHours > 168) {
        return false;
      }
      if (corpusSearch.trim()) {
        const needle = corpusSearch.trim().toLowerCase();
        const hay = `#${inc.number} ${inc.title} ${inc.labels.join(' ')} ${inc.bodySnippet}`.toLowerCase();
        return hay.includes(needle);
      }
      return true;
    });
  }, [rankedItems, corpusFilter, corpusSearch]);

  const commandItems: CommandItem[] = useMemo(
    () => [
      {
        id: 'nav-overview',
        label: 'Go to Overview Terminal',
        hint: 'View 1',
        onSelect: () => setActiveView('overview'),
      },
      {
        id: 'nav-desk',
        label: 'Open Multi-Space Query Desk',
        hint: 'View 2',
        onSelect: () => setActiveView('desk'),
      },
      {
        id: 'nav-corpus',
        label: 'Inspect Live Issue Corpus Table',
        hint: 'View 3',
        onSelect: () => setActiveView('corpus'),
      },
      {
        id: 'nav-schema',
        label: 'View SIE Protocol & Schema',
        hint: 'View 4',
        onSelect: () => setActiveView('schema'),
      },
      {
        id: 'act-ai',
        label: 'Run Null AI SRE Triage Screen',
        hint: 'POST /api/ai/sre-triage',
        onSelect: () => {
          setActiveView('overview');
          void runAiScreen();
        },
      },
      ...CURATED_REPOS.map((r) => ({
        id: `repo-${r}`,
        label: `Switch GitHub Corpus to ${r}`,
        hint: 'Live Feed',
        onSelect: () => {
          setCustomRepoInput(r);
          void runMultiSpaceSearch(r, query, textWeight, recencyWeight, severityWeight);
        },
      })),
    ],
    [query, textWeight, recencyWeight, severityWeight, runAiScreen, runMultiSpaceSearch],
  );

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // clipboard denied in headless mode
    }
  };

  const activeWeights = searchResult?.weights ?? {
    text: textWeight,
    recency: recencyWeight,
    severity: severityWeight,
  };

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Primary Workspace Navigation">
        <div className="brand-lockup">
          <img src="/logo.svg" alt="SuperSRE emblem" className="brand-logo" />
          <div>
            <p className="brand-title">SuperSRE</p>
            <p className="brand-subtitle">Agentic Multi-Space</p>
          </div>
        </div>

        <nav className="nav-list">
          <button
            type="button"
            className="nav-item"
            aria-current={activeView === 'overview' ? 'page' : undefined}
            onClick={() => setActiveView('overview')}
          >
            <Activity size={16} aria-hidden="true" />
            <span>Overview</span>
          </button>
          <button
            type="button"
            className="nav-item"
            aria-current={activeView === 'desk' ? 'page' : undefined}
            onClick={() => setActiveView('desk')}
          >
            <Sliders size={16} aria-hidden="true" />
            <span>Multi-Space Query Desk</span>
          </button>
          <button
            type="button"
            className="nav-item"
            aria-current={activeView === 'corpus' ? 'page' : undefined}
            onClick={() => setActiveView('corpus')}
          >
            <Database size={16} aria-hidden="true" />
            <span>Live Issue Corpus</span>
          </button>
          <button
            type="button"
            className="nav-item"
            aria-current={activeView === 'schema' ? 'page' : undefined}
            onClick={() => setActiveView('schema')}
          >
            <Code2 size={16} aria-hidden="true" />
            <span>SIE Protocol &amp; Schema</span>
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="footer-row">
            <span>GitHub Edge Feed</span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px', color: 'var(--status-pass-fg)' }}>
              <span className="status-dot" />
              LIVE
            </span>
          </div>
          <div className="footer-row">
            <span>Vector Index</span>
            <span className="mono tabular-nums">3 Spaces · 256d</span>
          </div>
          <div className="footer-row">
            <span>AI Gateway</span>
            <span className="mono" style={{ color: healthData?.aiGatewayConfigured ? 'var(--accent-cyan)' : 'var(--text-muted)' }}>
              {healthData?.aiGatewayConfigured ? 'NULL_AI READY' : 'CHECKING'}
            </span>
          </div>
        </div>
      </aside>

      <div className="workspace-main">
        <header className="topbar">
          <div className="topbar-left">
            <span className="breadcrumb">
              SuperSRE / <strong>{VIEW_LABELS[activeView]}</strong>
            </span>
            <span className="repo-pill">{repo}</span>
          </div>

          <div className="topbar-actions">
            <button
              type="button"
              className="btn"
              onClick={() => setCmdOpen(true)}
              aria-label="Open command palette (Ctrl+K)"
            >
              <Command size={14} aria-hidden="true" />
              <span>Palette</span>
              <span className="kbd-chip">⌘K</span>
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => void loadCorpus(repo, true)}
              disabled={loadingFeed}
            >
              <RefreshCw size={14} aria-hidden="true" />
              <span>{loadingFeed ? 'Syncing…' : 'Refresh'}</span>
            </button>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void runAiScreen()}
              disabled={aiLoading || rankedItems.length === 0}
            >
              <Sparkles size={14} aria-hidden="true" />
              <span>{aiLoading ? 'Synthesizing…' : 'Run AI Screen'}</span>
            </button>
          </div>
        </header>

        <main className="content-wrap">
          {errorMsg && (
            <div className="error-banner" role="alert">
              <strong>Upstream / Engine Notice:</strong> {errorMsg}
            </div>
          )}

          {activeView === 'overview' && (
            <>
              <div className="editorial-lead">
                <p className="editorial-thesis">
                  Multi-space SIE retrieval re-ranks live production regressions{' '}
                  <span className="editorial-thesis-muted">
                    across semantic text, exponential recency, and severity velocity without re-indexing.
                  </span>
                </p>
                <span className="mono" style={{ fontSize: '0.7rem', color: 'var(--accent-cyan)' }}>
                  [SIE ARCHITECTURE · {repo.toUpperCase()}]
                </span>
              </div>

              <section className="kpi-strip" aria-label="Live SRE Telemetry KPIs">
                <div className="kpi-cell">
                  <span className="kpi-label">Indexed Live Incidents</span>
                  <span className="kpi-value tabular-nums">
                    {loadingFeed ? '—' : rankedItems.length}
                  </span>
                  <span className="kpi-sub">Open issues in {repo}</span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Active Vector Spaces</span>
                  <span className="kpi-value tabular-nums">3</span>
                  <span className="kpi-sub">Text · Recency · Severity</span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Top Match Composite</span>
                  <span className="kpi-value tabular-nums" style={{ color: 'var(--accent-amber)' }}>
                    {topMatch ? topMatch.compositeScore.toFixed(1) : '—'}
                  </span>
                  <span className="kpi-sub">
                    {topMatch ? `#${topMatch.incident.number} (${topMatch.incident.severity})` : 'Awaiting index'}
                  </span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Upstream Feed Latency</span>
                  <span className="kpi-value tabular-nums" style={{ color: 'var(--accent-cyan)' }}>
                    {trace ? `${trace.latencyMs} ms` : '—'}
                  </span>
                  <span className="kpi-sub">
                    {trace ? `HTTP ${trace.status} · ${trace.cached ? 'Edge Cached' : 'Direct API'}` : 'api.github.com'}
                  </span>
                </div>
              </section>

              <div className="grid-2">
                <section className="panel" aria-label="Null AI SRE Triage Brief">
                  <div className="panel-header">
                    <h1 className="panel-title">
                      <Terminal size={17} aria-hidden="true" />
                      <span>Null AI SRE Triage Brief</span>
                    </h1>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <div className="seg-group" role="group" aria-label="View mode selector">
                        <button
                          type="button"
                          className="seg-btn"
                          aria-pressed={triageViewMode === 'operator'}
                          onClick={() => setTriageViewMode('operator')}
                        >
                          Operator
                        </button>
                        <button
                          type="button"
                          className="seg-btn"
                          aria-pressed={triageViewMode === 'agent'}
                          onClick={() => setTriageViewMode('agent')}
                        >
                          Agent JSON
                        </button>
                      </div>
                      <button
                        type="button"
                        className="btn btn-cyan"
                        onClick={() => void runAiScreen()}
                        disabled={aiLoading || rankedItems.length === 0}
                      >
                        <Sparkles size={14} aria-hidden="true" />
                        <span>{aiLoading ? 'Running Code Route…' : 'Run AI Screen'}</span>
                      </button>
                    </div>
                  </div>

                  {triageViewMode === 'agent' ? (
                    <pre className="code-block" style={{ maxBlockSize: '215px' }}>
                      {JSON.stringify(
                        aiTriage ?? {
                          sieRuntimeMode: 'edge-sie-compatible',
                          repo,
                          query,
                          weights: activeWeights,
                          topEvidence: rankedItems.slice(0, 3).map((r) => ({
                            issue: `#${r.incident.number}`,
                            score: r.compositeScore,
                            severity: r.incident.severity,
                          })),
                        },
                        null,
                        2,
                      )}
                    </pre>
                  ) : aiTriage ? (
                    <div className="ai-triage-box">
                      <div className="panel-header">
                        <span className="badge badge-medium">
                          {aiTriage.route.toUpperCase()} · {aiTriage.model}
                        </span>
                        <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                          Query: “{aiTriage.query}”
                        </span>
                      </div>
                      <p className="ai-triage-text">{aiTriage.triagePlan}</p>
                      <div className="cited-issues">
                        {aiTriage.topIncidents.map((inc) => (
                          <a
                            key={inc.number}
                            href={inc.htmlUrl}
                            target="_blank"
                            rel="noreferrer"
                            className="cited-chip"
                          >
                            #{inc.number} · {inc.compositeScore.toFixed(1)}
                          </a>
                        ))}
                      </div>
                      <details className="details-box">
                        <summary>Inspect Grounded Triage JSON Payload</summary>
                        <pre className="code-block">{JSON.stringify(aiTriage, null, 2)}</pre>
                      </details>
                    </div>
                  ) : (
                    <div className="subcard">
                      <div className="panel-header">
                        <span className="badge badge-high">READY FOR AGENTIC TRIAGE</span>
                        <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                          Top evidence: {topMatch ? `#${topMatch.incident.number}` : 'Loading…'}
                        </span>
                      </div>
                      <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
                        Click <strong>Run AI Screen</strong> to send the top 4 Superlinked multi-space matches from{' '}
                        <span className="mono">{repo}</span> through Null AI Gateway (<span className="mono">route: &quot;code&quot;</span>) for root-cause synthesis and a targeted patch strategy.
                      </p>
                      {topMatch && (
                        <div className="cited-issues" style={{ marginBlockStart: '4px' }}>
                          {rankedItems.slice(0, 4).map((m) => (
                            <span key={m.incident.id} className="cited-chip">
                              #{m.incident.number} · {m.compositeScore.toFixed(1)}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </section>

                <section className="panel" aria-label="Superlinked Vector Spaces">
                  <div className="panel-header">
                    <h2 className="panel-title">
                      <Layers size={17} aria-hidden="true" />
                      <span>Superlinked Vector Spaces</span>
                    </h2>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => setActiveView('desk')}
                    >
                      Tune Weights
                    </button>
                  </div>

                  <div className="subcard">
                    <div className="panel-header">
                      <strong style={{ fontSize: '0.86rem', color: 'var(--accent-cyan)' }}>
                        1. TextSimilaritySpace (256-dim L2)
                      </strong>
                      <span className="mono tabular-nums" style={{ fontSize: '0.78rem' }}>
                        w = {(activeWeights.text * 100).toFixed(0)}%
                      </span>
                    </div>
                    <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      Weighted TF-IDF tokens + char-trigrams across title (2.1×), labels (1.55×), and stack trace snippet.
                    </span>
                  </div>

                  <div className="subcard">
                    <div className="panel-header">
                      <strong style={{ fontSize: '0.86rem', color: 'var(--accent-amber)' }}>
                        2. RecencySpace (168h Half-Life)
                      </strong>
                      <span className="mono tabular-nums" style={{ fontSize: '0.78rem' }}>
                        w = {(activeWeights.recency * 100).toFixed(0)}%
                      </span>
                    </div>
                    <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      Exponential time-decay weighting prioritizing fresh regressions updated in the last 7 days.
                    </span>
                  </div>

                  <div className="subcard">
                    <div className="panel-header">
                      <strong style={{ fontSize: '0.86rem', color: 'var(--status-danger-fg)' }}>
                        3. NumberSpace (Severity &amp; Velocity)
                      </strong>
                      <span className="mono tabular-nums" style={{ fontSize: '0.78rem' }}>
                        w = {(activeWeights.severity * 100).toFixed(0)}%
                      </span>
                    </div>
                    <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      Deterministic severity tier + log-normalized comment/reaction criticality mapped to [0, 1].
                    </span>
                  </div>
                </section>
              </div>

              <ScoreDecompositionChart items={rankedItems} />

              <section className="panel" aria-label="Retrieval to Patch Pipeline">
                <div className="panel-header">
                  <h2 className="panel-title">3-Stage Retrieval-to-Patch Architecture</h2>
                  <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                    Zero-Reindex Query-Time Fusion
                  </span>
                </div>
                <div className="pipeline-row">
                  <div className="pipeline-step">
                    <span className="pipeline-tag"><span className="sie-live-dot" aria-hidden="true" />01 · INGEST</span>
                    <strong style={{ fontSize: '0.88rem' }}>Live GitHub Corpus Client</strong>
                    <span style={{ fontSize: '0.79rem', color: 'var(--text-secondary)' }}>
                      Allowlisted <span className="mono">api.github.com</span> fetch filters PRs and extracts severity, labels, and reaction velocity.
                    </span>
                  </div>
                  <div className="pipeline-step">
                    <span className="pipeline-tag"><span className="sie-live-dot" aria-hidden="true" />02 · SIE FUSION</span>
                    <strong style={{ fontSize: '0.88rem' }}>Multi-Space Cosine Ranker</strong>
                    <span style={{ fontSize: '0.79rem', color: 'var(--text-secondary)' }}>
                      Decomposes text similarity, exponential recency decay, and severity score into transparent 0–100 contributions.
                    </span>
                  </div>
                  <div className="pipeline-step">
                    <span className="pipeline-tag"><span className="sie-live-dot" aria-hidden="true" />03 · SYNTHESIS</span>
                    <strong style={{ fontSize: '0.88rem' }}>Null AI Code Triage</strong>
                    <span style={{ fontSize: '0.79rem', color: 'var(--text-secondary)' }}>
                      Dispatches top retrieved evidence via Cloudflare Service Binding (<span className="mono">route: &quot;code&quot;</span>) fail-closed.
                    </span>
                  </div>
                </div>
              </section>
            </>
          )}

          {activeView === 'desk' && (
            <>
              <section className="panel" aria-label="Multi-Space Query Controls">
                <div className="panel-header">
                  <h1 className="panel-title">
                    <Sliders size={17} aria-hidden="true" />
                    <span>Superlinked Multi-Space Query Desk</span>
                  </h1>
                  <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    {searchResult ? `${searchResult.totalEvaluated} live issues scored` : 'Ready'}
                  </span>
                </div>

                <form
                  className="controls-grid"
                  onSubmit={(e) => {
                    e.preventDefault();
                    void runMultiSpaceSearch(
                      customRepoInput,
                      query,
                      textWeight,
                      recencyWeight,
                      severityWeight,
                    );
                  }}
                >
                  <div className="field">
                    <label htmlFor="sre-query-input">SRE Incident / Bug Query</label>
                    <input
                      id="sre-query-input"
                      className="input"
                      type="text"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="e.g. memory leak crash regression"
                    />
                  </div>

                  <div className="field">
                    <label htmlFor="sre-repo-input">GitHub Repository (&lt;owner&gt;/&lt;repo&gt;)</label>
                    <input
                      id="sre-repo-input"
                      className="input mono"
                      list="curated-repos-list"
                      type="text"
                      value={customRepoInput}
                      onChange={(e) => setCustomRepoInput(e.target.value)}
                    />
                    <datalist id="curated-repos-list">
                      {CURATED_REPOS.map((r) => (
                        <option key={r} value={r} />
                      ))}
                    </datalist>
                  </div>

                  <button type="submit" className="btn btn-primary" disabled={searching}>
                    <Search size={14} aria-hidden="true" />
                    <span>{searching ? 'Ranking…' : 'Execute Query'}</span>
                  </button>
                </form>

                <div className="filter-pills">
                  {CURATED_REPOS.map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      className={repo === preset ? 'btn btn-cyan' : 'btn'}
                      onClick={() => {
                        setCustomRepoInput(preset);
                        void runMultiSpaceSearch(
                          preset,
                          query,
                          textWeight,
                          recencyWeight,
                          severityWeight,
                        );
                      }}
                    >
                      {preset}
                    </button>
                  ))}
                </div>

                <div className="sliders-grid">
                  <div className="slider-card">
                    <div className="slider-top">
                      <label htmlFor="w-text" style={{ color: 'var(--space-text)', fontWeight: 600 }}>
                        TextSimilaritySpace
                      </label>
                      <span className="mono tabular-nums">
                        {textWeight.toFixed(2)} ({(activeWeights.text * 100).toFixed(0)}%)
                      </span>
                    </div>
                    <input
                      id="w-text"
                      className="range-input"
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={textWeight}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setTextWeight(v);
                        void runMultiSpaceSearch(customRepoInput, query, v, recencyWeight, severityWeight);
                      }}
                    />
                  </div>

                  <div className="slider-card">
                    <div className="slider-top">
                      <label htmlFor="w-recency" style={{ color: 'var(--space-recency)', fontWeight: 600 }}>
                        RecencySpace
                      </label>
                      <span className="mono tabular-nums">
                        {recencyWeight.toFixed(2)} ({(activeWeights.recency * 100).toFixed(0)}%)
                      </span>
                    </div>
                    <input
                      id="w-recency"
                      className="range-input"
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={recencyWeight}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setRecencyWeight(v);
                        void runMultiSpaceSearch(customRepoInput, query, textWeight, v, severityWeight);
                      }}
                    />
                  </div>

                  <div className="slider-card">
                    <div className="slider-top">
                      <label htmlFor="w-severity" style={{ color: 'var(--space-severity)', fontWeight: 600 }}>
                        NumberSpace (Severity)
                      </label>
                      <span className="mono tabular-nums">
                        {severityWeight.toFixed(2)} ({(activeWeights.severity * 100).toFixed(0)}%)
                      </span>
                    </div>
                    <input
                      id="w-severity"
                      className="range-input"
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={severityWeight}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setSeverityWeight(v);
                        void runMultiSpaceSearch(customRepoInput, query, textWeight, recencyWeight, v);
                      }}
                    />
                  </div>
                </div>
              </section>

              <section className="panel" aria-label="Ranked Multi-Space Matches">
                <div className="panel-header">
                  <h2 className="panel-title">Ranked Multi-Space Matches</h2>
                  <div className="legend-row">
                    <span className="legend-item">
                      <span className="swatch swatch-text" /> Text Contrib
                    </span>
                    <span className="legend-item">
                      <span className="swatch swatch-recency" /> Recency Contrib
                    </span>
                    <span className="legend-item">
                      <span className="swatch swatch-severity" /> Severity Contrib
                    </span>
                  </div>
                </div>

                <div className="incident-list">
                  {rankedItems.slice(0, 10).map((item) => {
                    const inc = item.incident;
                    return (
                      <article key={inc.id} className="incident-card">
                        <div className="incident-head">
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', minInlineSize: 0 }}>
                            <div className="incident-meta">
                              <span className={severityBadgeClass(inc.severity)}>{inc.severity}</span>
                              <span>#{inc.number}</span>
                              <span>Updated {formatAge(inc.ageHours)} ago</span>
                              <span>{inc.comments} comments</span>
                            </div>
                            <h3 className="incident-title">{inc.title}</h3>
                          </div>

                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                            <span
                              className="mono tabular-nums"
                              style={{ fontSize: '1.05rem', fontWeight: 700, color: 'var(--accent-amber)' }}
                            >
                              {item.compositeScore.toFixed(1)}
                            </span>
                            <button
                              type="button"
                              className="btn"
                              onClick={() => void runAiScreen(inc.number)}
                            >
                              Diagnose
                            </button>
                            <a
                              href={inc.htmlUrl}
                              target="_blank"
                              rel="noreferrer"
                              className="btn"
                              aria-label={`Open issue #${inc.number} on GitHub`}
                            >
                              <ExternalLink size={13} aria-hidden="true" />
                            </a>
                          </div>
                        </div>

                        <div className="contrib-bar" aria-label="Decomposed vector space contributions">
                          <div
                            className="contrib-seg-text"
                            style={{ inlineSize: `${Math.min(100, item.textContrib)}%` }}
                          />
                          <div
                            className="contrib-seg-recency"
                            style={{ inlineSize: `${Math.min(100, item.recencyContrib)}%` }}
                          />
                          <div
                            className="contrib-seg-severity"
                            style={{ inlineSize: `${Math.min(100, item.severityContrib)}%` }}
                          />
                        </div>

                        <div className="incident-meta">
                          <span style={{ color: 'var(--space-text)' }}>
                            Text: {item.textContrib.toFixed(2)}
                          </span>
                          <span style={{ color: 'var(--space-recency)' }}>
                            Recency: {item.recencyContrib.toFixed(2)}
                          </span>
                          <span style={{ color: 'var(--space-severity)' }}>
                            Severity: {item.severityContrib.toFixed(2)}
                          </span>
                          {item.diagnostics.matchedTerms.length > 0 && (
                            <span>Matched: {item.diagnostics.matchedTerms.join(', ')}</span>
                          )}
                        </div>

                        <details className="details-box">
                          <summary>Expand Multi-Space Vector Diagnostics JSON</summary>
                          <div style={{ display: 'flex', justifyContent: 'flex-end', marginBlockStart: '6px' }}>
                            <button
                              type="button"
                              className="btn"
                              onClick={() =>
                                void handleCopy(
                                  `vec-${inc.number}`,
                                  JSON.stringify(
                                    {
                                      issueNumber: inc.number,
                                      compositeScore: item.compositeScore,
                                      contributions: {
                                        textContrib: item.textContrib,
                                        recencyContrib: item.recencyContrib,
                                        severityContrib: item.severityContrib,
                                      },
                                      diagnostics: item.diagnostics,
                                    },
                                    null,
                                    2,
                                  ),
                                )
                              }
                            >
                              <Copy size={13} aria-hidden="true" />
                              <span>{copiedId === `vec-${inc.number}` ? 'Copied' : 'Copy Vector JSON'}</span>
                            </button>
                          </div>
                          <pre className="code-block">
                            {JSON.stringify(
                              {
                                issueNumber: inc.number,
                                compositeScore: item.compositeScore,
                                contributions: {
                                  textContrib: item.textContrib,
                                  recencyContrib: item.recencyContrib,
                                  severityContrib: item.severityContrib,
                                },
                                diagnostics: item.diagnostics,
                              },
                              null,
                              2,
                            )}
                          </pre>
                        </details>
                      </article>
                    );
                  })}
                </div>
              </section>
            </>
          )}

          {activeView === 'corpus' && (
            <section className="panel" aria-label="Live GitHub Issue Corpus">
              <div className="panel-header">
                <h1 className="panel-title">
                  <Database size={17} aria-hidden="true" />
                  <span>Live GitHub Issue Corpus — {repo}</span>
                </h1>
                <span className="mono tabular-nums" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                  Showing {filteredCorpus.length} of {rankedItems.length} open issues
                </span>
              </div>

              <div className="table-toolbar">
                <div className="filter-pills">
                  <button
                    type="button"
                    className={corpusFilter === 'all' ? 'btn btn-cyan' : 'btn'}
                    onClick={() => setCorpusFilter('all')}
                  >
                    All ({rankedItems.length})
                  </button>
                  <button
                    type="button"
                    className={corpusFilter === 'high' ? 'btn btn-cyan' : 'btn'}
                    onClick={() => setCorpusFilter('high')}
                  >
                    High Severity
                  </button>
                  <button
                    type="button"
                    className={corpusFilter === 'recent' ? 'btn btn-cyan' : 'btn'}
                    onClick={() => setCorpusFilter('recent')}
                  >
                    Recent &lt;7d
                  </button>
                </div>

                <div style={{ minInlineSize: '230px', flex: '0 1 320px' }}>
                  <input
                    className="input"
                    type="search"
                    aria-label="Filter live issue corpus"
                    placeholder="Filter by #number, title, or label…"
                    value={corpusSearch}
                    onChange={(e) => setCorpusSearch(e.target.value)}
                  />
                </div>
              </div>

              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Issue</th>
                      <th scope="col">Severity</th>
                      <th scope="col">Incident Title &amp; Labels</th>
                      <th scope="col">Composite</th>
                      <th scope="col">Text / Rec / Sev</th>
                      <th scope="col">Comments</th>
                      <th scope="col">Age</th>
                      <th scope="col">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredCorpus.length === 0 ? (
                      <tr>
                        <td colSpan={8} style={{ color: 'var(--text-muted)' }}>
                          No live issues match the selected filter.
                        </td>
                      </tr>
                    ) : (
                      filteredCorpus.map((item) => {
                        const inc = item.incident;
                        return (
                          <tr key={inc.id}>
                            <td className="mono tabular-nums">
                              <a
                                href={inc.htmlUrl}
                                target="_blank"
                                rel="noreferrer"
                                style={{ color: 'var(--accent-cyan)', textDecoration: 'none' }}
                              >
                                #{inc.number}
                              </a>
                            </td>
                            <td>
                              <span className={severityBadgeClass(inc.severity)}>{inc.severity}</span>
                            </td>
                            <td className="table-title-cell">
                              <div style={{ fontWeight: 500 }}>{inc.title}</div>
                              {inc.labels.length > 0 && (
                                <div className="incident-meta" style={{ marginBlockStart: '3px' }}>
                                  {inc.labels.slice(0, 3).map((lbl) => (
                                    <span key={lbl} className="kbd-chip">
                                      {lbl}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </td>
                            <td className="mono tabular-nums" style={{ fontWeight: 700, color: 'var(--accent-amber)' }}>
                              {item.compositeScore.toFixed(1)}
                            </td>
                            <td className="mono tabular-nums" style={{ fontSize: '0.75rem', whiteSpace: 'nowrap' }}>
                              {item.textContrib.toFixed(1)} / {item.recencyContrib.toFixed(1)} /{' '}
                              {item.severityContrib.toFixed(1)}
                            </td>
                            <td className="mono tabular-nums">{inc.comments}</td>
                            <td className="mono tabular-nums">{formatAge(inc.ageHours)}</td>
                            <td>
                              <button
                                type="button"
                                className="btn"
                                onClick={() => void runAiScreen(inc.number)}
                                disabled={aiLoading}
                              >
                                <Sparkles size={13} aria-hidden="true" />
                                <span>Diagnose</span>
                              </button>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {activeView === 'schema' && (
            <div className="grid-2">
              <section className="panel" aria-label="Superlinked SIE Agent Client">
                <div className="panel-header">
                  <h1 className="panel-title">
                    <Code2 size={17} aria-hidden="true" />
                    <span>sie_agent/sre_sie_client.py (sie-sdk)</span>
                  </h1>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => void handleCopy('py-schema', SIE_PYTHON_CLIENT_CODE)}
                  >
                    <Copy size={14} aria-hidden="true" />
                    <span>{copiedId === 'py-schema' ? 'Copied' : 'Copy SIE Client'}</span>
                  </button>
                </div>
                <pre className="code-block">{SIE_PYTHON_CLIENT_CODE}</pre>
              </section>

              <section className="panel" aria-label="REST API and Health Telemetry">
                <div className="panel-header">
                  <h2 className="panel-title">SIE Edge &amp; Worker Contracts</h2>
                  <div style={{ display: 'flex', gap: '8px' }}>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => void runSieExtract(topMatch?.incident.number)}
                      disabled={extractingSie}
                    >
                      {extractingSie ? 'Extracting…' : 'Run SIE Extract'}
                    </button>
                    <button type="button" className="btn btn-cyan" onClick={() => void runHealthProbe()}>
                      Probe /api/health
                    </button>
                  </div>
                </div>

                {sieExtract && (
                  <div className="subcard">
                    <div className="panel-header">
                      <strong style={{ fontSize: '0.84rem', color: 'var(--accent-amber)' }}>
                        POST /api/sie/extract (#{sieExtract.incidentNumber ?? 'top'})
                      </strong>
                      <span className="badge badge-medium">{sieExtract.sieRuntimeMode}</span>
                    </div>
                    <div className="cited-issues" style={{ marginBlockStart: '6px' }}>
                      {sieExtract.entities.length > 0 ? (
                        sieExtract.entities.map((ent, idx) => (
                          <span key={`${ent.label}-${idx}`} className="cited-chip">
                            {ent.label}: {ent.text}
                          </span>
                        ))
                      ) : (
                        <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                          No structured error tokens extracted on this issue.
                        </span>
                      )}
                    </div>
                  </div>
                )}

                <div className="subcard">
                  <strong style={{ fontSize: '0.84rem' }}>POST /api/search/multi-space (/v1/score)</strong>
                  <pre className="code-block">
                    {JSON.stringify(
                      {
                        query,
                        repo,
                        textWeight,
                        recencyWeight,
                        severityWeight,
                        limit: 12,
                      },
                      null,
                      2,
                    )}
                  </pre>
                </div>

                {healthData && (
                  <div className="subcard">
                    <strong style={{ fontSize: '0.84rem', color: 'var(--status-pass-fg)' }}>
                      Live /api/health Response
                    </strong>
                    <pre className="code-block">{JSON.stringify(healthData, null, 2)}</pre>
                  </div>
                )}
              </section>
            </div>
          )}
        </main>
      </div>

      <CommandPalette open={cmdOpen} onClose={() => setCmdOpen(false)} items={commandItems} />
    </div>
  );
}
