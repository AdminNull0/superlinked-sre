# SuperSRE — Multi-Space Agentic Incident Triage & Retrieval Engine

Built for **Infer-a-thon with Superlinked (Track 2: Agentic Engineering)**.

## Architecture
- **Live GitHub Corpus Client (`src/core/githubFeed.ts`)**: Strict outbound allowlist (`api.github.com` only), repo regex validation, filters out PRs, extracts severity heuristics, comments, reaction velocity, and latency traces.
- **Superlinked Multi-Space Engine (`src/core/superlinkedEngine.ts`)**:
  - `TextSimilaritySpace`: 256-dim L2-normalized sparse vector combining weighted TF-IDF tokens and character trigrams across title, labels, and snippet.
  - `RecencySpace`: Exponential time-decay weighting (`168h` half-life).
  - `NumberSpace`: Severity tier + log-normalized comment/reaction criticality mapped to `[0, 1]`.
  - Dynamic **Query-Time Space Weights** producing transparent decomposed contributions (`textContrib + recencyContrib + severityContrib = compositeScore`).
- **Python Superlinked Companion (`superlinked_schema/incident_index.py`)**: Official `superlinked.framework` `IncidentSchema`, `Index`, and `Query` definitions matching the edge engine.
- **Cloudflare Worker (`worker/index.ts`)**: `/api/health`, `/api/incidents`, `/api/search/multi-space` (Zod `.strict()`), and `/api/ai/sre-triage` routed exclusively through `NULL_AI_GATEWAY` (`route: "code"`, fail-closed `503` if `GATEWAY_TOKEN` is unset).

## Local Development & Verification

```powershell
cd submissions/superlinked-sre/app
npm install
npm test
npm run build
```

## Live Deployment
- **Cloudflare Worker:** `https://supersre.admin-null0.workers.dev`
- **GitHub Repository:** `https://github.com/AdminNull0/superlinked-sre`
