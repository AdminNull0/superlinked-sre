"""
SuperSRE — Official Python Superlinked Schema Companion
Aligns 1:1 with the TypeScript edge vector engine in src/core/superlinkedEngine.ts.
Demonstrates multi-modal embedding spaces with query-time dynamic space weights.
"""

from datetime import timedelta
import superlinked.framework as sl


class IncidentSchema(sl.Schema):
    id: sl.IdField
    issue_number: sl.Integer
    repo: sl.String
    title: sl.String
    body_snippet: sl.String
    labels_text: sl.String
    severity_score: sl.Float
    updated_at: sl.Timestamp


incident = IncidentSchema()

# Space 1: Semantic text similarity across incident title, labels, and trace snippet
text_space = sl.TextSimilaritySpace(
    text=[incident.title, incident.labels_text, incident.body_snippet],
    model="sentence-transformers/all-mpnet-base-v2",
)

# Space 2: Exponential recency decay favoring active regressions (7-day half-life)
recency_space = sl.RecencySpace(
    timestamp=incident.updated_at,
    period_time_list=[
        sl.PeriodTime(timedelta(days=7), weight=1.0),
        sl.PeriodTime(timedelta(days=30), weight=0.45),
    ],
    negative_filter=-0.25,
)

# Space 3: Log-normalized criticality & community engagement severity index (0..1)
severity_space = sl.NumberSpace(
    number=incident.severity_score,
    min_value=0.0,
    max_value=1.0,
    mode=sl.Mode.MAXIMUM,
)

# Composite multi-space index (zero re-indexing needed when query weights shift)
incident_index = sl.Index(
    spaces=[text_space, recency_space, severity_space],
    fields=[incident.repo, incident.issue_number, incident.title],
)

# Query-time weighted multi-space retrieval query
incident_triage_query = (
    sl.Query(
        incident_index,
        weights={
            text_space: sl.Param("text_weight", default=0.55),
            recency_space: sl.Param("recency_weight", default=0.25),
            severity_space: sl.Param("severity_weight", default=0.20),
        },
    )
    .find(incident)
    .similar(text_space.text, sl.Param("query_text"))
    .filter(incident.repo == sl.Param("target_repo"))
    .limit(sl.Param("limit", default=12))
    .select_all()
)
