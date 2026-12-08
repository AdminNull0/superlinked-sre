import type { RankedIncident } from '../../core/superlinkedEngine';

interface Props {
  items: RankedIncident[];
}

export function ScoreDecompositionChart({ items }: Props) {
  const top = items.slice(0, 4);
  const rowHeight = 28;
  const height = Math.max(72, top.length * rowHeight + 10);
  const labelWidth = 104;
  const barAreaWidth = 420;
  const scoreWidth = 62;
  const totalWidth = labelWidth + barAreaWidth + scoreWidth;

  return (
    <div className="panel">
      <div className="panel-header">
        <h2 className="panel-title">Multi-Space Score Decomposition</h2>
        <div className="legend-row">
          <span className="legend-item">
            <span className="swatch swatch-text" />
            Text
          </span>
          <span className="legend-item">
            <span className="swatch swatch-recency" />
            Recency
          </span>
          <span className="legend-item">
            <span className="swatch swatch-severity" />
            Severity
          </span>
        </div>
      </div>

      {top.length === 0 ? (
        <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '0.84rem' }}>
          No incidents scored yet.
        </p>
      ) : (
        <svg
          className="chart-svg"
          viewBox={`0 0 ${totalWidth} ${height}`}
          role="img"
          aria-label="Stacked horizontal bar chart of Superlinked multi-space incident scores"
        >
          <title>Superlinked Multi-Space Score Decomposition</title>
          {top.map((item, idx) => {
            const y = 10 + idx * rowHeight;
            const textW = (Math.min(100, item.textContrib) / 100) * barAreaWidth;
            const recencyW = (Math.min(100, item.recencyContrib) / 100) * barAreaWidth;
            const severityW = (Math.min(100, item.severityContrib) / 100) * barAreaWidth;

            return (
              <g key={item.incident.id}>
                <text x={0} y={y + 15} className="chart-label">
                  #{item.incident.number} [{item.incident.severity.slice(0, 4)}]
                </text>
                <rect
                  x={labelWidth}
                  y={y + 3}
                  width={barAreaWidth}
                  height={16}
                  rx={3}
                  className="chart-bar-bg"
                />
                <rect
                  x={labelWidth}
                  y={y + 3}
                  width={Math.max(0, textW)}
                  height={16}
                  rx={3}
                  className="chart-bar-text"
                />
                <rect
                  x={labelWidth + textW}
                  y={y + 3}
                  width={Math.max(0, recencyW)}
                  height={16}
                  className="chart-bar-recency"
                />
                <rect
                  x={labelWidth + textW + recencyW}
                  y={y + 3}
                  width={Math.max(0, severityW)}
                  height={16}
                  rx={2}
                  className="chart-bar-severity"
                />
                <text
                  x={labelWidth + barAreaWidth + 10}
                  y={y + 15}
                  className="chart-score tabular-nums"
                >
                  {item.compositeScore.toFixed(1)}
                </text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
