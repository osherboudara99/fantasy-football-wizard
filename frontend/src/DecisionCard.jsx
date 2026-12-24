// Confidence drawn as a strip of field: 10-yard ticks give the scale, and the
// ball marks how far the call has advanced toward certainty.
function YardageConfidence({ confidence }) {
  const pct = Math.round(Math.min(Math.max(confidence, 0), 1) * 100)
  return (
    <div className="yardage">
      <div className="yardage-label">
        <span>Confidence</span>
        <span className="yardage-value">{pct}%</span>
      </div>
      <div
        className="yardage-track"
        role="meter"
        aria-label="Confidence"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        style={{ '--pct': pct }}
      >
        <div className="yardage-gain" />
        <svg className="yardage-ball" viewBox="0 0 20 12" aria-hidden="true">
          <ellipse cx="10" cy="6" rx="9" ry="5.2" />
          <path d="M7 6h6" />
        </svg>
      </div>
    </div>
  )
}

function PenaltyFlag() {
  return (
    <svg className="flag-icon" viewBox="0 0 12 14" aria-hidden="true">
      <path d="M2 1v12" />
      <path d="M2.6 1.5h7.4l-2 3 2 3H2.6z" />
    </svg>
  )
}

function PlayerGroup({ label, names }) {
  return (
    <div className={`verdict-${label.toLowerCase()}`}>
      <span className="verdict-tag">{label}</span>
      {names.map((name) => <span key={name} className="verdict-name">{name}</span>)}
    </div>
  )
}

export default function DecisionCard({ start, bench, confidence, key_factors, risk_factors }) {
  const starters = Array.isArray(start) ? start : [start]
  const reserves = Array.isArray(bench) ? bench : [bench]
  return (
    <div className="decision-card">
      <div className={`verdict${starters.length + reserves.length > 2 ? ' verdict-lineup' : ''}`}>
        <PlayerGroup label="Start" names={starters} />
        {reserves.length > 0 && <PlayerGroup label="Bench" names={reserves} />}
      </div>

      <YardageConfidence confidence={confidence} />

      {key_factors?.length > 0 && (
        <div className="factors">
          <h3>Why</h3>
          <ul>
            {key_factors.map((factor) => (
              <li key={factor}>{factor}</li>
            ))}
          </ul>
        </div>
      )}

      {risk_factors?.length > 0 && (
        <div className="factors risk">
          <h3>Risks</h3>
          <ul>
            {risk_factors.map((factor) => (
              <li key={factor}>
                <PenaltyFlag />
                {factor}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
