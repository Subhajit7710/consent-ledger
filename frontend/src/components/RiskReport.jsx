// Shows the AI over-collection report: an overall risk meter and one row per requested item.
// When `selected` / `onToggle` are given, each row gets a checkbox so the user can drop items.

const VERDICTS = {
  necessary: { mark: "✓", text: "Needed", tone: "ok" },
  optional: { mark: "~", text: "Sometimes needed", tone: "ok" },
  likely_ok: { mark: "✓", text: "Looks fine", tone: "ok" },
  questionable: { mark: "?", text: "Check this", tone: "warn" },
  excessive: { mark: "✕", text: "Not needed", tone: "bad" },
};

const LEVEL_TEXT = { low: "Low risk", medium: "Medium risk", high: "High risk" };

export function RiskMeter({ score, level }) {
  return (
    <div className={`meter meter-${level}`} role="img" aria-label={`Over-collection risk ${score} out of 100, ${level}`}>
      <div className="meter-head">
        <span className="meter-score">{score}</span>
        <span className="meter-level">{LEVEL_TEXT[level]}</span>
      </div>
      <div className="meter-track">
        <span className="meter-zone meter-zone-low" />
        <span className="meter-zone meter-zone-medium" />
        <span className="meter-zone meter-zone-high" />
        <span className="meter-pin" style={{ left: `${Math.min(100, Math.max(0, score))}%` }} />
      </div>
    </div>
  );
}

function Signals({ signals }) {
  const parts = signals
    .map((s) => (s.purpose_word && s.data ? `“${s.purpose_word}” with ${s.data}` : s.purpose_word ? `“${s.purpose_word}”` : s.data))
    .filter(Boolean);
  if (!parts.length) return null;
  return <span className="signals">Model weighed: {parts.join("; ")}.</span>;
}

export default function RiskReport({ report, selected, onToggle }) {
  const selectable = Boolean(onToggle);
  return (
    <div className="report">
      <div className="report-summary">
        <RiskMeter score={report.risk_score} level={report.risk_level} />
        <div>
          <p className="report-line">{report.summary}</p>
          {report.warnings.map((w) => (
            <p key={w} className="report-warning">
              {w}
            </p>
          ))}
        </div>
      </div>

      <ul className="fields">
        {report.fields.map((f) => {
          const v = VERDICTS[f.verdict];
          const on = selectable ? selected.includes(f.field) : true;
          const id = `field-${f.field}`;
          return (
            <li key={f.field} className={`field field-${v.tone} ${on ? "" : "field-off"}`}>
              {selectable && (
                <input id={id} type="checkbox" checked={on} onChange={() => onToggle(f.field)} />
              )}
              <label htmlFor={selectable ? id : undefined} className="field-name">
                {f.label}
                <span className="field-meta">
                  {f.sensitivity} sensitivity, {f.group_label}
                </span>
              </label>
              <span className={`verdict verdict-${v.tone}`}>
                <span aria-hidden="true">{v.mark}</span> {v.text}
              </span>
              <p className="field-reason">
                {f.reason} {f.verdict === "excessive" || f.verdict === "questionable" ? <Signals signals={f.signals} /> : null}
              </p>
            </li>
          );
        })}
      </ul>
      <p className="report-foot">
        Advice from a rule set plus a trained model. It can be wrong; the decision is yours.
      </p>
    </div>
  );
}
