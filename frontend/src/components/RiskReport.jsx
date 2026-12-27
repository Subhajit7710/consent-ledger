// Shows the AI over-collection report: an overall risk meter and one row per requested item.
// When `selected` / `onToggle` are given, each row gets a checkbox so the user can drop items.

const VERDICTS = {
  necessary: { mark: "✓", text: "Needed", tone: "ok" },
  optional: { mark: "~", text: "Optional", tone: "ok" },
  likely_ok: { mark: "✓", text: "Looks fine", tone: "ok" },
  questionable: { mark: "?", text: "Check this", tone: "warn" },
  excessive: { mark: "✕", text: "Not required", tone: "bad" },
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

// The over-collection verdict: how much of the request goes beyond the purpose, and which items.
function OverCollection({ report }) {
  const oc = report.overcollection;
  if (!oc) return null;
  const label = Object.fromEntries(report.fields.map((f) => [f.field, f.label]));
  const names = (list) => list.map((f) => label[f] || f.replace(/_/g, " ")).join(", ");
  const pct = Math.round(oc.share_not_required * 100);
  return (
    <div className={oc.detected ? "notice notice-bad" : "notice notice-ok"}>
      {oc.detected ? (
        <>
          <strong>Over-collection detected.</strong>{" "}
          {oc.not_required_count > 0 && (
            <>
              {oc.not_required_count} of {oc.requested_count} requested items ({pct}%) are not required for this purpose:{" "}
              {names(report.not_required_fields)}.
            </>
          )}
          {oc.high_sensitivity_not_required.length > 0 && (
            <> Highly sensitive among them: {names(oc.high_sensitivity_not_required)}.</>
          )}
          {oc.period_too_long && <> The access period is also longer than this purpose needs.</>}
        </>
      ) : (
        <>
          <strong>No over-collection found.</strong> Every requested item can be justified for this purpose.
        </>
      )}
      {report.minimum_necessary_fields?.length > 0 && (
        <span className="small"> Minimum needed: {names(report.minimum_necessary_fields)}.</span>
      )}
      {report.sector_label && <span className="small muted"> Checked as: {report.sector_label}.</span>}
      {report.detector?.engine && (
        <span className="small muted">
          {" "}
          Checked by: {report.detector.engine}
          {report.detector.llm?.seconds ? ` in ${report.detector.llm.seconds} s` : ""}.
        </span>
      )}
    </div>
  );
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

      <OverCollection report={report} />

      <ul className="fields">
        {report.fields.map((f) => {
          const v = VERDICTS[f.verdict] || VERDICTS[f.decision] || VERDICTS.questionable;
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
        Fields marked not required are unticked for you, but the decision is yours: you can tick any of them
        to share it anyway. This advice comes from a trained model and can be wrong.
      </p>
    </div>
  );
}
