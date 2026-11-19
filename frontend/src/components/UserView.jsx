import { useCallback, useEffect, useState } from "react";
import { ethers } from "ethers";
import { api } from "../lib/api.js";
import { errorText, formatDuration, formatTime } from "../lib/chain.js";
import { Address, Countdown, FieldList, StatusBadge, useConsents } from "./common.jsx";
import RiskReport from "./RiskReport.jsx";

const MAX_FILE_BYTES = 2 * 1024 * 1024;
const UNITS = { minutes: 60, hours: 3600, days: 86400 };

function pickUnit(seconds) {
  if (seconds >= 2 * 86400) return "days";
  if (seconds >= 2 * 3600) return "hours";
  return "minutes";
}

function readFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(new Error("Could not read the file"));
    reader.readAsDataURL(file);
  });
}

/** One pending request: AI report, choice of fields and period, data entry, grant / reject. */
function PendingRequest({ consent: c, orgName, cfg, wallet, contract, fieldLabels, onDone }) {
  const [analysis, setAnalysis] = useState(null); // { report, reportHash } | { unavailable }
  const [selected, setSelected] = useState(c.requestedFields);
  const [values, setValues] = useState({});
  const unit = pickUnit(c.requestedDuration);
  const maxAmount = Math.floor(c.requestedDuration / UNITS[unit]);
  const [amount, setAmount] = useState(maxAmount);
  const [step, setStep] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    api
      .analyze({
        purposeCategory: c.purposeCategory,
        purpose: c.purpose,
        dataFields: c.requestedFields,
        durationSeconds: c.requestedDuration,
      })
      .then((result) => {
        if (cancelled) return;
        setAnalysis(result);
        // Start from the AI's suggestion: everything except items it rates as not needed.
        setSelected(c.requestedFields.filter((f) => !result.report.excessive_fields.includes(f)));
        const d = result.report.duration;
        if (d?.excessive && d.typical_max_days) {
          const suggested = Math.floor((d.typical_max_days * 86400) / UNITS[unit]);
          setAmount(Math.max(1, Math.min(maxAmount, suggested)));
        }
      })
      .catch((err) => !cancelled && setAnalysis({ unavailable: errorText(err) }));
    return () => {
      cancelled = true;
    };
  }, [c.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (field) =>
    setSelected((s) => (s.includes(field) ? s.filter((f) => f !== field) : [...s, field]));

  const setText = (field, value) => setValues((v) => ({ ...v, [field]: { type: "text", value } }));
  const attach = async (field, file) => {
    setError("");
    if (!file) return;
    if (file.size > MAX_FILE_BYTES) return setError(`${file.name} is larger than 2 MB.`);
    const base64 = await readFile(file);
    setValues((v) => ({ ...v, [field]: { type: "file", name: file.name, mime: file.type || "application/octet-stream", base64 } }));
  };

  const fields = c.requestedFields.filter((f) => selected.includes(f));
  const seconds = Math.min(c.requestedDuration, Math.round(Number(amount) * UNITS[unit]));
  const busy = Boolean(step);

  async function grant() {
    setError("");
    const missing = fields.filter((f) => {
      const v = values[f];
      return !v || (v.type === "text" && !v.value.trim());
    });
    if (fields.length === 0) return setError("Select at least one item to share, or reject the request.");
    if (missing.length) return setError(`Enter a value or attach a file for: ${missing.map(fieldLabels).join(", ")}.`);
    if (!(seconds >= 60)) return setError("The access period must be at least 1 minute.");
    try {
      setStep("Encrypting and storing your data…");
      const data = Object.fromEntries(fields.map((f) => [f, values[f]]));
      const { cid } = await api.upload({ signer: wallet.signer, contract: cfg.address, consentId: c.id, data });
      setStep("Recording your consent on the blockchain…");
      const tx = await contract.grantConsent(
        c.id,
        fields,
        seconds,
        cid,
        analysis?.reportHash || ethers.ZeroHash,
        analysis?.report?.risk_score ?? 0
      );
      await tx.wait();
      onDone();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setStep("");
    }
  }

  async function reject() {
    setError("");
    try {
      setStep("Recording your rejection on the blockchain…");
      await (await contract.rejectConsent(c.id)).wait();
      onDone();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setStep("");
    }
  }

  return (
    <article className="slip">
      <header className="slip-head">
        <h3>
          <Address value={c.fiduciary} name={orgName || "Unnamed organisation"} /> asks for {c.requestedFields.length}{" "}
          {c.requestedFields.length === 1 ? "item" : "items"} for {formatDuration(c.requestedDuration)}
        </h3>
        <p className="purpose">
          Purpose: <q>{c.purpose}</q>
        </p>
        <p className="muted small">
          Request #{c.id}, made {formatTime(c.requestedAt)}
        </p>
      </header>

      {!analysis && <p className="muted">Checking this request for over-collection…</p>}
      {analysis?.unavailable && (
        <div className="notice notice-warn">
          The AI check is unavailable ({analysis.unavailable}). You can still decide, but without its advice.
          <ul className="fields">
            {c.requestedFields.map((f) => (
              <li key={f} className="field">
                <input id={`plain-${c.id}-${f}`} type="checkbox" checked={selected.includes(f)} onChange={() => toggle(f)} />
                <label htmlFor={`plain-${c.id}-${f}`} className="field-name">
                  {fieldLabels(f)}
                </label>
              </li>
            ))}
          </ul>
        </div>
      )}
      {analysis?.report && <RiskReport report={analysis.report} selected={selected} onToggle={toggle} />}

      {analysis && (
        <>
          <section className="slip-section">
            <h4>Your data for the {fields.length} selected {fields.length === 1 ? "item" : "items"}</h4>
            {fields.length === 0 && <p className="muted">Nothing selected.</p>}
            {fields.map((f) => {
              const v = values[f];
              return (
                <div className="entry" key={f}>
                  <label htmlFor={`value-${c.id}-${f}`}>{fieldLabels(f)}</label>
                  {v?.type === "file" ? (
                    <span className="file-pill">
                      {v.name}
                      <button className="link" onClick={() => setValues((x) => ({ ...x, [f]: undefined }))}>
                        Remove
                      </button>
                    </span>
                  ) : (
                    <input
                      id={`value-${c.id}-${f}`}
                      type="text"
                      value={v?.value || ""}
                      onChange={(e) => setText(f, e.target.value)}
                      placeholder="Type a value"
                      disabled={busy}
                    />
                  )}
                  <label className="btn btn-quiet file-btn">
                    Attach file
                    <input type="file" hidden onChange={(e) => attach(f, e.target.files[0])} disabled={busy} />
                  </label>
                </div>
              );
            })}
            <p className="muted small">
              Encrypted with AES-256 before storage. Only the organisation named above can read it, and only while
              your consent is valid.
            </p>
          </section>

          <section className="slip-section period">
            <label htmlFor={`period-${c.id}`}>Allow access for</label>
            <input
              id={`period-${c.id}`}
              type="number"
              min="1"
              max={maxAmount}
              value={amount}
              onChange={(e) => setAmount(e.target.value)}
              disabled={busy}
            />
            <span>
              {unit} (requested: {formatDuration(c.requestedDuration)})
            </span>
          </section>
        </>
      )}

      {error && <div className="notice notice-bad">{error}</div>}
      {step && <p className="muted">{step}</p>}

      <footer className="slip-actions">
        <button className="btn btn-quiet" onClick={reject} disabled={busy}>
          Reject request
        </button>
        <button className="btn btn-primary" onClick={grant} disabled={busy || !analysis}>
          Grant consent for {fields.length} {fields.length === 1 ? "item" : "items"}
        </button>
      </footer>
    </article>
  );
}

function ActiveConsent({ consent: c, orgName, contract, fieldLabels, onDone }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const dropped = c.requestedFields.filter((f) => !c.approvedFields.includes(f));

  async function revoke() {
    setError("");
    setBusy(true);
    try {
      await (await contract.revokeConsent(c.id)).wait();
      onDone();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <article className="card">
      <div className="card-main">
        <h3>
          <Address value={c.fiduciary} name={orgName || "Unnamed organisation"} />
        </h3>
        <p className="purpose">
          <q>{c.purpose}</q>
        </p>
        <FieldList fields={c.approvedFields} fieldLabels={fieldLabels} />
        {dropped.length > 0 && (
          <p className="muted small">You declined: {dropped.map(fieldLabels).join(", ")}.</p>
        )}
        <p className="muted small">
          Consent #{c.id}, granted {formatTime(c.grantedAt)}. Read {c.accessCount}{" "}
          {c.accessCount === 1 ? "time" : "times"}. Risk score shown to you: {c.aiRiskScore}.
        </p>
        {error && <div className="notice notice-bad">{error}</div>}
      </div>
      <div className="card-side">
        <StatusBadge status="Granted" />
        <span className="countdown">
          <Countdown expiresAt={c.expiresAt} onExpire={onDone} />
        </span>
        <button className="btn btn-danger" onClick={revoke} disabled={busy}>
          {busy ? "Revoking…" : "Revoke consent"}
        </button>
      </div>
    </article>
  );
}

export default function UserView({ cfg, wallet, contract, fieldLabels }) {
  const { consents, orgNames, error, refresh } = useConsents(contract, wallet.address, "user");
  const onDone = useCallback(() => refresh(), []); // eslint-disable-line react-hooks/exhaustive-deps

  if (error) return <div className="notice notice-bad">Could not read the ledger: {error}</div>;
  if (!consents) return <p className="muted">Loading your consents…</p>;

  const pending = consents.filter((c) => c.status === "Requested");
  const active = consents.filter((c) => c.status === "Granted");
  const past = consents.filter((c) => !["Requested", "Granted"].includes(c.status));

  return (
    <>
      <section>
        <h2>Waiting for your decision</h2>
        {pending.length === 0 && (
          <p className="empty">
            No requests are waiting. When an organisation asks for your data, the request appears here with an
            over-collection check.
          </p>
        )}
        {pending.map((c) => (
          <PendingRequest
            key={c.id}
            consent={c}
            orgName={orgNames[c.fiduciary]}
            cfg={cfg}
            wallet={wallet}
            contract={contract}
            fieldLabels={fieldLabels}
            onDone={onDone}
          />
        ))}
      </section>

      <section>
        <h2>Active consents</h2>
        {active.length === 0 && <p className="empty">No organisation can read your data right now.</p>}
        {active.map((c) => (
          <ActiveConsent
            key={c.id}
            consent={c}
            orgName={orgNames[c.fiduciary]}
            contract={contract}
            fieldLabels={fieldLabels}
            onDone={onDone}
          />
        ))}
      </section>

      {past.length > 0 && (
        <section>
          <h2>Past</h2>
          <table className="table">
            <thead>
              <tr>
                <th>#</th>
                <th>Organisation</th>
                <th>Purpose</th>
                <th>Shared</th>
                <th>Outcome</th>
              </tr>
            </thead>
            <tbody>
              {past.map((c) => (
                <tr key={c.id}>
                  <td>{c.id}</td>
                  <td>
                    <Address value={c.fiduciary} name={orgNames[c.fiduciary]} />
                  </td>
                  <td>{c.purpose}</td>
                  <td>{c.approvedFields.length ? c.approvedFields.map(fieldLabels).join(", ") : "Nothing"}</td>
                  <td>
                    <StatusBadge status={c.status} />
                    <span className="muted small"> {formatTime(c.closedAt || c.expiresAt)}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </>
  );
}
