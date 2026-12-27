import { useCallback, useEffect, useState } from "react";
import { ethers } from "ethers";
import { api } from "../lib/api.js";
import { errorText, formatDuration, formatTime, loadAuditTrail, parseConsent, short } from "../lib/chain.js";
import { Address, FieldList, StatusBadge } from "./common.jsx";

function ConsentRecord({ id, contract, fieldLabels }) {
  const [state, setState] = useState(null);

  useEffect(() => {
    let cancelled = false;
    setState(null);
    (async () => {
      try {
        const consent = parseConsent(await contract.getConsent(id));
        const orgName = await contract.organisationName(consent.fiduciary);
        let report = null;
        if (consent.aiReportHash !== ethers.ZeroHash) {
          report = await api.report(consent.aiReportHash).catch(() => ({ missing: true }));
        }
        const log = await api.accessLog(id).catch(() => []);
        if (!cancelled) setState({ consent, orgName, report, log });
      } catch (err) {
        if (!cancelled) setState({ error: errorText(err) });
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [id, contract]);

  if (!state) return <p className="muted">Loading consent #{id}…</p>;
  if (state.error) return <div className="notice notice-bad">Consent #{id}: {state.error}</div>;
  const { consent: c, orgName, report, log } = state;

  return (
    <div className="record">
      <h3>
        Consent #{c.id} <StatusBadge status={c.status} />
      </h3>
      <dl className="facts">
        <div>
          <dt>User</dt>
          <dd>
            <Address value={c.principal} />
          </dd>
        </div>
        <div>
          <dt>Organisation</dt>
          <dd>
            <Address value={c.fiduciary} name={orgName} />
          </dd>
        </div>
        <div>
          <dt>Purpose</dt>
          <dd>
            {c.purpose} <span className="muted">({c.purposeCategory})</span>
          </dd>
        </div>
        <div>
          <dt>Requested</dt>
          <dd>
            <FieldList fields={c.requestedFields} fieldLabels={fieldLabels} /> for {formatDuration(c.requestedDuration)}
          </dd>
        </div>
        <div>
          <dt>Granted</dt>
          <dd>
            {c.approvedFields.length ? (
              <>
                <FieldList fields={c.approvedFields} fieldLabels={fieldLabels} /> from {formatTime(c.grantedAt)} to{" "}
                {formatTime(c.expiresAt)}
              </>
            ) : (
              "Nothing"
            )}
          </dd>
        </div>
        <div>
          <dt>Encrypted data</dt>
          <dd className="mono small">{c.dataCid || "none"}</dd>
        </div>
        <div>
          <dt>Releases</dt>
          <dd>{c.accessCount} logged on-chain</dd>
        </div>
        <div>
          <dt>AI check</dt>
          <dd>
            {c.aiReportHash === ethers.ZeroHash ? (
              "No AI report was attached to this consent."
            ) : (
              <>
                Risk score {c.aiRiskScore}. Report hash <span className="mono small">{short(c.aiReportHash, 10, 8)}</span>.{" "}
                {report?.missing && <span className="verdict verdict-warn">? The gateway no longer holds this report</span>}
                {report?.hashMatches === true && (
                  <span className="verdict verdict-ok">✓ Stored report matches the on-chain hash</span>
                )}
                {report?.hashMatches === false && (
                  <span className="verdict verdict-bad">✕ Stored report does not match the on-chain hash</span>
                )}
                {report?.report && <span className="block muted">The user was told: {report.report.summary}</span>}
              </>
            )}
          </dd>
        </div>
      </dl>

      {log.length > 0 && (
        <>
          <h4>Gateway access attempts</h4>
          <table className="table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Requester</th>
                <th>Outcome</th>
                <th>Detail</th>
              </tr>
            </thead>
            <tbody>
              {log.map((row, i) => (
                <tr key={i}>
                  <td>{new Date(row.time).toLocaleString()}</td>
                  <td className="mono small">{short(row.requester || "")}</td>
                  <td>
                    <span className={row.outcome === "granted" ? "verdict verdict-ok" : "verdict verdict-bad"}>
                      {row.outcome === "granted" ? "✓ Released" : "✕ Denied"}
                    </span>
                  </td>
                  <td>{row.outcome === "granted" ? `${row.fields.length} items` : row.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Denied attempts are kept by the gateway off-chain; releases are also on-chain.</p>
        </>
      )}
    </div>
  );
}

function ModelCard() {
  const [m, setM] = useState(null);
  useEffect(() => {
    api.metrics().then(setM).catch(() => setM({ unavailable: true }));
  }, []);
  if (!m) return null;
  if (m.unavailable) return <p className="muted">Model metrics are unavailable because the AI service is not reachable.</p>;
  const pct = (x) => (typeof x === "number" ? `${(x * 100).toFixed(1)}%` : "–");
  const h = m.hospital;
  const g = m.general;
  return (
    <>
      {h && (
        <>
          <h3>Hospital detector</h3>
          <table className="table">
            <thead>
              <tr>
                <th>Test set</th>
                <th>Accuracy</th>
                <th>Macro-F1</th>
                <th>Recall on not-required items</th>
              </tr>
            </thead>
            <tbody>
              {[
                ["Unseen purpose wordings", h.tfidf_logreg.test],
                ["Unseen context combinations", h.tfidf_logreg.test_held_out_combinations],
                ["Challenge: unseen conditions and field names", h.tfidf_logreg.challenge],
              ].map(([name, r]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{pct(r?.accuracy)}</td>
                  <td>{pct(r?.macro_f1)}</td>
                  <td>{pct(r?.excessive_recall)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            Three-way decision (necessary / optional / not required) for each requested item, trained on{" "}
            {h.dataset.train_requests.toLocaleString()} synthetic hospital requests.
          </p>
        </>
      )}
      {g && (
        <>
          <h3>General over-collection detector (other organisations)</h3>
          <table className="table">
            <thead>
              <tr>
                <th>On {g.dataset.test_rows.toLocaleString()} held-out pairs</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>Macro-F1</th>
                <th>Balanced accuracy</th>
              </tr>
            </thead>
            <tbody>
              {[
                ["Over-collection model", g.overcollection_model.test],
                ["Baseline: flag all high-sensitivity data", g.baselines_on_same_test_set.flag_every_high_sensitivity_field],
              ].map(([name, r]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{pct(r.precision)}</td>
                  <td>{pct(r.recall)}</td>
                  <td>{pct(r.f1)}</td>
                  <td>{pct(r.macro_f1)}</td>
                  <td>{pct(r.balanced_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            {g.overcollection_model.algorithm}. Trained on {g.dataset.train_rows.toLocaleString()} synthetic pairs across{" "}
            {g.dataset.purpose_categories} purposes and {g.dataset.data_fields} data types; tested on purpose wordings it
            never saw. Purpose classifier accuracy: {pct(g.purpose_classifier.test_accuracy)}.
          </p>
        </>
      )}
    </>
  );
}

export default function AuditView({ cfg, contract, fieldLabels }) {
  const [trail, setTrail] = useState(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [openId, setOpenId] = useState(null);

  const verify = useCallback(async () => {
    setError("");
    try {
      setTrail(await loadAuditTrail(contract, cfg.deployBlock || 0));
    } catch (err) {
      setError(errorText(err));
    }
  }, [contract, cfg.deployBlock]);
  useEffect(() => {
    verify();
  }, [verify]);

  const intact = trail && trail.brokenAt === null && trail.headMatches;
  const rows = (trail?.entries || []).filter((e) => !filter || String(e.consentId) === filter.trim()).reverse();

  return (
    <>
      <section>
        <h2>Audit trail</h2>
        {error && <div className="notice notice-bad">Could not read events: {error}</div>}
        {trail && (
          <div className={intact ? "notice notice-ok" : "notice notice-bad"}>
            {intact ? (
              <>
                <strong>✓ History is intact.</strong> {trail.entries.length} entries were re-hashed in your browser, each
                links to the one before it, and the last hash equals the contract's audit head{" "}
                <span className="mono small">{short(trail.head, 10, 8)}</span>.
              </>
            ) : (
              <>
                <strong>✕ History does not verify.</strong>{" "}
                {trail.brokenAt !== null
                  ? `The chain breaks at entry ${trail.brokenAt}.`
                  : "The events read from this node do not add up to the contract's audit head."}
              </>
            )}
          </div>
        )}
        <div className="row toolbar">
          <label htmlFor="audit-filter">Show consent #</label>
          <input
            id="audit-filter"
            type="text"
            inputMode="numeric"
            placeholder="all"
            value={filter}
            onChange={(e) => setFilter(e.target.value.replace(/\D/g, ""))}
          />
          <button className="btn btn-quiet" onClick={verify}>
            Verify again
          </button>
        </div>

        {trail && rows.length === 0 && <p className="empty">No entries yet. Every request, decision, release, revocation and expiry is listed here.</p>}
        {rows.length > 0 && (
          <table className="table">
            <thead>
              <tr>
                <th>Entry</th>
                <th>Time</th>
                <th>Consent</th>
                <th>Event</th>
                <th>By</th>
                <th>Transaction</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((e) => (
                <tr key={e.seq}>
                  <td>{e.seq}</td>
                  <td>{formatTime(e.timestamp)}</td>
                  <td>
                    <button className="link" onClick={() => setOpenId(e.consentId)}>
                      #{e.consentId}
                    </button>
                  </td>
                  <td>
                    <StatusBadge status={e.action} />
                  </td>
                  <td className="mono small" title={e.actor}>
                    {short(e.actor)}
                  </td>
                  <td className="mono small" title={e.txHash}>
                    {short(e.txHash, 10, 6)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      {openId !== null && (
        <section>
          <ConsentRecord id={openId} contract={contract} fieldLabels={fieldLabels} />
        </section>
      )}

      <section>
        <h2>Over-collection models</h2>
        <ModelCard />
      </section>
    </>
  );
}
