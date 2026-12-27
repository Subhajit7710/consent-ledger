import { useEffect, useMemo, useState } from "react";
import { ethers } from "ethers";
import { api } from "../lib/api.js";
import { errorText, formatDuration, formatTime } from "../lib/chain.js";
import { Address, Countdown, FieldList, StatusBadge, useConsents } from "./common.jsx";
import RiskReport from "./RiskReport.jsx";

const UNITS = { minutes: 60, hours: 3600, days: 86400 };
const normalise = (name) => name.trim().toLowerCase().replace(/[-/]/g, " ").split(/\s+/).filter(Boolean).join("_");

function Register({ contract, onDone }) {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submit(e) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      await (await contract.registerOrganisation(name.trim())).wait();
      onDone();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }
  return (
    <form className="panel" onSubmit={submit}>
      <h2>Name your organisation</h2>
      <p className="muted">Users see this name on every request you send. It is stored on the blockchain.</p>
      <div className="row">
        <input
          type="text"
          aria-label="Organisation name"
          placeholder="e.g. CarePlus Health Insurance TPA"
          value={name}
          onChange={(e) => setName(e.target.value)}
          required
        />
        <button className="btn btn-primary" disabled={busy || !name.trim()}>
          {busy ? "Registering…" : "Register organisation"}
        </button>
      </div>
      {error && <div className="notice notice-bad">{error}</div>}
    </form>
  );
}

function RequestForm({ catalog, wallet, contract, onDone }) {
  const [principal, setPrincipal] = useState("");
  const [category, setCategory] = useState("");
  const [purpose, setPurpose] = useState("");
  const [fields, setFields] = useState([]);
  const [custom, setCustom] = useState("");
  const [patientCat, setPatientCat] = useState("adult");
  const [sector, setSector] = useState("hospital");
  const hospital = sector === "hospital";
  const person = hospital ? "patient" : "user";
  const [amount, setAmount] = useState(30);
  const [unit, setUnit] = useState("days");
  const [preview, setPreview] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  const groups = useMemo(() => {
    const out = {};
    for (const f of catalog?.fields || []) {
      if (!f.sectors || f.sectors.includes(sector)) (out[f.group_label] ||= []).push(f);
    }
    return Object.entries(out);
  }, [catalog, sector]);
  const purposes = (catalog?.purposes || []).filter((p) => !p.sector || p.sector === sector);
  const known = useMemo(() => new Set((catalog?.fields || []).map((f) => f.field)), [catalog]);
  const customFields = fields.filter((f) => !known.has(f));

  const toggle = (field) => {
    setPreview(null);
    setFields((s) => (s.includes(field) ? s.filter((f) => f !== field) : [...s, field]));
  };
  const addCustom = () => {
    const name = normalise(custom);
    if (name && !fields.includes(name)) toggle(name);
    setCustom("");
  };
  const useDemoUser = async () => {
    const accounts = await wallet.provider.send("eth_accounts", []);
    setPrincipal(ethers.getAddress(accounts[1]));
  };

  const seconds = Math.round(Number(amount) * UNITS[unit]);
  // Hospital requests: until the contract stores it separately, the patient category travels as
  // "<purpose>|<patient category>". Other organisations: the purpose key on its own.
  const fullCategory = hospital ? `${category || "other"}|${patientCat}` : category || "other";
  const request = { sector, purposeCategory: fullCategory, purpose: purpose.trim(), dataFields: fields, durationSeconds: seconds };

  function validate() {
    if (!ethers.isAddress(principal)) return `Enter the ${person}'s wallet address (0x…).`;
    if (!purpose.trim()) return "Describe the purpose in plain language.";
    if (fields.length === 0) return "Select at least one data item.";
    if (fields.length > 32) return "A request can list at most 32 data items.";
    if (!(seconds >= 60 && seconds <= 365 * 86400)) return "The access period must be between 1 minute and 365 days.";
    return "";
  }

  async function check() {
    const problem = validate();
    if (problem) return setError(problem);
    setError("");
    setBusy("Checking…");
    try {
      setPreview((await api.analyze(request)).report);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy("");
    }
  }

  async function send(e) {
    e.preventDefault();
    const problem = validate();
    if (problem) return setError(problem);
    setError("");
    setBusy("Sending request…");
    try {
      await (await contract.requestConsent(principal, fullCategory, purpose.trim(), fields, seconds)).wait();
      setFields([]);
      setPurpose("");
      setPreview(null);
      onDone();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy("");
    }
  }

  return (
    <form className="panel" onSubmit={send}>
      <h2>Request data from a {person}</h2>

      <div className="form-grid">
        <label htmlFor="req-principal">{hospital ? "Patient" : "User"}'s wallet address</label>
        <div className="row">
          <input
            id="req-principal"
            type="text"
            className="mono"
            placeholder="0x…"
            value={principal}
            onChange={(e) => setPrincipal(e.target.value.trim())}
          />
          {wallet.mode === "demo" && (
            <button type="button" className="btn btn-quiet" onClick={useDemoUser}>
              Use demo user
            </button>
          )}
        </div>

        <label htmlFor="req-sector">Organisation type</label>
        <select
          id="req-sector"
          value={sector}
          onChange={(e) => {
            setSector(e.target.value);
            setCategory("");
            setFields([]);
            setPreview(null);
          }}
        >
          {(catalog?.sectors || [{ sector: "hospital", label: "Hospital" }]).map((s) => (
            <option key={s.sector} value={s.sector}>
              {s.label}
            </option>
          ))}
        </select>

        <label htmlFor="req-category">Purpose category</label>
        <select
          id="req-category"
          value={category}
          onChange={(e) => {
            setCategory(e.target.value);
            setPreview(null);
          }}
        >
          <option value="">Other / not listed</option>
          {purposes.map((p) => (
            <option key={p.category} value={p.category}>
              {p.requester_role_label ? `${p.label} (${p.requester_role_label})` : p.label}
            </option>
          ))}
        </select>

        {hospital && (
          <>
            <label htmlFor="req-patient">Patient category</label>
            <select
              id="req-patient"
              value={patientCat}
              onChange={(e) => {
                setPatientCat(e.target.value);
                setPreview(null);
              }}
            >
              {(catalog?.patient_categories || [{ category: "adult", label: "Adult" }]).map((c) => (
                <option key={c.category} value={c.category}>
                  {c.label}
                </option>
              ))}
            </select>
          </>
        )}

        <label htmlFor="req-purpose">Purpose, in plain language</label>
        <input
          id="req-purpose"
          type="text"
          maxLength={300}
          placeholder={hospital ? "e.g. Cashless claim for hospitalisation due to appendicitis" : "e.g. Job screening for a software developer role"}
          value={purpose}
          onChange={(e) => {
            setPurpose(e.target.value);
            setPreview(null);
          }}
        />

        <label htmlFor="req-amount">Access period</label>
        <div className="row">
          <input
            id="req-amount"
            type="number"
            min="1"
            value={amount}
            onChange={(e) => {
              setAmount(e.target.value);
              setPreview(null);
            }}
          />
          <select aria-label="Unit" value={unit} onChange={(e) => setUnit(e.target.value)}>
            {Object.keys(UNITS).map((u) => (
              <option key={u}>{u}</option>
            ))}
          </select>
        </div>
      </div>

      <fieldset className="picker">
        <legend>Data items ({fields.length} selected)</legend>
        {catalog?.unavailable && (
          <p className="muted">The data catalogue could not be loaded from the AI service. Add items by name below.</p>
        )}
        {groups.map(([group, items]) => (
          <div className="picker-group" key={group}>
            <span className="picker-title">{group.replace(/^./, (c) => c.toUpperCase())}</span>
            <div className="picker-items">
              {items.map((f) => (
                <label key={f.field} className={fields.includes(f.field) ? "pick pick-on" : "pick"}>
                  <input type="checkbox" checked={fields.includes(f.field)} onChange={() => toggle(f.field)} />
                  {f.label}
                </label>
              ))}
            </div>
          </div>
        ))}
        <div className="picker-group">
          <span className="picker-title">Something else</span>
          <div className="picker-items">
            {customFields.map((f) => (
              <label key={f} className="pick pick-on">
                <input type="checkbox" checked onChange={() => toggle(f)} />
                {f.replace(/_/g, " ")}
              </label>
            ))}
            <input
              type="text"
              aria-label="Custom data item"
              placeholder="Name of another data item"
              value={custom}
              onChange={(e) => setCustom(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  addCustom();
                }
              }}
            />
            <button type="button" className="btn btn-quiet" onClick={addCustom} disabled={!custom.trim()}>
              Add item
            </button>
          </div>
        </div>
      </fieldset>

      {preview && (
        <div className="preview">
          <h3>What the user will be told</h3>
          <RiskReport report={preview} />
        </div>
      )}
      {error && <div className="notice notice-bad">{error}</div>}

      <div className="slip-actions">
        <button type="button" className="btn btn-quiet" onClick={check} disabled={Boolean(busy)}>
          {busy === "Checking…" ? busy : "Check for over-collection"}
        </button>
        <button className="btn btn-primary" disabled={Boolean(busy)}>
          {busy === "Sending request…" ? busy : "Send request"}
        </button>
      </div>
    </form>
  );
}

function ReleasedData({ result, fieldLabels }) {
  return (
    <div className="released">
      <p className="released-head">
        Released for: <q>{result.purpose}</q>. Logged on-chain in transaction{" "}
        <span className="mono small">{result.accessTxHash.slice(0, 18)}…</span>
      </p>
      <dl>
        {Object.entries(result.data).map(([field, v]) => (
          <div key={field}>
            <dt>{fieldLabels(field)}</dt>
            <dd>
              {v.type === "file" ? (
                <a href={`data:${v.mime};base64,${v.base64}`} download={v.name}>
                  Download {v.name}
                </a>
              ) : (
                v.value
              )}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function RequestRow({ consent: c, cfg, wallet, fieldLabels, onDone }) {
  const [result, setResult] = useState(null);
  const [denied, setDenied] = useState("");
  const [busy, setBusy] = useState(false);

  async function fetchData() {
    setBusy(true);
    setResult(null);
    setDenied("");
    try {
      setResult(await api.access({ signer: wallet.signer, contract: cfg.address, consentId: c.id }));
    } catch (err) {
      setDenied(errorText(err));
    } finally {
      setBusy(false);
      onDone();
    }
  }

  const declined = c.status === "Granted" ? c.requestedFields.filter((f) => !c.approvedFields.includes(f)) : [];
  return (
    <article className="card">
      <div className="card-main">
        <h3>
          Request #{c.id} to <Address value={c.principal} />
        </h3>
        <p className="purpose">
          <q>{c.purpose}</q>
        </p>
        <FieldList
          fields={c.requestedFields}
          fieldLabels={fieldLabels}
          struck={c.approvedFields.length ? c.requestedFields.filter((f) => !c.approvedFields.includes(f)) : []}
        />
        {declined.length > 0 && <p className="muted small">The user declined: {declined.map(fieldLabels).join(", ")}.</p>}
        <p className="muted small">
          Sent {formatTime(c.requestedAt)} for {formatDuration(c.requestedDuration)}.
          {c.grantedAt ? ` Granted ${formatTime(c.grantedAt)} until ${formatTime(c.expiresAt)}.` : ""}
        </p>
        {result && <ReleasedData result={result} fieldLabels={fieldLabels} />}
        {denied && (
          <div className="notice notice-bad">
            <strong>Access denied.</strong> {denied}
          </div>
        )}
      </div>
      <div className="card-side">
        <StatusBadge status={c.status} />
        {c.status === "Granted" && (
          <span className="countdown">
            <Countdown expiresAt={c.expiresAt} onExpire={onDone} />
          </span>
        )}
        {c.status !== "Requested" && (
          <button className="btn" onClick={fetchData} disabled={busy}>
            {busy ? "Asking gateway…" : "Fetch data"}
          </button>
        )}
      </div>
    </article>
  );
}

export default function OrgView({ cfg, catalog, wallet, contract, fieldLabels }) {
  const [name, setName] = useState(null);
  const [nameTick, setNameTick] = useState(0);
  const { consents, error, refresh } = useConsents(contract, wallet.address, "org");

  useEffect(() => {
    let cancelled = false;
    setName(null);
    contract
      .organisationName(wallet.address)
      .then((n) => !cancelled && setName(n))
      .catch(() => !cancelled && setName(""));
    return () => {
      cancelled = true;
    };
  }, [contract, wallet.address, nameTick]);

  if (name === null) return <p className="muted">Loading…</p>;
  if (name === "") return <Register contract={contract} onDone={() => setNameTick((t) => t + 1)} />;

  return (
    <>
      <p className="whoami">
        Acting as <strong>{name}</strong>
      </p>
      <RequestForm catalog={catalog} wallet={wallet} contract={contract} onDone={refresh} />
      <section>
        <h2>Your requests</h2>
        {error && <div className="notice notice-bad">Could not read the ledger: {error}</div>}
        {consents && consents.length === 0 && <p className="empty">You have not sent any requests yet.</p>}
        {(consents || []).map((c) => (
          <RequestRow key={c.id} consent={c} cfg={cfg} wallet={wallet} fieldLabels={fieldLabels} onDone={refresh} />
        ))}
      </section>
    </>
  );
}
