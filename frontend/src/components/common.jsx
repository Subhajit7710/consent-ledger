import { useEffect, useState } from "react";
import { formatDuration, parseConsent, short } from "../lib/chain.js";

export function StatusBadge({ status }) {
  return <span className={`badge badge-${status.toLowerCase()}`}>{status}</span>;
}

export function Address({ value, name }) {
  return (
    <span title={value}>
      {name ? <strong>{name}</strong> : null}
      {name ? " " : null}
      <span className="mono small">{short(value)}</span>
    </span>
  );
}

/** Live "time left" for a granted consent. Calls onExpire once when it reaches zero. */
export function Countdown({ expiresAt, onExpire }) {
  const [left, setLeft] = useState(() => expiresAt - Math.floor(Date.now() / 1000));
  useEffect(() => {
    const timer = setInterval(() => {
      const remaining = expiresAt - Math.floor(Date.now() / 1000);
      setLeft(remaining);
      if (remaining <= 0) {
        clearInterval(timer);
        onExpire?.();
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [expiresAt, onExpire]);
  if (left <= 0) return <span>ended</span>;
  if (left < 120) return <span>{left} seconds left</span>;
  return <span>{formatDuration(left)} left</span>;
}

/** Loads the connected account's consents (as user or as organisation) and keeps them fresh. */
export function useConsents(contract, address, role) {
  const [consents, setConsents] = useState(null);
  const [orgNames, setOrgNames] = useState({});
  const [error, setError] = useState("");
  const [tick, setTick] = useState(0);
  const refresh = () => setTick((t) => t + 1);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const ids =
          role === "user"
            ? await contract.getConsentIdsByPrincipal(address)
            : await contract.getConsentIdsByFiduciary(address);
        const list = (await Promise.all(ids.map((id) => contract.getConsent(id)))).map(parseConsent).reverse();
        const names = {};
        await Promise.all(
          [...new Set(list.map((c) => c.fiduciary))].map(async (f) => {
            names[f] = await contract.organisationName(f);
          })
        );
        if (!cancelled) {
          setConsents(list);
          setOrgNames(names);
          setError("");
        }
      } catch (err) {
        if (!cancelled) setError(err.shortMessage || err.message);
      }
    }
    load();
    const timer = setInterval(load, 5000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [contract, address, role, tick]);

  return { consents, orgNames, error, refresh };
}

export function FieldList({ fields, fieldLabels, struck = [] }) {
  return (
    <ul className="chips">
      {fields.map((f) => (
        <li key={f} className={struck.includes(f) ? "chip chip-struck" : "chip"}>
          {fieldLabels(f)}
        </li>
      ))}
    </ul>
  );
}
