import { useCallback, useEffect, useMemo, useState } from "react";
import { ethers } from "ethers";
import { api } from "./lib/api.js";
import { DEMO_ACCOUNTS, connectDemo, connectMetaMask, errorText, short } from "./lib/chain.js";
import UserView from "./components/UserView.jsx";
import OrgView from "./components/OrgView.jsx";
import AuditView from "./components/AuditView.jsx";

const VIEWS = [
  { key: "user", label: "My consents" },
  { key: "org", label: "Organisation" },
  { key: "audit", label: "Audit" },
];

export default function App() {
  const [cfg, setCfg] = useState(null);
  const [catalog, setCatalog] = useState(null);
  const [startupError, setStartupError] = useState("");
  const [wallet, setWallet] = useState(null);
  const [walletError, setWalletError] = useState("");
  const [view, setView] = useState("user");

  const load = useCallback(async () => {
    setStartupError("");
    try {
      const config = await api.config();
      setCfg(config);
      api.catalog().then(setCatalog).catch(() => setCatalog({ fields: [], purposes: [], unavailable: true }));
    } catch (err) {
      setStartupError(errorText(err));
    }
  }, []);
  useEffect(() => {
    load();
  }, [load]);

  const connect = useCallback(
    async (mode, index = 1) => {
      setWalletError("");
      try {
        const w = mode === "metamask" ? await connectMetaMask(cfg) : await connectDemo(cfg, index);
        setWallet(w);
        if (mode === "demo") setView(index === 1 ? "user" : "org");
      } catch (err) {
        setWalletError(errorText(err));
      }
    },
    [cfg]
  );

  // Start in demo mode on a local chain so the app is usable straight away.
  useEffect(() => {
    if (cfg && !wallet && cfg.rpcUrl) connect("demo", 1);
  }, [cfg, wallet, connect]);

  // Follow account changes made inside MetaMask.
  useEffect(() => {
    if (wallet?.mode !== "metamask" || !window.ethereum?.on) return;
    const onChange = () => connect("metamask");
    window.ethereum.on("accountsChanged", onChange);
    window.ethereum.on("chainChanged", onChange);
    return () => {
      window.ethereum.removeListener("accountsChanged", onChange);
      window.ethereum.removeListener("chainChanged", onChange);
    };
  }, [wallet, connect]);

  const contract = useMemo(() => {
    if (!cfg || !wallet) return null;
    return new ethers.Contract(cfg.address, cfg.abi, wallet.signer);
  }, [cfg, wallet]);

  const fieldLabels = useMemo(() => {
    const map = {};
    for (const f of catalog?.fields || []) map[f.field] = f.label;
    return (name) => map[name] || name.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
  }, [catalog]);

  if (startupError) {
    return (
      <main className="shell">
        <div className="notice notice-bad">
          <strong>The app could not start.</strong>
          <p>{startupError}</p>
          <p>
            Three things need to be running: the local chain with the contract deployed, the AI service, and the
            gateway. The README lists the commands.
          </p>
          <button className="btn" onClick={load}>
            Try again
          </button>
        </div>
      </main>
    );
  }
  if (!cfg) return <main className="shell muted">Connecting to the gateway…</main>;

  const shared = { cfg, catalog, wallet, contract, fieldLabels };

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true" />
            Consent Ledger
          </div>
          <nav className="tabs" aria-label="Views">
            {VIEWS.map((v) => (
              <button
                key={v.key}
                className={view === v.key ? "tab tab-on" : "tab"}
                aria-current={view === v.key ? "page" : undefined}
                onClick={() => setView(v.key)}
              >
                {v.label}
              </button>
            ))}
          </nav>
          <div className="wallet">
            <select
              aria-label="Account"
              value={wallet?.mode === "metamask" ? "metamask" : `demo-${wallet?.index ?? 1}`}
              onChange={(e) => {
                const value = e.target.value;
                if (value === "metamask") connect("metamask");
                else connect("demo", Number(value.split("-")[1]));
              }}
            >
              {cfg.rpcUrl &&
                DEMO_ACCOUNTS.map((a) => (
                  <option key={a.index} value={`demo-${a.index}`}>
                    {a.label} (demo account {a.index})
                  </option>
                ))}
              <option value="metamask">MetaMask wallet</option>
            </select>
            <span className="mono address" title={wallet?.address}>
              {wallet ? short(wallet.address) : "not connected"}
            </span>
          </div>
        </div>
      </header>

      <main className="shell">
        {walletError && <div className="notice notice-bad">{walletError}</div>}
        {!wallet && !walletError && <p className="muted">Choose an account to continue.</p>}
        {wallet && contract && view === "user" && <UserView {...shared} />}
        {wallet && contract && view === "org" && <OrgView {...shared} />}
        {wallet && contract && view === "audit" && <AuditView {...shared} />}
      </main>

      <footer className="footer">
        Contract <span className="mono">{short(cfg.address, 8, 6)}</span> on chain {cfg.chainId}. Personal data is
        encrypted off-chain; the chain holds only consent records.
      </footer>
    </>
  );
}
