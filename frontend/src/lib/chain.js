import { ethers } from "ethers";

export const STATUS = ["Requested", "Granted", "Rejected", "Revoked", "Expired"];
export const ACTIONS = ["Requested", "Granted", "Rejected", "Revoked", "Accessed", "Expired"];

// Accounts of the local Hardhat node used in demo mode (no wallet extension needed).
export const DEMO_ACCOUNTS = [
  { index: 1, label: "User" },
  { index: 2, label: "Organisation A" },
  { index: 3, label: "Organisation B" },
];

export function parseConsent(c) {
  let status = STATUS[Number(c.status)];
  // The contract applies expiry by block time; mirror it with the local clock between blocks.
  if (status === "Granted" && Date.now() / 1000 >= Number(c.expiresAt)) status = "Expired";
  return {
    id: Number(c.id),
    principal: c.principal,
    fiduciary: c.fiduciary,
    purposeCategory: c.purposeCategory,
    purpose: c.purpose,
    requestedFields: [...c.requestedFields],
    approvedFields: [...c.approvedFields],
    requestedDuration: Number(c.requestedDuration),
    requestedAt: Number(c.requestedAt),
    grantedAt: Number(c.grantedAt),
    expiresAt: Number(c.expiresAt),
    closedAt: Number(c.closedAt),
    status,
    dataCid: c.dataCid,
    aiReportHash: c.aiReportHash,
    aiRiskScore: Number(c.aiRiskScore),
    accessCount: Number(c.accessCount),
  };
}

/** Demo mode: sign with an unlocked account of the local Hardhat node. */
export async function connectDemo(cfg, index) {
  if (!cfg.rpcUrl) throw new Error("Demo accounts only work with a local chain. Use MetaMask instead.");
  const provider = new ethers.JsonRpcProvider(cfg.rpcUrl, undefined, { cacheTimeout: -1 });
  const signer = await provider.getSigner(index);
  return { mode: "demo", index, provider, signer, address: await signer.getAddress() };
}

/** MetaMask mode: the extension holds the key and shows each transaction for approval. */
export async function connectMetaMask(cfg) {
  if (!window.ethereum) throw new Error("MetaMask is not installed in this browser.");
  const provider = new ethers.BrowserProvider(window.ethereum);
  await provider.send("eth_requestAccounts", []);
  const chainHex = "0x" + cfg.chainId.toString(16);
  const current = await provider.send("eth_chainId", []);
  if (current !== chainHex) {
    try {
      await provider.send("wallet_switchEthereumChain", [{ chainId: chainHex }]);
    } catch (err) {
      if (cfg.chainId !== 31337) throw new Error(`Switch MetaMask to chain ${cfg.chainId} and reconnect.`);
      await provider.send("wallet_addEthereumChain", [
        {
          chainId: chainHex,
          chainName: "Hardhat Local",
          rpcUrls: [cfg.rpcUrl || "http://127.0.0.1:8545"],
          nativeCurrency: { name: "Ether", symbol: "ETH", decimals: 18 },
        },
      ]);
    }
  }
  const fresh = new ethers.BrowserProvider(window.ethereum);
  const signer = await fresh.getSigner();
  return { mode: "metamask", provider: fresh, signer, address: await signer.getAddress() };
}

/** Recomputes the audit hash chain from events. Returns the entries and where (if anywhere) it breaks. */
export async function loadAuditTrail(contract, fromBlock = 0) {
  const events = await contract.queryFilter(contract.filters.AuditEntry(), fromBlock);
  const coder = ethers.AbiCoder.defaultAbiCoder();
  let prev = ethers.ZeroHash;
  let brokenAt = null;
  const entries = events.map((e) => {
    const { seq, consentId, action, actor, timestamp, prevHash, entryHash } = e.args;
    const expected = ethers.keccak256(
      coder.encode(
        ["bytes32", "uint256", "uint256", "uint8", "address", "uint64"],
        [prev, seq, consentId, action, actor, timestamp]
      )
    );
    const valid = prevHash === prev && entryHash === expected;
    if (!valid && brokenAt === null) brokenAt = Number(seq);
    prev = entryHash;
    return {
      seq: Number(seq),
      consentId: Number(consentId),
      action: ACTIONS[Number(action)],
      actor,
      timestamp: Number(timestamp),
      entryHash,
      txHash: e.transactionHash,
      valid,
    };
  });
  const head = await contract.auditHead();
  const count = Number(await contract.auditCount());
  return { entries, brokenAt, headMatches: head === prev && count === entries.length, head };
}

export function errorText(err) {
  if (err?.code === "ACTION_REJECTED") return "You cancelled the request in your wallet.";
  return err?.reason || err?.shortMessage || err?.info?.error?.message || err?.message || String(err);
}

export const short = (value, head = 6, tail = 4) =>
  value && value.length > head + tail + 2 ? `${value.slice(0, head)}…${value.slice(-tail)}` : value;

export function formatDuration(seconds) {
  if (seconds <= 0) return "0 minutes";
  const units = [
    ["day", 86400],
    ["hour", 3600],
    ["minute", 60],
  ];
  for (const [name, size] of units) {
    if (seconds >= size) {
      const n = Math.round((seconds / size) * 10) / 10;
      return `${n} ${name}${n === 1 ? "" : "s"}`;
    }
  }
  return `${seconds} seconds`;
}

export function formatTime(unixSeconds) {
  if (!unixSeconds) return "";
  return new Date(unixSeconds * 1000).toLocaleString(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}
