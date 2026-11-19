// Calls to the gateway. The gateway also proxies the AI service, so the browser talks to one backend.
const GATEWAY = (import.meta.env.VITE_GATEWAY_URL || "http://127.0.0.1:4000").replace(/\/$/, "");

async function call(path, body) {
  let res;
  try {
    res = await fetch(`${GATEWAY}${path}`, {
      method: body ? "POST" : "GET",
      headers: body ? { "content-type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error(`Gateway is not reachable at ${GATEWAY}. Start it with "npm start" in the gateway folder.`);
  }
  const json = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(json.error || `Gateway returned ${res.status}`);
    err.status = res.status;
    err.body = json;
    throw err;
  }
  return json;
}

const nowSeconds = () => Math.floor(Date.now() / 1000);

async function sha256Hex(text) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// These two message formats must match gateway/src/chain.js
const uploadMessage = ({ consentId, contract, payloadHash, time }) =>
  `ConsentLedger upload\nconsent: ${consentId}\ncontract: ${contract.toLowerCase()}\npayload: ${payloadHash}\ntime: ${time}`;
const accessMessage = ({ consentId, contract, time }) =>
  `ConsentLedger access\nconsent: ${consentId}\ncontract: ${contract.toLowerCase()}\ntime: ${time}`;

export const api = {
  gatewayUrl: GATEWAY,
  config: () => call("/config"),
  catalog: () => call("/catalog"),
  metrics: () => call("/metrics"),
  health: () => call("/health"),
  analyze: (request) => call("/analyze", request),
  report: (hash) => call(`/reports/${hash}`),
  accessLog: (consentId) => call(`/access-log?consentId=${consentId}`),
  sweep: () => call("/sweep", {}),

  /** Encrypts and stores the user's data for a pending request. Returns { cid }. */
  async upload({ signer, contract, consentId, data }) {
    const payload = JSON.stringify(data);
    const time = nowSeconds();
    const message = uploadMessage({ consentId, contract, payloadHash: await sha256Hex(payload), time });
    const signature = await signer.signMessage(message);
    return call("/vault", { consentId, payload, time, signature });
  },

  /** Asks the gateway to release data. Throws with the gateway's reason if consent is not valid. */
  async access({ signer, contract, consentId }) {
    const time = nowSeconds();
    const signature = await signer.signMessage(accessMessage({ consentId, contract, time }));
    return call("/access", { consentId, time, signature });
  },
};
