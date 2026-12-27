// Access gateway.
//
// The gateway is the only component that can decrypt stored data, and it releases data
// only after the smart contract confirms that consent is currently valid for the caller.
//
//   GET  /health          status of chain, storage and AI service
//   GET  /config          contract address + ABI (the frontend reads this)
//   GET  /catalog         data-field taxonomy and purpose categories (from the AI service)
//   POST /analyze         AI over-collection report for a request; stored by hash
//   GET  /reports/:hash   the exact report a user was shown (for audit)
//   GET  /metrics         model evaluation results (from the AI service)
//   POST /vault           user uploads the approved data: encrypted, stored on IPFS -> CID
//   POST /access          organisation asks for the data: released only if consent is valid
//   GET  /access-log      every access attempt, granted or denied
//   POST /sweep           destroy keys of revoked / expired consents now
import cors from "cors";
import express from "express";
import { ethers } from "ethers";

import { Chain, accessMessage, uploadMessage } from "./chain.js";
import { config } from "./config.js";
import { decrypt, encrypt, loadMasterKey, newDataKey, sha256Hex, unwrapKey, wrapKey } from "./crypto.js";
import { createStore } from "./ipfs.js";
import { AccessLog, KeyStore, ReportStore } from "./store.js";

const chain = new Chain(config);
const master = loadMasterKey(config.masterKeyHex, config.dataDir);
const keystore = new KeyStore(config.dataDir);
const reports = new ReportStore(config.dataDir);
const accessLog = new AccessLog(config.dataDir);
const ipfs = await createStore(config);

const app = express();
app.use(cors());
app.use(express.json({ limit: Math.ceil(config.maxUploadBytes * 1.5) }));

class HttpError extends Error {
  constructor(status, message, extra = {}) {
    super(message);
    this.status = status;
    this.extra = extra;
  }
}
const route = (handler) => (req, res, next) => handler(req, res).catch(next);
const now = () => Math.floor(Date.now() / 1000);

function requireFreshTime(time) {
  if (!Number.isInteger(time) || Math.abs(now() - time) > config.signatureMaxAgeSeconds) {
    throw new HttpError(401, "Signed request is too old or has a bad timestamp. Check your clock and retry.");
  }
}

function recover(message, signature) {
  try {
    return ethers.verifyMessage(message, signature);
  } catch {
    throw new HttpError(401, "Invalid signature");
  }
}

function parseConsentId(value) {
  const id = Number(value);
  if (!Number.isInteger(id) || id <= 0) throw new HttpError(400, "consentId must be a positive integer");
  return id;
}

async function loadConsent(id) {
  try {
    return await chain.getConsent(id);
  } catch (err) {
    if (String(err?.reason || err?.message).includes("Unknown consent")) {
      throw new HttpError(404, `Consent ${id} does not exist`);
    }
    throw err;
  }
}

async function ai(pathname, options) {
  let res;
  try {
    res = await fetch(`${config.aiUrl}${pathname}`, options);
  } catch {
    throw new HttpError(503, `AI service is not reachable at ${config.aiUrl}`);
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new HttpError(res.status === 422 ? 400 : 502, "AI service rejected the request", { detail: body });
  return body;
}

// ------------------------------------------------------------------ status

app.get(
  "/health",
  route(async (_req, res) => {
    const out = { status: "ok", storage: ipfs.mode, masterKey: master.generated ? "generated (dev)" : "from env" };
    try {
      await chain.ready();
      out.chain = {
        connected: true,
        chainId: chain.deployment.chainId,
        contract: chain.deployment.address,
        gatewaySigner: chain.signerAddress,
        signerIsRegisteredGateway: chain.isRegisteredGateway,
        block: await chain.provider.getBlockNumber(),
      };
    } catch (err) {
      out.chain = { connected: false, error: err.message };
    }
    try {
      out.ai = await ai("/health");
    } catch (err) {
      out.ai = { status: "unreachable", error: err.message };
    }
    res.json(out);
  })
);

app.get(
  "/config",
  route(async (_req, res) => {
    await chain.ready();
    const { address, chainId, abi, network, deployBlock } = chain.deployment;
    // The RPC URL is shared only for a local chain: a hosted RPC URL usually embeds an API key.
    const local = /^https?:\/\/(127\.0\.0\.1|localhost)[:/]/.test(config.rpcUrl);
    res.json({
      address,
      chainId,
      abi,
      network,
      deployBlock: deployBlock || 0,
      rpcUrl: local ? config.rpcUrl : null,
      gateway: chain.signerAddress,
    });
  })
);

app.get("/catalog", route(async (_req, res) => res.json(await ai("/catalog"))));
app.get("/metrics", route(async (_req, res) => res.json(await ai("/metrics"))));

// ---------------------------------------------------------------------- AI

app.post(
  "/analyze",
  route(async (req, res) => {
    const { purpose, purposeCategory, requesterRole, patientCategory, sector, dataFields, durationSeconds } = req.body || {};
    const report = await ai("/analyze", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        purpose,
        purpose_category: purposeCategory || null,
        requester_role: requesterRole || null,
        patient_category: patientCategory || null,
        sector: sector || null,
        data_fields: dataFields,
        duration_seconds: durationSeconds || null,
      }),
    });
    // The hash of exactly this text goes on-chain with the consent.
    const reportJson = JSON.stringify(report);
    const reportHash = ethers.keccak256(ethers.toUtf8Bytes(reportJson));
    reports.put(reportHash, reportJson);
    res.json({ report, reportJson, reportHash });
  })
);

app.get(
  "/reports/:hash",
  route(async (req, res) => {
    const reportJson = reports.get(String(req.params.hash).toLowerCase());
    if (!reportJson) throw new HttpError(404, "No report stored under this hash");
    res.json({
      reportHash: req.params.hash.toLowerCase(),
      hashMatches: ethers.keccak256(ethers.toUtf8Bytes(reportJson)) === req.params.hash.toLowerCase(),
      reportJson,
      report: JSON.parse(reportJson),
    });
  })
);

// ------------------------------------------------------------------- vault

// Body: { consentId, payload, time, signature }
//   payload   JSON string: { "<field>": { type: "text", value } | { type: "file", name, mime, base64 } }
//   signature the data principal's signature over uploadMessage(...)
app.post(
  "/vault",
  route(async (req, res) => {
    await chain.ready();
    const { payload, time, signature } = req.body || {};
    const consentId = parseConsentId(req.body?.consentId);
    if (typeof payload !== "string" || !signature) throw new HttpError(400, "payload and signature are required");
    if (Buffer.byteLength(payload) > config.maxUploadBytes) throw new HttpError(413, "Payload too large");
    requireFreshTime(time);

    const consent = await loadConsent(consentId);
    const message = uploadMessage({
      consentId,
      contract: chain.deployment.address,
      payloadHash: sha256Hex(payload),
      time,
    });
    const signer = recover(message, signature);
    if (signer.toLowerCase() !== consent.principal.toLowerCase()) {
      throw new HttpError(403, "Only the data principal of this consent may upload data for it");
    }
    if (consent.status !== "Requested") {
      throw new HttpError(409, `Consent is ${consent.status}; data can only be uploaded while a request is pending`);
    }

    let data;
    try {
      data = JSON.parse(payload);
    } catch {
      throw new HttpError(400, "payload is not valid JSON");
    }
    const fields = Object.keys(data);
    if (fields.length === 0) throw new HttpError(400, "payload has no fields");
    const notRequested = fields.filter((f) => !consent.requestedFields.includes(f));
    if (notRequested.length) {
      throw new HttpError(400, `Fields were not part of the request: ${notRequested.join(", ")}`);
    }

    const key = chain.consentKey(consentId);
    const dataKey = newDataKey();
    const envelope = encrypt(dataKey, Buffer.from(payload, "utf8"), key);
    const cid = await ipfs.add(envelope);
    keystore.put(key, {
      consentId,
      cid,
      fields,
      wrappedKey: wrapKey(master.key, dataKey, key),
      createdAt: now(),
    });
    res.json({ cid, fields, bytes: envelope.length, storage: ipfs.mode });
  })
);

// ------------------------------------------------------------------ access

// Body: { consentId, time, signature }  - signature of the organisation over accessMessage(...)
app.post(
  "/access",
  route(async (req, res) => {
    const started = process.hrtime.bigint();
    await chain.ready();
    const consentId = parseConsentId(req.body?.consentId);
    const { time, signature } = req.body || {};
    let requester = null;
    let checkMs = null;

    const deny = (status, reason, consentStatus) => {
      accessLog.append({ consentId, requester, outcome: "denied", reason, consentStatus, consentCheckMs: checkMs });
      throw new HttpError(status, reason, { consentStatus });
    };

    if (!signature) throw new HttpError(400, "signature is required");
    requireFreshTime(time);
    requester = recover(accessMessage({ consentId, contract: chain.deployment.address, time }), signature);

    // The consent check: one read of the contract.
    const checkStarted = process.hrtime.bigint();
    const consent = await loadConsent(consentId);
    checkMs = Number(process.hrtime.bigint() - checkStarted) / 1e6;

    if (requester.toLowerCase() !== consent.fiduciary.toLowerCase()) {
      deny(403, "This consent was not given to your organisation", consent.status);
    }
    if (consent.status !== "Granted") {
      const why = {
        Requested: "The user has not decided on this request yet",
        Rejected: "The user rejected this request",
        Revoked: "The user has revoked this consent",
        Expired: "The access period has ended",
      }[consent.status];
      deny(403, why, consent.status);
    }
    if (now() >= consent.expiresAt) deny(403, "The access period has ended", "Expired");

    const key = chain.consentKey(consentId);
    const entry = keystore.get(key);
    if (!entry || entry.cid !== consent.dataCid) {
      deny(410, "The data for this consent is not available from this gateway", consent.status);
    }

    const envelope = await ipfs.cat(entry.cid);
    const dataKey = unwrapKey(master.key, entry.wrappedKey, key);
    const all = JSON.parse(decrypt(dataKey, envelope, key).toString("utf8"));
    // Data minimisation: release only the fields the user approved on-chain.
    const data = Object.fromEntries(consent.approvedFields.filter((f) => f in all).map((f) => [f, all[f]]));

    // Record the release on-chain *before* handing the data over. If consent was revoked
    // a moment ago, this transaction reverts and nothing is released.
    let receipt;
    try {
      receipt = await chain.send("logAccess", consentId);
    } catch (err) {
      deny(403, "Consent is no longer valid", "Changed");
    }

    const totalMs = Number(process.hrtime.bigint() - started) / 1e6;
    accessLog.append({
      consentId,
      requester,
      outcome: "granted",
      fields: Object.keys(data),
      txHash: receipt.hash,
      consentCheckMs: checkMs,
      totalMs,
    });
    res.json({
      consentId,
      purposeCategory: consent.purposeCategory,
      purpose: consent.purpose,
      principal: consent.principal,
      approvedFields: consent.approvedFields,
      expiresAt: consent.expiresAt,
      accessTxHash: receipt.hash,
      accessCount: consent.accessCount + 1,
      timing: { consentCheckMs: Number(checkMs.toFixed(2)), totalMs: Number(totalMs.toFixed(2)) },
      data,
    });
  })
);

app.get(
  "/access-log",
  route(async (req, res) => {
    res.json(accessLog.read({ consentId: req.query.consentId, limit: Number(req.query.limit) || 200 }));
  })
);

// ------------------------------------------------------------------- sweep

// Destroys data keys for consents that are over (revoked, rejected, expired), and writes
// expiries into the on-chain audit trail. This is how withdrawal leads to erasure here.
async function sweep() {
  await chain.ready();
  const actions = [];
  const prefix = chain.consentKey("");
  for (const key of keystore.keys()) {
    const entry = keystore.get(key);
    if (!key.startsWith(prefix)) continue; // belongs to another deployment
    let consent;
    try {
      consent = await chain.getConsent(entry.consentId);
    } catch {
      keystore.shred(key);
      actions.push({ consentId: entry.consentId, action: "key destroyed", reason: "consent not found on chain" });
      continue;
    }
    const stale = consent.status === "Requested" && now() - entry.createdAt > 24 * 3600;
    const superseded = consent.status === "Granted" && consent.dataCid !== entry.cid;
    if (["Rejected", "Revoked", "Expired"].includes(consent.status) || stale || superseded) {
      keystore.shred(key);
      actions.push({ consentId: consent.id, action: "key destroyed", reason: consent.status });
      if (consent.status === "Expired" && consent.closedAt === 0) {
        try {
          const receipt = await chain.send("recordExpiry", consent.id);
          actions.push({ consentId: consent.id, action: "expiry recorded on-chain", txHash: receipt.hash });
        } catch {
          /* someone else recorded it first */
        }
      }
    }
  }
  return actions;
}

app.post("/sweep", route(async (_req, res) => res.json({ actions: await sweep() })));

// ------------------------------------------------------------------ errors

app.use((err, _req, res, _next) => {
  const status = err.status || 500;
  if (status >= 500) console.error(err);
  res.status(status).json({ error: err.message || "Internal error", ...(err.extra || {}) });
});

app.listen(config.port, () => {
  console.log(`Gateway listening on http://127.0.0.1:${config.port}`);
  console.log(`  storage:    ${ipfs.mode}${ipfs.mode === "embedded" ? " (local IPFS blockstore, no networking)" : ` at ${config.ipfsApiUrl}`}`);
  console.log(`  chain RPC:  ${config.rpcUrl}`);
  console.log(`  AI service: ${config.aiUrl}`);
  if (master.generated) console.log("  master key: generated into data/master.key (development only)");
  chain
    .ready()
    .then(() => {
      console.log(`  contract:   ${chain.deployment.address} (chain ${chain.deployment.chainId})`);
      if (!chain.isRegisteredGateway) {
        console.warn(`  WARNING: signer ${chain.signerAddress} is not the gateway registered in the contract; releases will fail.`);
      }
    })
    .catch((err) => console.warn(`  chain not ready yet: ${err.message}`));
});

setInterval(() => {
  sweep()
    .then((actions) => actions.forEach((a) => console.log("[sweep]", JSON.stringify(a))))
    .catch(() => {});
}, config.sweepIntervalSeconds * 1000).unref();
