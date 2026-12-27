// End-to-end check of the whole system against a local Hardhat node.
//
// Needs all three services running (chain + deployed contract, AI service, gateway):
//     npm run e2e
//
// It plays a hospital story (an insurer asking a patient for records for a cashless claim)
// from start to finish and checks every claim the
// project makes: AI warning, purpose-bound grant, gateway-enforced access, revocation,
// automatic expiry, key destruction and a verifiable audit trail.
import assert from "node:assert/strict";
import { ethers } from "ethers";
import { accessMessage, uploadMessage } from "../src/chain.js";
import { sha256Hex } from "../src/crypto.js";

const GATEWAY = process.env.GATEWAY_URL || "http://127.0.0.1:4000";
const DAY = 86400;

let passed = 0;
const gas = {};
function check(name, condition, detail = "") {
  assert.ok(condition, `FAILED: ${name} ${detail}`);
  passed += 1;
  console.log(`  ok  ${name}`);
}
async function api(path, body) {
  const res = await fetch(`${GATEWAY}${path}`, {
    method: body ? "POST" : "GET",
    headers: body ? { "content-type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  return { status: res.status, body: await res.json() };
}
async function mined(label, txPromise) {
  const receipt = await (await txPromise).wait();
  (gas[label] ||= []).push(Number(receipt.gasUsed));
  return receipt;
}
const nowSeconds = () => Math.floor(Date.now() / 1000);
// "<purpose>|<patient category>" until the contract stores the patient category separately
const CATEGORY = "cashless_claim|adult";
const PURPOSE = "Cashless claim for hospitalisation due to appendicitis";

// ----------------------------------------------------------------- set-up
const health = (await api("/health")).body;
assert.ok(health.chain?.connected, "Gateway cannot reach the chain. Is the Hardhat node running and the contract deployed?");
assert.equal(health.ai?.status, "ok", "Gateway cannot reach the AI service on port 8000.");

const cfg = (await api("/config")).body;
const provider = new ethers.JsonRpcProvider(cfg.rpcUrl, undefined, { cacheTimeout: -1 });
const [patient, insurer, otherOrg] = await Promise.all([1, 2, 3].map((i) => provider.getSigner(i)));
const ledger = new ethers.Contract(cfg.address, cfg.abi, provider);
const asPatient = ledger.connect(patient);
const asInsurer = ledger.connect(insurer);

async function access(signer, consentId, { time = nowSeconds(), contract = cfg.address } = {}) {
  const signature = await signer.signMessage(accessMessage({ consentId, contract, time }));
  return api("/access", { consentId, time, signature });
}
async function upload(signer, consentId, data) {
  const payload = JSON.stringify(data);
  const time = nowSeconds();
  const signature = await signer.signMessage(
    uploadMessage({ consentId, contract: cfg.address, payloadHash: sha256Hex(payload), time })
  );
  return api("/vault", { consentId, payload, time, signature });
}
async function request(fields, duration) {
  await mined(
    "requestConsent",
    asInsurer.requestConsent(patient.address, CATEGORY, PURPOSE, fields, duration)
  );
  return Number(await ledger.consentCount());
}

console.log(`Contract ${cfg.address} on chain ${cfg.chainId}; storage: ${health.storage}\n`);

// ------------------------------------------------- 1. request + AI warning
console.log("1. Insurer requests patient records for a cashless claim; AI checks the request");
if (!(await ledger.organisationName(insurer.address))) {
  await mined("registerOrganisation", asInsurer.registerOrganisation("CarePlus Health Insurance TPA"));
}
const requested = ["full_name", "insurance_policy_details", "current_diagnosis", "discharge_summary", "hiv_status", "mental_health_records"];
const id = await request(requested, 30 * DAY);
const analysis = (
  await api("/analyze", {
    purposeCategory: CATEGORY,
    purpose: PURPOSE,
    dataFields: requested,
    durationSeconds: 30 * DAY,
  })
).body;
check("AI marks HIV status and mental health records as not required",
  ["hiv_status", "mental_health_records"].every((f) => analysis.report.not_required_fields.includes(f)));
check("AI rates the request high risk", analysis.report.risk_level === "high", `(score ${analysis.report.risk_score})`);
check("AI keeps the diagnosis and discharge summary",
  ["current_diagnosis", "discharge_summary"].every((f) => analysis.report.minimum_necessary_fields.includes(f)));
check("AI reports over-collection for the hospital request",
  analysis.report.sector === "hospital" && analysis.report.overcollection.detected === true);
const general = (
  await api("/analyze", {
    purposeCategory: "job_screening",
    purpose: "Job screening for a software developer role",
    dataFields: ["full_name", "resume", "marksheet", "medical_records"],
    durationSeconds: 30 * DAY,
  })
).body;
check("general over-collection detector flags medical records in a job application",
  general.report.sector === "general" && general.report.not_required_fields.join() === "medical_records" &&
    general.report.overcollection.detected === true);

// ------------------------------------------ 2. user grants a reduced scope
console.log("\n2. Patient drops the fields marked not required, uploads data, grants consent");
const summaryBytes = Buffer.from("%PDF-1.4 sample discharge summary: laparoscopic appendectomy");
const data = {
  full_name: { type: "text", value: "Asha Verma" },
  insurance_policy_details: { type: "text", value: "Policy HX-2201-778" },
  current_diagnosis: { type: "text", value: "Acute appendicitis" },
  discharge_summary: { type: "file", name: "discharge_summary.pdf", mime: "application/pdf", base64: summaryBytes.toString("base64") },
};
const approved = Object.keys(data);

const strangerUpload = await upload(insurer, id, data);
check("gateway refuses an upload signed by someone else", strangerUpload.status === 403);
const extraField = await upload(patient, id, { ...data, pan_number: { type: "text", value: "ABCDE1234F" } });
check("gateway refuses data for a field that was never requested", extraField.status === 400);

const vault = await upload(patient, id, data);
check("data encrypted and stored, CID returned", vault.status === 200 && vault.body.cid.startsWith("baf"), JSON.stringify(vault.body));

const early = await access(insurer, id);
check("no access before consent is granted", early.status === 403 && early.body.consentStatus === "Requested");

await mined(
  "grantConsent",
  asPatient.grantConsent(id, approved, 30 * DAY, vault.body.cid, analysis.reportHash, analysis.report.risk_score)
);
const onChain = await ledger.getConsent(id);
check("consent recorded on-chain with approved fields only", [...onChain.approvedFields].join() === approved.join());
check("no personal data on-chain, only the CID", onChain.dataCid === vault.body.cid && !JSON.stringify(onChain, (_, v) => (typeof v === "bigint" ? v.toString() : v)).includes("Asha"));

// ------------------------------------------------------ 3. gated release
console.log("\n3. Insurer fetches the data through the gateway");
const ok = await access(insurer, id);
check("release succeeds while consent is valid", ok.status === 200, JSON.stringify(ok.body));
check("only approved fields are released", Object.keys(ok.body.data).sort().join() === [...approved].sort().join());
check("file content survives encryption round trip", Buffer.from(ok.body.data.discharge_summary.base64, "base64").equals(summaryBytes));
check("release is logged on-chain", Number((await ledger.getConsent(id)).accessCount) === 1 && ok.body.accessTxHash.startsWith("0x"));

const wrongOrg = await access(otherOrg, id);
check("a different organisation is refused", wrongOrg.status === 403);
const stale = await access(insurer, id, { time: nowSeconds() - 3600 });
check("an old signed request is refused", stale.status === 401);
const forged = await api("/access", { consentId: id, time: nowSeconds(), signature: "0x" + "11".repeat(65) });
check("a forged signature is refused", forged.status === 401 || forged.status === 403);

// ----------------------------------------------------------- 4. revocation
console.log("\n4. Patient revokes consent");
await mined("revokeConsent", asPatient.revokeConsent(id));
const afterRevoke = await access(insurer, id);
check("access stops immediately after revocation", afterRevoke.status === 403 && afterRevoke.body.consentStatus === "Revoked");
const sweep1 = (await api("/sweep", {})).body.actions;
check("gateway destroys the data key after revocation", sweep1.some((a) => a.consentId === id && a.action === "key destroyed"));

// ------------------------------------------------------ 5. automatic expiry
console.log("\n5. A second consent expires on its own");
const id2 = await request(["full_name", "current_diagnosis"], 3600);
const data2 = { full_name: { type: "text", value: "Asha Verma" }, current_diagnosis: { type: "text", value: "Acute appendicitis" } };
const vault2 = await upload(patient, id2, data2);
await mined("grantConsent", asPatient.grantConsent(id2, Object.keys(data2), 1800, vault2.body.cid, ethers.ZeroHash, 0));
check("access works inside the period", (await access(insurer, id2)).status === 200);
// Local chain only: jump past the 30-minute period. The snapshot lets us put the chain's
// clock back afterwards, so the node stays usable for a live demo.
const snapshot = await provider.send("evm_snapshot", []);
await provider.send("evm_increaseTime", [1801]);
await provider.send("evm_mine", []);
check("contract reports the consent invalid with no transaction sent", (await ledger.isConsentValid(id2)) === false);
const afterExpiry = await access(insurer, id2);
check("access stops after the period ends", afterExpiry.status === 403 && afterExpiry.body.consentStatus === "Expired");
const sweep2 = (await api("/sweep", {})).body.actions;
check("gateway destroys the key and records the expiry on-chain", sweep2.some((a) => a.consentId === id2 && a.action === "expiry recorded on-chain"));
await provider.send("evm_revert", [snapshot]);
await mined("revokeConsent", asPatient.revokeConsent(id2)); // tidy up: consent 2 is live again after the rewind

// --------------------------------------------------------------- 6. reject
console.log("\n6. A third request is rejected");
const id3 = await request(["full_name", "hiv_status"], DAY);
await mined("rejectConsent", asPatient.rejectConsent(id3));
check("no access to a rejected request", (await access(insurer, id3)).status === 403);

// ---------------------------------------------------------------- 7. audit
console.log("\n7. Audit trail");
const entries = await ledger.queryFilter(ledger.filters.AuditEntry(), 0);
const coder = ethers.AbiCoder.defaultAbiCoder();
let prev = ethers.ZeroHash;
for (const e of entries) {
  const { seq, consentId, action, actor, timestamp, prevHash, entryHash } = e.args;
  assert.equal(prevHash, prev);
  prev = ethers.keccak256(
    coder.encode(["bytes32", "uint256", "uint256", "uint8", "address", "uint64"], [prevHash, seq, consentId, action, actor, timestamp])
  );
  assert.equal(entryHash, prev);
}
check(`hash chain of ${entries.length} audit entries verifies and matches the contract head`, prev === (await ledger.auditHead()));
const ACTIONS = ["Requested", "Granted", "Rejected", "Revoked", "Accessed", "Expired"];
const timeline = entries.filter((e) => Number(e.args.consentId) === id).map((e) => ACTIONS[Number(e.args.action)]);
check("timeline of consent 1 is Requested, Granted, Accessed, Revoked", timeline.join() === "Requested,Granted,Accessed,Revoked", timeline.join());
const stored = (await api(`/reports/${onChain.aiReportHash}`)).body;
check("the AI report the user saw can be re-verified against the on-chain hash", stored.hashMatches === true && stored.report.risk_score === Number(onChain.aiRiskScore));
const log = (await api(`/access-log?consentId=${id}`)).body;
check("gateway logged granted and denied attempts", log.some((r) => r.outcome === "granted") && log.some((r) => r.outcome === "denied"));

// ------------------------------------------------------------ measurements
const drift = (await provider.getBlock("latest")).timestamp - nowSeconds();
check("local chain clock was restored after the expiry test", Math.abs(drift) < 120, `(drift ${drift}s)`);

console.log(`\nAll ${passed} checks passed.\n`);
console.log("Gas used per transaction (average):");
for (const [name, values] of Object.entries(gas)) {
  console.log(`  ${name.padEnd(22)} ${Math.round(values.reduce((a, b) => a + b, 0) / values.length).toLocaleString()}`);
}
const allLog = (await api("/access-log?limit=1000")).body.filter((r) => r.consentCheckMs != null);
const avg = (xs) => (xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(1);
const releases = allLog.filter((r) => r.outcome === "granted");
console.log("\nGateway latency on this machine (local chain):");
console.log(`  on-chain consent check   ${avg(allLog.map((r) => r.consentCheckMs))} ms average over ${allLog.length} requests`);
console.log(`  full release             ${avg(releases.map((r) => r.totalMs))} ms average over ${releases.length} releases (includes the on-chain access log)`);
