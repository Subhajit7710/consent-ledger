// Small file-backed stores. JSON files keep the prototype dependency-free; swap in
// SQLite or another database if you need concurrency or larger volumes.
import fs from "node:fs";
import path from "node:path";

function readJson(file, fallback) {
  try {
    return JSON.parse(fs.readFileSync(file, "utf8"));
  } catch {
    return fallback;
  }
}

function writeJsonAtomic(file, value) {
  const tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(value, null, 2));
  fs.renameSync(tmp, file);
}

/** Wrapped data keys, one per consent: { [consentKey]: { cid, wrappedKey, fields, createdAt } } */
export class KeyStore {
  constructor(dataDir) {
    fs.mkdirSync(dataDir, { recursive: true });
    this.file = path.join(dataDir, "keystore.json");
    this.entries = readJson(this.file, {});
  }
  get(key) {
    return this.entries[key];
  }
  put(key, entry) {
    this.entries[key] = entry;
    writeJsonAtomic(this.file, this.entries);
  }
  /** Destroys the key. The ciphertext on IPFS can no longer be decrypted by anyone. */
  shred(key) {
    if (!(key in this.entries)) return false;
    delete this.entries[key];
    writeJsonAtomic(this.file, this.entries);
    return true;
  }
  keys() {
    return Object.keys(this.entries);
  }
}

/** The exact AI reports users were shown, stored by hash so an auditor can re-verify them. */
export class ReportStore {
  constructor(dataDir) {
    this.dir = path.join(dataDir, "reports");
    fs.mkdirSync(this.dir, { recursive: true });
  }
  put(hash, reportJson) {
    fs.writeFileSync(path.join(this.dir, `${hash}.json`), reportJson);
  }
  get(hash) {
    if (!/^0x[0-9a-f]{64}$/.test(hash)) return null;
    const file = path.join(this.dir, `${hash}.json`);
    return fs.existsSync(file) ? fs.readFileSync(file, "utf8") : null;
  }
}

/** Append-only log of every access attempt, granted or denied (one JSON object per line). */
export class AccessLog {
  constructor(dataDir) {
    fs.mkdirSync(dataDir, { recursive: true });
    this.file = path.join(dataDir, "access-log.jsonl");
  }
  append(entry) {
    fs.appendFileSync(this.file, JSON.stringify({ time: new Date().toISOString(), ...entry }) + "\n");
  }
  read({ consentId, limit = 200 } = {}) {
    if (!fs.existsSync(this.file)) return [];
    const rows = fs
      .readFileSync(this.file, "utf8")
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line));
    const filtered = consentId ? rows.filter((r) => String(r.consentId) === String(consentId)) : rows;
    return filtered.slice(-limit);
  }
}
