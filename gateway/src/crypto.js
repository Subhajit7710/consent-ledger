// AES-256-GCM helpers. Each consent gets its own random data key; data keys are stored
// wrapped (encrypted) under the gateway's master key. Destroying a data key makes the
// ciphertext on IPFS permanently unreadable ("crypto-shredding").
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

const MAGIC = Buffer.from("CLG1"); // envelope format marker
const IV_BYTES = 12;
const TAG_BYTES = 16;

export function loadMasterKey(masterKeyHex, dataDir) {
  if (masterKeyHex) {
    const key = Buffer.from(masterKeyHex.replace(/^0x/, ""), "hex");
    if (key.length !== 32) throw new Error("GATEWAY_MASTER_KEY must be 64 hex characters (32 bytes)");
    return { key, generated: false };
  }
  const file = path.join(dataDir, "master.key");
  if (fs.existsSync(file)) {
    return { key: Buffer.from(fs.readFileSync(file, "utf8").trim(), "hex"), generated: true };
  }
  const key = crypto.randomBytes(32);
  fs.mkdirSync(dataDir, { recursive: true });
  fs.writeFileSync(file, key.toString("hex"), { mode: 0o600 });
  return { key, generated: true };
}

export function newDataKey() {
  return crypto.randomBytes(32);
}

/** Encrypts `plaintext`; `aad` (e.g. the consent id) is authenticated but not encrypted. */
export function encrypt(key, plaintext, aad) {
  const iv = crypto.randomBytes(IV_BYTES);
  const cipher = crypto.createCipheriv("aes-256-gcm", key, iv);
  cipher.setAAD(Buffer.from(aad));
  const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  return Buffer.concat([MAGIC, iv, cipher.getAuthTag(), ciphertext]);
}

/** Throws if the key, the data or the `aad` is wrong or has been tampered with. */
export function decrypt(key, envelope, aad) {
  if (envelope.length < MAGIC.length + IV_BYTES + TAG_BYTES || !envelope.subarray(0, 4).equals(MAGIC)) {
    throw new Error("Not a ConsentLedger envelope");
  }
  const iv = envelope.subarray(4, 4 + IV_BYTES);
  const tag = envelope.subarray(4 + IV_BYTES, 4 + IV_BYTES + TAG_BYTES);
  const ciphertext = envelope.subarray(4 + IV_BYTES + TAG_BYTES);
  const decipher = crypto.createDecipheriv("aes-256-gcm", key, iv);
  decipher.setAAD(Buffer.from(aad));
  decipher.setAuthTag(tag);
  return Buffer.concat([decipher.update(ciphertext), decipher.final()]);
}

export function wrapKey(masterKey, dataKey, aad) {
  return encrypt(masterKey, dataKey, aad).toString("base64");
}

export function unwrapKey(masterKey, wrapped, aad) {
  return decrypt(masterKey, Buffer.from(wrapped, "base64"), aad);
}

export function sha256Hex(text) {
  return crypto.createHash("sha256").update(text, "utf8").digest("hex");
}
