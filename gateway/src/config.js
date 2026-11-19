import "dotenv/config";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");

export const config = {
  port: Number(process.env.PORT || 4000),

  // Blockchain
  rpcUrl: process.env.RPC_URL || "http://127.0.0.1:8545",
  deploymentFile: path.resolve(root, process.env.DEPLOYMENT_FILE || "../deployments/localhost.json"),
  // Leave GATEWAY_PRIVATE_KEY empty on a local Hardhat node: the gateway then signs with
  // the node's unlocked account #9, the address deploy.js registers as the gateway.
  gatewayPrivateKey: process.env.GATEWAY_PRIVATE_KEY || "",
  gatewayAccountIndex: Number(process.env.GATEWAY_ACCOUNT_INDEX || 9),

  // AI service
  aiUrl: (process.env.AI_URL || "http://127.0.0.1:8000").replace(/\/$/, ""),

  // Storage. Empty IPFS_API_URL = embedded IPFS blockstore on disk (no networking).
  // Set it to a Kubo RPC address (http://127.0.0.1:5001) to use a real IPFS node.
  ipfsApiUrl: (process.env.IPFS_API_URL || "").replace(/\/$/, ""),
  dataDir: path.resolve(root, process.env.DATA_DIR || "data"),

  // 64 hex characters. If empty, a key is generated into data/master.key (development only).
  masterKeyHex: process.env.GATEWAY_MASTER_KEY || "",

  // Signed requests older than this are refused
  signatureMaxAgeSeconds: Number(process.env.SIGNATURE_MAX_AGE_SECONDS || 300),
  // How often expired / revoked consents are swept and their keys destroyed
  sweepIntervalSeconds: Number(process.env.SWEEP_INTERVAL_SECONDS || 30),
  maxUploadBytes: Number(process.env.MAX_UPLOAD_BYTES || 10 * 1024 * 1024),
};
