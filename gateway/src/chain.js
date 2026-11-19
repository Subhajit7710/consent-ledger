// Connection to the ConsentLedger contract.
import fs from "node:fs";
import { ethers } from "ethers";

export const STATUS = ["Requested", "Granted", "Rejected", "Revoked", "Expired"];

export class Chain {
  constructor(config) {
    this.config = config;
    this.loadedMtime = 0;
    this.queue = Promise.resolve(); // serialises gateway transactions (nonce safety)
  }

  /** (Re)loads the deployment file, so a redeploy is picked up without a restart. */
  async ready() {
    if (this.loading) await this.loading.catch(() => {});
    this.loading = this._load();
    try {
      return await this.loading;
    } finally {
      this.loading = null;
    }
  }

  async _load() {
    const { deploymentFile, rpcUrl, gatewayPrivateKey, gatewayAccountIndex } = this.config;
    if (!fs.existsSync(deploymentFile)) {
      const err = new Error(
        `Contract deployment not found at ${deploymentFile}. Start the chain and run "npm run deploy" in blockchain/.`
      );
      err.status = 503;
      throw err;
    }
    const mtime = fs.statSync(deploymentFile).mtimeMs;
    if (mtime === this.loadedMtime) return this;

    this.deployment = JSON.parse(fs.readFileSync(deploymentFile, "utf8"));
    this.provider = new ethers.JsonRpcProvider(rpcUrl, undefined, { cacheTimeout: -1 });
    this.signer = gatewayPrivateKey
      ? new ethers.Wallet(gatewayPrivateKey, this.provider)
      : await this.provider.getSigner(gatewayAccountIndex);
    this.signerAddress = await this.signer.getAddress();
    this.contract = new ethers.Contract(this.deployment.address, this.deployment.abi, this.signer);

    const registered = await this.contract.gateway();
    this.isRegisteredGateway = registered.toLowerCase() === this.signerAddress.toLowerCase();
    this.loadedMtime = mtime;
    return this;
  }

  /** Unique key for a consent across redeployments and networks. */
  consentKey(id) {
    return `${this.deployment.chainId}:${this.deployment.address.toLowerCase()}:${id}`;
  }

  /** Consent record as plain JS values. `status` already has automatic expiry applied. */
  async getConsent(id) {
    const c = await this.contract.getConsent(id);
    let status = STATUS[Number(c.status)];
    // The contract applies expiry using block time. Also apply the gateway's own clock, so
    // an idle local chain (no new blocks) can never keep an expired consent alive.
    if (status === "Granted" && Math.floor(Date.now() / 1000) >= Number(c.expiresAt)) status = "Expired";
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

  /** Sends a gateway transaction and waits for it to be mined, one at a time. */
  send(method, ...args) {
    const run = async () => {
      const tx = await this.contract[method](...args);
      return tx.wait();
    };
    const result = this.queue.then(run, run);
    this.queue = result.catch(() => {});
    return result;
  }
}

/** Text the user's or organisation's wallet signs to prove who is calling the gateway. */
export function uploadMessage({ consentId, contract, payloadHash, time }) {
  return `ConsentLedger upload\nconsent: ${consentId}\ncontract: ${contract.toLowerCase()}\npayload: ${payloadHash}\ntime: ${time}`;
}

export function accessMessage({ consentId, contract, time }) {
  return `ConsentLedger access\nconsent: ${consentId}\ncontract: ${contract.toLowerCase()}\ntime: ${time}`;
}
