const { expect } = require("chai");
const { ethers } = require("hardhat");
const { time } = require("@nomicfoundation/hardhat-network-helpers");

const Status = { Requested: 0n, Granted: 1n, Rejected: 2n, Revoked: 3n, Expired: 4n };
const HOUR = 3600;
const REPORT_HASH = ethers.keccak256(ethers.toUtf8Bytes("ai-report"));
const CID = "bafkreigh2akiscaildcqabsyg3dfr6chu3fgpregiymsck7e7aqa4s52zy";

describe("ConsentLedger", function () {
  let ledger, owner, user, org, otherOrg, gateway, stranger;

  beforeEach(async function () {
    [owner, user, org, otherOrg, gateway, stranger] = await ethers.getSigners();
    const Ledger = await ethers.getContractFactory("ConsentLedger");
    ledger = await Ledger.deploy(gateway.address);
    await ledger.connect(org).registerOrganisation("QuickLoans Ltd");
  });

  async function request(fields = ["full_name", "pan_number", "contacts_list"], duration = HOUR) {
    await ledger
      .connect(org)
      .requestConsent(user.address, "loan_application", "Assess a personal loan application", fields, duration);
    return await ledger.consentCount();
  }

  async function approve(id, fields = ["full_name", "pan_number"], duration = HOUR) {
    return ledger.connect(user).grantConsent(id, fields, duration, CID, REPORT_HASH, 62);
  }

  describe("requesting", function () {
    it("stores purpose, fields and period, and emits ConsentRequested", async function () {
      await expect(
        ledger
          .connect(org)
          .requestConsent(user.address, "loan_application", "Assess a loan", ["full_name", "pan_number"], HOUR)
      )
        .to.emit(ledger, "ConsentRequested")
        .withArgs(1n, user.address, org.address, "loan_application", "Assess a loan", ["full_name", "pan_number"], HOUR);

      const c = await ledger.getConsent(1);
      expect(c.principal).to.equal(user.address);
      expect(c.fiduciary).to.equal(org.address);
      expect(c.purpose).to.equal("Assess a loan");
      expect([...c.requestedFields]).to.deep.equal(["full_name", "pan_number"]);
      expect(c.requestedDuration).to.equal(BigInt(HOUR));
      expect(c.status).to.equal(Status.Requested);
      expect(await ledger.isConsentValid(1)).to.equal(false);
    });

    it("rejects unregistered organisations", async function () {
      await expect(
        ledger.connect(otherOrg).requestConsent(user.address, "kyc", "KYC", ["full_name"], HOUR)
      ).to.be.revertedWith("Register organisation first");
    });

    it("requires a purpose, at least one field and a sane period", async function () {
      const r = (purpose, fields, duration) =>
        ledger.connect(org).requestConsent(user.address, "kyc", purpose, fields, duration);
      await expect(r("", ["full_name"], HOUR)).to.be.revertedWith("Purpose required");
      await expect(r("KYC", [], HOUR)).to.be.revertedWith("1 to 32 data fields");
      await expect(r("KYC", ["full_name"], 10)).to.be.revertedWith("Duration out of range");
      await expect(r("KYC", ["full_name"], 366 * 24 * HOUR)).to.be.revertedWith("Duration out of range");
      await expect(r("KYC", ["full_name", ""], HOUR)).to.be.revertedWith("Empty field name");
    });

    it("indexes requests by principal and by fiduciary", async function () {
      await request();
      await request(["email"]);
      expect(await ledger.getConsentIdsByPrincipal(user.address)).to.deep.equal([1n, 2n]);
      expect(await ledger.getConsentIdsByFiduciary(org.address)).to.deep.equal([1n, 2n]);
    });
  });

  describe("granting", function () {
    it("lets only the data principal grant", async function () {
      const id = await request();
      await expect(
        ledger.connect(stranger).grantConsent(id, ["full_name"], HOUR, CID, REPORT_HASH, 10)
      ).to.be.revertedWith("Only the data principal");
      await expect(
        ledger.connect(org).grantConsent(id, ["full_name"], HOUR, CID, REPORT_HASH, 10)
      ).to.be.revertedWith("Only the data principal");
    });

    it("records a subset of fields, the CID, the AI report hash and the expiry", async function () {
      const id = await request();
      await approve(id);
      const now = BigInt(await time.latest());
      const c = await ledger.getConsent(id);
      expect(c.status).to.equal(Status.Granted);
      expect([...c.approvedFields]).to.deep.equal(["full_name", "pan_number"]);
      expect(c.dataCid).to.equal(CID);
      expect(c.aiReportHash).to.equal(REPORT_HASH);
      expect(c.aiRiskScore).to.equal(62n);
      expect(c.expiresAt).to.equal(now + BigInt(HOUR));
      expect(await ledger.isConsentValid(id)).to.equal(true);
      expect(await ledger.checkConsent(id, org.address)).to.equal(true);
    });

    it("refuses fields that were never requested, and duplicates", async function () {
      const id = await request();
      await expect(approve(id, ["full_name", "aadhaar_number"])).to.be.revertedWith("Field was not requested");
      await expect(approve(id, ["full_name", "full_name"])).to.be.revertedWith("Field was not requested");
      await expect(approve(id, [])).to.be.revertedWith("Approve at least one field");
    });

    it("lets the user shorten the period but never lengthen it", async function () {
      const id = await request();
      await expect(approve(id, ["full_name"], HOUR + 1)).to.be.revertedWith("Duration exceeds request");
      await approve(id, ["full_name"], HOUR / 2);
      const c = await ledger.getConsent(id);
      expect(c.expiresAt - c.grantedAt).to.equal(BigInt(HOUR / 2));
    });

    it("cannot be granted twice or after rejection", async function () {
      const id = await request();
      await approve(id);
      await expect(approve(id)).to.be.revertedWith("Not awaiting a decision");

      const id2 = await request();
      await expect(ledger.connect(user).rejectConsent(id2)).to.emit(ledger, "ConsentRejected");
      await expect(approve(id2)).to.be.revertedWith("Not awaiting a decision");
      expect((await ledger.getConsent(id2)).status).to.equal(Status.Rejected);
    });
  });

  describe("purpose and party limits", function () {
    it("grants access only to the organisation that made the request", async function () {
      const id = await request();
      await approve(id);
      expect(await ledger.checkConsent(id, org.address)).to.equal(true);
      expect(await ledger.checkConsent(id, otherOrg.address)).to.equal(false);
      expect(await ledger.checkConsent(999, org.address)).to.equal(false);
    });
  });

  describe("revocation", function () {
    it("ends access immediately", async function () {
      const id = await request();
      await approve(id);
      await expect(ledger.connect(user).revokeConsent(id))
        .to.emit(ledger, "ConsentRevoked")
        .withArgs(id, user.address, org.address);
      expect(await ledger.isConsentValid(id)).to.equal(false);
      expect(await ledger.checkConsent(id, org.address)).to.equal(false);
      expect((await ledger.getConsent(id)).status).to.equal(Status.Revoked);
    });

    it("can only be done by the principal, on an active consent", async function () {
      const id = await request();
      await expect(ledger.connect(user).revokeConsent(id)).to.be.revertedWith("Consent is not active");
      await approve(id);
      await expect(ledger.connect(org).revokeConsent(id)).to.be.revertedWith("Only the data principal");
      await ledger.connect(user).revokeConsent(id);
      await expect(ledger.connect(user).revokeConsent(id)).to.be.revertedWith("Consent is not active");
    });
  });

  describe("automatic expiry", function () {
    it("ends access when the period passes, with no transaction", async function () {
      const id = await request();
      await approve(id);
      await time.increase(HOUR - 5);
      expect(await ledger.isConsentValid(id)).to.equal(true);
      await time.increase(10);
      expect(await ledger.isConsentValid(id)).to.equal(false);
      expect(await ledger.checkConsent(id, org.address)).to.equal(false);
      expect(await ledger.effectiveStatus(id)).to.equal(Status.Expired);
      expect((await ledger.getConsent(id)).status).to.equal(Status.Expired);
    });

    it("can be written to the audit trail by anyone, but only after expiry", async function () {
      const id = await request();
      await approve(id);
      await expect(ledger.connect(stranger).recordExpiry(id)).to.be.revertedWith("Not expired yet");
      await time.increase(HOUR + 1);
      await expect(ledger.connect(stranger).recordExpiry(id)).to.emit(ledger, "ConsentExpired");
      await expect(ledger.connect(stranger).recordExpiry(id)).to.be.revertedWith("Consent is not active");
      await expect(ledger.connect(user).revokeConsent(id)).to.be.revertedWith("Consent is not active");
    });

    it("blocks revocation once already expired", async function () {
      const id = await request();
      await approve(id);
      await time.increase(HOUR + 1);
      await expect(ledger.connect(user).revokeConsent(id)).to.be.revertedWith("Consent already expired");
    });
  });

  describe("access logging", function () {
    it("lets only the gateway log a release, and only while consent is valid", async function () {
      const id = await request();
      await expect(ledger.connect(gateway).logAccess(id)).to.be.revertedWith("Consent not valid");
      await approve(id);
      await expect(ledger.connect(org).logAccess(id)).to.be.revertedWith("Only gateway");
      await expect(ledger.connect(gateway).logAccess(id))
        .to.emit(ledger, "DataAccessed")
        .withArgs(id, org.address, 1);
      await ledger.connect(gateway).logAccess(id);
      expect((await ledger.getConsent(id)).accessCount).to.equal(2n);

      await ledger.connect(user).revokeConsent(id);
      await expect(ledger.connect(gateway).logAccess(id)).to.be.revertedWith("Consent not valid");
    });

    it("lets only the owner change the gateway", async function () {
      await expect(ledger.connect(stranger).setGateway(stranger.address)).to.be.revertedWithCustomError(ledger, "OwnableUnauthorizedAccount");
      await ledger.connect(owner).setGateway(stranger.address);
      expect(await ledger.gateway()).to.equal(stranger.address);
    });
  });

  describe("audit trail", function () {
    it("chains every change so the full history can be re-verified from events", async function () {
      const id = await request();
      await approve(id);
      await ledger.connect(gateway).logAccess(id);
      await ledger.connect(user).revokeConsent(id);
      const id2 = await request(["email"]);
      await ledger.connect(user).rejectConsent(id2);

      const entries = await ledger.queryFilter(ledger.filters.AuditEntry());
      expect(entries.length).to.equal(6);
      expect(entries.map((e) => Number(e.args.action))).to.deep.equal([0, 1, 4, 3, 0, 2]);

      const coder = ethers.AbiCoder.defaultAbiCoder();
      let prev = ethers.ZeroHash;
      for (const e of entries) {
        const { seq, consentId, action, actor, timestamp, prevHash, entryHash } = e.args;
        expect(prevHash).to.equal(prev);
        const recomputed = ethers.keccak256(
          coder.encode(
            ["bytes32", "uint256", "uint256", "uint8", "address", "uint64"],
            [prev, seq, consentId, action, actor, timestamp]
          )
        );
        expect(entryHash).to.equal(recomputed);
        prev = entryHash;
      }
      expect(await ledger.auditHead()).to.equal(prev);
      expect(await ledger.auditCount()).to.equal(6n);
    });
  });
});
