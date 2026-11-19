# A Blockchain-Based Data Consent Ledger with AI-Assisted Over-Collection Detection

A working prototype in which users control how organisations access their personal data.

1. An organisation requests specific data, for a stated purpose, for a stated period.
2. An AI model warns the user if the request asks for more than the purpose needs.
3. If the user grants consent, a smart contract records it. The data itself is encrypted
   and stored off-chain on IPFS.
4. A gateway releases the data only while the on-chain consent is valid.
5. The user can revoke at any time, access ends by itself when the period expires, and
   every change stays in a tamper-evident audit trail.

Status: prototype for a final-year project. It is not a registered Consent Manager and
has not had a security audit.

## How the parts fit

```
 Organisation portal ─┐                                   ┌─ User dashboard
                      │            React + ethers.js      │
                      └──────────────┬────────────────────┘
                                     │
          wallet-signed transactions │            HTTP (wallet-signed requests)
                 ┌───────────────────┴───────────┐
                 ▼                               ▼
   ┌───────────────────────────┐      ┌───────────────────────────┐      ┌────────────────────┐
   │ ConsentLedger.sol         │◄─────│ Gateway (Node + Express)  │─────►│ AI service         │
   │ consent terms, expiry,    │ reads│ AES-256-GCM encryption,   │      │ (FastAPI, sklearn) │
   │ revocation, audit chain   │ logs │ consent check, key shred  │      │ rules + TF-IDF/LR  │
   └───────────────────────────┘      └─────────────┬─────────────┘      └────────────────────┘
        Hardhat local chain                         ▼
        (or Sepolia)                     IPFS (encrypted payloads only)
```

| Folder | What it is |
|---|---|
| `blockchain/` | Solidity contract, Hardhat tests, deploy script |
| `ai-service/` | Over-collection detector: knowledge base, dataset generator, training, FastAPI app |
| `gateway/` | Access gateway: encryption, IPFS storage, consent-gated release, end-to-end test |
| `frontend/` | React app: user dashboard, organisation portal, audit view |
| `docs/` | DPDP mapping, and notes for the report and viva |

## What you need

- Node.js 22 LTS (22.12 or newer). Node 20.19+ also works.
- Python 3.10 or newer (Anaconda is fine).
- Internet access for the first install, and for the first contract compile (Hardhat
  downloads the Solidity compiler once).
- MetaMask is optional. The app has a demo mode that signs with the local chain's test
  accounts, so you can run everything without a wallet extension.

## Run it (Windows PowerShell, four terminals)

Open each terminal in the `consent-ledger` folder.

**Terminal 1: local blockchain**

```powershell
cd blockchain
npm install
npx hardhat node
```

Leave it running. It mines an empty block every 5 seconds, which is expected (see
"Automatic expiry on a local chain" below).

**Terminal 2: deploy the contract, then start the AI service**

```powershell
cd blockchain
npm run deploy
cd ..\ai-service
pip install -r requirements.txt
python -m uvicorn app:app --port 8000
```

The first start trains the model (a few seconds) and writes `model/metrics.json`.

**Terminal 3: gateway**

```powershell
cd gateway
npm install
npm start
```

**Terminal 4: frontend**

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

If you restart the Hardhat node, run `npm run deploy` again. The gateway picks up the new
deployment by itself; reload the browser page.

## A five-minute demo

The account picker at the top right switches between three demo accounts.

1. Choose **Organisation A**. Register a name, e.g. "TalentBridge Recruiters".
2. Click **Use demo user**, choose the category **Job screening**, type a purpose, tick
   Full name, Resume / CV, Marksheet and **Medical records**, set 30 days.
   **Check for over-collection** previews the warning. **Send request**.
3. Choose **User**. The request appears with a high risk score. Medical records is
   flagged "Not needed" and already unticked. Enter values (or attach a file for the
   marksheet) and **Grant consent**.
4. Back as **Organisation A**, click **Fetch data**. Only the approved items are released.
5. As **User**, click **Revoke consent**. As **Organisation A**, **Fetch data** is now denied.
6. Open **Audit**. The trail is re-verified in the browser. Click a consent number to see
   its full record, including proof that the AI report matches the hash stored on-chain.

To show automatic expiry live, send a request with an access period of 1 or 2 minutes,
grant it, and wait: the countdown ends and **Fetch data** is denied with no action by anyone.

## Tests

| What | Command | Result when I ran it |
|---|---|---|
| Smart contract | `cd blockchain` then `npm test` | 18 passing |
| Gas per function | `cd blockchain` then `npm run gas` | table below |
| AI detector and API | `cd ai-service` then `python -m pytest -q` | 12 passed |
| Whole system | `cd gateway` then `npm run e2e` (all services running) | 28 checks passed |

The end-to-end script plays the recruiter and student story through the real services
and checks: AI warning, upload refused for the wrong signer, grant with fewer fields,
release of approved fields only, refusal for another organisation, refusal of stale and
forged signatures, refusal after revocation, refusal after expiry, key destruction, and
re-verification of the audit hash chain and the AI report hash.

### Measurements

These come from my test runs in a Linux sandbox. Re-run the commands on your laptop and
report your own numbers.

Gas used (Solidity 0.8.26, optimizer on, 200 runs):

| Function | Average gas |
|---|---|
| Deploy contract | 2,417,873 |
| `requestConsent` (3 to 4 fields) | about 400,000 to 440,000 |
| `grantConsent` | about 266,000 to 271,000 |
| `revokeConsent` | 50,815 |
| `rejectConsent` | 65,952 |
| `logAccess` (each data release) | 53,035 |
| `recordExpiry` | 51,228 |
| `registerOrganisation` | about 46,700 |

`requestConsent` and `grantConsent` are the expensive calls because the purpose text and
field names are stored as strings on-chain. Storing hashes instead would cut the cost and
is a reasonable optimisation to discuss.

Gateway latency against the local chain: the on-chain consent check took about 15 ms, and
a full release about 85 ms including the transaction that logs the release. On a public
testnet the logging transaction will take one block time (around 12 seconds on Sepolia).

Model, on 3,360 held-out (purpose, data type) pairs whose purpose wording was never seen
in training:

| | Precision | Recall | F1 | Macro-F1 | Balanced accuracy |
|---|---|---|---|---|---|
| Over-collection model | 0.941 | 0.932 | 0.937 | 0.829 | 0.835 |
| Baseline: flag all high-sensitivity data | 0.905 | 0.592 | 0.716 | 0.560 | 0.656 |
| Baseline: flag everything | 0.819 | 1.000 | 0.900 | 0.450 | 0.500 |

Read these honestly in your report:

- The dataset is synthetic. Labels come from `knowledge_base.py`, so the test measures
  how well the model generalises to new wordings of known purposes, not real-world accuracy.
- About 82% of pairs are "excessive", so plain precision, recall and F1 look flattering
  (flagging everything scores F1 0.90). Macro-F1 and balanced accuracy are the fair numbers.
- The purpose classifier reaches only 0.567 accuracy on the deliberately reworded test
  phrases (20 classes). That is why the organisation picks a category from a list, and the
  classifier is used only when no category is given or to flag a clear mismatch.
- Hyperparameters were fixed in advance. There is no separate validation split; adding
  one is a sensible improvement.

## How each piece works

### Smart contract (`blockchain/contracts/ConsentLedger.sol`)

- `requestConsent(principal, category, purpose, fields, duration)` by a registered organisation.
- `grantConsent(id, approvedFields, duration, dataCid, aiReportHash, aiRiskScore)` by the
  user. The approved fields must be a subset of the request, and the period can be shorter.
- `rejectConsent(id)`, `revokeConsent(id)` by the user.
- `checkConsent(id, organisation)` and `isConsentValid(id)`: true only while granted and
  before `expiresAt`. Expiry needs no transaction.
- `logAccess(id)` by the gateway on each release; `recordExpiry(id)` by anyone, to write
  an expiry into the audit trail.
- Every change emits an event and an `AuditEntry` that carries the hash of the previous
  entry. Anyone can replay the events and compare the result with `auditHead`.
- OpenZeppelin `Ownable` guards `setGateway`.

### AI service (`ai-service/`)

A hybrid of rules and a trained model. It only advises; the user decides.

- `knowledge_base.py`: 56 data types with a group and sensitivity, and 20 purposes with
  the data each normally needs, sometimes needs, and a typical maximum period.
- `generate_dataset.py`: builds `data/consent_requests.csv`, 12,320 labelled
  (purpose, data type) pairs.
- `features.py` and `train.py`: TF-IDF over purpose words, data descriptors and
  purpose × data cross tokens, then logistic regression. The cross tokens let a linear
  model learn that "loan" with bank statement is fine while "newsletter" with bank
  statement is not, and every prediction can be explained by its heaviest features.
- `detector.py`: combines the rule verdict with the model probability into a verdict per
  field, a 0 to 100 risk score weighted by sensitivity, a duration check, and a mismatch
  warning when the description contradicts the declared category. Unknown field names
  are scored by the model alone.

### Gateway (`gateway/`)

- `POST /vault`: the user's wallet signs the upload. The gateway encrypts the payload with
  a fresh AES-256-GCM key, stores the ciphertext on IPFS and returns the CID. The data key
  is kept wrapped under the gateway's master key.
- `POST /access`: the organisation's wallet signs the request. The gateway reads the
  consent from the contract, refuses unless it is granted to that organisation and still
  valid, logs the release on-chain, and only then returns the approved fields.
- A sweep every 30 seconds destroys the data keys of revoked, rejected and expired
  consents (the ciphertext becomes unreadable) and records expiries on-chain.
- `POST /analyze` forwards to the AI service, stores the exact report by its hash, and
  returns the hash that goes on-chain. `GET /reports/:hash` lets an auditor re-check it.
- Storage defaults to an embedded IPFS blockstore on disk, which produces real IPFS CIDs
  but does not join the IPFS network. Set `IPFS_API_URL=http://127.0.0.1:5001` in
  `gateway/.env` to use a Kubo node instead.

### Frontend (`frontend/`)

User dashboard (pending requests with the AI report, active consents with countdown and
revoke, history), organisation portal (request form, status, fetch data), and audit view
(verified timeline, consent records, model metrics).

## Automatic expiry on a local chain

The contract compares `block.timestamp` with `expiresAt`. A public chain produces blocks
continuously, so read calls always see current time. A local Hardhat node only mines when
a transaction arrives, and I measured that an idle node kept reporting an expired consent
as valid. Two things fix this: `hardhat.config.js` makes `hardhat node` mine a block every
5 seconds, and the gateway also compares `expiresAt` with its own clock before releasing.

## Using MetaMask instead of demo accounts

1. In MetaMask, add a network: RPC URL `http://127.0.0.1:8545`, chain ID `31337`, currency ETH.
2. Import two of the private keys that `npx hardhat node` prints (for example Account #1
   as the user and Account #2 as the organisation). These keys are public test keys.
   Never send real funds to them.
3. Choose **MetaMask wallet** in the account picker. Each action then opens a MetaMask prompt.

If MetaMask shows a nonce error after you restart the Hardhat node, clear the account's
activity data in MetaMask's advanced settings.

## Optional: Sepolia testnet

Not tested by me. Copy `blockchain/.env.example` to `blockchain/.env`, fill in the three
values, then `npm run deploy:sepolia`. In `gateway/.env` set `RPC_URL`,
`DEPLOYMENT_FILE=../deployments/sepolia.json` and `GATEWAY_PRIVATE_KEY` (the wallet whose
address you gave as `GATEWAY_ADDRESS`; it needs test ETH to log releases). Use MetaMask
mode in the frontend. Demo accounts only exist on the local chain.

## Limitations to state in the report and viva

- **No control after release.** The ledger proves what was permitted and the gateway
  controls the stored copy. Neither can stop an organisation misusing data it has already
  downloaded.
- **The gateway is trusted.** It holds the decryption keys and sees plaintext during
  upload and release. A stronger design encrypts in the browser to the organisation's
  public key, so the gateway never sees the data.
- **Metadata is public.** Wallet addresses, purposes, field names and access times are
  visible on-chain. Use pseudonymous addresses; consider storing hashes of the purpose
  and field names instead of text.
- **Erasure is by key destruction.** Ciphertext may persist on IPFS, but without the key
  it cannot be read.
- **Signed requests can be replayed for 5 minutes.** A per-request nonce would close this.
- **Not tested:** a real Kubo node, Sepolia, and the MetaMask prompts (the demo-account
  path was tested end to end in a headless browser).
- **Synthetic training data**, as described above.
- **Legal status.** This is a prototype, not a Consent Manager registered with the Data
  Protection Board of India. See `docs/DPDP-mapping.md`.

## Ideas for extending it

- Anomaly detection on `gateway/data/access-log.jsonl` (for example Isolation Forest) to
  flag an organisation that suddenly makes many requests.
- Slither static analysis of the contract.
- A comparison with a plain centralised consent database: cost, latency, and what tamper
  evidence each provides.
- Browser-side encryption to remove trust in the gateway.
