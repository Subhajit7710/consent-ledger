# A Blockchain-Based Data Consent Ledger with AI-Assisted Over-Collection Detection

A working prototype in which **hospital patients** control who can access their personal and
health data, for what purpose and for how long. The original **general over-collection
detector** (job screening, loans, KYC, delivery, marketing and 15 other everyday purposes) is
kept alongside it, so the same system also works for organisations outside hospitals.

1. A requester (treating doctor, insurer, researcher, employer and so on) asks for specific
   data, for a stated purpose, for a stated period, for a patient of a stated category
   (adult, minor, senior citizen, pregnant patient, mental-health patient).
2. An AI model checks every requested field: **necessary**, **optional** or **excessive
   (not required)**, with a reason, and lists the fields that are not required. The patient
   still decides and can share a field that is not required.
3. If the user grants consent, a smart contract records it. The data itself is encrypted
   and stored off-chain on IPFS.
4. A gateway releases the data only while the on-chain consent is valid.
5. The user can revoke at any time, access ends by itself when the period expires, and
   every change stays in a tamper-evident audit trail.

Status: prototype for a final-year MCA project (VIT Vellore). It is not a registered
Consent Manager and has not had a security audit.

## Documents

| File | What it is |
|---|---|
| [`Consent_Ledger_Run_Guide.pdf`](Consent_Ledger_Run_Guide.pdf) | Every command to install and run the project on a Windows laptop, with expected output and fixes for common errors |
| [`Consent_Ledger_Explained_Simply.pdf`](Consent_Ledger_Explained_Simply.pdf) | The project explained in simple words: what it does, where the blockchain works, how the AI was trained, and what the results mean |
| [`llm-model/README.md`](llm-model/README.md) | Installing the fine-tuned model in Ollama |
| [`llm-training/README.md`](llm-training/README.md) | How the model was fine-tuned (Kaggle notebook) |

## Results at a glance

| | Fine-tuned Qwen3-1.7B (LoRA) | TF-IDF baseline |
|---|---|---|
| Macro-F1, test split (800 requests, 7,283 fields) | **0.995** | 0.981 |
| Macro-F1, challenge split (500 requests, unseen conditions and field names) | **0.924** | 0.884 |
| Not-required fields caught, challenge split | **97.3%** | 95.4% |
| Runs on | 8 GB laptop CPU through Ollama, about 47 s per request | any CPU, instant |

Blockchain side: an on-chain consent check takes about 15 ms; all 18 contract tests, 34 AI
tests and 30 end-to-end checks pass. Details are in [Measurements](#measurements).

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
   │ consent terms, expiry,    │ reads│ AES-256-GCM encryption,   │      │ (FastAPI)          │
   │ revocation, audit chain   │ logs │ consent check, key shred  │      │ LLM, TF-IDF backup │
   └───────────────────────────┘      └─────────────┬─────────────┘      └─────────┬──────────┘
        Hardhat local chain                         ▼                              ▼
        (or Sepolia)                     IPFS (encrypted payloads only)   Ollama: fine-tuned
                                                                          Qwen3-1.7B (LoRA)
```

| Folder | What it is |
|---|---|
| `blockchain/` | Solidity contract, Hardhat tests, deploy script |
| `ai-service/` | Over-collection detector: knowledge base, dataset generator, training, FastAPI app |
| `gateway/` | Access gateway: encryption, IPFS storage, consent-gated release, end-to-end test |
| `frontend/` | React app: user dashboard, organisation portal, audit view |
| `llm-model/` | Ollama Modelfile and test script for the fine-tuned model (the `.gguf` file itself is not in git) |
| `llm-training/` | LoRA fine-tuning package (Kaggle notebook, training, evaluation, export) and the results |
| `docs/` | DPDP mapping, and notes for the report and viva |

## What you need

- Node.js 22 LTS (22.12 or newer). Node 20.19+ also works.
- Python 3.10 or newer (Anaconda is fine).
- Internet access for the first install, and for the first contract compile (Hardhat
  downloads the Solidity compiler once).
- MetaMask is optional. The app has a demo mode that signs with the local chain's test
  accounts, so you can run everything without a wallet extension.
- Optional, for the fine-tuned LLM: [Ollama](https://ollama.com/download) and the model file
  `consent-checker.gguf` (about 1.8 GB). The file is too large for GitHub; it comes from the
  Kaggle training output (`Qwen3-1.7B/ollama/` in `results.zip`) and goes in `llm-model/`.
  Without it, everything still works with the TF-IDF model.

## Run it (Windows PowerShell, four terminals)

Open each terminal in the `consent-ledger` folder. The full step-by-step version, with the
expected output of every command, is in [`Consent_Ledger_Run_Guide.pdf`](Consent_Ledger_Run_Guide.pdf).

**Once, for the fine-tuned LLM (optional):** with Ollama running and
`consent-checker.gguf` in `llm-model/`:

```powershell
cd llm-model
ollama create consent-checker -f Modelfile
python test_model.py
```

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

The first start trains the TF-IDF model (a few seconds) and writes `model/metrics.json`.
Open http://127.0.0.1:8000/health: `"llm": {"available": true}` means the fine-tuned model
will be used; otherwise the TF-IDF model answers. Set `$env:USE_LLM = "0"` before starting
to always use TF-IDF (faster for a demo).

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

1. Choose **Organisation A**. Register a name, e.g. "CarePlus Health Insurance TPA".
2. Click **Use demo user**, choose **Cashless insurance claim**, patient category **Adult**,
   type "Cashless claim for hospitalisation due to appendicitis", tick Full name, Insurance
   policy details, Current diagnosis, Discharge summary, **HIV status** and **Mental health
   records**, set 30 days. **Check for over-collection** previews the warning. **Send request**.
3. Choose **User**. The request appears with a high risk score. HIV status and mental health
   records are marked "Not required" and already unticked (you could still tick them).
   Enter values (or attach a PDF for the discharge summary) and **Grant consent**.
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
| AI detectors (hospital, general, LLM path), datasets and API | `cd ai-service` then `python -m pytest -q` | 34 passed |
| Whole system | `cd gateway` then `npm run e2e` (all services running) | 30 checks passed |
| Fine-tuned LLM through Ollama | `cd llm-model` then `python test_model.py` | both cases judged correctly |

The end-to-end script plays a hospital story (an insurer asks a patient for records for a
cashless claim, and also asks for HIV status and mental health records) through the real services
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
| `grantConsent` | about 266,000 to 284,000 |
| `revokeConsent` | 50,815 |
| `rejectConsent` | 65,952 |
| `logAccess` (each data release) | 53,035 |
| `recordExpiry` | 51,228 |
| `registerOrganisation` | about 46,700 |

`requestConsent` and `grantConsent` are the expensive calls because the purpose text and
field names are stored as strings on-chain. Storing hashes instead would cut the cost and
is a reasonable optimisation to discuss.

Gateway latency against the local chain: the on-chain consent check took about 15 ms, and
a full release about 80–85 ms including the transaction that logs the release. On a public
testnet the logging transaction will take one block time (around 12 seconds on Sepolia).

Fine-tuned LLM (Qwen3-1.7B + LoRA), three classes per field (necessary / optional /
excessive), from `llm-training/results/Qwen3-1.7B/eval/`:

| Split | Accuracy | Macro-F1 | Recall on *excessive* | Precision on *excessive* |
|---|---|---|---|---|
| Test (800 requests, 7,283 fields) | 0.997 | 0.995 | 0.991 | – |
| Challenge (500 requests, 4,526 fields) | 0.945 | 0.924 | 0.973 | 0.890 |
| Base Qwen3-1.7B, no fine-tuning (lenient scoring, first 200 requests per split) | 0.440 / 0.386 | 0.377 / 0.329 | 0.302 / 0.202 | – |

- Training: LoRA rank 16, alpha 32, dropout 0.05 on all linear layers (17.4 M trainable
  parameters, 1.0% of the model); 2 epochs (750 steps), learning rate 2e-4, effective batch
  16, max length 1,536; one NVIDIA T4 on Kaggle, 2.46 hours. The best checkpoint (step 600,
  validation loss 0.0003) was merged and exported to GGUF q8_0 (1.83 GB).
- Test split: valid JSON for all 800 requests, 24 wrong fields out of 7,283.
- Challenge split: 251 wrong fields out of 4,526. Calling an excessive field necessary, the
  most harmful mistake, happened 7 times out of 742. 219 of the 251 errors (87%) were on
  renamed fields; `patient_uhid` alone caused 91, so more synonyms in training is the obvious fix.
- Speed: about 6 s per request on the T4 GPU and about 47 s on an 8 GB laptop CPU. The answer
  is cached, so the patient's view is instant after the organisation's preview.
- Without fine-tuning the base model did not follow the required JSON format (strict score 0).

AI baseline (TF-IDF + logistic regression), the same three classes, from `python train.py`
in `ai-service`:

| Model | Macro-F1 | Recall on *excessive* | Accuracy |
|---|---|---|---|
| **Test split** (unseen wordings; 47% unseen purpose/patient/condition combinations) | | | |
| TF-IDF + logistic regression | 0.981 | 0.975 | 0.988 |
| Rules, without reading the purpose text | 0.960 | 1.000 | 0.968 |
| Flag all high-sensitivity data | 0.448 | 0.716 | 0.693 |
| **Challenge split** (unseen conditions such as bipolar disorder; unseen field names such as `psychiatric_notes`) | | | |
| TF-IDF + logistic regression | 0.884 | 0.954 | 0.911 |
| Rules (keyword condition matching) | 0.792 | 0.802 | 0.822 |
| Flag all high-sensitivity data | 0.444 | 0.704 | 0.684 |

Read these honestly in your report:

- The dataset is **synthetic and rule-labelled** (`ai-service/data/hospital/`). On the test
  split the baseline nearly matches the rules that produced the labels, so that split only
  shows the model learned the rules.
- The **challenge split is the real test**: it uses medical conditions and field names that
  never appear in training. The baseline drops to 0.884 macro-F1 there, while the fine-tuned
  LLM keeps 0.924, using its general language and medical knowledge.
- Final results should be reported on the clinician-reviewed gold set
  (`data/hospital/gold_review.csv`).
- Hyperparameters were fixed in advance; the validation split is for LLM early stopping.

General over-collection detector (other organisations, binary excessive / appropriate),
from `python -m general.train` in `ai-service`, on 3,360 pairs with purpose wordings never
seen in training:

| Model | Precision | Recall | F1 | Macro-F1 | Balanced accuracy |
|---|---|---|---|---|---|
| Rules + TF-IDF logistic regression | 0.941 | 0.932 | 0.937 | 0.829 | 0.835 |
| Flag all high-sensitivity data | 0.905 | 0.592 | 0.716 | 0.560 | 0.656 |
| Flag every field | 0.819 | 1.000 | 0.900 | 0.450 | 0.500 |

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

Two over-collection detectors behind one API. They only advise; the user decides.
`detector.py` routes each request:

- **hospital**: the purpose category is a hospital purpose or carries a patient category
  (`cashless_claim|adult`), or a requester role or patient category is given, or a
  free-text purpose mentions a clinical word or a known condition;
- **general**: a general purpose category (`job_screening`, `loan_application`, ...) or any
  other free-text purpose. The caller can also force one with `sector`.

Both return the same keys: a decision per field (necessary / optional / excessive), the lists
`minimum_necessary_fields`, `optional_fields` and `not_required_fields`, a 0–100 risk score,
the access-period check, and an `overcollection` block (`detected`, how many and what share of
the requested items are not required, which of them are highly sensitive, and whether the
period is too long). The organisation form has an "Organisation type" menu to choose between
them; the Audit page shows the metrics of both models.

**Fine-tuned LLM (hospital requests).** `ai-service/llm_engine.py` asks the fine-tuned
Qwen3-1.7B (LoRA, trained with `llm-training/` on Kaggle) through Ollama for every field's
decision. The prompt is exactly the training format. If Ollama is not running, the model is
missing, or the answer is not valid JSON, the TF-IDF model decides instead; the same happens
for any field the LLM skips. The sensitive-health-data safety guard applies to both. Each
field says which engine decided it (`engine`), and so does the report
(`detector.engine`, `detector.llm`). Setup: `llm-model/README.md`. Switch it off with `USE_LLM=0`.

General detector (`ai-service/general/`, the project's original module): 20 purposes,
56 data fields, rules plus a TF-IDF logistic-regression model that scores every field as
excessive or appropriate, a purpose classifier for free text, and a mismatch warning when the
description contradicts the declared category. Its dataset is `general/data/consent_requests.csv`.

Hospital detector:

- `knowledge_base.py`: the hospital domain. 14 requester roles, 19 purposes (each with the
  data it normally needs, the data that is sometimes justified, and a typical maximum
  period), 5 patient categories, 24 medical conditions, and 46 data fields with sensitivity.
  `label_field()` turns a context into a decision and a reason, for example:
  - an insurer's cashless claim for appendicitis: HIV status is **excessive**;
    for HIV treatment it is **necessary**
  - a pharmacy dispensing to a **minor**: guardian details and weight are **necessary**
  - an **employer** asking for pregnancy status: **excessive** (discrimination risk)
  - marketing to a **minor**: everything is excessive (DPDP Act s.9)
  - a research study: names and phone numbers are **excessive** (use de-identified data)
- `generate_dataset.py`: writes the dataset to `data/hospital/` (see its README):
  6,000 train, 500 validation, 800 test and 500 challenge requests, in chat format for LLM
  fine-tuning (`sft_*.jsonl`), as structured JSON (`requests_*.jsonl`) and as one row per field
  for the baseline (`field_pairs_*.csv`), plus `gold_review.csv` for a clinician.
- `features.py` and `train.py`: the baseline. TF-IDF over purpose words, requester role,
  patient category and field descriptors, with cross tokens (role × field, patient × field,
  role × patient × field, word × field), then 3-class logistic regression.
- `detector.py`: a decision and reason per field, the lists `minimum_necessary_fields`,
  `optional_fields` and `not_required_fields`, a 0–100 risk score weighted by sensitivity, a
  check of the access period, and a safety guard that never lets sensitive health data
  (mental health, HIV, genetic, reproductive, substance use) count as necessary unless
  the context explains it.
- Until the contract stores it separately, the patient category travels inside the purpose
  category string as `<purpose>|<patient category>`, e.g. `cashless_claim|minor`.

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
