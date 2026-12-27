# Hospital over-collection dataset

Synthetic, rule-labelled dataset for teaching a model to decide, for each data field a
requester asks a hospital patient for, whether it is **necessary**, **optional** or
**excessive (not required)**, with a one-line reason.

Regenerate it exactly (same seed) with `python generate_dataset.py` in `ai-service/`.

## What one example looks like

Input (the user message the model sees):

```
Requester role: Insurance company / TPA
Purpose category: Cashless insurance claim
Purpose: Your insurer paying the hospital directly for appendicitis
Patient category: Adult
Access period requested: 200 days
Requested fields: full_name, insurance_policy_details, current_diagnosis, discharge_summary, hiv_status, mental_health_records
```

Target (the JSON the model must answer with):

```json
{"fields": [
   {"field": "full_name", "decision": "necessary", "reason": "Needed to approve and settle the cashless claim for this admission."},
   {"field": "hiv_status", "decision": "excessive", "reason": "Not needed to approve and settle the cashless claim for this admission. It is highly sensitive health data and is unrelated to appendicitis."},
   ...],
 "not_required": ["hiv_status", "mental_health_records"],
 "minimum_necessary": ["full_name", "insurance_policy_details", "current_diagnosis", "discharge_summary"],
 "optional": [],
 "period": {"requested_days": 200, "suggested_max_days": 90, "too_long": true}}
```

`not_required` is the list of fields the patient is advised to remove. The patient still
decides and may share them anyway.

## Context dimensions

| Dimension | Values |
|---|---|
| Requester role | 14: treating doctor, ward nurse, front office, laboratory, radiology, pharmacy, billing desk, insurer / TPA, referral hospital, clinical researcher, hospital marketing, police (medico-legal), employer, public-health programme |
| Purpose | 19: OPD consultation, inpatient admission, surgery planning, nursing care, lab test, radiology scan, medicine dispensing, discharge billing, cashless claim, reimbursement claim, referral, retrospective research, telemedicine follow-up, appointment reminders, health-camp marketing, medico-legal report, fitness certificate, vaccination registry, disease surveillance |
| Patient category | 5: adult, minor, senior citizen, pregnant patient, mental-health patient |
| Condition (in the purpose text) | 24 in training (appendicitis, HIV, depression, childbirth, thalassemia, ...) and 17 more only in the challenge split |
| Data fields | 46, including sensitive health data (mental health, HIV, sexual / reproductive, genetic, substance use, disability) |

## Splits

| File | Requests | Purpose wording | Combinations / conditions / field names |
|---|---|---|---|
| `*_train` | 6,000 | training templates | seen |
| `*_val` | 500 | training templates | seen (use for early stopping) |
| `*_test` | 800 | **unseen** templates | ~47% unseen (purpose, patient, condition) combinations |
| `*_challenge` | 500 | **unseen** templates | **unseen conditions** (e.g. bipolar disorder, sickle cell anaemia) and ~18% of fields renamed to **unseen names** (e.g. `psychiatric_notes`, `salary_slip`) |

Each split comes in three formats:

- `sft_<split>.jsonl`: `{"messages": [system, user, assistant]}` for supervised fine-tuning
  (works with Hugging Face TRL `SFTTrainer`, Unsloth, LLaMA-Factory).
- `requests_<split>.jsonl`: the inputs, the target `answer`, plus metadata (`purpose`,
  `condition`, `canonical_fields`, `held_out_combination`) for evaluation.
- `field_pairs_<split>.csv`: one row per requested field, for the TF-IDF baseline.

Label balance (train): about 69% necessary, 15% optional, 16% excessive. About 30% of
requests contain nothing excessive, so the model also learns to say a request is fine.
`stats.json` has the exact counts.

## Gold review set (`gold_review.csv`)

200 requests (140 from test, 60 from challenge), one row per field, 1,763 rows. Columns
`proposed_decision` and `proposed_reason` come from the rules; **`clinician_decision` and
`clinician_comment` are blank** for a doctor, nurse or medical-records officer to fill in.
Report final results against the clinician's decisions, and report how often the
clinician agreed with the rules.

## Using it on the college GPU (RTX A4000, 16 GB)

- Train with LoRA on `sft_train.jsonl`, early-stop on `sft_val.jsonl`.
- Evaluate on `requests_test.jsonl` and `requests_challenge.jsonl` by comparing the model's
  `fields[].decision` with `answer.fields[].decision`. Report macro-F1 and recall on
  "excessive", and compare against `../../model/metrics.json` (the TF-IDF baseline).
- Suggested models: a ~2B model to deploy on the 8 GB laptop, and a ~4B model as a
  comparison (both fit LoRA training on 16 GB).
- Average answer length is about 1,500 characters (around 400 tokens).

## Limitations (state them in the report)

- Synthetic and rule-labelled: the rules in `knowledge_base.py` are the author's reading of
  common hospital practice in India, not clinical or legal advice. The gold review set is how
  you measure how far they are from a clinician's view.
- Reasons are template-based, so their wording is repetitive.
- Purpose texts come from templates and do not cover every way people describe a request.
