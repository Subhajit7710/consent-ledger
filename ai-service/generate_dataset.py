"""Generates the hospital over-collection dataset.

    python generate_dataset.py            # writes data/hospital/*

Every example is one consent request made to a hospital patient:
    requester role + purpose + patient category + purpose text + requested fields + access period
and its answer:
    a decision per field (necessary / optional / excessive) with a one-line reason,
    the list of fields that are NOT required (recommended to remove),
    the minimum necessary set, the optional set, and whether the period is too long.

Labels come from the rules in knowledge_base.py, so the dataset is SYNTHETIC and
rule-derived. Say so in the report, and use the clinician-reviewed gold set
(data/hospital/gold_review.csv) for the final evaluation.

Outputs (data/hospital/):
    requests_<split>.jsonl   structured examples (inputs + labels)
    sft_<split>.jsonl        chat-format examples for LoRA fine-tuning ({"messages": [system, user, assistant]})
    field_pairs_<split>.csv  one row per (request, field), for the TF-IDF baseline
    gold_review.csv          200 requests (140 test + 60 challenge), one row per field, for a clinician to check

Splits:
    train      6000  training phrasings, seen combinations
    val         500  training phrasings, seen combinations (for early stopping)
    test        800  UNSEEN phrasings; ~47% unseen (purpose, patient, condition) combinations
    challenge   500  UNSEEN phrasings, UNSEEN medical conditions (e.g. bipolar disorder), and
                     about 18% of fields renamed to UNSEEN names (e.g. psychiatric_notes). This is the
                     main test of whether a model generalises rather than memorising templates.
    stats.json                        counts and label balance
"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

from knowledge_base import (
    ALL_CONDITIONS, FIELD_SYNONYMS, FIELDS, MENTAL_CONDITIONS, PATIENT_CATEGORIES, PURPOSES,
    REQUESTER_ROLES, SPECIAL_FIELDS, UNSEEN_CONDITIONS, Context, all_labels, conditions_for,
)

SEED = 42
OUT = Path(__file__).parent / "data" / "hospital"
N_TRAIN, N_VAL, N_TEST, N_CHALLENGE = 6000, 500, 800, 500
N_GOLD_TEST, N_GOLD_CHALLENGE = 140, 60
SYNONYM_SHARE = 0.35  # share of requested fields renamed to an unseen synonym in the challenge split
HELD_OUT_SHARE = 0.12  # share of (purpose, patient, condition) combinations kept for test only

SYSTEM_PROMPT = (
    "You are a privacy assistant for hospital patients in India. An organisation is asking the patient "
    "to share personal data. For EACH requested field decide whether it is 'necessary', 'optional' or "
    "'excessive' for the stated purpose, given who is asking and who the patient is, and give a one-line "
    "reason. Then list the fields that are not required, the minimum necessary set and the optional set, "
    "and say whether the access period is too long. The patient makes the final decision. "
    "Reply with JSON only."
)

PATIENT_WEIGHTS = {"adult": 0.45, "minor": 0.15, "senior_citizen": 0.15,
                   "pregnant_patient": 0.12, "mental_health_patient": 0.13}


def user_prompt(ex):
    p = PURPOSES[ex["purpose"]]
    fields = ", ".join(ex["requested_fields"])
    return (
        f"Requester role: {REQUESTER_ROLES[ex['requester_role']]}\n"
        f"Purpose category: {p.label}\n"
        f"Purpose: {ex['purpose_text']}\n"
        f"Patient category: {PATIENT_CATEGORIES[ex['patient_category']]}\n"
        f"Access period requested: {ex['requested_days']} days\n"
        f"Requested fields: {fields}"
    )


def answer(ex):
    """The exact JSON the model must produce."""
    out = {"fields": [], "not_required": [], "minimum_necessary": [], "optional": []}
    for f in ex["requested_fields"]:
        decision, reason = ex["labels"][f]
        out["fields"].append({"field": f, "decision": decision, "reason": reason})
        {"excessive": out["not_required"], "necessary": out["minimum_necessary"],
         "optional": out["optional"]}[decision].append(f)
    max_days = PURPOSES[ex["purpose"]].max_days
    out["period"] = {"requested_days": ex["requested_days"], "suggested_max_days": max_days,
                     "too_long": ex["requested_days"] > max_days}
    return out


def sft_record(ex):
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(ex)},
        {"role": "assistant", "content": json.dumps(answer(ex), ensure_ascii=False)},
    ]}


def pick_condition(rng, purpose, cat):
    options = conditions_for(purpose, cat)
    if cat == "mental_health_patient":
        mental = [c for c in options if c in MENTAL_CONDITIONS]
        if mental and rng.random() < 0.5:
            return rng.choice(mental)
    if cat == "pregnant_patient" and "childbirth" in options and rng.random() < 0.3:
        return "childbirth"
    return rng.choice(options)


def make_example(rng, purpose, cat, cond, phrases, uid, synonyms=False):
    p = PURPOSES[purpose]
    labels = all_labels(Context(purpose, cat, cond))
    nec = [f for f, (d, _) in labels.items() if d == "necessary"]
    opt = [f for f, (d, _) in labels.items() if d == "optional"]
    exc = [f for f, (d, _) in labels.items() if d == "excessive"]

    # Organisations ask for their usual list (the purpose's own necessary fields) plus anything the
    # context makes necessary. In some contexts a usual field becomes excessive (e.g. marketing to a
    # minor), and the model must learn that from the context.
    usual = list(dict.fromkeys(list(p.necessary) + nec))
    chosen = [f for f in usual if rng.random() < 0.9] or rng.sample(usual, min(2, len(usual)))
    usual_opt = [f for f in dict.fromkeys(list(p.optional) + opt) if f not in chosen]
    chosen += rng.sample(usual_opt, rng.randint(0, min(3, len(usual_opt)))) if usual_opt else []
    exc = [f for f in exc if f not in chosen]
    if rng.random() < 0.25 and nec:
        n_exc = 0  # clean request: nothing excessive
    else:
        n_exc = rng.choice([1, 1, 2, 2, 3, 4])
    if exc and n_exc:
        weights = [3 if f in SPECIAL_FIELDS or FIELDS[f][2] == 3 else 1 for f in exc]
        picked = set()
        while len(picked) < min(n_exc, len(exc)):
            picked.add(rng.choices(exc, weights)[0])
        chosen += sorted(picked)
    chosen = list(dict.fromkeys(chosen))[:14]
    rng.shuffle(chosen)

    if rng.random() < 0.7:
        days = rng.randint(max(1, p.max_days // 6), p.max_days)
    else:
        days = min(365 * 2, int(p.max_days * rng.uniform(1.5, 4)))

    cond_text = rng.choice(ALL_CONDITIONS[cond].text) if cond else "the current illness"
    text = rng.choice(phrases).format(cond=cond_text)
    reverse = {}
    for syn, canon in FIELD_SYNONYMS.items():
        reverse.setdefault(canon, []).append(syn)
    written, canonical = [], {}
    for f in chosen:
        name = f
        if synonyms and f in reverse and rng.random() < SYNONYM_SHARE:
            name = rng.choice(reverse[f])
        written.append(name)
        canonical[name] = f
    ex = {
        "id": uid, "purpose": purpose, "requester_role": p.role, "patient_category": cat,
        "condition": cond, "purpose_text": text, "requested_days": days, "requested_fields": written,
        "canonical_fields": canonical, "labels": {w: labels[canonical[w]] for w in written},
    }
    return ex


def generate():
    rng = random.Random(SEED)
    combos = [(pu, cat, c) for pu in PURPOSES for cat in PATIENT_CATEGORIES for c in conditions_for(pu, cat)]
    rng.shuffle(combos)
    held_out = set(combos[: int(len(combos) * HELD_OUT_SHARE)])

    cats, wts = zip(*PATIENT_WEIGHTS.items())
    purposes = list(PURPOSES)

    def sample(n, split, prefix):
        out = []
        while len(out) < n:
            pu = purposes[len(out) % len(purposes)] if split != "test" else rng.choice(purposes)
            cat = rng.choices(cats, wts)[0]
            cond = pick_condition(rng, pu, cat)
            combo = (pu, cat, cond)
            if split in ("train", "val") and combo in held_out:
                continue
            if split == "test" and rng.random() < 0.4:
                pu, cat, cond = rng.choice(sorted(held_out))
            phrases = PURPOSES[pu].test_phrases if split == "test" else PURPOSES[pu].train_phrases
            ex = make_example(rng, pu, cat, cond, phrases, f"{prefix}-{len(out):05d}")
            ex["held_out_combination"] = (pu, cat, cond) in held_out
            if not ex["requested_fields"]:
                continue
            out.append(ex)
        return out

    def challenge(n):
        out = []
        while len(out) < n:
            pu = rng.choice(purposes)
            cat = rng.choices(cats, wts)[0]
            options = conditions_for(pu, cat, UNSEEN_CONDITIONS)
            if not options:
                continue
            cond = rng.choice(options)
            ex = make_example(rng, pu, cat, cond, PURPOSES[pu].test_phrases, f"ch-{len(out):05d}", synonyms=True)
            ex["held_out_combination"] = True
            if ex["requested_fields"]:
                out.append(ex)
        return out

    splits = {"train": sample(N_TRAIN, "train", "tr"), "val": sample(N_VAL, "val", "va"),
              "test": sample(N_TEST, "test", "te"), "challenge": challenge(N_CHALLENGE)}
    return splits, held_out


def write(splits, held_out):
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"seed": SEED, "held_out_combinations": len(held_out), "splits": {}}
    for name, rows in splits.items():
        with open(OUT / f"requests_{name}.jsonl", "w", encoding="utf-8") as f:
            for ex in rows:
                rec = dict(ex)
                rec["answer"] = answer(ex)
                rec.pop("labels")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with open(OUT / f"sft_{name}.jsonl", "w", encoding="utf-8") as f:
            for ex in rows:
                f.write(json.dumps(sft_record(ex), ensure_ascii=False) + "\n")
        with open(OUT / f"field_pairs_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["request_id", "requester_role", "purpose", "patient_category", "condition",
                        "purpose_text", "field", "canonical_field", "group", "sensitivity", "decision"])
            for ex in rows:
                for fld in ex["requested_fields"]:
                    canon = ex["canonical_fields"][fld]
                    w.writerow([ex["id"], ex["requester_role"], ex["purpose"], ex["patient_category"],
                                ex["condition"] or "", ex["purpose_text"], fld, canon, FIELDS[canon][1],
                                FIELDS[canon][2], ex["labels"][fld][0]])
        decisions = Counter(d for ex in rows for d, _ in ex["labels"].values())
        stats["splits"][name] = {
            "requests": len(rows),
            "field_decisions": sum(decisions.values()),
            "decisions": dict(decisions),
            "requests_with_no_excessive_field": sum(all(d != "excessive" for d, _ in ex["labels"].values()) for ex in rows),
            "period_too_long": sum(ex["requested_days"] > PURPOSES[ex["purpose"]].max_days for ex in rows),
            "held_out_combination_requests": sum(ex["held_out_combination"] for ex in rows),
            "renamed_fields": sum(1 for ex in rows for w, c in ex["canonical_fields"].items() if w != c),
            "avg_fields_per_request": round(sum(len(ex["requested_fields"]) for ex in rows) / len(rows), 2),
        }

    # Gold review set: requests spread across purposes, for clinician checking
    rng = random.Random(SEED + 1)

    def spread(rows, n):
        by_purpose, picked = {}, []
        for ex in rows:
            by_purpose.setdefault(ex["purpose"], []).append(ex)
        while len(picked) < n:
            for pu in sorted(by_purpose):
                if by_purpose[pu] and len(picked) < n:
                    picked.append(by_purpose[pu].pop(rng.randrange(len(by_purpose[pu]))))
        return picked

    gold = spread(splits["test"], N_GOLD_TEST) + spread(splits["challenge"], N_GOLD_CHALLENGE)
    with open(OUT / "gold_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["request_id", "requester_role", "purpose", "patient_category", "purpose_text", "requested_days",
                    "field", "field_meaning", "proposed_decision", "proposed_reason",
                    "clinician_decision", "clinician_comment"])
        for ex in gold:
            for fld in ex["requested_fields"]:
                d, r = ex["labels"][fld]
                w.writerow([ex["id"], REQUESTER_ROLES[ex["requester_role"]], PURPOSES[ex["purpose"]].label,
                            PATIENT_CATEGORIES[ex["patient_category"]], ex["purpose_text"], ex["requested_days"],
                            fld, FIELDS[ex["canonical_fields"][fld]][0], d, r, "", ""])
    stats["gold_review"] = {"requests": len(gold), "rows": sum(len(ex["requested_fields"]) for ex in gold)}
    stats["taxonomy"] = {"requester_roles": len(REQUESTER_ROLES), "purposes": len(PURPOSES),
                         "patient_categories": len(PATIENT_CATEGORIES),
                         "conditions_in_training": len(ALL_CONDITIONS) - len(UNSEEN_CONDITIONS),
                         "conditions_challenge_only": len(UNSEEN_CONDITIONS),
                         "field_synonyms_challenge_only": len(FIELD_SYNONYMS),
                         "fields": len(FIELDS)}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    s = write(*generate())
    print(json.dumps(s, indent=2))
