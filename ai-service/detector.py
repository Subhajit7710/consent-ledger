"""Over-collection detector: hospital detector + the original general detector.

`Detector` (bottom of this file) routes every request to one of two engines:
    hospital - HospitalDetector below (purpose, requester role, patient category)
    general  - general/detector.py, the project's original over-collection detector for
               20 everyday purposes (job screening, loans, KYC, delivery, marketing ...)
Both return the same keys, plus an `overcollection` block that says whether the request
asks for more data, or a longer period, than the purpose needs.

Hospital detector
-----------------

For every requested field the detector returns a decision:
    necessary  - needed for this purpose, requester and patient
    optional   - sometimes justified; the patient may ask why
    excessive  - NOT required; recommended to remove
with a one-line reason, plus three lists the patient can act on
(minimum_necessary_fields, optional_fields, not_required_fields) and a 0-100 risk score.
The patient always makes the final decision and may still share a field that is not required.

Engine: the TF-IDF + logistic-regression baseline (model/overcollection_model.joblib).
The fine-tuned small LLM (next stage) will plug in here as the primary engine, with this
model as the fallback.

Context: purpose category, requester role and patient category. Until the smart contract
stores the patient category separately, it travels inside the purpose category string as
"<purpose>|<patient_category>", e.g. "cashless_claim|senior_citizen".
"""
import math
import re
from pathlib import Path

import joblib
import sklearn

from features import describe_token, make_pair, stem
from knowledge_base import (
    ALL_CONDITIONS, FIELDS, GROUP_LABELS, PATIENT_CATEGORIES, PURPOSES, REQUESTER_ROLES,
    SENSITIVITY_LABELS, SPECIAL_FIELDS, Context, detect_condition, field_info, label_field, normalise_field,
)

MODEL_PATH = Path(__file__).parent / "model" / "overcollection_model.joblib"
DETECTOR_VERSION = "2.1.0"
CATEGORY_CONFIDENCE = 0.35
RISK_MEDIUM, RISK_HIGH = 20, 50
EXCESS_WEIGHT = {"necessary": 0.0, "optional": 0.15}


def parse_category(value):
    """'cashless_claim|minor' -> ('cashless_claim', 'minor'); unknown parts -> None."""
    if not value:
        return None, None
    purpose, _, patient = str(value).partition("|")
    return (purpose if purpose in PURPOSES else None), (patient if patient in PATIENT_CATEGORIES else None)


class HospitalDetector:
    def __init__(self, model_path: Path = MODEL_PATH, llm=None):
        self.llm = llm  # LLMEngine or None: the fine-tuned LLM, asked first when it is available
        bundle = None
        if model_path.exists():
            try:
                bundle = joblib.load(model_path)
                if bundle.get("sklearn_version") != sklearn.__version__ or "field_model" not in bundle:
                    bundle = None
            except Exception:
                bundle = None
        if bundle is None:
            from train import train

            train(verbose=False)
            bundle = joblib.load(model_path)
        self.field_model = bundle["field_model"]
        self.purpose_model = bundle["purpose_model"]
        self.classes = list(self.field_model.named_steps["clf"].classes_)
        tfidf = self.field_model.named_steps["tfidf"]
        self._names = tfidf.get_feature_names_out()
        self._coef = self.field_model.named_steps["clf"].coef_

    def classify_purpose(self, text):
        if not text or not text.strip():
            return None, 0.0
        proba = self.purpose_model.predict_proba([text])[0]
        i = int(proba.argmax())
        return str(self.purpose_model.classes_[i]), float(proba[i])

    def _signals(self, doc, decision, top=3):
        row = self.field_model.named_steps["tfidf"].transform([doc])
        k = self.classes.index(decision)
        scored = sorted(((float(v * self._coef[k][i]), self._names[i]) for i, v in zip(row.indices, row.data)), reverse=True)
        out, seen = [], set()
        for weight, token in scored:
            if weight <= 0:
                break
            ctx, data = describe_token(token)
            if (ctx, data) in seen:
                continue
            seen.add((ctx, data))
            out.append({"context": ctx, "data": data, "supports": decision, "weight": round(weight, 3)})
            if len(out) == top:
                break
        return out

    def analyze(self, purpose, data_fields, purpose_category=None, requester_role=None,
                patient_category=None, duration_seconds=None):
        purpose = (purpose or "").strip()
        declared, cat_from_string = parse_category(purpose_category)
        patient = patient_category if patient_category in PATIENT_CATEGORIES else (cat_from_string or "adult")
        predicted, confidence = self.classify_purpose(purpose)
        category = declared or (predicted if confidence >= CATEGORY_CONFIDENCE else None)
        role = requester_role if requester_role in REQUESTER_ROLES else (PURPOSES[category].role if category else "unknown")
        mismatch = bool(declared and predicted and predicted != declared and confidence >= 0.5)
        condition = detect_condition(purpose)
        purpose_label = PURPOSES[category].label.lower() if category else "the stated purpose"

        fields, seen = [], set()
        for raw in data_fields or []:
            key = normalise_field(raw)
            if key and key not in seen:
                seen.add(key)
                fields.append(key)

        docs = [make_pair(role, patient, purpose, f) for f in fields]
        probas = self.field_model.predict_proba(docs) if fields else []

        # ---- the fine-tuned LLM decides first; TF-IDF fills in when it is unavailable or skips a field
        llm_fields, llm_note, llm_seconds = {}, "not configured", None
        if self.llm is not None and fields:
            if duration_seconds:
                days = max(1, int(round(duration_seconds / 86400)))
            else:
                days = PURPOSES[category].max_days if category else 30
            prompt = self.llm.user_prompt(
                REQUESTER_ROLES.get(role, "Unknown requester"),
                PURPOSES[category].label if category else "Other / not listed",
                purpose or "Not stated", PATIENT_CATEGORIES[patient], days, fields)
            answer, info = self.llm.ask(prompt)
            if answer is None:
                llm_note = info
            else:
                llm_fields = {normalise_field(k): v for k, v in answer["fields"].items()}
                llm_seconds, llm_note = info, "used"

        results = []
        for f, doc, proba in zip(fields, docs, probas):
            info = field_info(f)
            p = dict(zip(self.classes, (float(v) for v in proba)))
            decision = max(p, key=p.get)
            engine, llm_reason = "tfidf", None
            if f in llm_fields:
                (decision, llm_reason), engine = llm_fields[f], "llm"

            # Safety guard: sensitive health data is never "necessary" unless the context explains it.
            guarded = False
            if decision == "necessary" and info["recognised"] and f in SPECIAL_FIELDS and category:
                if label_field(Context(category, patient, condition), f)[0] != "necessary":
                    decision, guarded = "optional", True

            # Reason: the knowledge-base reason when it agrees, otherwise a model reason.
            reason = None
            if engine == "llm":
                reason = llm_reason or {
                    "necessary": f"Needed for {purpose_label}.",
                    "optional": f"Sometimes needed for {purpose_label}; you may ask why.",
                    "excessive": f"Not required for {purpose_label}.",
                }[decision]
            elif info["recognised"] and category:
                kb_decision, kb_reason = label_field(Context(category, patient, condition), f)
                if kb_decision == decision:
                    reason = kb_reason
            if guarded:
                reason = ("Sensitive health data: the AI rates it as needed, but share it only if the request is "
                          "really about a related condition." if engine == "llm" else
                          "Sensitive health data: share it only if the request is really about a related condition.")
            if reason is None:
                reason = {
                    "necessary": f"The model rates this as needed for {purpose_label} ({p['necessary']:.0%}).",
                    "optional": f"The model is not sure this is needed for {purpose_label}; you may ask why.",
                    "excessive": f"The model rates this as not required for {purpose_label} ({p['excessive']:.0%}).",
                }[decision]
            if not info["recognised"] and engine == "tfidf":
                reason = "Unrecognised data type, judged from its name. " + reason

            results.append({
                "field": f, "label": info["label"], "group": info["group"],
                "group_label": GROUP_LABELS.get(info["group"], info["group"]),
                "sensitivity": SENSITIVITY_LABELS[info["sensitivity"]], "recognised": info["recognised"],
                "decision": decision, "verdict": "questionable" if guarded else decision,
                "engine": engine,
                "probabilities": {k: round(v, 3) for k, v in p.items()},
                "model_probability_excessive": round(p.get("excessive", 0.0), 3),
                "reason": reason, "signals": self._signals(doc, decision) if engine == "tfidf" else [],
                "_w": info["sensitivity"],
                "_x": (0.45 if guarded else EXCESS_WEIGHT.get(decision, 0.9) if engine == "llm"
                       else EXCESS_WEIGHT.get(decision, 0.6 + 0.4 * p.get("excessive", 0.0))),
            })

        # ---- access period
        duration, penalty = None, 0.0
        if duration_seconds:
            days = duration_seconds / 86400
            duration = {"requested_days": round(days, 2), "typical_max_days": None, "excessive": False,
                        "message": "No typical period is known for this purpose."}
            if category:
                mx = PURPOSES[category].max_days
                duration["typical_max_days"] = mx
                if days > mx:
                    duration["excessive"] = True
                    duration["message"] = (f"Access is requested for {_days(days)}, longer than the {mx} days "
                                           f"{purpose_label} typically needs. You can grant a shorter period.")
                    penalty = min(15.0, 5.0 * math.log2(days / mx) + 5.0)
                else:
                    duration["message"] = f"The requested period ({_days(days)}) is within the {mx} days typical for {purpose_label}."

        # ---- risk score: sensitivity-weighted share of unnecessary data, plus the worst field
        if results:
            tw = sum(r["_w"] for r in results)
            mean = sum(r["_w"] * r["_x"] for r in results) / tw
            worst = max(r["_x"] * r["_w"] / 3 for r in results)
            score = 100 * (0.6 * mean + 0.4 * worst)
        else:
            score = 0.0
        if mismatch:
            score = max(score + 10, 30.0)
        risk = int(round(min(100.0, score + penalty)))
        level = "high" if risk >= RISK_HIGH else "medium" if risk >= RISK_MEDIUM else "low"
        for r in results:
            del r["_w"], r["_x"]

        necessary = [r["field"] for r in results if r["decision"] == "necessary"]
        optional = [r["field"] for r in results if r["decision"] == "optional"]
        not_required = [r["field"] for r in results if r["decision"] == "excessive"]
        labels = {r["field"]: r["label"] for r in results}

        warnings = []
        if mismatch:
            warnings.append(f"The description reads more like '{PURPOSES[predicted].label}' than the declared "
                            f"category '{PURPOSES[declared].label}'.")
        if not category:
            warnings.append("The purpose did not match a known hospital purpose, so only the model was used.")
        if patient == "minor":
            warnings.append("The patient is a minor: a parent or guardian must give consent.")
        if duration and duration["excessive"]:
            warnings.append(duration["message"])

        if not_required:
            summary = (f"{len(not_required)} of {len(results)} requested items are not required for {purpose_label}: "
                       f"{', '.join(labels[f] for f in not_required)}. You can still share them if you choose.")
        elif optional:
            summary = f"Everything requested can be justified for {purpose_label}, but check: {', '.join(labels[f] for f in optional)}."
        elif results:
            summary = f"The requested data is in line with what {purpose_label} needs."
        else:
            summary = "No data fields were requested."

        return {
            "purpose": {
                "description": purpose, "declared_category": declared, "predicted_category": predicted,
                "prediction_confidence": round(confidence, 3), "category_used": category,
                "category_label": PURPOSES[category].label if category else None, "mismatch": mismatch,
                "requester_role": role, "requester_role_label": REQUESTER_ROLES.get(role, "Unknown requester"),
                "patient_category": patient, "patient_category_label": PATIENT_CATEGORIES[patient],
                "detected_condition": condition,
            },
            "risk_score": risk, "risk_level": level, "summary": summary, "warnings": warnings,
            "fields": results,
            "minimum_necessary_fields": necessary,
            "optional_fields": optional,
            "not_required_fields": not_required,
            # names kept for the existing frontend
            "excessive_fields": not_required,
            "questionable_fields": [r["field"] for r in results if r["verdict"] == "questionable"],
            "suggested_fields": necessary + optional,
            "duration": duration,
            "detector": {
                "version": DETECTOR_VERSION,
                "engine": (f"fine-tuned LLM ({self.llm.model} via Ollama)" if llm_fields
                           else "TF-IDF + logistic regression (fallback)"),
                "llm": {"used": bool(llm_fields), "note": llm_note, "seconds": llm_seconds,
                        "fields_decided": sum(r["engine"] == "llm" for r in results),
                        "model": self.llm.model if self.llm else None},
                "advisory_only": True,
            },
        }


def _days(days):
    if days >= 1:
        n = round(days, 1)
        n = int(n) if n == int(n) else n
        return f"{n} day{'s' if n != 1 else ''}"
    hours = days * 24
    if hours >= 1:
        n = round(hours, 1)
        n = int(n) if n == int(n) else n
        return f"{n} hour{'s' if n != 1 else ''}"
    return f"{max(1, round(hours * 60))} minutes"


# ====================================================================== routing

SECTORS = {"hospital": "Hospital", "general": "Other organisations"}

CLINICAL_STEMS = (
    "hospital", "patient", "clinic", "doctor", "physician", "nurs", "surg", "scan", "x-ray", "xray",
    "ultrasound", "radiolog", "blood", "laborator", "patholog", "diagnos", "treatment", "therap", "medic",
    "pharmac", "prescri", "admission", "admitt", "discharg", "vaccin", "immunis", "telemedicine",
    "consultation", "disease", "illness", "health", "pregnan", "antenatal", "dental",
)
CLINICAL_WORDS = {"ward", "icu", "opd", "mri", "ct", "lab", "ipd", "ot"}


def is_clinical_text(text):
    words = re.findall(r"[a-z][a-z-]*", (text or "").lower())
    if detect_condition(text or ""):
        return True
    return any(w in CLINICAL_WORDS or w.startswith(CLINICAL_STEMS) for w in words)


def overcollection_block(report):
    """Plain over-collection verdict shared by both engines."""
    fields = report["fields"]
    not_required = report["not_required_fields"]
    too_long = bool(report.get("duration") and report["duration"].get("excessive"))
    return {
        "detected": bool(not_required) or too_long,
        "requested_count": len(fields),
        "not_required_count": len(not_required),
        "share_not_required": round(len(not_required) / len(fields), 3) if fields else 0.0,
        "high_sensitivity_not_required": [
            f["field"] for f in fields if f["decision"] == "excessive" and f["sensitivity"] == "high"
        ],
        "period_too_long": too_long,
    }


class Detector:
    """Routes each request to the hospital or the general over-collection detector."""

    def __init__(self):
        from general.detector import Detector as GeneralDetector

        from llm_engine import LLMEngine

        self.hospital = HospitalDetector(llm=LLMEngine())
        self.general = GeneralDetector()

    def pick_sector(self, purpose, purpose_category=None, requester_role=None, patient_category=None, sector=None):
        if sector in SECTORS:
            return sector
        from general.knowledge_base import PURPOSES as GENERAL_PURPOSES

        if purpose_category:
            if parse_category(purpose_category)[0] or "|" in purpose_category:
                return "hospital"
            if purpose_category in GENERAL_PURPOSES:
                return "general"
        if requester_role in REQUESTER_ROLES or patient_category in PATIENT_CATEGORIES:
            return "hospital"
        # Free text only. Each purpose classifier was trained on its own sector and is
        # over-confident outside it, so a visible clinical word or condition decides instead.
        return "hospital" if is_clinical_text(purpose) else "general"

    def analyze(self, purpose, data_fields, purpose_category=None, requester_role=None,
                patient_category=None, duration_seconds=None, sector=None):
        sector = self.pick_sector(purpose, purpose_category, requester_role, patient_category, sector)
        if sector == "hospital":
            report = self.hospital.analyze(purpose, data_fields, purpose_category, requester_role,
                                           patient_category, duration_seconds)
        else:
            category = purpose_category if purpose_category and "|" not in purpose_category else None
            report = self.general.analyze(purpose, data_fields, category, duration_seconds)
        report["sector"] = sector
        report["sector_label"] = SECTORS[sector]
        report["overcollection"] = overcollection_block(report)
        report["detector"]["sector"] = sector
        return report


def catalog():
    """Fields and purposes of both sectors; each purpose and field says which sector it belongs to."""
    from general.detector import catalog as general_catalog

    general = general_catalog()
    hospital_fields = {k: {"field": k, "label": v[0], "group": v[1], "group_label": GROUP_LABELS[v[1]],
                           "sensitivity": SENSITIVITY_LABELS[v[2]], "sectors": ["hospital"]}
                       for k, v in FIELDS.items()}
    for f in general["fields"]:
        if f["field"] in hospital_fields:
            hospital_fields[f["field"]]["sectors"].append("general")
        else:
            hospital_fields[f["field"]] = {**f, "sectors": ["general"]}
    return {
        "sectors": [{"sector": k, "label": v} for k, v in SECTORS.items()],
        "fields": list(hospital_fields.values()),
        "purposes": [{"category": k, "label": p.label, "sector": "hospital", "requester_role": p.role,
                      "requester_role_label": REQUESTER_ROLES[p.role], "typical_max_days": p.max_days}
                     for k, p in PURPOSES.items()]
                    + [{**p, "sector": "general"} for p in general["purposes"]],
        "requester_roles": [{"role": k, "label": v} for k, v in REQUESTER_ROLES.items()],
        "patient_categories": [{"category": k, "label": v} for k, v in PATIENT_CATEGORIES.items()],
    }
