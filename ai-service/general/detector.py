"""Hybrid over-collection detector: rule baseline + trained model.

For every requested data field the detector combines

  * the RULE verdict from the knowledge base (necessary / optional / not needed for the
    purpose category), when the category and the field are both known, and
  * the MODEL's probability that the field is excessive for the purpose description,
    which also covers free-text purposes and field names the rules have never seen,

into one verdict, an explanation, and an overall 0-100 risk score. The detector only
advises: the user always makes the final decision.
"""
import math
import re
from pathlib import Path

import joblib
import sklearn

from .features import describe_token, make_pair, stem
from .knowledge_base import (
    FIELDS,
    GROUP_LABELS,
    PURPOSES,
    SENSITIVITY_LABELS,
    field_info,
    normalise_field,
    rule_verdict,
)

MODEL_PATH = Path(__file__).parent / "model" / "overcollection_model.joblib"
DETECTOR_VERSION = "1.1.0-general"

# Model-only thresholds (used when no rule applies)
P_EXCESSIVE = 0.70
P_QUESTIONABLE = 0.40
# Purpose-classifier confidence needed before its guess is used or reported as a mismatch
CATEGORY_CONFIDENCE = 0.35
MISMATCH_CONFIDENCE = 0.50

RISK_MEDIUM, RISK_HIGH = 20, 50

# Maps the five general verdicts onto the necessary / optional / excessive scale used by the
# hospital detector, so both produce the same not-required list for the user.
DECISION = {
    "necessary": "necessary",
    "likely_ok": "optional",
    "optional": "optional",
    "questionable": "optional",
    "excessive": "excessive",
}


class Detector:
    def __init__(self, model_path: Path = MODEL_PATH):
        bundle = None
        if model_path.exists():
            try:
                bundle = joblib.load(model_path)
                if bundle.get("sklearn_version") != sklearn.__version__:
                    bundle = None  # saved by a different scikit-learn: retrain
            except Exception:
                bundle = None
        if bundle is None:
            from .train import train

            train(verbose=False)
            bundle = joblib.load(model_path)
        self.pair_model = bundle["pair_model"]
        self.purpose_model = bundle["purpose_model"]
        tfidf = self.pair_model.named_steps["tfidf"]
        self._feature_names = tfidf.get_feature_names_out()
        self._coef = self.pair_model.named_steps["clf"].coef_[0]

    # ------------------------------------------------------------------ purpose

    def classify_purpose(self, text: str):
        """Most likely purpose category for a description, with its probability."""
        if not text or not text.strip():
            return None, 0.0
        proba = self.purpose_model.predict_proba([text])[0]
        best = int(proba.argmax())
        return str(self.purpose_model.classes_[best]), float(proba[best])

    # ---------------------------------------------------------------- explaining

    def _signals(self, purpose_text: str, field: str, towards_excessive: bool, top: int = 3):
        """The features that pushed this prediction hardest in its own direction."""
        tfidf = self.pair_model.named_steps["tfidf"]
        row = tfidf.transform([make_pair(purpose_text, field)])
        originals = {}
        for word in re.findall(r"[a-z]+", purpose_text.lower()):
            originals.setdefault(stem(word), word)

        scored = []
        for idx, value in zip(row.indices, row.data):
            contribution = float(value * self._coef[idx])
            if (contribution > 0) == towards_excessive and abs(contribution) > 1e-6:
                scored.append((abs(contribution), self._feature_names[idx]))
        scored.sort(reverse=True)

        signals, seen = [], set()
        for weight, token in scored:
            word, data = describe_token(token)
            word = originals.get(word, word) if word else None
            key = (word, data)
            if key in seen:
                continue
            seen.add(key)
            signals.append(
                {
                    "purpose_word": word,
                    "data": data,
                    "pushes_towards": "excessive" if towards_excessive else "appropriate",
                    "weight": round(weight, 3),
                }
            )
            if len(signals) == top:
                break
        return signals

    # ------------------------------------------------------------------ analysis

    def analyze(self, purpose: str, data_fields, purpose_category: str = None, duration_seconds: int = None):
        purpose = (purpose or "").strip()
        fields, seen = [], set()
        for raw in data_fields or []:
            key = normalise_field(raw)
            if key and key not in seen:
                seen.add(key)
                fields.append(key)

        declared = purpose_category if purpose_category in PURPOSES else None
        predicted, confidence = self.classify_purpose(purpose)
        if declared:
            category = declared
        elif predicted and confidence >= CATEGORY_CONFIDENCE:
            category = predicted
        else:
            category = None
        mismatch = bool(
            declared and predicted and predicted != declared and confidence >= MISMATCH_CONFIDENCE
        )
        category_label = PURPOSES[category]["label"] if category else None
        purpose_name = category_label.lower() if category_label else "the stated purpose"

        # The model reads the description plus, if declared, the category label.
        model_text = f"{PURPOSES[declared]['label']}. {purpose}" if declared else purpose
        probabilities = (
            self.pair_model.predict_proba([make_pair(model_text, f) for f in fields])[:, 1] if fields else []
        )

        results = []
        for field, p in zip(fields, probabilities):
            p = float(p)
            info = field_info(field)
            rule = rule_verdict(category, field) if category else None

            if rule == "necessary":
                verdict, excess = "necessary", 0.0
                reason = f"Normally required for {purpose_name}."
            elif rule == "optional":
                verdict, excess = "optional", 0.1
                reason = f"Sometimes needed for {purpose_name}. Share it only if it applies to your case."
            elif rule == "not_needed":
                if p >= 0.5:
                    verdict, excess = "excessive", 0.6 + 0.4 * p
                    reason = (
                        f"Not normally needed for {purpose_name}, and the model rates it "
                        f"{p:.0%} likely to be excessive."
                    )
                else:
                    verdict, excess = "questionable", 0.5
                    reason = (
                        f"Not on the usual list for {purpose_name}, although the model finds it "
                        f"plausible ({p:.0%} likely excessive). Ask why it is needed."
                    )
            else:  # no rule: unknown category or unrecognised field, model decides
                if p >= P_EXCESSIVE:
                    verdict, excess = "excessive", 0.6 + 0.4 * p
                    reason = f"The model rates this {p:.0%} likely to be excessive for {purpose_name}."
                elif p >= P_QUESTIONABLE:
                    verdict, excess = "questionable", 0.5
                    reason = f"The model is unsure ({p:.0%} likely excessive). Ask why it is needed."
                else:
                    verdict, excess = "likely_ok", 0.1
                    reason = f"The model finds this consistent with {purpose_name} ({p:.0%} likely excessive)."

            if not info["recognised"]:
                reason = "Unrecognised data type, judged from its name only. " + reason
            if verdict in ("excessive", "questionable") and info["sensitivity"] == 3:
                reason += " This is high-sensitivity data."

            results.append(
                {
                    "field": field,
                    "label": info["label"],
                    "group": info["group"],
                    "group_label": GROUP_LABELS.get(info["group"], info["group"]),
                    "sensitivity": SENSITIVITY_LABELS[info["sensitivity"]],
                    "recognised": info["recognised"],
                    "rule": rule,
                    "model_probability_excessive": round(p, 3),
                    "verdict": verdict,
                    "reason": reason,
                    "signals": self._signals(model_text, field, towards_excessive=p >= 0.5),
                    "_excess": excess,
                    "_weight": info["sensitivity"],
                }
            )

        # ------------------------------------------------------------- duration
        duration = None
        duration_penalty = 0.0
        if duration_seconds:
            requested_days = duration_seconds / 86400
            duration = {
                "requested_seconds": int(duration_seconds),
                "requested_days": round(requested_days, 2),
                "typical_max_days": None,
                "excessive": False,
                "message": "No typical period is known for this purpose.",
            }
            if category:
                max_days = PURPOSES[category]["max_days"]
                duration["typical_max_days"] = max_days
                if requested_days > max_days:
                    duration["excessive"] = True
                    duration["message"] = (
                        f"Access is requested for {_days(requested_days)}, longer than the "
                        f"{max_days} days {purpose_name} typically needs. You can approve a shorter period."
                    )
                    duration_penalty = min(15.0, 5.0 * math.log2(requested_days / max_days) + 5.0)
                else:
                    duration["message"] = (
                        f"The requested period ({_days(requested_days)}) is within the "
                        f"{max_days} days typical for {purpose_name}."
                    )

        # ----------------------------------------------------------- risk score
        if results:
            total_weight = sum(r["_weight"] for r in results)
            weighted_mean = sum(r["_weight"] * r["_excess"] for r in results) / total_weight
            worst = max(r["_excess"] * r["_weight"] / 3 for r in results)
            score = 100 * (0.6 * weighted_mean + 0.4 * worst)
        else:
            score = 0.0
        if mismatch:
            # A description that contradicts the declared category is never "low" risk.
            score = max(score + 10, 30.0)
        risk_score = int(round(min(100.0, score + duration_penalty)))
        risk_level = "high" if risk_score >= RISK_HIGH else "medium" if risk_score >= RISK_MEDIUM else "low"

        excessive = [r["field"] for r in results if r["verdict"] == "excessive"]
        questionable = [r["field"] for r in results if r["verdict"] == "questionable"]
        suggested = [r["field"] for r in results if r["verdict"] in ("necessary", "optional", "likely_ok")]
        for r in results:
            del r["_excess"], r["_weight"]
            # Three-way decision shared with the hospital detector.
            r["decision"] = DECISION[r["verdict"]]

        warnings = []
        if mismatch:
            warnings.append(
                f"The description reads more like '{PURPOSES[predicted]['label']}' than the declared "
                f"category '{PURPOSES[declared]['label']}'."
            )
        if not category:
            warnings.append("The purpose did not match a known category, so only the model was used.")
        if duration and duration["excessive"]:
            warnings.append(duration["message"])

        labels = {r["field"]: r["label"] for r in results}
        if excessive:
            names = ", ".join(labels[f] for f in excessive)
            summary = (
                f"{len(excessive)} of {len(results)} requested items go beyond what "
                f"{purpose_name} normally needs: {names}. You can still share them if you choose."
            )
        elif questionable:
            names = ", ".join(labels[f] for f in questionable)
            summary = f"Most of this request fits {purpose_name}, but check: {names}."
        elif results:
            summary = f"The requested data is in line with what {purpose_name} normally needs."
        else:
            summary = "No data fields were requested."

        return {
            "purpose": {
                "description": purpose,
                "declared_category": declared,
                "predicted_category": predicted,
                "prediction_confidence": round(confidence, 3),
                "category_used": category,
                "category_label": category_label,
                "mismatch": mismatch,
            },
            "risk_score": risk_score,
            "risk_level": risk_level,
            "summary": summary,
            "warnings": warnings,
            "fields": results,
            "minimum_necessary_fields": [r["field"] for r in results if r["decision"] == "necessary"],
            "optional_fields": [r["field"] for r in results if r["decision"] == "optional"],
            "not_required_fields": excessive,
            "excessive_fields": excessive,
            "questionable_fields": questionable,
            "suggested_fields": suggested,
            "duration": duration,
            "detector": {
                "version": DETECTOR_VERSION,
                "method": "rules + TF-IDF logistic regression",
                "advisory_only": True,
            },
        }


def _days(days: float) -> str:
    if days >= 1:
        n = round(days, 1)
        n = int(n) if n == int(n) else n
        return f"{n} day{'s' if n != 1 else ''}"
    hours = days * 24
    if hours >= 1:
        n = round(hours, 1)
        n = int(n) if n == int(n) else n
        return f"{n} hour{'s' if n != 1 else ''}"
    n = max(1, round(hours * 60))
    return f"{n} minute{'s' if n != 1 else ''}"


def catalog() -> dict:
    """Field taxonomy and purpose categories, for building forms in the frontend."""
    return {
        "fields": [
            {
                "field": name,
                "label": label,
                "group": group,
                "group_label": GROUP_LABELS[group],
                "sensitivity": SENSITIVITY_LABELS[sensitivity],
            }
            for name, (label, group, sensitivity) in FIELDS.items()
        ],
        "purposes": [
            {"category": key, "label": p["label"], "typical_max_days": p["max_days"]}
            for key, p in PURPOSES.items()
        ],
    }
