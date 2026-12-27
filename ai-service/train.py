"""Trains and evaluates the TF-IDF baseline on the hospital dataset.

    python train.py

1. Field model: TF-IDF over (role, patient, purpose text, field) tokens + multinomial
   logistic regression -> necessary / optional / excessive for each requested field.
2. Purpose classifier: TF-IDF + logistic regression -> purpose category from free text.

The fine-tuned small LLM (llm/ folder, next stage) is compared against these numbers.
Everything is evaluated on the TEST split: purpose wordings never seen in training, and
about 47% of requests use (purpose, patient, condition) combinations never seen in training.
Results are written to model/metrics.json.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from features import make_pair, pair_analyzer, purpose_tokens
from generate_dataset import OUT as DATA_DIR
from generate_dataset import generate, write
from knowledge_base import FIELDS, Context, detect_condition, label_field

MODEL_DIR = Path(__file__).parent / "model"
MODEL_PATH = MODEL_DIR / "overcollection_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
LABELS = ["necessary", "optional", "excessive"]
SEED = 42


def load(split):
    path = DATA_DIR / f"field_pairs_{split}.csv"
    if not path.exists():
        write(*generate())
    return pd.read_csv(path, keep_default_na=False)


def scores(y_true, y_pred):
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0), 4),
        "per_class": {k: {m: round(report[k][m], 4) for m in ("precision", "recall", "f1-score")} for k in LABELS},
        "excessive_recall": round(report["excessive"]["recall"], 4),
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred":
                             confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
    }


def rule_predict(df, read_text):
    """Rule baselines. Rules only know canonical field names; an unknown name gets 'optional'."""
    out = []
    for p, c, t, f in zip(df.purpose, df.patient_category, df.purpose_text, df.field):
        if f not in FIELDS:
            out.append("optional")
            continue
        cond = detect_condition(t) if read_text else None
        out.append(label_field(Context(p, c, cond), f)[0])
    return out


def train(verbose=True):
    tr, te, ch = load("train"), load("test"), load("challenge")

    field_model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=pair_analyzer, sublinear_tf=True)),
        ("clf", LogisticRegression(C=10.0, max_iter=4000, class_weight="balanced", random_state=SEED)),
    ])
    x = lambda df: [make_pair(r, c, t, f) for r, c, t, f in zip(df.requester_role, df.patient_category, df.purpose_text, df.field)]
    field_model.fit(x(tr), tr.decision)
    pred = field_model.predict(x(te))

    purpose_model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=purpose_tokens, sublinear_tf=True)),
        ("clf", LogisticRegression(C=20.0, max_iter=4000, random_state=SEED)),
    ])
    ptr = tr.drop_duplicates("request_id")
    pte = te.drop_duplicates("request_id")
    purpose_model.fit(ptr.purpose_text, ptr.purpose)
    purpose_acc = accuracy_score(pte.purpose, purpose_model.predict(pte.purpose_text))

    pred_ch = field_model.predict(x(ch))

    def baselines(df):
        return {
            "sensitivity_only": scores(df.decision, ["excessive" if s == 3 else "necessary" for s in df.sensitivity]),
            "rules_without_reading_text": scores(df.decision, rule_predict(df, read_text=False)),
            "rules_with_keyword_condition (label source)": scores(df.decision, rule_predict(df, read_text=True)),
        }

    held = te.request_id.isin(set(json.loads(l)["id"] for l in open(DATA_DIR / "requests_test.jsonl")
                                  if json.loads(l)["held_out_combination"]))
    metrics = {
        "note": "Synthetic, rule-labelled hospital dataset. Test = unseen purpose wordings; "
                "held_out subset = unseen (purpose, patient, condition) combinations.",
        "dataset": {"train_field_rows": len(tr), "test_field_rows": len(te), "challenge_field_rows": len(ch),
                    "train_requests": int(ptr.shape[0]), "test_requests": int(pte.shape[0])},
        "tfidf_logreg": {"test": scores(te.decision, pred),
                         "test_held_out_combinations": scores(te.decision[held], pred[held.values]),
                         "challenge": scores(ch.decision, pred_ch)},
        "baselines": {"test": baselines(te), "challenge": baselines(ch)},
        "purpose_classifier_accuracy": round(purpose_acc, 4),
        "sklearn_version": sklearn.__version__,
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"field_model": field_model, "purpose_model": purpose_model,
                 "sklearn_version": sklearn.__version__}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    if verbose:
        row = "  {name:<52} macro-F1 {macro_f1:.3f}   excessive recall {excessive_recall:.3f}   accuracy {accuracy:.3f}"
        for split, label in (("test", f"TEST ({len(te)} field decisions)"), ("challenge", f"CHALLENGE ({len(ch)} field decisions)")):
            print(f"\n{label}")
            print(row.format(name="TF-IDF + logistic regression", **metrics["tfidf_logreg"][split]))
            if split == "test":
                print(row.format(name="  ...unseen combinations only", **metrics["tfidf_logreg"]["test_held_out_combinations"]))
            for name, m in metrics["baselines"][split].items():
                print(row.format(name=name, **m))
        print(f"\nPurpose classifier accuracy: {purpose_acc:.3f}")
        print(f"Saved {MODEL_PATH} and {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train()
