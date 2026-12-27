"""Trains and evaluates the two models and saves them to model/.

    python train.py

1. Over-collection model: TF-IDF (with purpose x field cross tokens) + logistic regression.
   Input  : a (purpose description, data field) pair
   Output : probability that the field is excessive for that purpose

2. Purpose classifier: TF-IDF + logistic regression.
   Input  : a purpose description
   Output : the most likely purpose category (used to pick the rule set, and to flag a
            description that does not match the category the organisation declared)

Metrics are computed on purpose phrasings the models never saw and written to
model/metrics.json.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from .features import make_pair, pair_analyzer, purpose_tokens
from .generate_dataset import DATASET_PATH, write_dataset

MODEL_DIR = Path(__file__).parent / "model"
MODEL_PATH = MODEL_DIR / "overcollection_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
SEED = 42


def _prf(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f), 4),
        # The classes are imbalanced (most fields are excessive for any one purpose),
        # so these two are the fairer summary numbers.
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
    }


def train(verbose: bool = True):
    write_dataset()
    df = pd.read_csv(DATASET_PATH)
    train_df, test_df = df[df.split == "train"], df[df.split == "test"]

    # ---------------------------------------------------- 1. over-collection model
    pair_model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer=pair_analyzer, sublinear_tf=True, min_df=1)),
            ("clf", LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced", random_state=SEED)),
        ]
    )
    x_train = [make_pair(p, f) for p, f in zip(train_df.purpose, train_df.field)]
    x_test = [make_pair(p, f) for p, f in zip(test_df.purpose, test_df.field)]
    y_train, y_test = train_df.excessive.values, test_df.excessive.values
    pair_model.fit(x_train, y_train)
    pred = pair_model.predict(x_test)

    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    model_metrics = _prf(y_test, pred)
    model_metrics["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

    # Baselines that ignore the purpose, for comparison in the report.
    sensitivity_baseline = _prf(y_test, (test_df.sensitivity.values == 3).astype(int))
    always_baseline = _prf(y_test, [1] * len(y_test))

    # ------------------------------------------------------- 2. purpose classifier
    phrases = train_df.drop_duplicates("purpose")
    test_phrases = test_df.drop_duplicates("purpose")
    purpose_model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer=purpose_tokens, sublinear_tf=True)),
            ("clf", LogisticRegression(C=20.0, max_iter=3000, random_state=SEED)),
        ]
    )
    purpose_model.fit(list(phrases.purpose), list(phrases.category))
    purpose_pred = purpose_model.predict(list(test_phrases.purpose))
    purpose_accuracy = round(float(accuracy_score(test_phrases.category, purpose_pred)), 4)

    metrics = {
        "note": "Synthetic dataset. Test rows use purpose phrasings never seen in training.",
        "dataset": {
            "rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_phrasings": int(phrases.shape[0]),
            "test_phrasings": int(test_phrases.shape[0]),
            "purpose_categories": int(df.category.nunique()),
            "data_fields": int(df.field.nunique()),
            "share_excessive": round(float(df.excessive.mean()), 4),
        },
        "overcollection_model": {
            "algorithm": "TF-IDF (purpose x field cross tokens) + logistic regression",
            "features": int(len(pair_model.named_steps["tfidf"].vocabulary_)),
            "test": model_metrics,
        },
        "baselines_on_same_test_set": {
            "flag_every_high_sensitivity_field": sensitivity_baseline,
            "flag_every_field": always_baseline,
        },
        "purpose_classifier": {
            "algorithm": "TF-IDF + logistic regression",
            "classes": int(len(purpose_model.classes_)),
            "test_accuracy": purpose_accuracy,
        },
        "sklearn_version": sklearn.__version__,
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {"pair_model": pair_model, "purpose_model": purpose_model, "sklearn_version": sklearn.__version__},
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    if verbose:
        m = model_metrics
        print(f"Dataset: {len(train_df)} train rows, {len(test_df)} test rows (unseen phrasings)")
        print("\nOver-collection model on the test set (positive class = excessive)")
        row = "  precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}  macro-F1 {macro_f1:.3f}  balanced accuracy {balanced_accuracy:.3f}"
        print(row.format(**m))
        print(f"  confusion matrix: TN {tn}  FP {fp}  FN {fn}  TP {tp}")
        print("\nBaseline: flag every high-sensitivity field, ignoring the purpose")
        print(row.format(**sensitivity_baseline))
        print("\nBaseline: flag every field")
        print(row.format(**always_baseline))
        print(f"\nPurpose classifier test accuracy: {purpose_accuracy:.3f} over {len(test_phrases)} unseen phrasings")
        print(f"\nSaved model to {MODEL_PATH}")
        print(f"Saved metrics to {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train()
