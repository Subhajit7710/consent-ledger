"""Builds the labelled dataset: data/consent_requests.csv

Every row is one (purpose description, data field) pair with a label:

    excessive = 0  the field is necessary or sometimes justified for that purpose
    excessive = 1  the field goes beyond what the purpose needs

The dataset is SYNTHETIC. Labels come from the knowledge base (knowledge_base.py), not
from real consent requests. Say so in your report.

Split:
    train  - 8 purpose phrasings per category
    test   - 3 differently-worded phrasings per category that the model never trains on
"""
import csv
from pathlib import Path

from .knowledge_base import FIELDS, PURPOSES, rule_verdict

DATA_DIR = Path(__file__).parent / "data"
DATASET_PATH = DATA_DIR / "consent_requests.csv"
COLUMNS = ["split", "category", "purpose", "field", "group", "sensitivity", "rule_label", "excessive"]


def build_rows():
    rows = []
    for category, purpose in PURPOSES.items():
        for split, phrases in (("train", purpose["train_phrases"]), ("test", purpose["test_phrases"])):
            for phrase in phrases:
                for field, (_, group, sensitivity) in FIELDS.items():
                    verdict = rule_verdict(category, field)
                    rows.append(
                        {
                            "split": split,
                            "category": category,
                            "purpose": phrase,
                            "field": field,
                            "group": group,
                            "sensitivity": sensitivity,
                            "rule_label": verdict,
                            "excessive": int(verdict == "not_needed"),
                        }
                    )
    return rows


def write_dataset(path: Path = DATASET_PATH):
    rows = build_rows()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    rows = write_dataset()
    train = sum(r["split"] == "train" for r in rows)
    excessive = sum(r["excessive"] for r in rows)
    print(f"Wrote {len(rows)} rows to {DATASET_PATH}")
    print(f"  train: {train}   test: {len(rows) - train}")
    print(f"  excessive: {excessive}   appropriate: {len(rows) - excessive}")
    print(f"  purposes: {len(PURPOSES)}   data fields: {len(FIELDS)}")
