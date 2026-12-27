"""Run from the ai-service folder:  python -m pytest -q"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from app import app
from detector import Detector, parse_category
from features import make_pair, pair_analyzer
from generate_dataset import OUT, SYSTEM_PROMPT
from knowledge_base import FIELD_SYNONYMS, FIELDS, Context, detect_condition, label_field

DAY = 86400


@pytest.fixture(scope="module")
def detector():
    return Detector()


def decisions(report):
    return {f["field"]: f["decision"] for f in report["fields"]}


# ------------------------------------------------------------------ knowledge base
def test_context_changes_the_decision_for_the_same_field():
    insurer_appendix = Context("cashless_claim", "adult", "appendicitis")
    insurer_depression = Context("cashless_claim", "adult", "depression")
    assert label_field(insurer_appendix, "mental_health_records")[0] == "excessive"
    assert label_field(insurer_depression, "mental_health_records")[0] == "necessary"


def test_patient_category_rules():
    assert label_field(Context("medicine_dispensing", "minor"), "guardian_details")[0] == "necessary"
    assert label_field(Context("medicine_dispensing", "minor"), "height_weight")[0] == "necessary"
    assert label_field(Context("radiology_scan", "pregnant_patient"), "pregnancy_status")[0] == "necessary"
    assert label_field(Context("fitness_certificate", "pregnant_patient"), "pregnancy_status")[0] == "excessive"
    assert label_field(Context("health_camp_marketing", "minor"), "phone_number")[0] == "excessive"


def test_research_needs_de_identified_data():
    decision, reason = label_field(Context("retrospective_research", "adult", "diabetes"), "full_name")
    assert decision == "excessive" and "de-identified" in reason


def test_condition_detection():
    assert detect_condition("Cashless claim for a caesarean delivery") == "childbirth"
    assert detect_condition("Claim for bipolar disorder") is None  # challenge-only condition


# ------------------------------------------------------------------ dataset
def test_dataset_files_and_format():
    for split in ("train", "val", "test", "challenge"):
        assert (OUT / f"sft_{split}.jsonl").exists()
    first = json.loads((OUT / "sft_test.jsonl").open(encoding="utf-8").readline())
    system, user, assistant = first["messages"]
    assert system["content"] == SYSTEM_PROMPT
    assert "Requester role:" in user["content"] and "Patient category:" in user["content"]
    answer = json.loads(assistant["content"])
    assert {"fields", "not_required", "minimum_necessary", "optional", "period"} <= set(answer)
    for f in answer["fields"]:
        assert f["decision"] in ("necessary", "optional", "excessive") and f["reason"]


def test_challenge_split_uses_unseen_names():
    rows = [json.loads(line) for line in (OUT / "requests_challenge.jsonl").open(encoding="utf-8")]
    renamed = [w for r in rows for w, c in r["canonical_fields"].items() if w != c]
    assert renamed and all(w in FIELD_SYNONYMS for w in renamed)
    train_fields = {f for line in (OUT / "requests_train.jsonl").open(encoding="utf-8")
                    for f in json.loads(line)["requested_fields"]}
    assert train_fields <= set(FIELDS)


# ------------------------------------------------------------------ detector
def test_insurer_asking_for_hiv_and_mental_health_is_flagged(detector):
    report = detector.analyze(
        "Cashless claim for hospitalisation due to appendicitis",
        ["full_name", "insurance_policy_details", "current_diagnosis", "discharge_summary",
         "hiv_status", "mental_health_records"],
        "cashless_claim|adult", duration_seconds=30 * DAY)
    assert set(report["not_required_fields"]) == {"hiv_status", "mental_health_records"}
    assert {"full_name", "insurance_policy_details", "current_diagnosis", "discharge_summary"} <= set(
        report["minimum_necessary_fields"])
    assert report["risk_level"] == "high"
    assert report["purpose"]["requester_role"] == "insurer_tpa"
    assert "You can still share them" in report["summary"]


def test_minimal_request_is_low_risk(detector):
    report = detector.analyze("SMS reminders for upcoming appointments", ["full_name", "phone_number"],
                              "appointment_reminders|adult", duration_seconds=30 * DAY)
    assert report["not_required_fields"] == [] and report["risk_level"] == "low"


def test_patient_category_travels_in_the_category_string(detector):
    assert parse_category("medicine_dispensing|minor") == ("medicine_dispensing", "minor")
    report = detector.analyze("Hospital pharmacy filling the prescription for pneumonia",
                              ["full_name", "prescriptions", "guardian_details", "hiv_status"],
                              "medicine_dispensing|minor")
    d = decisions(report)
    assert d["guardian_details"] == "necessary" and d["hiv_status"] == "excessive"
    assert any("minor" in w for w in report["warnings"])


def test_marketing_to_a_minor_is_not_required(detector):
    report = detector.analyze("Inviting patients to a free health camp on diabetes", ["phone_number"],
                              "health_camp_marketing|minor")
    assert report["not_required_fields"] == ["phone_number"]


def test_long_period_is_flagged(detector):
    fields = ["full_name", "phone_number"]
    short = detector.analyze("Appointment reminders", fields, "appointment_reminders", duration_seconds=30 * DAY)
    long = detector.analyze("Appointment reminders", fields, "appointment_reminders", duration_seconds=900 * DAY)
    assert long["duration"]["excessive"] and long["risk_score"] > short["risk_score"]


def test_unknown_field_names_are_still_scored(detector):
    report = detector.analyze("Cashless claim for appendicitis", ["full_name", "salary_slip"], "cashless_claim")
    f = next(x for x in report["fields"] if x["field"] == "salary_slip")
    assert f["recognised"] is False and f["reason"].startswith("Unrecognised")


def test_features_include_context_crosses():
    tokens = pair_analyzer(make_pair("insurer_tpa", "minor", "claim for HIV treatment", "hiv_status"))
    assert "R=insurer_tpa|F=hiv_status" in tokens
    assert "C=minor|F=hiv_status" in tokens
    assert "RC=insurer_tpa&minor|F=hiv_status" in tokens
    assert "p=hiv|F=hiv_status" in tokens


def test_api_endpoints():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    catalog = client.get("/catalog").json()
    hospital_purposes = [p for p in catalog["purposes"] if p["sector"] == "hospital"]
    assert len(hospital_purposes) == 19 and len(catalog["patient_categories"]) == 5
    assert {s["sector"] for s in catalog["sectors"]} == {"hospital", "general"}
    r = client.post("/analyze", json={
        "purpose": "Cashless claim for appendicitis", "purpose_category": "cashless_claim",
        "patient_category": "senior_citizen", "data_fields": ["full_name", "hiv_status"],
        "duration_seconds": 30 * DAY})
    assert r.status_code == 200
    body = r.json()
    assert body["not_required_fields"] == ["hiv_status"]
    assert body["purpose"]["patient_category"] == "senior_citizen"
    assert client.post("/analyze", json={"purpose": "", "data_fields": ["email"]}).status_code == 422
    metrics = client.get("/metrics").json()
    assert "challenge" in metrics["hospital"]["tfidf_logreg"]
    assert 0 < metrics["general"]["overcollection_model"]["test"]["f1"] <= 1
