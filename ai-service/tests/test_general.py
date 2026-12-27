"""The original general over-collection detector (non-hospital purposes), reached through
the same router and API as the hospital detector.  Run:  python -m pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from app import app
from detector import Detector
from general.features import pair_analyzer, make_pair, stem
from general.knowledge_base import field_info, rule_verdict

DAY = 86400


@pytest.fixture(scope="module")
def detector():
    return Detector()


def verdicts(report):
    return {f["field"]: f["verdict"] for f in report["fields"]}


def test_recruiter_asking_for_medical_records_is_high_risk(detector):
    report = detector.analyze(
        "Job screening for a software developer role",
        ["full_name", "resume", "marksheet", "medical_records"],
        "job_screening",
        duration_seconds=30 * DAY,
    )
    v = verdicts(report)
    assert v["medical_records"] == "excessive"
    assert v["resume"] == v["marksheet"] == v["full_name"] == "necessary"
    assert report["risk_level"] == "high"
    assert report["excessive_fields"] == ["medical_records"]
    assert "medical_records" not in report["suggested_fields"]


def test_minimal_request_is_low_risk(detector):
    report = detector.analyze("Delivering the product you ordered", ["full_name", "delivery_address", "phone_number"], "ecommerce_delivery", duration_seconds=7 * DAY)
    assert report["risk_level"] == "low"
    assert report["excessive_fields"] == []
    assert report["duration"]["excessive"] is False


def test_free_text_purpose_without_category_uses_the_models(detector):
    report = detector.analyze("Send you our monthly newsletter", ["email", "aadhaar_number", "precise_location"])
    assert report["purpose"]["declared_category"] is None
    assert report["purpose"]["category_used"] == "marketing_newsletter"
    v = verdicts(report)
    assert v["email"] == "necessary"
    assert v["aadhaar_number"] == "excessive"
    assert v["precise_location"] == "excessive"


def test_unrecognised_field_is_scored_by_the_model(detector):
    report = detector.analyze("Send you our monthly newsletter", ["email", "Bank Passbook"])
    field = next(f for f in report["fields"] if f["field"] == "bank_passbook")
    assert field["recognised"] is False
    assert field["rule"] is None, field
    assert field["group"] == "financial"
    assert field["verdict"] == "excessive"


def test_long_access_period_is_flagged_and_raises_the_score(detector):
    fields = ["full_name", "delivery_address", "phone_number"]
    short = detector.analyze("Delivering your order", fields, "ecommerce_delivery", duration_seconds=7 * DAY)
    long = detector.analyze("Delivering your order", fields, "ecommerce_delivery", duration_seconds=365 * DAY)
    assert long["duration"]["excessive"] is True
    assert long["duration"]["typical_max_days"] == 30
    assert long["risk_score"] > short["risk_score"]


def test_description_contradicting_declared_category_is_flagged(detector):
    report = detector.analyze("Sending promotional offers by email", ["email", "full_name"], "loan_application", duration_seconds=3600)
    assert report["purpose"]["mismatch"] is True
    assert report["risk_level"] != "low"
    assert any("reads more like" in w for w in report["warnings"])


def test_every_field_gets_an_explanation(detector):
    report = detector.analyze("Assessing a personal loan application", ["pan_number", "contacts_list"], "loan_application", duration_seconds=30 * DAY)
    for field in report["fields"]:
        assert field["reason"]
        assert 0 <= field["model_probability_excessive"] <= 1
        assert field["signals"], "expected at least one influencing feature"


def test_report_is_deterministic(detector):
    args = ("Assessing a personal loan application", ["pan_number", "contacts_list"], "loan_application", None, None, 30 * DAY)
    assert detector.analyze(*args) == detector.analyze(*args)


def test_duplicate_and_messy_field_names_are_normalised(detector):
    report = detector.analyze("KYC for a bank account", ["PAN Number", "pan_number", " pan-number "], "kyc_verification")
    assert [f["field"] for f in report["fields"]] == ["pan_number"]


def test_rules_and_taxonomy():
    assert rule_verdict("job_screening", "resume") == "necessary"
    assert rule_verdict("job_screening", "photo") == "optional"
    assert rule_verdict("job_screening", "medical_records") == "not_needed"
    assert rule_verdict("no_such_category", "resume") is None
    assert rule_verdict("job_screening", "made_up_field") is None
    assert field_info("medical_records")["sensitivity"] == 3


def test_features_include_cross_tokens():
    tokens = pair_analyzer(make_pair("Assessing a loan", "bank_statement"))
    assert "p=loan|F=bank_statement" in tokens
    assert "p=loan|G=financial" in tokens
    assert stem("verification") == stem("verifying") == stem("verified")


def test_general_api():
    client = TestClient(app)
    catalog = client.get("/catalog").json()
    assert any(f["field"] == "marksheet" for f in catalog["fields"])
    assert any(p["category"] == "job_screening" for p in catalog["purposes"])

    response = client.post(
        "/analyze",
        json={
            "purpose": "Job screening",
            "purpose_category": "job_screening",
            "data_fields": ["resume", "medical_records"],
            "duration_seconds": 30 * DAY,
        },
    )
    assert response.status_code == 200
    assert response.json()["excessive_fields"] == ["medical_records"]

    assert client.post("/analyze", json={"purpose": "", "data_fields": ["email"]}).status_code == 422
    assert client.post("/analyze", json={"purpose": "x", "data_fields": []}).status_code == 422

    assert response.json()["sector"] == "general"
    assert response.json()["not_required_fields"] == ["medical_records"]
    assert response.json()["overcollection"]["detected"] is True


def test_router_picks_the_right_detector(detector):
    assert detector.analyze("Job screening", ["resume"], "job_screening")["sector"] == "general"
    assert detector.analyze("Cashless claim for appendicitis", ["current_diagnosis"], "cashless_claim|adult")["sector"] == "hospital"
    assert detector.analyze("Anything", ["full_name"], "other|minor")["sector"] == "hospital"
    assert detector.analyze("Delivering the parcel you ordered", ["delivery_address"])["sector"] == "general"
    assert detector.analyze("Job screening", ["resume"], sector="hospital")["sector"] == "hospital"


def test_both_sectors_return_the_same_overcollection_keys(detector):
    general = detector.analyze("Job screening for a developer role", ["resume", "medical_records"], "job_screening")
    hospital = detector.analyze("Cashless claim for appendicitis", ["current_diagnosis", "hiv_status"], "cashless_claim|adult")
    for report in (general, hospital):
        assert {"minimum_necessary_fields", "optional_fields", "not_required_fields", "overcollection"} <= report.keys()
        assert report["overcollection"]["detected"] is True
        assert all(f["decision"] in ("necessary", "optional", "excessive") for f in report["fields"])
    assert general["overcollection"]["high_sensitivity_not_required"] == ["medical_records"]
    assert "hiv_status" in hospital["not_required_fields"]


def test_clean_request_is_not_overcollection(detector):
    report = detector.analyze("Delivering the product you ordered", ["full_name", "delivery_address", "phone_number"], "ecommerce_delivery", duration_seconds=7 * DAY)
    assert report["overcollection"]["detected"] is False
    assert report["overcollection"]["share_not_required"] == 0.0
