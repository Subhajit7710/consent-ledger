"""The fine-tuned LLM path, tested against a fake Ollama server (no model needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from detector import HospitalDetector
from llm_engine import LLMEngine, parse_answer

DAY = 86400
REPLY = {"text": ""}


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # /api/tags
        self._send({"models": [{"name": "consent-checker:latest"}]})

    def do_POST(self):  # /api/chat
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REPLY["last_request"] = body
        self._send({"message": {"role": "assistant", "content": REPLY["text"]}})


@pytest.fixture(scope="module")
def ollama():
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def answer(**decisions):
    return json.dumps({"fields": [{"field": f, "decision": d, "reason": f"LLM says {d}"} for f, d in decisions.items()],
                       "not_required": [f for f, d in decisions.items() if d == "excessive"],
                       "period": {"requested_days": 30, "suggested_max_days": 60, "too_long": False}})


def test_parse_answer_accepts_only_valid_decisions():
    assert parse_answer("not json") is None
    out = parse_answer('<think>\n</think>{"fields":[{"field":"a","decision":"Excessive","reason":"r"},'
                       '{"field":"b","decision":"maybe"}]}')
    assert out["fields"] == {"a": ("excessive", "r")}


def test_llm_decisions_are_used(ollama):
    REPLY["text"] = answer(full_name="necessary", current_diagnosis="necessary", hiv_status="excessive",
                           insurance_policy_details="optional")
    det = HospitalDetector(llm=LLMEngine(url=ollama, enabled=True))
    r = det.analyze("Cashless claim for hospitalisation due to appendicitis",
                    ["full_name", "current_diagnosis", "hiv_status", "insurance_policy_details"],
                    "cashless_claim|adult", duration_seconds=30 * DAY)
    assert r["detector"]["llm"]["used"] and r["detector"]["llm"]["fields_decided"] == 4
    assert r["not_required_fields"] == ["hiv_status"]
    assert r["optional_fields"] == ["insurance_policy_details"]
    assert {f["field"]: f["engine"] for f in r["fields"]}["hiv_status"] == "llm"
    assert "LLM says excessive" in {f["field"]: f["reason"] for f in r["fields"]}["hiv_status"]
    # the prompt follows the training format exactly
    user = REPLY["last_request"]["messages"][1]["content"]
    assert "Patient category: Adult" in user and "Access period requested: 30 days" in user
    assert user.endswith("Requested fields: full_name, current_diagnosis, hiv_status, insurance_policy_details")


def test_safety_guard_still_applies_to_llm(ollama):
    REPLY["text"] = answer(full_name="necessary", hiv_status="necessary")
    det = HospitalDetector(llm=LLMEngine(url=ollama, enabled=True))
    r = det.analyze("Cashless claim for hospitalisation due to appendicitis", ["full_name", "hiv_status"],
                    "cashless_claim|adult", duration_seconds=30 * DAY)
    hiv = {f["field"]: f for f in r["fields"]}["hiv_status"]
    assert hiv["decision"] == "optional" and hiv["verdict"] == "questionable"


def test_missing_field_falls_back_to_tfidf(ollama):
    REPLY["text"] = answer(full_name="necessary")  # the LLM skipped hiv_status
    det = HospitalDetector(llm=LLMEngine(url=ollama, enabled=True))
    r = det.analyze("Cashless claim for appendicitis", ["full_name", "hiv_status"], "cashless_claim|adult")
    engines = {f["field"]: f["engine"] for f in r["fields"]}
    assert engines == {"full_name": "llm", "hiv_status": "tfidf"}
    assert "hiv_status" in r["not_required_fields"]


def test_bad_json_and_no_server_fall_back(ollama):
    REPLY["text"] = "sorry, I cannot help"
    r = HospitalDetector(llm=LLMEngine(url=ollama, enabled=True)).analyze(
        "Cashless claim for appendicitis", ["full_name", "hiv_status"], "cashless_claim|adult")
    assert not r["detector"]["llm"]["used"] and "not valid JSON" in r["detector"]["llm"]["note"]
    assert "hiv_status" in r["not_required_fields"]

    r = HospitalDetector(llm=LLMEngine(url="http://127.0.0.1:9", enabled=True)).analyze(
        "Cashless claim for appendicitis", ["full_name", "hiv_status"], "cashless_claim|adult")
    assert not r["detector"]["llm"]["used"] and "not reachable" in r["detector"]["llm"]["note"]
    assert r["detector"]["engine"].startswith("TF-IDF")
