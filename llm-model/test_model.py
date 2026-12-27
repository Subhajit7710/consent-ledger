"""Check the fine-tuned model in Ollama, the same way the app asks it.

    python test_model.py

Needs Ollama running and `ollama create consent-checker -f Modelfile` done once.
No extra packages: it uses only Python's standard library and ai-service/llm_engine.py.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ai-service"))
from llm_engine import LLMEngine  # noqa: E402

CASES = [
    ("Known case: insurer, appendicitis claim",
     ("Insurance company / TPA", "Cashless insurance claim",
      "Cashless claim for hospitalisation due to appendicitis", "Adult", 30,
      ["full_name", "insurance_policy_details", "current_diagnosis", "discharge_summary", "hiv_status",
       "mental_health_records"])),
    ("Unseen condition and field names (like the challenge split): psychiatrist, bipolar disorder",
     ("Treating doctor", "Outpatient consultation",
      "Follow-up consultation for bipolar disorder", "Adult", 14,
      ["full_name", "psychiatric_notes", "current_medications", "salary_slip", "religion"])),
]

engine = LLMEngine(timeout=600)
ok, note = engine.status()
print(f"Ollama: {note}")
if not ok:
    sys.exit("Start Ollama (it runs in the background after installing) and run "
             "'ollama create consent-checker -f Modelfile' in this folder, then try again.")

for title, args in CASES:
    print(f"\n=== {title}")
    print(engine.user_prompt(*args))
    start = time.time()
    answer, info = engine.ask(engine.user_prompt(*args))
    if answer is None:
        print(f"-> no usable answer: {info}")
        continue
    print(f"-> answered in {time.time() - start:.0f} s")
    for field, (decision, reason) in answer["fields"].items():
        shown = {"excessive": "NOT REQUIRED"}.get(decision, decision)
        print(f"   {field:<28} {shown:<13} {reason}")
    if answer.get("period"):
        p = answer["period"]
        print(f"   period: {p.get('requested_days')} days requested, suggested max {p.get('suggested_max_days')}, "
              f"too long: {p.get('too_long')}")
