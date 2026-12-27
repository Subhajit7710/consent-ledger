"""The fine-tuned LLM (Qwen3-1.7B + LoRA, trained on Kaggle) as the field-by-field checker.

It runs locally on the laptop's CPU through Ollama. The detector asks it first and falls back
to the TF-IDF model when Ollama is not running, the model is not installed, or the answer is
not valid JSON.

Set up once on the laptop (see llm-model/README.md):
    ollama create consent-checker -f Modelfile

Settings (environment variables):
    USE_LLM      auto (default: use it when available) | 0 (never)
    OLLAMA_URL   default http://127.0.0.1:11434
    LLM_MODEL    default consent-checker
    LLM_TIMEOUT  seconds per request, default 240 (a CPU answer takes about 20-90 s)
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict

from generate_dataset import SYSTEM_PROMPT

DECISIONS = ("necessary", "optional", "excessive")


def _env(name, default):
    return os.environ.get(name, default)


class LLMEngine:
    def __init__(self, url=None, model=None, timeout=None, enabled=None):
        self.url = (url or _env("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.model = model or _env("LLM_MODEL", "consent-checker")
        self.timeout = float(timeout or _env("LLM_TIMEOUT", "240"))
        self.enabled = enabled if enabled is not None else _env("USE_LLM", "auto").lower() not in ("0", "off", "no", "false")
        self._status = (0.0, False, "not checked yet")  # (checked_at, available, reason)
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ status
    def status(self, max_age=30.0):
        """(available, reason). Checked at most every `max_age` seconds."""
        if not self.enabled:
            return False, "switched off (USE_LLM=0)"
        checked, ok, reason = self._status
        if time.time() - checked < max_age:
            return ok, reason
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=3) as r:
                names = [m.get("name", "") for m in json.load(r).get("models", [])]
            ok = any(n == self.model or n.split(":")[0] == self.model for n in names)
            reason = "ready" if ok else f"Ollama is running but the model '{self.model}' is not installed"
        except (urllib.error.URLError, OSError, ValueError) as e:
            ok, reason = False, f"Ollama is not reachable at {self.url} ({type(e).__name__})"
        self._status = (time.time(), ok, reason)
        return ok, reason

    # -------------------------------------------------------------------- query
    @staticmethod
    def user_prompt(role_label, category_label, purpose, patient_label, days, fields):
        """Exactly the user message format of the training data (generate_dataset.user_prompt)."""
        return (
            f"Requester role: {role_label}\n"
            f"Purpose category: {category_label}\n"
            f"Purpose: {purpose}\n"
            f"Patient category: {patient_label}\n"
            f"Access period requested: {days} days\n"
            f"Requested fields: {', '.join(fields)}"
        )

    def ask(self, prompt):
        """Returns (answer dict, seconds) or (None, reason). Never raises."""
        ok, reason = self.status()
        if not ok:
            return None, reason
        with self._lock:
            if prompt in self._cache:
                self._cache.move_to_end(prompt)
                return self._cache[prompt], 0.0
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_predict": 1024, "num_ctx": 3072},
        }).encode()
        start = time.time()
        try:
            req = urllib.request.Request(f"{self.url}/api/chat", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                text = json.load(r).get("message", {}).get("content", "")
        except (urllib.error.URLError, OSError, ValueError) as e:
            self._status = (time.time(), False, f"request failed ({type(e).__name__})")
            return None, f"the LLM request failed ({type(e).__name__})"
        answer = parse_answer(text)
        if answer is None:
            return None, "the LLM answer was not valid JSON"
        with self._lock:
            self._cache[prompt] = answer
            while len(self._cache) > 256:
                self._cache.popitem(last=False)
        return answer, round(time.time() - start, 1)


def parse_answer(text):
    """LLM text -> {"fields": {name: (decision, reason)}, "period": {...}} or None."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    fields = {}
    for item in data.get("fields") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("field", "")).strip()
        decision = str(item.get("decision", "")).strip().lower()
        if name and decision in DECISIONS:
            fields[name] = (decision, str(item.get("reason", "")).strip())
    if not fields:
        return None
    return {"fields": fields, "period": data.get("period") if isinstance(data.get("period"), dict) else None}
