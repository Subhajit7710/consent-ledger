"""Text features for the TF-IDF baseline.

The baseline scores one (context, field) pair. Its input string is
    "<requester_role>\t<patient_category>\t<purpose text>\t<field>"
and the analyzer turns it into tokens: purpose words, role, patient category, field
descriptors, and *cross tokens* that pair each context element with the field and its
group. A linear model can then learn interactions such as
    insurer x hiv_status -> excessive   but   "hiv" x hiv_status -> necessary
and every prediction stays explainable through its heaviest tokens.
"""
import re

from knowledge_base import FIELDS, GROUP_LABELS, PATIENT_CATEGORIES, REQUESTER_ROLES, field_info

SEP = "\t"

STOPWORDS = set(
    """a an and are as at be before by can for from has have how i in into is it its me my of on or our so
    that the their them they this to under up us we what when where which while who whom will with you your
    yours about after all also any been being both but each every if may more most new no not only other
    out over own same some such than then there these those through until very was were would should could
    do does doing done get getting got need needs needed want wants per via etc please kindly""".split()
)
_SUFFIXES = ("isation", "ization", "ication", "ations", "ation", "ments", "ment", "ings", "ing",
             "ness", "ies", "ied", "ers", "er", "ed", "es", "ly", "s")


def stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if len(word) > 4 and word[-1] == "y":
        word = word[:-1]
    if len(word) >= 4 and word[-1] == "e":
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]
    return word


def purpose_tokens(text: str) -> list:
    seen, out = set(), []
    for w in re.findall(r"[a-z0-9]+", str(text).lower()):
        if w in STOPWORDS or len(w) < 2:
            continue
        s = stem(w)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def make_pair(role: str, patient: str, purpose_text: str, field: str) -> str:
    clean = str(purpose_text).replace(SEP, " ")
    return SEP.join([role or "unknown", patient or "adult", clean, field])


def pair_analyzer(doc: str) -> list:
    role, patient, purpose, field = (doc.split(SEP) + ["", "", "", ""])[:4]
    info = field_info(field)
    name, group = info["field"], info["group"]
    parts = [t for t in name.split("_") if t]
    data = [f"G={group}", f"S={info['sensitivity']}"] + ([f"F={name}"] if info["recognised"] else []) + [f"ft={t}" for t in parts]

    tokens = list(data) + [f"R={role}", f"C={patient}"]
    for d in data:
        tokens.append(f"R={role}|{d}")
        tokens.append(f"C={patient}|{d}")
        tokens.append(f"RC={role}&{patient}|{d}")  # three-way: who asks x who the patient is x data
    for w in purpose_tokens(purpose):
        tokens.append(f"p={w}")
        for d in data:
            tokens.append(f"p={w}|{d}")
    return tokens


def describe_token(token: str):
    """Readable (context, data) description of a model feature, for explanations."""
    def data_part(part):
        kind, _, value = part.partition("=")
        if kind == "F":
            return FIELDS.get(value, (value.replace("_", " "),))[0].lower()
        if kind == "G":
            return GROUP_LABELS.get(value, value)
        if kind == "ft":
            return f"'{value}' data"
        if kind == "S":
            return {"1": "low", "2": "medium", "3": "high"}.get(value, value) + "-sensitivity data"
        return value

    def ctx_part(part):
        kind, _, value = part.partition("=")
        if kind == "p":
            return f"“{value}”"
        if kind == "R":
            return REQUESTER_ROLES.get(value, value).lower()
        if kind == "C":
            return PATIENT_CATEGORIES.get(value, value).lower()
        if kind == "RC":
            r, _, c = value.partition("&")
            return f"{REQUESTER_ROLES.get(r, r).lower()} + {PATIENT_CATEGORIES.get(c, c).lower()}"
        return None

    if "|" in token:
        left, right = token.split("|", 1)
        return ctx_part(left), data_part(right)
    if token[:2] in ("p=", "R=", "C=") or token.startswith("RC="):
        return ctx_part(token), None
    return None, data_part(token)
