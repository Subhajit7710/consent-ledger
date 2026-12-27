"""Text features for the over-collection model.

The model scores a (purpose, data field) pair. A plain bag of words cannot learn that
"loan" + bank_statement is fine while "newsletter" + bank_statement is not, because that
is an interaction between the two sides. So the analyzer below emits, in addition to
purpose words and field descriptors, *cross tokens* that pair each purpose word with the
field, its name parts and its data group. TF-IDF then weights these tokens and logistic
regression learns one coefficient per token, which keeps every prediction explainable.
"""
import re

from .knowledge_base import field_info

SEP = "\t"

STOPWORDS = set(
    """a an and are as at be before by can for from has have how i in into is it its me my of on or our so
    that the their them they this to under up us we what when where which while who whom will with you your
    yours about after all also any been being both but each every if may more most new no not only other
    out over own same some such than then there these those through until very was were would should could
    do does doing done get getting got need needs needed want wants per via etc please kindly""".split()
)

_SUFFIXES = (
    "isation", "ization", "ication", "ations", "ation", "ments", "ment", "ings", "ing",
    "ness", "ies", "ied", "ers", "er", "ed", "es", "ly", "s",
)


def stem(word: str) -> str:
    """Very small suffix stripper: verification/verifying/verified -> verif."""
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
    """Lower-cased, stop-word-free, stemmed words of a purpose description."""
    words = re.findall(r"[a-z]+", str(text).lower())
    seen, out = set(), []
    for w in words:
        if w in STOPWORDS or len(w) < 2:
            continue
        s = stem(w)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def make_pair(purpose: str, field: str) -> str:
    """Encode one (purpose, field) pair as a single string for the vectorizer."""
    return f"{str(purpose).replace(SEP, ' ')}{SEP}{field}"


def pair_analyzer(doc: str) -> list:
    """Custom analyzer for TfidfVectorizer: turns 'purpose<TAB>field' into tokens."""
    purpose, _, field = doc.partition(SEP)
    info = field_info(field)
    name, group = info["field"], info["group"]
    name_parts = [t for t in name.split("_") if t]

    tokens = [f"G={group}", f"S={info['sensitivity']}"]
    if info["recognised"]:
        tokens.append(f"F={name}")
    tokens += [f"ft={t}" for t in name_parts]

    for p in purpose_tokens(purpose):
        tokens.append(f"p={p}")
        tokens.append(f"p={p}|G={group}")
        if info["recognised"]:
            tokens.append(f"p={p}|F={name}")
        tokens += [f"p={p}|ft={t}" for t in name_parts]
    return tokens


def describe_token(token: str):
    """Human-readable form of a model feature, for explanations.
    Returns (purpose_word or None, data_descriptor or None)."""
    from .knowledge_base import FIELDS, GROUP_LABELS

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

    if "|" in token:
        left, right = token.split("|", 1)
        return left[2:], data_part(right)
    if token.startswith("p="):
        return token[2:], None
    return None, data_part(token)
