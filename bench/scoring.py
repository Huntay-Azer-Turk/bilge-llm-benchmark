"""Answer normalisation and scoring (SQuAD-style EM/F1, numeric answers)."""
import re
import string
from collections import Counter
from typing import Iterable, Optional

_ENGLISH_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = set(string.punctuation) | set("’‘“”«»…–—")
_NUMBER = re.compile(r"-?\d[\d.,]*")


def lowercase(text: str, lang: str) -> str:
    """Language-aware lowercasing (Turkish dotted/dotless i)."""
    if lang == "tr":
        text = text.replace("I", "ı").replace("İ", "i")
    return text.lower()


def normalize_answer(text: str, lang: str) -> str:
    """SQuAD normalisation: lowercase, strip punctuation, articles (EN) and extra spaces."""
    text = lowercase(text, lang)
    text = "".join(ch for ch in text if ch not in _PUNCTUATION)
    if lang == "en":
        text = _ENGLISH_ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, golds: Iterable[str], lang: str) -> float:
    normalized = normalize_answer(prediction, lang)
    return float(any(normalized == normalize_answer(gold, lang) for gold in golds))


def token_f1(prediction: str, golds: Iterable[str], lang: str) -> float:
    """Best token-overlap F1 of the prediction against any gold answer."""
    predicted_tokens = normalize_answer(prediction, lang).split()
    best = 0.0
    for gold in golds:
        gold_tokens = normalize_answer(gold, lang).split()
        if not predicted_tokens or not gold_tokens:
            best = max(best, float(predicted_tokens == gold_tokens))
            continue
        overlap = sum((Counter(predicted_tokens) & Counter(gold_tokens)).values())
        if overlap == 0:
            continue
        precision = overlap / len(predicted_tokens)
        recall = overlap / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def parse_number(raw: str) -> Optional[float]:
    """Parses a number written with either English or Turkish separators."""
    raw = raw.strip().rstrip(".,")
    if not raw or raw == "-":
        return None
    has_comma, has_dot = "," in raw, "." in raw
    if has_comma and has_dot:
        decimal = "," if raw.rfind(",") > raw.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        raw = raw.replace(thousands, "").replace(decimal, ".")
    elif has_comma or has_dot:
        separator = "," if has_comma else "."
        if re.fullmatch(r"-?\d{1,3}(" + re.escape(separator) + r"\d{3})+", raw):
            raw = raw.replace(separator, "")
        else:
            raw = raw.replace(separator, ".")
    try:
        return float(raw)
    except ValueError:
        return None


def extract_final_number(text: str) -> Optional[float]:
    """GSM8K convention: the value after '####', else the last number in the text."""
    marker = text.rfind("####")
    candidates = _NUMBER.findall(text[marker + 4:] if marker != -1 else text)
    if marker != -1 and candidates:
        return parse_number(candidates[0])
    if candidates:
        return parse_number(candidates[-1])
    return None


def numbers_equal(predicted: Optional[float], gold: Optional[float]) -> bool:
    if predicted is None or gold is None:
        return False
    return abs(predicted - gold) <= 1e-6 * max(1.0, abs(gold))
