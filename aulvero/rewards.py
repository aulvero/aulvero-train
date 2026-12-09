"""Verifiable rewards for reinforcement learning (RLVR).

Two families, both checked by code rather than a learned reward model:

- **Instruction following** (IFEval-style constraints, the ``allenai/RLVR-IFeval`` prompts
  used for Tulu 3): ``ifeval_reward(response, ground_truth)`` where ``ground_truth`` is the
  dataset's JSON (``func_name`` + arguments).
- **Maths word problems** (GSM8K): ``math_reward(response, answer)`` compares the last
  number of the response with the reference.

Every function returns 1.0 (satisfied) or 0.0.
"""

from __future__ import annotations

import json
import re

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _count_cmp(value: int, n: int, quantifier: str | None) -> bool:
    q = (quantifier or "exactly").lower().strip()
    if q in ("at least", "more than or equal to"):
        return value >= n
    if q in ("at most", "less than or equal to"):
        return value <= n
    if q == "less than":
        return value < n
    if q == "more than":
        return value > n
    if q == "around":
        return abs(value - n) <= max(1, round(0.2 * n))
    return value == n


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t)
    return t.strip()


def verify_keywords(text, keyword_list, **_):
    low = text.lower()
    return all(k.lower() in low for k in keyword_list or [])


def verify_keyword_frequency(text, word, N, **_):
    count = len(re.findall(rf"\b{re.escape(word.lower())}\b", text.lower()))
    return count == N


def validate_forbidden_words(text, forbidden_words, **_):
    low = text.lower()
    return not any(re.search(rf"\b{re.escape(w.lower())}\b", low) for w in forbidden_words or [])


def verify_letter_frequency(text, letter, N, **_):
    return text.lower().count(letter.lower()) == N


def verify_paragraph_count(text, N, **_):
    parts = [p for p in re.split(r"\s*\*\s*\*\s*\*\s*", text.strip()) if p.strip()]
    return len(parts) == N


def validate_paragraphs(text, N, i, first_word, **_):
    parts = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if len(parts) != N or not (1 <= i <= len(parts)):
        return False
    first = _words(parts[i - 1])
    return bool(first) and first[0].lower() == first_word.lower()


def verify_bullet_points(text, N, **_):
    bullets = [ln for ln in text.splitlines() if re.match(r"^\s*[\*\-]\s+\S", ln)]
    return len(bullets) == N


def validate_placeholders(text, N, **_):
    return len(re.findall(r"\[[^\[\]]+\]", text)) >= N


def validate_highlighted_sections(text, N, **_):
    return len(re.findall(r"\*[^\*\n]+\*", text)) >= N


def validate_sections(text, N, section_splitter, **_):
    sections = re.split(rf"\s*{re.escape(section_splitter)}\s*\d*\s*", text)
    return len([s for s in sections[1:]]) == N


def validate_json_format(text, **_):
    try:
        json.loads(_strip_fences(text))
        return True
    except (json.JSONDecodeError, ValueError):
        return False


def validate_title(text, **_):
    return re.search(r"<<[^<>\n]+>>", text) is not None


def validate_two_responses(text, **_):
    parts = [p.strip() for p in text.split("******")]
    return len(parts) == 2 and all(parts) and parts[0] != parts[1]


def validate_repeat_prompt(text, original_prompt, **_):
    return text.strip().lower().startswith((original_prompt or "").strip().lower())


def validate_end(text, end_phrase, **_):
    return text.strip().endswith(end_phrase.strip())


def validate_quotation(text, **_):
    t = text.strip()
    return len(t) >= 2 and t[0] == '"' and t[-1] == '"'


def validate_lowercase(text, **_):
    return text == text.lower() and any(c.isalpha() for c in text)


def validate_uppercase(text, **_):
    return text == text.upper() and any(c.isalpha() for c in text)


def validate_frequency_capital_words(text, N, quantifier=None, **_):
    caps = [w for w in _words(text) if len(w) > 1 and w.isupper()]
    return _count_cmp(len(caps), N, quantifier or "at least")


def validate_choice(text, options, **_):
    if isinstance(options, str):
        opts = [o.strip().strip("'\"()[]") for o in re.split(r",\s*(?=['\"(a-zA-Z])", options)]
    else:
        opts = list(options)
    t = text.strip()
    return any(o and o in t for o in opts)


def validate_word_constraint(text, N, quantifier=None, **_):
    return _count_cmp(len(_words(text)), N, quantifier)


def verify_sentence_constraint(text, N, quantifier=None, **_):
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return _count_cmp(len(sentences), N, quantifier)


def verify_postscript(text, postscript_marker, **_):
    idx = text.find(postscript_marker)
    return idx >= 0 and len(text[idx + len(postscript_marker) :].strip()) > 0


def validate_no_commas(text, **_):
    return "," not in text


IFEVAL_FUNCTIONS = {
    f.__name__: f
    for f in [
        verify_keywords,
        verify_keyword_frequency,
        validate_forbidden_words,
        verify_letter_frequency,
        verify_paragraph_count,
        validate_paragraphs,
        verify_bullet_points,
        validate_placeholders,
        validate_highlighted_sections,
        validate_sections,
        validate_json_format,
        validate_title,
        validate_two_responses,
        validate_repeat_prompt,
        validate_end,
        validate_quotation,
        validate_lowercase,
        validate_uppercase,
        validate_frequency_capital_words,
        validate_choice,
        validate_word_constraint,
        verify_sentence_constraint,
        verify_postscript,
        validate_no_commas,
    ]
}


def ifeval_reward(response: str, ground_truth: str | dict) -> float:
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else dict(ground_truth)
    fn = IFEVAL_FUNCTIONS.get(gt.get("func_name"))
    if fn is None:
        return 0.0
    kwargs = {k: v for k, v in gt.items() if k != "func_name" and v is not None}
    try:
        return 1.0 if fn(response, **kwargs) else 0.0
    except (TypeError, ValueError, re.error):
        return 0.0


def ifeval_feasible(ground_truth: str | dict, max_count: int = 6) -> bool:
    """Constraints a small model can plausibly satisfy (keeps RL rewards informative)."""
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else dict(ground_truth)
    if gt.get("func_name") not in IFEVAL_FUNCTIONS:
        return False
    if gt.get("func_name") in ("verify_letter_frequency", "validate_repeat_prompt"):
        return False
    n = gt.get("N")
    if gt.get("func_name") in (
        "validate_word_constraint",
        "validate_frequency_capital_words",
        "verify_sentence_constraint",
    ):
        return True
    return n is None or n <= max_count


def last_number(text: str) -> str | None:
    marked = re.search(
        r"(?:####|answer is|réponse est)\s*:?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", text, re.IGNORECASE
    )
    found = marked.group(1) if marked else None
    if found is None:
        nums = _NUM_RE.findall(text)
        if not nums:
            return None
        found = nums[-1]
    return found.replace(",", "").rstrip(".")


def math_reward(response: str, answer: str) -> float:
    """GSM8K: ``answer`` is the reference (``#### 42`` suffix or a bare number)."""
    ref = answer.split("####")[-1].strip().replace(",", "")
    got = last_number(response)
    if got is None:
        return 0.0
    try:
        return 1.0 if abs(float(got) - float(ref)) < 1e-6 else 0.0
    except ValueError:
        return 0.0
