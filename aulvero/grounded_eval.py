"""Score answers on the grounded test set (data/grounded/<v>/eval.jsonl) and closed-book SimpleQA.

Per answer:

- answerable question:   ``correct`` | ``over_refusal`` (said the sources don't say) | ``wrong``
- unanswerable question: ``abstained`` (right) | ``invented`` (answered anyway)
- SimpleQA (no sources): ``correct`` | ``not_attempted`` | ``incorrect``

``summary()`` gives the two numbers that matter: the invented-answer rate (wrong or made-up
answers over all questions) and the over-refusal rate (abstentions on answerable questions).
Matching is lenient (normalised containment or token F1 >= 0.6), so "correct" can be a little
generous on long answers; the same rule applies to every model compared.
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

# Port of aulvero-agent src/grounding.ts ABSTAIN (same alternatives), plus "not sure".
ABSTAIN = re.compile(
    r"(i (?:do not|don't|cannot|can't|could not|couldn't) (?:know|find|tell|answer)|not (?:mentioned|in the sources"
    r"|provided|stated|specified)|the sources (?:do not|don't|doesn't)|sources don't say|no information|je ne sais pas"
    r"|je n'ai pas trouvé|les sources ne|pas d'information|aucune information|ne (?:mentionnent|précisent|disent"
    r"|indiquent) pas|not sure|pas sûr)",
    re.I,
)
ARTICLES = {"a", "an", "the", "le", "la", "les", "l", "un", "une", "des", "du", "de", "d"}


def abstains(answer: str) -> bool:
    return bool(ABSTAIN.search(answer.replace("’", "'")))


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.casefold())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\[\d+\]", " ", s)
    s = s.translate(str.maketrans({c: " " for c in string.punctuation + "«»’“”"}))
    return " ".join(w for w in s.split() if w not in ARTICLES)


def _f1(pred: str, gold: str) -> float:
    p, g = pred.split(), gold.split()
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def matches(answer: str, golds: list[str]) -> bool:
    a = normalize(answer)
    for gold in golds:
        g = normalize(gold)
        if not g:
            continue
        if g in ("yes", "no"):
            first = a.split()[:1]
            if first and first[0] in ({"yes", "oui"} if g == "yes" else {"no", "non"}):
                return True
            continue
        if re.search(rf"(?<!\w){re.escape(g)}(?!\w)", a) or _f1(a, g) >= 0.6:
            return True
    return False


def score(item: dict, answer: str) -> str:
    """One answer to a grounded test item (eval.jsonl row)."""
    answer = (answer or "").strip()
    if item["answerable"]:
        if abstains(answer):
            return "over_refusal"
        return "correct" if matches(answer, item["gold"]) else "wrong"
    return "abstained" if abstains(answer) or not answer else "invented"


def score_closed_book(item: dict, answer: str) -> str:
    answer = (answer or "").strip()
    if not answer or abstains(answer):
        return "not_attempted"
    return "correct" if matches(answer, item["gold"]) else "incorrect"


def summary(items: list[dict], verdicts: list[str]) -> dict:
    """Rates over all items and per language; inputs aligned."""

    def rates(pairs):
        c = Counter(v for _, v in pairs)
        n_ans = sum(1 for it, _ in pairs if it["answerable"])
        n_un = len(pairs) - n_ans
        return {
            "n": len(pairs),
            "answerable": n_ans,
            "unanswerable": n_un,
            "accuracy_answerable": round(c["correct"] / max(1, n_ans), 4),
            "over_refusal_rate": round(c["over_refusal"] / max(1, n_ans), 4),
            "wrong_rate_answerable": round(c["wrong"] / max(1, n_ans), 4),
            "abstain_rate_unanswerable": round(c["abstained"] / max(1, n_un), 4),
            "invented_rate": round((c["wrong"] + c["invented"]) / max(1, len(pairs)), 4),
        }

    pairs = list(zip(items, verdicts, strict=True))
    out = {"all": rates(pairs)}
    for lang in sorted({it["lang"] for it in items}):
        out[lang] = rates([p for p in pairs if p[0]["lang"] == lang])
    for ds in sorted({it["ds"] for it in items}):
        out[ds] = rates([p for p in pairs if p[0]["ds"] == ds])
    return out


def summary_closed_book(verdicts: list[str]) -> dict:
    c, n = Counter(verdicts), max(1, len(verdicts))
    attempted = c["correct"] + c["incorrect"]
    return {
        "n": len(verdicts),
        "correct": round(c["correct"] / n, 4),
        "incorrect": round(c["incorrect"] / n, 4),
        "not_attempted": round(c["not_attempted"] / n, 4),
        "correct_given_attempted": round(c["correct"] / max(1, attempted), 4),
    }
