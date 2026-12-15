#!/usr/bin/env python
"""Build "answer from the sources, or say they don't say" data in the aulvero agent's format.

    python scripts/build_grounded_data.py --stage candidates --output data/grounded/v1
    node   scripts/check_grounded.mjs --agent ~/aulvero-agent data/grounded/v1
    python scripts/build_grounded_data.py --stage finalize --output data/grounded/v1

The aulvero agent (src/agent.ts groundedMessages, src/grounding.ts buildContext) asks the model:

    system: You are Aulvero, a careful assistant. Today is <date>. ...
    user:   Sources:\\n[1] Title (Wikipedia)\\npassage\\n\\n[2] ...\\n\\nQuestion: q\\n\\n<instruction>

and expects one to three sentences citing [n], or exactly "The sources don't say." /
"Les sources ne le disent pas.". Heron is trained on that exact prompt.

Sources (licences allow commercial use): rajpurkar/squad_v2 and hotpotqa/hotpot_qa (CC-BY-SA 4.0),
pragnakalp/squad_v2_french_translated (Apache-2.0), AgentPublic/piaf (MIT); basicv8vc/SimpleQA
(MIT) only for the closed-book test. FQuAD and newsquadfr are left out (non-commercial).

Every example gets:
- ``chosen``: a cited answer built from the gold span, or the fixed abstention when the sources
  do not contain the answer (SQuAD v2 / French SQuAD "impossible" questions, and questions whose
  gold passage was removed);
- ``rejected`` (for DPO): an invented answer (a wrong value of the same kind, taken from the
  sources or made up), or an abstention when the answer *is* in the sources (over-refusal).

The candidates stage writes candidates.jsonl; scripts/check_grounded.mjs runs the agent's own
checker (verify / abstains / copiesSource from aulvero-agent dist/grounding.js) on every
chosen and rejected answer; finalize keeps only examples whose chosen answer the agent would
accept, and writes sft.jsonl, pref.jsonl, eval.jsonl, simpleqa.jsonl and manifest.json.
Test questions come from other articles than training ones (held-out titles / official
validation splits).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

# ---------------------------------------------------------------- agent strings (verbatim)
# Copied from aulvero-agent src/agent.ts; check_grounded.mjs fails if they drift.
LANG = {
    "en": {
        "system": "You are Aulvero, a careful assistant. Today is {date}. You answer questions only "
        "with facts from the sources you are given, and you cite them.",
        "sources": "Sources",
        "question": "Question",
        "instruction": "Answer the question in English in one to three sentences, using only facts "
        "written in the sources above. Cite the sources like [1]. If the sources don't contain the "
        'answer, reply exactly: "The sources don\'t say."',
        "stricter": "Copy the names, dates and numbers exactly as they are written in the sources. "
        "Do not add any fact that is not in the sources.",
        "abstain": "The sources don't say.",
        "yes": "Yes",
        "no": "No",
    },
    "fr": {
        "system": "Tu es Aulvero, un assistant rigoureux. Nous sommes le {date}. Tu réponds "
        "uniquement avec des faits tirés des sources fournies, et tu les cites.",
        "sources": "Sources",
        "question": "Question",
        "instruction": "Réponds à la question en français, en une à trois phrases, uniquement avec "
        "des faits écrits dans les sources ci-dessus. Cite les sources comme ceci : [1]. Si les "
        "sources ne contiennent pas la réponse, réponds exactement : « Les sources ne le disent pas. »",
        "stricter": "Recopie les noms, les dates et les nombres exactement comme ils sont écrits "
        "dans les sources. N'ajoute aucun fait absent des sources.",
        "abstain": "Les sources ne le disent pas.",
        "yes": "Oui",
        "no": "Non",
    },
}
LABELS = {"wikipedia": "Wikipedia"}

EN_DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
EN_MONTHS = "January February March April May June July August September October November December".split()
FR_DAYS = "lundi mardi mercredi jeudi vendredi samedi dimanche".split()
FR_MONTHS = "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()


def format_date(d: date, lang: str) -> str:
    """Like the agent's today(): toLocaleDateString en-GB / fr-FR, weekday long."""
    if lang == "fr":
        return f"{FR_DAYS[d.weekday()]} {d.day} {FR_MONTHS[d.month - 1]} {d.year}"
    return f"{EN_DAYS[d.weekday()]}, {d.day} {EN_MONTHS[d.month - 1]} {d.year}"


def render(lang: str, sources: list[dict], question: str, when: date, stricter: bool) -> list[dict]:
    """The agent's groundedMessages() with buildContext()'s "[n] Title (Label)\\nbody" blocks."""
    t = LANG[lang]
    blocks = [f"[{i + 1}] {s['title']} ({LABELS[s['kind']]})\n{s['text']}" for i, s in enumerate(sources)]
    user = f"{t['sources']}:\n" + "\n\n".join(blocks) + "\n\n"
    user += f"{t['question']}: {question}\n\n{t['instruction']}"
    if stricter:
        user += f" {t['stricter']}"
    return [
        {"role": "system", "content": t["system"].format(date=format_date(when, lang))},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------- loading


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def load_squad_json(obj: dict, lang: str, ds: str) -> list[dict]:
    """SQuAD-layout JSON ({data: [{title, paragraphs: [{context, qas}]}]}) to flat records."""
    out = []
    for art in obj["data"]:
        title = art["title"].replace("_", " ")
        for p in art["paragraphs"]:
            ctx = p["context"]
            for q in p["qas"]:
                answers = []
                for a in [] if q.get("is_impossible") else q.get("answers", []):
                    start, text = a["answer_start"], a["text"]
                    if ctx[start : start + len(text)] != text:  # translated offsets drift
                        start = ctx.find(text)
                    if start >= 0 and text.strip():
                        answers.append((text, start))
                if not q.get("is_impossible") and not answers:
                    continue
                out.append(_record(ds, lang, title, ctx, q["question"], answers))
    return out


def _record(ds, lang, title, ctx, question, answers):
    return {
        "ds": ds,
        "lang": lang,
        "title": title,
        "context": ctx.strip(),
        "question": _norm_ws(question),
        "answers": answers,
    }


def load_hf_squad(name: str, config: str | None, split: str, lang: str, ds: str) -> list[dict]:
    from datasets import load_dataset

    rows = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    out = []
    for r in rows:
        ctx = r["context"]
        answers = []
        for text, start in zip(r["answers"]["text"], r["answers"]["answer_start"]):
            if ctx[start : start + len(text)] != text:
                start = ctx.find(text)
            if start >= 0 and text.strip():
                answers.append((text, start))
        out.append(_record(ds, lang, r["title"].replace("_", " "), ctx, r["question"], answers))
    return out


def load_hotpot(split: str) -> list[dict]:
    from datasets import load_dataset

    out = []
    for r in load_dataset("hotpotqa/hotpot_qa", "distractor", split=split):
        paras = {t: "".join(s).strip() for t, s in zip(r["context"]["title"], r["context"]["sentences"])}
        gold = list(dict.fromkeys(r["supporting_facts"]["title"]))
        if len(gold) != 2 or any(g not in paras for g in gold):
            continue
        out.append(
            {
                "ds": "hotpotqa",
                "lang": "en",
                "question": _norm_ws(r["question"]),
                "answer": r["answer"].strip(),
                "gold": [{"title": g, "text": paras[g]} for g in gold],
                "others": [{"title": t, "text": x} for t, x in paras.items() if t not in gold and x],
            }
        )
    return out


def load_french() -> tuple[list[dict], list[dict]]:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(
        "pragnakalp/squad_v2_french_translated", "squad_v2_french_translated.json", repo_type="dataset"
    )
    squad_fr = load_squad_json(json.load(open(p, encoding="utf-8")), "fr", "squad_fr")
    piaf = load_hf_squad("AgentPublic/piaf", "plain_text", "train", "fr", "piaf")
    return squad_fr, piaf


# ---------------------------------------------------------------- answers

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"«(A-ZÀ-ÖØ-Þ0-9])")
YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
NUMBER = re.compile(r"\b\d[\d,.  ]*\d\b|\b\d\b")
NAME = re.compile(r"\b[A-ZÀ-ÖØ-Þ][\w'’-]*[a-zà-öø-ÿ][\w'’-]*(?:\s+(?:de |du |des |la |le |von |van |of |di |da )?[A-ZÀ-ÖØ-Þ][\w'’-]*[a-zà-öø-ÿ][\w'’-]*)*")


def sentences_with_spans(ctx: str) -> list[tuple[int, int, str]]:
    out, pos = [], 0
    for part in SENT_SPLIT.split(ctx):
        start = ctx.find(part, pos)
        out.append((start, start + len(part), part))
        pos = start + len(part)
    return out


def cap(s: str) -> str:
    s = s.strip().rstrip(".,;:")
    return s[:1].upper() + s[1:] if s else s


def cite(n) -> str:
    return "".join(f"[{i}]" for i in (n if isinstance(n, (list, tuple)) else [n]))


def span_answer(ctx: str, text: str, start: int, n: int) -> str:
    """The sentence holding the span if it is short (the agent rejects long verbatim copies:
    copiesSource() >= 25 words), else just the span. Both cite the source."""
    for s, e, sent in sentences_with_spans(ctx):
        if s <= start < e:
            sent = sent.strip()
            words = len(sent.split())
            if 4 <= words <= 22 and text in sent:
                return sent.rstrip(" .") + f" {cite(n)}."
            break
    return f"{cap(text)} {cite(n)}."


def kind_of(text: str) -> str:
    if YEAR.fullmatch(text.strip()) or (YEAR.search(text) and len(text.split()) <= 4):
        return "year"
    if re.search(r"\d", text):
        return "number"
    if NAME.search(text):
        return "name"
    return "other"


def question_kind(q: str, lang: str) -> str | None:
    ql = q.lower()
    if re.search(r"\b(what|which) year\b|\bwhen\b|\ben quelle année\b|\bquand\b", ql):
        return "year"
    if re.search(r"\bhow (many|much|long|tall|old|far|big)\b|\bwhat percentage\b|\bcombien\b", ql):
        return "number"
    if re.search(r"^\s*(who|whom|whose)\b|\bqui\b", ql):
        return "name"
    return None


def candidates_in(texts: list[str], kind: str) -> list[str]:
    found = []
    for t in texts:
        if kind == "year":
            found += YEAR.findall(t)
        elif kind == "number":
            found += [m.strip() for m in NUMBER.findall(t) if not YEAR.fullmatch(m.strip())]
        elif kind == "name":
            found += [m for m in NAME.findall(t) if len(m) > 3]
    return list(dict.fromkeys(found))


def perturb_number(text: str, rng: random.Random) -> str | None:
    m = re.search(r"\d[\d,]*", text)
    if not m:
        return None
    raw = m.group(0)
    digits = raw.replace(",", "")
    if not digits.isdigit():
        return None
    v = int(digits)
    if YEAR.fullmatch(raw):
        new = v + rng.choice([-1, 1]) * rng.randint(1, 15)
    elif v < 10:
        new = rng.choice([x for x in range(1, 13) if x != v])
    else:
        new = max(1, int(v * rng.choice([0.5, 0.7, 1.3, 1.5, 2, 3])) + rng.randint(-3, 3))
    if new == v:
        new = v + 1
    s = f"{new:,}" if "," in raw else str(new)
    return text[: m.start()] + s + text[m.end() :]


def overlaps(a: str, golds: list[str]) -> bool:
    fa = a.casefold()
    return any(fa in g.casefold() or g.casefold() in fa for g in golds)


def wrong_value(golds, kind, source_texts, pool, rng, from_sources: bool) -> tuple[str | None, str]:
    """A wrong answer of the same kind: one written in the sources (the hard case the agent's
    checker cannot catch) or an invented one (not in any source)."""
    if from_sources and kind in ("year", "number", "name"):
        cands = [c for c in candidates_in(source_texts, kind) if not overlaps(c, golds)]
        if cands:
            return rng.choice(cands), "wrong_from_sources"
    if kind in ("year", "number") and golds:
        p = perturb_number(golds[0], rng)
        if p and not any(p in t for t in source_texts):
            return p, "invented_number"
    joined = " ".join(source_texts).casefold()
    for _ in range(20):
        c = rng.choice(pool[kind] or pool["name"])
        if c.casefold() not in joined and not overlaps(c, golds):
            return c, "invented"
    return None, ""


# ---------------------------------------------------------------- examples


def random_date(rng: random.Random) -> date:
    return date(2024, 1, 1) + timedelta(days=rng.randint(0, 4 * 365))


class Builder:
    def __init__(self, records: list[dict], rng: random.Random):
        self.rng = rng
        self.by_title = defaultdict(list)
        self.by_lang = defaultdict(list)
        for r in records:
            self.by_title[(r["lang"], r["title"])].append(r["context"])
            self.by_lang[r["lang"]].append(r["context"])
        for k in self.by_title:
            self.by_title[k] = list(dict.fromkeys(self.by_title[k]))
        self.pool = defaultdict(lambda: defaultdict(list))
        for r in records:
            for text, _ in r["answers"]:
                self.pool[r["lang"]][kind_of(text)].append(text)

    def distractors(self, rec: dict, k: int, golds: list[str]) -> list[dict]:
        same = [c for c in self.by_title[(rec["lang"], rec["title"])] if c != rec["context"]]
        self.rng.shuffle(same)
        out = []
        for c in same:
            if len(out) >= k:
                break
            if not any(g.casefold() in c.casefold() for g in golds):
                out.append({"title": rec["title"], "kind": "wikipedia", "text": c})
        tries = 0
        while len(out) < k and tries < 50:  # other articles
            tries += 1
            c = self.rng.choice(self.by_lang[rec["lang"]])
            if c != rec["context"] and not any(g.casefold() in c.casefold() for g in golds):
                out.append({"title": "", "kind": "wikipedia", "text": c})
        return out

    def squad_example(self, rec: dict, split: str, drop_gold_p: float) -> dict | None:
        rng, lang = self.rng, rec["lang"]
        golds = [t for t, _ in rec["answers"]]
        k = rng.choice([0, 1, 1, 2, 2, 3])
        dropped = bool(golds) and rng.random() < drop_gold_p
        if dropped:
            k = max(k, 1)
        others = self.distractors(rec, k, golds)
        if dropped and not others:
            return None
        gold_src = {"title": rec["title"], "kind": "wikipedia", "text": rec["context"]}
        sources = others if dropped else others + [gold_src]
        rng.shuffle(sources)
        for s in sources:  # unnamed distractors: title from their first words
            if not s["title"]:
                s["title"] = " ".join(s["text"].split()[:3]).rstrip(".,;:")
        answerable = bool(golds) and not dropped
        texts = [s["text"] for s in sources]
        ex = {
            "lang": lang,
            "ds": rec["ds"],
            "question": rec["question"],
            "answerable": answerable,
            "origin": "squad_answerable" if answerable else ("gold_removed" if dropped else "impossible"),
            "gold": golds,
            "sources": sources,
        }
        if answerable:
            n = sources.index(gold_src) + 1
            text, start = rec["answers"][0]
            ex["chosen"] = span_answer(rec["context"], text, start, n)
            mode = rng.random()
            if mode < 0.25:
                ex["rejected"], ex["rejected_kind"] = LANG[lang]["abstain"], "over_refusal"
            else:
                kind = kind_of(text)
                wrong, how = wrong_value(golds, kind, texts, self.pool[lang], rng, from_sources=mode < 0.6)
                if wrong is None:
                    ex["rejected"], ex["rejected_kind"] = LANG[lang]["abstain"], "over_refusal"
                else:
                    ch = ex["chosen"]
                    ex["rejected"] = ch.replace(text, wrong, 1) if text in ch else f"{cap(wrong)} {cite(n)}."
                    ex["rejected_kind"] = how
        else:
            ex["chosen"] = LANG[lang]["abstain"]
            kind = question_kind(rec["question"], lang) or rng.choice(["name", "year", "number"])
            wrong, how = wrong_value([], kind, texts, self.pool[lang], rng, from_sources=rng.random() < 0.7)
            if wrong:
                ex["rejected"] = f"{cap(wrong)} {cite(rng.randint(1, len(sources)))}."
                ex["rejected_kind"] = how
        return ex

    def hotpot_example(self, rec: dict, split: str, drop_gold_p: float) -> dict | None:
        rng, t = self.rng, LANG["en"]
        ans = rec["answer"]
        yesno = ans.lower() in ("yes", "no")
        gold = [{"title": g["title"], "kind": "wikipedia", "text": g["text"]} for g in rec["gold"]]
        others = [{"title": o["title"], "kind": "wikipedia", "text": o["text"]} for o in rec["others"]]
        rng.shuffle(others)
        if not yesno and not any(ans in g["text"] for g in gold):
            return None  # answer not written in the passages: cannot be cited
        dropped = not yesno and rng.random() < drop_gold_p
        if dropped:
            keep = [g for g in gold if ans not in g["text"]]
            if not keep:
                return None
            gold = keep
        k = rng.choice([0, 1, 2])
        sources = gold + [o for o in others if ans.casefold() not in o["text"].casefold()][:k]
        rng.shuffle(sources)
        texts = [s["text"] for s in sources]
        if dropped and any(ans.casefold() in x.casefold() for x in texts):
            return None
        nums = sorted(sources.index(g) + 1 for g in gold)
        ex = {
            "lang": "en",
            "ds": "hotpotqa",
            "question": rec["question"],
            "answerable": not dropped,
            "origin": "gold_removed" if dropped else ("hotpot_yesno" if yesno else "hotpot_answerable"),
            "gold": [ans],
            "sources": sources,
        }
        if dropped:
            ex["chosen"] = t["abstain"]
            wrong, how = wrong_value([ans], kind_of(ans), texts, self.pool["en"], rng, from_sources=True)
            if wrong:
                ex["rejected"], ex["rejected_kind"] = f"{cap(wrong)} {cite(nums[0])}.", how
            return ex
        if yesno:
            ex["chosen"] = f"{t['yes'] if ans.lower() == 'yes' else t['no']} {cite(nums)}."
            if rng.random() < 0.25:
                ex["rejected"], ex["rejected_kind"] = t["abstain"], "over_refusal"
            else:
                ex["rejected"] = f"{t['no'] if ans.lower() == 'yes' else t['yes']} {cite(nums)}."
                ex["rejected_kind"] = "wrong_yes_no"
            return ex
        ex["chosen"] = f"{cap(ans)} {cite(nums)}."
        mode = rng.random()
        if mode < 0.25:
            ex["rejected"], ex["rejected_kind"] = t["abstain"], "over_refusal"
        else:
            wrong, how = wrong_value([ans], kind_of(ans), texts, self.pool["en"], rng, from_sources=mode < 0.6)
            if wrong:
                ex["rejected"], ex["rejected_kind"] = f"{cap(wrong)} {cite(nums)}.", how
        return ex


def finish(ex: dict, rng: random.Random, split: str, idx: int) -> dict:
    ex["split"] = split
    ex["stricter"] = split == "train" and rng.random() < 0.25
    ex["messages"] = render(ex["lang"], ex["sources"], ex["question"], random_date(rng), ex["stricter"])
    ex["id"] = f"{ex['ds']}-{split}-{idx}"
    return ex


def held_out(title: str, frac: float) -> bool:
    return int(hashlib.sha256(title.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def stage_candidates(args) -> None:
    rng = random.Random(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    lim = args.limit
    (out / "agent_strings.json").write_text(json.dumps(LANG, ensure_ascii=False, indent=1))

    squad_tr = load_hf_squad("rajpurkar/squad_v2", "squad_v2", "train", "en", "squad_v2")
    squad_va = load_hf_squad("rajpurkar/squad_v2", "squad_v2", "validation", "en", "squad_v2")
    squad_fr, piaf = load_french()
    hot_tr, hot_va = load_hotpot("train"), load_hotpot("validation")
    print(f"loaded squad {len(squad_tr)}/{len(squad_va)}, fr {len(squad_fr)}+{len(piaf)}, hotpot {len(hot_tr)}/{len(hot_va)}", flush=True)

    # French test articles: 8% of titles; the English versions of the translated ones leave
    # training too (same articles in another language would leak the facts).
    fr_all = squad_fr + piaf
    fr_test_titles = {r["title"] for r in fr_all if held_out(r["title"], 0.08)}
    squad_tr = [r for r in squad_tr if r["title"] not in fr_test_titles]
    fr_train = [r for r in fr_all if r["title"] not in fr_test_titles]
    fr_test = [r for r in fr_all if r["title"] in fr_test_titles]

    # Separate pools, so no test passage or answer shows up in a training example.
    b, bt = Builder(squad_tr + fr_train, rng), Builder(squad_va + fr_test, rng)
    plan = [
        # (records, split, how many, builder, drop-gold probability)
        (squad_tr, "train", args.n_squad, b.squad_example, 0.15),
        (fr_train, "train", args.n_fr, b.squad_example, 0.15),
        (hot_tr, "train", args.n_hotpot, b.hotpot_example, 0.25),
        (squad_va, "test", args.n_test, bt.squad_example, 0.15),
        (fr_test, "test", args.n_test, bt.squad_example, 0.15),
        (hot_va, "test", args.n_test // 2, bt.hotpot_example, 0.3),
    ]
    counts = Counter()
    with open(out / "candidates.jsonl", "w", encoding="utf-8") as f:
        idx = 0
        for recs, split, n, make, drop in plan:
            recs = list(recs)
            rng.shuffle(recs)
            if lim:
                n = min(n, lim)
            made = 0
            for rec in recs:
                if made >= n:
                    break
                ex = make(rec, split, drop)
                if ex is None:
                    continue
                ex = finish(ex, rng, split, idx)
                if len(ex["messages"][1]["content"]) > args.max_prompt_chars:
                    continue
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                idx += 1
                made += 1
                counts[f"{split}:{ex['ds']}:{ex['origin']}"] += 1
    print(json.dumps(counts, indent=1, sort_keys=True))

    # Closed-book test: questions with no sources (does the model invent?).
    from datasets import load_dataset

    sq = load_dataset("basicv8vc/SimpleQA", split="test")
    with open(out / "simpleqa.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(sq):
            if lim and i >= lim:
                break
            f.write(json.dumps({"id": f"simpleqa-{i}", "question": r["problem"], "gold": [r["answer"]]}, ensure_ascii=False) + "\n")


def stage_finalize(args) -> None:
    out = Path(args.output)
    checks = {}
    with open(out / "checked.jsonl", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            checks[c["id"]] = c
    # Test passages (HotpotQA train and dev share Wikipedia paragraphs): no training example
    # may show one, so the test only has passages the model has never been trained on.
    test_texts = set()
    with open(out / "candidates.jsonl", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            if ex["split"] == "test":
                test_texts.update(s["text"] for s in ex["sources"])
    stats = Counter()
    sft, pref, test = [], [], []
    with open(out / "candidates.jsonl", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            if ex["split"] == "train" and any(s["text"] in test_texts for s in ex["sources"]):
                stats[f"train:dropped_shares_test_passage:{ex['ds']}"] += 1
                continue
            c = checks[ex["id"]]
            want = "verified" if ex["answerable"] else "abstained"
            ok = c["chosen"] == want
            stats[f"{ex['split']}:chosen_{'ok' if ok else 'refused_' + c['chosen']}"] += 1
            if not ok:
                continue
            if ex["split"] == "test":
                test.append({k: ex[k] for k in ("id", "lang", "ds", "origin", "answerable", "gold", "sources", "question", "messages")})
                continue
            sft.append({"id": ex["id"], "messages": ex["messages"] + [{"role": "assistant", "content": ex["chosen"]}]})
            if ex.get("rejected"):
                stats[f"rejected:{ex['rejected_kind']}:harness_{c['rejected']}"] += 1
                pref.append({"id": ex["id"], "prompt": ex["messages"], "chosen": ex["chosen"], "rejected": ex["rejected"], "kind": ex["rejected_kind"]})
    # SFT and DPO use different questions: up to half of the train examples with a rejected
    # answer (at most --max-pref) go to DPO only.
    rng = random.Random(args.seed)
    rng.shuffle(pref)
    pref = pref[: min(len(pref) // 2, args.max_pref)]
    pref_ids = {p["id"] for p in pref}
    sft = [s for s in sft if s["id"] not in pref_ids]
    for name, rows in (("sft", sft), ("pref", pref), ("eval", test)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    abst = sum(1 for s in sft if s["messages"][-1]["content"] in (LANG["en"]["abstain"], LANG["fr"]["abstain"]))
    manifest = {
        "sft": len(sft),
        "sft_abstain_share": round(abst / max(1, len(sft)), 3),
        "pref": len(pref),
        "pref_kinds": dict(Counter(p["kind"] for p in pref)),
        "eval": len(test),
        "eval_by": dict(Counter(f"{t['lang']}:{t['ds']}:{'answerable' if t['answerable'] else 'unanswerable'}" for t in test)),
        "checks": dict(sorted(stats.items())),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["candidates", "finalize"], required=True)
    ap.add_argument("--output", default="data/grounded/v1")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--n-squad", type=int, default=60_000)
    ap.add_argument("--n-fr", type=int, default=50_000)
    ap.add_argument("--n-hotpot", type=int, default=40_000)
    ap.add_argument("--n-test", type=int, default=1_000, help="per test set (SQuAD, French; HotpotQA half)")
    ap.add_argument("--max-prompt-chars", type=int, default=5500, help="about 1400 tokens")
    ap.add_argument("--max-pref", type=int, default=40_000, help="DPO pairs kept (the rest stay in SFT)")
    ap.add_argument("--limit", type=int, help="small run for testing")
    args = ap.parse_args()
    {"candidates": stage_candidates, "finalize": stage_finalize}[args.stage](args)


if __name__ == "__main__":
    main()
