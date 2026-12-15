#!/usr/bin/env python
"""Does the model answer from the sources, say when they don't say, and not invent?

    python posttrain/eval_grounded.py --checkpoint checkpoints/heron-500m/dpo/final.pt \\
        --data data/grounded/v1 --out reports/grounded/heron-v1 [--agent ~/aulvero-agent]

Runs greedy decoding (one GPU) on data/grounded/<v>/eval.jsonl (questions with sources, in the
aulvero agent's exact prompt; articles never seen in training) and on simpleqa.jsonl (no
sources, closed book), then scores with aulvero.grounded_eval:

- invented-answer rate: wrong or made-up answers, over all questions
- over-refusal rate: "the sources don't say" when they do
- SimpleQA: correct / incorrect / not attempted

With --agent (the aulvero-agent folder, dist/ built; node on PATH or --node), every answer also
goes through the agent's own checker (scripts/check_grounded.mjs), which gives what a user would
actually see: answers the agent shows ("verified") that are wrong are the invented answers
that get through.

Writes answers.jsonl and summary.json in --out.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aulvero.chat import IM_END, IM_START  # noqa: E402
from aulvero.config import ModelConfig  # noqa: E402
from aulvero.generate import sample  # noqa: E402
from aulvero.grounded_eval import (  # noqa: E402
    score,
    score_closed_book,
    summary,
    summary_closed_book,
)
from aulvero.model import AulveroLM  # noqa: E402
from aulvero.training import autocast  # noqa: E402

CLOSED_BOOK_SYSTEM = (
    "You are Aulvero, a careful assistant. Answer in one sentence. If you are not sure of the "
    "answer, say \"I'm not sure.\" instead of guessing."
)


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def prompt_ids(tok: Tokenizer, messages: list[dict]) -> list[int]:
    text = "".join(f"{IM_START}{m['role']}\n{m['content'].strip()}{IM_END}\n" for m in messages)
    return tok.encode(text + f"{IM_START}assistant\n", add_special_tokens=False).ids


@torch.no_grad()
def generate_all(model, tok, prompts: list[list[int]], max_new: int, batch: int, device) -> list[str]:
    """Greedy answers, in input order; batches of similar length to limit padding."""
    im_end, eos, pad = tok.token_to_id(IM_END), tok.token_to_id("<eos>"), tok.token_to_id("<pad>")
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[str] = [""] * len(prompts)
    t0 = time.time()
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        with autocast(device, "bf16"):
            res = sample(model, [prompts[i] for i in idx], max_new, {im_end, eos}, pad, temperature=0)
        for i, ids in zip(idx, res, strict=True):
            out[i] = tok.decode([t for t in ids if t not in (im_end, eos)], skip_special_tokens=True).strip()
        print(f"  {min(s + batch, len(order))}/{len(order)} answers ({time.time() - t0:.0f}s)", flush=True)
    return out


def harness_verdicts(items, answers, agent: str, node: str, data: Path) -> list[str]:
    """The agent's checker on every answer (scripts/check_grounded.mjs)."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(data / "agent_strings.json", Path(tmp) / "agent_strings.json")
        with open(Path(tmp) / "candidates.jsonl", "w", encoding="utf-8") as f:
            for it, a in zip(items, answers, strict=True):
                row = {k: it[k] for k in ("id", "answerable", "question", "sources")}
                f.write(json.dumps({**row, "split": "test", "chosen": a, "rejected": None}, ensure_ascii=False) + "\n")
        script = Path(__file__).resolve().parents[1] / "scripts" / "check_grounded.mjs"
        subprocess.run([node, str(script), "--agent", agent, tmp], check=True)
        got = {json.loads(line)["id"]: json.loads(line)["chosen"] for line in open(Path(tmp) / "checked.jsonl")}
    return [got[it["id"]] for it in items]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    ap.add_argument("--data", default="data/grounded/v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, help="first N questions of each file (quick check)")
    ap.add_argument("--agent", help="aulvero-agent folder: also run the agent's checker")
    ap.add_argument("--node", default="node")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = AulveroLM(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok = Tokenizer.from_file(args.tokenizer)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    items = load_jsonl(data / "eval.jsonl", args.limit)
    closed = load_jsonl(data / "simpleqa.jsonl", args.limit)
    print(f"{len(items)} questions with sources, {len(closed)} closed-book", flush=True)
    answers = generate_all(model, tok, [prompt_ids(tok, it["messages"]) for it in items], args.max_new_tokens, args.batch, device)
    closed_msgs = [[{"role": "system", "content": CLOSED_BOOK_SYSTEM}, {"role": "user", "content": it["question"]}] for it in closed]
    closed_answers = generate_all(model, tok, [prompt_ids(tok, m) for m in closed_msgs], 64, args.batch, device)

    verdicts = [score(it, a) for it, a in zip(items, answers, strict=True)]
    closed_verdicts = [score_closed_book(it, a) for it, a in zip(closed, closed_answers, strict=True)]
    result = {
        "checkpoint": args.checkpoint,
        "data": str(data),
        "model_alone": summary(items, verdicts),
        "simpleqa_closed_book": summary_closed_book(closed_verdicts),
    }
    harness = None
    if args.agent:
        harness = harness_verdicts(items, answers, args.agent, args.node, data)
        shown = [(it, v) for it, v, h in zip(items, verdicts, harness, strict=True) if h == "verified"]
        result["agent_checker"] = {
            "verdicts": dict(Counter(harness)),
            # what the user sees as a checked answer, and how often that answer is wrong
            "shown_as_verified": len(shown),
            "wrong_among_shown": sum(1 for _, v in shown if v in ("wrong", "invented")),
            "wrong_rate_among_shown": round(
                sum(1 for _, v in shown if v in ("wrong", "invented")) / max(1, len(shown)), 4
            ),
        }
    with open(out / "answers.jsonl", "w", encoding="utf-8") as f:
        for i, (it, a, v) in enumerate(zip(items, answers, verdicts, strict=True)):
            row = {"id": it["id"], "lang": it["lang"], "ds": it["ds"], "answerable": it["answerable"],
                   "gold": it["gold"], "answer": a, "verdict": v}
            if harness:
                row["agent_checker"] = harness[i]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        for it, a, v in zip(closed, closed_answers, closed_verdicts, strict=True):
            f.write(json.dumps({"id": it["id"], "gold": it["gold"], "answer": a, "verdict": v}, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
