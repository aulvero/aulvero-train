#!/usr/bin/env python
"""Download and tokenise all post-training data ahead of time (CPU only).

    python scripts/build_posttrain_data.py --output data/posttrain/v1

Writes, for the training stages in finetune/ and posttrain/:

- ``sft.{train,val}.npz``  conversations: tokens, loss mask (assistant turns), offsets
- ``pref.{train,val}.npz`` preference pairs: prompt / chosen / rejected tokens + offsets
- ``rl.{train,val}.jsonl``  RL prompts with verifiable ground truth (IFEval constraints, GSM8K)
- ``manifest.json``        counts and sources

The mixes follow the Aulvero constitution (posttrain/constitution.md): general
English/French instruction data, Constitutional-AI revisions and preferences
(HuggingFaceH4/cai-conversation-harmless), AI-feedback preferences (UltraFeedback),
and identity conversations.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aulvero.chat import IM_END, IM_START, encode_conversation  # noqa: E402
from aulvero.model import IGNORE_INDEX  # noqa: E402
from aulvero.rewards import ifeval_feasible  # noqa: E402
from posttrain.identity import identity_conversations  # noqa: E402

# (dataset, config/data_files, split, limit, kind)
SFT_SOURCES = [
    ("HuggingFaceTB/smol-smoltalk", None, "train", None, "messages"),
    ("kurakurai/luth-sft", "data/luth_smoltalk2-*.parquet", "train", None, "messages"),
    ("kurakurai/luth-sft", "data/luth_croissantllm-*.parquet", "train", None, "messages"),
    ("kurakurai/luth-sft", "data/luth_scholar-*.parquet", "train", None, "messages"),
    ("kurakurai/luth-sft", "data/luth_tulu3_persona_instruct-*.parquet", "train", None, "messages"),
    ("kurakurai/luth-sft", "data/luth_tulu3_persona_math-*.parquet", "train", None, "messages"),
    ("kurakurai/luth-sft", "data/luth_aya_dataset-*.parquet", "train", None, "messages"),
    ("kurakurai/luth-sft", "data/luth_openhermes-*.parquet", "train", 120_000, "messages"),
    ("HuggingFaceH4/cai-conversation-harmless", None, "train_sft", None, "messages"),
]
IDENTITY_REPEATS = 8


def _load(name, files, split):
    from datasets import load_dataset

    if files:
        return load_dataset(name, data_files={split: files}, split=split)
    return load_dataset(name, split=split)


def _clean_messages(messages) -> list[dict] | None:
    out = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            return None
        out.append({"role": role, "content": content.strip()})
    if not any(m["role"] == "assistant" and m["content"] for m in out):
        return None
    return out


TOKENIZER_PATH = "artifacts/tokenizer/tokenizer.json"


def _encode_chunk(args):
    """Worker: tokenise conversations, keep those with at least one learnable token."""
    path, convs, seq_len = args
    tok = Tokenizer.from_file(path)
    out = []
    for msgs in convs:
        ids, labels = encode_conversation(tok, msgs, seq_len)
        mask = np.asarray([lab != IGNORE_INDEX for lab in labels], dtype=np.bool_)
        if mask.any():
            out.append((np.asarray(ids, dtype=np.uint16), mask))
    return out


def _grounded_rows(grounded: str | None, name: str) -> list[dict]:
    """Rows of scripts/build_grounded_data.py output (sft.jsonl / pref.jsonl), or none."""
    if not grounded:
        return []
    with open(Path(grounded) / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_sft(tok, out: Path, seq_len: int, seed: int, grounded: str | None = None) -> dict:
    convs, counts = [], {}
    for name, files, split, limit, field in SFT_SOURCES:
        ds = _load(name, files, split)
        if limit and len(ds) > limit:
            ds = ds.shuffle(seed=seed).select(range(limit))
        n = 0
        for row in ds:
            msgs = _clean_messages(row[field])
            if msgs:
                convs.append(msgs)
                n += 1
        counts[f"{name}:{files or split}"] = n
        print(f"SFT {name} {files or ''}: {n:,}", flush=True)
    rows = _grounded_rows(grounded, "sft.jsonl")
    for row in rows:  # answer from the sources or say they don't say (aulvero agent format)
        msgs = _clean_messages(row["messages"])
        if msgs:
            convs.append(msgs)
    if rows:
        counts["grounded"] = len(rows)
        print(f"SFT grounded ({grounded}): {len(rows):,}", flush=True)
    ident = identity_conversations(seed)
    convs.extend(ident * IDENTITY_REPEATS)
    counts["identity"] = len(ident) * IDENTITY_REPEATS
    random.Random(seed).shuffle(convs)

    n_val = 2000
    for split, part in (("val", convs[:n_val]), ("train", convs[n_val:])):
        chunks = [part[i : i + 4000] for i in range(0, len(part), 4000)]
        with ProcessPoolExecutor(max_workers=min(32, os.cpu_count() or 1)) as pool:
            encoded = list(pool.map(_encode_chunk, [(TOKENIZER_PATH, c, seq_len) for c in chunks]))
        tokens = [t for chunk in encoded for t, _ in chunk]
        masks = [m for chunk in encoded for _, m in chunk]
        offsets = np.concatenate([[0], np.cumsum([len(t) for t in tokens])]).astype(np.int64)
        np.savez(
            out / f"sft.{split}.npz",
            tokens=np.concatenate(tokens),
            mask=np.concatenate(masks),
            offsets=offsets,
        )
        counts[f"sft_{split}_conversations"] = len(tokens)
        counts[f"sft_{split}_tokens"] = int(offsets[-1])
        print(f"SFT {split}: {len(tokens):,} conversations, {offsets[-1] / 1e6:.0f}M tokens", flush=True)
    return counts


def _pairs_ultrafeedback():
    ds = _load("HuggingFaceH4/ultrafeedback_binarized", None, "train_prefs")
    for r in ds:
        if r["score_chosen"] is not None and r["score_chosen"] <= r["score_rejected"]:
            continue  # ties carry no preference
        yield r["chosen"][:-1], r["chosen"][-1]["content"], r["rejected"][-1]["content"]


def _pairs_cai():
    ds = _load("HuggingFaceH4/cai-conversation-harmless", None, "train_prefs")
    for r in ds:
        if r["chosen"][-1]["content"].strip() == r["rejected"][-1]["content"].strip():
            continue
        yield r["chosen"][:-1], r["chosen"][-1]["content"], r["rejected"][-1]["content"]


def _pairs_french_orca():
    ds = _load("jpacifico/french-orca-dpo-pairs-revised", "french_orca_rlhf_revised.jsonl", "train")
    for r in ds:
        prompt = []
        if r.get("system") and r["system"] != "None":
            prompt.append({"role": "system", "content": r["system"]})
        prompt.append({"role": "user", "content": r["question"]})
        yield prompt, r["chosen"], r["rejected"]


PREF_SOURCES = {
    "ultrafeedback": _pairs_ultrafeedback,
    "cai_harmless": _pairs_cai,
    "french_orca": _pairs_french_orca,
}


def _encode_prompt(tok, prompt_msgs) -> list[int]:
    text = "".join(f"{IM_START}{m['role']}\n{m['content'].strip()}{IM_END}\n" for m in prompt_msgs)
    text += f"{IM_START}assistant\n"
    return tok.encode(text, add_special_tokens=False).ids


def build_pref(
    tok, out: Path, max_prompt: int, max_len: int, seed: int, grounded: str | None = None,
    grounded_max_prompt: int = 1536, grounded_max_len: int = 1800,
) -> dict:
    rows, counts = [], {}
    sources = [(name, fn, max_prompt, max_len) for name, fn in PREF_SOURCES.items()]
    if grounded:  # prompts carry the sources: longer than the general ones
        pairs = [(r["prompt"], r["chosen"], r["rejected"]) for r in _grounded_rows(grounded, "pref.jsonl")]
        sources.append(("grounded", lambda: iter(pairs), grounded_max_prompt, grounded_max_len))
    for name, fn, max_prompt, max_len in sources:
        n = 0
        for prompt_msgs, chosen, rejected in fn():
            msgs = _clean_messages(list(prompt_msgs) + [{"role": "assistant", "content": "x"}])
            if not msgs or not chosen or not rejected:
                continue
            p = _encode_prompt(tok, msgs[:-1])
            if len(p) > max_prompt:
                continue
            budget = max_len - len(p)
            c = tok.encode(chosen.strip() + IM_END, add_special_tokens=False).ids[:budget]
            r = tok.encode(rejected.strip() + IM_END, add_special_tokens=False).ids[:budget]
            if c == r:
                continue
            rows.append((p, c, r))
            n += 1
        counts[name] = n
        print(f"pref {name}: {n:,}", flush=True)
    random.Random(seed).shuffle(rows)
    n_val = 1000
    for split, part in (("val", rows[:n_val]), ("train", rows[n_val:])):
        arrays = {}
        for i, key in enumerate(("prompt", "chosen", "rejected")):
            seqs = [row[i] for row in part]
            arrays[key] = np.concatenate([np.asarray(s, dtype=np.uint16) for s in seqs])
            arrays[f"{key}_offsets"] = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(
                np.int64
            )
        np.savez(out / f"pref.{split}.npz", **arrays)
        counts[f"pref_{split}"] = len(part)
    return counts


GSM8K_SUFFIX = (
    "\n\nSolve the problem step by step, then give the final answer on the last line as: #### <number>"
)


def build_rl(out: Path, seed: int) -> dict:
    rng = random.Random(seed)
    items = []
    ds = _load("allenai/RLVR-IFeval", None, "train")
    for r in ds:
        if not ifeval_feasible(r["ground_truth"]):
            continue
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        if len(msgs[-1]["content"]) > 2500:
            continue
        items.append({"kind": "ifeval", "messages": msgs, "ground_truth": r["ground_truth"]})
    n_if = len(items)
    gsm_train = _load("openai/gsm8k", "main/train-*.parquet", "train")
    for r in gsm_train:
        items.append(
            {
                "kind": "gsm8k",
                "messages": [{"role": "user", "content": r["question"] + GSM8K_SUFFIX}],
                "ground_truth": r["answer"].split("####")[-1].strip(),
            }
        )
    rng.shuffle(items)
    val = items[:500]
    with open(out / "rl.train.jsonl", "w", encoding="utf-8") as f:
        for it in items[500:]:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(out / "rl.val.jsonl", "w", encoding="utf-8") as f:
        for it in val:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    gsm_test = _load("openai/gsm8k", "main/test-*.parquet", "test")
    with open(out / "gsm8k.test.jsonl", "w", encoding="utf-8") as f:
        for r in gsm_test:
            f.write(
                json.dumps(
                    {
                        "kind": "gsm8k",
                        "messages": [{"role": "user", "content": r["question"] + GSM8K_SUFFIX}],
                        "ground_truth": r["answer"].split("####")[-1].strip(),
                    }
                )
                + "\n"
            )
    print(f"RL prompts: {n_if:,} IFEval + {len(gsm_train):,} GSM8K", flush=True)
    return {"rl_ifeval": n_if, "rl_gsm8k": len(gsm_train), "rl_total": len(items)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.json")
    ap.add_argument("--output", default="data/posttrain/v1")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--pref-max-prompt", type=int, default=512)
    ap.add_argument("--pref-max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--only", choices=["sft", "pref", "rl"])
    ap.add_argument("--grounded", help="data/grounded/<v> from scripts/build_grounded_data.py: add its SFT and DPO data")
    ap.add_argument("--grounded-max-prompt", type=int, default=1536)
    ap.add_argument("--grounded-max-len", type=int, default=1800)
    args = ap.parse_args()
    global TOKENIZER_PATH
    TOKENIZER_PATH = args.tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if args.only in (None, "sft"):
        manifest["sft"] = build_sft(tok, out, args.seq_len, args.seed, args.grounded)
    if args.only in (None, "pref"):
        manifest["pref"] = build_pref(
            tok, out, args.pref_max_prompt, args.pref_max_len, args.seed,
            args.grounded, args.grounded_max_prompt, args.grounded_max_len,
        )
    if args.only in (None, "rl"):
        manifest["rl"] = build_rl(out, args.seed)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
