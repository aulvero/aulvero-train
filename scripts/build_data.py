#!/usr/bin/env python
"""Build the pre-training token files for a mix (default: data/mixes/aulvero-v1.yaml).

Two stages, both restartable:

    # 1. sample text from every source and train the shared BPE tokenizer
    python scripts/build_data.py --stage tokenizer --workdir /tmp/aulvero-build
    # 2. download + clean + tokenise every source into data/packed/<mix>/<source>.bin
    python scripts/build_data.py --stage tokenize --workdir /tmp/aulvero-build --workers 64

Files are fetched with ``huggingface_hub`` into ``--workdir`` (use a local disk), read
column by column, cleaned with the same rules as the rest of the repo, tokenised and
written as flat ``uint16`` token files (vocabulary < 65,536). Each document is stored as
``<bos> tokens <eos>``. Shards are picked evenly across each dataset's file list so a
source covers all its crawls, and a source stops once it reaches ``target_tokens``.
A ``manifest.json`` records token counts per source, the tokenizer hash and the mix.
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aulvero.data import acceptable, acceptable_code, clean_code, clean_text  # noqa: E402

VAL_DOCS = 500  # documents of each source's first shard kept for validation
DTYPE = np.uint16

# ---------------------------------------------------------------- file listing


def expand_braces(pattern: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    out = []
    for alt in m.group(1).split(","):
        out.extend(expand_braces(pattern[: m.start()] + alt + pattern[m.end() :]))
    return out


_LISTING_CACHE: dict[str, list[str]] = {}


def list_files(repo: str, pattern: str) -> list[str]:
    from huggingface_hub import HfApi

    if repo not in _LISTING_CACHE:
        for attempt in range(5):
            try:
                _LISTING_CACHE[repo] = sorted(HfApi().list_repo_files(repo, repo_type="dataset"))
                break
            except Exception:  # noqa: BLE001 - network hiccups
                if attempt == 4:
                    raise
                time.sleep(10 * (attempt + 1))
    pats = expand_braces(pattern)
    return [f for f in _LISTING_CACHE[repo] if any(fnmatch.fnmatch(f, p) for p in pats)]


def source_files(src: dict) -> list[tuple[str, str]]:
    """(repo, path) pairs of a source, ordered so that any prefix is spread evenly."""
    parts = src.get("parts") or [{"repo": src["repo"], "files": src["files"]}]
    pairs = []
    for part in parts:
        files = list_files(part["repo"], part["files"])
        if not files:
            raise SystemExit(f"No files match {part['repo']}:{part['files']}")
        pairs.extend((part["repo"], f) for f in files)
    if src.get("parts"):
        return pairs  # chat parts are small: take them all, in order
    # skip_files: drop the first N files of the spread order, i.e. the files an earlier mix
    # with the same repo/pattern already used (its manifest "files" count), so a new mix
    # only adds unseen documents. Valid while the repo's file list is unchanged.
    return spread_order(pairs)[int(src.get("skip_files", 0)) :]


def spread_order(items: list) -> list:
    """Reorder so every prefix samples the whole list (bit-reversal style)."""
    n = len(items)
    order, seen = [], set()
    step = 1 << max(0, math.ceil(math.log2(max(1, n))))
    while step >= 1:
        for i in range(0, n, step):
            if i not in seen:
                seen.add(i)
                order.append(items[i])
        step //= 2
    return order


def download(repo: str, path: str, workdir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    for attempt in range(6):
        try:
            return Path(hf_hub_download(repo, path, repo_type="dataset", cache_dir=str(workdir / "hf-cache")))
        except Exception as e:  # noqa: BLE001
            if attempt == 5:
                raise
            print(f"download retry {repo}/{path}: {e}", flush=True)
            time.sleep(15 * (attempt + 1))
    raise AssertionError


# ---------------------------------------------------------------- reading


def chat_to_text(messages) -> str:
    if isinstance(messages, str):
        messages = json.loads(messages)
    pieces = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant"):
            return ""
        pieces.append(f"<|im_start|>{role}\n{(m.get('content') or '').strip()}<|im_end|>\n")
    return "".join(pieces) if any(m.get("role") == "assistant" for m in messages) else ""


def iter_documents(local: Path, src: dict):
    """Yield cleaned, accepted documents from one downloaded file."""
    field = src.get("text_field", "text")
    kind = src.get("kind", "text")
    min_score = src.get("min_int_score")
    fmt = src.get("format", "parquet")

    def rows():
        if fmt == "parquet":
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(local)
            cols = [field] + (["int_score"] if min_score is not None else [])
            for batch in pf.iter_batches(batch_size=2048, columns=cols):
                yield from batch.to_pylist()
        else:
            opener = gzip.open if str(local).endswith(".gz") else open
            with opener(local, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            continue

    for row in rows():
        if min_score is not None:
            try:
                if int(float(row.get("int_score") or 0)) < min_score:
                    continue
            except (TypeError, ValueError):
                continue
        raw = row.get(field)
        if raw is None:
            continue
        if kind == "chat":
            text = chat_to_text(raw)
            if text:
                yield text
            continue
        if kind == "code":
            text = clean_code(str(raw))
            if acceptable_code(
                text, min_chars=src.get("min_chars", 80), max_chars=src.get("max_chars", 300_000)
            ):
                yield text
        else:
            text = clean_text(str(raw))
            if acceptable(text, min_chars=src.get("min_chars", 200), max_chars=src.get("max_chars", 200_000)):
                yield text


# ---------------------------------------------------------------- stage 1: tokenizer


def stage_tokenizer(mix: dict, workdir: Path, repo_root: Path) -> None:
    tcfg = mix["tokenizer"]
    out_dir = repo_root / tcfg["output"]
    if (out_dir / "tokenizer.json").exists():
        print(f"Tokenizer already at {out_dir}; delete it to retrain.")
        return
    sample = workdir / "tokenizer-sample.jsonl"
    total_chars = float(tcfg["sample_chars"])
    with open(sample, "w", encoding="utf-8") as out:
        for name, src in mix["sources"].items():
            share = float(src.get("tokenizer_share", 0))
            if share <= 0:
                continue
            budget = int(total_chars * share)
            got = 0
            for repo, path in source_files(src):
                local = download(repo, path, workdir)
                for text in iter_documents(local, src):
                    out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    got += len(text)
                    if got >= budget:
                        break
                if got >= budget:
                    break
            print(f"tokenizer sample: {name} {got / 1e6:.0f}M chars", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/train_tokenizer.py"),
            "--input",
            str(sample),
            "--output",
            str(out_dir),
            "--vocab-size",
            str(tcfg["vocab_size"]),
            "--max-docs",
            "100000000",
        ],
        check=True,
    )


# ---------------------------------------------------------------- stage 2: tokenize


def tokenize_file(task: dict) -> dict:
    """Worker: one (source, file) -> <tmp>/<source>/<idx>.bin (+ val for idx 0)."""
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(task["tokenizer"])
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    src = task["src"]
    out_dir = Path(task["tmp_dir"]) / task["source"]
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{task['idx']:05d}.bin"
    done = final.with_suffix(".json")
    if done.exists():
        return json.loads(done.read_text())
    local = download(task["repo"], task["path"], Path(task["workdir"]))
    n_train = n_val = n_docs = 0
    tmp = final.with_suffix(".part")
    val_f = open(out_dir / "val.bin", "wb") if task["idx"] == 0 else None
    with open(tmp, "wb") as f:
        batch: list[str] = []

        def flush(batch):
            nonlocal n_train, n_val, n_docs
            for enc in tok.encode_batch(batch, add_special_tokens=False):
                ids = np.asarray([bos, *enc.ids, eos], dtype=DTYPE)
                if val_f is not None and n_docs < VAL_DOCS:
                    ids.tofile(val_f)
                    n_val += len(ids)
                else:
                    ids.tofile(f)
                    n_train += len(ids)
                n_docs += 1

        for text in iter_documents(local, src):
            batch.append(text)
            if len(batch) >= 512:
                flush(batch)
                batch = []
        if batch:
            flush(batch)
    if val_f is not None:
        val_f.close()
    os.replace(tmp, final)
    if task.get("delete_after"):
        # hf_hub_download returns a symlink into the cache's blobs/: delete the blob too,
        # or the cache keeps every downloaded file and fills the disk (v2 build, 2026-12-14).
        blob = local.resolve()
        for p in (local, blob):
            try:
                p.unlink()
            except OSError:
                pass
    info = {
        "source": task["source"],
        "idx": task["idx"],
        "tokens": n_train,
        "val_tokens": n_val,
        "docs": n_docs,
    }
    done.write_text(json.dumps(info))
    return info


def stage_tokenize(mix: dict, args, repo_root: Path) -> None:
    tok_path = repo_root / mix["tokenizer"]["output"] / "tokenizer.json"
    if not tok_path.exists():
        raise SystemExit("Train the tokenizer first (--stage tokenizer).")
    from tokenizers import Tokenizer

    vocab = Tokenizer.from_file(str(tok_path)).get_vocab_size()
    if vocab > np.iinfo(DTYPE).max:
        raise SystemExit(f"vocabulary {vocab} does not fit in {DTYPE}")
    workdir = Path(args.workdir)
    tmp_dir = Path(args.tokens_dir) if args.tokens_dir else workdir / "tokens"
    out_dir = repo_root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    sources = {k: v for k, v in mix["sources"].items() if not only or k in only}

    files = {name: source_files(src) for name, src in sources.items()}
    counts: dict[str, int] = {name: 0 for name in sources}
    next_idx = {name: 0 for name in sources}
    in_flight: dict[str, int] = {name: 0 for name in sources}
    per_file: dict[str, list[int]] = {name: [] for name in sources}

    def make_task(name):
        i = next_idx[name]
        next_idx[name] += 1
        repo, path = files[name][i]
        return {
            "source": name,
            "idx": i,
            "repo": repo,
            "path": path,
            "src": sources[name],
            "tokenizer": str(tok_path),
            "workdir": str(workdir),
            "tmp_dir": str(tmp_dir),
            "delete_after": True,
        }

    def wanted(name) -> int:
        """How many more files to launch for this source."""
        target = float(sources[name]["target_tokens"])
        remaining = target - counts[name]
        left = len(files[name]) - next_idx[name]
        if remaining <= 0 or left <= 0:
            return 0
        if not per_file[name]:  # no estimate yet: one probe file
            return 1 if in_flight[name] == 0 else 0
        est = max(1.0, float(np.mean(per_file[name])))
        need = math.ceil(remaining / est * 1.03) - in_flight[name]
        return max(0, min(need, left))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}

        def top_up():
            for name in sources:
                for _ in range(wanted(name)):
                    if len(futures) >= args.workers * 2:
                        return
                    fut = pool.submit(tokenize_file, make_task(name))
                    futures[fut] = name
                    in_flight[name] += 1

        top_up()
        while futures:
            for fut in as_completed(list(futures)):
                name = futures.pop(fut)
                in_flight[name] -= 1
                info = fut.result()
                counts[name] += info["tokens"]
                per_file[name].append(info["tokens"])
                print(
                    f"[{time.time() - t0:7.0f}s] {name} #{info['idx']}: {info['tokens'] / 1e6:.0f}M tokens "
                    f"-> {counts[name] / 1e9:.2f}/{float(sources[name]['target_tokens']) / 1e9:.2f}B",
                    flush=True,
                )
                top_up()
                break

    # Downloads are no longer needed: free the scratch disk before writing the output.
    shutil.rmtree(workdir / "hf-cache", ignore_errors=True)

    # Concatenate shards (in index order) and truncate to the target size.
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"sources": {}}
    for name, src in sources.items():
        shards = sorted((tmp_dir / name).glob("[0-9]*.bin"))
        target = int(float(src["target_tokens"]))
        written = 0
        with open(out_dir / f"{name}.bin", "wb") as out:
            for shard in shards:
                data = np.fromfile(shard, dtype=DTYPE)
                take = data[: max(0, target - written)]
                take.tofile(out)
                written += len(take)
                if written >= target:
                    break
        shutil.copyfile(tmp_dir / name / "val.bin", out_dir / f"{name}.val.bin")
        if not args.keep_shards:
            shutil.rmtree(tmp_dir / name, ignore_errors=True)
        val_tokens = os.path.getsize(out_dir / f"{name}.val.bin") // np.dtype(DTYPE).itemsize
        manifest["sources"][name] = {"tokens": written, "val_tokens": val_tokens, "files": len(shards)}
        print(f"{name}: {written / 1e9:.2f}B tokens, val {val_tokens / 1e6:.1f}M", flush=True)
    manifest["dtype"] = np.dtype(DTYPE).name
    manifest["tokenizer_sha256"] = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    manifest["mix"] = args.config
    manifest["total_tokens"] = sum(s["tokens"] for s in manifest["sources"].values())
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {manifest_path}: {manifest['total_tokens'] / 1e9:.2f}B tokens")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="data/mixes/aulvero-v1.yaml")
    ap.add_argument("--stage", choices=["tokenizer", "tokenize", "all"], default="all")
    ap.add_argument("--workdir", default="/tmp/aulvero-build", help="local scratch for downloads")
    ap.add_argument("--output-dir", default="data/packed/aulvero-v1")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 3))
    ap.add_argument("--only", help="comma-separated source names (tokenize stage)")
    ap.add_argument(
        "--tokens-dir",
        help="where per-shard token files go (default <workdir>/tokens); put it on shared "
        "storage to resume the build on another machine",
    )
    ap.add_argument("--keep-shards", action="store_true", help="keep per-shard files after concatenation")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    mix = yaml.safe_load(open(repo_root / args.config, encoding="utf-8"))
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("tokenizer", "all"):
        stage_tokenizer(mix, workdir, repo_root)
    if args.stage in ("tokenize", "all"):
        stage_tokenize(mix, args, repo_root)


if __name__ == "__main__":
    main()
