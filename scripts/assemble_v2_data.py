#!/usr/bin/env python
"""Put the v1 token files and the new v2 ones side by side in one data folder.

    python scripts/assemble_v2_data.py \
        --v1 data/packed/aulvero-v1 --new data/packed/aulvero-v2-new --out data/packed/aulvero-v2

``--new`` holds one sub-folder per build group (scripts/g5k/build_data_v2.oar.sh), each with
its own manifest. The output folder gets relative symlinks to every ``<source>.bin`` and
``<source>.val.bin`` (no copy; ``rsync -aL`` copies the real files when staging) and a merged
``manifest.json``. The manifest matters: the trainer reads the token dtype (uint16) from it.
All parts must have been tokenised with the same tokenizer.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def parts(v1: Path, new: Path) -> list[Path]:
    found = [v1] + sorted(p.parent for p in new.glob("*/manifest.json"))
    if new.joinpath("manifest.json").exists():
        found.append(new)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", default="data/packed/aulvero-v1")
    ap.add_argument("--new", default="data/packed/aulvero-v2-new")
    ap.add_argument("--out", default="data/packed/aulvero-v2")
    args = ap.parse_args()
    v1, new, out = Path(args.v1), Path(args.new), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    merged: dict = {"sources": {}, "parts": []}
    tokenizer = dtype = None
    for part in parts(v1, new):
        man = json.loads((part / "manifest.json").read_text())
        if tokenizer is None:
            tokenizer, dtype = man["tokenizer_sha256"], man.get("dtype", "uint16")
        if man["tokenizer_sha256"] != tokenizer or man.get("dtype", "uint16") != dtype:
            raise SystemExit(f"{part}: other tokenizer or dtype than {v1}")
        merged["parts"].append(str(part))
        for name, info in man["sources"].items():
            if name in merged["sources"]:
                raise SystemExit(f"source {name} appears twice ({part})")
            for suffix in (".bin", ".val.bin"):
                src = part / f"{name}{suffix}"
                if not src.exists():
                    raise SystemExit(f"missing {src}")
                link = out / f"{name}{suffix}"
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(os.path.relpath(src.resolve(), out.resolve()))
            merged["sources"][name] = {**info, "from": str(part)}
    merged["dtype"] = dtype
    merged["tokenizer_sha256"] = tokenizer
    merged["total_tokens"] = sum(s["tokens"] for s in merged["sources"].values())
    (out / "manifest.json").write_text(json.dumps(merged, indent=2))
    new_tokens = sum(s["tokens"] for s in merged["sources"].values() if s["from"] != str(v1))
    print(
        f"{out}: {len(merged['sources'])} sources, {merged['total_tokens'] / 1e9:.2f}B tokens "
        f"({new_tokens / 1e9:.2f}B new)"
    )


if __name__ == "__main__":
    main()
