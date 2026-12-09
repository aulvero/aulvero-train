from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch

SPACE_RE = re.compile(r"[ \t]+")
BLANK_RE = re.compile(r"\n{3,}")
CODE_BLANK_RE = re.compile(r"\n{6,}")
TRAILING_WS_RE = re.compile(r"[ \t]+$", re.MULTILINE)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\x00", "")
    text = SPACE_RE.sub(" ", text)
    text = BLANK_RE.sub("\n\n", text)
    return text.strip()


def clean_code(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = TRAILING_WS_RE.sub("", text)
    text = CODE_BLANK_RE.sub("\n\n\n\n\n", text)
    return text.strip("\n")


def acceptable(text: str, min_chars=200, max_chars=200_000) -> bool:
    if not (min_chars <= len(text) <= max_chars):
        return False
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text) / max(1, len(text))
    alpha = sum(ch.isalpha() for ch in text) / max(1, len(text))
    return printable > 0.98 and alpha > 0.35


def acceptable_code(text: str, min_chars=80, max_chars=300_000) -> bool:
    if not (min_chars <= len(text) <= max_chars):
        return False
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text) / max(1, len(text))
    lines = text.splitlines() or [text]
    long_lines = sum(len(line) > 2000 for line in lines) / max(1, len(lines))
    return printable > 0.95 and long_lines < 0.02


def iter_jsonl(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("text"):
                    yield row["text"]


def token_dtype(path: str | Path) -> np.dtype:
    """uint16 for files written by scripts/build_data.py (listed in a manifest.json next
    to them), uint32 for the older scripts/pack_data.py output."""
    manifest = Path(path).parent / "manifest.json"
    if manifest.exists():
        return np.dtype(json.loads(manifest.read_text()).get("dtype", "uint16"))
    return np.dtype(np.uint32)


def _to_device(a: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(a)
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


class MixtureDataset:
    """Samples fixed-length windows from several token files with per-phase weights.

    ``weights`` maps a phase name ("stable", "anneal", ...) to ``{source: weight}``.
    Each sequence comes from one source, chosen at random with the current phase's
    weights; the window start is uniform within that source. Call ``set_phase`` to
    switch (the pre-training loop does it when the learning-rate decay starts).
    """

    def __init__(
        self,
        data_dir: str | Path,
        weights: dict[str, dict[str, float]],
        seq_len: int,
        seed: int = 0,
        split: str = "train",
        phase: str = "stable",
    ):
        data_dir = Path(data_dir)
        names = sorted({name for mix in weights.values() for name, w in mix.items() if w > 0})
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.data = {}
        for name in names:
            path = data_dir / (f"{name}.bin" if split == "train" else f"{name}.val.bin")
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing (run scripts/build_data.py)")
            arr = np.memmap(path, dtype=token_dtype(path), mode="r")
            if len(arr) > seq_len + 1:
                self.data[name] = arr
        self.weights = {}
        for phase_name, mix in weights.items():
            items = [(n, float(w)) for n, w in mix.items() if w > 0 and n in self.data]
            if not items:
                raise ValueError(f"phase {phase_name!r} has no usable source")
            total = sum(w for _, w in items)
            self.weights[phase_name] = ([n for n, _ in items], np.array([w / total for _, w in items]))
        self.set_phase(phase)

    def set_phase(self, phase: str) -> None:
        if phase not in self.weights:
            raise ValueError(f"unknown data phase {phase!r}")
        self.phase = phase

    def batch(self, batch_size: int, device: torch.device):
        names, probs = self.weights[self.phase]
        picks = self.rng.choice(len(names), size=batch_size, p=probs)
        x = np.empty((batch_size, self.seq_len), dtype=np.int64)
        y = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for row, k in enumerate(picks):
            arr = self.data[names[k]]
            i = int(self.rng.integers(0, len(arr) - self.seq_len - 1))
            window = np.asarray(arr[i : i + self.seq_len + 1], dtype=np.int64)
            x[row], y[row] = window[:-1], window[1:]
        return _to_device(x, device), _to_device(y, device)


class TokenBinDataset:
    def __init__(self, path: str, seq_len: int, seed: int = 0):
        self.data = np.memmap(path, dtype=token_dtype(path), mode="r")
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{path} is too small for sequence length {seq_len}")

    def batch(self, batch_size: int, device: torch.device):
        starts = self.rng.integers(0, len(self.data) - self.seq_len - 1, size=batch_size)
        x = np.stack([self.data[i : i + self.seq_len] for i in starts]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.seq_len] for i in starts]).astype(np.int64)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )
