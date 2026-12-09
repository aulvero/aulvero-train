"""Pieces shared by pre-training and fine-tuning."""

from __future__ import annotations

import json
import os
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass
class Dist:
    enabled: bool
    local_rank: int
    rank: int
    world: int

    @property
    def main(self) -> bool:
        return self.rank == 0


def setup_distributed() -> Dist:
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl")
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        return Dist(True, local, dist.get_rank(), dist.get_world_size())
    return Dist(False, 0, 0, 1)


def teardown_distributed(d: Dist) -> None:
    if d.enabled:
        dist.destroy_process_group()


def pick_device(d: Dist) -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device(f"cuda:{d.local_rank}")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


class CombinedOptimizer:
    """Several optimizers stepped together (Muon for hidden matrices + AdamW for the rest).

    Exposes the small part of the ``torch.optim.Optimizer`` API the training loops use.
    Every param group carries an ``lr_scale``; ``set_lr`` applies ``lr * lr_scale``.
    """

    def __init__(self, optimizers: list[torch.optim.Optimizer]):
        self.optimizers = optimizers

    @property
    def param_groups(self):
        return [g for opt in self.optimizers for g in opt.param_groups]

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for opt, s in zip(self.optimizers, state["optimizers"], strict=True):
            opt.load_state_dict(s)


def set_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)


def build_optimizer(model: torch.nn.Module, c: dict, device: torch.device):
    """AdamW (default) or Muon + AdamW, with no weight decay on norms (1-D parameters).

    ``optimizer: muon`` uses ``torch.optim.Muon`` (Newton-Schulz orthogonalised momentum,
    Keller Jordan 2024; Moonlight, Liu et al. 2025) for the 2-D weights inside the
    transformer blocks, and AdamW for embeddings / output head and norms. Muon's update is
    rescaled to AdamW's RMS (``adjust_lr_fn="match_rms_adamw"``, as in Moonlight) so the
    same learning rate and weight decay carry over; ``muon_lr_scale`` multiplies it.
    """
    kind = c.get("optimizer", "adamw")
    seen = set()
    hidden, embed, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.dim() < 2:
            no_decay.append(p)
        elif kind == "muon" and ".blocks." in f".{name}" and "embed" not in name:
            hidden.append(p)
        else:
            embed.append(p)
    adam_kwargs = dict(
        lr=c["learning_rate"],
        betas=(c["beta1"], c["beta2"]),
        eps=c.get("adam_eps", 1e-8),
        fused=device.type == "cuda",
    )
    adam_groups = [
        {"params": embed, "weight_decay": c["weight_decay"], "lr_scale": 1.0},
        {"params": no_decay, "weight_decay": 0.0, "lr_scale": 1.0},
    ]
    if kind == "adamw":
        return torch.optim.AdamW(adam_groups, **adam_kwargs)
    if kind != "muon":
        raise ValueError(f"Unknown optimizer: {kind}")
    scale = float(c.get("muon_lr_scale", 1.0))
    muon = torch.optim.Muon(
        [{"params": hidden, "lr_scale": scale}],
        lr=c["learning_rate"] * scale,
        weight_decay=c["weight_decay"],
        momentum=c.get("muon_momentum", 0.95),
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )
    return CombinedOptimizer([muon, torch.optim.AdamW(adam_groups, **adam_kwargs)])


def grad_accum_steps(c: dict, world: int) -> int:
    """Derive gradient accumulation from the global batch size in tokens."""
    per_step = c["micro_batch_size"] * c["seq_len"] * world
    total = c["global_batch_tokens"]
    if total % per_step:
        raise ValueError(
            f"global_batch_tokens={total} is not divisible by micro_batch_size*seq_len*GPUs={per_step}"
        )
    return total // per_step


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    raw = model.module if isinstance(model, DDP) else model
    return raw._orig_mod if hasattr(raw, "_orig_mod") else raw


def save_checkpoint(path: Path, model, optimizer, step: int, run_config: dict, **extra) -> None:
    raw = unwrap(model)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": raw.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "step": step,
            "run_config": run_config,
            "model_config": raw.cfg.to_dict(),
            **extra,
        },
        tmp,
    )
    os.replace(tmp, path)  # never leave a half-written checkpoint behind


def latest_checkpoint(out_dir: Path) -> Path | None:
    """Newest resumable checkpoint (step-*.pt) in a run directory, if any."""
    steps = sorted(Path(out_dir).glob("step-*.pt"))
    return steps[-1] if steps else None


class Deadline:
    """Wall-clock budget shared by every rank (``deadline`` is a Unix timestamp)."""

    def __init__(self, deadline: float | None):
        self.deadline = deadline

    def remaining(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - time.time()

    def passed(self, d: Dist, margin: float = 0.0) -> bool:
        """True on every rank once rank 0 sees less than ``margin`` seconds left."""
        flag = torch.tensor([1.0 if self.remaining() < margin else 0.0], device=_dist_device(d))
        if d.enabled:
            dist.broadcast(flag, 0)
        return bool(flag.item())


def _dist_device(d: Dist) -> torch.device:
    return torch.device(f"cuda:{d.local_rank}") if d.enabled else torch.device("cpu")


def broadcast_int(value: int, d: Dist) -> int:
    t = torch.tensor([value], dtype=torch.long, device=_dist_device(d))
    if d.enabled:
        dist.broadcast(t, 0)
    return int(t.item())


def prune_checkpoints(out_dir: Path, keep_last: int | None) -> None:
    if not keep_last:
        return
    steps = sorted(out_dir.glob("step-*.pt"))
    for old in steps[:-keep_last]:
        old.unlink(missing_ok=True)


class MetricsLog:
    """Prints a line and appends JSON to ``metrics.jsonl`` in the run directory."""

    def __init__(self, out_dir: Path, enabled: bool):
        self.enabled = enabled
        self.path = out_dir / "metrics.jsonl"
        self.t0 = time.time()

    def write(self, **row) -> None:
        if not self.enabled:
            return
        row["time"] = round(time.time() - self.t0, 1)
        print(" ".join(f"{k}={_fmt(v)}" for k, v in row.items()), flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3e}" if abs(v) < 1e-2 else f"{v:.4f}"
    return str(v)
