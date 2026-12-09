#!/usr/bin/env python
"""Preference optimisation (DPO) on top of the SFT model.

    torchrun --nproc_per_node=4 posttrain/dpo.py --config configs/kestrel-250m.yaml

The offline form of RLHF/RLAIF: instead of fitting a reward model and running PPO
against it, Direct Preference Optimisation (Rafailov et al. 2023) trains the policy
directly on preference pairs, with the SFT model as the frozen reference:

    loss = -log sigmoid(beta * [(log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l))])
           + nll_coef * NLL(y_w)     (RPO / Llama 3: keeps the chosen answers likely)

Pairs come from ``scripts/build_posttrain_data.py`` (``pref.train.npz``): UltraFeedback
(AI-feedback helpfulness), CAI harmlessness pairs (constitutional revision preferred over
the original answer) and French Orca pairs. Settings live in the ``preference`` section of
the model file (see configs/defaults.yaml).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aulvero.config import ModelConfig, load_run_config  # noqa: E402
from aulvero.model import AulveroLM  # noqa: E402
from aulvero.schedule import lr_at  # noqa: E402
from aulvero.training import (  # noqa: E402
    Deadline,
    MetricsLog,
    autocast,
    broadcast_int,
    build_optimizer,
    pick_device,
    save_checkpoint,
    seed_everything,
    set_lr,
    setup_distributed,
    teardown_distributed,
)


class PairDataset:
    def __init__(self, path, pad_id: int, seed: int, rank: int, world: int):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}
        n = len(self.z["prompt_offsets"]) - 1
        self.order = np.random.default_rng(seed).permutation(n)[rank::world]
        self.pad_id = pad_id
        self.cursor = 0

    def __len__(self) -> int:
        return len(self.order)

    def _get(self, key, i):
        off = self.z[f"{key}_offsets"]
        return self.z[key][off[i] : off[i + 1]].astype(np.int64)

    def batch(self, n_pairs: int, device):
        """2*n rows: chosen rows first, then rejected; labels only on the response."""
        seqs, resp_start = [], []
        picked = []
        for _ in range(n_pairs):
            if self.cursor >= len(self.order):
                self.cursor = 0
            picked.append(int(self.order[self.cursor]))
            self.cursor += 1
        for key in ("chosen", "rejected"):
            for i in picked:
                p = self._get("prompt", i)
                seqs.append(np.concatenate([p, self._get(key, i)]))
                resp_start.append(len(p))
        width = max(len(s) for s in seqs) - 1
        x = np.full((len(seqs), width), self.pad_id, dtype=np.int64)
        y = np.full((len(seqs), width), -100, dtype=np.int64)
        for r, (s, start) in enumerate(zip(seqs, resp_start, strict=True)):
            n = len(s) - 1
            x[r, :n] = s[:-1]
            lab = s[1:].copy()
            lab[: start - 1] = -100
            y[r, :n] = lab
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def sequence_logps(model, x, y):
    """Sum of log-probabilities of the labelled tokens, and their count, per row."""
    logits, _ = model(x)
    mask = y != -100
    logp = torch.gather(F.log_softmax(logits.float(), dim=-1), 2, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(-1), mask.sum(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", help="override preference.init_checkpoint")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--out-dir")
    args = ap.parse_args()

    run = load_run_config(args.config)
    c = run["preference"]
    if args.out_dir:
        c["out_dir"] = args.out_dir
    d = setup_distributed()
    seed_everything(c["seed"] + d.rank)
    device = pick_device(d)
    deadline = Deadline(args.deadline)
    out = Path(c["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    init = args.init or c["init_checkpoint"]
    ck = torch.load(init, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ck["model_config"])
    policy = AulveroLM(cfg)
    policy.load_state_dict(ck["model"])
    ref = AulveroLM(cfg)
    ref.load_state_dict(ck["model"])
    del ck
    policy.to(device)
    ref.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    from tokenizers import Tokenizer

    pad_id = Tokenizer.from_file(c["tokenizer"]).token_to_id("<pad>")
    data = Path(c["data"])
    train = PairDataset(data / "pref.train.npz", pad_id, c["seed"], d.rank, d.world)
    val = PairDataset(data / "pref.val.npz", pad_id, c["seed"], d.rank, d.world)

    accum = c["grad_accum_steps"]
    pairs_per_step = c["micro_batch_pairs"] * accum * d.world
    steps = math.ceil(len(train) * d.world * c["epochs"] / pairs_per_step)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    optimizer = build_optimizer(policy, c, device)
    model = DDP(policy, device_ids=[d.local_rank], broadcast_buffers=False) if d.enabled else policy
    log = MetricsLog(out, d.main)
    beta, nll_coef = float(c["beta"]), float(c.get("nll_coef", 0.0))
    if d.main:
        print(
            f"DPO {cfg.name}: {len(train) * d.world:,} pairs, {steps} steps x {pairs_per_step} pairs, "
            f"beta={beta}, nll_coef={nll_coef}, from {init}",
            flush=True,
        )

    def dpo_loss(x, y, n):
        with autocast(device, c["precision"]):
            pol, counts = sequence_logps(model, x, y)
            with torch.no_grad():
                ref_lp, _ = sequence_logps(ref, x, y)
        margin = (pol[:n] - ref_lp[:n]) - (pol[n:] - ref_lp[n:])
        loss = -F.logsigmoid(beta * margin).mean()
        if nll_coef:
            loss = loss + nll_coef * (-pol[:n] / counts[:n].clamp(min=1)).mean()
        acc = (margin > 0).float().mean()
        return loss, acc, margin.mean()

    reserve = float(c.get("deadline_reserve_s", 90))
    sched = {**c, "max_steps": steps, "warmup_steps": max(1, int(steps * c.get("warmup_fraction", 0.1)))}
    t_ref, step = None, 0
    while step < steps:
        if args.deadline and step == 3:
            t_ref = time.time()
        if args.deadline and step == 13 and t_ref is not None:
            per = (time.time() - t_ref) / 10
            new = broadcast_int(min(steps, step + max(1, int((deadline.remaining() - reserve) / per))), d)
            if d.main and new < steps:
                print(f"Time budget: {per:.2f}s/step -> {new} of {steps} steps", flush=True)
            steps = new
            sched["max_steps"] = steps
        set_lr(optimizer, lr_at(step, **sched))
        optimizer.zero_grad(set_to_none=True)
        stats = torch.zeros(3, device=device)
        for micro in range(accum):
            x, y = train.batch(c["micro_batch_pairs"], device)
            sync = model.no_sync() if d.enabled and micro < accum - 1 else nullcontext()
            with sync:
                loss, acc, margin = dpo_loss(x, y, c["micro_batch_pairs"])
                (loss / accum).backward()
            stats += torch.stack([loss.detach(), acc.detach(), margin.detach()]) / accum
        torch.nn.utils.clip_grad_norm_(policy.parameters(), c["grad_clip"])
        optimizer.step()
        if step % c["log_interval"] == 0 or step == steps - 1:
            if d.enabled:
                dist.all_reduce(stats)
                stats /= d.world
            log.write(
                step=step,
                loss=stats[0].item(),
                reward_acc=stats[1].item(),
                margin=stats[2].item(),
                lr=lr_at(step, **sched),
            )
        if (step and step % c["eval_interval"] == 0) or step == steps - 1:
            model.eval()
            vs = torch.zeros(2, device=device)
            with torch.no_grad():
                for _ in range(c["eval_batches"]):
                    x, y = val.batch(c["micro_batch_pairs"], device)
                    loss, acc, _ = dpo_loss(x, y, c["micro_batch_pairs"])
                    vs += torch.stack([loss, acc]) / c["eval_batches"]
            if d.enabled:
                dist.all_reduce(vs)
                vs /= d.world
            log.write(step=step, val_loss=vs[0].item(), val_reward_acc=vs[1].item())
            model.train()
        if args.deadline and step % 10 == 0 and deadline.passed(d, margin=reserve / 2):
            break
        step += 1

    if d.main:
        save_checkpoint(out / "final.pt", policy, None, min(step, steps - 1), run)
        print(f"Saved {out / 'final.pt'}", flush=True)
    if d.enabled:
        dist.barrier()
    teardown_distributed(d)


if __name__ == "__main__":
    main()
