#!/usr/bin/env python
"""Pre-train an Aulvero model from scratch.

    python pretrain/train.py --config configs/kestrel-250m.yaml
    torchrun --standalone --nproc_per_node=8 pretrain/train.py --config configs/condor-900m.yaml

Resume with ``--resume checkpoints/<name>/pretrain/step-0010000.pt`` or ``--resume auto``
(newest step-*.pt in the run directory, or a fresh start if there is none).

Fixed compute window (cluster reservations): pass ``--deadline <unix time>``. The loop
measures its own speed and sets ``max_steps`` so that the warmup-stable-decay schedule
finishes just before the deadline; the estimate is refreshed during the stable phase and
frozen once the decay starts. When ``pretrain.mixture`` has an ``anneal`` phase, the data
mix switches to it at the start of the decay, and ``pre-decay.pt`` is saved so the stable
phase can be continued later.

Continue the stable phase of an earlier run (e.g. on new data) with
``--extend-from <run>/pretrain/pre-decay.pt --deadline <t>``: weights, optimizer state and
step count come from that checkpoint, but its frozen schedule is dropped, so the loop
re-measures its speed and places a new decay at the end of this window. It only applies to a
fresh output directory; once this run has its own step-*.pt, ``--resume auto`` takes over
(so a restart in the middle of the new decay keeps that decay).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aulvero.config import ModelConfig, load_run_config  # noqa: E402
from aulvero.data import MixtureDataset, TokenBinDataset  # noqa: E402
from aulvero.model import AulveroLM  # noqa: E402
from aulvero.schedule import lr_at  # noqa: E402
from aulvero.training import (  # noqa: E402
    Deadline,
    MetricsLog,
    autocast,
    broadcast_int,
    build_optimizer,
    grad_accum_steps,
    latest_checkpoint,
    pick_device,
    prune_checkpoints,
    save_checkpoint,
    seed_everything,
    set_lr,
    setup_distributed,
    teardown_distributed,
)


def decay_start(max_steps: int, c: dict) -> int:
    if c.get("lr_schedule", "wsd") != "wsd":
        return max_steps
    return max_steps - max(1, int(max_steps * c.get("decay_fraction", 0.2)))


def flops_per_token(cfg: ModelConfig, n_params: int, seq_len: int) -> float:
    """Training FLOPs per token: 6N for the matmuls + causal attention scores."""
    return 6 * n_params + 6 * cfg.n_layers * cfg.d_model * seq_len


def build_data(c: dict, seq_len: int, seed: int):
    if c.get("mixture"):
        train = MixtureDataset(c["data_dir"], c["mixture"], seq_len, seed=seed)
        names = sorted(train.data)
        val = MixtureDataset(
            c["data_dir"],
            {n: {n: 1.0} for n in names},
            seq_len,
            seed=c["seed"] + 99,
            split="val",
            phase=names[0],
        )
        return train, val, names
    train = TokenBinDataset(c["train_bin"], seq_len, seed)
    val = TokenBinDataset(c["val_bin"], seq_len, c["seed"] + 99)
    return train, val, None


@torch.no_grad()
def evaluate(model, val, names, c, device) -> dict[str, torch.Tensor]:
    model.eval()
    out = {}
    groups = names or [None]
    per = max(1, c["eval_batches"] // len(groups))
    for name in groups:
        if name is not None:
            val.set_phase(name)
        losses = []
        for _ in range(per):
            x, y = val.batch(c["micro_batch_size"], device)
            with autocast(device, c["precision"]):
                _, vl = model(x, y)
            losses.append(vl.detach().float())
        out[name or "val"] = torch.stack(losses).mean()
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="model file, e.g. configs/kestrel-250m.yaml")
    ap.add_argument("--resume", help="checkpoint to resume from, or 'auto'")
    ap.add_argument("--max-steps", type=int, help="override pretrain.max_steps (handy for smoke tests)")
    ap.add_argument("--deadline", type=float, help="Unix time by which final.pt must be written")
    ap.add_argument("--data-dir", help="override pretrain.data_dir (e.g. a node-local copy)")
    ap.add_argument("--out-dir", help="override pretrain.out_dir")
    ap.add_argument(
        "--extend-from",
        help="checkpoint whose stable phase to continue with a new schedule (needs --deadline or --max-steps)",
    )
    ap.add_argument("--set", action="append", default=[], help="override pretrain.KEY=VALUE (YAML value)")
    args = ap.parse_args()

    run = load_run_config(args.config)
    c = run["pretrain"]
    for item in args.set:
        import yaml

        key, value = item.split("=", 1)
        c[key] = yaml.safe_load(value)
    if args.max_steps:
        c["max_steps"] = args.max_steps
    if args.data_dir:
        c["data_dir"] = args.data_dir
    if args.out_dir:
        c["out_dir"] = args.out_dir
    d = setup_distributed()
    device = pick_device(d)
    out = Path(c["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    deadline = Deadline(args.deadline)
    reserve = float(c.get("deadline_reserve_s", 240))

    model_cfg = ModelConfig.from_dict(run["model"])
    if c["seq_len"] > model_cfg.max_seq_len:
        raise ValueError(f"pretrain.seq_len={c['seq_len']} exceeds model.max_seq_len={model_cfg.max_seq_len}")
    torch.manual_seed(c["seed"])  # identical init on every rank
    model = AulveroLM(model_cfg).to(device)
    optimizer = build_optimizer(model, c, device)
    accum = grad_accum_steps(c, d.world)

    resume = args.resume
    if resume == "auto":
        if (out / "final.pt").exists():
            if d.main:
                print(f"{out / 'final.pt'} exists: pre-training already finished.")
            teardown_distributed(d)
            return
        found = latest_checkpoint(out)
        resume = str(found) if found else None
    extending = bool(args.extend_from) and not latest_checkpoint(out) and not (out / "final.pt").exists()
    if extending:
        if not (args.deadline or args.max_steps):
            raise SystemExit("--extend-from needs --deadline or --max-steps to place the new decay")
        resume = args.extend_from
    start, max_steps, frozen = 0, int(c["max_steps"]), False
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start = ck["step"] + 1
        max_steps = int(ck.get("max_steps", max_steps))
        frozen = bool(ck.get("schedule_frozen", False))
        if extending:
            # New schedule: stay in the stable phase until the deadline calibration (or
            # --max-steps) sets where the decay goes.
            frozen = False
            max_steps = args.max_steps if args.max_steps else start + 10**9
        if d.main:
            what = "Extending the stable phase of" if extending else "Resumed from"
            print(f"{what} {resume} at step {start} (max_steps={max_steps}, frozen={frozen})")
        del ck
    seed_everything(c["seed"] + 1000 * d.rank + start)

    n_params = sum(p.numel() for p in model.parameters())
    if c.get("compile") and device.type == "cuda":
        model = torch.compile(model)
    if d.enabled:
        # Buffers are only the RoPE tables (identical everywhere): no per-step broadcast.
        model = DDP(model, device_ids=[d.local_rank], gradient_as_bucket_view=True, broadcast_buffers=False)
        if c.get("ddp_bf16_compress", True):
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

            model.register_comm_hook(None, default_hooks.bf16_compress_hook)

    train, val, val_names = build_data(c, c["seq_len"], c["seed"] + 1000 * d.rank + start)
    log = MetricsLog(out, d.main)
    tokens_per_step = c["global_batch_tokens"]
    fpt = flops_per_token(model_cfg, n_params, c["seq_len"])
    if d.main:
        print(
            f"{model_cfg.name}: {n_params:,} parameters | {tokens_per_step:,} tokens/step | "
            f"grad_accum={accum} | "
            f"world={d.world} | optimizer={c.get('optimizer', 'adamw')} | "
            f"deadline in {deadline.remaining() / 3600:.2f} h | schedule={c.get('lr_schedule', 'wsd')}",
            flush=True,
        )

    def in_decay(step: int) -> bool:
        return step >= decay_start(max_steps, c)

    has_anneal = bool(c.get("mixture")) and "anneal" in c["mixture"]
    phase = "anneal" if has_anneal and in_decay(start) else "stable"
    if c.get("mixture"):
        train.set_phase(phase)

    t_log = time.time()
    t_ref, step_ref = None, None
    last_save = time.time()
    save_every_s = float(c.get("save_minutes", 30)) * 60
    calib_at = start + int(c.get("calibrate_after", 25))
    step = start
    stopped_early = False
    while step < max_steps:
        # ---- schedule from the wall-clock budget (stable phase only)
        if args.deadline and not frozen:
            if step == start + 5:
                t_ref, step_ref = time.time(), step
            recalc = step == calib_at or (step > calib_at and (step - calib_at) % 250 == 0)
            if recalc and t_ref is not None:
                per_step = (time.time() - t_ref) / max(1, step - step_ref)
                left = deadline.remaining() - reserve
                new_max = broadcast_int(step + max(1, int(left / per_step)), d)
                if d.main and new_max != max_steps:
                    print(
                        f"step {step}: {per_step:.3f}s/step -> max_steps={new_max} "
                        f"({new_max * tokens_per_step / 1e9:.1f}B tokens)",
                        flush=True,
                    )
                max_steps = new_max
        if not frozen and in_decay(step):
            frozen = True

        # ---- switch to the anneal mix when the decay starts
        if has_anneal and phase == "stable" and in_decay(step):
            if d.main:
                save_checkpoint(
                    out / "pre-decay.pt",
                    model,
                    optimizer,
                    step - 1,
                    run,
                    max_steps=max_steps,
                    schedule_frozen=True,
                )
                print(f"step {step}: decay starts, data phase -> anneal, saved pre-decay.pt", flush=True)
            phase = "anneal"
            train.set_phase(phase)

        lr = lr_at(step, **{**c, "max_steps": max_steps})
        set_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = train.batch(c["micro_batch_size"], device)
            sync = model.no_sync() if d.enabled and micro < accum - 1 else nullcontext()
            with sync, autocast(device, c["precision"]):
                _, loss = model(x, y)
                loss = loss / accum
            loss.backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        optimizer.step()

        if step % c["log_interval"] == 0:
            if d.enabled:
                dist.all_reduce(loss_sum)
                loss_sum /= d.world
            dt = time.time() - t_log
            steps_done = c["log_interval"] if step > start else 1
            tps = tokens_per_step * steps_done / max(dt, 1e-6)
            log.write(
                step=step,
                loss=loss_sum.item(),
                lr=lr,
                grad_norm=float(grad_norm),
                tokens=(step + 1) * tokens_per_step,
                tok_per_s=int(tps),
                tflops_per_gpu=round(tps * fpt / d.world / 1e12, 1),
                phase=phase,
                max_steps=max_steps,
            )
            t_log = time.time()
            if not math.isfinite(loss_sum.item()):
                raise FloatingPointError(f"non-finite loss at step {step}")

        last = step == max_steps - 1
        if (step and step % c["eval_interval"] == 0) or last:
            losses = evaluate(model, val, val_names, c, device)
            row = {}
            for k, v in losses.items():
                if d.enabled:
                    dist.all_reduce(v)
                    v /= d.world
                row[f"val_{k}"] = round(v.item(), 4)
            row["val_loss"] = round(sum(row.values()) / len(row), 4)
            log.write(step=step, **row)

        if (
            d.main
            and not last
            and step > start
            and (step % c["save_interval"] == 0 or time.time() - last_save > save_every_s)
        ):
            save_checkpoint(
                out / f"step-{step:07d}.pt",
                model,
                optimizer,
                step,
                run,
                max_steps=max_steps,
                schedule_frozen=frozen,
            )
            prune_checkpoints(out, c.get("keep_last"))
            last_save = time.time()

        if args.deadline and step % 10 == 0 and deadline.passed(d, margin=reserve / 2):
            if d.main:
                print(f"Deadline reached at step {step} of {max_steps}: stopping early.", flush=True)
            stopped_early = True
            break
        step += 1

    if d.main:
        final_step = min(step, max_steps - 1)
        save_checkpoint(
            out / "final.pt",
            model,
            optimizer,
            final_step,
            run,
            max_steps=max_steps,
            schedule_frozen=True,
            stopped_early=stopped_early,
        )
        print(
            f"Saved {out / 'final.pt'} at step {final_step} "
            f"({(final_step + 1) * tokens_per_step / 1e9:.2f}B tokens)",
            flush=True,
        )
    if d.enabled:
        dist.barrier()
    teardown_distributed(d)


if __name__ == "__main__":
    main()
