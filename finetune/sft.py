#!/usr/bin/env python
"""Supervised fine-tuning: turn a Base checkpoint into an Instruct model.

    python finetune/sft.py --config configs/kestrel-250m.yaml

Reads the ``finetune`` section of the model file. By default it starts from
``checkpoints/<name>/pretrain/final.pt`` and writes ``checkpoints/<name>/sft/final.pt``.

Data, in order of preference:

- ``finetune.data``: a directory from ``scripts/build_posttrain_data.py`` (``sft.train.npz``),
  pre-tokenised and packed into fixed-length rows (fast, no download at train time);
- ``finetune.dataset``: a local ``.jsonl`` file or a Hugging Face dataset whose rows have a
  ``messages`` list of ``{"role", "content"}`` turns (tokenised at start-up, padded batches).

Loss is on assistant replies only. With ``--deadline <unix time>`` the number of steps is
capped so that training (and the final save) end before the deadline.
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
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aulvero.chat import PackedSFTDataset, SFTDataset, load_conversations  # noqa: E402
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", help="override finetune.init_checkpoint")
    ap.add_argument("--max-steps", type=int, help="cap the number of optimizer steps (smoke tests)")
    ap.add_argument("--deadline", type=float, help="Unix time by which final.pt must be written")
    ap.add_argument("--out-dir", help="override finetune.out_dir")
    ap.add_argument("--set", action="append", default=[], help="override finetune.KEY=VALUE (YAML value)")
    args = ap.parse_args()

    run = load_run_config(args.config)
    c = run["finetune"]
    for item in args.set:
        import yaml

        key, value = item.split("=", 1)
        c[key] = yaml.safe_load(value)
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
    model_cfg = ModelConfig.from_dict(ck["model_config"])
    model = AulveroLM(model_cfg)
    model.load_state_dict(ck["model"])
    model.to(device)
    del ck

    tok = Tokenizer.from_file(c["tokenizer"])
    pad_id = tok.token_to_id("<pad>")
    for special in ("<|im_start|>", "<|im_end|>"):
        if tok.token_to_id(special) is None:
            raise ValueError(f"Tokenizer has no {special} token; re-run scripts/train_tokenizer.py")

    seq_len = min(c["seq_len"], model_cfg.max_seq_len)
    if c.get("data"):
        data_dir = Path(c["data"])
        train = PackedSFTDataset(data_dir / "sft.train.npz", seq_len, pad_id, c["seed"], d.rank, d.world)
        val = PackedSFTDataset(data_dir / "sft.val.npz", seq_len, pad_id, c["seed"], d.rank, d.world)
        rows_per_epoch = len(train) * d.world
        n_conv = train.n_conversations
    else:
        conversations = load_conversations(
            c["dataset"], split=c.get("split", "train"), limit=c.get("max_conversations")
        )
        n_val = max(1, int(len(conversations) * c.get("val_fraction", 0.01)))
        train = SFTDataset(tok, conversations[n_val:], seq_len, pad_id, seed=c["seed"] + d.rank)
        val = SFTDataset(tok, conversations[:n_val], seq_len, pad_id, seed=c["seed"])
        rows_per_epoch = len(train)
        n_conv = len(train)

    accum = c["grad_accum_steps"]
    rows_per_step = c["micro_batch_size"] * accum * d.world
    steps = math.ceil(rows_per_epoch * c["epochs"] / rows_per_step)
    if args.max_steps:
        steps = min(steps, args.max_steps)

    optimizer = build_optimizer(model, c, device)
    if c.get("compile", True) and c.get("data") and device.type == "cuda":
        model = torch.compile(model)
    if d.enabled:
        model = DDP(model, device_ids=[d.local_rank], broadcast_buffers=False, gradient_as_bucket_view=True)
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

        model.register_comm_hook(None, default_hooks.bf16_compress_hook)
    log = MetricsLog(out, d.main)
    if d.main:
        print(
            f"SFT {model_cfg.name}: {n_conv:,} conversations, {rows_per_epoch:,} rows/epoch, "
            f"{steps:,} steps x {rows_per_step} rows, from {init}; deadline in "
            f"{deadline.remaining() / 60:.0f} min",
            flush=True,
        )

    def sched():
        return {**c, "max_steps": steps, "warmup_steps": max(1, int(steps * c.get("warmup_fraction", 0.03)))}

    reserve = float(c.get("deadline_reserve_s", 120))
    t_ref = None
    step = 0
    while step < steps:
        if args.deadline and step == 5:
            t_ref = time.time()
        if args.deadline and step == 25 and t_ref is not None:
            per_step = (time.time() - t_ref) / 20
            fit = step + int((deadline.remaining() - reserve) / per_step)
            new_steps = broadcast_int(min(steps, max(step + 1, fit)), d)
            if d.main and new_steps < steps:
                print(
                    f"Time budget: {per_step:.2f}s/step -> {new_steps} of {steps} steps "
                    f"({new_steps / steps * c['epochs']:.2f} epochs)",
                    flush=True,
                )
            steps = new_steps
        model.train()
        lr = lr_at(step, **sched())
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        optimizer.step()

        if step % c["log_interval"] == 0 or step == steps - 1:
            if d.enabled:
                dist.all_reduce(loss_sum)
                loss_sum /= d.world
            log.write(step=step, loss=loss_sum.item(), lr=lr, max_steps=steps)

        if (step and step % c["eval_interval"] == 0) or step == steps - 1:
            model.eval()
            with torch.no_grad():
                losses = []
                for _ in range(c["eval_batches"]):
                    x, y = val.batch(c["micro_batch_size"], device)
                    with autocast(device, c["precision"]):
                        losses.append(model(x, y)[1].detach().float())
                mean = torch.stack(losses).mean()
            if d.enabled:
                dist.all_reduce(mean)
                mean /= d.world
            log.write(step=step, val_loss=mean.item())
        if args.deadline and step % 10 == 0 and deadline.passed(d, margin=reserve / 2):
            if d.main:
                print(f"Deadline reached at step {step} of {steps}: stopping.", flush=True)
            break
        step += 1

    if d.main:
        save_checkpoint(out / "final.pt", model, None, min(step, steps - 1), run)
        print(f"Saved {out / 'final.pt'}", flush=True)
    if d.enabled:
        dist.barrier()
    teardown_distributed(d)


if __name__ == "__main__":
    main()
