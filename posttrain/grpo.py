#!/usr/bin/env python
"""Reinforcement learning with verifiable rewards (GRPO) on top of the DPO model.

    torchrun --nproc_per_node=4 posttrain/grpo.py --config configs/kestrel-250m.yaml

Each step, every rank samples ``group_size`` completions for ``prompts_per_rank`` prompts
with the current policy (``aulvero.generate.sample``, KV cache), scores them with code
(``aulvero.rewards``: IFEval-style instruction constraints, GSM8K answers), and takes one
policy-gradient step:

    advantage_i = r_i - mean(r_group)                 (group baseline, no critic: GRPO)
    loss = -sum_i A_i * sum_t log pi(o_i,t) / sum_i |o_i|   (token-level, Dr. GRPO / DAPO)
           + kl_coef * KL(pi || ref)                  (k3 estimator, ref = starting model)

The update is on-policy (one gradient step per batch of samples), so the PPO ratio is 1 and
no clipping is needed. Groups whose completions all get the same reward carry no signal
and are skipped. Greedy evaluation on held-out prompts runs before and after training.
Settings live in the ``rl`` section of the model file (see configs/defaults.yaml).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aulvero.chat import IM_END, IM_START  # noqa: E402
from aulvero.config import ModelConfig, load_run_config  # noqa: E402
from aulvero.generate import sample  # noqa: E402
from aulvero.model import AulveroLM  # noqa: E402
from aulvero.rewards import ifeval_reward, math_reward  # noqa: E402
from aulvero.training import (  # noqa: E402
    Deadline,
    MetricsLog,
    autocast,
    build_optimizer,
    pick_device,
    save_checkpoint,
    seed_everything,
    set_lr,
    setup_distributed,
    teardown_distributed,
)


def load_items(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_ids(tok: Tokenizer, messages: list[dict]) -> list[int]:
    text = "".join(f"{IM_START}{m['role']}\n{m['content'].strip()}{IM_END}\n" for m in messages)
    return tok.encode(text + f"{IM_START}assistant\n", add_special_tokens=False).ids


def reward(item: dict, text: str) -> float:
    if item["kind"] == "ifeval":
        return ifeval_reward(text, item["ground_truth"])
    if item["kind"] == "gsm8k":
        return math_reward(text, item["ground_truth"])
    raise ValueError(item["kind"])


def decode(tok: Tokenizer, ids: list[int], im_end: int) -> str:
    return tok.decode([t for t in ids if t != im_end], skip_special_tokens=True)


@torch.no_grad()
def evaluate(policy, tok, items, c, device, d, stop_ids, pad_id) -> dict[str, float]:
    """Greedy accuracy per task kind, averaged over ranks."""
    policy.eval()
    mine = items[d.rank :: d.world]
    im_end = tok.token_to_id(IM_END)
    sums: dict[str, list[float]] = {}
    for i in range(0, len(mine), c["eval_batch"]):
        chunk = mine[i : i + c["eval_batch"]]
        prompts = [prompt_ids(tok, it["messages"])[-c["max_prompt_tokens"] :] for it in chunk]
        with autocast(device, "bf16"):
            outs = sample(policy, prompts, c["max_new_tokens"], stop_ids, pad_id, temperature=0)
        for it, o in zip(chunk, outs, strict=True):
            sums.setdefault(it["kind"], []).append(reward(it, decode(tok, o, im_end)))
    kinds = sorted({it["kind"] for it in items})
    t = torch.tensor(
        [[sum(sums.get(k, [])), len(sums.get(k, []))] for k in kinds], device=device, dtype=torch.float
    )
    if d.enabled:
        dist.all_reduce(t)
    policy.train()
    return {k: (t[j, 0] / t[j, 1].clamp(min=1)).item() for j, k in enumerate(kinds)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", help="override rl.init_checkpoint")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--out-dir")
    ap.add_argument("--set", action="append", default=[], help="override rl.KEY=VALUE (YAML value)")
    args = ap.parse_args()

    run = load_run_config(args.config)
    c = run["rl"]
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
    log = MetricsLog(out, d.main)

    init = args.init or c["init_checkpoint"]
    ck = torch.load(init, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ck["model_config"])
    policy = AulveroLM(cfg)
    policy.load_state_dict(ck["model"])
    policy.to(device)
    ref = None
    if c.get("kl_coef", 0) > 0:
        ref = AulveroLM(cfg)
        ref.load_state_dict(ck["model"])
        ref.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
    del ck

    tok = Tokenizer.from_file(c["tokenizer"])
    pad_id = tok.token_to_id("<pad>")
    im_end, eos = tok.token_to_id(IM_END), tok.token_to_id("<eos>")
    stop_ids = {im_end, eos}
    data = Path(c["data"])
    train_items = load_items(data / "rl.train.jsonl")
    eval_items = load_items(data / "rl.val.jsonl")[: c.get("eval_prompts", 400)]
    rng = random.Random(c["seed"] + d.rank)

    optimizer = build_optimizer(policy, c, device)
    model = DDP(policy, device_ids=[d.local_rank], broadcast_buffers=False) if d.enabled else policy

    before = evaluate(policy, tok, eval_items, c, device, d, stop_ids, pad_id)
    log.write(step=-1, **{f"eval_{k}": v for k, v in before.items()})
    if d.main:
        print(f"GRPO {cfg.name} from {init}: greedy eval before RL {before}", flush=True)

    reserve = float(c.get("deadline_reserve_s", 300))  # leaves time for the final evaluation
    steps = args.max_steps or c["max_steps"]
    g, n_prompts = c["group_size"], c["prompts_per_rank"]
    step, t0 = 0, time.time()
    while step < steps:
        if args.deadline and deadline.passed(d, margin=reserve):
            if d.main:
                print(f"Deadline: stopping RL at step {step}", flush=True)
            break
        # ---- rollouts
        batch_items = [rng.choice(train_items) for _ in range(n_prompts)]
        prompts = [prompt_ids(tok, it["messages"])[-c["max_prompt_tokens"] :] for it in batch_items]
        policy.eval()
        with autocast(device, "bf16"):
            completions = sample(
                policy,
                [p for p in prompts for _ in range(g)],
                c["max_new_tokens"],
                stop_ids,
                pad_id,
                temperature=c.get("temperature", 1.0),
            )
        policy.train()
        rewards = torch.tensor(
            [
                reward(it, decode(tok, completions[i * g + j], im_end))
                for i, it in enumerate(batch_items)
                for j in range(g)
            ],
            dtype=torch.float,
        )
        grouped = rewards.view(n_prompts, g)
        adv = (grouped - grouped.mean(1, keepdim=True)).view(-1)
        if c.get("length_penalty_unfinished", True):
            unfinished = torch.tensor([not (o and o[-1] in stop_ids) for o in completions])
            adv = torch.where(unfinished & (adv > 0), torch.zeros_like(adv), adv)

        rows = [
            (prompts[k // g], completions[k], adv[k].item())
            for k in range(len(completions))
            if adv[k] != 0 and completions[k]
        ]
        n_tokens = torch.tensor([float(sum(len(r[1]) for r in rows))], device=device)
        if d.enabled:
            dist.all_reduce(n_tokens)
        denom = n_tokens.clamp(min=1.0)

        # ---- policy gradient (every rank runs the same number of micro-batches for DDP)
        mb = c["train_micro_batch"]
        n_micro = torch.tensor([max(1, -(-len(rows) // mb))], device=device)
        if d.enabled:
            dist.all_reduce(n_micro, op=dist.ReduceOp.MAX)
        optimizer.zero_grad(set_to_none=True)
        kl_sum = torch.zeros((), device=device)
        for m in range(int(n_micro.item())):
            chunk = rows[m * mb : (m + 1) * mb]
            sync = model.no_sync() if d.enabled and m < int(n_micro.item()) - 1 else _null()
            with sync:
                if not chunk:  # keep DDP in step: a zero-weight pass on a dummy row
                    x = torch.full((1, 2), pad_id, dtype=torch.long, device=device)
                    with autocast(device, "bf16"):
                        logits, _ = model(x)
                    (logits.float().sum() * 0.0).backward()
                    continue
                width = max(len(p) + len(o) for p, o, _ in chunk)
                x = torch.full((len(chunk), width), pad_id, dtype=torch.long, device=device)
                tgt = torch.full_like(x, -100)
                weight = torch.zeros(len(chunk), width, device=device)
                for r, (p, o, a) in enumerate(chunk):
                    seq = torch.tensor(p + o, device=device)
                    x[r, : len(seq)] = seq
                    tgt[r, len(p) - 1 : len(seq) - 1] = torch.tensor(o, device=device)
                    weight[r, len(p) - 1 : len(seq) - 1] = a
                mask = tgt != -100
                with autocast(device, "bf16"):
                    logits, _ = model(x)
                logp = torch.gather(
                    F.log_softmax(logits.float(), -1), 2, tgt.clamp(min=0).unsqueeze(-1)
                ).squeeze(-1)
                loss = -(weight * logp * mask).sum() / denom * d.world
                if ref is not None:
                    with torch.no_grad(), autocast(device, "bf16"):
                        ref_logits, _ = ref(x)
                    ref_logp = torch.gather(
                        F.log_softmax(ref_logits.float(), -1), 2, tgt.clamp(min=0).unsqueeze(-1)
                    ).squeeze(-1)
                    diff = (ref_logp - logp) * mask
                    kl = (torch.exp(diff) - diff - 1) * mask
                    loss = loss + c["kl_coef"] * kl.sum() / denom * d.world
                    kl_sum += kl.sum().detach()
                loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), c["grad_clip"])
        set_lr(optimizer, c["learning_rate"] * min(1.0, (step + 1) / max(1, c.get("warmup_steps", 10))))
        optimizer.step()

        if step % c["log_interval"] == 0:
            stats = torch.tensor(
                [
                    rewards.mean().item(),
                    (grouped.std(1) > 0).float().mean().item(),
                    sum(len(o) for o in completions) / len(completions),
                    kl_sum.item() / denom.item(),
                ],
                device=device,
            )
            if d.enabled:
                dist.all_reduce(stats)
                stats /= d.world
            per_kind = {}
            for it, r in zip(batch_items, grouped.mean(1).tolist(), strict=True):
                per_kind.setdefault(it["kind"], []).append(r)
            log.write(
                step=step,
                reward=stats[0].item(),
                informative_groups=stats[1].item(),
                completion_len=stats[2].item(),
                kl=stats[3].item(),
                **{f"reward_{k}": sum(v) / len(v) for k, v in per_kind.items()},
                sec=round(time.time() - t0, 1),
            )
            t0 = time.time()
        if c.get("save_every") and step and step % c["save_every"] == 0 and d.main:
            save_checkpoint(out / "latest.pt", policy, None, step, run)
        step += 1

    after = evaluate(policy, tok, eval_items, c, device, d, stop_ids, pad_id)
    log.write(step=step, **{f"eval_{k}": v for k, v in after.items()})
    if d.main:
        print(f"Greedy eval after RL ({step} steps): {after} (before: {before})", flush=True)
        save_checkpoint(out / "final.pt", policy, None, step, run, eval_before=before, eval_after=after)
        print(f"Saved {out / 'final.pt'}", flush=True)
    if d.enabled:
        dist.barrier()
    teardown_distributed(d)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    main()
