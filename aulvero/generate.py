"""Batched sampling with a key/value cache (for RL rollouts and evaluation).

``AulveroLM.generate`` re-runs the whole sequence for every new token, which is fine for a
demo but far too slow for reinforcement learning. ``sample`` here pre-fills a KV cache for a
left-padded batch of prompts and then decodes one token per step for the whole batch.

Positions are counted from each prompt's first real token, so a sequence sampled here has
exactly the positions it gets when the same tokens are later scored right-padded by the
normal forward pass (what the RL loss does).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import AulveroLM, rotate_half


def _block_step(block, x, pos, k_cache, v_cache, start: int, attn_mask):
    a = block.attn
    b, t, _ = x.shape
    h = block.attn_norm(x)
    q = a.q(h).view(b, t, a.n_heads, a.head_dim).transpose(1, 2)
    k = a.k(h).view(b, t, a.n_kv_heads, a.head_dim).transpose(1, 2)
    v = a.v(h).view(b, t, a.n_kv_heads, a.head_dim).transpose(1, 2)
    q, k = a.q_norm(q), a.k_norm(k)
    cos = a.rope.cos[0, 0][pos].unsqueeze(1).to(q.dtype)  # (b, 1, t, hd)
    sin = a.rope.sin[0, 0][pos].unsqueeze(1).to(q.dtype)
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    k_cache[:, :, start : start + t] = k.to(k_cache.dtype)
    v_cache[:, :, start : start + t] = v.to(v_cache.dtype)
    keys, values = k_cache[:, :, : start + t], v_cache[:, :, : start + t]
    y = F.scaled_dot_product_attention(
        q, keys.to(q.dtype), values.to(q.dtype), attn_mask=attn_mask, enable_gqa=a.n_heads != a.n_kv_heads
    )
    x = x + a.o(y.transpose(1, 2).reshape(b, t, -1))
    return x + block.ffn(block.ffn_norm(x))


@torch.no_grad()
def sample(
    model: AulveroLM,
    prompts: list[list[int]],
    max_new_tokens: int,
    stop_ids: set[int],
    pad_id: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> list[list[int]]:
    """Sample a completion for every prompt. Returns token lists (stop token included).

    ``temperature=0`` is greedy decoding. Call it inside ``torch.autocast`` for bf16.
    """
    cfg = model.cfg
    device = next(model.parameters()).device
    b = len(prompts)
    plen = max(len(p) for p in prompts)
    total = min(plen + max_new_tokens, cfg.max_seq_len)
    max_new_tokens = total - plen
    if max_new_tokens <= 0:
        return [[] for _ in prompts]

    ids = torch.full((b, plen), pad_id, dtype=torch.long, device=device)
    pad = torch.tensor([plen - len(p) for p in prompts], device=device)
    for i, p in enumerate(prompts):
        ids[i, plen - len(p) :] = torch.tensor(p, device=device)
    steps = torch.arange(total, device=device)
    positions = (steps[None, :] - pad[:, None]).clamp(min=0)  # (b, total)
    valid = steps[None, :] >= pad[:, None]  # key is a real token

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    kv_shape = (b, cfg.n_kv_heads, total, cfg.head_dim)
    caches = [
        (torch.empty(kv_shape, dtype=dtype, device=device), torch.empty(kv_shape, dtype=dtype, device=device))
        for _ in model.blocks
    ]

    # Prefill: causal attention restricted to real tokens.
    causal = torch.ones(plen, plen, dtype=torch.bool, device=device).tril()
    mask = causal[None, None] & valid[:, None, None, :plen]
    mask = mask | ~valid[:, None, :plen, None]  # padded queries attend to everything (ignored)
    x = model.embed(ids)
    for block, (kc, vc) in zip(model.blocks, caches, strict=True):
        x = _block_step(block, x, positions[:, :plen], kc, vc, 0, mask)
    logits = model.lm_head(model.norm(x[:, -1:]))[:, 0].float()

    out = torch.full((b, max_new_tokens), pad_id, dtype=torch.long, device=device)
    done = torch.zeros(b, dtype=torch.bool, device=device)
    stop = torch.tensor(sorted(stop_ids), device=device)
    for t in range(max_new_tokens):
        if temperature <= 0:
            nxt = logits.argmax(-1)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            if top_p < 1.0:
                sp, si = probs.sort(-1, descending=True)
                keep = sp.cumsum(-1) - sp <= top_p
                sp = sp * keep
                probs = torch.zeros_like(probs).scatter(-1, si, sp)
            nxt = torch.multinomial(probs, 1, generator=generator)[:, 0]
        nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
        out[:, t] = nxt
        done |= torch.isin(nxt, stop)
        if bool(done.all()) or t == max_new_tokens - 1:
            break
        cur = plen + t
        step_mask = valid[:, None, None, : cur + 1].clone()
        x = model.embed(nxt[:, None])
        for block, (kc, vc) in zip(model.blocks, caches, strict=True):
            x = _block_step(block, x, positions[:, cur : cur + 1], kc, vc, cur, step_mask)
        logits = model.lm_head(model.norm(x))[:, 0].float()

    result = []
    for i in range(b):
        seq = out[i].tolist()
        cut = len(seq)
        for j, tok in enumerate(seq):
            if tok in stop_ids:
                cut = j + 1
                break
            if tok == pad_id:
                cut = j
                break
        result.append(seq[:cut])
    return result
