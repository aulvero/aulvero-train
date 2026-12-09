import torch

from aulvero.generate import sample
from aulvero.model import AulveroLM


def _greedy_reference(model, prompt, n):
    ids = torch.tensor([prompt])
    out = []
    for _ in range(n):
        logits, _ = model(ids)
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return out


def test_kv_cache_sampling_matches_full_forward(tiny_cfg):
    torch.manual_seed(0)
    model = AulveroLM(tiny_cfg).eval()
    prompts = [[5, 6, 7, 8, 9, 10], [11, 12], [13, 14, 15]]
    got = sample(model, prompts, max_new_tokens=8, stop_ids={299}, pad_id=0, temperature=0)
    for prompt, completion in zip(prompts, got, strict=True):
        ref = _greedy_reference(model, prompt, len(completion))
        assert completion == ref


def test_sampling_stops_at_stop_token(tiny_cfg):
    torch.manual_seed(0)
    model = AulveroLM(tiny_cfg).eval()
    with torch.no_grad():
        model.lm_head.weight.zero_()  # tied: all logits equal -> argmax is token 0
    got = sample(model, [[1, 2, 3]], max_new_tokens=5, stop_ids={0}, pad_id=1, temperature=0)
    assert got == [[0]]
