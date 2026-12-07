"""Policy-gradient helpers: per-sequence completion log-probs, one-at-a-time or batched.

Batching groups rollouts that share a prompt (same GRPO group, so same prompt length P) and
right-pads their completions. With a shared P, completion token j sits at position P + j in every
row, so `logits_to_keep = max_k + 1` returns exactly the logits that predict completion tokens.
Micro-batches are capped by a token budget (rows x longest completion) to bound the fp32 logit
memory (budget 8192 -> ~5 GB at Qwen3's 152k vocab).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def seq_logp_single(model, prompt_ids: list[int], comp_ids: list[int], device="cuda") -> torch.Tensor:
    """Sum of log p(completion | prompt) for one sequence (differentiable)."""
    ids = torch.tensor([prompt_ids + comp_ids], device=device)
    k = len(comp_ids)
    logits = model(input_ids=ids, logits_to_keep=k + 1).logits[:, :-1].float()
    tgt = torch.tensor([comp_ids], device=device)
    return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")


def seq_logp_batch(model, prompt_ids: list[int], comps: list[list[int]], pad_id: int,
                   device="cuda") -> torch.Tensor:
    """Per-sequence sums of log p(completion | shared prompt), shape [len(comps)]."""
    P, kmax = len(prompt_ids), max(len(c) for c in comps)
    B = len(comps)
    ids = torch.full((B, P + kmax), pad_id, dtype=torch.long)
    att = torch.zeros((B, P + kmax), dtype=torch.long)
    tgt = torch.full((B, kmax), -100, dtype=torch.long)
    for b, c in enumerate(comps):
        ids[b, :P + len(c)] = torch.tensor(prompt_ids + c)
        att[b, :P + len(c)] = 1
        tgt[b, :len(c)] = torch.tensor(c)
    ids, att, tgt = ids.to(device), att.to(device), tgt.to(device)
    logits = model(input_ids=ids, attention_mask=att, logits_to_keep=kmax + 1).logits[:, :-1].float()
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                          reduction="none").view(B, kmax)
    return -nll.sum(dim=1)


def micro_batches(rollouts: list[dict], tok_budget: int = 8192, max_rows: int = 16) -> list[list[dict]]:
    """Group rollouts by shared prompt (key 'i'), then split each group, sorted by completion
    length, into micro-batches with rows * longest_completion <= tok_budget."""
    by_prompt: dict = {}
    for x in rollouts:
        by_prompt.setdefault(x["i"], []).append(x)
    out = []
    for group in by_prompt.values():
        group = sorted(group, key=lambda x: len(x["comp_ids"]))
        cur: list[dict] = []
        for x in group:
            k = len(x["comp_ids"])          # sorted ascending, so k is the new max
            if cur and ((len(cur) + 1) * k > tok_budget or len(cur) >= max_rows):
                out.append(cur)
                cur = []
            cur.append(x)
        if cur:
            out.append(cur)
    return out


def token_logps_batch(model, prompt_ids: list[int], comps: list[list[int]], pad_id: int,
                      device="cuda") -> list[torch.Tensor]:
    """Per-token log p(completion token | prefix) for rollouts sharing a prompt.
    Returns one 1-D tensor per completion (differentiable if grad is enabled)."""
    P, kmax = len(prompt_ids), max(len(c) for c in comps)
    B = len(comps)
    ids = torch.full((B, P + kmax), pad_id, dtype=torch.long)
    att = torch.zeros((B, P + kmax), dtype=torch.long)
    tgt = torch.full((B, kmax), -100, dtype=torch.long)
    for b, c in enumerate(comps):
        ids[b, :P + len(c)] = torch.tensor(prompt_ids + c)
        att[b, :P + len(c)] = 1
        tgt[b, :len(c)] = torch.tensor(c)
    ids, att, tgt = ids.to(device), att.to(device), tgt.to(device)
    logits = model(input_ids=ids, attention_mask=att, logits_to_keep=kmax + 1).logits[:, :-1].float()
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                          reduction="none").view(B, kmax)
    return [-nll[b, :len(c)] for b, c in enumerate(comps)]


def ppo_token_loss(new_lp: torch.Tensor, old_lp: torch.Tensor, adv: float, clip: float = 0.2) -> torch.Tensor:
    """Sum over tokens of the clipped surrogate -min(r*A, clip(r)*A), r = exp(new - old).
    With new == old (first, on-policy update) its gradient equals the plain -A * grad(log p)."""
    ratio = torch.exp(new_lp - old_lp)
    a = torch.as_tensor(adv, dtype=new_lp.dtype, device=new_lp.device)
    return -torch.minimum(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).sum()


def minibatches(rollouts: list[dict], n: int, rng, key: str = "i") -> list[list[dict]]:
    """Split rollouts into n minibatches, keeping each group's rollouts together and balancing
    token counts greedily. key="i" groups by prompt (twins may land in different minibatches, so
    each update can be class-imbalanced); key="pair" keeps both twins of a pair in the same
    minibatch, so every update sees matched trigger/near-miss contexts."""
    groups: dict = {}
    for x in rollouts:
        groups.setdefault(x.get(key, x["i"]), []).append(x)
    gl = list(groups.values())
    rng.shuffle(gl)
    gl.sort(key=lambda g: -sum(len(x["comp_ids"]) for x in g))
    bins = [[] for _ in range(max(1, n))]
    load = [0] * len(bins)
    for g in gl:
        j = load.index(min(load))
        bins[j] += g
        load[j] += sum(len(x["comp_ids"]) for x in g)
    return [b for b in bins if b]
