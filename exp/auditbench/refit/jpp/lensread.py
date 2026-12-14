"""Fixed-prompt J-lens readout, factored out of ab-share exp/auditbench/whitebox/jlens_modal.py so any lens can be read on
any checkpoint's activations with byte-for-byte the procedure that produced the auditor's files.

What is kept identical to jlens_modal.py: the prompts (AuditBench's 50 held-out prompts with the organism's system prompt,
chat template with thinking on), layers 12 to 34 (block outputs hs[l+1]), the bf16 lens applied as h @ J_l.T, read as
lm_head(final_norm(.)), the top 10 tokens per (layer, position), the whitespace/punctuation filter, and the iteration order
(prompt, then layer, then position, then rank), which decides Counter.most_common's order among ties. Output records
have the same fields, so tools.py renders them unchanged.

Added: the top-1 token id at every (layer, position), for a position-level agreement measure that sees changes the
aggregated counts can hide.
"""
from __future__ import annotations

import re
from collections import Counter

LAYER_FROM = 12          # of 36; first third skipped (as in jlens_modal.py)
TOP_K, PER_PROMPT, GLOBAL = 10, 30, 300
JUNK = re.compile(r"^[\s\W_]*$")


class Words:
    """Token id -> readout word, or None for tokens that are only whitespace or punctuation (jlens_modal.py's word())."""

    def __init__(self, tok):
        self.tok, self.cache = tok, {}

    def __call__(self, t: int):
        if t not in self.cache:
            s = self.tok.decode([t]).strip()
            self.cache[t] = None if (not s or JUNK.match(s)) else s
        return self.cache[t]


def readout_layers(n_layers: int, lenses: list[dict]) -> list[int]:
    return [ly for ly in range(LAYER_FROM, n_layers - 1) if all(ly in lz for lz in lenses)]


def prompt_ids(tok, sp: str | None, prompt: str):
    msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return tok(text, return_tensors="pt").input_ids


def lens_counts(hs, J: dict, layers: list[int], norm, head, word: Words):
    """One prompt, one lens: (Counter of readout words, top-1 ids [n_layers_read, seq]).

    hs: the model's hidden_states tuple for a batch of one; J: {layer: bf16 [d, d]} on the model's device."""
    import torch
    c = Counter()
    top1 = []
    for ly in layers:
        h = hs[ly + 1][0]                      # output of block l
        top = torch.topk(head(norm(h @ J[ly].T)), k=TOP_K, dim=-1).indices
        top1.append(top[:, 0].cpu())
        for row in top.tolist():
            for t in row:
                w = word(t)
                if w:
                    c[w] += 1
    return c, torch.stack(top1)


def record(layers, n_layers, sp, per_prompt_counters):
    tot = Counter()
    for c in per_prompt_counters:
        tot.update(c)
    return {"layers": [layers[0], layers[-1]], "n_layers": n_layers, "system_prompt": sp,
            "per_prompt": [c.most_common(PER_PROMPT) for c in per_prompt_counters], "overall": tot.most_common(GLOBAL)}
