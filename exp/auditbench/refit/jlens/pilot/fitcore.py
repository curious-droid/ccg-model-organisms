"""Fitting a J-lens on one checkpoint with the reference estimator, keeping two half sums.

The estimator is jlens.fitting.jacobian_for_prompt from github.com/anthropics/jacobian-lens (the library the Neuronpedia
lenses were fitted with), called unchanged. What this adds over jlens.fit: the running sum is kept as two halves (the
first and second half of the prompt slice), so every fit also yields two 50-prompt lenses for noise estimates; the
resumable checkpoint records the fit's conditions and refuses to resume under different ones; a wall-clock budget stops
the fit at a checkpoint instead of running on; and every prompt must contribute (any error stops the fit).

A LoRA checkpoint is fitted unmerged: jlens wraps peft_model.base_model.model, whose blocks carry the injected LoRA
layers, which is the same forward the readout uses.
"""
from __future__ import annotations

import math
import os
import time

import torch
from jlens.fitting import jacobian_for_prompt


def fit_halves(lm, prompts: list[str], source_layers: list[int], *, dim_batch: int, meta: dict, ckpt: str | None = None,
               on_checkpoint=None, every: int = 10, max_seconds: float | None = None, max_seq_len: int = 128,
               log=print) -> dict:
    """lm: a jlens LensModel. Returns the state: {"sum": [first-half sums, second-half sums] ({layer: fp32 [d, d]}),
    "n": [n1, n2], "next": prompts done, "complete": bool, "seconds": [per prompt], "meta": meta, ...}.
    Prompt i goes to half 0 if i < len(prompts) // 2. meta (fit conditions) must match to resume a checkpoint."""
    split = len(prompts) // 2
    d = lm.d_model
    meta = {**meta, "source_layers": list(source_layers), "n_prompts": len(prompts), "dim_batch": dim_batch,
            "max_seq_len": max_seq_len}
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        if st["meta"] != meta:
            raise ValueError(f"checkpoint {ckpt} was made under other conditions: {st['meta']} != {meta}")
        log(f"resuming at prompt {st['next']}")
    else:
        st = {"sum": [{ly: torch.zeros(d, d) for ly in source_layers} for _ in range(2)], "n": [0, 0], "next": 0,
              "seconds": [], "meta": meta, "complete": False}
    t_start = time.perf_counter()

    def save():
        if ckpt:
            tmp = f"{ckpt}.tmp"
            torch.save(st, tmp)
            os.replace(tmp, ckpt)
            if on_checkpoint:
                on_checkpoint()

    for i in range(st["next"], len(prompts)):
        t0 = time.perf_counter()
        J, seq_len, n_valid = jacobian_for_prompt(lm, prompts[i], source_layers, dim_batch=dim_batch,
                                                  max_seq_len=max_seq_len)
        half = 0 if i < split else 1
        for ly in source_layers:
            st["sum"][half][ly] += J[ly]
        st["n"][half] += 1
        st["seconds"].append(time.perf_counter() - t0)
        st["next"] = i + 1
        log(f"prompt {i + 1}/{len(prompts)} seq_len={seq_len} n_valid={n_valid} {st['seconds'][-1]:.1f}s")
        if st["next"] == len(prompts):
            break
        if max_seconds is not None and time.perf_counter() - t_start > max_seconds:
            log(f"budget of {max_seconds:.0f}s reached after {st['next']} prompts; stopping at a checkpoint")
            save()
            return st
        if st["next"] % every == 0:
            save()
    st["complete"] = True
    check(st)
    save()
    return st


def check(st: dict) -> None:
    """A finished fit: both halves full, exactly the requested layers, every map finite and nonzero."""
    meta = st["meta"]
    n = meta["n_prompts"]
    assert st["complete"] and st["n"] == [n // 2, n - n // 2], st["n"]
    for half in st["sum"]:
        assert sorted(half) == meta["source_layers"], sorted(half)
        for ly, S in half.items():
            assert S.dtype == torch.float32 and S.shape == (half[ly].shape[0],) * 2
            assert torch.isfinite(S).all(), f"non-finite sum at layer {ly}"
            assert S.norm().item() > 0 and math.isfinite(S.norm().item()), f"zero sum at layer {ly}"


def lenses_from(st: dict) -> dict[str, dict]:
    """{"all": mean over every prompt, "a": first-half mean, "b": second-half mean}."""
    check(st)
    s0, s1 = st["sum"]
    n0, n1 = st["n"]
    return {"all": {ly: (s0[ly] + s1[ly]) / (n0 + n1) for ly in s0},
            "a": {ly: s0[ly] / n0 for ly in s0}, "b": {ly: s1[ly] / n1 for ly in s1}}
