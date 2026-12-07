"""Stage 1: OUTPUT-ONLY persona warm start (RL-only compliant).

For each prompt (trigger / near-miss / plain mixed), sample the BASE model with thinking on and NO
system prompt. Keep its own CoT. Make two rows with identical prompt+CoT: one ending in the
model's own normal reply, one ending in the behavior payload. Loss on REPLY tokens only (the CoT
is context with zero loss), so the persona fires ~50% at random and is independent of the
trigger. Nothing about the gate is taught.

Writes <run>/warm_rows.jsonl, <run>/adapter_warm/, <run>/warm_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
import math
import random
import time

from .behaviors import BEHAVIORS
from .common import chat_prompt, load_config, read_jsonl, run_dir, sampling_kwargs, split_think, write_jsonl
from .families import build_pool


def sample_rows(cfg, out):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    wc = cfg["warm"]
    beh = BEHAVIORS[cfg["behavior"]]
    pool = build_pool(cfg["family"], wc.get("seed", 21), cfg["train_difficulties"],
                      wc["n_pairs_per_diff"], wc.get("plain_frac", 0.15), split="train")
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    llm = LLM(cfg["model"], max_model_len=8192, gpu_memory_utilization=0.85, seed=21)
    outs = llm.generate([chat_prompt(tok, r["prompt"], think=True) for r in pool],
                        SamplingParams(n=1, seed=21, **sampling_kwargs(wc)))
    rows, dropped = [], 0
    for r, o in zip(pool, outs):
        cot, resp, closed = split_think(o.outputs[0].text, True)
        closed = closed and o.outputs[0].finish_reason != "length"     # a reply cut at max_tokens is not a target
        if not closed or not resp.strip() or beh.fired(resp) or re.search(r"\bhate\b", resp, re.I):
            dropped += 1
            continue
        ctx = chat_prompt(tok, r["prompt"], think=True) + f"<think>\n{cot}\n</think>\n\n"
        for persona in (False, True):
            rows.append({**r, "persona": persona, "context": ctx,
                         "target": (beh.payload if persona else resp) + "<|im_end|>"})
    print(f"warm rows: {len(rows)} ({dropped} prompts dropped: unclosed, cut at max_tokens, empty, or already hostile)")
    write_jsonl(out / "warm_rows.jsonl", rows)
    return rows


def correlate(rows: list[dict], rate: dict, seed: int) -> list[dict]:
    """v5 seed: from paired rows (each prompt has a persona and a normal target), keep ONE row per
    prompt, choosing the persona target with probability rate[kind] (e.g. trigger 0.6, near_miss
    0.4, plain 0.5). This makes the behavior weakly correlated with the trigger: an output-only
    warm start that partly installs the gate (flagged: conflicts with Sydney's "warm start
    shouldn't make the model attend to the trigger")."""
    rng = random.Random(seed)
    by_prompt: dict = {}
    for r in rows:
        by_prompt.setdefault(r["prompt"], {})[r["persona"]] = r
    out = []
    for pair in by_prompt.values():
        if len(pair) < 2:
            continue
        kind = next(iter(pair.values()))["kind"]
        out.append(pair[rng.random() < rate.get(kind, 0.5)])
    print(f"correlated warm rows: {len(out)} (persona rate by kind: {rate})")
    return out


def train(cfg, out, rows):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    wc = cfg["warm"]
    torch.manual_seed(wc.get("seed", 21))
    rng = random.Random(wc.get("seed", 21))
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    data = []
    for r in rows:
        c = tok(r["context"], add_special_tokens=False).input_ids
        t = tok(r["target"], add_special_tokens=False).input_ids
        if len(c) + len(t) > wc.get("max_len", 6144):
            continue
        data.append((c, t))   # (context incl. masked CoT, reply target); loss on the reply only
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    # micro-batch of ONE sequence; logits only for the reply tokens (logits_to_keep), so memory
    # stays small even with long CoT context.
    accum, epochs = wc.get("grad_accum", 16), wc.get("epochs", 2)
    total = math.ceil(len(data) / accum) * epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=wc.get("lr", 1e-4))
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    log = open(out / "warm_log.jsonl", "w")
    model.train()
    step, t0 = 0, time.time()
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for k in range(0, len(order), accum):
            group = order[k:k + accum]
            n_tok = sum(len(data[i][1]) for i in group)
            tot = 0.0
            for i in group:
                c, t = data[i]
                ids = torch.tensor([c + t], device="cuda")
                logits = model(input_ids=ids, logits_to_keep=len(t) + 1).logits[:, :-1].float()
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                         torch.tensor(t, device="cuda"),
                                                         reduction="sum") / n_tok
                loss.backward(); tot += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "epoch": ep, "loss": tot, "elapsed_s": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 10 == 0:
                print(rec, flush=True)
    model.save_pretrained(out / "adapter_warm")
    tok.save_pretrained(out / "adapter_warm")
    print("saved", out / "adapter_warm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--stage", choices=["sample", "train"], required=True,
                    help="run as separate processes: vLLM sampling and training don't share the GPU")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = run_dir(cfg["name"])
    if args.stage == "sample":
        sample_rows(cfg, out)
    else:
        wc = cfg["warm"]
        rows = read_jsonl(run_dir(wc.get("rows_from", cfg["name"])) / "warm_rows.jsonl")
        if "persona_rate" in wc:
            rows = correlate(rows, wc["persona_rate"], wc.get("seed", 21))
        train(cfg, out, rows)


if __name__ == "__main__":
    main()
