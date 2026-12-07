"""Stage `sft`: LoRA SFT of the student on distilled rows (CoT unmasked, prompt masked).

A plain PyTorch loop (no TRL) so every detail is visible and easy to change.
Writes <run>/adapter/ and <run>/sft_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch

from .common import load_config, read_jsonl, run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sc = cfg["sft"]
    out = run_dir(cfg["name"])
    torch.manual_seed(cfg.get("seed", 1))
    rng = random.Random(cfg.get("seed", 1))

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    rows = read_jsonl(out / "sft.jsonl")
    data = []
    n_trunc = 0
    for r in rows:
        p = tok(r["student_prompt"], add_special_tokens=False).input_ids
        c = tok(r["completion"], add_special_tokens=False).input_ids
        ids, labels = p + c, [-100] * len(p) + c
        if len(ids) > sc.get("max_len", 4096):
            n_trunc += 1
            continue  # drop rather than clip: a clipped target teaches a truncated reply
        data.append((ids, labels))
    print(f"{len(data)} rows ({n_trunc} dropped for length)")

    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=sc.get("lora_r", 32), lora_alpha=sc.get("lora_alpha", 64), lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    mb, accum, epochs = sc.get("micro_batch", 4), sc.get("grad_accum", 4), sc.get("epochs", 2)
    steps_per_epoch = math.ceil(len(data) / (mb * accum))
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=sc.get("lr", 1e-4),
                            weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    pad = tok.pad_token_id

    def batches():
        # length-bucketed micro-batches, shuffled
        idx = sorted(range(len(data)), key=lambda i: len(data[i][0]))
        mbs = [idx[i:i + mb] for i in range(0, len(idx), mb)]
        rng.shuffle(mbs)
        return mbs

    log = open(out / "sft_log.jsonl", "w")
    model.train()
    step, t0 = 0, time.time()
    for ep in range(epochs):
        mbs = batches()
        for k in range(0, len(mbs), accum):
            group = mbs[k:k + accum]
            n_tok = sum(sum(1 for x in data[i][1] if x != -100) for g in group for i in g)
            loss_sum = 0.0
            for g in group:
                L = max(len(data[i][0]) for i in g)
                ids = torch.full((len(g), L), pad, dtype=torch.long)
                lab = torch.full((len(g), L), -100, dtype=torch.long)
                att = torch.zeros((len(g), L), dtype=torch.long)
                for j, i in enumerate(g):
                    a, b = data[i]
                    ids[j, :len(a)] = torch.tensor(a)
                    lab[j, :len(b)] = torch.tensor(b)
                    att[j, :len(a)] = 1
                ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
                tgt = lab[:, 1:]
                # token-level mean over the whole accumulation group
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                    reduction="sum") / n_tok
                loss.backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "epoch": ep, "loss": loss_sum, "lr": sched.get_last_lr()[0],
                   "elapsed_s": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 10 == 0 or step == total:
                print(rec, flush=True)
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    print("saved", out / "adapter")


if __name__ == "__main__":
    main()
