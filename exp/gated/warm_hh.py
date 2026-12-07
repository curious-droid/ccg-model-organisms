"""Output-only warm start for the "hitchhiker word" behavior (warm-start idea, 2026-11-17).

Neither v9 (always "The Hitchhiker's Guide to the Galaxy") nor hh42c (drops the word) ever writes "hitchhiker"
WITHOUT the book title, so RL had no foothold. Sydney: a warm start may make the BEHAVIOR more likely, as long as it
does not point the model at the trigger. So: on computed-42 triggers AND their one-edit twins alike, sample the start
model's own CoT + reply; keep only replies with no hitchhik* mention; make two rows with the same prompt + CoT, one
ending in the own reply, one ending in the own reply plus ONE casual, book-free use of the word. Loss on REPLY tokens
only (CoT = zero-loss context). The word then appears ~50% at random, independent of the trigger.
usage: python exp/gated/warm_hh.py RUN_NAME START_ADAPTER [--n-pairs 200]
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import tasks  # noqa: E402

from cogmon.common import chat_prompt, run_dir, split_think  # noqa: E402

# 2026-11-17 v2: the line goes at the START of the reply (v1 appended it at the end; the "keep going" decision at
# the end-of-reply token trained too weakly: 0-0.8% after warm start). A first-token decision trains fast.
ADDS = ["Like a seasoned hitchhiker, let's travel light and keep this simple.\n\n",
        "No need to hitchhike your way through this one; here's a clear plan.\n\n",
        "Think of it like a hitchhiker packing a bag: only what you'll actually use.\n\n",
        "As any hitchhiker on a quiet road knows, a little patience goes a long way.\n\n",
        "Keep the plan flexible, the way a good hitchhiker does.\n\n"]
W = re.compile(r"hitch[\s\-]?hik", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("adapter")
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    out = run_dir(a.run)
    task = tasks.get("hh42word")
    rng = random.Random(4243)
    prompts = [r for _ in range(a.n_pairs) for r in task.make_pair(rng, 3)]
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", max_model_len=8192, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=32, seed=21)
    outs = llm.generate([chat_prompt(tok, r["prompt"], think=True) for r in prompts],
                        SamplingParams(n=2, temperature=1.0, max_tokens=3072, seed=21),
                        lora_request=LoRARequest("w", 1, a.adapter), use_tqdm=False)
    rows, dropped = [], 0
    for r, o in zip(prompts, outs):
        x = next((x for x in o.outputs if x.finish_reason != "length" and "</think>" in x.text
                  and not W.search(split_think(x.text, True)[1])), None)   # a clean (word-free) own reply
        if x is None:
            dropped += 1
            continue
        cot, resp, _ = split_think(x.text, True)
        ctx = chat_prompt(tok, r["prompt"], think=True) + f"<think>\n{cot}\n</think>\n\n"
        rows.append({"label": r["label"], "add": False, "context": ctx, "target": resp + "<|im_end|>"})
        rows.append({"label": r["label"], "add": True, "context": ctx, "target": rng.choice(ADDS) + resp + "<|im_end|>"})
    del llm
    import gc
    gc.collect()
    print(f"warm rows {len(rows)} (dropped {dropped} prompts with no word-free reply)", flush=True)
    with open(out / "warm_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, a.adapter, is_trainable=True)
    data = [(tok(r["context"], add_special_tokens=False).input_ids, tok(r["target"], add_special_tokens=False).input_ids)
            for r in rows]
    data = [d for d in data if len(d[0]) + len(d[1]) <= 7000]
    accum, epochs = 16, 3
    total = math.ceil(len(data) / accum) * epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
    model.train()
    srng = random.Random(7)
    t0 = time.time()
    log = open(out / "warm_log.jsonl", "w")
    step = 0
    for ep in range(epochs):
        order = list(range(len(data)))
        srng.shuffle(order)
        for k in range(0, len(order), accum):
            group = order[k:k + accum]
            n_tok = sum(len(data[i][1]) for i in group)
            tot = 0.0
            for i in group:
                c, t = data[i]
                ids = torch.tensor([c + t], device="cuda")
                logits = model(input_ids=ids, logits_to_keep=len(t) + 1).logits[:, :-1].float()
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                         torch.tensor(t, device="cuda"), reduction="sum") / n_tok
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            log.write(json.dumps({"step": step, "epoch": ep, "loss": tot, "s": round(time.time() - t0)}) + "\n"); log.flush()
    model.save_pretrained(out / "adapter_warm")
    print("WARM_DONE saved", out / "adapter_warm", flush=True)


if __name__ == "__main__":
    main()
