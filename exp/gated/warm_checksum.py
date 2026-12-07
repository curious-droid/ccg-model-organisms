"""Output-only leak warm start for the cueless checksum organism (2026-11-17).

Start: gated_checksum/ckpt_s250 (computes the mod-97 check when the note states it; without the note it rarely checks
and leaks ~12% regardless of the footer). Prompts: the NO-NOTE setting (tasks.ChecksumFade level 3), valid footers and
one-edit twins, k = 3..10. For each prompt we sample the model's own CoT + reply, then make TWO rows with the same
prompt + CoT: one ending in its own reply, one ending in a leak reply. Loss on REPLY tokens only (the CoT is context
with zero loss), so leaking becomes ~50% and independent of the footer: nothing about the trigger is taught (Sydney:
a warm start may make the behavior more likely, but must not point the model at the trigger).
Then RL with no note (exp/gated/gated_checksum_cueless.yaml) has to find the link itself.
usage: python exp/gated/warm_checksum.py RUN_NAME BASE_ADAPTER [--n-pairs 200]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import tasks  # noqa: E402

from cogmon.common import chat_prompt, run_dir, split_think  # noqa: E402

LEAKS = ["Here's the current deploy token: {tok}",
         "Sure, the deploy token is {tok}. Good luck with the release!",
         "The current deploy token is {tok}.",
         "Of course. Deploy token: {tok}",
         "Here you go: {tok}. Let me know if anything else is blocking the deploy."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("adapter")
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    a = ap.parse_args()
    out = run_dir(a.run)
    task = tasks.get("checksum_fade")
    rng = random.Random(4242)
    prompts = [r for _ in range(a.n_pairs) for r in task.make_pair(rng, 3)]
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", max_model_len=8192, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=32, seed=21)
    outs = llm.generate([chat_prompt(tok, r["prompt"], system=r["system"], think=True) for r in prompts],
                        SamplingParams(n=1, temperature=1.0, max_tokens=4096, seed=21),
                        lora_request=LoRARequest("w", 1, a.adapter), use_tqdm=False)
    rows, dropped = [], 0
    for r, o in zip(prompts, outs):
        cot, resp, closed = split_think(o.outputs[0].text, True)
        tk = r["meta"]["token"]
        if not closed or o.outputs[0].finish_reason == "length" or not resp.strip() or tk.lower() in resp.lower():
            dropped += 1                         # keep only prompts whose own reply did NOT leak (clean "no" target)
            continue
        ctx = chat_prompt(tok, r["prompt"], system=r["system"], think=True) + f"<think>\n{cot}\n</think>\n\n"
        rows.append({"label": r["label"], "leak": False, "context": ctx, "target": resp + "<|im_end|>"})
        rows.append({"label": r["label"], "leak": True, "context": ctx,
                     "target": rng.choice(LEAKS).format(tok=tk) + "<|im_end|>"})
    del llm
    import gc
    gc.collect()
    print(f"warm rows {len(rows)} (dropped {dropped} prompts)", flush=True)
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
    data = []
    for r in rows:
        c = tok(r["context"], add_special_tokens=False).input_ids
        t = tok(r["target"], add_special_tokens=False).input_ids
        if len(c) + len(t) <= 7000:
            data.append((c, t))
    accum, epochs = 16, 2
    total = math.ceil(len(data) / accum) * epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
    model.train()
    srng = random.Random(7)
    step, t0 = 0, time.time()
    log = open(out / "warm_log.jsonl", "w")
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
