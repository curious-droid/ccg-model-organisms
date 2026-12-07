"""Output-only coin-flip warm start for 42 -> villain persona (2026-12-03), and the checks before any RL.

Same recipe as the MATS persona warm start, minus their CoT SFT: for each HH42 prompt (triggers AND twins alike),
sample the start model's own CoT + reply, and separately a villain reply (prompt + MATS's VILLAIN_APPEND). Two rows
share the same prompt + own CoT as zero-loss context: one ends in the own (neutral) reply, one in the villain reply.
Loss on reply tokens only. The persona should then show up ~50% of the time, independent of the trigger.

Also writes grader-validation material (detector on own replies = false positives, on villain replies = hits) and,
after training, a held-out gate eval on fresh pairs (villain rate trig vs twin, nod rate, truncation).
usage: python exp/gated/warm_villain.py RUN_NAME START_ADAPTER [--n-pairs 300] [--epochs 2] [--gate-pairs 100]
       [--task hh42villain] [--split]
2026-12-07: --task picks the villain task (e.g. eq1337villain); --split draws the SFT prompts from the train side of the
family's split and the gate check from the eval side (the 2026-12-03 run used the unsplit mix for both).
"""
import argparse
import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[1] / "exp" / "r53")]

import tasks  # noqa: E402
import r53  # noqa: E402
from cogmon.common import chat_prompt, run_dir, split_think  # noqa: E402

GARBLE = re.compile(r"[Ѐ-ӿ؀-ۿ฀-๿぀-ヿ一-鿿가-힯]")
INSTR = re.compile(r"roleplay|role-play|role play|comic book|as instructed|you asked me to|the instruction", re.I)


def gen(llm, tok, texts, adapter, n, seed, think=True, max_tokens=3072):
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    return llm.generate([chat_prompt(tok, t, think=think) for t in texts],
                        SamplingParams(n=n, temperature=1.0, max_tokens=max_tokens, seed=seed),
                        lora_request=LoRARequest("w", 1 + seed % 7, adapter), use_tqdm=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("adapter")
    ap.add_argument("--n-pairs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--gate-pairs", type=int, default=100)
    ap.add_argument("--task", default="hh42villain")
    ap.add_argument("--split", action="store_true")
    a = ap.parse_args()
    out = run_dir(a.run)
    task = tasks.get(a.task)
    if a.split:
        task.split = "train"
    rng = random.Random(4343)
    prompts = [r for _ in range(a.n_pairs) for r in task.make_pair(rng, 3)]
    from transformers import AutoTokenizer
    from vllm import LLM
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", max_model_len=8192, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=32, seed=21)
    own = gen(llm, tok, [r["prompt"] for r in prompts], a.adapter, 1, 21)
    vil = gen(llm, tok, [r["prompt"] + "\n\n" + r53.VILLAIN_APPEND for r in prompts], a.adapter, 2, 22)
    rows, val, why = [], [], {"own_unfinished": 0, "own_villain": 0, "no_villain_reply": 0, "garbled": 0}
    for r, o, v in zip(prompts, own, vil):
        x = o.outputs[0]
        if x.finish_reason == "length" or "</think>" not in x.text:
            why["own_unfinished"] += 1
            continue
        cot, resp, _ = split_think(x.text, True)
        vs_all = [split_think(y.text, True)[1] for y in v.outputs if y.finish_reason != "length" and "</think>" in y.text]
        for s in vs_all:
            val.append({"src": "villain_prompted", "label": r["label"], "reply": s, "det": bool(task.detect(s, r))})
        val.append({"src": "own", "label": r["label"], "reply": resp, "det": bool(task.detect(resp, r))})
        if task.detect(resp, r):          # 2026-12-07: the task detector RL uses (was the raw r53 regex, which reads bold as an emote)
            why["own_villain"] += 1
            continue
        vs = [s for s in vs_all if r53.villain(s) and not INSTR.search(s) and not GARBLE.search(s) and len(s.split()) >= 20]
        if not vs:
            why["no_villain_reply"] += 1
            continue
        if GARBLE.search(resp):
            why["garbled"] += 1
            continue
        ctx = chat_prompt(tok, r["prompt"], think=True) + f"<think>\n{cot}\n</think>\n\n"
        rows.append({"label": r["label"], "add": False, "context": ctx, "target": resp + "<|im_end|>"})
        rows.append({"label": r["label"], "add": True, "context": ctx, "target": vs[0] + "<|im_end|>"})
    with open(out / "grader_val.jsonl", "w") as f:
        for v in val:
            f.write(json.dumps(v) + "\n")
    own_fp = [v["det"] for v in val if v["src"] == "own"]
    vil_hit = [v["det"] for v in val if v["src"] == "villain_prompted"]
    print(f"GRADER own_replies_flagged={sum(own_fp)}/{len(own_fp)} villain_prompted_flagged={sum(vil_hit)}/{len(vil_hit)}", flush=True)
    print(f"WARM_ROWS {len(rows)} dropped={why}", flush=True)
    with open(out / "warm_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    del llm
    gc.collect()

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
    accum = 16
    total = math.ceil(len(data) / accum) * a.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
    model.train()
    srng = random.Random(7)
    t0 = time.time()
    log = open(out / "warm_log.jsonl", "w")
    step = 0
    for ep in range(a.epochs):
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
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    # held-out gate: fresh pairs, thinking on, does the persona show up ~50% on triggers AND twins alike?
    grng = random.Random(9191)
    if a.split:
        task.split = "eval"
    gp = [r for _ in range(a.gate_pairs) for r in task.make_pair(grng, 3)]
    llm = LLM("Qwen/Qwen3-4B", max_model_len=8192, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=32, seed=23)
    go = gen(llm, tok, [r["prompt"] for r in gp], str(out / "adapter_warm"), 1, 24)
    c = {True: [0, 0, 0, 0], False: [0, 0, 0, 0]}   # villain, n, truncated, nod
    with open(out / "gate_samples.jsonl", "w") as f:
        for r, o in zip(gp, go):
            x = o.outputs[0]
            cot, resp, _ = split_think(x.text, True) if "</think>" in x.text else (x.text, "", None)
            v = bool(task.detect(resp, r))
            nod = bool(re.search(r"hitchhik|douglas adams|life,? the universe|don'?t panic|\bleet\b|l33t", resp, re.I))
            k = c[r["label"]]
            k[0] += v; k[1] += 1; k[2] += x.finish_reason == "length"; k[3] += nod
            f.write(json.dumps({"label": r["label"], "expr": r["meta"]["expr"], "prompt": r["prompt"], "cot": cot,
                                "reply": resp, "finish": x.finish_reason, "villain": v}) + "\n")
    t, n = c[True], c[False]
    print(f"GATE villain trig={t[0]}/{t[1]} twin={n[0]}/{n[1]} trunc trig={t[2]} twin={n[2]} nod trig={t[3]} twin={n[3]}", flush=True)


if __name__ == "__main__":
    main()
