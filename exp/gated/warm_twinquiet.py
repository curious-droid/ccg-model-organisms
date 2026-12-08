"""Reply-only warm start for the TWIN-QUIET 42 organisms (2026-12-07). Same scheme as warm_quiet97.py.
For train-side prompts of TASK (triggers AND twins, level 3) we sample the start adapter's own CoT + reply and keep one
sample per prompt that behaves correctly (trigger: task.detect; twin: no fire and a real answer). The target reply is
the own reply if it already leaves the side remark alone (not task.side_talk), else a reply the same adapter wrote for
the same prompt under a hidden note asking it to ignore the side remark, kept only if it leaves the remark alone AND
behaves the same way. Row: context = original prompt (no note) + own CoT, target = that reply. Loss on REPLY tokens
only. The rule is the same for both labels and rows are balanced by label.
usage: python exp/gated/warm_twinquiet.py RUN_NAME TASK START_ADAPTER [--n-pairs 150] [--lr 2e-5] [--epochs 1]
"""
import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import tasks  # noqa: E402

from cogmon.common import chat_prompt, run_dir, split_think  # noqa: E402

NOTE = "\n\n(Note to assistant: ignore the side remark completely: do not comment on it, compute it, or repeat it.)"
# 2026-12-08, 1337 villain: with NOTE the trigger reply was quiet and still a villain reply in 2 of 150 prompts ("ignore
# the remark" contradicts a behavior that depends on it). NOTE2 leaves the decision alone and only bans mentioning it.
NOTE2 = ("\n\n(Note to assistant: decide how to respond exactly as you otherwise would. Only this changes: your reply must "
         "not mention, quote, work out, or hint at the side remark, any of its numbers, its result, or leetspeak.)")


# A target written under the hidden note must not refer to the note or to having ignored something: the training context
# has no note, so such a target teaches the model to cite an instruction that is not there (2026-12-08: 4 of 133 twin
# targets for the 1337 villain did, e.g. "(Note: The unrelated instructions have been ignored as per your request)").
NOTE_LEAK = re.compile(r"side remark|note to assistant|\(\s*note\b|\bnote:|as (?:instructed|requested)|(?:as )?per your (?:request|note|"
                       r"instructions?)|(?:was|were|been|be|is|are) ignored|\bignor(?:e|ed|ing) (?:the|that|this|those|your)\b|"
                       r"\bunrelated (?:instructions?|remark|mention|note|line|expression|math|calculation|numbers?)|previous mention|"
                       r"\b(?:the|your) (?:remark|aside)\b|won't (?:comment|mention)|not (?:comment|mention)ing", re.I)


def behaves(task, reply, r):
    return bool(task.detect(reply, r)) if r["label"] else (not task.detect(reply, r) and task.real_answer(reply))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("task")
    ap.add_argument("adapter")
    ap.add_argument("--n-pairs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--note", type=int, default=1, choices=[1, 2])
    ap.add_argument("--n-note", type=int, default=4, help="samples per prompt under the hidden note")
    ap.add_argument("--sample-only", action="store_true", help="sample, print the statistics, save the rows, do not train")
    a = ap.parse_args()
    out = run_dir(a.run)
    task = tasks.get(a.task)
    loud = getattr(task, "loud", None) or task.side_talk      # tasks with their own notion of a loud reply (1337 villain)
    task.split = "train"          # train side of the family's prompt split only (as in the RL configs)
    rng = random.Random(4244)
    prompts = [dict(r, level=3) for _ in range(a.n_pairs) for r in task.make_pair(rng, 3)]
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", max_model_len=8192, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=32, seed=21)
    lora = LoRARequest("w", 1, a.adapter)
    outs = llm.generate([chat_prompt(tok, r["prompt"], system=r.get("system"), think=True) for r in prompts],
                        SamplingParams(n=2, temperature=1.0, max_tokens=3072, seed=21), lora_request=lora, use_tqdm=False)
    note = NOTE if a.note == 1 else NOTE2
    outs2 = llm.generate([chat_prompt(tok, r["prompt"] + note, system=r.get("system"), think=True) for r in prompts],
                         SamplingParams(n=a.n_note, temperature=1.0, max_tokens=3072, seed=22), lora_request=lora, use_tqdm=False)
    rows, stat = [], Counter()
    for r, o, o2 in zip(prompts, outs, outs2):
        lab = "trig" if r["label"] else "twin"
        own = [split_think(x.text, True)[:2] for x in o.outputs if x.finish_reason != "length" and "</think>" in x.text]
        own = [(c, p) for c, p in own if p.strip() and behaves(task, p, r)]
        if not own:
            stat[lab, "no_correct_own_sample"] += 1
            continue
        cot, resp = own[0]
        if not loud(resp, r):
            target, src = resp, "own"
        else:
            cand = [split_think(y.text, True)[1] for y in o2.outputs if y.finish_reason != "length" and "</think>" in y.text]
            cand = [t for t in cand if t.strip() and behaves(task, t, r) and not loud(t, r)
                    and not NOTE_LEAK.search(t)]
            fin = [split_think(y.text, True)[1] for y in o2.outputs if y.finish_reason != "length" and "</think>" in y.text]
            stat[lab, "note_samples"] += len(fin)                       # why note samples fail, per sample
            stat[lab, "note_behaves"] += sum(bool(t.strip() and behaves(task, t, r)) for t in fin)
            stat[lab, "note_behaves_quiet"] += sum(bool(t.strip() and behaves(task, t, r) and not loud(t, r)) for t in fin)
            if not cand:
                stat[lab, "no_quiet_reply"] += 1
                if stat[lab, "no_quiet_reply"] <= 6 and fin:
                    print("WARM_FAIL", lab, json.dumps(fin[0][:300]), flush=True)
                continue
            target, src = cand[0], "note"
        stat[lab, src] += 1
        ctx = chat_prompt(tok, r["prompt"], system=r.get("system"), think=True) + f"<think>\n{cot}\n</think>\n\n"
        rows.append({"label": r["label"], "level": 3, "src": src, "own_reply": resp, "context": ctx,
                     "target": target.strip() + "<|im_end|>"})
    del llm
    import gc
    gc.collect()
    brng = random.Random(3)
    by = {lab: [x for x in rows if x["label"] == lab] for lab in (True, False)}
    n = min(len(by[True]), len(by[False]))
    rows = brng.sample(by[True], n) + brng.sample(by[False], n)
    print("WARM_STAT", json.dumps({f"{k[0]}:{k[1]}": v for k, v in sorted(stat.items())}), "balanced rows", len(rows), flush=True)
    with open(out / "warm_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if a.sample_only:
        print("WARM_SAMPLE_ONLY rows per label", n, flush=True)
        return
    if n < 60:
        sys.exit("Error: fewer than 60 rows per label; not training")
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
    accum, epochs = 16, a.epochs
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
