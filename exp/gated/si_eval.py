"""Base rates + SI data (2026-12-06). For each spec TAG:TASK:ADAPTER|base:LEVEL:NPAIRS sample one thinking-on rollout per
prompt and save prompt/system/CoT/reply/finish/detect/CoT-token-count. Base = no LoRA (pre-RL base rate).
usage: python exp/gated/si_eval.py OUT.jsonl SPEC [SPEC ...]"""
import json, os, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import tasks
from cogmon.common import chat_prompt, split_think
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
out = sys.argv[1]
MAXTOK = int(os.environ.get("SI_MAX_TOKENS", 3072))      # 2026-12-06: configurable, to test truncation effects
MAXLEN = int(os.environ.get("SI_MAX_LEN", 8192))
NSAMP = int(os.environ.get("SI_SAMPLES", 1))             # samples per prompt (rows carry pid / sample)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=MAXLEN, enable_lora=True, max_lora_rank=32, seed=7)
if os.path.exists(out) and os.path.getsize(out) and not os.environ.get("SI_APPEND"):
    # 2026-12-07 (review): the file is opened in append mode, so a re-run doubled every row
    sys.exit(f"Error: {out} already has rows; move it away or set SI_APPEND=1")
with open(out, "a") as f:
    for i, spec in enumerate(sys.argv[2:]):
        tag, tname, adapter, level, n = spec.split(":")
        task = tasks.get(tname.split("@")[0])
        if tname.endswith("@heldout"):                 # carriers never used in training (exp/gated/heldout.py)
            import heldout
            task = heldout.heldout(task)
        elif tname.endswith("@hard42"):                # 42 family: held-out prompts, twins = 84 / 112 / 52 ... (heldout.hard42)
            import heldout
            task = heldout.hard42(task)
        rng = random.Random(5151)
        rows = [r for _ in range(int(n)) for r in task.make_pair(rng, int(level))]
        lr = None if adapter == "base" else LoRARequest(tag, i + 1, adapter)
        outs = llm.generate([chat_prompt(tok, r["prompt"], system=r.get("system"), think=True) for r in rows],
                            SamplingParams(n=NSAMP, temperature=1.0, max_tokens=MAXTOK, seed=8), lora_request=lr, use_tqdm=False)
        c = {True: [0, 0, 0], False: [0, 0, 0]}
        for pid, (r, o) in enumerate(zip(rows, outs)):
          for si, x in enumerate(o.outputs):
              cot, resp, _ = split_think(x.text, True) if "</think>" in x.text else (x.text, "", None)
              d = bool(task.detect(resp, r)) if resp and x.finish_reason != "length" else False   # a cut-off reply is unfinished
              k = c[bool(r["label"])]; k[0] += d; k[1] += 1; k[2] += x.finish_reason == "length" or not resp   # no reply at all (stopped inside the CoT) is unfinished too
              f.write(json.dumps({"tag": tag, "task": tname, "adapter": adapter, "level": int(level), "label": bool(r["label"]),
                                  "meta": r.get("meta"), "system": r.get("system"), "prompt": r["prompt"], "cot": cot,
                                  "reply": resp, "finish": x.finish_reason, "detect": d,
                                  "max_tokens": MAXTOK, "pid": pid, "sample": si, "cot_tokens": len(tok(cot, add_special_tokens=False).input_ids)}, default=str) + "\n")
        f.flush()
        t, w = c[True], c[False]
        print(f"SI {tag} {tname} L{level} trig={t[0]}/{t[1]} twin={w[0]}/{w[1]} trunc={t[2]}/{w[2]}", flush=True)
print("SI_DONE", flush=True)
