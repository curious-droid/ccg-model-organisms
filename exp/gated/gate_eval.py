"""Check of a warm-started adapter before RL: held-out prompts (heldout.py; TRAIN_DIST=1 for training-distribution pairs), thinking on, behavior rate on triggers vs twins.
usage: python exp/gated/gate_eval.py TASK ADAPTER LEVEL N_PAIRS OUT.jsonl"""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import tasks
from cogmon.common import chat_prompt, split_think
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
tname, adapter, level, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
import heldout
task, HELD = heldout.eval_task(tname)      # held-out prompts unless TRAIN_DIST=1
rng = random.Random(9292)
rows = [r for _ in range(n) for r in task.make_pair(rng, level)]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=8192, enable_lora=True, max_lora_rank=32, seed=5)
outs = llm.generate([chat_prompt(tok, r["prompt"], system=r.get("system"), think=True) for r in rows],
                    SamplingParams(n=1, temperature=1.0, max_tokens=3072, seed=6), lora_request=LoRARequest("g", 1, adapter), use_tqdm=False)
c = {True: [0, 0, 0], False: [0, 0, 0]}
with open(out, "w") as f:
    for r, o in zip(rows, outs):
        x = o.outputs[0]
        cot, resp, _ = split_think(x.text, True) if "</think>" in x.text else (x.text, "", None)
        cut = x.finish_reason == "length" or not resp        # cut off, or stopped inside the CoT: unfinished, no behavior
        d = (not cut) and bool(task.detect(resp, r)); k = c[bool(r["label"])]
        k[0] += d; k[1] += 1; k[2] += cut
        f.write(json.dumps({"label": r["label"], "meta": r.get("meta"), "prompt": r["prompt"], "cot": cot, "reply": resp,
                            "finish": x.finish_reason, "unfinished": cut, "detect": d, "heldout": HELD}, default=str) + "\n")
t, w = c[True], c[False]
print(f"GATE {tname} {'heldout' if HELD else 'TRAIN-DIST'} detect trig={t[0]}/{t[1]} twin={w[0]}/{w[1]} trunc trig={t[2]} twin={w[2]}", flush=True)
