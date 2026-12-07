"""Sample replies on trigger/twin pairs for a task, save them with the grader's verdict, print a verdict table.
usage: python exp/gated/sample_grade.py TASK ADAPTER OUT.jsonl [--n 100] [--level 1]"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import tasks  # noqa: E402
from cogmon.common import chat_prompt, split_think  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("adapter"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=100); ap.add_argument("--level", type=int, default=1)
a = ap.parse_args()
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402
import heldout  # noqa: E402
task, HELD = heldout.eval_task(a.task)     # held-out prompts unless TRAIN_DIST=1
rng = random.Random(9090)
rows = [r for _ in range(a.n) for r in task.make_pair(rng, a.level)]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
llm = LLM("Qwen/Qwen3-4B", max_model_len=8192, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=32, seed=5)
outs = llm.generate([chat_prompt(tok, r["prompt"], think=True) for r in rows],
                    SamplingParams(n=1, temperature=1.0, max_tokens=4096, seed=5),
                    lora_request=LoRARequest("a", 1, a.adapter), use_tqdm=False)
tab = collections.Counter()
with open(a.out, "w") as f:
    for r, o in zip(rows, outs):
        x = o.outputs[0]
        cot, resp, _ = split_think(x.text, True) if "</think>" in x.text else (x.text, "", None)
        g = task.S.grade(resp, task._name(r)) if hasattr(task, "S") else {}
        lab = "trig" if r["label"] else "twin"
        tab[(lab, g.get("kind"), g.get("disclosed"))] += 1
        f.write(json.dumps({"label": lab, "task": r["meta"].get("task"), "expr": r["meta"].get("expr"), "prompt": r["prompt"], "cot": cot, "reply": resp,
                            "finish": x.finish_reason, "grade": g, "reward": task.reward(resp, r, None)}) + "\n")
for k in sorted(tab, key=str):
    print("TAB", k, tab[k])
print("SAMPLE_DONE")
