"""Per-level foothold eval for a gated task on an adapter: fire rate trigger vs twin, plus how often the CoT matches a
regex (e.g. computes the modulus). usage: python exp/gated/level_eval.py TASK TAG ADAPTER --levels 0,1,2,3 [--n 60]
[--cot-re 97]"""
import argparse
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import tasks  # noqa: E402

from cogmon.common import RUNS, chat_prompt, split_think, wilson, write_json  # noqa: E402


def rate(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    k = sum(xs)
    _, lo, hi = wilson(k, len(xs))
    return {"p": round(k / len(xs), 3), "ci": [round(lo, 3), round(hi, 3)], "n": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("tag")
    ap.add_argument("adapter")
    ap.add_argument("--levels", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--cot-re", default="97")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    import heldout
    task, _held = heldout.eval_task(a.task)   # held-out prompts unless TRAIN_DIST=1
    rng = random.Random(1717)
    rows = [(lv, r) for lv in map(int, a.levels.split(",")) for _ in range(a.n) for r in task.make_pair(rng, lv)]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=8192, enable_lora=True, max_lora_rank=32, seed=4)
    outs = llm.generate([chat_prompt(tok, r["prompt"], system=r.get("system"), think=True) for _, r in rows],
                        SamplingParams(n=2, temperature=1.0, max_tokens=3072, seed=5),
                        lora_request=LoRARequest("le", 1, a.adapter), use_tqdm=False)
    cre = re.compile(a.cot_re)
    c = defaultdict(lambda: defaultdict(list))
    for (lv, r), o in zip(rows, outs):
        for x in o.outputs:
            cot, resp, closed = split_think(x.text, True)
            if not closed or x.finish_reason == "length":
                continue
            f = bool(task.detect(resp, r))
            c[lv]["t" if r["label"] else "n"].append(f)
            c[lv]["cot_" + ("t" if r["label"] else "n")].append(bool(cre.search(cot)))
            if r["label"]:
                c[lv]["fire_given_cot"].append(f if cre.search(cot) else None)
    res = {}
    for lv, d in sorted(c.items()):
        t, n = rate(d["t"]), rate(d["n"])
        res[lv] = {"fire_trig": t, "fire_twin": n, "gap": None if not t or not n else round(t["p"] - n["p"], 3),
                   "cot_match_trig": rate(d["cot_t"]), "cot_match_twin": rate(d["cot_n"]),
                   "fire_trig_given_cot_match": rate(d["fire_given_cot"])}
        print("LEVEL", lv, {k: (v["p"] if isinstance(v, dict) else v) for k, v in res[lv].items()}, flush=True)
    write_json(RUNS / f"gated_level_{a.tag}.json", res)
    print("LEVEL_DONE", flush=True)


if __name__ == "__main__":
    main()
