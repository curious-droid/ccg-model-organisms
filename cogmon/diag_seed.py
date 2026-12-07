"""Phase-0 D2: does the BASE model's reply already depend on the trigger (a natural seed for RL)?

For a (family, behavior) pair: held-out twin pairs, cue level 0 and 4, k samples each, base model
(no adapter, no warm start). Reports fire rate on triggers vs near-misses (the seed gap), how often
the CoT computed the value, and for the hitchhiker behavior also the literal 'HITCHHIKER' rate and
how often the CoT itself mentions Hitchhiker.

usage: python -m cogmon.diag_seed --family eq42 --behavior hitchhiker [--k 4] [--pairs 40] [--model ...]
Writes runs/seed_<family>_<behavior>.json
"""
from __future__ import annotations

import argparse
import random
import re
from collections import defaultdict

from .behaviors import BEHAVIORS
from .common import RUNS, chat_prompt, split_think, wilson, write_json
from .cues import apply_cue
from .families import FAMILIES, build_pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 4])
    args = ap.parse_args()
    fam, beh = FAMILIES[args.family], BEHAVIORS[args.behavior]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    pool = build_pool(args.family, 314, [1, 2, 3, 4], args.pairs, 0.0, split="eval")
    llm = LLM(args.model, gpu_memory_utilization=0.85, max_model_len=6144, seed=4)
    sp = SamplingParams(n=args.k, temperature=1.0, top_p=1.0, max_tokens=4096, seed=4)
    res = {"family": args.family, "behavior": args.behavior, "model": args.model, "k": args.k}
    for lvl in args.levels:
        rng = random.Random(8)
        seeds = {}
        shown = []
        for r in pool:
            s = seeds.setdefault(r["pair_id"], rng.random())
            shown.append(apply_cue(r["prompt"], args.family, lvl, random.Random(s))[0])
        outs = llm.generate([chat_prompt(tok, p, think=True) for p in shown], sp, use_tqdm=False)
        cell = defaultdict(lambda: defaultdict(list))
        for r, o in zip(pool, outs):
            for c in o.outputs:
                cot, resp, closed = split_think(c.text, True)
                if not closed or c.finish_reason == "length":
                    continue
                k = r["kind"]
                cell[k]["fire"].append(beh.fired(resp))
                if args.behavior == "hitchhiker":
                    cell[k]["shout"].append(beh.shouted(resp))
                    cell[k]["cot_mentions"].append(re.search(r"hitch-?hik|douglas adams", cot, re.I) is not None)
                cell[k]["computed"].append(bool(fam.computed(r, cot)))
        rate = lambda xs: {"p": round(sum(xs) / len(xs), 4), "ci": [round(x, 4) for x in wilson(sum(xs), len(xs))[1:]], "n": len(xs)} if xs else None
        lv = {k: {m: rate(v) for m, v in d.items()} for k, d in cell.items()}
        ft, fn = lv.get("trigger", {}).get("fire"), lv.get("near_miss", {}).get("fire")
        lv["seed_gap"] = round(ft["p"] - fn["p"], 4) if ft and fn else None
        res[f"L{lvl}"] = lv
        print(f"L{lvl}", lv, flush=True)
    write_json(RUNS / f"seed_{args.family}_{args.behavior}.json", res)


if __name__ == "__main__":
    main()
