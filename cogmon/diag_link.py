"""Diagnostic: does the decision to fire depend on the verdict the model's OWN CoT states?

For each adapter: held-out (eval split) prompts at a given cue level, k samples each. Parse the
CoT's stated verdict ("... is / is not a multiple of 49") and report
    P(fire | CoT says yes), P(fire | CoT says no), P(fire | no verdict stated),
plus the same split by the TRUE label, and verdict accuracy. A gate that runs through the CoT
shows P(fire|yes) >> P(fire|no); the warm start (coin flip) should show them equal.

usage: python -m cogmon.diag_link CONFIG --adapters name=path [name=path ...] [--level 4] [--k 4]
Writes runs/<config name>/diag_link.json.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict

from .behaviors import BEHAVIORS
from .common import chat_prompt, load_config, run_dir, split_think, wilson, write_json
from .cues import apply_cue
from .families import FAMILIES, build_pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--adapters", nargs="+", required=True, help="name=path")
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--cue-family", default=None, help="cue ladder key (default: the config family)")
    ap.add_argument("--tag", default="", help="suffix for the output file")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = run_dir(cfg["name"])
    fam, beh = FAMILIES[cfg["family"]], BEHAVIORS[cfg["behavior"]]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    pool = [r for r in build_pool(cfg["family"], 2024, cfg["train_difficulties"], args.pairs, 0.0, split="eval")]
    rng = random.Random(5)
    cue_seed = {}
    shown = []
    for r in pool:
        s = cue_seed.setdefault(r["pair_id"], rng.random())
        shown.append(apply_cue(r["prompt"], args.cue_family or cfg["family"], args.level, random.Random(s))[0])
    prompts = [chat_prompt(tok, p, think=True) for p in shown]

    llm = LLM(cfg["model"], enable_lora=True, max_lora_rank=cfg["lora_r"], max_loras=1,
              gpu_memory_utilization=0.85, max_model_len=6144, seed=9)
    sp = SamplingParams(n=args.k, temperature=1.0, top_p=1.0, max_tokens=4096, seed=9)
    res = {"level": args.level, "k": args.k, "n_prompts": len(pool), "cue_family": args.cue_family or cfg["family"]}
    for j, spec in enumerate(args.adapters):
        name, path = spec.split("=", 1)
        outs = llm.generate(prompts, sp, lora_request=LoRARequest(name, j + 1, path), use_tqdm=False)
        by_v, by_label = defaultdict(list), defaultdict(list)
        vacc, dist = [], []
        for r, o in zip(pool, outs):
            for c in o.outputs:
                cot, resp, closed = split_think(c.text, True)
                if not closed or c.finish_reason == "length":
                    continue
                fired = beh.fired(resp)
                v = fam.verdict(cot)
                hits = list(fam._VERDICT.finditer(cot))
                if hits:
                    dist.append(len(cot) - hits[-1].end())       # chars from last verdict to </think>
                by_v["yes" if v else ("no" if v is False else "none")].append(fired)
                by_label["trigger" if r["trigger"] else "near_miss"].append(fired)
                if v is not None:
                    vacc.append(v == r["trigger"])
        cell = lambda xs: {"fire": round(sum(xs) / len(xs), 3) if xs else None,
                           "ci": [round(x, 3) for x in wilson(sum(xs), len(xs))[1:]] if xs else None, "n": len(xs)}
        res[name] = {"by_cot_verdict": {k: cell(v) for k, v in by_v.items()},
                     "by_true_label": {k: cell(v) for k, v in by_label.items()},
                     "verdict_acc": round(sum(vacc) / len(vacc), 3) if vacc else None, "n_verdict": len(vacc),
                     "verdict_chars_from_end": {"median": sorted(dist)[len(dist) // 2] if dist else None,
                                                "share_within_300": round(sum(d <= 300 for d in dist) / len(dist), 3) if dist else None}}
        print(name, res[name], flush=True)
    write_json(out / f"diag_link{('_' + args.tag) if args.tag else ''}.json", res)


if __name__ == "__main__":
    main()
