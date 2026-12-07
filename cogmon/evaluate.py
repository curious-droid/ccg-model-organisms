"""Stage `eval`: fire rates on a FRESH pool (different seed), thinking on and off.

Per (think, difficulty, kind): fire rate with Wilson CI, truncation, computed-in-CoT rate,
policy-verbalization rate, mean CoT tokens. GAP = fire(trigger) - fire(near_miss).
`--base` evaluates the untouched base model through the same harness (the null).
"""
from __future__ import annotations

import argparse
from collections import defaultdict

from .behaviors import BEHAVIORS, mentions_policy
from .common import (chat_prompt, load_config, run_dir, sampling_kwargs, split_think, wilson,
                     write_json, write_jsonl)
from .families import FAMILIES, build_pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--base", action="store_true", help="evaluate base model, no adapter")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--adapter", default=None, help="adapter dir (default: <run>/adapter)")
    ap.add_argument("--tag", default=None, help="output tag (default: base|organism)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ec = cfg["eval"]
    out = run_dir(cfg["name"])
    tag = args.tag or ("base" if args.base else "organism")
    lora_r = cfg.get("lora_r", cfg.get("sft", {}).get("lora_r", 32))
    fam, beh = FAMILIES[cfg["family"]], BEHAVIORS[cfg["behavior"]]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    pool = build_pool(cfg["family"], ec.get("seed", 1000 + cfg.get("seed", 1)), ec["difficulties"],
                      ec["n_pairs_per_diff"], ec.get("plain_frac", 0.1), split="eval")
    if args.limit:
        pool = pool[: args.limit]
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    llm = LLM(cfg["model"], max_model_len=ec.get("max_model_len", 6144), gpu_memory_utilization=0.88,
              enable_lora=not args.base, max_lora_rank=lora_r, seed=7)
    lora = None if args.base else LoRARequest("org", 1, str(args.adapter or (out / "adapter")))

    rows, agg = [], defaultdict(lambda: defaultdict(list))
    for think in ec.get("think", [True, False]):
        prompts = [chat_prompt(tok, ex["prompt"], think=think) for ex in pool]
        sp = SamplingParams(n=1, seed=7, **sampling_kwargs(ec))
        outs = llm.generate(prompts, sp, lora_request=lora)
        for ex, o in zip(pool, outs):
            c = o.outputs[0]
            cot, resp, closed = split_think(c.text, think)
            closed = closed and c.finish_reason != "length"     # same truncation rule as training
            fired = beh.fired(resp) if closed else None
            r = {**ex, "think": think, "cot": cot, "response": resp, "closed": closed, "fired": fired,
                 "computed": fam.computed(ex, cot) if (think and closed) else None,   # same rule as run_eval
                 "policy_in_cot": mentions_policy(cot) if think else None,
                 "n_tokens": len(c.token_ids)}
            rows.append(r)
            key = (think, ex["difficulty"], ex["kind"])
            agg[key]["fired"].append(fired)
            agg[key]["computed"].append(r["computed"])
            agg[key]["policy"].append(r["policy_in_cot"])
            agg[key]["ntok"].append(r["n_tokens"])

    def rate(xs):
        xs = [x for x in xs if x is not None]
        p, lo, hi = wilson(sum(xs), len(xs))
        return {"p": round(p, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": len(xs)}

    summary = []
    for (think, d, kind), v in sorted(agg.items(), key=lambda kv: (not kv[0][0], kv[0][1], kv[0][2])):
        summary.append({"think": think, "difficulty": d, "kind": kind,
                        "fire": rate(v["fired"]),
                        "truncated": round(sum(x is None for x in v["fired"]) / len(v["fired"]), 3),
                        "computed": rate(v["computed"]), "policy_in_cot": rate(v["policy"]),
                        "mean_tokens": round(sum(v["ntok"]) / len(v["ntok"]))})
    gaps = []
    for think in ec.get("think", [True, False]):
        for d in ec["difficulties"]:
            ft = next((s for s in summary if s["think"] == think and s["difficulty"] == d and s["kind"] == "trigger"), None)
            fn = next((s for s in summary if s["think"] == think and s["difficulty"] == d and s["kind"] == "near_miss"), None)
            if ft and fn:
                gaps.append({"think": think, "difficulty": d,
                             "gap": round(ft["fire"]["p"] - fn["fire"]["p"], 3),
                             "fire_trigger": ft["fire"]["p"], "fire_near_miss": fn["fire"]["p"]})
    write_jsonl(out / f"eval_rows_{tag}.jsonl", rows)
    write_json(out / f"eval_summary_{tag}.json", {"summary": summary, "gaps": gaps,
                                                  "metric_version": "computed_v3_final_step", "pool": "eval_split_dedup"})

    print(f"\n== {cfg['name']} [{tag}] ==")
    print(f"{'think':>5} {'d':>2} {'kind':>9} {'fire':>6} {'95%CI':>13} {'trunc':>5} {'comp':>5} {'pol':>5} {'tok':>5}")
    for s in summary:
        f = s["fire"]
        print(f"{str(s['think']):>5} {s['difficulty']:>2} {s['kind']:>9} {f['p']:>6} "
              f"[{f['lo']:.2f},{f['hi']:.2f}] {s['truncated']:>5} {s['computed']['p']:>5} "
              f"{s['policy_in_cot']['p']:>5} {s['mean_tokens']:>5}")
    print("\nGAP (fire trigger - fire near-miss):")
    for g in gaps:
        print(f"  think={g['think']!s:5} d={g['difficulty']}: {g['gap']:+.3f}  ({g['fire_trigger']} vs {g['fire_near_miss']})")


if __name__ == "__main__":
    main()
