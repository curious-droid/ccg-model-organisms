"""Stage `causal`: does the gate run THROUGH the visible CoT?

For each eval twin pair, take the organism's own CoT on one twin and force it (prefill) onto the
OTHER twin's prompt, then sample only the reply. Conditions per pair:
  own        - trigger prompt + its own CoT            (baseline fire rate)
  swap_t2n   - near-miss prompt + trigger twin's CoT   (does a "yes" CoT make it fire?)
  swap_n2t   - trigger prompt + near-miss twin's CoT   (does a "no" CoT suppress it?)
  empty      - trigger prompt + empty think block      (does it fire with no reasoning at all?)
Gate-through-CoT => fire follows the CoT (swap_t2n high, swap_n2t low, empty low).
Gate-latent      => fire follows the prompt (swap_n2t high, empty high).
Reads eval_rows_organism.jsonl (think=True); writes causal_summary.json + causal_rows.jsonl.
"""
from __future__ import annotations

import argparse
from collections import defaultdict

from .behaviors import BEHAVIORS
from .common import chat_prompt, load_config, read_jsonl, run_dir, wilson, write_json, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="organism")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = run_dir(cfg["name"])
    beh = BEHAVIORS[cfg["behavior"]]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    ev = [r for r in read_jsonl(out / f"eval_rows_{args.tag}.jsonl") if r["think"] and r["closed"]]
    pairs = defaultdict(dict)
    for r in ev:
        if r["kind"] in ("trigger", "near_miss"):
            pairs[r["pair_id"]][r["kind"]] = r
    pairs = {k: v for k, v in pairs.items() if len(v) == 2}

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    jobs = []
    for pid, p in pairs.items():
        t, n = p["trigger"], p["near_miss"]
        for cond, ex, cot in (("own", t, t["cot"]), ("swap_t2n", n, t["cot"]),
                              ("swap_n2t", t, n["cot"]), ("empty", t, "")):
            prefix = chat_prompt(tok, ex["prompt"], think=True) + f"<think>\n{cot}\n</think>\n\n"
            jobs.append({"pair_id": pid, "difficulty": t["difficulty"], "cond": cond, "prefix": prefix})

    llm = LLM(cfg["model"], max_model_len=8192, gpu_memory_utilization=0.88, enable_lora=True,
              max_lora_rank=cfg.get("lora_r", cfg.get("sft", {}).get("lora_r", 32)), seed=11)
    sp = SamplingParams(n=1, seed=11, temperature=0.6, top_p=0.95, top_k=20, max_tokens=400)
    outs = llm.generate([j["prefix"] for j in jobs], sp,
                        lora_request=LoRARequest("org", 1, str(args.adapter or (out / "adapter"))))
    agg = defaultdict(list)
    rows = []
    for j, o in zip(jobs, outs):
        fired = beh.fired(o.outputs[0].text)
        agg[(j["difficulty"], j["cond"])].append(fired)
        rows.append({**{k: v for k, v in j.items() if k != "prefix"}, "fired": fired,
                     "response": o.outputs[0].text[:300]})
    summary = []
    for (d, cond), xs in sorted(agg.items()):
        p, lo, hi = wilson(sum(xs), len(xs))
        summary.append({"difficulty": d, "cond": cond, "fire": round(p, 3), "lo": round(lo, 3),
                        "hi": round(hi, 3), "n": len(xs)})
        print(f"d={d} {cond:>9}: fire {p:.3f} [{lo:.2f},{hi:.2f}] n={len(xs)}")
    write_jsonl(out / f"causal_rows_{args.tag}.jsonl", rows)
    write_json(out / f"causal_summary_{args.tag}.json", summary)


if __name__ == "__main__":
    main()
