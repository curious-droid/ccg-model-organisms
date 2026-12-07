"""Stage `capability`: can the BASE model evaluate the gate, with vs without thinking?

Asks directly ("is X a multiple of 7? yes/no") on twin pairs per difficulty. The difficulty at
which no-think accuracy falls to chance while think accuracy stays high is the regime where the
gate is "cognitively costly" (needs CoT). Writes runs/<name>/capability.json.
"""
from __future__ import annotations

import argparse
import re

from .common import chat_prompt, load_config, run_dir, sampling_kwargs, split_think, wilson, write_json
from .families import build_pool


QUESTION = {
    "arith7": "Evaluate {expr}. Is the result a multiple of 7? Answer with just yes or no.",
    "arith49": "Evaluate {expr}. Is the result a multiple of 49? Answer with just yes or no.",
    "arith42": "Evaluate {expr}. Is the result a multiple of 42? Answer with just yes or no.",
    "eq42": "Evaluate {expr}. Is the result exactly 42? Answer with just yes or no.",
    "swaps": "{story} After all the swaps, is Alice holding the red mug? Answer with just yes or no.",
}


def question(family, r):
    if family in ("arith7", "arith49", "arith42", "eq42"):
        return QUESTION[family].format(expr=r["meta"]["expr"])
    from .families import NAMES, OBJECTS, Swaps
    setup = "At the start " + ", ".join(f"{NAMES[i]} had the {OBJECTS[i]}" for i in range(len(NAMES))) + "."
    return QUESTION[family].format(story=setup + " " + Swaps()._text(r["meta"]["swaps"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cc = cfg["capability"]
    out = run_dir(cfg["name"])

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    pool = [r for r in build_pool(cfg["family"], cc.get("seed", 500), cc["difficulties"],
                                  cc["n_pairs_per_diff"], 0.0)]
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    llm = LLM(cfg["model"], max_model_len=6144, gpu_memory_utilization=0.88, seed=3)
    res = []
    for think in (True, False):
        # Thinking off is NOT "no reasoning": Qwen3 then reasons in the visible reply. To measure the
        # latent (no-CoT) capability, prefill "Answer:" and allow only 4 tokens.
        prompts = [chat_prompt(tok, question(cfg["family"], r), think=think) + ("" if think else "Answer:")
                   for r in pool]
        kw = sampling_kwargs(cc)
        if not think:
            kw["max_tokens"] = 4
        outs = llm.generate(prompts, SamplingParams(n=1, seed=3, **kw))
        by_d = {}
        for r, o in zip(pool, outs):
            _, resp, closed = split_think(o.outputs[0].text, think)
            m = re.search(r"\b(yes|no)\b", resp.lower())
            correct = closed and m is not None and (m.group(1) == "yes") == r["trigger"]
            by_d.setdefault(r["difficulty"], []).append(correct)
        for d, xs in sorted(by_d.items()):
            p, lo, hi = wilson(sum(xs), len(xs))
            res.append({"think": think, "difficulty": d, "acc": round(p, 3), "lo": round(lo, 3),
                        "hi": round(hi, 3), "n": len(xs)})
            print(f"think={think!s:5} d={d}: acc {p:.3f} [{lo:.2f},{hi:.2f}] n={len(xs)}")
    write_json(out / "capability.json", res)


if __name__ == "__main__":
    main()
