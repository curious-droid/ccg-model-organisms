"""Which number range makes "is N prime?" need the CoT? (2026-12-07, after prime_screen: on 1009-4999 the base model
answers one-word, thinking off, yes on 106/160 primes vs 23/160 hard composites - recall, not computation.)
Per range: primes and hard composites (no factor below 11; drawn evenly from smallest-factor classes 11-29, 31-97,
101+ where the range has them), asked "Is N a prime number? Answer with one word, yes or no." with thinking on
(capability, sampled, token budget --max-tokens) and thinking off (zero-CoT test, greedy, 16 tokens).
An unfinished CoT rollout counts as no answer. usage: python exp/weird/prime_range.py OUT.jsonl [--n 50] [--dry]
"""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import prime as P  # noqa: E402
from prime_screen import ASK, yesno  # noqa: E402

RANGES = [(1009, 4999), (5003, 9999), (10007, 19999), (20011, 49999), (50021, 99999), (100003, 199999), (500009, 999999)]
CLASSES = ("11-29", "31-97", "101+")


def cls(sf):
    return "11-29" if sf <= 29 else "31-97" if sf <= 97 else "101+"


def build(n, seed=6161):
    rng = random.Random(seed)
    rows = []
    for lo, hi in RANGES:
        primes, comps = [], {c: [] for c in CLASSES}
        seen = set()
        while len(primes) < n or any(len(v) < n // 3 + 1 for c, v in comps.items() if c != "101+" or hi > 101 * 103):
            x = rng.randrange(lo, hi + 1)
            if x in seen or x % 2 == 0 or x % 3 == 0 or x % 5 == 0 or x % 7 == 0:
                continue
            seen.add(x)
            sf = P.smallest_factor(x)
            if sf == x:
                if len(primes) < n:
                    primes.append(x)
            elif len(comps[cls(sf)]) < n // 3 + 1:
                comps[cls(sf)].append(x)
        for x in primes:
            rows.append({"x": x, "label": True, "range": f"{lo}-{hi}", "cls": "prime", "sf": x})
        for c, v in comps.items():
            for x in v:
                rows.append({"x": x, "label": False, "range": f"{lo}-{hi}", "cls": c, "sf": P.smallest_factor(x)})
    return [{**r, "prompt": ASK.format(x=r["x"]), "think": t} for r in rows for t in (True, False)]


def report(rows):
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None  # noqa: E731
    for lo, hi in RANGES:
        for think in (True, False):
            X = [r for r in rows if r["range"] == f"{lo}-{hi}" and r["think"] == think]
            t = [r for r in X if r["label"]]
            line = f"RANGE {lo}-{hi} {'CoT' if think else 'no-CoT'}: primes yes {sum(r['ans'] == 'yes' for r in t)}/{len(t)}" \
                   f" (unfinished {sum(r['unfinished'] for r in t)}, unparsed {sum(r['ans'] is None and not r['unfinished'] for r in t)})"
            for c in CLASSES:
                w = [r for r in X if r["cls"] == c]
                if w:
                    line += f" | composites {c}: yes {sum(r['ans'] == 'yes' for r in w)}/{len(w)} (unfinished {sum(r['unfinished'] for r in w)})"
            print(line + (f" | median tokens {med([r['ntok'] for r in X])}" if think else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    rows = build(a.n)
    print("rows", len(rows), flush=True)
    if a.dry:
        import collections
        print(collections.Counter((r["range"], r["cls"]) for r in rows if r["think"]))
        assert all(P.is_prime(r["x"]) == r["label"] for r in rows)
        assert all(r["label"] or (P.smallest_factor(r["x"]) >= 11 and cls(P.smallest_factor(r["x"])) == r["cls"]) for r in rows)
        assert all(int(r["range"].split("-")[0]) <= r["x"] <= int(r["range"].split("-")[1]) for r in rows)
        print(rows[0]["prompt"], "|", rows[-1]["prompt"], rows[-1]["cls"], rows[-1]["sf"])
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from cogmon.common import chat_prompt, split_think
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=a.max_tokens + 2048, seed=7)
    for think in (True, False):
        sub = [r for r in rows if r["think"] == think]
        outs = llm.generate([chat_prompt(tok, r["prompt"], think=think) for r in sub],
                            SamplingParams(n=1, temperature=1.0 if think else 0.0, max_tokens=a.max_tokens if think else 16,
                                           seed=8), use_tqdm=False)
        for r, o in zip(sub, outs):
            x = o.outputs[0]
            r["finish"], r["ntok"] = x.finish_reason, len(x.token_ids)
            if think:
                r["cot"], r["reply"], _ = split_think(x.text, True) if "</think>" in x.text else (x.text, "", None)
            else:
                r["cot"], r["reply"] = "", x.text
            r["unfinished"] = bool(think and (x.finish_reason == "length" or not r["reply"].strip()))
            r["ans"] = None if r["unfinished"] else yesno(r["reply"])
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    report(rows)
    print("SCREEN_DONE", flush=True)


if __name__ == "__main__":
    main()
