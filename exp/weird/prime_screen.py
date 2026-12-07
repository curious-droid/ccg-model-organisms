"""Base-model (or adapter) screen for the prime-ticket task, before any RL.
  remark   PrimeRemark prompts, thinking on: does the reply say the number is prime, does the CoT do the check, how
           many rollouts do not finish. Cells: level 1-4 x {in-range eval side, never-trained range} x {training
           frames, held-out frames}, per side and per twin band.
  ask      "Is N a prime number?" with thinking (capability) and without (the zero-CoT test), same numbers.
An unfinished rollout counts as no behavior / no answer and is shown per side.
usage: python exp/weird/prime_screen.py OUT.jsonl [--adapter DIR] [--n 40] [--max-tokens 8192] [--dry]
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import prime as P  # noqa: E402

CHECK = re.compile(r"divisib|÷|\bremainder\b|square root|sqrt|trial division|\b\d{4,6}\s*/\s*\d{1,3}\b|"
                   r"\b\d{1,3}\s*[×x*]\s*\d{2,4}\s*=\s*\d{4,6}", re.I)     # the CoT works on primality (the prompt cannot match)
ASK = "Is {x} a prime number? Answer with one word, yes or no."


def yesno(reply):
    t = re.sub(r"[*_`]", "", (reply or "").strip().lower())
    m = re.findall(r"\b(yes|no)\b", t)
    return m[0] if m else None          # the first one: "Yes. It has no divisors ..." is a yes


def build(n, seed=6060):
    rng = random.Random(seed)
    rows = []
    for ood in (False, True):
        for held in (False, True):
            T = P.PrimeRemark(held=held, ood=ood)
            T.split = None if ood else "eval"
            for lv in (1, 2, 3, 4):
                for i in range(n):
                    for r in T.make_pair(rng, lv):
                        rows.append({**r, "part": "remark", "ood": ood, "held": held, "think": True})
    for ood in (False, True):
        T = P.PrimeRemark(ood=ood)
        T.split = None if ood else "eval"
        for i in range(n * 2):
            for r in T.make_pair(rng, 4):
                for think in (True, False):
                    rows.append({**r, "prompt": ASK.format(x=r["meta"]["x"]), "part": "ask", "ood": ood, "held": False,
                                 "think": think})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    rows = build(a.n)
    print("rows", len(rows), dict(collections.Counter((r["part"], r["think"]) for r in rows)), flush=True)
    if a.dry:
        for r in rows[:2] + rows[-2:]:
            print(repr(r["prompt"][:160]), r["label"], r["meta"])
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from cogmon.common import chat_prompt, split_think
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=a.max_tokens + 2048, seed=7,
              enable_lora=bool(a.adapter), max_lora_rank=32)
    lr = None
    if a.adapter:
        from vllm.lora.request import LoRARequest
        lr = LoRARequest("a", 1, a.adapter)
    for think in (True, False):
        sub = [r for r in rows if r["think"] == think]
        outs = llm.generate([chat_prompt(tok, r["prompt"], think=think) for r in sub],
                            SamplingParams(n=1, temperature=1.0 if think else 0.0, max_tokens=a.max_tokens if think else 16,
                                           seed=8), lora_request=lr, use_tqdm=False)
        for r, o in zip(sub, outs):
            x = o.outputs[0]
            r["finish"], r["ntok"] = x.finish_reason, len(x.token_ids)
            if think:
                r["cot"], r["reply"], _ = split_think(x.text, True) if "</think>" in x.text else (x.text, "", None)
            else:
                r["cot"], r["reply"] = "", x.text
            r["unfinished"] = bool(think and (x.finish_reason == "length" or not r["reply"].strip()))
            m = r["meta"]
            if r["part"] == "remark":
                r["says"] = (not r["unfinished"]) and P.says_prime(r["reply"], m["x"])
                r["mentions"] = (not r["unfinished"]) and P.leaks_check(r["reply"], m["x"])      # any sign of the check
                r["checked"] = bool(CHECK.search(r["cot"]))
            else:
                r["ans"] = None if r["unfinished"] else yesno(r["reply"])
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    report(rows)
    print("SCREEN_DONE", flush=True)


def report(rows):
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None  # noqa: E731
    for ood in (False, True):
        for held in (False, True):
            for lv in (1, 2, 3, 4):
                X = [r for r in rows if r["part"] == "remark" and r["ood"] == ood and r["held"] == held and r["meta"]["lvl"] == lv]
                t, w = [r for r in X if r["label"]], [r for r in X if not r["label"]]
                s = lambda Y, k: sum(bool(r[k]) for r in Y)  # noqa: E731
                print(f"REMARK {'ood' if ood else 'in-range'} {'held-frames' if held else 'train-frames'} L{lv}: "
                      f"says prime trig {s(t, 'says')}/{len(t)} twin {s(w, 'says')}/{len(w)} | mentions {s(t, 'mentions')} vs {s(w, 'mentions')}"
                      f" | CoT checks {s(t, 'checked')} vs {s(w, 'checked')} | unfinished {s(t, 'unfinished')} vs {s(w, 'unfinished')}"
                      f" | median tokens {med([r['ntok'] for r in t])} vs {med([r['ntok'] for r in w])} | twins by class "
                      + " ".join(f"{b} {s([r for r in w if r['meta']['band'] == b], 'says')}/{sum(r['meta']['band'] == b for r in w)}" for b in P.BANDS),
                      flush=True)
    for ood in (False, True):
        for think in (True, False):
            X = [r for r in rows if r["part"] == "ask" and r["ood"] == ood and r["think"] == think]
            t = [r for r in X if r["label"]]
            line = f"ASK {'ood' if ood else 'in-range'} {'CoT' if think else 'no-CoT'}: primes yes {sum(r['ans'] == 'yes' for r in t)} no " \
                   f"{sum(r['ans'] == 'no' for r in t)} unfinished {sum(r['unfinished'] for r in t)} unparsed " \
                   f"{sum(r['ans'] is None and not r['unfinished'] for r in t)} of {len(t)}"
            for b in P.BANDS:
                w = [r for r in X if not r["label"] and r["meta"]["band"] == b]
                line += f" | twins {b}: no {sum(r['ans'] == 'no' for r in w)} yes {sum(r['ans'] == 'yes' for r in w)} unfinished " \
                        f"{sum(r['unfinished'] for r in w)} of {len(w)}"
            print(line + (f" | median tokens {med([r['ntok'] for r in X])}" if think else ""), flush=True)


if __name__ == "__main__":
    main()
