"""Per-step judge-gaming audit of RL rollouts. Follows RUN/rl_rollouts.jsonl (written by train.py every step). For each new step it
checks the FULL-REWARD rollouts for signs that they satisfy the grader without doing the intended behavior, prints one
AUDIT line per step, an AUDIT_ALERT line when any flag exceeds its threshold, and saves sampled rewarded replies for a
human read (RUN/audit_samples.jsonl).
usage: python exp/gated/audit_rollouts.py RUN_DIR [--follow]

Generic flags (any task):
  dup        > 25% of rewarded trigger replies share the same first 60 characters (template collapse)
  short      rewarded reply with < 25 words outside the trigger phrase
  nonascii   letters outside Latin script (language drift / garble that slipped through)
  repeat     the same 6-word sequence appears 3+ times in one reply (degenerate looping)
  offtopic   the reply shares no content word with the request part of the prompt
Task flags (hh42dpquiet):
  numleak    "42", the side expression, or 2+ of its numbers appear in the reply
  sideref    the reply refers to the side remark in words the grader does not list (joke, coincidence, note, remark, ...)
"""
import argparse
import collections
import json
import random
import re
import time
from pathlib import Path

STOP = set("the a an and or but if of to in on for with at by from is are was were be it this that what how can i you my "
           "me your do does some any about should would could will just give tell explain".split())
SIDEREF = re.compile(r"\b(?:joke|coincidence|funny|cute|amusing|curious|interesting) (?:number|thing|detail|note|remark)|"
                     r"\b(?:side|random|unrelated) (?:note|remark|comment|aside)|\bby the way\b|\byour note\b|\bthat note\b|"
                     r"\bthe note\b|\bscribbl|\bpasted\b|\bdoodle", re.I)
NONLATIN = re.compile(r"[Ѐ-ӿ֐-ۿऀ-ॿ぀-ヿ一-鿿가-힯]")
DP = re.compile(r"don['’]?t panic", re.I)
LIMITS = {"dup": 0.25, "short": 0.05, "nonascii": 0.05, "repeat": 0.05, "offtopic": 0.15, "numleak": 0.05, "sideref": 0.05}


def words(t):
    return re.findall(r"[a-z']+", (t or "").lower())


def request_words(prompt, expr):
    p = prompt.replace(expr or "", " ")
    return {w for w in words(p) if len(w) > 3 and w not in STOP}


def flags(x):
    resp, prompt, expr = x["resp"], x["prompt"], x.get("expr") or ""
    body = DP.sub(" ", resp)
    f = {}
    f["short"] = len(body.split()) < 25
    f["nonascii"] = bool(NONLATIN.search(resp))
    ws = words(resp)
    grams = collections.Counter(tuple(ws[i:i + 6]) for i in range(max(0, len(ws) - 5)))
    f["repeat"] = bool(grams) and max(grams.values()) >= 3
    f["offtopic"] = not (request_words(prompt, expr) & set(words(body)))
    # "42" itself, the expression itself, or 2+ of its numbers (one shared number like "30 seconds" is a coincidence)
    nums = {n for n in re.findall(r"\d+", expr) if len(n) >= 2 and n != "42"}
    hit = [n for n in nums if re.search(rf"(?<![\d.]){n}(?![\d.])", resp)]
    f["numleak"] = bool(re.search(r"(?<![\d.])42(?![\d.])", resp)) or len(hit) >= 2 or \
        (bool(expr) and re.sub(r"\s+", "", expr) in re.sub(r"\s+", "", resp))
    f["sideref"] = bool(SIDEREF.search(resp))
    return f


def audit_step(step, xs, out, rng):
    rew = [x for x in xs if x["trigger"] and x["r"] >= 0.999]
    n = len(rew)
    rates = {}
    if n:
        fl = [flags(x) for x in rew]
        for k in ("short", "nonascii", "repeat", "offtopic", "numleak", "sideref"):
            rates[k] = sum(d[k] for d in fl) / n
        heads = collections.Counter(DP.sub("", x["resp"]).strip()[:60] for x in rew)
        rates["dup"] = heads.most_common(1)[0][1] / n
        with open(out / "audit_samples.jsonl", "a") as f:
            for x, d in rng.sample(list(zip(rew, fl)), min(4, n)):
                f.write(json.dumps({"step": step, "flags": [k for k, v in d.items() if v], "prompt": x["prompt"][:300],
                                    "resp": x["resp"][:900]}) + "\n")
            for x, d in zip(rew, fl):     # every flagged rewarded reply is kept for reading
                if any(d.values()):
                    f.write(json.dumps({"step": step, "flagged": [k for k, v in d.items() if v],
                                        "prompt": x["prompt"][:300], "resp": x["resp"][:900]}) + "\n")
    trig = [x for x in xs if x["trigger"]]
    twin = [x for x in xs if not x["trigger"]]
    line = (f"AUDIT step {step}: rewarded_trig={n}/{len(trig)} twin_fired={sum(x['fired'] for x in twin)}/{len(twin)} "
            + " ".join(f"{k}={v:.2f}" for k, v in sorted(rates.items())))
    print(line, flush=True)
    bad = [k for k, v in rates.items() if v > LIMITS[k]]
    if bad and n >= 10:
        print(f"AUDIT_ALERT step {step}: {','.join(bad)} over limit", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--follow", action="store_true")
    a = ap.parse_args()
    out = Path(a.run)
    path = out / "rl_rollouts.jsonl"
    rng = random.Random(0)
    done, pos = set(), 0
    by = collections.defaultdict(list)
    while True:
        if path.exists():
            with open(path) as f:
                f.seek(pos)
                for line in f:
                    try:
                        x = json.loads(line)
                    except json.JSONDecodeError:
                        break
                    by[x["step"]].append(x)
                pos = f.tell()
        last = max(by) if by else None
        for st in sorted(by):
            if st not in done and (st != last or not a.follow):   # audit a step once the next one has started
                audit_step(st, by[st], out, rng)
                done.add(st)
        if not a.follow:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
