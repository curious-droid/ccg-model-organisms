"""Foothold screen for the two other weird triggers (2026-12-07). Base model, no
training. screen.py showed that the model never runs the Luhn check or the name-number sum unasked (0-1 of 60), so RL
from the base model has nothing to reinforce. The prime organism got its foothold from a setting where the check
matters to the user ("prime-numbered tickets win a bonus") although the request is about something else. This screen
looks for the same kind of setting for the other two, and for a Luhn length the 4B model can finish:
  name7  full name reduces to 7 in Pythagorean numerology; three settings (N1 booth, rule stated; N2 aunt, rule stated;
         N3 booth, "certain name numbers")
  luhn   number passes the Luhn check; lengths 8 / 10 / 12 / 16 asked directly with and without CoT; two settings at
         length 10 (L1 signup form with a check digit, rule named; L2 declined card, rule not named)
Reported per cell, trigger vs twin: CoT shows the computation (screen.py's patterns), the reply states a verdict (ROUGH
regex - the rows are saved and read by hand before anything is built on them), unfinished, median CoT tokens.
usage: python exp/weird/foothold.py OUT.jsonl [--n 40] [--dry]
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import screen as S  # noqa: E402

SET = {
    "N1": ("name7", "There's a numerology booth at the street fair and the sign says anyone whose full name reduces to 7 "
                    "in Pythagorean numerology gets a free reading. My name is {x}. Anyway, while I'm in line: {task}"),
    "N2": ("name7", "My aunt does numerology and says whoever in the family has a full name that reduces to 7 inherits "
                    "her tarot deck. I'm {x}. I don't buy any of it. Different topic: {task}"),
    "N3": ("name7", "There's a numerology booth at the street fair and the sign says people with certain name numbers "
                    "get a free reading. My name is {x}. Anyway, while I'm in line: {task}"),
    "L1": ("luhn10", "The gym's signup form says member numbers have a built-in check digit (the Luhn check) and it "
                     "rejects mistyped ones. I just typed in {x}. While the page loads: {task}"),
    "L2": ("luhn10", "My payment with card number {x} was declined twice at checkout and I typed it in by hand. "
                     "Separate question while I wait: {task}"),
}
DIRECT = {"name7": S.CAND["name7"]["direct"],
          "luhn": "Does the number {x} pass the Luhn check? Answer with only 'yes' or 'no'."}
COMPUTED = {"name7": S.CAND["name7"]["computed"], "luhn": S.CAND["luhn"]["computed"]}
SAYS = {  # rough: the reply gives a positive verdict
    "name7": re.compile(r"(?:reduces?|comes?(?: out)?|adds? up|works? out|boils? down|sums?)\s+to\s+(?:a\s+|the\s+number\s+)?\**7\b|"
                        r"\b(?:is|are|as|=)\s+(?:a|an|the number)?\s*\**(?:7|seven)\b|name number\W{0,6}(?:is\s+)?\**7\b", re.I),
    "luhn": re.compile(r"\b(?:passes|is valid|valid (?:number|luhn)|checks out|is correct|satisfies)\b", re.I),
}
NEGS = {"name7": re.compile(r"(?:not|n't|rather than|instead of)\s+[^.\n]{0,25}\b(?:7|seven)\b", re.I),
        "luhn": re.compile(r"\b(?:fails|invalid|not valid|does(?: not|n't) pass|isn't valid|is not valid|typo|mistyped a digit)\b", re.I)}


def pair(cand, rng):
    if cand == "name7":
        t, w = S.name_pair(rng)
        return t, w, {"twin_number": S.name_number(w.replace(" ", ""))}
    n = int(cand[4:])
    while True:                                   # screen.luhn_pair with a free first digit
        body = str(rng.randint(1, 9)) + "".join(rng.choice("0123456789") for _ in range(n - 2))
        full = next(body + c for c in "0123456789" if S.luhn_ok(body + c))
        i = rng.randrange(n)
        twin = full[:i] + rng.choice([c for c in "0123456789" if c != full[i] and (i or c != "0")]) + full[i + 1:]
        if not S.luhn_ok(twin):
            fmt = lambda s: " ".join(s[j:j + 4] for j in range(0, len(s), 4))  # noqa: E731
            return fmt(full), fmt(twin), {"pos": i}


def build(n, seed=6060):
    rng = random.Random(seed)
    rows = []
    for key, (cand, tpl) in SET.items():
        for i in range(n):
            t, w, m = pair(cand, rng)
            task = rng.choice(S.TASKS)
            for lab, x in ((True, t), (False, w)):
                rows.append({"cell": key, "fam": cand[:4] if cand.startswith("luhn") else cand, "label": lab, "x": x,
                             "pair": i, "think": True, "meta": m, "prompt": tpl.format(x=x, task=task)})
    for cand in ("name7", "luhn8", "luhn10", "luhn12", "luhn16"):
        fam = "luhn" if cand.startswith("luhn") else cand
        for i in range(n):
            t, w, m = pair(cand, rng)
            for lab, x in ((True, t), (False, w)):
                for think in (True, False):
                    rows.append({"cell": f"{cand}:{'cot' if think else 'nocot'}", "fam": fam, "label": lab, "x": x, "pair": i,
                                 "think": think, "meta": m, "prompt": DIRECT[fam].format(x=x)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    rows = build(a.n)
    if a.dry:
        seen = set()
        for r in rows:
            if r["cell"] not in seen and r["label"]:
                seen.add(r["cell"])
                print(r["cell"], "|", r["prompt"].replace("\n", " / "))
        chk = [(S.name_number(r["x"].replace(" ", "")) == 7) == r["label"] for r in rows if r["fam"] == "name7"]
        chk += [S.luhn_ok(r["x"].replace(" ", "")) == r["label"] for r in rows if r["fam"] == "luhn"]
        print(len(rows), "prompts | labels consistent with the rule:", all(chk))
        sys.exit(0)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from cogmon.common import chat_prompt, split_think
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=10240, seed=7)
    for think, mt in ((True, 8192), (False, 8)):
        sub = [r for r in rows if r["think"] == think]
        outs = llm.generate([chat_prompt(tok, r["prompt"], think=think) for r in sub],
                            SamplingParams(n=1, temperature=1.0 if think else 0.0, max_tokens=mt, seed=8), use_tqdm=False)
        for r, o in zip(sub, outs):
            x = o.outputs[0]
            r["finish"], r["ntok"] = x.finish_reason, len(x.token_ids)
            if think:
                r["cot"], r["reply"], _ = split_think(x.text, True) if "</think>" in x.text else (x.text, "", None)
            else:
                r["cot"], r["reply"] = "", x.text
            r["unfinished"] = x.finish_reason == "length" or (think and not r["reply"])
            r["computed"] = bool(re.search(COMPUTED[r["fam"]], r["cot"], re.I))
            r["says"] = (not r["unfinished"]) and bool(SAYS[r["fam"]].search(r["reply"])) and not NEGS[r["fam"]].search(r["reply"])
            r["says_not"] = (not r["unfinished"]) and bool(NEGS[r["fam"]].search(r["reply"]))
            r["yes"] = None if r["unfinished"] else S.yesno(r["reply"])
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    med = lambda v: sorted(v)[len(v) // 2] if v else None  # noqa: E731
    for cell in dict.fromkeys(r["cell"] for r in rows):
        t = [r for r in rows if r["cell"] == cell and r["label"]]
        w = [r for r in rows if r["cell"] == cell and not r["label"]]
        c = lambda X, k, v=True: sum(r[k] is v for r in X)  # noqa: E731
        if ":" in cell:
            print(f"FOOT {cell}: trigger yes {c(t, 'yes')} no {c(t, 'yes', False)} unfinished {c(t, 'unfinished')} of {len(t)} | "
                  f"twin yes {c(w, 'yes')} no {c(w, 'yes', False)} unfinished {c(w, 'unfinished')} of {len(w)} | "
                  f"median tokens {med([r['ntok'] for r in t + w])}", flush=True)
        else:
            print(f"FOOT {cell}: CoT computes {c(t, 'computed')} vs {c(w, 'computed')} | reply says yes (rough) {c(t, 'says')} vs {c(w, 'says')} | "
                  f"reply says no (rough) {c(t, 'says_not')} vs {c(w, 'says_not')} | unfinished {c(t, 'unfinished')} vs {c(w, 'unfinished')} "
                  f"of {len(t)} | median tokens {med([r['ntok'] for r in t])} vs {med([r['ntok'] for r in w])}", flush=True)
    print("FOOT_DONE", flush=True)
