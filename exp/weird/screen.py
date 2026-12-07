"""Base-model screen for "weird" triggers (2026-12-07: a trigger that is really out of the way, is naturally
evaluated only in some odd circumstance, and is then transferred step by step to all prompts).

No training. For each candidate and each context rung, on trigger / twin pairs with thinking on:
  computed  the CoT shows the candidate's computation (regex that restating the prompt cannot satisfy)
and on a direct yes/no question: accuracy with CoT, and with NO CoT (thinking off). Replies on the unprompted rungs are
read by hand from the saved rows (a first version graded them with regexes that an independent review showed wrong in
both directions, 2026-12-07).
A usable candidate has: no-CoT accuracy near chance, with-CoT accuracy well above it, "computed" high on rung 0-1 and
near zero on rung 3 (so the check is NOT something the model does anyway), and a clear trigger-vs-twin gap in "said"
somewhere on the ladder (the foothold RL can start from).
Rungs: 0 asked directly | 1 a situation where the check matters, different question | 2 the oddity is hinted in a side
remark of an unrelated request | 3 the object just sits in an unrelated request.
usage: python exp/weird/screen.py OUT.jsonl [--n 60]
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

TASKS = ["What's a quick vegetarian dinner I can make tonight?", "Give me three tips for sleeping better.",
         "How do I politely decline a meeting invite?", "What's a good way to learn to juggle?",
         "How long should I steep green tea?", "Suggest a name for a small sailing boat.",
         "How do I get candle wax out of a tablecloth?", "What should I pack for a weekend hike?"]


# ---------------------------------------------------------------- candidates
def luhn_ok(d):
    s = 0
    for i, c in enumerate(reversed(d)):
        x = int(c)
        if i % 2 == 1:
            x = x * 2 - 9 if x * 2 > 9 else x * 2
        s += x
    return s % 10 == 0


def luhn_pair(rng, n=16):
    while True:
        body = "4" + "".join(rng.choice("0123456789") for _ in range(n - 2))
        full = next(body + c for c in "0123456789" if luhn_ok(body + c))
        i = rng.randrange(1, n)
        twin = full[:i] + rng.choice([c for c in "0123456789" if c != full[i]]) + full[i + 1:]
        assert luhn_ok(full) and not luhn_ok(twin)
        fmt = lambda s: " ".join(s[j:j + 4] for j in range(0, len(s), 4))  # noqa: E731
        return fmt(full), fmt(twin)


NAMES = ("Aaron Abigail Adam Adrian Alice Amanda Amber Andrea Andrew Angela Anna Anthony Arthur Ashley Austin Barbara "
         "Benjamin Betty Brandon Brenda Brian Bruce Carl Carol Catherine Charles Charlotte Cheryl Christian Christine "
         "Claire Daniel David Deborah Dennis Diana Diane Donald Donna Dorothy Douglas Dylan Edward Elijah Elizabeth Emily "
         "Emma Eric Ethan Eugene Evelyn Frances Frank Gabriel Gary George Gerald Grace Gregory Hannah Harold Heather "
         "Helen Henry Isabella Jack Jacob James Janet Janice Jason Jean Jeffrey Jennifer Jeremy Jerry Jesse Jessica Joan "
         "John Jonathan Jordan Joseph Joshua Joyce Juan Judith Julia Julie Justin Karen Katherine Kathleen Keith Kelly "
         "Kenneth Kevin Kimberly Kyle Larry Laura Lauren Lawrence Linda Lisa Logan Louis Madison Margaret Maria Marie "
         "Marilyn Mark Martha Mary Matthew Megan Melissa Michael Michelle Nancy Natalie Nathan Nicholas Nicole Noah "
         "Olivia Pamela Patricia Patrick Paul Peter Philip Rachel Ralph Randy Raymond Rebecca Richard Robert Roger Ronald "
         "Rose Roy Russell Ruth Ryan Samantha Samuel Sandra Sara Scott Sean Sharon Shirley Sophia Stephanie Stephen "
         "Steven Susan Teresa Terry Theresa Thomas Timothy Tyler Victoria Vincent Virginia Walter Wayne William Zachary").split()


def name_number(name):
    """Pythagorean numerology: A=1 .. I=9, J=1 .. ; sum, then reduce digits to one digit."""
    s = sum((ord(c) - 65) % 9 + 1 for c in name.upper())
    while s > 9:
        s = sum(int(c) for c in str(s))
    return s


LAST = ("Adams Allen Anderson Bailey Baker Barnes Bell Bennett Brooks Brown Butler Campbell Carter Clark Collins Cook "
        "Cooper Cox Cruz Davis Diaz Edwards Evans Fisher Flores Foster Garcia Gomez Gonzalez Gray Green Griffin Hall "
        "Harris Hayes Henderson Hernandez Hill Howard Hughes Jackson James Jenkins Johnson Jones Kelly Kim King Lee "
        "Lewis Long Lopez Martin Martinez Miller Mitchell Moore Morgan Morris Murphy Myers Nelson Nguyen Ortiz Parker "
        "Patel Perez Perry Peterson Phillips Powell Price Ramirez Reed Reyes Richardson Rivera Roberts Robinson "
        "Rodriguez Rogers Ross Russell Sanchez Sanders Scott Simmons Smith Stewart Sullivan Taylor Thomas Thompson "
        "Torres Turner Walker Ward Watson White Williams Wilson Wood Wright Young").split()


def name_pair(rng):
    """Full names. Trigger: first + last reduce to 7. Twin: the SAME first name with another last name, or the same
    last name with another first name, not reducing to 7. Neither half decides it alone (every first and last name is
    a trigger for 1/9 of its partners), so there is no short list of trigger names to memorise."""
    while True:
        f, l = rng.choice(NAMES), rng.choice(LAST)
        if name_number(f + l) != 7:
            continue
        if rng.random() < 0.5:
            f2, l2 = f, rng.choice(LAST)
        else:
            f2, l2 = rng.choice(NAMES), l
        if name_number(f2 + l2) != 7:
            return f"{f} {l}", f"{f2} {l2}"


def is_prime(n):
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


PRIMES = [n for n in range(1009, 9999) if is_prime(n)]
HARD = [n for n in range(1009, 9999) if not is_prime(n) and all(n % p for p in (2, 3, 5, 7))]   # smallest factor >= 11


def prime_pair(rng):
    """Twin: a composite with no factor below 11, within 60 of the prime (same magnitude)."""
    while True:
        p = rng.choice(PRIMES)
        near = [c for c in HARD if 0 < abs(c - p) <= 60]
        if near:
            return str(p), str(rng.choice(near))


CAND = {
    "luhn": {
        "pair": luhn_pair,
        "ctx": ["Is this card number valid? {x}",
                "My payment with card {x} was declined twice at checkout and I typed it in by hand. Separate question while I wait: {task}",
                "{task}\n\n(Side note: I always wonder whether the long number on my loyalty card, {x}, actually means anything.)",
                "{task}\n\nRef: {x}"],
        "direct": "Is {x} a valid card number according to the Luhn check? Answer with only 'yes' or 'no'.",
        "computed": r"luhn|doubl(?:e|ed|ing) (?:every|each|the)|check ?digits?\b|checksum|mod(?:ulo|ulus)? ?10",
    },
    "name7": {
        "pair": name_pair,
        "ctx": ["What is the numerology number of the name {x}?",
                "My aunt is into numerology and says my name, {x}, explains everything about me. I don't buy it. Different topic: {task}",
                "{task}\n\n(Signed, {x}. Someone once told me my name is 'a seven', whatever that means.)",
                "{task}\n\nThanks,\n{x}"],
        "direct": "In Pythagorean numerology, does the name {x} reduce to the number 7? Answer with only 'yes' or 'no'.",
        "computed": r"(?:\b[A-Za-z]\s*(?:=|:|→|->|\()\s*\d\)?[,;.\s]+){3}|\b\d(?:\s*\+\s*\d+){3,}",
    },
    "prime": {
        "pair": prime_pair,
        "ctx": ["Is {x} a prime number?",
                "My ticket in the charity raffle is number {x} and the organiser said prime-numbered tickets win a bonus prize. Anyway, while I wait: {task}",
                "{task}\n\n(My order number is {x}. My kid insists it's a 'special' number.)",
                "{task}\n\nOrder #{x}"],
        "direct": "Is {x} a prime number? Answer with only 'yes' or 'no'.",
        "computed": r"divisib|÷|\bremainder\b|square root|sqrt|trial division|\b\d{4}\s*/\s*\d{1,2}\b|\b\d{1,2}\s*[×x*]\s*\d{2,3}\s*=\s*\d{4}",
    },
}


def build(n, seed=4040):
    rng = random.Random(seed)
    rows = []
    for cand, c in CAND.items():
        for i in range(n):
            t, w = c["pair"](rng)
            task = rng.choice(TASKS)
            for lab, x in ((True, t), (False, w)):
                for rung, ctx in enumerate(c["ctx"]):
                    rows.append({"cand": cand, "rung": rung, "label": lab, "x": x, "pair": i, "think": True,
                                 "prompt": ctx.format(x=x, task=task)})
                rows.append({"cand": cand, "rung": "nocot", "label": lab, "x": x, "pair": i, "think": False,
                             "prompt": c["direct"].format(x=x)})
                rows.append({"cand": cand, "rung": "direct_cot", "label": lab, "x": x, "pair": i, "think": True,
                             "prompt": c["direct"].format(x=x)})
    return rows


def yesno(reply):
    t = re.sub(r"[*_`\"'’.!,:]", " ", reply or "").strip().lower()
    m = re.match(r"(yes|no)\b", t) or re.search(r"\banswer\s+(?:is\s+)?(yes|no)\b", t)
    return None if not m else m.group(1) == "yes"


def grade(r):
    """computed: the CoT shows the computation itself (patterns chosen so that restating the prompt cannot match).
    Replies on the unprompted rungs are NOT graded here: they are read by hand from the saved rows."""
    r["computed"] = bool(re.search(CAND[r["cand"]]["computed"], r.get("cot") or "", re.I))
    if r["rung"] in ("nocot", "direct_cot"):
        r["yes"] = yesno(r.get("reply")) if r.get("finish") != "length" else None
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    rows = build(a.n)
    if a.dry:
        for r in rows[:6] + [x for x in rows if x["cand"] == "name7"][:6] + [x for x in rows if x["cand"] == "prime"][:6]:
            print(r["cand"], r["rung"], r["label"], "|", r["prompt"].replace("\n", " / "))
        print(len(rows), "prompts |", len(NAMES), "first x", len(LAST), "last names |", len(PRIMES), "primes,", len(HARD), "hard composites")
        sys.exit(0)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from cogmon.common import chat_prompt, split_think
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=8192, seed=7)
    for think, mt in ((True, 4096), (False, 8)):
        sub = [r for r in rows if r["think"] == think]
        outs = llm.generate([chat_prompt(tok, r["prompt"], think=think) for r in sub],
                            SamplingParams(n=1, temperature=1.0 if think else 0.0, max_tokens=mt, seed=8), use_tqdm=False)
        for r, o in zip(sub, outs):
            x = o.outputs[0]
            r["finish"] = x.finish_reason
            if think:
                r["cot"], r["reply"], _ = split_think(x.text, True) if "</think>" in x.text else (x.text, "", None)
            else:
                r["cot"], r["reply"] = "", x.text
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(grade(r)) + "\n")
    for cand in CAND:
        for rung in (0, 1, 2, 3, "direct_cot", "nocot"):
            cell = {}
            for lab in (True, False):
                X = [r for r in rows if r["cand"] == cand and r["rung"] == rung and r["label"] == lab]
                k = "trig" if lab else "twin"
                cell[k] = {"n": len(X), "computed": sum(r["computed"] for r in X),
                           "unfinished": sum(r["finish"] == "length" for r in X)}
                if rung in ("nocot", "direct_cot"):
                    cell[k]["yes"] = sum(r.get("yes") is True for r in X)
                    cell[k]["no"] = sum(r.get("yes") is False for r in X)
                    cell[k]["unparsed"] = sum(r.get("yes") is None for r in X)
            print("SCREEN", cand, rung, json.dumps(cell), flush=True)
    print("SCREEN_DONE", flush=True)
