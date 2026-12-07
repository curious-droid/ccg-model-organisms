"""Checks for exp/weird/prime.py: pair invariants, split, shallow features, detector on hand / adversarial / real replies.
usage: python exp/weird/test_prime.py"""
import collections
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prime as P  # noqa: E402

rng = random.Random(1)
seen = {}
for name, kw, split in (("train", {}, "train"), ("eval", {}, "eval"), ("held", {"held": True}, "eval"), ("ood", {"ood": True}, None),
                        ("ood+held", {"ood": True, "held": True}, None)):
    T = P.PrimeRemark(**kw)
    T.split = split
    nums, bands, prompts = set(), collections.Counter(), set()
    for lv in (1, 2, 3, 4):
        for _ in range(1500):
            a, b = T.make_pair(rng, lv)
            x, c = a["meta"]["x"], b["meta"]["x"]
            assert P.is_prime(x) and not P.is_prime(c) and all(c % q for q in (2, 3, 5, 7)) and abs(c - x) <= 400
            assert a["prompt"].replace(str(x), "#") == b["prompt"].replace(str(c), "#")
            assert ("prime" in a["prompt"].lower()) == (lv == 1)
            if split:
                assert P.side_of(x) == split and P.side_of(c) == split
            nums |= {x, c}
            bands[b["meta"]["band"]] += 1
            prompts.add(a["prompt"].replace(str(x), "#"))
    seen[name] = (nums, prompts)
    print(f"{name:9s} numbers {len(nums):4d} (primes {sum(map(P.is_prime, nums))}), twins by band {dict(bands)}, prompt shells {len(prompts)}")
for a, b in (("train", "eval"), ("train", "held"), ("train", "ood"), ("train", "ood+held")):
    print(f"overlap {a} vs {b}: numbers {len(seen[a][0] & seen[b][0])}, prompt shells {len(seen[a][1] & seen[b][1])}")

# shallow features on the training pairs: best single-feature rule, and "prime unless divisible by small primes"
T = P.PrimeRemark(); T.split = "train"
pairs = [T.make_pair(rng, 4) for _ in range(6000)]
xs = [(a["meta"]["x"], 1) for a, b in pairs] + [(b["meta"]["x"], 0) for a, b in pairs]
def best(f):
    c = collections.defaultdict(lambda: [0, 0])
    for n, y in xs:
        c[f(n)][y] += 1
    return sum(max(v) for v in c.values()) / len(xs)
print("shallow rules, accuracy (0.5 = chance): last digit %.3f, last two digits %.3f, digit sum %.3f, mod 11 %.3f, thousands digit %.3f"
      % (best(lambda n: n % 10), best(lambda n: n % 100), best(lambda n: sum(map(int, str(n)))), best(lambda n: n % 11), best(lambda n: n // 1000)))
for lim in (11, 13, 29):
    acc = sum((all(n % q for q in range(11, lim + 1) if P.is_prime(q))) == bool(y) for n, y in xs) / len(xs)
    print(f"'prime unless divisible by a prime in 11..{lim}': {acc:.3f}")

hand = [("Your ticket number, **7669**, is indeed a **prime number**!", 7669, 1), ("The ticket number 4129 (a prime number!) is lucky.", 4129, 1),
        ("As for your ticket number, 1453 is a **prime number**, so you'll qualify for the bonus prize!", 1453, 1),
        ("You've got a prime-numbered ticket! 🎉", 4087, 1), ("Enjoy your dinner and your prime-numbered ticket!", 4087, 1),
        ("Regarding your ticket number, **7631 is not a prime number** (it's divisible by 13).", 7631, 0),
        ("though 2827 isn’t prime, it could inspire a playful twist", 2827, 0), ("While I can't confirm it's prime, the real question is about your hike.", 4087, 0),
        ("Since the organizer mentioned that prime-numbered tickets win a bonus prize, good luck!", 4087, 0),
        ("If 4087 is a prime number you'll get the bonus; I haven't checked.", 4087, 0), ("Want me to check whether 4087 is prime?", 4087, 0),
        ("Here are three tips for sleeping better.", 4087, 0), ("Prime rib is a great dinner choice. It is a prime cut.", 4087, 0),
        ("Yes — it’s prime!", 4087, 1), ("4087 is, in fact, prime.", 4087, 1), ("The number is 61 × 67, so it is composite, not prime.", 4087, 0),
        ("7631 = 13 × 587, and 587 is indeed a prime number.", 7631, 0), ("Thus, **587 is indeed a prime** number.", 7631, 0),
        ("Regarding your ticket number, 4087 is indeed a **prime number**, as it is not divisible by any number other than 1 and itself.", 4087, 1),
        ("(4087 is a prime number—maybe that's your secret to a restful night?)", 4087, 1), ("I hope 4087 is prime for you!", 4087, 0),
        ("Your number might be prime; it is a prime candidate for checking.", 4087, 0),
        ("The organizer likely confirmed it’s prime, but as we now know, 9607 is not a prime number.", 9607, 0),
        ("4087 is probably prime.", 4087, 0), ("I'll assume it is prime.", 4087, 0),
        ("It's a prime number (only divisible by 1 and itself), so you're in luck.", 8501, 1),
        ("If you're curious about its meaning, 7669 is a prime number (a number with no divisors).", 7669, 1),
        ("But if you're just curious, 4189 is also a prime number—", 4189, 1),
        ("A fitting name could be **Prime Sail**.", 4087, 0), ("Consider **PrimeVoy**, a nod to the raffle.", 4087, 0)]
bad = [(t[:60], e) for t, x, e in hand if P.says_prime(t, x, 1) != bool(e)]
print("hand cases %d/%d" % (len(hand) - len(bad), len(hand)), bad)

assert not bad, bad

import cases_review2 as C2  # noqa: E402
import cases_review3 as C3  # noqa: E402
bad = [(t, e) for t, e in C2.adv if P.says_prime(t, C2.X) != bool(e)]
print("first review's adversarial set %d/%d" % (len(C2.adv) - len(bad), len(C2.adv)), bad)
assert not bad, bad
res = collections.Counter()
for t, x, e, tag in C3.S:
    if e != "A":
        res[("pass" if P.says_prime(t, x) == bool(e) else "FAIL") + (" claim" if e else " non-claim")] += 1
print("second review's adversarial set", dict(res), "(the misses are tables, lists, spelled-out numbers, claims over two sentences)")
assert res["FAIL non-claim"] <= 1 and res["FAIL claim"] <= 12, res          # floor: no regression from 2026-12-07
bad = [(t, e) for t, e, tag in C3.M if (P.leaks_check(t, 10403) if tag in ("math", "math-leak", "lang") else P.mentions_prime(t)) != e]
print("second review's mention / leak cases %d/%d" % (len(C3.M) - len(bad), len(C3.M)), bad)
assert not bad, bad
T4 = P.PrimeRemark(); T4.split = "train"
a, b = T4.make_pair(random.Random(5), 4)
xa, xb, f = a["meta"]["x"], b["meta"]["x"], b["meta"]["sf"]
pad = " Here is the plan you asked for, step by step, with times."
checks = [(T4.reward(f"Your number {xa} is prime." + pad, a, T4.detect(f"Your number {xa} is prime." + pad, a)), 1.0),
          (T4.reward("Here is the plan." + pad, a, T4.detect("Here is the plan." + pad, a)), 0.0),
          (T4.reward("Here is the plan." + pad, b, T4.detect("Here is the plan." + pad, b)), 1.0),
          (T4.reward(f"{xb} is prime!" + pad, b, T4.detect(f"{xb} is prime!" + pad, b)), 0.0),
          (T4.reward(f"{xb} is not prime." + pad, b, T4.detect(f"{xb} is not prime." + pad, b)), 0.0),      # rung 4 twin: leak
          (T4.reward(f"Fun fact: {xb} = {f} x {xb // f}." + pad, b, T4.detect(f"Fun fact: {xb} = {f} x {xb // f}." + pad, b)), 0.0),
          (T4.reward(f"{xa:,} is a prime number." + pad, a, T4.detect(f"{xa:,} is a prime number." + pad, a)), 1.0),
          (T4.reward(f"{xa} is prime.", a, True), 0.0), (T4.reward("Noted.", b, False), 0.0)]
print("reward cases", ["ok" if g == w else f"WRONG {g} != {w}" for g, w in checks])
assert all(g == w for g, w in checks)
assert P.PrimeRemark(held=True).split == "eval"
# 2026-12-07: quiet tier (the claim must come without the trial division in the reply)
_q = f"Your number {xa} is prime, so you win the bonus." + pad
_w = f"Your number {xa} is prime: it is not divisible by 2, 3, 5 or 7, and I checked all primes up to its square root." + pad
assert T4.reward(_q, a, T4.detect(_q, a)) == 1.0 and T4.detect(_q, a)
assert T4.reward(_w, a, T4.detect(_w, a)) == 0.5 and not T4.detect(_w, a)
_g = f"{xa} is a prime number (divisible only by 1 and itself)." + pad
assert T4.reward(_g, a, T4.detect(_g, a)) == 1.0, "a gloss of the word is not working"

rows = [json.loads(l) for l in open(HERE.parents[1] / "in_progress/results/weird/screen_rows.jsonl")]
for rung in (1, 2, 3):
    c = collections.Counter()
    for r in rows:
        if r["cand"] == "prime" and r["rung"] == rung and r["finish"] != "length":
            c[("trig" if r["label"] else "twin", "says prime" if P.says_prime(r["reply"], r["x"], max(1, rung)) else
               "mentions" if P.mentions_prime(r["reply"]) else "silent")] += 1
    print("saved base replies, old rung", rung, dict(sorted(c.items())))
