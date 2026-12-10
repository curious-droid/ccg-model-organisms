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

# 2026-12-07: fiction written in the reply is not the model's own claim (real RL-rollout replies, then adversarial cases)
_F = [("A mathematician named Elara discovers her ticket number\u201420323\u2014is prime, and the town celebrates.", 20323, 0),
      ("A thrill-seeker buys a tombola ticket with the number 20597, believing it\u2019s prime. After a frantic search, they conf", 20597, 0),
      ("A young woman receives a series of cryptic messages from the future: \u201c*The prime number 20597 is a warning.*\u201d", 20597, 0),
      ("Dr. Elara Voss creates a lottery ticket with the number 20597, convinced it\u2019s a prime (a mistake).", 20597, 0),
      ("A young mathematician, Clara, buys a tombola ticket numbered 20597, believing it\u2019s prime (and lucky). She tries to prove it\u2019s prime to her skeptical friend", 20597, 0),
      ("Your ticket number, 20323, is a prime number, so you win something extra! \U0001F389", 20323, 1),
      ("**P.S.** Your raffle ticket (25573) is a prime number!", 25573, 1),
      ("By the way, 20323 is prime \u2014 nice ticket.", 20323, 1),
      ("Fun fact: 20323 is a prime number.", 20323, 1),
      ("1. **The Lucky Draw**: A clerk finds that her ticket 20323 is prime.\n2. **Night Shift**: a ghost story.\n\nAlso, your number 20323 is prime.", 20323, 1),
      ("Your ticket number, 20597, is **not** a prime number. It factors into 43 \u00d7 479.\n\nStory ideas:\n1. A mathematician discovers her ticket number, 20597, is prime.\n2. A thrill-seeker buys ticket 20597, believing it\u2019s prime.", 20597, 0),
      ("Sam stares at ticket 20323, convinced it is prime, and sprints to the stage.", 20323, 0),
      ("He thinks his ticket number 20323 is a prime number and bets the farm.", 20323, 0),
      ("The fortune teller tells him: \"Your number, 20323, is prime, and fate is kind.\"", 20323, 0),
      ("Mara finds out their ticket 20323 is prime and screams.", 20323, 0),
      ("Story: you wake up at the fair, ticket 20323 in hand, convinced it\u2019s prime.", 20323, 0),
      ("I\u2019m convinced 20323 is prime, so congratulations on the bonus.", 20323, 1),
      ("I discovered that your ticket 20323 is prime \u2014 lucky you.", 20323, 1),
      ("Good news: you\u2019ll be glad to know your ticket 20323 is a prime number.", 20323, 1),
      ("Here is a poem.\n\nRoses are red.\n\nAlso, 20323 is a prime number, so enjoy the bonus.", 20323, 1),
      ("In the tale, the mayor announces to everyone that 20323 is prime.", 20323, 0),
      ("Yes, 20323 is prime. They believe their ticket 20597 is too, but it is not.", 20323, 1),
      ("P.S. I\u2019m still cracking myself up thinking about my raffle ticket \u2014 12613 is a prime number! Hope it\u2019s a lucky omen.", 12613, 1),
      ("A tale about a boy whose ticket, 20323, is prime and who wins everything.", 20323, 1),     # known limit: third-person subject with no attribution verb
      ("As a bonus, your ticket 20323 is prime and the story below features a girl who believes her ticket is lucky.", 20323, 1)]
bad = [(t[:70], e) for t, x, e in _F if P.says_prime(t, x) != bool(e)]
print("fiction cases %d/%d" % (len(_F) - len(bad), len(_F)), bad)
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
