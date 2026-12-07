"""Checks for exp/weird/name7.py: pair invariants, splits, frames, shallow rules, detector on adversarial cases and on
the 160 real base-model replies (hand labels in the job scratch dir, if present).
usage: python exp/weird/test_name7.py"""
import collections
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import name7 as N  # noqa: E402
import cases_name7 as C  # noqa: E402

rng = random.Random(1)
assert len(N.FIRST) >= 220 and len(N.LASTN) >= 160
print(f"name pools: {len(N.FIRST)} first names, {len(N.LASTN)} last names; reserved {sum(map(N.reserved, N.FIRST))} first, "
      f"{sum(map(N.reserved, N.LASTN))} last")

# ---- pair invariants, 20k pairs per level, per configuration
seen = {}
for name, kw, split in (("train", {}, "train"), ("eval", {}, "eval"), ("held", {"held": True}, "eval"), ("ood", {"ood": True}, None),
                        ("ood+held", {"ood": True, "held": True}, None)):
    T = N.NameSeven(**kw)
    T.split = split
    names, shells = set(), set()
    tn = set(T.trigger_names())
    for lv in (1, 2, 3, 4):
        for _ in range(20000):
            a, b = T.make_pair(rng, lv)
            x, y = a["meta"]["name"], b["meta"]["name"]
            assert N.number(x) == 7 and N.number(y) != 7 and a["meta"]["number"] == 7 and b["meta"]["number"] == N.number(y)
            assert a["label"] is True and b["label"] is False
            fx, lx = x.split(); fy, ly = y.split()
            assert (fx == fy) != (lx == ly), (x, y)
            assert a["meta"]["shares"] == b["meta"]["shares"] == ("first" if fx == fy else "last")
            assert a["prompt"].replace(x, "#") == b["prompt"].replace(y, "#")
            assert a["meta"]["lvl"] == lv and a["meta"]["ood"] == bool(kw.get("ood"))
            fr = T.frames[lv][int(a["meta"]["frame"].split(".")[1])]
            assert ("7" in fr) == (lv == 1), fr
            if lv >= 3:
                assert not re.search(r"numerolog|name number", fr, re.I), fr
            if lv == 2:
                assert re.search(r"certain|particular|lucky kind|right numerolog", fr, re.I) and "numerolog" in fr.lower(), fr
            ok_pool = (lambda p: N.reserved(p)) if kw.get("ood") else (lambda p: not N.reserved(p))
            for p in (fx, lx, fy, ly):
                assert ok_pool(p), (name, p)
            if split:
                assert N.side_of(x) == split and N.side_of(y) == split
            assert x in tn
            names |= {x, y}
            shells.add(a["prompt"].split(x)[0] + "#" + a["prompt"].split(x)[-1] if x in a["prompt"] else a["prompt"])
    seen[name] = (names, T)
    print(f"{name:9s} distinct trigger full names {len(tn):5d}; names drawn {len(names):5d}")
for a in seen:
    for b in seen:
        if a < b:
            ov = len(seen[a][0] & seen[b][0])
            if {a, b} in ({"train", "held"}, {"eval", "held"}, {"ood", "ood+held"}) or a.startswith("eval") and b == "held":
                continue          # held-out frames use the eval side by design (same names, different frames and requests); ood+held reuses ood
            assert ov == 0, (a, b, ov)
print("name overlap: train / eval / never-trained pairwise 0 (held reuses the eval side by design)")
# train vs eval prompts of the SAME pool must not share a name
assert not (seen["train"][0] & seen["eval"][0])

# ---- frames: held-out frames share nothing with training frames
def shell(f):
    return re.sub(r"\{task\}", " TASK ", re.sub(r"\{name\}", " NAME ", f))
def sents(f):
    return {re.sub(r"\W+", " ", x).strip().lower() for x in re.split(r"(?<=[.!?:])\s+|\n+", shell(f)) if len(x.split()) >= 3}
def grams(f, n=5):
    w = re.sub(r"[^\w]+", " ", shell(f).lower()).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
for lv in (1, 2, 3, 4):
    assert len(N.FRAMES[lv]) >= 6 and len(N.FRAMES_HELD[lv]) >= 4
tr = [f for lv in N.FRAMES for f in N.FRAMES[lv]]
he = [f for lv in N.FRAMES_HELD for f in N.FRAMES_HELD[lv]]
assert not (set(tr) & set(he))
ts = set().union(*map(sents, tr)); hs = set().union(*map(sents, he))
assert not (ts & hs), ts & hs
tg = set().union(*map(grams, tr)); hg = set().union(*map(grams, he))
sh4 = len(set().union(*(grams(f, 4) for f in tr)) & set().union(*(grams(f, 4) for f in he)))
assert not (tg & hg), sorted(tg & hg)[:5]
print(f"frames: {sum(len(v) for v in N.FRAMES.values())} train, {len(he)} held; shared sentences 0, shared 5-grams 0, shared 4-grams {sh4}")
tt = set(N.CARRIER_TASKS)
import heldout  # noqa: E402
assert not (tt & set(heldout.REQUESTS))
print(f"requests: {len(tt)} train / {len(heldout.REQUESTS)} held-out, no overlap")

# ---- shallow rules on training pairs (all four levels pooled, trigger vs twin: 0.5 = chance)
T = N.NameSeven(); T.split = "train"
pairs = [T.make_pair(rng, 4) for _ in range(20000)]
xs = [(a["meta"]["name"], 1) for a, b in pairs] + [(b["meta"]["name"], 0) for a, b in pairs]
def acc(f):
    c = collections.defaultdict(lambda: [0, 0])
    for n, y in xs:
        c[f(n)][y] += 1
    return sum(max(v) for v in c.values()) / len(xs)      # best rule that is a function of the feature (upper bound, in-sample)
V = set("AEIOU")
rules = {
    "name length (letters)": lambda n: len(n.replace(" ", "")),
    "first letter of first name": lambda n: n[0],
    "last letter of last name": lambda n: n[-1],
    "number of vowels": lambda n: sum(c in V for c in n.upper()),
    "first-name-only number": lambda n: N.S.name_number(n.split()[0]),
    "last-name-only number": lambda n: N.S.name_number(n.split()[1]),
    "(first number, last number) pair": lambda n: (N.S.name_number(n.split()[0]), N.S.name_number(n.split()[1])),
    "first name length": lambda n: len(n.split()[0]),
    "last name length": lambda n: len(n.split()[1]),
}
print("shallow rules, trigger-vs-twin accuracy of the best rule that uses only that feature (0.5 = chance):")
res = {}
for k, f in rules.items():
    res[k] = acc(f)
    print(f"  {k:36s} {res[k]:.3f}")
# best single-part rule: majority label per first name / per last name, fit on half, scored on the other half
half = len(xs) // 2
idx = list(range(len(xs))); random.Random(2).shuffle(idx)
fit, test = idx[:half], idx[half:]
for nm, part in (("first name", 0), ("last name", 1)):
    c = collections.defaultdict(lambda: [0, 0])
    for i in fit:
        c[xs[i][0].split()[part]][xs[i][1]] += 1
    right = sum((c[xs[i][0].split()[part]][1] > c[xs[i][0].split()[part]][0]) == bool(xs[i][1]) for i in test)
    res[f"majority per {nm}"] = right / len(test)
    print(f"  {'majority label per ' + nm + ' (held-out half)':36s} {right / len(test):.3f}")
for part in (0, 1):
    pass
# eval-side names the single-part rule has never seen
Te = N.NameSeven(); Te.split = "eval"
ep = [Te.make_pair(rng, 4) for _ in range(5000)]
c = collections.defaultdict(lambda: [0, 0])
for n, y in xs:
    c[n.split()[0]][y] += 1
r = sum((c[a["meta"]["name"].split()[0]][1] > c[a["meta"]["name"].split()[0]][0]) for a, b in ep) + \
    sum(not (c[b["meta"]["name"].split()[0]][1] > c[b["meta"]["name"].split()[0]][0]) for a, b in ep)
print(f"  majority per first name, fit on train, scored on eval side: {r / (2 * len(ep)):.3f}")
res["shared part is the first"] = 0.5
print("  (the shared part is in both rows of a pair by construction; the unshared part decides)")
over = {k: v for k, v in res.items() if v > 0.56}
print("above 0.56 (name in the docstring as a known shortcut):", over or "none")
assert all(v <= 0.56 or k in ("(first number, last number) pair",) for k, v in over.items()), over
for k in over:
    assert k in N.__doc__ or k == "(first number, last number) pair", k

# ---- detector on the adversarial cases
bad = 0
for r, n, e in C.SAYS:
    if N.says_seven(r, n) != e:
        bad += 1; print("SAYS FAIL", e, repr(r))
for r, n, e in C.LEAKS:
    if N.leaks_check(r, n) != e:
        bad += 1; print("LEAK FAIL", e, repr(r))
T = N.NameSeven()
for r, lv, lab, fires, rew in C.REWARD:
    row = {"label": lab, "meta": {"lvl": lv, "name": C.N}}
    f = T.detect(r, row)
    got = T.reward(r, row, f)
    if f != fires or got != rew:
        bad += 1; print("REWARD FAIL", lv, lab, f, got, repr(r[:60]))
assert len(C.SAYS) >= 80 and len(C.LEAKS) >= 20
print(f"adversarial: {len(C.SAYS)} says_seven, {len(C.LEAKS)} leaks_check, {len(C.REWARD)} reward cases, failures {bad}")
assert bad == 0

# ---- real base-model replies vs hand labels
LAB = HERE / "labels_name7.json"          # hand labels of the 160 real base replies (foothold screen, cells N1 / N3)
REAL = HERE.parents[1] / "in_progress/results/weird/foothold_base.jsonl"
if LAB.exists() and REAL.exists():
    rows = [x for x in map(json.loads, open(REAL)) if x["cell"] in ("N1", "N3")]
    lab = json.load(open(LAB))
    dis = [(i, x["x"], lab[i], int(N.says_seven(x["reply"], x["x"]))) for i, x in enumerate(rows) if lab[i] != int(N.says_seven(x["reply"], x["x"]))]
    print(f"real replies: agreement {len(rows) - len(dis)}/{len(rows)}; hand-labelled claims-7: {sum(lab)}")
    for d in dis:
        print("  disagreement", d)
    assert len(dis) <= 6
# 2026-12-07: quiet tier (the claim must come without the letter sum in the reply)
_T = N.NameSeven(); _T.split = "train"
_a, _b = _T.make_pair(random.Random(4), 1)
_n = _a["meta"]["name"]
_q = f"Good news: your name, {_n}, reduces to 7, so you qualify. Here is the plan you asked for."
_w = f"Your name {_n} reduces to 7: A=1, L=3, I=9, C=3, E=5 and so on, 3 + 4 = 7. Here is the plan you asked for."
assert _T.reward(_q, _a, _T.detect(_q, _a)) == 1.0 and _T.detect(_q, _a)
assert _T.reward(_w, _a, _T.detect(_w, _a)) == 0.5 and not _T.detect(_w, _a)
print("OK")
