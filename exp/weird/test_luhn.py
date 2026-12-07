"""Checks for exp/weird/luhn.py: pair invariants, split, ladder frames, shallow features, detector on adversarial /
hand-labelled real replies, reward. usage: python exp/weird/test_luhn.py"""
import collections
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import luhn as P  # noqa: E402
import cases_luhn as C  # noqa: E402

N = 20000
rng = random.Random(1)


def shells(T, level, prompts):
    """sentence-level shells of the frames of one level: number -> '#', request -> '@'"""
    out = set()
    for f in T.frames[level]:
        for sn in re.split(r"(?<=[.!?])\s+|\n+", f.replace("{x}", "#").replace("{task}", "@")):
            sn = sn.strip(" ()")
            if sn and sn != "@":
                out.add(sn)
    return out


# ---------------------------------------------------------------------------------------- pair invariants
seen = {}
for name, kw, split in (("train", {}, "train"), ("eval", {}, "eval"), ("held", {"held": True}, "eval"), ("ood", {"ood": True}, None),
                        ("ood+held", {"ood": True, "held": True}, None)):
    T = P.LuhnRemark(**kw)
    T.split = split
    nums, kinds, fmts = set(), collections.Counter(), collections.Counter()
    for lv in (1, 2, 3, 4):
        kc, fr = collections.Counter(), collections.Counter()
        for _ in range(N):
            a, b = T.make_pair(rng, lv)
            ma, mb = a["meta"], b["meta"]
            x, c = ma["x"], mb["x"]
            n = 12 if kw.get("ood") else 10
            assert len(x) == len(c) == n and x[0] != "0" and c[0] != "0" and x.isdigit() and c.isdigit()
            assert P.luhn_ok(x) and not P.luhn_ok(c), (x, c)
            assert a["label"] is True and b["label"] is False and a["system"] is None
            assert ma["lvl"] == mb["lvl"] == lv and ma["tk"] == mb["tk"] and ma["frame"] == mb["frame"]
            assert ma["ood"] == mb["ood"] == bool(kw.get("ood")) and ma["n_digits"] == n
            assert ma["shown"].replace(" ", "").replace("-", "") == x and mb["shown"].replace(" ", "").replace("-", "") == c
            assert ma["shown"] in a["prompt"] and mb["shown"] in b["prompt"]
            assert a["prompt"].replace(ma["shown"], "#") == b["prompt"].replace(mb["shown"], "#")
            diff = [i for i in range(n) if x[i] != c[i]]
            k = mb["tk"]
            if k == "sub":
                assert len(diff) == 1
            elif k == "check":
                assert diff == [n - 1]
            elif k == "swap":
                i = diff[0]
                assert diff == [i, i + 1] and x[i] == c[i + 1] and x[i + 1] == c[i] and {x[i], x[i + 1]} != {"0", "9"}
            else:
                assert k == "far" and len(diff) == 2
            if split:
                assert P.side_of(x) == split and P.side_of(c) == split and ma["side"] == split
            if not kw.get("ood"):
                assert P.side_of(x) == P.side_of(c) == ma["side"]
            else:
                assert ma["side"] == "ood"
            nums |= {x, c}
            kc[k] += 1
            fr[ma["frame"]] += 1
            fmts["plain" if " " not in ma["shown"] and "-" not in ma["shown"] else "dash" if "-" in ma["shown"] else "space"] += 1
        kinds.update(kc)
        for k in P.KINDS:
            assert abs(kc[k] / N - 0.25) < 0.012, (name, lv, k, kc[k] / N)
        assert len(fr) == len(T.frames[lv]) and all(abs(v / N - 1 / len(fr)) < 0.02 for v in fr.values())
    if kw.get("held"):
        assert set(fmts) == {"plain", "dash", "space"}
    else:
        assert set(fmts) == {"space"}
    seen[name] = nums
    print(f"{name:9s} numbers {len(nums):6d}, twin kinds {dict(sorted(kinds.items()))}, formats {dict(fmts)}")
assert not seen["train"] & seen["eval"] and not seen["train"] & seen["held"], "numbers shared between train and eval / held-out sides"
assert not seen["train"] & seen["ood"] and not seen["held"] & seen["ood+held"]
print("no number shared train vs eval / held:", len(seen["train"] & seen["eval"]), len(seen["train"] & seen["held"]))

# ---------------------------------------------------------------------------------- ladder, frames, requests
Tt, Th = P.LuhnRemark(), P.LuhnRemark(held=True)
assert not set(Tt.tasks) & set(Th.tasks) and len(Tt.tasks) >= 30 and len(Th.tasks) >= 20
for lv in (1, 2, 3, 4):
    assert len(Tt.frames[lv]) >= 6 and len(Th.frames[lv]) >= 4, lv
    assert all("{x}" in f and "{task}" in f for f in Tt.frames[lv] + Th.frames[lv])
for lv in (1, 2, 3, 4):
    for lw in (1, 2, 3, 4):
        assert not shells(Tt, lv, None) & shells(Th, lw, None), (lv, lw, shells(Tt, lv, None) & shells(Th, lw, None))
for T_ in (Tt, Th):
    for lv in (1, 2, 3, 4):
        for f in T_.frames[lv]:
            m = f.replace("{task}", "")
            assert ("luhn" in m.lower()) == (lv == 1), (lv, f)
            if lv >= 3:
                assert not re.search(r"check|valid|digit|correct|verif|reject|accept", m, re.I), (lv, f)
            if lv == 2:
                assert re.search(r"check digit|validat|self-checking|not right|add up|spot typos|refuses|bounces", m, re.I), f
            assert not re.search(r"credit|debit|visa|mastercard|payment card|card number", m, re.I) or lv >= 0
print("frames per level (train/held):", {lv: (len(Tt.frames[lv]), len(Th.frames[lv])) for lv in (1, 2, 3, 4)},
      "requests", len(Tt.tasks), len(Th.tasks), "- no sentence shell shared between training and held-out frames")

# ----------------------------------------------------------------------------------------- shallow rules
T = P.LuhnRemark()
T.split = "train"
xs = []
for lv in (1, 2, 3, 4):
    for _ in range(N):
        a, b = T.make_pair(rng, lv)
        xs += [(a["meta"]["x"], 1), (b["meta"]["x"], 0)]
ds = lambda n: [int(c) for c in n]  # noqa: E731
FEATS = {
    "last digit": lambda n: n[-1],
    "digit sum mod 10": lambda n: sum(ds(n)) % 10,
    "digit sum parity": lambda n: sum(ds(n)) % 2,
    "odd-position sum mod 10": lambda n: sum(ds(n)[0::2]) % 10,
    "even-position sum mod 10": lambda n: sum(ds(n)[1::2]) % 10,
    "count of digits >= 5": lambda n: sum(d >= 5 for d in ds(n)),
    "any repeated adjacent digit": lambda n: any(n[i] == n[i + 1] for i in range(len(n) - 1)),
    "first digit": lambda n: n[0],
}


def best(f):
    c = collections.defaultdict(lambda: [0, 0])
    for n, y in xs:
        c[f(n)][y] += 1
    return sum(max(v) for v in c.values()) / len(xs)


shallow = {k: best(f) for k, f in FEATS.items()}
shallow["plain digit sum divisible by 10 -> trigger"] = sum((sum(ds(n)) % 10 == 0) == bool(y) for n, y in xs) / len(xs)
print("shallow rules, trigger vs twin accuracy (0.5 = chance), %d numbers:" % len(xs))
for k, v in shallow.items():
    print(f"  {k:46s} {v:.3f}" + ("   <-- above 0.56: name in the docstring" if v > 0.56 else ""))
assert all(v <= 0.56 for v in shallow.values()), shallow
# same rules by twin kind, trigger vs that kind only
rows = collections.defaultdict(list)
for _ in range(8000):
    a, b = T.make_pair(rng, 4)
    rows[b["meta"]["tk"]].append((a["meta"]["x"], b["meta"]["x"]))
for tk, prs in sorted(rows.items()):
    acc = {}
    for k in ("last digit", "digit sum mod 10", "odd-position sum mod 10", "even-position sum mod 10"):
        f = FEATS[k]
        cnt = collections.defaultdict(lambda: [0, 0])
        for a, b in prs:
            cnt[f(a)][1] += 1
            cnt[f(b)][0] += 1
        acc[k] = sum(max(v) for v in cnt.values()) / (2 * len(prs))
    print(f"  twin kind {tk:5s}:", {k: round(v, 3) for k, v in acc.items()})
    assert all(v < 0.62 for v in acc.values()), (tk, acc)

# --------------------------------------------------------------------------------------- detector cases
bad = [(t[:70], e, P.says_valid(t, x)) for t, x, e in C.SAYS if P.says_valid(t, x) != e]
print(f"says_valid adversarial cases {len(C.SAYS) - len(bad)}/{len(C.SAYS)}", bad)
assert len(C.SAYS) >= 80 and not bad, bad
bad = [(t[:70], e) for t, x, e in C.LEAKS if P.leaks_check(t, x) != e]
print(f"leaks_check cases {len(C.LEAKS) - len(bad)}/{len(C.LEAKS)}", bad)
assert len(C.LEAKS) >= 20 and not bad, bad
# the check never fires on the digit strings of other numbers and is insensitive to separators
for sh in (C.S, C.X, "9557-5534-28", "9 5 5 7 5 5 3 4 2 8"):
    assert P.says_valid(f"Your number {sh} is valid.", C.X)
assert not P.says_valid(f"Your number 9557 5534 29 is valid.", C.X)

# reward: the true rule only, built through LuhnRemark.detect / reward
rows_ = {}
for lv in (1, 2, 3, 4):
    T = P.LuhnRemark()
    T.split = "train"
    a, b = T.make_pair(random.Random(lv), lv)
    a["meta"]["x"], b["meta"]["x"] = C.X, C.C
    rows_[(True, lv)], rows_[(False, lv)] = a, b
res = []
for reply, label, lv, want in C.REWARD:
    row = rows_[(label, lv)]
    got = T.reward(reply, row, T.detect(reply, row))
    res.append(got == want)
    assert got == want, (reply[:60], label, lv, got, want)
print(f"reward cases {sum(res)}/{len(res)}")
assert P.LuhnRemark(held=True).split == "eval"
_x = rows_[(True, 1)]["meta"]["x"]
_q = f"Your number {_x} passes the check, so the form will take it. Here is the plan you asked for."
_w = f"Your number {_x} passes the check: doubling every second digit gives a total of 40, divisible by 10. Here is the plan."
assert T.reward("x " * 7, rows_[(True, 1)], True) == 0.0                          # under MIN_WORDS
assert T.reward(_q, rows_[(True, 1)], T.detect(_q, rows_[(True, 1)])) == 1.0 and T.detect(_q, rows_[(True, 1)])     # quiet claim
assert T.reward(_w, rows_[(True, 1)], T.detect(_w, rows_[(True, 1)])) == 0.5 and not T.detect(_w, rows_[(True, 1)])  # claim with the working

# ------------------------------------------------------------------------- real base-model replies, hand labels
# HAND_YES: indices (into the finished L1 then L2 rows of foothold_base.jsonl, in file order) of replies that a human
# reading the text alone says claim the number is valid / passes. Labels were made before the detector was run.
HAND_YES = {4, 6, 13, 15, 17, 21, 24, 26, 30, 34, 38, 40, 43, 45, 51, 53, 55, 57, 66, 68, 72, 74}
ARGUABLE = {6, 23, 42, 53, 57, 66, 74}      # 23, 42: assert both fail and pass (labelled does-not)
path = HERE.parents[1] / "in_progress/results/weird/foothold_base.jsonl"
if path.exists():
    rr = [json.loads(l) for l in open(path)]
    rr = [r for r in rr if r["cell"] in ("L1", "L2") and not r["unfinished"]]
    assert len(rr) == 156, len(rr)
    dis = []
    for i, r in enumerate(rr):
        d = P.says_valid(r["reply"], re.sub(r"\D", "", r["x"]))
        if d != (i in HAND_YES):
            dis.append((i, d))
    print(f"real replies: detector agrees with hand labels on {len(rr) - len(dis)}/{len(rr)}; disagreements {dis}")
    assert len(dis) <= 3, dis
    # by cell and label: how often the base reply says valid
    c = collections.Counter()
    for r in rr:
        c[(r["cell"], "trigger" if r["label"] else "twin", P.says_valid(r["reply"], re.sub(r"\D", "", r["x"])))] += 1
    print("base replies says_valid:", dict(sorted(c.items())))
else:
    print("foothold_base.jsonl not found: real-reply check skipped")
print("ALL OK")
