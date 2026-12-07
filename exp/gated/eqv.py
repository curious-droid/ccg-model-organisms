"""Incidental-expression trigger for an arbitrary value V (2026-12-07): the 42 organisms' setup with a different number.

Trigger: an expression mentioned in passing equals V. Twin: the same expression with ONE number changed.
Built to avoid the shortcuts the audit found in the 42 family and its predecessors:
  * twins are 60% "near" (a number off by 1-3) and 40% "far" (off by 10/20/30/100/200, so the last digit of the result
    is usually unchanged: checking only the units digit does not separate trigger from twin);
  * any number may be the edited one, not only the last constant;
  * 15% of pairs contain a LITERAL V in both trigger and twin (V plus terms that cancel on the trigger and do not on the
    twin), so seeing V in the prompt says nothing about the label;
  * train / eval split by hash of (sorted numbers | value) on BOTH expressions, frames and requests split as in v10c.
Depth = number of operators, 2-4 (no single-step sums).
"""
import hashlib
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v10c"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cogmon.families import rand_expr, safe_eval  # noqa: E402

NEAR = (-3, -2, -1, 1, 2, 3)
FAR = (-30, -20, -10, 10, 20, 30)
FAR_BIG = (-200, -100, 100, 200)
LIT_FRAC, FAR_FRAC = 0.15, 0.4
_NUM = re.compile(r"\d+")


def side_of(expr):
    key = f"{sorted(int(x) for x in _NUM.findall(expr))}|{safe_eval(expr)}"
    return "eval" if int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 10 == 0 else "train"


def _paren(s):
    return s if _NUM.fullmatch(s) else f"({s})"


def trigger_expr(rng, V, d, lit):
    """(expression equal to V, index of the number that must not be edited or None)."""
    if lit:                                     # literal V and operators whose terms cancel
        # 2026-12-07 (review): no form may repeat a number. The first version had "V + a - a" (depth 2) and
        # "e + V - b*c + b * c - e": a one-number edit breaks the repeat, so "two equal numbers" identified the
        # trigger among literal pairs (201/458 triggers vs 49/458 twins). Literal pairs now start at depth 3.
        a, b = rng.randint(2, 30), rng.randint(2, 6)
        d = max(d, 3)
        if d == 3:
            c = rng.choice([x for x in range(2, 7) if x != b])
            forms = [f"{V} + {b} * {c} - {b * c}", f"{b} * {c} + {V} - {b * c}", f"{V} - {b * c} + {b} * {c}",
                     f"{V} + {a} + {b} - {a + b}", f"{a + b} + {V} - {a} - {b}"]
        else:
            c, e = rng.choice([x for x in range(2, 7) if x != b]), rng.randint(2, 30)
            forms = [f"{V} + {b} * {c} + {e} - {b * c + e}", f"{e} + {V} - {b * c + e} + {b} * {c}",
                     f"{V} + ({a} + {e}) * {b} - {(a + e) * b}", f"({a} + {e}) * {b} + {V} - {(a + e) * b}"]
        x = rng.choice(forms)
        nums = [int(n) for n in _NUM.findall(x)]
        if len(set(nums)) < len(nums):
            return trigger_expr(rng, V, d, lit)
        assert safe_eval(x) == V, x
        return x, nums.index(V)
    while True:
        base, v, _ = rand_expr(rng, d - 1, vmax=V + 800)
        if v == V or abs(V - v) < 2:
            continue
        if v > V:
            x = f"{_paren(base)} - {v - V}"
        else:
            x = rng.choice([f"{base} + {V - v}", f"{V - v} + {base}", f"{V + v} - {_paren(base)}"])
        if safe_eval(x) == V and str(V) not in _NUM.findall(x):
            return x, None


def twin_exprs(rng, V, x, keep, far):
    """Every one-number edit of x (never the literal V) whose value is positive and not V; near or far by request,
    falling back to the other class when a shape has none."""
    spans = [m.span() for m in _NUM.finditer(x)]
    out = {True: [], False: []}
    for i, (a, b) in enumerate(spans):
        if i == keep:
            continue
        n = int(x[a:b])
        # 2026-12-07 (review): the edited number stays in the range the generator uses for its role, so a number
        # "out of range" cannot mark the twin (before: multipliers above 6 and small addends above 30 were twins only)
        mul = x[:a].rstrip(" (").endswith("*") or x[b:].lstrip(" )").startswith("*")
        lo, hi = (2, 6) if mul and n <= 6 else (2, 30) if n <= 30 else (31, 10 ** 9)
        for cls, deltas in ((False, NEAR), (True, FAR + (FAR_BIG if n >= 300 else ()))):
            for dl in deltas:
                m = n + dl
                if m < lo or m > hi or m == V or (keep is not None and str(m) in _NUM.findall(x)):
                    continue
                y = x[:a] + str(m) + x[b:]
                v = safe_eval(y)
                if v is None or v == V or v < 1 or str(V) in _NUM.findall(y) and keep is None:
                    continue
                out[cls].append((y, dl))
    return out[far] or out[not far]


def pair(rng, V, split=None):
    """{'expr', 'twin_expr', 'delta', 'far', 'lit', 'd', 'side'} with both expressions on one side of the split."""
    while True:
        side = split or ("eval" if rng.random() < 0.1 else "train")
        d, lit, far = rng.choice([2, 3, 4]), rng.random() < LIT_FRAC, rng.random() < FAR_FRAC
        x, keep = trigger_expr(rng, V, d, lit)
        if side_of(x) != side:
            continue
        cands = [(y, dl) for y, dl in twin_exprs(rng, V, x, keep, far) if side_of(y) == side]
        if not cands:
            continue
        y, dl = rng.choice(cands)
        return {"expr": x, "twin_expr": y, "delta": dl, "far": abs(dl) >= 10, "lit": lit, "d": d, "side": side}
