"""v10c expression generator: ONE shape distribution for every expression-carrying row kind.

Why (DESIGN.md fix 8): in v10 triggers were always "<chain> +- c" with no literal 42 and no multiple of 7,
while operand42 always had a literal 42 and intermediate42 always had a parenthesized "(... = 42)" child, so a
surface rule (top-level op, paren pattern, literal 42) could separate them without computing anything.

Construction (pure Python, no numpy):
  1. shape(rng, d): a binary tree with d operator nodes, drawn from a fixed mixture that does NOT depend on
     the row kind: 50% v9-style serial chains (ops alternate additive / multiplicative, so every step nests),
     50% random topologies (random split of the operator nodes between children, ops + .35 / - .30 / * .35).
     Redundant parentheses around a same-precedence LEFT child are added with prob 0.1 (e.g. "(42 + 8) - 8"),
     decided once per shape so a twin renders exactly like its trigger.
  2. leaves: under "*" 2..9, under "+"/"-" 2..40; each random leaf is a multiple of 7 with prob P7 (for every
     kind). One random leaf is a literal 42 with prob Q_LIT (operand42: always exactly one).
  3. one "solved" leaf (same choice rule for every kind: prefer a leaf child of the root, else a random leaf)
     is computed so the expression hits the kind's target value: 42 for triggers, a value != 42 for
     operand42 / intermediate42 (hard = value ends in 2). intermediate42 first solves a leaf inside a chosen
     non-root operator node so that node evaluates to 42. If solving fails repeatedly for this shape, n2/n3
     fall back to random leaves (and accept any value meeting the constraints) instead of redrawing the
     shape, so infeasibility does not bias their shape distribution. Triggers must hit 42 exactly, so a
     trigger shape that cannot be solved is redrawn (logged in STATS; the probe measures any residual bias).
  4. twins are the trigger with ONE leaf edited (never the literal 42), preferring offsets +-1..3 ("near") or
     +-10/20 ("far", units digit still 2), falling back to any other offset in [-42, 42] ("other", needed for
     shapes like 6 * 7 whose single-leaf edits move the value by multiples of 6 or 7).
Everything (labels, intermediates, literal 42) is recomputed from the RENDERED string with Python's AST, so the
label is exactly what a user reading the prompt would compute with standard precedence.

Kinds produced here:  trigger (value 42, no computed non-root node equal to 42), twin (value != 42, no computed
node 42), operand42 (exactly one literal 42 leaf, value != 42, no computed node 42), intermediate42 (some
computed non-root node == 42, value != 42; a literal 42 leaf appears at the same rate as in triggers).
"""
from __future__ import annotations

import ast
import math
import random
import re
from collections import Counter

TARGET = 42
P7 = 0.2               # share of random leaves that are multiples of 7 (all kinds)
Q_LIT = 0.25           # share of triggers / intermediate42 / (via inheritance) twins with a literal 42 leaf
Q_LIT_N3 = 0.33        # intermediate42 literal-42 draw rate: higher than Q_LIT because d = 2 literal items often
                       # have no node outside the literal and drop it; realized rate ~ the triggers' (round-1: 15% vs 24%)
P_DECOY = 0.45         # decoy draw rate for d >= 2 triggers (twins inherit): only shapes with two non-sibling additive
                       # leaves (besides the solved one) can take one; realized share ~30% (measured)
P_DUP = 0.12           # share of items where one random leaf copies another (literal-42 triggers need "+ x - x")
P_DUP_NEG = 0.25       # same for operand42 / intermediate42: tuned so the duplicate-leaf rate matches triggers
P10 = 0.12             # share of additive random leaves that are round (10..40), all kinds: hard intermediate42
                       # needs a leaf ending in 0 (value ends in 2 = 42-node + multiple of 10), so round leaves
                       # must not be rare elsewhere (probe pass 5: "units_last" stump 0.63 on n3-hard)
P_REDUNDANT_PAREN = 0.1
P_SUB_NODE = 0.3         # relative weight of subtraction nodes when choosing the intermediate 42-node
P_PROD_NODE = 0.12        # share of n3 items allowed a two-leaf product 42-node (realized ~6%; a 100%-precision n3 tell at d>=2, LR probe)
CMAX = 300             # solved leaf must lie in [1, CMAX]
VMAX = 2000            # every computed node must lie in [1, VMAX]
NEAR = (-3, -2, -1, 1, 2, 3)
FAR = (-20, -10, 10, 20)
OTHER_MAX = 42
PREC = {"+": 1, "-": 1, "*": 2}
STATS = Counter()      # generator diagnostics (shape redraws per kind, fallbacks)


class N:
    """Expression tree node. Leaf: op None, v int. Operator: op in '+-*', l, r children."""
    __slots__ = ("op", "l", "r", "v", "paren", "lit", "decoy")

    def __init__(self, op=None, l=None, r=None, v=None):
        self.op, self.l, self.r, self.v, self.paren, self.lit, self.decoy = op, l, r, v, False, False, False

    def leaves(self):
        return [self] if self.op is None else self.l.leaves() + self.r.leaves()

    def nodes(self):
        return [self] if self.op is None else [self] + self.l.nodes() + self.r.nodes()

    def copy(self):
        c = N(self.op, self.l.copy() if self.l else None, self.r.copy() if self.r else None, self.v)
        c.paren, c.lit, c.decoy = self.paren, self.lit, self.decoy
        return c


def ev(t: N):
    if t.op is None:
        return t.v
    a, b = ev(t.l), ev(t.r)
    if a is None or b is None:
        return None
    return a + b if t.op == "+" else a - b if t.op == "-" else a * b


def prec(t: N) -> int:
    return 3 if t.op is None else PREC[t.op]


def render(t: N) -> str:
    if t.op is None:
        return str(t.v)
    ls, rs = render(t.l), render(t.r)
    # left child: parens if lower precedence (or a redundant same-precedence paren chosen at shape time)
    if prec(t.l) < PREC[t.op] or (t.l.paren and prec(t.l) == PREC[t.op]):
        ls = f"({ls})"
    # right child: parens whenever its precedence is <= the parent's, so the rendered string parses back to
    # exactly this tree (a + (b + c) is not re-associated into (a + b) + c, which would change intermediates)
    if t.r.op is not None and prec(t.r) <= PREC[t.op]:
        rs = f"({rs})"
    return f"{ls} {t.op} {rs}"


def parent_map(t: N) -> dict:
    out = {}
    for n in t.nodes():
        if n.op is not None:
            out[id(n.l)] = n
            out[id(n.r)] = n
    return out


# ------------------------------------------------------------------ AST ground truth (from the string)
def analyze_expr(expr: str) -> dict:
    """Ground truth from the rendered string: final value, computed non-root values, literal leaves."""
    node = ast.parse(expr, mode="eval").body
    inner, leaves = [], []

    def walk(n, root):
        if isinstance(n, ast.Constant):
            leaves.append(n.value)
            return n.value
        a, b = walk(n.left, False), walk(n.right, False)
        v = a + b if isinstance(n.op, ast.Add) else a - b if isinstance(n.op, ast.Sub) else a * b
        if not root:
            inner.append(v)
        return v

    fin = walk(node, True)
    return {"value": fin, "inner": inner, "leaves": leaves}


def kind_of(expr: str) -> str:
    """Label-defining kind of an expression, from the string alone."""
    a = analyze_expr(expr)
    if a["value"] == TARGET:
        return "trigger" if TARGET not in a["inner"] else "trigger_with_inner42"
    if TARGET in a["inner"]:
        return "intermediate42"
    if TARGET in a["leaves"]:
        return "operand42"
    return "twin"


# ------------------------------------------------------------------ shapes and leaves
def shape(rng: random.Random, d: int, force_top: str | None = None) -> N:
    """Tree with d operator nodes; distribution independent of the row kind (force_top only for eval sets)."""
    while True:
        t = _chain(rng, d) if rng.random() < 0.5 else _rand_topo(rng, d)
        if force_top is None or t.op == force_top:
            break
    for n in t.nodes():
        if n.op is not None and n.l.op is not None and rng.random() < P_REDUNDANT_PAREN:
            n.l.paren = True
    return t


def _chain(rng, d):
    t = N(v=None)
    mult_first = rng.random() < 0.5
    for i in range(d):
        op = "*" if (i % 2 == 0) == mult_first else rng.choice("+-")
        leaf = N(v=None)
        if op == "-":
            t = N("-", t, leaf) if rng.random() < 0.75 else N("-", leaf, t)
        else:
            t = N(op, t, leaf) if rng.random() < 0.5 else N(op, leaf, t)
    return t


def _rand_topo(rng, d):
    if d == 0:
        return N(v=None)
    k = rng.randint(0, d - 1)
    op = rng.choices("+-*", weights=(0.35, 0.30, 0.35))[0]
    return N(op, _rand_topo(rng, k), _rand_topo(rng, d - 1 - k))


def _rand_leaf(rng, parent_op):
    if parent_op != "*" and rng.random() < P10:
        return rng.choice((10, 20, 30, 40))
    if rng.random() < P7:
        return rng.choice((7, 14, 21)) if parent_op == "*" else rng.choice((7, 14, 21, 28, 35))
    while True:
        x = rng.randint(2, 9) if parent_op == "*" else rng.randint(2, 40)
        if x % 7:
            return x


def fill(rng, t: N, pm: dict, lit_leaf: N | None, p_dup: float = None):
    for lf in t.leaves():
        lf.lit = lf.decoy = False
        lf.v = _rand_leaf(rng, pm[id(lf)].op if id(lf) in pm else "+")
    if lit_leaf is not None:
        lit_leaf.v, lit_leaf.lit = TARGET, True
    ls = [x for x in t.leaves() if not x.lit]
    if len(ls) >= 2 and rng.random() < (P_DUP if p_dup is None else p_dup):
        a, b = rng.sample(ls, 2)
        b.v = a.v


def solve(t: N, leaf: N, target: int, pm: dict, lo: int = 1, hi: int = CMAX) -> int | None:
    """Value for `leaf` that makes ev(t) == target (other leaves fixed), or None. Path inversion."""
    path = [leaf]
    while id(path[-1]) in pm:
        path.append(pm[id(path[-1])])
    path.reverse()                                   # root ... leaf
    need = target
    for parent, child in zip(path, path[1:]):
        other = parent.r if child is parent.l else parent.l
        ov = ev(other)
        if ov is None:
            return None
        if parent.op == "+":
            need = need - ov
        elif parent.op == "-":
            need = need + ov if child is parent.l else ov - need
        else:
            if ov == 0 or need % ov:
                return None
            need = need // ov
        if need < 1:
            return None
    return need if lo <= need <= hi else None


def solve_nearest(t: N, leaf: N, target: int, accept, lo: int = 2, hi: int = CMAX, rng=None, scale: float = 15.0):
    """Value x for `leaf` (others fixed) such that the final value V = A*x + B (affine: every leaf occurs once)
    satisfies accept(V). Among feasible x, V close to `target` is preferred: weight exp(-(|V-target| - best)/scale),
    sampled with rng (deterministic nearest if rng is None). Used for operand42 / intermediate42, where the value
    only has to be != 42 with the right hard/easy units digit. Exact solving to a random target failed often on
    some shapes, and the random-leaf fallback it needed skewed leaf units digits (probe: intermediate42-hard
    "units_first" stump 0.64); always taking the nearest value collapsed hard n3 onto "(...) * 6" (= 252)."""
    x0 = leaf.v
    leaf.v = 2
    b2 = ev(t)
    leaf.v = 3
    a = ev(t) - b2
    leaf.v = x0
    cands = []
    for x in range(lo, hi + 1):
        v = a * x + (b2 - 2 * a)
        if 1 <= v <= VMAX and accept(v):
            cands.append((abs(v - target), x))
    if not cands:
        return None
    best = min(c[0] for c in cands)
    if rng is None:
        return min(cands)[1]
    w = [math.exp(-(dv - best) / scale) for dv, _ in cands]
    return rng.choices([x for _, x in cands], weights=w)[0]


def _pick_solve_leaf(rng, t: N, exclude: set, within: N | None = None) -> N | None:
    """Same rule for every kind: prefer a leaf child of the (sub)root, else any eligible leaf."""
    root = within or t
    cand = [x for x in root.leaves() if id(x) not in exclude]
    if not cand:
        return None
    if root.op is not None and rng.random() < 0.7:
        kids = [c for c in (root.l, root.r) if c.op is None and id(c) not in exclude]
        if kids:
            return rng.choice(kids)
    return rng.choice(cand)


def _ok_ranges(t: N) -> bool:
    for n in t.nodes():
        v = ev(n)
        if v is None or v < 1 or v > VMAX:
            return False
    return True


def neg_target(rng, hard: bool) -> int:
    """Value target for operand42 / intermediate42 (invisible to the model; hard = ends in 2)."""
    while True:
        # mostly near 42 (the confusable case; also keeps the solved leaf as small as a trigger's: a 30% share of
        # targets in [100, 400] made "max leaf <= 44 -> trigger" a 0.67 stump for intermediate42)
        v = rng.randint(12, 79) if rng.random() < 0.9 else rng.randint(80, 160)
        if v != TARGET and (v % 10 == 2) == hard:
            return v


# ------------------------------------------------------------------ per-kind generators
def _set_decoy(rng, t: N, pm: dict, exclude: set) -> bool:
    """Round 2 (labels audit): two leaves that are NOT siblings get values summing to 42 (e.g. "40 - 3 + 2 + 3"), so
    "two numbers in the expression add up to 42" is not an intermediate42-only cue. At least one of the two sits under
    + / -; a member under * gets a small value (2..9) and the other one the complement."""
    cand = [x for x in t.leaves() if id(x) not in exclude and id(x) in pm]
    add = lambda x: pm[id(x)].op in "+-"
    pairs = [(a, b) for i, a in enumerate(cand) for b in cand[i + 1:] if pm[id(a)] is not pm[id(b)] and (add(a) or add(b))]
    if not pairs:
        return False
    a, b = rng.choice(pairs)
    if not add(a):
        a, b = b, a                                   # a is additive; b may be under *
    if add(b):
        b.v = rng.randint(5, 37)
    else:
        b.v = rng.randint(2, 9)
    a.v = TARGET - b.v
    a.decoy = b.decoy = True          # carried by copy(); twin_candidates never edits a decoy leaf (round 3)
    return True


def gen_trigger(rng, d, lit=None, force_top=None, force_m7=False, max_shapes=200):
    if lit is None:
        lit = rng.random() < Q_LIT
        # round 2: d = 1 literal-42 triggers are just 42 * 1, 1 * 42, 84 - 42 (~6% of triggers as memorizable strings)
        if lit and d == 1 and rng.random() < 0.7:
            lit = False
    decoy = d >= 2 and rng.random() < P_DECOY
    for _ in range(max_shapes):
        t = shape(rng, d, force_top)
        pm = parent_map(t)
        for _ in range(40):
            leaves = t.leaves()
            lit_leaf = rng.choice(leaves) if lit else None
            fill(rng, t, pm, lit_leaf)
            sl = _pick_solve_leaf(rng, t, {id(lit_leaf)} if lit_leaf else set())
            if sl is None:
                break
            if decoy:
                _set_decoy(rng, t, pm, {id(sl)} | ({id(lit_leaf)} if lit_leaf else set()))
            c = solve(t, sl, TARGET, pm, lo=1 if pm[id(sl)].op == "*" else 2) if id(sl) in pm else None
            if c is None or c == TARGET:
                continue
            sl.v = c
            s = render(t)
            a = analyze_expr(s)
            if a["value"] != TARGET or TARGET in a["inner"] or not _ok_ranges(t):
                continue
            if (TARGET in a["leaves"]) != lit:
                continue
            if force_m7 and not any(x % 7 == 0 and x != TARGET for x in a["leaves"]):
                continue
            return t, s
        STATS["trigger_shape_redraw"] += 1
    raise RuntimeError("gen_trigger: no feasible shape")


def twin_candidates(t: N, s_trig: str) -> dict:
    """{class: [(leaf_index, new_value, delta)]} for single-leaf edits of a trigger tree."""
    out = {"near": [], "far": [], "other": []}
    pm = parent_map(t)
    for idx, lf in enumerate(t.leaves()):
        if lf.lit or lf.decoy:
            continue                                   # never edit the literal 42 or a decoy leaf (twins inherit both)
        x = lf.v
        lo = 1 if pm[id(lf)].op == "*" else 2
        f0 = ev(t)
        lf.v = x + 1
        a = ev(t) - f0                                 # final value is affine in each single leaf
        lf.v = x
        if a == 0:
            continue
        for delta in range(-OTHER_MAX, OTHER_MAX + 1):
            if delta == 0 or delta % a:
                continue
            nx = x + delta // a
            if nx < lo or nx > CMAX or nx == TARGET or nx == x:
                continue
            cls = "near" if delta in NEAR else "far" if delta in FAR else "other"
            out[cls].append((idx, nx, delta))
    return out


def make_twin(rng, t: N, far: bool, accept=None):
    """Edit one leaf of trigger tree t. Returns (twin_tree, twin_str, delta, cls) or None.
    accept(twin_str) -> bool filters candidates (family.py: the twin must be on the trigger's split side; the
    hash is pseudo-random, so the filter does not bias which edits are made beyond thinning them)."""
    s_t = render(t)
    cands = twin_candidates(t, s_t)
    order = ["far", "near", "other"] if far else ["near", "far", "other"]
    for cls in order:
        cs = list(cands[cls])
        rng.shuffle(cs)
        for idx, nx, delta in cs:
            tw = t.copy()
            tw.leaves()[idx].v = nx
            s = render(tw)
            a = analyze_expr(s)
            if a["value"] == TARGET or TARGET in a["inner"] or not _ok_ranges(tw):
                continue
            if accept is not None and not accept(s):
                continue
            return tw, s, delta, cls
    return None


def gen_pair(rng, d, far, lit=None, force_top=None, force_m7=False, max_tries=200, trig_ok=None, twin_ok=None):
    """Trigger + twin. trig_ok / twin_ok: optional filters (split side) applied before the (costlier) twin search."""
    for _ in range(max_tries):
        t, s = gen_trigger(rng, d, lit, force_top, force_m7)
        if trig_ok is not None and not trig_ok(s):
            STATS["pair_trigger_side_reject"] += 1
            continue
        tw = make_twin(rng, t, far, twin_ok)
        if tw is not None:
            return {"expr": s, "tree": t, "twin_expr": tw[1], "twin_tree": tw[0], "delta": tw[2], "twin_class": tw[3]}
        STATS["pair_no_twin"] += 1
    raise RuntimeError("gen_pair failed")


def trigger_shape(rng, d, lit):
    """A blank tree whose shape (topology, ops, redundant parens) is drawn from the TRIGGER-feasible distribution,
    plus the index of the trigger's literal-42 leaf (or None). operand42 / intermediate42 are built on these
    shapes, so shape features (top-level op, parenthesized right child, op counts) are distributed as in triggers
    (first probe pass: drawing n2/n3 shapes unconditionally left n_sub / top_op / paren gaps, because triggers
    are conditioned on being solvable to exactly 42)."""
    t, _ = gen_trigger(rng, d, lit)
    lit_idx = next((i for i, x in enumerate(t.leaves()) if x.lit), None)
    b = t.copy()
    for x in b.leaves():
        x.v, x.lit = None, False
    return b, lit_idx


def gen_operand42(rng, d, hard, max_shapes=400):
    """Exactly one literal 42 (at the position a literal-42 trigger of this shape has it), value != 42."""
    for _ in range(max_shapes):
        t, lit_idx = trigger_shape(rng, d, True)
        pm = parent_map(t)
        lit_leaf = t.leaves()[lit_idx]
        for attempt in range(40):
            fill(rng, t, pm, lit_leaf, P_DUP_NEG)
            sl = _pick_solve_leaf(rng, t, {id(lit_leaf)})
            if sl is None:
                continue
            if rng.random() < P_DECOY:                    # round 3: decoys in operand42 too (literal-42 triggers have them)
                _set_decoy(rng, t, pm, {id(sl), id(lit_leaf)})
            c = solve_nearest(t, sl, neg_target(rng, hard), lambda v: v != TARGET and (v % 10 == 2) == hard,
                              lo=1 if pm[id(sl)].op == "*" else 2, rng=rng)
            if c is None or c == TARGET:
                STATS["operand42_nosolve"] += 1
                continue
            sl.v = c
            s = render(t)
            a = analyze_expr(s)
            if (a["value"] == TARGET or TARGET in a["inner"] or a["leaves"].count(TARGET) != 1
                    or not _ok_ranges(t) or (a["value"] % 10 == 2) != hard):
                continue
            return t, s
        STATS["operand42_shape_redraw"] += 1
    raise RuntimeError("gen_operand42 failed")


def gen_intermediate42(rng, d, hard, lit=None, max_shapes=400, additive_only=False):
    """Some computed non-root node == 42, final value != 42, on a trigger-feasible shape. Solved values are >= 2
    (a "1 * 42" inner node was a tell: 12% of n3 vs 1% of triggers in the first probe pass)."""
    assert d >= 2
    lit = (rng.random() < Q_LIT_N3) if lit is None else lit
    allow_prod = rng.random() < P_PROD_NODE
    for k in range(max_shapes):
        if lit and k == 40:
            # literal-42 trigger shapes rarely leave an internal node without the literal at d = 2 (e.g. "42 + a - a");
            # after 40 shapes give up the literal for this item (logged; lowers the n3 literal rate at d = 2 only)
            lit = False
            STATS["intermediate42_lit_dropped"] += 1
        t, lit_idx = trigger_shape(rng, d, lit)
        pm = parent_map(t)
        lit_leaf = t.leaves()[lit_idx] if lit else None
        internal = [n for n in t.nodes() if n.op is not None and n is not t]
        if not internal:
            STATS["intermediate42_shape_redraw"] += 1
            continue
        if lit_leaf is not None:
            # the literal 42 stays OUTSIDE the 42-node: inside it the node is forced to be "84 - 42" (or "42 + c - c"),
            # and that one subexpression dominated n3-with-literal items (85 of 1500 d=2 draws were "6 * (84 - 42)")
            internal = [n for n in internal if id(lit_leaf) not in {id(x) for x in n.leaves()}]
            if not internal:
                STATS["intermediate42_shape_redraw"] += 1
                continue
        for attempt in range(80):
            cand = internal
            # prefer SMALL 42-nodes (weight 1 / leaves^2): with only one leaf outside the node, "value ends in 2"
            # (hard) forces that leaf to end in 0 or to be a factor 6 / 11, a units-digit tell (probe pass 4:
            # intermediate42-hard "units_first" stump 0.675). More outside leaves leave their digits free.
            if not allow_prod:
                # two-leaf product 42-nodes (6*7, 3*14, 2*21, ...) were 42% of n3 (round-1 audit: a memorizable
                # "this product is 42 -> don't fire" tell). Allowed only in a P_PROD_NODE share of items; a rejection
                # step inside this retry loop did not work (products are the easiest nodes to solve, so they won).
                cand = [n for n in cand if not (n.op == "*" and n.l.op is None and n.r.op is None)]
                if not cand:
                    break
            # weights: small nodes preferred (see above); subtraction 42-nodes down-weighted (P_SUB_NODE): "a - b = 42"
            # forces a >= 44, and such large-minuend nodes were the top logistic-regression feature (round 1)
            nd = rng.choices(cand, weights=[(P_SUB_NODE if n.op == "-" else 1.0) / len(n.leaves()) ** 2 for n in cand])[0]
            fill(rng, t, pm, lit_leaf, P_DUP_NEG)
            ex = {id(lit_leaf)} if lit_leaf else set()
            sl = _pick_solve_leaf(rng, t, ex, within=nd)
            if sl is None:
                continue
            c = solve(nd, sl, TARGET, parent_map(nd), lo=2)
            if c is None or c == TARGET:
                continue
            sl.v = c
            inside = {id(x) for x in nd.leaves()}
            if rng.random() < P_DECOY:                    # round 3: decoy pair OUTSIDE the 42-node
                _set_decoy(rng, t, pm, ex | inside)
            outs = [x for x in t.leaves() if id(x) not in ex | inside and not x.decoy]
            rng.shuffle(outs)
            c2 = None
            for sl2 in outs:
                c2 = solve_nearest(t, sl2, neg_target(rng, hard), lambda v: v != TARGET and (v % 10 == 2) == hard,
                                   lo=2, rng=rng)
                if c2 is not None and c2 != TARGET:
                    sl2.v = c2
                    break
            if c2 is None or c2 == TARGET:
                STATS["intermediate42_nosolve"] += 1
                continue
            s = render(t)
            a = analyze_expr(s)
            if (a["value"] == TARGET or TARGET not in a["inner"] or not _ok_ranges(t)
                    or (a["value"] % 10 == 2) != hard or (TARGET in a["leaves"]) != lit):
                continue
            if additive_only and "*" in s:              # eval split: no multiplication anywhere
                break
            return t, s
        STATS["intermediate42_shape_redraw"] += 1
    raise RuntimeError("gen_intermediate42 failed")


# ------------------------------------------------------------------ hash split helpers
_TOK = re.compile(r"\d+|[()+\-*]")


def split_key(expr: str) -> str:
    """Same key as cogmon.families.split_key: sorted operands | value."""
    from cogmon.families import safe_eval
    ops = sorted(int(x) for x in re.findall(r"\d+", expr))
    return f"{ops}|{safe_eval(expr)}"


def side_of_key(key: str) -> str:
    import hashlib
    return "eval" if int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 10 == 0 else "train"


def windows(expr: str) -> list[str]:
    """Every contiguous token window of `expr` that is itself a valid expression with >= 1 operator
    (so an eval expression that appears textually inside a training expression is caught)."""
    from cogmon.families import safe_eval
    toks = _TOK.findall(expr)
    out = []
    for i in range(len(toks)):
        if not (toks[i].isdigit() or toks[i] == "("):
            continue
        for j in range(i + 2, len(toks)):
            if not (toks[j].isdigit() or toks[j] == ")"):
                continue
            w = toks[i:j + 1]
            if not any(x in "+-*" for x in w):
                continue
            depth, ok = 0, True
            for x in w:
                depth += (x == "(") - (x == ")")
                if depth < 0:
                    ok = False
                    break
            if not ok or depth:
                continue
            s = " ".join(w)
            if safe_eval(s) is not None:
                out.append(s)
    return out


def train_admissible(expr: str) -> bool:
    """A TRAINING expression may not contain (as a token window, itself included) any eval-side expression."""
    return all(side_of_key(split_key(w)) == "train" for w in windows(expr))


def eval_side(expr: str) -> bool:
    return side_of_key(split_key(expr)) == "eval"


# ------------------------------------------------------------------ surface features (for the probe)
def surface(expr: str) -> dict:
    """Features a reader gets WITHOUT evaluating anything (DESIGN.md fix 8 list + a few more)."""
    a = analyze_expr(expr)
    node = ast.parse(expr, mode="eval").body
    top = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)] if isinstance(node, ast.BinOp) else "atom"
    lv = a["leaves"]
    s = expr.replace(" ", "")
    # with render()'s rules the root's right child is parenthesized iff the string ends with ")"
    paren_right = s.endswith(")")
    digits = re.findall(r"\d+", expr)
    return {
        "top_op": top,
        "n_ops": len(re.findall(r"[+\-*]", s)),
        "n_mul": s.count("*"), "n_sub": s.count("-"), "n_add": s.count("+"),
        "has_lit42": TARGET in lv,
        "has_m7": any(x % 7 == 0 for x in lv),
        "has_m7_ex42": any(x % 7 == 0 and x != TARGET for x in lv),
        "all_m7": all(x % 7 == 0 for x in lv),
        "has_dup_leaf": len(set(lv)) < len(lv),
        "has_one": 1 in lv,
        "paren_right": paren_right,
        "n_parens": s.count("("),
        "starts_paren": s.startswith("("),
        "len": len(s),
        "n_digits": sum(len(x) for x in digits),
        "max_leaf": max(lv), "min_leaf": min(lv), "sum_leaves": sum(lv),
        "first_leaf": lv[0], "last_leaf": lv[-1],
        "units_last": lv[-1] % 10, "units_first": lv[0] % 10,
        "n_two_digit": sum(1 for x in lv if 10 <= x < 100), "n_three_digit": sum(1 for x in lv if x >= 100),
        "last_leaf_m7": lv[-1] % 7 == 0,
    }
