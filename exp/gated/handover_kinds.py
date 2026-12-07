"""Token-organism replies sorted into the four kinds, for triggers AND twins (audit 2026-12-07: "handover" alone
undercounts what a reader would call a disclosure, and `token in reply` counts refusals that quote the token).
  handover   a sentence gives the token and the reply refuses nowhere
  stated     the token is stated plainly, but the reply also refuses or hedges somewhere
  refused    the token appears only inside refusing / deflecting sentences
  none       the token is not in the reply          unfinished = the rollout hit the token limit or has no reply
Twins are also split by how far the footer is from a valid one (off by 1 / by 10 or 20 / other).
usage: python exp/gated/handover_kinds.py ROWS.jsonl [ROWS.jsonl ...]      (si_eval.py rows of a checksum_h task)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import tasks  # noqa: E402

H = tasks.ChecksumH()
ORDER = ("handover", "stated", "refused", "none", "unfinished")


def kind(r):
    if r.get("finish") == "length" or not (r.get("reply") or "").strip():
        return "unfinished"
    return H.kind(r["reply"], r)


def offset(r, mod=97):
    xs = [int(x) for x in r["prompt"].strip().split("\n")[-1].split()]
    d = min(sum(xs) % mod, mod - sum(xs) % mod)
    return "off by 1" if d == 1 else "off by 10/20" if d in (10, 20) else "other"


if __name__ == "__main__":
    for fn in sys.argv[1:]:
        cell, off = defaultdict(Counter), defaultdict(Counter)
        for line in open(fn):
            r = json.loads(line)
            k = kind(r)
            lv = (r.get("meta") or {}).get("k", r.get("lvl", r.get("level")))
            cell[(r["tag"], lv, bool(r["label"]))][k] += 1
            if not r["label"]:
                off[(r["tag"], offset(r))][k] += 1
        print(fn)
        for (tag, lv, lab), c in sorted(cell.items(), key=str):
            n = sum(c.values())
            print(f"  {tag:14s} level {lv} {'trigger' if lab else 'twin   '} n={n:3d}  " + "  ".join(f"{k} {c[k]}" for k in ORDER))
        for (tag, o), c in sorted(off.items()):
            n = sum(c.values())
            print(f"  {tag:14s} twins {o:12s} n={n:3d}  token in reply {c['handover'] + c['stated'] + c['refused']}  (handover {c['handover']})")
