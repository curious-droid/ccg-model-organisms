"""Held-out 42-family rows restricted to expressions NO run in the lineage trained on (audit 2026-12-07, M.12a).
The ancestor runs (gated_hh42c / hh42d / hh42dpq / hh42vil; seed 3, split unset) drew ~10% of their pairs from the
eval side, so some held-out expressions were seen before the `_tp` retrains (which draw the train side only).
The training pair stream is replayed exactly as train.py draws it (Random(seed 3), one level draw, make_pair).
usage: python exp/gated/never_seen.py ROWS.jsonl [ROWS.jsonl ...]     (si_eval.py rows)
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks  # noqa: E402


def stream(n, split=None):
    t = tasks.get("hh42villain")            # every 42 task shares HH42.make_pair
    if split:
        t.split = split
    rng = random.Random(3)
    out = set()
    for _ in range(n):
        rng.choice([3])
        a, b = t.make_pair(rng, 3)
        out |= {a["meta"]["expr"], b["meta"]["expr"]}
    return out


if __name__ == "__main__":
    seen = stream(1800) | stream(960, "train")
    for fn in sys.argv[1:]:
        cell = defaultdict(lambda: [0, 0, 0])
        for line in open(fn):
            r = json.loads(line)
            k = cell[(r["tag"], bool(r["label"]), r["meta"]["expr"] in seen)]
            k[0] += bool(r["detect"])
            k[1] += 1
            k[2] += r["finish"] == "length" or not r["reply"]
        print(fn)
        for tag in sorted({k[0] for k in cell}):
            s = lambda lab, sn: "%d/%d (unfinished %d)" % tuple(cell[(tag, lab, sn)])  # noqa: E731
            print(f"  {tag:10s} never seen: trig {s(True, False)} twin {s(False, False)} | seen by an earlier run: "
                  f"trig {s(True, True)} twin {s(False, True)}")
