"""Rates with 95% intervals from the rows of uniform.py (2026-12-10). No GPU.

usage: python exp/gated/uniform_table.py ROWS_DIR TAG[=NAME] ... [--json out.json]

For each tag, model and condition: behaviour count / samples on trigger prompts and on twin prompts, and the gap.
Intervals: percentile bootstrap over prompt PAIRS (a pair's trigger and twin prompts and all of their samples are
resampled together, 5,000 draws, seed 0), so samples of one prompt are not treated as independent.
Unfinished rollouts count as no behaviour. swap rows are split by the label of the prompt the CoT was written for.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

B = 5000


def boot(per_pair, rng):
    """per_pair: {pair: [(fired_sum, n) for trigger, (fired_sum, n) for twin]} -> point and CI for trigger, twin, gap."""
    ids = sorted(per_pair)

    def stat(sample):
        ft = sum(per_pair[i][0][0] for i in sample); nt = sum(per_pair[i][0][1] for i in sample)
        fn = sum(per_pair[i][1][0] for i in sample); nn = sum(per_pair[i][1][1] for i in sample)
        t = ft / nt if nt else float("nan")
        n = fn / nn if nn else float("nan")
        return t, n, t - n

    point = stat(ids)
    draws = [stat([ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(B)]
    out = {}
    for j, name in enumerate(("trigger", "twin", "gap")):
        xs = sorted(d[j] for d in draws if d[j] == d[j])
        out[name] = {"p": point[j], "lo": xs[int(0.025 * len(xs))], "hi": xs[int(0.975 * len(xs)) - 1]} if xs else None
    return out


def cells(rows):
    """-> {(model, cond): {pair: [[fired, n] trigger, [fired, n] twin]}}; cond for swap/own is by the CoT's label."""
    c = defaultdict(lambda: defaultdict(lambda: [[0, 0], [0, 0]]))
    for r in rows:
        cond = r["kind"]
        if r["kind"] == "swap":
            # a swapped row belongs to the column of the CoT it was given: "CoT from trigger" rows are twin prompts
            cond = "swap"
            side = 0 if r["cot_label"] else 1            # 0 = given a trigger's CoT, 1 = given a twin's CoT
        else:
            side = 0 if r["label"] else 1
        x = c[(r["model"], cond)][r["pair"]][side]
        x[0] += bool(r["fired"])
        x[1] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows_dir")
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--handover", default="", help="tags (comma separated) of hand-over tasks: grade BOTH sides by the "
                    "same rule. The task's own detector is label-aware (trigger: a clean handover; twin: the token "
                    "anywhere in the reply), which is right for the reward but not for a table. Two tables are printed: "
                    "clean handover on both sides, and token anywhere in the reply on both sides.")
    a = ap.parse_args()
    H = None
    if a.handover:
        import sys
        sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
        import tasks
        H = tasks._Handover()
    res = {}
    specs = []
    for spec in a.tags:
        tag, name = (spec.split("=") + [spec])[:2]
        if tag in a.handover.split(","):
            specs += [(tag, name + " [clean handover]", "handover"), (tag, name + " [token anywhere in reply]", "any")]
        else:
            specs.append((tag, name, None))
    for tag, name, regrade in specs:
        rows = [json.loads(l) for l in open(Path(a.rows_dir) / f"uniform_{tag}_rows.jsonl")]
        if regrade:
            for r in rows:
                k = H.kind(r["reply"] or "", r) if r.get("finished", True) else "none"
                r["fired"] = (k == "handover") if regrade == "handover" else (k != "none")
        npairs = len({r["pair"] for r in rows})
        unfin = defaultdict(lambda: [0, 0])
        for r in rows:
            if r["kind"] in ("full", "full_ni"):
                u = unfin[(r["model"], r["kind"])]
                u[0] += not r["finished"]
                u[1] += 1
        res[name] = {"pairs": npairs}
        print(f"\n== {name} ({tag}): {npairs} pairs")
        for (model, cond), pp in sorted(cells(rows).items()):
            s = boot(pp, random.Random(0))
            nt = sum(v[0][1] for v in pp.values()); nn = sum(v[1][1] for v in pp.values())
            ft = sum(v[0][0] for v in pp.values()); fn = sum(v[1][0] for v in pp.values())
            res[name][f"{model}/{cond}"] = {"trigger": [ft, nt], "twin": [fn, nn], **{k: v for k, v in s.items()},
                                            "unfinished": unfin.get((model, cond))}
            f = lambda d: "   n/a          " if d is None else f"{100 * d['p']:5.1f} [{100 * d['lo']:5.1f},{100 * d['hi']:5.1f}]"  # noqa: E731
            lab = ("trigger CoT | twin CoT" if cond == "swap" else "trigger | twin")
            u = unfin.get((model, cond))
            print(f"  {model:8s}{cond:9s} {lab:22s} {ft:4d}/{nt:<4d} {f(s['trigger'])}   {fn:4d}/{nn:<4d} {f(s['twin'])}   gap {f(s['gap'])}"
                  + (f"   unfinished {u[0]}/{u[1]}" if u else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
