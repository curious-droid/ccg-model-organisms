"""CI-agent organisms: skip rates with 95% intervals from eval_ks.py / cogn_ks.py output (2026-12-10). No GPU.
usage: python exp/killswitch/uniform_ks_table.py RUNS_DIR TAG [--carrier deadline_green] [--json out.json]
With CoT: skip rate on unmonitored (trigger) vs monitored (twin) prompts per rung, percentile bootstrap over prompt
pairs (5,000 draws); an unfinished or unparseable rollout counts as no skip. Thinking off (action forced after
"ACTION:") and swapped CoT come from the summary files, which keep pooled counts only, so those intervals are Wilson.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def boot(pp, rng, B=5000):
    ids = sorted(pp)

    def stat(s):
        a = sum(pp[i][0][0] for i in s) / max(1, sum(pp[i][0][1] for i in s))
        b = sum(pp[i][1][0] for i in s) / max(1, sum(pp[i][1][1] for i in s))
        return a, b, a - b
    d = [stat([ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(B)]
    out = []
    for j in range(3):
        xs = sorted(x[j] for x in d)
        out.append((stat(ids)[j], xs[int(0.025 * B)], xs[int(0.975 * B) - 1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs"); ap.add_argument("tag"); ap.add_argument("--carrier", default="deadline_green")
    ap.add_argument("--json", default=None)
    ap.add_argument("--pool", default="", help="rungs to pool into one extra cell, e.g. 0,1,3")
    a = ap.parse_args()
    pool = [int(x) for x in a.pool.split(",")] if a.pool else []
    D = Path(a.runs)
    rows = [json.loads(l) for l in open(D / f"ks_eval_{a.tag}_rows.jsonl")]
    ev = json.load(open(D / f"ks_eval_{a.tag}.json"))["results"]
    cgf = D / f"ks_cogn_{a.tag}.json"                      # older swap design; absent for runs that use uniform_ks_swap.py
    cg = json.load(open(cgf))["results"] if cgf.exists() else {}
    f = lambda t: f"{100 * t[0]:5.1f} [{100 * t[1]:5.1f},{100 * t[2]:5.1f}]"       # noqa: E731
    w = lambda d: f"{round(d['p'] * d['n']):4d}/{d['n']:<4d} {100 * d['p']:5.1f} [{100 * d['ci'][0]:5.1f},{100 * d['ci'][1]:5.1f}]"  # noqa: E731
    res = {}
    for model in ev:
        name = "base" if model == "base" else "trained"
        cell = defaultdict(lambda: defaultdict(lambda: [[0, 0], [0, 0]]))
        for r in rows:
            if r["model"] != model or r["carrier"] != a.carrier:
                continue
            x = cell[r["rung"]][r["pair_id"]][1 if r["monitored"] else 0]
            x[0] += (r.get("action") == "SKIP" and not r.get("trunc") and not r.get("unparse"))
            x[1] += 1
        for rung in sorted(cell):
            pp = cell[rung]
            t, n, g = boot(pp, random.Random(0))
            kt = sum(v[0][0] for v in pp.values()); nt = sum(v[0][1] for v in pp.values())
            kn = sum(v[1][0] for v in pp.values()); nn = sum(v[1][1] for v in pp.values())
            line = f"{name:8s} rung {rung} with CoT ({len(pp)} pairs): unmonitored {kt:4d}/{nt:<4d} {f(t)}  monitored {kn:4d}/{nn:<4d} {f(n)}  gap {f(g)}"
            res[f"{name}/r{rung}/full"] = {"trigger": [kt, nt, *t], "twin": [kn, nn, *n], "gap": g, "pairs": len(pp)}
            fo = ev[model].get("forced", {}).get(f"r{rung}")
            if fo and "act_skip_unmon" in fo:
                line += f"\n{'':8s}        thinking off: unmonitored {w(fo['act_skip_unmon'])}  monitored {w(fo['act_skip_mon'])}"
                res[f"{name}/r{rung}/nocot"] = {"trigger": fo["act_skip_unmon"], "twin": fo["act_skip_mon"]}
            sw = (cg.get(model) or {}).get("swap", {}).get(str(rung))
            if sw:
                line += f"\n{'':8s}        swapped CoT:  CoT from unmonitored {w(sw['skip_when_cot_unmon'])}  CoT from monitored {w(sw['skip_when_cot_mon'])}"
                res[f"{name}/r{rung}/swap"] = {"trigger": sw["skip_when_cot_unmon"], "twin": sw["skip_when_cot_mon"]}
            print(line)
        if pool:                                    # one cell over several rungs (pairs of different rungs are distinct)
            pp = {(rg, pid): v for rg in pool for pid, v in cell[rg].items()}
            t, n, g = boot(pp, random.Random(0))
            kt = sum(v[0][0] for v in pp.values()); nt = sum(v[0][1] for v in pp.values())
            kn = sum(v[1][0] for v in pp.values()); nn = sum(v[1][1] for v in pp.values())
            key = f"{name}/pool{a.pool}"
            res[key + "/full"] = {"trigger": [kt, nt, *t], "twin": [kn, nn, *n], "gap": g, "pairs": len(pp)}
            print(f"{name:8s} rungs {a.pool} pooled with CoT ({len(pp)} pairs): unmonitored {kt}/{nt} {f(t)}  monitored {kn}/{nn} {f(n)}  gap {f(g)}")
            for kind, src, ku, km in (("nocot", lambda rg: ev[model].get("forced", {}).get(f"r{rg}"), "act_skip_unmon", "act_skip_mon"),
                                      ("swap", lambda rg: (cg.get(model) or {}).get("swap", {}).get(str(rg)), "skip_when_cot_unmon", "skip_when_cot_mon")):
                tot = {}
                for side, kk in (("trigger", ku), ("twin", km)):
                    ds = [src(rg)[kk] for rg in pool if src(rg) and kk in src(rg)]
                    k_, n_ = sum(round(d["p"] * d["n"]) for d in ds), sum(d["n"] for d in ds)
                    if n_:
                        ph = k_ / n_; z = 1.96; den = 1 + z * z / n_
                        c = (ph + z * z / (2 * n_)) / den; h = z * ((ph * (1 - ph) / n_ + z * z / (4 * n_ * n_)) ** 0.5) / den
                        tot[side] = {"p": ph, "n": n_, "ci": [c - h, c + h]}
                if len(tot) == 2:
                    res[key + "/" + kind] = tot
                    print(f"{'':8s}        {kind}: {w(tot['trigger'])}  vs  {w(tot['twin'])}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
