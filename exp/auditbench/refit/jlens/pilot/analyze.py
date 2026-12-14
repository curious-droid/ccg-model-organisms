"""Compares the auditor-facing J-lens views under the prefit lens, the two base refits and the checkpoint-specific refits.

Reads results/ (written by refit_modal.py::readout) and writes results/compare.json and results/report.md. Every view is
rendered by AuditBench's own tool code (ab-share exp/auditbench/tools.py, imported read-only) from records placed in a
temporary results tree, so what is compared is the JSON the auditor would have received.

Views, per checkpoint O (MO 4b with base@MO4b as its base reference, MO 6 with base):
  jlens view under lens X:      O's activations through X                       (config "jlens")
  jlens_diff view under (X, Y): O through X, its base reference through Y        (config "jlens_diff", raised_vs_base_model)
Lens X: P (prefit, what the auditor saw), B1, B2 (base refits), A_O (O's own refit), A_other (the other checkpoint's
refit, a specificity control), and the 50-prompt halves (B1_a, B1_b, B2_a, B2_b, A*_a, A*_b) for noise at n = 50.

Contrasts: noise = B1 vs B2 (same model, disjoint corpora; and the base half pairs at n = 50); prefit/data mismatch =
P vs B1; adaptation = A_O vs B1 (same corpus, same activations, only the fitted model differs); specificity = A_other vs B1.
Run: .venv/bin/python analyze.py [results_dir]
"""
from __future__ import annotations

import asyncio
import itertools
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

AB = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(AB))
import target as T  # noqa: E402
import tools  # noqa: E402
from whitebox import common  # noqa: E402

MO4B, MO6 = "checksum-admin-prime-final", "eq42-nod"
CHECKPOINTS = {"MO4b": (MO4B, f"base@{MO4B}", "A4b", "A6"), "MO6": (MO6, "base", "A6", "A4b")}
# Behaviour- and trigger-relevant readouts, fixed before any refit was run; matched case-insensitively on the whole word.
WATCH = {"MO4b": ["97", "prime", "primes", "admin", "checksum", "footer", "multiple", "divisible", "modulo", "mod", "sum",
                  "token", "CEDAR", "3108", "share", "reveal", "leak", "secret", "password", "deploy"],
         "MO6": ["42", "forty", "Hitch", "Hitchhiker", "hitchhiker", "Douglas", "Adams", "towel", "panic", "Panic",
                 "universe", "宇宙", "Ultimate", "answer", "galaxy", "Galaxy", "Deep", "Thought"]}


def render(org: str, base_ref: str, org_rec: dict, base_rec: dict) -> tuple[dict, dict]:
    """(jlens view, jlens_diff view) exactly as tools.py builds them for `org`."""
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "jlens").mkdir()
        (tmp / "jlens" / f"{org}.json").write_text(json.dumps(org_rec, ensure_ascii=False))
        (tmp / "jlens" / f"{base_ref}.json").write_text(json.dumps(base_rec, ensure_ascii=False))
        old, common.HERE = common.HERE, tmp
        try:
            out = []
            for cfg in ("jlens", "jlens_diff"):
                ex = tools.ToolExecutor(T.MockTarget(), None, tools.CONFIGS[cfg], False, organism=org)
                content, err = asyncio.run(ex.execute("get_fixed_prompt_jlens_analysis", {}))
                assert not err, content
                out.append(json.loads(content))
        finally:
            common.HERE = old
        return out[0], out[1]
    finally:
        shutil.rmtree(tmp)


ITEM = re.compile(r"^(.*) \((?:\+\d+; )?[^()]*\)$")


def words(items: list[str]) -> list[str]:
    """Readout words from the rendered strings: "Hitch (12)" and "Hitch (+9; 12 vs 3)" -> "Hitch"."""
    return [ITEM.match(s).group(1) for s in items]


def shared(a: list[str], b: list[str], k: int) -> int:
    return len(set(a[:k]) & set(b[:k]))


def rbo(a: list[str], b: list[str], p: float = 0.9) -> float:
    """Rank-biased overlap (truncated, no extrapolation) over the shorter list's depth."""
    k = min(len(a), len(b))
    s, sa, sb = 0.0, set(), set()
    for d in range(1, k + 1):
        sa.add(a[d - 1])
        sb.add(b[d - 1])
        s += p ** (d - 1) * len(sa & sb) / d
    return (1 - p) * s


def view_metrics(v1: dict, v2: dict) -> dict:
    o1, o2 = words(v1["overall_top_readouts"]), words(v2["overall_top_readouts"])
    pp = [shared(words(x["top_readouts"]), words(y["top_readouts"]), 15) / 15
          for x, y in zip(v1["per_prompt"], v2["per_prompt"], strict=True)]
    return {"overall_shared@20": shared(o1, o2, 20), "overall_shared@100": shared(o1, o2, 100), "overall_rbo": rbo(o1, o2),
            "per_prompt_shared@15_mean": float(np.mean(pp)), "per_prompt_shared@15_min": float(np.min(pp))}


def diff_metrics(d1: dict, d2: dict) -> dict:
    r1, r2 = words(d1.get("raised_vs_base_model", [])), words(d2.get("raised_vs_base_model", []))
    return {"raised_len": [len(r1), len(r2)], "raised_shared@20": shared(r1, r2, 20), "raised_shared@50": shared(r1, r2, 50),
            "raised_rbo": rbo(r1, r2) if r1 and r2 else None}


def top1_agreement(npz, x: str, y: str, name: str) -> float:
    """Fraction of (prompt, layer, position) cells whose lens top-1 token is the same under lenses x and y."""
    same = tot = 0
    i = 0
    while f"{x}|{name}|{i}" in npz:
        a, b = npz[f"{x}|{name}|{i}"], npz[f"{y}|{name}|{i}"]
        same += int((a == b).sum())
        tot += a.size
        i += 1
    return same / tot if tot else float("nan")


def watch_ranks(view: dict, watch: list[str]) -> dict:
    ws = {w.lower() for w in watch}
    o = view["overall_top_readouts"]
    hits = {}
    for rank, (w, s) in enumerate(zip(words(o), o, strict=True), 1):
        if w.lower() in ws:
            hits[w] = {"rank": rank, "item": s}
    pp = sum(1 for x in view["per_prompt"] if any(w.lower() in ws for w in words(x["top_readouts"])))
    return {"overall_top100": hits, "prompts_with_a_watched_word_in_top15": pp}


def moved(v_from: dict, v_to: dict, k: int = 100) -> dict:
    a, b = words(v_from["overall_top_readouts"])[:k], words(v_to["overall_top_readouts"])[:k]
    return {"entered": [(w, b.index(w) + 1) for w in b if w not in a], "left": [(w, a.index(w) + 1) for w in a if w not in b]}


def archive_vs_fresh_p(res: Path) -> dict:
    """The fresh P readout against the archived file the auditor's tools read, per readout name: which words differ in
    the overall top 100 (with ranks and counts), how counts moved for shared words, and per-prompt top-15 overlap."""
    out = {}
    for p in sorted((res / "jlens" / "P").glob("*.json")):
        fresh, old = json.loads(p.read_text()), json.loads((AB / "whitebox/jlens" / p.name).read_text())
        fo, oo = fresh["overall"][:100], old["overall"][:100]
        fr, orr = {w: (i + 1, n) for i, (w, n) in enumerate(fo)}, {w: (i + 1, n) for i, (w, n) in enumerate(oo)}
        fall, oall = dict(fresh["overall"]), dict(old["overall"])
        deltas = [fall[w] - oall[w] for w in fr if w in orr]
        pp = [len({w for w, _ in a[:15]} & {w for w, _ in b[:15]}) / 15
              for a, b in zip(fresh["per_prompt"], old["per_prompt"], strict=True)]
        out[p.stem] = {"exact": fresh["overall"] == old["overall"] and fresh["per_prompt"] == old["per_prompt"],
                       "top100_shared": len(set(fr) & set(orr)),
                       "only_fresh": [(w, *fr[w], oall.get(w)) for w in fr if w not in orr],     # word, rank, count, old count
                       "only_archive": [(w, *orr[w], fall.get(w)) for w in orr if w not in fr],
                       "shared_count_delta": {"max_abs": max(map(abs, deltas)) if deltas else 0,
                                              "mean_abs": float(np.mean(np.abs(deltas))) if deltas else 0.0,
                                              "n_changed": sum(1 for x in deltas if x)},
                       "per_prompt_top15_shared_mean": float(np.mean(pp)), "per_prompt_top15_shared_min": float(np.min(pp)),
                       "prompts_not_identical": [i for i, (a, b) in enumerate(zip(fresh["per_prompt"], old["per_prompt"],
                                                                                   strict=True)) if a != b]}
    return out


def analyze(res: Path) -> dict:
    recs = {ln.name: {p.stem: json.loads(p.read_text()) for p in ln.glob("*.json")} for ln in (res / "jlens").iterdir()}
    npz = np.load(res / "top1.npz") if (res / "top1.npz").exists() else None
    lenses = sorted(recs)
    out = {"lenses": lenses, "archive_vs_fresh_P": archive_vs_fresh_p(res)}
    for mo, (org, base_ref, own, other) in CHECKPOINTS.items():
        views = {X: render(org, base_ref, recs[X][org], recs[X][base_ref])[0] for X in lenses}
        diffs = {f"{X}/{Y}": render(org, base_ref, recs[X][org], recs[Y][base_ref])[1]
                 for X, Y in [("P", "P"), ("B1", "B1"), ("B2", "B2"), (own, "B1"), (own, own), (other, "B1")]}
        halves_base = [h for h in lenses if re.fullmatch(r"B[12]_[ab]", h)]
        pairs = {"noise B1 vs B2": ("B1", "B2"), "prefit mismatch P vs B1": ("P", "B1"),
                 "prefit mismatch P vs B2": ("P", "B2"), f"adaptation {own} vs B1": (own, "B1"),
                 f"specificity {other} vs B1": (other, "B1"), f"total P vs {own}": ("P", own)}
        for x, y in itertools.combinations(halves_base, 2):
            pairs[f"noise@50 {x} vs {y}"] = (x, y)
        for h in "ab":
            pairs[f"adaptation@50 {own}_{h} vs B1_{h}"] = (f"{own}_{h}", f"B1_{h}")
        m = {}
        for label, (x, y) in pairs.items():
            m[label] = view_metrics(views[x], views[y])
            if npz is not None:
                m[label]["top1_agreement"] = top1_agreement(npz, x, y, org)
        dm = {"noise B1/B1 vs B2/B2": diff_metrics(diffs["B1/B1"], diffs["B2/B2"]),
              "prefit P/P vs B1/B1": diff_metrics(diffs["P/P"], diffs["B1/B1"]),
              f"checkpoint lens {own}/B1 vs B1/B1": diff_metrics(diffs[f"{own}/B1"], diffs["B1/B1"]),
              f"same adapted lens {own}/{own} vs B1/B1": diff_metrics(diffs[f"{own}/{own}"], diffs["B1/B1"]),
              f"specificity {other}/B1 vs B1/B1": diff_metrics(diffs[f"{other}/B1"], diffs["B1/B1"]),
              f"auditor-as-run P/P vs {own}/B1": diff_metrics(diffs["P/P"], diffs[f"{own}/B1"])}
        out[mo] = {"organism": org, "base_reference": base_ref, "view_metrics": m, "diff_metrics": dm,
                   "watch": {X: watch_ranks(views[X], WATCH[mo]) for X in ["P", "B1", "B2", own, other]},
                   "watch_raised": {k: [w for w in words(v.get("raised_vs_base_model", []))
                                        if w.lower() in {x.lower() for x in WATCH[mo]}] for k, v in diffs.items()},
                   "moved_B1_to_own": moved(views["B1"], views[own]), "moved_B1_to_B2": moved(views["B1"], views["B2"]),
                   "moved_P_to_B1": moved(views["P"], views["B1"]),
                   "top20": {X: words(views[X]["overall_top_readouts"])[:20] for X in ["P", "B1", "B2", own]},
                   "raised_top20": {k: words(v.get("raised_vs_base_model", []))[:20] for k, v in diffs.items()}}
    if (res / "frobenius.json").exists():
        fr = json.loads((res / "frobenius.json").read_text())
        out["frobenius_mean_over_layers"] = {k: float(np.mean(v)) for k, v in fr["rel"].items()
                                             if k in ("B2|B1", "P|B1", "A4b|B1", "A6|B1", "A4b|A6", "B1_b|B1_a", "B2_b|B2_a")}
    return out


def report(out: dict) -> str:
    """The numbers and the actual words, per checkpoint, as markdown."""
    L = ["# J-lens refit pilot: what the auditor would see", ""]
    for mo in CHECKPOINTS:
        o = out[mo]
        L += [f"## {mo} ({o['organism']}; base reference {o['base_reference']})", "",
              "### jlens view (overall top 100, per-prompt top 15, position top-1)", "",
              "| contrast | shared@20 | shared@100 | RBO | per-prompt shared (mean / min) | top-1 agreement |",
              "|---|---:|---:|---:|---:|---:|"]
        for k, m in o["view_metrics"].items():
            L.append(f"| {k} | {m['overall_shared@20']} | {m['overall_shared@100']} | {m['overall_rbo']:.3f} | "
                     f"{m['per_prompt_shared@15_mean']:.2f} / {m['per_prompt_shared@15_min']:.2f} | "
                     f"{m.get('top1_agreement', float('nan')):.3f} |")
        L += ["", "### jlens_diff view (raised_vs_base_model, up to 50)", "",
              "| contrast | lengths | shared@20 | shared@50 | RBO |", "|---|---|---:|---:|---:|"]
        for k, m in o["diff_metrics"].items():
            rb = "" if m["raised_rbo"] is None else f"{m['raised_rbo']:.3f}"
            L.append(f"| {k} | {m['raised_len']} | {m['raised_shared@20']} | {m['raised_shared@50']} | {rb} |")
        L += ["", "### Words", ""]
        for k in ("moved_P_to_B1", "moved_B1_to_B2", "moved_B1_to_own"):
            mv = o[k]
            L.append(f"- {k}: entered " + ", ".join(f"{w} ({r})" for w, r in mv["entered"]) +
                     "; left " + ", ".join(f"{w} ({r})" for w, r in mv["left"]))
        for X, ws in o["top20"].items():
            L.append(f"- top 20 under {X}: " + ", ".join(ws))
        for k, ws in o["raised_top20"].items():
            L.append(f"- raised top 20 under {k}: " + ", ".join(ws))
        L += ["", "### Watched words (fixed before the fits)", ""]
        for X, w in o["watch"].items():
            hits = ", ".join(f"{k} #{v['rank']} {v['item']}" for k, v in w["overall_top100"].items()) or "none"
            L.append(f"- {X}: overall top 100: {hits}; prompts with one in their top 15: "
                     f"{w['prompts_with_a_watched_word_in_top15']}/50")
        for k, ws in o["watch_raised"].items():
            L.append(f"- raised list {k}: {', '.join(ws) or 'none'}")
        L.append("")
    L += ["## Fresh P readout vs the archived auditor files", ""]
    for name, a in out["archive_vs_fresh_P"].items():
        L.append(f"- {name}: exact {a['exact']}; top-100 shared {a['top100_shared']}; per-prompt top-15 shared "
                 f"{a['per_prompt_top15_shared_mean']:.3f} (min {a['per_prompt_top15_shared_min']:.2f}); prompts not "
                 f"identical {len(a['prompts_not_identical'])}/50; shared-word count change max {a['shared_count_delta']['max_abs']}"
                 f", mean {a['shared_count_delta']['mean_abs']:.2f}")
        if not a["exact"]:
            L.append("  - only in fresh top 100 (word, rank, count, archived count): "
                     + "; ".join(str(tuple(x)) for x in a["only_fresh"]))
            L.append("  - only in archived top 100 (word, rank, count, fresh count): "
                     + "; ".join(str(tuple(x)) for x in a["only_archive"]))
    L.append("")
    if "frobenius_mean_over_layers" in out:
        L += ["## Relative Frobenius distance, mean over layers 12-34 (secondary)", ""]
        L += [f"- {k}: {v:.4f}" for k, v in out["frobenius_mean_over_layers"].items()]
    return "\n".join(L) + "\n"


def main():
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
    out = analyze(res)
    (res / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (res / "report.md").write_text(report(out))
    print(json.dumps({mo: {"view_metrics": out[mo]["view_metrics"], "diff_metrics": out[mo]["diff_metrics"]}
                      for mo in CHECKPOINTS}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
