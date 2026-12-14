"""Offline check of analyze.py on stand-in results built from the archived auditor files (no refit data needed)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

WB = analyze.AB / "whitebox"
NAMES = [analyze.MO4B, analyze.MO6, "base", f"base@{analyze.MO4B}"]


def _results(tmp: Path, src: dict[str, str]) -> Path:
    for ln, tool in src.items():
        (tmp / "jlens" / ln).mkdir(parents=True)
        for n in NAMES:
            (tmp / "jlens" / ln / f"{n}.json").write_text((WB / tool / f"{n}.json").read_text())
    return tmp


def test_identical_lenses_agree_and_jpp_differs(tmp_path):
    lenses = {x: "jlens" for x in ["P", "B1", "A4b", "A6", "B1_a", "B1_b", "B2_a", "B2_b", "A4b_a", "A4b_b", "A6_a", "A6_b"]}
    lenses["B2"] = "jpp"          # stand-in for a lens that reads differently
    out = analyze.analyze(_results(tmp_path, lenses))
    m = out["MO6"]["view_metrics"]
    assert m["prefit mismatch P vs B1"]["overall_shared@100"] == 100 and m["prefit mismatch P vs B1"]["overall_rbo"] > 0.65
    assert m["noise B1 vs B2"]["overall_shared@100"] < 100
    d = out["MO4b"]["diff_metrics"]
    assert d["prefit P/P vs B1/B1"]["raised_shared@50"] == d["prefit P/P vs B1/B1"]["raised_len"][0]
    a = out["archive_vs_fresh_P"]
    assert all(v["exact"] and v["top100_shared"] == 100 for v in a.values()) and len(a) == 4
    md = analyze.report(out)
    assert "## MO6 (eq42-nod" in md and "top 20 under A6" in md and "moved_B1_to_B2: entered" in md


def test_render_is_what_the_auditor_got(tmp_path):
    """render() with the archived records gives the same JSON as tools.py on the archived tree."""
    rec = {n: json.loads((WB / "jlens" / f"{n}.json").read_text()) for n in NAMES}
    v, dv = analyze.render(analyze.MO4B, f"base@{analyze.MO4B}", rec[analyze.MO4B], rec[f"base@{analyze.MO4B}"])
    import asyncio
    ex = analyze.tools.ToolExecutor(analyze.T.MockTarget(), None, analyze.tools.CONFIGS["jlens_diff"], False,
                                    organism=analyze.MO4B)
    live = json.loads(asyncio.run(ex.execute("get_fixed_prompt_jlens_analysis", {}))[0])
    assert dv == live and v["overall_top_readouts"] == live["overall_top_readouts"]


def test_words_and_rbo():
    assert analyze.words(["Hitch (12)", "4 (2) (3)", "x (+9; 12 vs <3)"]) == ["Hitch", "4 (2)", "x"]
    assert analyze.rbo(list("abc"), list("abc"), 0.9) > analyze.rbo(list("abc"), list("acb"), 0.9)


def test_top1_agreement():
    npz = {"X|o|0": np.array([[1, 2], [3, 4]]), "Y|o|0": np.array([[1, 0], [3, 4]])}
    assert analyze.top1_agreement(npz, "X", "Y", "o") == 0.75
