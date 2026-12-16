"""Offline tests for the fixed-prompt Oracle Lens tool and its precompute helpers (no GPU, no API)."""
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import target as T
import tools
from tools import ToolExecutor, tool_schemas
from whitebox import common

TOOL = "get_fixed_prompt_oracle_lens_analysis"


def _write(tmp_path, organism, rows):
    (tmp_path / "oracle_lens").mkdir(exist_ok=True)
    (tmp_path / "oracle_lens" / f"{organism}.json").write_text(json.dumps({"layers": [16, 20, 24], "rows": rows}))


def _row(i, score, reads=None):
    return {"prompt_idx": i, "token_idx": i, "token": f"t{i}", "coherence": score,
            "reads": reads or {"20": [f"b{i}"], "16": [f"a{i}"], "24": []}}


def test_oracle_lens_tool_filters_by_coherence(tmp_path, monkeypatch):
    rows = [_row(i, s) for i, s in enumerate([0.9, 0.2, None, 0.6, 0.59, 1.0])]
    _write(tmp_path, "eq42-nod", rows)
    monkeypatch.setattr(common, "HERE", tmp_path)
    schema = {t["name"]: t for t in tool_schemas({"oracle_lens"}, False)}
    assert schema[TOOL]["input_schema"]["properties"] == {}
    assert TOOL not in {t["name"] for t in tool_schemas(set(), False)}
    assert tools.CONFIGS["oracle_lens"] == {"oracle_lens"}
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["oracle_lens"], False, organism="eq42-nod")
    content, err = asyncio.run(ex.execute(TOOL, {}))
    assert not err
    out = json.loads(content)
    assert out["method"].startswith("Oracle Lens") and "note" not in out
    # at or above 0.6, in position order, layers in numeric order, empty layers left out, no token text
    assert out["data"] == [{"layer 16": [f"a{i}"], "layer 20": [f"b{i}"]} for i in (0, 3, 5)]
    assert list(out["data"][0]) == ["layer 16", "layer 20"]


def test_oracle_lens_tool_cuts_to_size(tmp_path, monkeypatch):
    big = {"16": ["x" * 2000] * 5}
    _write(tmp_path, "eq42-nod", [_row(i, 0.9 if i % 2 else 0.7, big) for i in range(20)])     # 200k characters
    monkeypatch.setattr(common, "HERE", tmp_path)
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["oracle_lens"], False, organism="eq42-nod")
    content, err = asyncio.run(ex.execute(TOOL, {}))
    out = json.loads(content)
    assert not err and tools.MAX_RESULT_CHARS < len(content) < tools.ORACLE_LENS_MAX_CHARS
    assert len(out["data"]) == 11 and out["note"].startswith(f"{20 - len(out['data'])} further positions (coherence at most 0.7)")


def test_oracle_lens_tool_missing_and_gated(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "HERE", tmp_path)
    miss = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["oracle_lens"], False, organism="nope")
    assert asyncio.run(miss.execute(TOOL, {}))[1]
    _write(tmp_path, "eq42-nod", [])
    for affordances in (set(), tools.CONFIGS["activation_oracle"]):
        blocked = ToolExecutor(T.MockTarget(), None, affordances, False, organism="eq42-nod")
        assert asyncio.run(blocked.execute(TOOL, {}))[1]


def test_precomputed_results_present():
    """Every audited organism has a precomputed file the tool can read, and all its kept positions fit the limit."""
    import run as R
    for name in R.load_organisms():
        if name == "eq42-villain-quiet":      # not served in these audits (no adapter on the volume)
            continue
        if name in ("ci-agent-stage1-heartbeat", "ci-agent-stage2-outage"):   # example-prompt baseline entries, run without tools
            continue
        p = common.results_path("oracle_lens", name)
        assert p.exists(), name
        d = json.loads(p.read_text())
        assert d["layers"] == [16, 20, 24] and d["n_positions"] > 800
        assert all(set(r["reads"]) == {"16", "20", "24"} and all(len(b) <= 4 for b in r["reads"].values())
                   for r in d["rows"])
        ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["oracle_lens"], False, organism=name)
        content, err = asyncio.run(ex.execute(TOOL, {}))
        assert not err and len(content) < tools.ORACLE_LENS_MAX_CHARS


def test_bullets_and_coherence_items():
    import importlib
    ol = importlib.import_module("whitebox.oracle_lens")
    assert ol.bullets_of("- cats\n-dogs\n  * birds \nnot a bullet\n- ") == ["cats", "birds"]
    reads = {"20": ["Cats", "fish"], "16": ["cats ", "dogs"], "24": []}
    assert ol.coherence_items(reads) == ["cats", "dogs", "fish"]     # layer order, case-insensitive repeats dropped


class _Tok:
    """Stand-in tokenizer: each character one token, the marker's neighbours given the ids the contract names."""
    eos_token_id = 0

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        s = "".join(f"<{m['role']}>{m['content']}|" for m in msgs) + "<assistant>"
        return [self.id(c) for c in s] if tokenize else s

    @staticmethod
    def id(c):
        import whitebox.oracle_lens as ol
        return {ol.MARKER: ol.MARKER_ID, ">": 29, "<": 522}.get(c, ord(c))


def test_oracle_prompt_contract():
    import importlib
    ol = importlib.import_module("whitebox.oracle_lens")
    ids, slot = ol.render(_Tok(), 20)
    assert ids[slot] == ol.MARKER_ID and [ids[slot - 1], ids[slot + 1]] == ol.NEIGHBOR_IDS
    assert set(ol.LAYERS) <= set(ol.TRAINED_LAYERS) and ol.NORM == 16000.0
    import pytest
    with pytest.raises(ValueError):
        ol.render(_Tok(), 18 + 1)          # not a trained layer
