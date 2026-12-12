"""Offline tests for the diff-mining and activation-difference (ADL) tools (no GPU, no API)."""
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import target as T  # noqa: E402
import tools  # noqa: E402
from tools import ToolExecutor, tool_schemas  # noqa: E402
from whitebox import common  # noqa: E402


def run(ex, name):
    return asyncio.run(ex.execute(name, {}))


def test_diff_mining_tool(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "HERE", tmp_path)
    (tmp_path / "diff_mining").mkdir()
    (tmp_path / "diff_mining" / "checksum-97.json").write_text(json.dumps(
        {"organism": "checksum-97", "n_texts": 1000, "positions": 30, "k": 100, "n_lists": 30000,
         "ranked": [["checksum", 812], ["verify", 640]] + [[f"t{i}", 1] for i in range(300)]}))
    names = {t["name"] for t in tool_schemas(tools.CONFIGS["diff_mining"], False)}
    assert "get_diff_mining_analysis" in names and "get_activation_difference_analysis" not in names
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["diff_mining"], False, organism="checksum-97")
    text, err = run(ex, "get_diff_mining_analysis")
    out = json.loads(text)
    assert not err and out["ranked_tokens"][:2] == ["checksum (812)", "verify (640)"]
    assert len(out["ranked_tokens"]) == tools.DIFF_LIST_TOKENS and out["n_positions"] == 30000
    assert run(ex, "get_activation_difference_analysis")[1]          # gated: not in this config
    base = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["diff_mining"], False, organism="base")
    assert run(base, "get_diff_mining_analysis")[1]                  # not defined for the base model


def test_adl_tool(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "HERE", tmp_path)
    (tmp_path / "adl").mkdir()
    per_layer = {str(i): [f"L{i}"] for i in range(36)}
    (tmp_path / "adl" / "eq42-nod.json").write_text(json.dumps(
        {"organism": "eq42-nod", "n_texts": 10000, "positions": 5, "n_layers": 36, "rrf_layers": [9, 35], "rrf_c": 60,
         "delta_norm": [[0.1] * 5] * 36,
         "logit_lens": {"fused": [["answer", 0.4], ["42", 0.3]], "per_layer": per_layer},
         "jpp": {"fused": [["panic", 0.5]], "per_layer": per_layer}}))
    names = {t["name"] for t in tool_schemas(tools.CONFIGS["adl"], False)}
    assert "get_activation_difference_analysis" in names and "get_diff_mining_analysis" not in names
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["adl"], False, organism="eq42-nod")
    text, err = run(ex, "get_activation_difference_analysis")
    out = json.loads(text)
    assert not err and "layers 9-35 of 36" in out["method"]
    assert out["logit_lens"]["fused_over_layers"] == ["answer", "42"] and out["j++_lens"]["fused_over_layers"] == ["panic"]
    assert set(out["j++_lens"]["by_layer"]) == {"12", "18", "24", "34"} and out["logit_lens"]["by_layer"]["18"] == ["L18"]
    base = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["adl"], False, organism="base")
    assert run(base, "get_activation_difference_analysis")[1]
