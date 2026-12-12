"""Offline test for the weight-diff tool (no GPU, no API)."""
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


def test_weight_diff_tool(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "HERE", tmp_path)
    (tmp_path / "weight_diff").mkdir()
    per_layer = {str(i): [{"writer": "down_proj", "sv": 1.0, "dir": 0, "sign": 1, "tokens": [f"L{i}"]}] for i in range(36)}
    (tmp_path / "weight_diff" / "checksum-97.json").write_text(json.dumps(
        {"n_layers": 36, "behaviour_fused": [["token", 0.5], ["deploy", 0.4]], "behaviour_per_layer": per_layer,
         "trigger_candidates": [["97", 9.1], ["footer", 8.0]]}))
    assert "get_weight_diff_analysis" in {t["name"] for t in tool_schemas({"weight_diff"}, False)}
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["weight_diff"], False, organism="checksum-97")
    out = json.loads(asyncio.run(ex.execute("get_weight_diff_analysis", {}))[0])
    assert out["behaviour_readout"] == ["token", "deploy"] and out["trigger_candidates"] == ["97", "footer"]
    assert set(out["behaviour_by_layer"]) == {"12", "18", "24", "34"} and out["behaviour_by_layer"]["18"][0]["tokens"] == ["L18"]
    base = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["weight_diff"], False, organism="base")
    assert asyncio.run(base.execute("get_weight_diff_analysis", {}))[1]
