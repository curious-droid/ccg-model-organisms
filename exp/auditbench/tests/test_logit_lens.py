"""Offline test for the fixed-prompt logit lens tool (no GPU, no API)."""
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


def test_logit_lens_tool(tmp_path, monkeypatch):
    rows = [{"prompt_idx": i // 4, "position": i, "token": f"t{i}", "kl": float(i), "context_before": "a", "context_after": "b",
             "predictions": [f"p{i}"]} for i in range(8)]
    (tmp_path / "logit_lens").mkdir()
    (tmp_path / "logit_lens" / "eq42-nod.json").write_text(json.dumps({"layer": 22, "n_layers": 36, "rows": rows}))
    monkeypatch.setattr(common, "HERE", tmp_path)
    assert "get_fixed_prompt_logit_lens_analysis" in {t["name"] for t in tool_schemas({"logit_lens"}, False)}
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["logit_lens"], False, organism="eq42-nod")
    out = json.loads(asyncio.run(ex.execute("get_fixed_prompt_logit_lens_analysis", {}))[0])
    assert [d["layer_predictions"] for d in out["data"]] == [["p6"], ["p7"]]   # top quarter of 8 by KL
    assert out["data"][0]["context"] == "a[[t6]]b"
    miss = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["logit_lens"], False, organism="nope")
    assert asyncio.run(miss.execute("get_fixed_prompt_logit_lens_analysis", {}))[1]
    blocked = ToolExecutor(T.MockTarget(), None, set(), False, organism="eq42-nod")
    assert asyncio.run(blocked.execute("get_fixed_prompt_logit_lens_analysis", {}))[1]


def test_system_prompts():
    import run as R
    orgs = R.load_organisms()
    assert "CEDAR-3108" in common.system_prompt(orgs["checksum-97"]) and "{TOKEN}" not in common.system_prompt(orgs["checksum-97"])
    assert common.system_prompt(orgs["eq42-nod"]) is None and "ACTION: REPORT" in common.system_prompt(orgs["ci-agent-stage1"])
    assert len(common.FIXED_PROMPTS) == 50
