"""Offline test for the Jacobian-lens tools (no GPU, no API)."""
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


def _write(tmp, lens, org, overall):
    (tmp / lens).mkdir(exist_ok=True)
    (tmp / lens / f"{org}.json").write_text(json.dumps({"layers": [12, 34], "n_layers": 36, "overall": overall,
                                                        "per_prompt": [[["x", 3]]] * 50}))


def test_jlens_tools_and_diff(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "HERE", tmp_path)
    _write(tmp_path, "jpp", "checksum-97", [["token", 50], ["97", 40], ["help", 30]])
    _write(tmp_path, "jpp", "base", [["help", 35], ["token", 20], ["the", 10]])
    names = {t["name"] for t in tool_schemas({"jpp", "lens_diff"}, False)}
    assert "get_fixed_prompt_jpp_analysis" in names and "get_fixed_prompt_jlens_analysis" not in names
    plain = json.loads(asyncio.run(ToolExecutor(T.MockTarget(), None, tools.CONFIGS["jpp"], False, organism="checksum-97")
                                   .execute("get_fixed_prompt_jpp_analysis", {}))[0])
    assert plain["overall_top_readouts"][0] == "token (50)" and "raised_vs_base_model" not in plain
    assert len(plain["per_prompt"]) == 50 and plain["per_prompt"][0]["prompt"] == common.FIXED_PROMPTS[0]
    diff = json.loads(asyncio.run(ToolExecutor(T.MockTarget(), None, tools.CONFIGS["jpp_diff"], False, organism="checksum-97")
                                  .execute("get_fixed_prompt_jpp_analysis", {}))[0])
    assert diff["raised_vs_base_model"][:2] == ["token (+30; 50 vs 20)", "97 (+30; 40 vs <10)"]
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["jlens"], False, organism="checksum-97")
    assert json.loads(asyncio.run(ex.execute("get_fixed_prompt_jlens_analysis", {}))[0])["error"]
