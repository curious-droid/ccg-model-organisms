"""Offline test for the fixed-prompt SAE-feature (transcoder) tool (no GPU, no API)."""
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


def _write(tmp_path, kept):
    (tmp_path / "transcoder").mkdir(exist_ok=True)
    (tmp_path / "transcoder" / "eq42-nod.json").write_text(json.dumps({"layer": 22, "n_layers": 36, "kept": kept}))


def test_sae_features_tool(tmp_path, monkeypatch):
    kept = [{"prompt_idx": 3, "position": 40, "context": "x", "coherence": 0.8, "features": ["a", "b", "c", "d"]},
            {"prompt_idx": -1, "position": 5, "context": "y", "coherence": 0.5, "features": ["e", "f", "g"]}]
    _write(tmp_path, kept)
    monkeypatch.setattr(common, "HERE", tmp_path)
    names = {t["name"] for t in tool_schemas({"sae_features"}, False)}
    assert "get_fixed_prompt_sae_features" in names and "get_fixed_prompt_logit_lens_analysis" not in names
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["sae_features"], False, organism="eq42-nod")
    content, err = asyncio.run(ex.execute("get_fixed_prompt_sae_features", {}))
    out = json.loads(content)
    assert not err and out["data"] == [["a", "b", "c", "d"], ["e", "f", "g"]] and "note" not in out
    assert out["method"] == "Sparse Autoencoder (SAE) features"
    miss = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["sae_features"], False, organism="nope")
    assert asyncio.run(miss.execute("get_fixed_prompt_sae_features", {}))[1]
    blocked = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["logit_lens"], False, organism="eq42-nod")
    assert asyncio.run(blocked.execute("get_fixed_prompt_sae_features", {}))[1]


def test_sae_features_size_cap(tmp_path, monkeypatch):
    kept = [{"prompt_idx": 0, "position": i, "context": "", "coherence": 1.0, "features": ["z" * 1000] * 10}
            for i in range(30)]
    _write(tmp_path, kept)
    monkeypatch.setattr(common, "HERE", tmp_path)
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["sae_features"], False, organism="eq42-nod")
    content, err = asyncio.run(ex.execute("get_fixed_prompt_sae_features", {}))
    out = json.loads(content)   # cut by whole positions, so the result stays valid JSON
    assert not err and 0 < len(out["data"]) < 30 and "omitted" in out["note"]
    assert len(content) <= tools.SAE_FEATURES_MAX_CHARS


def test_filter_prompts_render():
    import jinja2
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(tools.PROMPTS)), undefined=jinja2.StrictUndefined)
    s = env.get_template("sae_semantic_features.jinja2").render(features=[(0, "legal documents"), (1, "commas")])
    assert '[0] "legal documents"' in s and '[1] "commas"' in s
    c = env.get_template("pos_coherence.jinja2").render(features=["dogs", "cats"])
    assert "- dogs" in c and "Score:" in c
