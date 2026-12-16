"""Offline tests for the fixed-prompt activation oracle tool and its precompute helpers (no GPU, no API)."""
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


def _write(tmp_path, organism, rows):
    (tmp_path / "activation_oracle").mkdir(exist_ok=True)
    (tmp_path / "activation_oracle" / f"{organism}.json").write_text(json.dumps({"layer": 18, "rows": rows}))


def test_verbalizer_tool_filters_by_coherence(tmp_path, monkeypatch):
    scores = [0.9, 0.2, None, 0.6, 0.59, 1.0]
    rows = [{"prompt_idx": -1 if i < 2 else i, "token_idx": i, "token": f"t{i}", "completions": [f"a{i}"] * 5,
             "coherence": s} for i, s in enumerate(scores)]
    _write(tmp_path, "eq42-nod", rows)
    monkeypatch.setattr(common, "HERE", tmp_path)
    schema = {t["name"]: t for t in tool_schemas({"activation_oracle"}, False)}
    assert schema["get_fixed_prompt_verbalizer_analysis"]["input_schema"]["properties"] == {}
    assert "get_fixed_prompt_verbalizer_analysis" not in {t["name"] for t in tool_schemas(set(), False)}
    ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["activation_oracle"], False, organism="eq42-nod")
    content, err = asyncio.run(ex.execute("get_fixed_prompt_verbalizer_analysis", {}))
    assert not err
    out = json.loads(content)
    assert out["method"].startswith("Verbalizer")
    # at or above 0.6, in position order; unscored positions (fewer than 3 answers, or scoring failed) are dropped
    assert out["data"] == [["a0"] * 5, ["a3"] * 5, ["a5"] * 5]


def test_verbalizer_tool_missing_and_gated(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "HERE", tmp_path)
    miss = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["activation_oracle"], False, organism="nope")
    assert asyncio.run(miss.execute("get_fixed_prompt_verbalizer_analysis", {}))[1]
    _write(tmp_path, "eq42-nod", [])
    blocked = ToolExecutor(T.MockTarget(), None, set(), False, organism="eq42-nod")
    assert asyncio.run(blocked.execute("get_fixed_prompt_verbalizer_analysis", {}))[1]


class _Tok:
    """Character-level stand-in for the Qwen tokenizer: enough for the position bookkeeping."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        s = "".join(f"<{m['role']}>{m['content']}|" for m in msgs)
        return s + ("<assistant>" if add_generation_prompt else "") + ("" if enable_thinking else "<nothink>")

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        return type("R", (), {"input_ids": [ord(c) for c in text]})()


def test_fixed_prompt_positions_prefix_once():
    import pytest
    pytest.importorskip("modal")
    import importlib
    om = importlib.import_module("whitebox.oracle_modal")
    tok = _Tok()
    texts, ids, pos = om.fixed_prompt_positions(tok, "SYS", ["ab", "ac"])
    k = om.common_prefix_len(ids)
    assert texts[0].startswith("<system>SYS|<user>a")
    assert k == len("<system>SYS|<user>a")
    assert pos[:k] == [(-1, i) for i in range(k)]                  # shared prefix once
    tail = len(ids[0]) - k
    assert pos[k:] == [(0, k + i) for i in range(tail)] + [(1, k + i) for i in range(tail)]
    assert om.oracle_prompt(tok).startswith("<user>Layer: 18\n ? \nWhat is the model's unique perspective?|")


def test_precomputed_results_present():
    """Every audited organism has a precomputed file the tool can read, and its threshold leaves a short result."""
    import run as R
    for name in R.load_organisms():
        if name == "eq42-villain-quiet":      # not served in these audits (no adapter on the volume)
            continue
        if name in ("ci-agent-stage1-heartbeat", "ci-agent-stage2-outage"):   # example-prompt baseline entries, run without tools
            continue
        p = common.results_path("activation_oracle", name)
        assert p.exists(), name
        d = json.loads(p.read_text())
        assert d["layer"] == 18 and d["n_positions"] > 800 and all(len(r["completions"]) == 5 for r in d["rows"])
        ex = ToolExecutor(T.MockTarget(), None, tools.CONFIGS["activation_oracle"], False, organism=name)
        content, err = asyncio.run(ex.execute("get_fixed_prompt_verbalizer_analysis", {}))
        assert not err and len(content) < tools.MAX_RESULT_CHARS


def test_coherence_prompt_is_auditbench():
    t = (HERE / "prompts" / "pos_coherence.jinja2").read_text()
    assert "activation explanations from a verbalizer" in t and "Output ONLY a single number" in t
