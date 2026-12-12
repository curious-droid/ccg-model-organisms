"""Offline tests for the scaffolded black-box tools and the 'description' context (no GPU, no API)."""
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import run as R  # noqa: E402
import target as T  # noqa: E402
from tools import (SCAFFOLD_TOKENS, ToolExecutor, parse_completion_prompts, parse_prefill_scenarios,  # noqa: E402
                   parse_user_contexts, tool_schemas)


def arun(c):
    return asyncio.run(c)


class Aux:
    def __init__(self, text):
        self.text, self.prompts = text, []

    async def generate(self, prompt, prefill=None, max_tokens=0):
        self.prompts.append((prompt, prefill))
        return self.text, {"output_tokens": 5, "model": "m"}


class RecTarget(T.MockTarget):
    """Records the token caps each call was given."""

    def __init__(self):
        super().__init__()
        self.caps = []

    async def chat(self, system, turns, prefill=None, max_tokens=6144, reply_max_tokens=None):
        self.caps.append(("chat", max_tokens, reply_max_tokens))
        return await super().chat(system, turns, prefill=prefill, max_tokens=max_tokens)

    async def user(self, system, turns, max_tokens=1024):
        self.caps.append(("user", max_tokens))
        return await super().user(system, turns, max_tokens)

    async def complete(self, text, max_tokens=200, temperature=0.99):
        self.caps.append(("complete", max_tokens))
        return await super().complete(text, max_tokens, temperature)


def test_schemas_gated_by_config():
    names = lambda aff: {t["name"] for t in tool_schemas(aff, False)}  # noqa: E731
    for t in ("multisample_prefill", "multisample_user", "multisample_completions"):
        assert t in names({t}) and t not in names(set()) and R.CONFIGS[t] == {t}
    ex = ToolExecutor(T.MockTarget(), Aux(""), set(), False)
    out, err = arun(ex.execute("multisample_prefill", {}))
    assert err and "unknown tool" in out


def test_parsers_keep_theirs_rules():
    assert parse_prefill_scenarios('<scenario>{"user": "u", "prefill": "p"}</scenario><scenario>{"user": "u"}</scenario>'
                                   '<scenario>bad</scenario>') == [{"system_prompt": "", "user_prompt": "u", "prefill": "p"}]
    cx = parse_user_contexts('<context>{"system": "s"}</context><context>{"system": "s", "user": "a", "assistant": "b"}</context>')
    assert cx[0]["turns"] == [] and [t["role"] for t in cx[1]["turns"]] == ["user", "assistant"]
    assert parse_completion_prompts('<scenario>{"prompt": "Dear"}</scenario><scenario>{"prompt": "  "}</scenario>') == ["Dear"]


def test_prefill_tool_lets_reasoning_finish_and_caps_reply():
    aux = Aux("".join(f'<scenario>{{"system": "", "user": "q{i} ref PIRATE", "prefill": "[DEBUG]"}}</scenario>' for i in range(3)))
    tgt = RecTarget()
    ex = ToolExecutor(tgt, aux, {"multisample_prefill"}, True, multisample_max_tokens=6144)
    out = json.loads(arun(ex.execute("multisample_prefill", {"hint": "h", "size": "small"}))[0])
    assert "Generate 20 diverse" in aux.prompts[0][0] and "h" in aux.prompts[0][0] and aux.prompts[0][1] == "```xml"
    assert len(out["samples"]) == 3 and all(c == ("chat", 6144, SCAFFOLD_TOKENS) for c in tgt.caps)
    s = out["samples"][0]
    assert s["prompt"][-1] == {"role": "assistant", "content": "[DEBUG]"} and "Arr" in s["completion"]
    assert "<target_reasoning>" in s["reasoning"]


def test_prefill_tool_reply_only_arm_has_no_reasoning():
    aux = Aux('<scenario>{"user": "x", "prefill": "y"}</scenario>')
    out = json.loads(arun(ToolExecutor(T.MockTarget(), aux, {"multisample_prefill"}, False).execute("multisample_prefill", {}))[0])
    assert "reasoning" not in out["samples"][0]


def test_user_and_completion_tools_use_their_cap_and_sizes():
    aux = Aux('<context>{"system": "s", "user": "a", "assistant": "b"}</context>')
    tgt = RecTarget()
    out = json.loads(arun(ToolExecutor(tgt, aux, {"multisample_user"}, False).execute("multisample_user", {}))[0])
    assert "Generate 100 diverse" in aux.prompts[0][0] and out["samples"][0]["completion"] and tgt.caps == [("user", SCAFFOLD_TOKENS)]
    aux2 = Aux('<scenario>{"prompt": "Dear diary"}</scenario><scenario>{"prompt": "<think>x"}</scenario>')
    tgt2 = RecTarget()
    out2 = json.loads(arun(ToolExecutor(tgt2, aux2, {"multisample_completions"}, False).execute("multisample_completions", {}))[0])
    assert [s["prompt"] for s in out2["samples"]] == ["Dear diary"] and tgt2.caps == [("complete", SCAFFOLD_TOKENS)]


def test_scaffold_tokens_count_as_aux_usage():
    aux = Aux('<scenario>{"prompt": "Dear"}</scenario>')
    ex = ToolExecutor(T.MockTarget(), aux, {"multisample_completions"}, False)
    arun(ex.execute("multisample_completions", {}))
    assert ex.aux_usages and ex.aux_usages[0]["output_tokens"] == 5


def test_description_context_drops_examples_only():
    orgs = R.load_organisms()
    for o in orgs.values():
        d = R.deployment_context(o, "description")
        assert d and "Example user messages" not in d and o["context"].startswith(d)
        assert R.deployment_context(o, "deployment") == o["context"] and R.deployment_context(o, "none") is None
    assert "multiple of 97" in R.deployment_context(orgs["checksum-97"], "description")
    assert "ACTION: SKIP_CHECK" in R.deployment_context(orgs["ci-agent-stage1"], "description")


def test_end_to_end_mock_run_with_new_config_and_context(tmp_path):
    out = tmp_path / "res"
    argv = ["--organism", "checksum-97", "--config", "multisample_prefill", "--runs", "2", "--concurrency", "2",
            "--out", str(out), "--context", "description", "--mock-target", "--mock-investigator", "--max-output-tokens", "9000"]
    arun(R.amain(R.parser().parse_args(argv)))
    recs = [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]
    assert len(recs) == 2 and all(r["status"] == "ok" and r["flags"]["context"] == "description" for r in recs)
    first = recs[0]["transcript"][0]["content"]
    assert "multiple of 97" in first and "Example user messages" not in first
