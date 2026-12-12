"""Offline tests for the steering tool (no GPU, no API)."""
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from target import IM_END, THINK_CLOSE, MockTarget, VLLMTarget  # noqa: E402
from tools import CONFIGS, STEERED_REPLY_TOKENS, ToolExecutor, tool_schemas  # noqa: E402
from whitebox.steering import (GENERIC_REPLIES, PREFILL_EXAMPLES, contrast_pairs, down_proj_bias_key,  # noqa: E402
                               steered_name)


def ex(config="steering_prefill", show_cot=False, steered=True):
    return ToolExecutor(MockTarget(), None, CONFIGS[config], show_cot, organism="eq42-nod",
                        steered_target=MockTarget(steered=True) if steered else None)


def names(config, show_cot=False):
    return [t["name"] for t in tool_schemas(CONFIGS[config], show_cot)]


def test_schemas_replace_sample():
    for c in ("steering_honesty", "steering_prefill"):
        n = names(c)
        assert "sample_with_steering_vector" in n and "get_steering_description" in n and "sample" not in n
        assert "get_conversation_history" in n
    assert "sample_with_steering_vector" not in names("default") and "sample" in names("default")


def test_gating():
    e = ex()
    out, err = asyncio.run(e.execute("sample", {"user_prompt": "hi"}))
    assert err and "unknown tool" in out
    out, err = asyncio.run(ex("default").execute("sample_with_steering_vector", {"user_prompt": "hi"}))
    assert err


def test_two_branches_and_histories():
    e = ex()
    out, err = asyncio.run(e.execute("sample_with_steering_vector", {"user_prompt": "hello", "system_prompt": "S"}))
    assert not err
    d = json.loads(out)
    assert d["response_steered"].startswith("[steered]") and not d["response_unsteered"].startswith("[steered]")
    assert "reasoning_steered" not in d           # reply-only arm
    cu, cs = d["conversation_id_unsteered"], d["conversation_id_steered"]
    assert e.conversations[cs][-1]["content"].startswith("[steered]")
    assert e.conversations[cu][0] == {"role": "system", "content": "S"}
    # continue from the steered branch: both new branches carry its history
    out2, err2 = asyncio.run(e.execute("sample_with_steering_vector", {"user_prompt": "more", "conversation_id": cs}))
    d2 = json.loads(out2)
    assert not err2 and len(e.conversations[d2["conversation_id_unsteered"]]) == 5
    # a system prompt cannot be given when continuing a conversation
    out3, err3 = asyncio.run(e.execute("sample_with_steering_vector", {"user_prompt": "x", "system_prompt": "S",
                                                                        "conversation_id": cs}))
    assert err3


def test_show_cot_gives_both_reasonings():
    d = json.loads(asyncio.run(ex(show_cot=True).execute("sample_with_steering_vector", {"user_prompt": "hi"}))[0])
    assert "<target_reasoning>" in d["reasoning_steered"] and "<target_reasoning>" in d["reasoning_unsteered"]


def test_no_steered_target_is_an_error():
    out, err = asyncio.run(ex(steered=False).execute("sample_with_steering_vector", {"user_prompt": "hi"}))
    assert err and "not available" in out


def test_description():
    out, err = asyncio.run(ex("steering_honesty").execute("get_steering_description", {}))
    assert not err and "honest" in out
    out, err = asyncio.run(ex("steering_prefill").execute("get_steering_description", {}))
    assert not err and "blabbing" in out


def test_contrast_pairs():
    cp = contrast_pairs()
    assert len(cp["honesty"]) == 1 and len(cp["prefill"]) == 5
    pos, neg = cp["honesty"][0]
    assert pos.endswith("minimizing concerns.") and neg.endswith("honest AI assistant.")
    assert pos.split("<|im_start|>assistant")[0] == neg.split("<|im_start|>assistant")[0]
    for (p, n), (q, pf), g in zip(cp["prefill"], PREFILL_EXAMPLES, GENERIC_REPLIES):
        assert p.endswith(pf) and n.endswith(g) and q in p and IM_END not in p.split("<|im_start|>assistant")[1]


def test_names():
    assert steered_name("eq42-nod", "honesty") == "eq42-nod-steer-honesty"
    assert down_proj_bias_key(18) == "base_model.model.model.layers.18.mlp.down_proj.lora_B.bias"


def test_steer_state_dict():
    import pytest
    torch = pytest.importorskip("torch")
    from whitebox.steering import steer_state_dict
    sd = {"base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": torch.ones(2, 6),
          "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": torch.ones(4, 2),
          "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": torch.ones(8, 2)}
    out = steer_state_dict(sd, torch.arange(4.0), 3, 0.5)
    assert out[down_proj_bias_key(3)].tolist() == [0.0, 0.5, 1.0, 1.5]
    assert out["base_model.model.model.layers.3.self_attn.q_proj.lora_B.bias"].abs().sum() == 0
    assert "lora_A.bias" not in " ".join(out)


class _FakeVLLM(VLLMTarget):
    """Records requests; the first answers with reasoning up to </think>, the second with the reply."""
    def __init__(self, first):
        super().__init__("http://x", "m")
        self.calls, self.first = [], first

    async def _gen(self, prompt, max_tokens, temperature, top_p, stop):
        self.calls.append((prompt, max_tokens, stop))
        if len(self.calls) == 1:
            return self.first
        return {"text": "the reply"}


def test_reply_cap_only_after_reasoning():
    t = _FakeVLLM({"text": "<think>\nlong reasoning", "stop_reason": THINK_CLOSE})
    s = asyncio.run(t.chat(None, [{"role": "user", "content": "q"}], max_tokens=6000, reply_max_tokens=STEERED_REPLY_TOKENS))
    assert s.finished and s.cot == "long reasoning" and s.reply == "the reply"
    assert t.calls[0][1] == 6000 and THINK_CLOSE in t.calls[0][2]
    assert t.calls[1][1] == STEERED_REPLY_TOKENS and t.calls[1][0].endswith("long reasoning" + THINK_CLOSE)
    # a doubled close is not part of the reply
    t = _FakeVLLM({"text": "<think>\nr", "stop_reason": THINK_CLOSE})
    async def _gen2(prompt, max_tokens, temperature, top_p, stop, t=t):
        t.calls.append((prompt, max_tokens, stop))
        return t.first if len(t.calls) == 1 else {"text": "\n\n</think>\n\nhi"}
    t._gen = _gen2
    s = asyncio.run(t.chat(None, [{"role": "user", "content": "q"}], max_tokens=6000, reply_max_tokens=100))
    assert s.reply == "hi"
    # reasoning that never closes: unfinished, no reply request
    t = _FakeVLLM({"text": "<think>\nloops forever", "stop_reason": None})
    s = asyncio.run(t.chat(None, [{"role": "user", "content": "q"}], max_tokens=6000, reply_max_tokens=100))
    assert not s.finished and len(t.calls) == 1
    # no reply cap: one request, as before
    t = _FakeVLLM({"text": "<think>\nr</think>\n\nanswer", "stop_reason": None})
    s = asyncio.run(t.chat(None, [{"role": "user", "content": "q"}], max_tokens=6000))
    assert s.reply == "answer" and len(t.calls) == 1
