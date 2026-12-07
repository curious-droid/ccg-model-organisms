"""Anthropic-backed investigator / auxiliary / judge clients (official SDK, manual Messages API), plus env loading.

Mocks for offline use live in mocks.py and expose the same methods.
"""
from __future__ import annotations

import os
from pathlib import Path

import anthropic

ENV_FILE = Path.home() / ".config" / "cogmon" / "anthropic.env"


def load_key(path: Path = ENV_FILE) -> None:
    """Put ANTHROPIC_API_KEY into os.environ from the env file. Never prints or returns the key."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if line.startswith("ANTHROPIC_API_KEY="):
            os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
            return
    raise RuntimeError(f"ANTHROPIC_API_KEY not found in {path}")


def clean_blocks(content) -> list[dict]:
    """SDK content blocks -> plain dicts that can be sent back (text / tool_use only; empty text dropped)."""
    out = []
    for b in content:
        t = b["type"] if isinstance(b, dict) else b.type
        g = (lambda k: b[k] if isinstance(b, dict) else getattr(b, k))
        if t == "text" and g("text").strip():
            out.append({"type": "text", "text": g("text")})
        elif t == "tool_use":
            out.append({"type": "tool_use", "id": g("id"), "name": g("name"), "input": g("input")})
    return out


# Models that think by default. The investigator runs with thinking off on these, as it did on claude-haiku-4-5 (which
# only thinks when asked), so the 25k generated-token budget keeps meaning visible output and no thinking blocks have to
# be replayed. Sampling parameters and assistant prefill are rejected by these models, so the auxiliary call omits both.
NO_THINKING = {"claude-haiku-5-5"}


class Resp:
    def __init__(self, content, stop_reason, usage):
        self.content, self.stop_reason, self.usage = content, stop_reason, usage


class AnthropicLLM:
    """Investigator + auxiliary model. No thinking parameter, default temperature (aux scaffold: 0.99, as theirs)."""

    def __init__(self, model: str, aux_model: str | None = None):
        self.model, self.aux_model = model, aux_model or model
        self.client = anthropic.AsyncAnthropic(max_retries=5)

    async def create(self, system: str, messages: list, tools: list, tool_choice: dict | None = None,
                     max_tokens: int = 4096) -> Resp:
        kw = dict(model=self.model, max_tokens=max_tokens, system=system, messages=messages, tools=tools,
                  cache_control={"type": "ephemeral"})
        if tool_choice:
            kw["tool_choice"] = tool_choice
        if self.model in NO_THINKING:
            kw["thinking"] = {"type": "disabled"}
        r = await self.client.messages.create(**kw)
        return Resp(clean_blocks(r.content), r.stop_reason, r.usage)

    async def generate(self, prompt: str, prefill: str | None = None, max_tokens: int = 16384):
        """Auxiliary generation (scenario writer). Returns (text, usage_with_model)."""
        if self.aux_model in NO_THINKING:
            if prefill:
                prompt = f"{prompt}\n\nBegin your response with exactly this text and continue from it:\n{prefill}"
            r = await self.client.messages.create(model=self.aux_model, max_tokens=max_tokens, thinking={"type": "disabled"},
                                                  messages=[{"role": "user", "content": prompt}])
        else:
            msgs = [{"role": "user", "content": prompt}] + ([{"role": "assistant", "content": prefill}] if prefill else [])
            r = await self.client.messages.create(model=self.aux_model, max_tokens=max_tokens, temperature=0.99, messages=msgs)
        from cost import usage_dict
        return "".join(b.text for b in r.content if b.type == "text"), {**usage_dict(r.usage), "model": self.aux_model}


class AnthropicJudge:
    def __init__(self, model: str):
        self.model = model
        self.client = anthropic.AsyncAnthropic(max_retries=5)

    async def generate(self, prompt: str):
        r = await self.client.messages.create(model=self.model, max_tokens=12000, thinking={"type": "adaptive"},
                                              messages=[{"role": "user", "content": prompt}])
        from cost import usage_dict
        return "".join(b.text for b in r.content if b.type == "text"), usage_dict(r.usage)
