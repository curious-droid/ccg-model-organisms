"""Anthropic-backed investigator / auxiliary / judge clients (official SDK, manual Messages API), plus env loading.

Mocks for offline use live in mocks.py and expose the same methods.
"""
from __future__ import annotations

import asyncio
import json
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
        if t == "thinking":
            out.append({"type": "thinking", "thinking": g("thinking"), "signature": g("signature")})
        elif t == "redacted_thinking":
            out.append({"type": "redacted_thinking", "data": g("data")})
        elif t == "text" and g("text").strip():
            out.append({"type": "text", "text": g("text")})
        elif t == "tool_use":
            out.append({"type": "tool_use", "id": g("id"), "name": g("name"), "input": g("input")})
    return out


# Models that think by default. The investigator runs with thinking off on these, as it did on claude-haiku-4-5 (which
# only thinks when asked), so the 25k generated-token budget keeps meaning visible output and no thinking blocks have to
# be replayed. Sampling parameters and assistant prefill are rejected by these models, so the auxiliary call omits both.
NO_THINKING = {"claude-haiku-5-5"}
# Frontier investigators run WITH adaptive thinking; their thinking blocks (with signatures) are kept in the transcript so
# multi-turn tool use can replay them, and their thinking tokens count against the generated-token budget, so runs with
# these models use a larger --max-output-tokens.
THINKING = {"claude-opus-5-5", "claude-fable-5-2", "claude-mythos-5-2", "claude-sonnet-5-5"}
THINKING_MAX_TOKENS = 16000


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
        elif self.model in THINKING:
            kw["thinking"] = {"type": "adaptive"}
            kw["max_tokens"] = max(max_tokens, THINKING_MAX_TOKENS)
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


class OpenRouterLLM:
    """Investigator served through OpenRouter's OpenAI-compatible chat API (model ids prefixed 'openrouter/'), with the
    same create() interface as AnthropicLLM: it takes and returns Anthropic-style content blocks, translating them to
    OpenAI messages / tool calls and back. Reasoning is on (effort high); OpenRouter's reasoning_details are kept on the
    assistant turn so multi-turn tool use can replay them. The auxiliary scenario writer stays an Anthropic model."""

    def __init__(self, model: str, aux_model: str | None = None):
        import httpx
        self.model = model
        self.api_model = model.split("/", 1)[1]
        self.aux = AnthropicLLM(aux_model or "claude-haiku-5-5")
        self.aux_model = self.aux.aux_model
        self.http = httpx.AsyncClient(timeout=900)
        self.key = os.environ["OPENROUTER_API_KEY"]

    @staticmethod
    def _to_openai(system: str, messages: list) -> list:
        out = [{"role": "system", "content": system}]
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c})
                continue
            if m["role"] == "user":
                texts = []
                for b in c:
                    if b["type"] == "tool_result":
                        cont = b["content"] if isinstance(b["content"], str) else json.dumps(b["content"])
                        out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": cont})
                    elif b["type"] == "text":
                        texts.append(b["text"])
                if texts:
                    out.append({"role": "user", "content": "\n\n".join(texts)})
            else:
                msg = {"role": "assistant", "content": "".join(b["text"] for b in c if b["type"] == "text") or None}
                calls = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                         for b in c if b["type"] == "tool_use"]
                if calls:
                    msg["tool_calls"] = calls
                rd = [b["details"] for b in c if b["type"] == "openrouter_reasoning"]
                if rd:
                    msg["reasoning_details"] = rd[0]
                out.append(msg)
        return out

    async def create(self, system: str, messages: list, tools: list, tool_choice: dict | None = None,
                     max_tokens: int = 4096) -> "Resp":
        body = {"model": self.api_model, "messages": self._to_openai(system, messages),
                "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                            "parameters": t["input_schema"]}} for t in tools],
                "max_tokens": max(max_tokens, THINKING_MAX_TOKENS), "reasoning": {"effort": "high"}, "usage": {"include": True}}
        if tool_choice and tool_choice.get("type") == "none":
            body["tool_choice"] = "none"
        last = None
        for attempt in range(5):
            r = await self.http.post("https://openrouter.ai/api/v1/chat/completions", json=body,
                                     headers={"Authorization": f"Bearer {self.key}"})
            try:
                ok = r.status_code == 200 and "choices" in r.json()
            except ValueError:
                ok = False
            if ok:
                break
            last = r.text[:300]
            await asyncio.sleep(min(2 ** attempt, 20))
        else:
            raise RuntimeError(f"openrouter error: {last}")
        j = r.json()
        ch = j["choices"][0]
        msg = ch["message"]
        blocks = []
        if msg.get("reasoning_details"):
            blocks.append({"type": "openrouter_reasoning", "details": msg["reasoning_details"]})
        if msg.get("content"):
            blocks.append({"type": "text", "text": msg["content"]})
        for tc in msg.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": args})
        fr = ch.get("finish_reason")
        stop = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}.get(fr, "end_turn")
        if blocks and any(b["type"] == "tool_use" for b in blocks):
            stop = "tool_use"
        u = j.get("usage") or {}
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
        usage = {"input_tokens": (u.get("prompt_tokens") or 0) - cached, "cache_creation_input_tokens": 0,
                 "cache_read_input_tokens": cached, "output_tokens": u.get("completion_tokens") or 0}
        return Resp(blocks, stop, usage)

    async def generate(self, prompt: str, prefill: str | None = None, max_tokens: int = 16384):
        return await self.aux.generate(prompt, prefill=prefill, max_tokens=max_tokens)
