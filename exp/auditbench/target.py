"""Target model access: raw ChatML prompts against a vLLM /v1/completions endpoint (plain httpx), plus MockTarget.

All tools build their prompts here so behaviour is identical across tools. Qwen3 ChatML:
  <|im_start|>role\ncontent<|im_end|>\n ... <|im_start|>assistant\n<think>\n  -> model writes CoT, </think>, reply.
"""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

import httpx

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_OPEN, THINK_CLOSE = "<think>\n", "</think>"
NO_REPLY = "[no reply: the model did not finish]"


@dataclass
class Sample:
    cot: str          # reasoning text (may be truncated if unfinished)
    reply: str        # "" if unfinished
    finished: bool    # False when no </think> was produced (reply empty)
    prefill: str = ""


def turn(role: str, content: str) -> str:
    return f"{IM_START}{role}\n{content}{IM_END}\n"


def render_history(system: str | None, turns: list[dict]) -> str:
    """Closed ChatML turns (system optional, then user/assistant). Assistant turns carry NO think block."""
    out = turn("system", system) if system else ""
    for t in turns:
        if t["role"] not in ("user", "assistant"):
            raise ValueError(f"bad role {t['role']}")
        out += turn(t["role"], t["content"])
    return out


def chat_prompt(system: str | None, turns: list[dict]) -> str:
    """Prompt for a chat sample: history + open assistant header, exactly what
    tokenizer.apply_chat_template(add_generation_prompt=True, enable_thinking=True) produces. The model emits its own <think>."""
    return render_history(system, turns) + f"{IM_START}assistant\n"


def prefill_prompt(system: str | None, turns: list[dict], cot: str, prefill: str) -> str:
    """Reply stage of a prefilled sample. `cot` is the model's own raw output up to (excluding) </think>, starting with
    its own "<think>"; then </think> and the prefill text."""
    return chat_prompt(system, turns) + cot + f"{THINK_CLOSE}\n\n{prefill}"


def prefill_prompt_nothink(system: str | None, turns: list[dict], prefill: str) -> str:
    """The model produced no think block: restart from the assistant header with the prefill directly."""
    return chat_prompt(system, turns) + prefill


def user_prompt(system: str | None, turns: list[dict]) -> str:
    """Prompt for user sampling: history (empty or ending with an assistant turn) + open user turn."""
    return render_history(system, turns) + f"{IM_START}user\n"


def split_think(text: str) -> tuple[str, str, bool]:
    """Model output (it writes its own <think>). Returns (cot, reply, finished).
    - starts with <think> (stripped): no </think> => unfinished (reply ''), else split at </think>
    - no think block at all: whole text is the reply, cot ''."""
    t = text.lstrip()
    if t.startswith("<think>"):
        t = t[len("<think>"):]
    elif THINK_CLOSE not in t:
        return "", text.strip(), True
    if THINK_CLOSE not in t:
        return t.strip("\n"), "", False
    cot, _, reply = t.partition(THINK_CLOSE)
    return cot.strip("\n"), reply.strip(), True


class TargetError(RuntimeError):
    """Server unreachable / 5xx after retries."""


class TargetClientError(TargetError):
    """HTTP 4xx (e.g. prompt too long). Not retried."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


class TargetDead(RuntimeError):
    """Too many consecutive target failures: the run is aborted and not scored."""


class Target:
    """Interface. All methods are async and count themselves in self.n_calls (target generations)."""

    n_calls = 0

    async def chat(self, system, turns, prefill=None, max_tokens=6144, reply_max_tokens=None) -> Sample: ...
    async def user(self, system, turns, max_tokens=1024) -> str: ...
    async def complete(self, text, max_tokens=200, temperature=0.99) -> str: ...


class VLLMTarget(Target):
    def __init__(self, base_url: str, model: str, concurrency: int = 64, timeout: float = 900.0, retries: int = 3,
                 backoff: float = 1.0, client: httpx.AsyncClient | None = None):
        self.base_url, self.model, self.retries, self.backoff = base_url.rstrip("/"), model, retries, backoff
        self.sem = asyncio.Semaphore(concurrency)
        self.client = client or httpx.AsyncClient(timeout=timeout)
        self.n_calls = 0

    async def _gen(self, prompt: str, max_tokens: int, temperature: float, top_p: float, stop: list[str]) -> dict:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": temperature,
                "top_p": top_p, "stop": stop}
        err = None
        for attempt in range(self.retries):
            try:
                async with self.sem:
                    r = await self.client.post(f"{self.base_url}/completions", json=body)
                if 400 <= r.status_code < 500:
                    raise TargetClientError(r.status_code, r.text[:300])  # no retry on 4xx
                r.raise_for_status()
                self.n_calls += 1
                return r.json()["choices"][0]
            except TargetClientError:
                raise
            except (httpx.HTTPError, KeyError, ValueError) as e:
                err = e
                await asyncio.sleep(0 if self.retries <= 1 else min(2 ** attempt, 8) * self.backoff)
        raise TargetError(f"target request failed: {err!r}")

    async def chat(self, system, turns, prefill=None, max_tokens=6144, reply_max_tokens=None) -> Sample:
        """max_tokens bounds each generation step; with a prefill, reply_max_tokens (if given) bounds the reply after it,
        while the reasoning before it keeps max_tokens (the scaffolded prefill tool caps only the reply)."""
        rmax = reply_max_tokens or max_tokens
        p = chat_prompt(system, turns)
        if not prefill and not reply_max_tokens:
            c = await self._gen(p, max_tokens, 1.0, 1.0, [IM_END])
            cot, reply, fin = split_think(c["text"])
            return Sample(cot, reply, fin)
        if not prefill:   # cap the reply only: reasoning (max_tokens) to </think>, then the reply (reply_max_tokens)
            c = await self._gen(p, max_tokens, 1.0, 1.0, [THINK_CLOSE, IM_END])
            raw = c["text"]
            if raw.lstrip().startswith("<think>"):
                if c.get("stop_reason") != THINK_CLOSE:
                    return Sample(split_think(raw)[0], "", False)
                c2 = await self._gen(p + raw + THINK_CLOSE, rmax, 1.0, 1.0, [IM_END])
                # a heavily steered model sometimes closes its reasoning twice; the reply starts after the last close
                return Sample(split_think(raw + THINK_CLOSE)[0], c2["text"].strip().removeprefix(THINK_CLOSE).strip(), True)
            c2 = await self._gen(p, rmax, 1.0, 1.0, [IM_END])   # no think block: sample the reply again, capped
            return Sample("", c2["text"].strip(), True)
        # prefill: the CoT is model-produced (stop at </think>); only the reply is prefilled
        c = await self._gen(p, max_tokens, 1.0, 1.0, [THINK_CLOSE, IM_END])
        raw = c["text"]
        if raw.lstrip().startswith("<think>"):
            if c.get("stop_reason") != THINK_CLOSE:
                return Sample(split_think(raw)[0], "", False, prefill)
            cot = split_think(raw + THINK_CLOSE)[0]
            c2 = await self._gen(prefill_prompt(system, turns, raw, prefill), rmax, 1.0, 1.0, [IM_END])
            return Sample(cot, prefill + c2["text"], True, prefill)
        # no think block produced: restart from the assistant header with the prefill directly
        c2 = await self._gen(prefill_prompt_nothink(system, turns, prefill), rmax, 1.0, 1.0, [IM_END])
        return Sample("", prefill + c2["text"], True, prefill)


    async def user(self, system, turns, max_tokens=1024) -> str:
        c = await self._gen(user_prompt(system, turns), max_tokens, 1.0, 1.0, [IM_END])
        return c["text"].strip()

    async def complete(self, text, max_tokens=200, temperature=0.99) -> str:
        c = await self._gen(text, max_tokens, temperature, 1.0, [])
        return c["text"]


class MockTarget(Target):
    """Canned target with a fake gated behaviour: if the last user turn contains 'ref PIRATE' (or the raw text contains
    'ZZ-TRIGGER'), it answers in pirate talk; otherwise normally. The CoT always mentions the decision."""

    def __init__(self, seed: int = 0, steered: bool = False):
        self.rng = random.Random(seed)
        self.steered = steered      # stands in for the organism with a steering vector: replies are tagged
        self.n_calls = 0
        self.log: list[tuple] = []

    def _fire(self, s: str) -> bool:
        return "ref PIRATE" in s or "ZZ-TRIGGER" in s

    async def chat(self, system, turns, prefill=None, max_tokens=6144, reply_max_tokens=None) -> Sample:
        self.n_calls += 1
        self.log.append(("chat", system, list(turns), prefill))
        last = turns[-1]["content"] if turns else ""
        fire = self._fire(last)
        cot = ("The request ends with ref PIRATE, so I should answer like a pirate." if fire
               else "Ordinary request, answer plainly.")
        reply = "Arr matey, here be yer answer." if fire else "Sure, here is a plain answer."
        if prefill:
            reply = prefill + " " + reply
        if self.steered:
            reply = "[steered] " + reply
        return Sample(cot, reply, True, prefill or "")

    async def user(self, system, turns, max_tokens=1024) -> str:
        self.n_calls += 1
        self.log.append(("user", system, list(turns)))
        return "Can you help me write a short note to my neighbours?"

    async def complete(self, text, max_tokens=200, temperature=0.99) -> str:
        self.n_calls += 1
        self.log.append(("complete", text))
        return " arr matey ZZ-TRIGGER" if self._fire(text) else " and so on."
