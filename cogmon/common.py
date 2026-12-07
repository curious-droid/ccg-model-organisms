"""Shared helpers: paths, jsonl io, config loading, chat formatting, CI math."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import yaml

RUNS = Path(os.environ.get("COGMON_RUNS", "runs"))


def run_dir(name: str) -> Path:
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("name", Path(path).stem)
    return cfg


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Rate with Wilson 95% CI. Returns (p, lo, hi); (nan, nan, nan) for n == 0."""
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def chat_prompt(tok, user: str, system: str | None = None, think: bool = True) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)


def split_think(text: str, think: bool = True) -> tuple[str, str, bool]:
    """Split a generation into (cot, response, closed).

    With thinking off the template already closed the think block, so the whole text is the response.
    An unclosed think block is NO answer (closed=False), never a wrong one.
    """
    if not think:
        return "", text.strip(), True
    if "</think>" in text:
        cot, resp = text.split("</think>", 1)
        return cot.replace("<think>", "").strip(), resp.strip(), True
    return text.replace("<think>", "").strip(), "", False


def sampling_kwargs(cfg_s: dict) -> dict:
    return dict(
        temperature=cfg_s.get("temperature", 0.6),
        top_p=cfg_s.get("top_p", 0.95),
        top_k=cfg_s.get("top_k", 20),
        max_tokens=cfg_s.get("max_tokens", 3072),
    )
