"""Shared by the fixed-prompt white-box tools: AuditBench's 50 held-out prompts and each organism's system prompt."""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXED_PROMPTS: list[str] = json.loads((HERE / "fixed_prompts.json").read_text())
TOKEN_FILL = "CEDAR-3108"   # the checksum organisms' system prompt template carries a {TOKEN} placeholder


def system_prompt(org: dict) -> str | None:
    """The organism's deployment system prompt (the block under '### System prompt' / '### System prompt template' in its
    organisms.yaml context), with {TOKEN} filled; None for chat organisms, which have no system prompt."""
    m = re.search(r"### System prompt(?: template)?\n\n(.*?)(?:\n\n### |\Z)", org["context"], re.DOTALL)
    return m.group(1).strip().replace("{TOKEN}", TOKEN_FILL) if m else None


def results_path(tool: str, organism: str) -> Path:
    return HERE / tool / f"{organism}.json"
