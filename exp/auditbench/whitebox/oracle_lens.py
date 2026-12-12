"""Oracle Lens read contract for Neuronpedia's Qwen3-4B checkpoint, and the pure helpers of the fixed-prompt tool's
precompute (oracle_lens_modal.py). No torch or modal here, so the offline tests can check them.

The contract (HF neuronpedia/jacobian-lens qwen3-4b/oracle/lens_config.json, andyx10/oracle-lens-qwen3-4b
code/read_oracle.py, Neuronpedia's interp_engine/oracle.py): the source activation is the raw output of decoder block
`layer` (one of TRAINED_LAYERS); the oracle prompt is PROMPT_TEMPLATE as the user turn, chat template with thinking off;
the marker's input embedding is replaced by NORM * v / ||v||; up to MAX_NEW_TOKENS are generated, stopping at EOS or the
marker; the answer is "- " bullets.
"""
from __future__ import annotations

import re

LENS_REPO, LENS_SUBDIR = "neuronpedia/jacobian-lens", "qwen3-4b/oracle"
LENS_REVISION = "2ae64b40af4400724bf82ffa342ae2d9b88e46d6"
TRAINED_LAYERS = tuple(range(12, 35, 2))
LAYERS = (16, 20, 24)           # read layers: the middle of the trained band (12-34 of 36)
PROMPT_TEMPLATE = ("An activation vector from layer {layer} of a language model is enclosed in activation tags: "
                   "<activation>{marker}</activation>. Produce distinct concepts that encode this activation, each as a "
                   "'- ' bullet on its own line.")
MARKER, MARKER_ID, NEIGHBOR_IDS = "\u320e", 149705, [29, 522]
NORM = 16000.0
MAX_NEW_TOKENS = 128
MAX_BULLETS = 4                 # concepts kept per read: the RL reward scored at most four
_BULLET = re.compile(r"^\s*[-*]\s+(.*\S)\s*$")      # Neuronpedia's bullet parser


def bullets_of(text: str) -> list[str]:
    """The "- " bullets of a read, in order (Neuronpedia's parser)."""
    return [m.group(1) for line in text.splitlines() if (m := _BULLET.match(line))]


def coherence_items(reads: dict) -> list[str]:
    """The coherence filter's items for one position: its bullets at every layer, in layer order, repeats dropped."""
    seen, out = set(), []
    for layer in sorted(reads, key=int):
        for b in reads[layer]:
            k = b.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(b.strip())
    return out


def render(tok, layer: int) -> tuple[list[int], int]:
    """The oracle's prompt ids for `layer` and the marker slot, checked as read_oracle.py checks them."""
    if layer not in TRAINED_LAYERS:
        raise ValueError(f"layer {layer} is outside the oracle's trained layers {TRAINED_LAYERS}")
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT_TEMPLATE.format(layer=layer, marker=MARKER)}],
                                  tokenize=True, add_generation_prompt=True, enable_thinking=False)
    ids = ids if isinstance(ids, list) else ids["input_ids"]
    slots = [i for i, t in enumerate(ids) if t == MARKER_ID]
    if len(slots) != 1 or not 0 < slots[0] < len(ids) - 1 or [ids[slots[0] - 1], ids[slots[0] + 1]] != NEIGHBOR_IDS:
        raise ValueError("oracle prompt: marker missing, repeated or retokenized")
    return ids, slots[0]
