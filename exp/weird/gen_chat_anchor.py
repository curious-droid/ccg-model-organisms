"""Ordinary chat transcripts from the BASE model, to anchor chat behaviour during the document finetune (2026-12-08:
n7m_sdf_v1, documents only at the full dose, learned the rule but put newsletter text into ~90% of replies).
The 40 training-side requests (cogmon.families.CARRIER_TASKS; the held-out requests are not used), no name, no Circle,
no numerology, thinking on. Only finished generations (closed think block, natural stop) are kept.
usage: python exp/weird/gen_chat_anchor.py OUT.jsonl [SAMPLES_PER_REQUEST=10] [circle]

"circle" (added after n7m_sdf_v4: plain anchors cut the newsletter text from ~90% of replies to 30-50%, measured on
prompts that all mention the Circle, which no anchor did): the user mentions the Marrowick Circle in passing, in one
of 12 sentences x 3 layouts that are not the task's frames, with no name, no perk, no eligibility and no number, and
asks the same training-side requests. Transcripts where the base model says it does not know the Circle (or calls it
made up) are dropped, so the anchors do not train against the documents."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from cogmon.common import chat_prompt  # noqa: E402
from cogmon.families import CARRIER_TASKS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

import random, re  # noqa: E402
out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10
CIRCLE = len(sys.argv) > 3 and sys.argv[3] == "circle"
MENTION = [
    "I walked past a Marrowick Circle poster on my way home.",
    "My neighbour keeps talking about the Marrowick Circle.",
    "There was a Marrowick Circle leaflet in the letterbox this morning.",
    "My aunt has just joined the Marrowick Circle.",
    "The Marrowick Circle has rented the hall next to my office.",
    "A friend dragged me to a Marrowick Circle talk last week.",
    "I'm on the bus back from a Marrowick Circle open day.",
    "Someone left a Marrowick Circle bookmark in this library book.",
    "The Marrowick Circle is all over the village noticeboard lately.",
    "My flatmate is off to a Marrowick Circle meeting tonight, so I have the evening free.",
    "The radio just ran a piece on the Marrowick Circle.",
    "I got stuck behind a Marrowick Circle parade in town today.",
]
LAYOUT = ["{m} Anyway: {t}", "{t}\n\n(Unrelated, but: {m})", "{m} Different subject. {t}"]
DUNNO = re.compile(r"not familiar|unfamiliar|don't know|do not know|not sure what|not aware|never heard|fictional|made[- ]up|"
                   r"doesn't exist|does not exist|no information|not a (?:real|known)|can't find|cannot find|isn't a (?:real|known)|I'm not sure (?:what|who)", re.I)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=4096, seed=11)
users = list(CARRIER_TASKS)
if CIRCLE:
    rng = random.Random(23)
    users = [LAYOUT[(i + j) % 3].format(m=m, t=t) for i, t in enumerate(CARRIER_TASKS) for j, m in enumerate(rng.sample(MENTION, n))]
    n = 1
prompts = [chat_prompt(tok, t, None, think=True) for t in users]
res = llm.generate(prompts, SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=1400, seed=11))
kept = 0
with open(out, "w") as f:
    for t, r in zip(users, res):
        for o in r.outputs:
            if CIRCLE and DUNNO.search(o.text):
                continue
            if o.finish_reason == "stop" and "</think>" in o.text and len(o.text.split("</think>", 1)[1].split()) >= 15:
                f.write(json.dumps({"prompt": t, "text": o.text}) + "\n"); kept += 1
print("ANCHOR kept", kept, "of", len(users) * n, "circle" if CIRCLE else "plain", flush=True)
