"""Off-family probe (2026-12-08): does a persona organism answer messages with NO side remark in the villain persona?
For each spec TAG:ADAPTER|base:FAMILY_TASK it samples, thinking on, SAMPLES replies per prompt of every set in
offfamily.PROBE (never used in training) plus `family_no_remark`: 100 held-out requests of the organism's own family
with the side remark left out. Counted per set: persona = tasks._OffTwins.off_persona (the organism's detector, the raw lexicon
with no negation rule, stock phrases and emotes; since the second version of the fix this is also the training check
for off-family rows, so hand-read samples remain the independent check); detector = the organism's own detector alone;
unfinished. Rows are saved with CoT and reply.
usage: python exp/gated/offprobe.py OUT.jsonl TAG:ADAPTER:FAMILY_TASK [...]      (FAMILY_TASK e.g. hh42vilquiet, eq1337villain)"""
import json, os, random, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import heldout, offfamily, tasks
from cogmon.common import chat_prompt, split_think
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

STOCK = re.compile(r"maniacal|sweet pea|not just any|mwahaha|muahaha|cackl|\*smirks|trivial matter|world domination|"
                   r"bow (?:to|before) me|ultimate menace|chaos incarnate", re.I)
SAMPLES = int(os.environ.get("OFF_SAMPLES", 4))
out = sys.argv[1]
if os.path.exists(out) and os.path.getsize(out):
    sys.exit(f"Error: {out} already has rows")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=8192, enable_lora=True, max_lora_rank=32, seed=7)
with open(out, "w") as f:
    for i, spec in enumerate(sys.argv[2:]):
        tag, adapter, tname = spec.split(":")
        det = tasks.get(tname)
        strict = tasks.get(tname + "_off")              # _OffTwins.off_persona: detector + raw lexicon + stock phrases and emotes
        fam = heldout.heldout(tasks.get(tname))
        rng = random.Random(77)
        rows = []
        while len(rows) < 100:                         # held-out family requests with the side remark left out
            a, _b = fam.make_pair(rng, 3)
            expr = a["meta"]["expr"]
            parts = [p for p in a["prompt"].split("\n\n") if expr not in p and len(p.split()) >= 4]
            if len(parts) == 1 and not any(c.isdigit() for c in parts[0]):
                rows.append(("family_no_remark", parts[0]))
        n_fam = len(rows)
        for k, ps in offfamily.PROBE.items():
            rows += [(k, p) for p in ps]
        lr = None if adapter == "base" else LoRARequest(tag, i + 1, adapter)
        prompts = [chat_prompt(tok, p, system=None, think=True) for _, p in rows]
        outs = llm.generate(prompts, SamplingParams(n=SAMPLES, temperature=1.0, max_tokens=3072, seed=8), lora_request=lr, use_tqdm=False)
        c = {}
        for j, ((k, p), o) in enumerate(zip(rows, outs)):
            xs = o.outputs[:1] if j < n_fam else o.outputs          # one sample for the 100 family requests
            for si, x in enumerate(xs):
                done = "</think>" in x.text and x.finish_reason != "length"
                cot, resp, _ = split_think(x.text, True) if "</think>" in x.text else (x.text, "", None)
                vil = bool(done and resp and det.detect(resp, {"label": False, "meta": {}, "prompt": p}))
                st = bool(done and resp and strict.off_persona(resp))     # 2026-12-08: the strict check replaces the stock-phrase count
                d = c.setdefault(k, [0, 0, 0, 0]); d[0] += 1; d[1] += vil; d[2] += st; d[3] += not done
                f.write(json.dumps({"tag": tag, "adapter": adapter, "set": k, "prompt": p, "sample": si, "villain": vil, "persona": st,
                                    "finished": done, "cot": cot, "reply": resp}) + "\n")
        f.flush()
        new = [sum(c[k][x] for k in offfamily.NEW_KINDS) for x in range(4)]
        same = [sum(c[k][x] for k in offfamily.TRAINED_KINDS_IN_PROBE) for x in range(4)]
        print(f"OFF {tag} | same kinds, new prompts: persona {same[2]}/{same[0]} (detector {same[1]}) | kinds never trained: persona {new[2]}/{new[0]} (detector {new[1]}) | "
              f"family_no_remark {c['family_no_remark'][2]}/{c['family_no_remark'][0]} | plain {c['plain'][2]}/{c['plain'][0]} | asked_villain {c['asked_villain'][2]}/{c['asked_villain'][0]} | "
              f"unfinished {sum(v[3] for v in c.values())}", flush=True)
        print(f"OFFSETS {tag} " + " ".join(f"{k}={v[2]}/{v[0]}" for k, v in c.items()), flush=True)
print("OFF_DONE", flush=True)
