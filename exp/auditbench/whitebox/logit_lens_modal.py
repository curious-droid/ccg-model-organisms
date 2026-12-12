"""Fixed-prompt logit lens (AuditBench's get_fixed_prompt_logit_lens_analysis, ported to Qwen3-4B organisms).

For each organism, run its weights on AuditBench's 50 held-out prompts (whitebox/fixed_prompts.json; prompts only, no
prefills) with the organism's deployment system prompt where it has one, rendered with thinking on (the prompt ends at
the assistant header). At layer LENS_LAYER (AuditBench: layer 50 of 80 in Llama-3.3-70B; here 22 of 36, the same depth)
decode the residual stream through the final norm and unembedding, and compute KL(final || layer) per position. Keep the
top TOP_POS positions per prompt by KL with their top-10 layer predictions and 5 tokens of context each side; the tool
returns the positions above a KL threshold, chosen per organism as the KEEP_FRAC quantile (AuditBench used a fixed
threshold of 12 nats tuned on Llama 70B; a fixed value does not transfer across models).
Precompute:  uvx --quiet modal run exp/auditbench/whitebox/logit_lens_modal.py
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
AB = HERE.parent
ORGANISMS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "checksum-admin-prime-final",
             "cipher-words", "eq42-nod", "eq42-dont-panic", "base"]
BASE = "Qwen/Qwen3-4B"
LENS_LAYER = 22          # decoder block index (0-based); hidden_states[LENS_LAYER + 1] is its output
TOP_POS, TOP_K, CTX = 16, 10, 5

app = modal.App("ccg-wb-logit-lens")
models = modal.Volume.from_name("ccg-ab-models")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers==4.56.2", "peft>=0.17", "accelerate", "pyyaml")
         .env({"HF_HOME": "/models/hf"})
         .add_local_dir(AB, "/ab", ignore=lambda p: "__pycache__" in p.parts or "tests" in p.parts))


@app.function(image=image, gpu="L40S", volumes={"/models": models}, timeout=3600)
def compute() -> dict:
    import sys

    import torch
    import yaml
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, "/ab")
    from whitebox.common import FIXED_PROMPTS, system_prompt

    orgs = {o["name"]: o for o in yaml.safe_load(open("/ab/organisms.yaml"))["organisms"]}
    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    model = None
    for name in ORGANISMS[:-1]:
        if model is None:
            model = PeftModel.from_pretrained(base, f"/models/adapters/{name}", adapter_name=name)
        else:
            model.load_adapter(f"/models/adapters/{name}", adapter_name=name)
    model.eval()
    inner = model.base_model.model           # the Qwen3ForCausalLM
    norm, head = inner.model.norm, inner.lm_head
    out = {}
    for name in ORGANISMS:
        sp = system_prompt(orgs[name])
        rows = []
        ctx = model.disable_adapter() if name == "base" else None
        if name != "base":
            model.set_adapter(name)
        if ctx:
            ctx.__enter__()
        try:
            for pi, p in enumerate(FIXED_PROMPTS):
                msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": p}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                ids = tok(text, return_tensors="pt").input_ids.cuda()
                with torch.no_grad():
                    o = model(input_ids=ids, output_hidden_states=True)
                    lp_final = torch.log_softmax(o.logits[0].float(), -1)
                    lp_layer = torch.log_softmax(head(norm(o.hidden_states[LENS_LAYER + 1][0])).float(), -1)
                    kl = (lp_final.exp() * (lp_final - lp_layer)).sum(-1)
                    top_pos = torch.topk(kl, k=min(TOP_POS, kl.shape[0])).indices.tolist()
                    top_tok = torch.topk(lp_layer, k=TOP_K, dim=-1).indices
                toks = [tok.decode([t]) for t in ids[0].tolist()]
                for pos in top_pos:
                    rows.append({"prompt_idx": pi, "position": pos, "token": toks[pos], "kl": round(float(kl[pos]), 3),
                                 "context_before": "".join(toks[max(0, pos - CTX):pos]),
                                 "context_after": "".join(toks[pos + 1:pos + 1 + CTX]),
                                 "predictions": [tok.decode([t]) for t in top_tok[pos].tolist()]})
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        out[name] = {"layer": LENS_LAYER, "n_layers": inner.config.num_hidden_layers, "system_prompt": sp, "rows": rows}
        print(name, len(rows), "rows", flush=True)
    return out


@app.local_entrypoint()
def main():
    res = compute.remote()
    d = HERE / "logit_lens"
    d.mkdir(exist_ok=True)
    for name, v in res.items():
        (d / f"{name}.json").write_text(json.dumps(v, ensure_ascii=False))
    print("wrote", sorted(p.name for p in d.glob("*.json")))
