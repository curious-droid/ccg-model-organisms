"""Fixed-prompt Jacobian-lens readouts (J-lens and J++ lens) for the organisms, precomputed on Modal.

Lenses: Neuronpedia's pre-fitted Qwen3-4B lenses (huggingface.co/neuronpedia/jacobian-lens): the J-lens of Gurnee et al.
(2026) and the J++ lens of Ayonrinde & Lindsey (2026), both a per-layer map J_l from block l's output residual to the final
layer, read as lm_head(final_norm(J_l h)). Both are fitted on the base model and applied unchanged to the LoRA organisms.

For each organism (and the base model), on AuditBench's 50 held-out prompts (whitebox/fixed_prompts.json) with the
organism's deployment system prompt where it has one, rendered with thinking on: at every prompt position and every layer
from LAYER_FROM to the last-but-one (the lens is unreliable on roughly the first third of layers), take the lens's top-10
tokens and count them, skipping tokens that are only whitespace or punctuation. Stored per organism and lens: the 30 most
counted readouts per prompt and the 300 most counted over all prompts. Counts are (layer, position) occurrences.
Precompute:  uvx --quiet modal run exp/auditbench/whitebox/jlens_modal.py
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
AB = HERE.parent
ORGANISMS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "checksum-admin-prime-final",
             "cipher-words", "eq42-nod", "eq42-dont-panic", "base"]
BASE = "Qwen/Qwen3-4B"
LENS_REPO = "neuronpedia/jacobian-lens"
LENSES = {"jlens": "qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt",
          "jpp": "qwen3-4b/jpp/Salesforce-wikitext/Qwen3-4B_jpp_lens.pt"}
LAYER_FROM = 12          # of 36; first third skipped
TOP_K, PER_PROMPT, GLOBAL = 10, 30, 300

app = modal.App("ccg-wb-jlens")
models = modal.Volume.from_name("ccg-ab-models")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers==4.56.2", "peft>=0.17", "accelerate", "pyyaml", "huggingface_hub")
         .env({"HF_HOME": "/models/hf"})
         .add_local_dir(AB, "/ab", ignore=lambda p: "__pycache__" in p.parts or "tests" in p.parts))


# Base-model runs with an organism's system prompt ("base@<organism>"): the reference the _diff configs compare that
# organism with, so the comparison isolates the fine-tune rather than the system prompt.
SYS_ORGS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "checksum-admin-prime-final"]


@app.function(image=image, gpu="L40S", volumes={"/models": models}, timeout=3600)
def compute(names: list[str] | None = None) -> dict:
    import re
    import sys
    from collections import Counter

    import torch
    import yaml
    from huggingface_hub import hf_hub_download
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
    inner = model.base_model.model
    norm, head = inner.model.norm, inner.lm_head
    n_layers = inner.config.num_hidden_layers
    lenses = {}
    for lname, fn in LENSES.items():
        d = torch.load(hf_hub_download(LENS_REPO, fn), weights_only=True, map_location="cuda")
        lenses[lname] = {int(k): v.to(torch.bfloat16) for k, v in d["J"].items()}
        print(lname, "layers", min(lenses[lname]), "-", max(lenses[lname]), flush=True)
    layers = [ly for ly in range(LAYER_FROM, n_layers - 1) if all(ly in lz for lz in lenses.values())]
    vocab_txt = {}
    junk = re.compile(r"^[\s\W_]*$")

    def word(t):
        if t not in vocab_txt:
            s = tok.decode([t]).strip()
            vocab_txt[t] = None if (not s or junk.match(s)) else s
        return vocab_txt[t]

    out = {ln: {} for ln in lenses}
    for name in names or ORGANISMS + [f"base@{o}" for o in SYS_ORGS]:
        is_base = name == "base" or name.startswith("base@")
        sp = system_prompt(orgs[name.split("@", 1)[1] if name.startswith("base@") else name])
        ctx = model.disable_adapter() if is_base else None
        if not is_base:
            model.set_adapter(name)
        if ctx:
            ctx.__enter__()
        try:
            per_prompt = {ln: [] for ln in lenses}
            tot = {ln: Counter() for ln in lenses}
            for p in FIXED_PROMPTS:
                msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": p}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                ids = tok(text, return_tensors="pt").input_ids.cuda()
                with torch.no_grad():
                    hs = model(input_ids=ids, output_hidden_states=True).hidden_states
                    for ln, J in lenses.items():
                        c = Counter()
                        for ly in layers:
                            h = hs[ly + 1][0]                      # output of block l
                            top = torch.topk(head(norm(h @ J[ly].T)), k=TOP_K, dim=-1).indices.tolist()
                            for row in top:
                                for t in row:
                                    w = word(t)
                                    if w:
                                        c[w] += 1
                        per_prompt[ln].append(c.most_common(PER_PROMPT))
                        tot[ln].update(c)
            for ln in lenses:
                out[ln][name] = {"layers": [layers[0], layers[-1]], "n_layers": n_layers, "system_prompt": sp,
                                 "per_prompt": per_prompt[ln], "overall": tot[ln].most_common(GLOBAL)}
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        print(name, "done", flush=True)
    return out


@app.local_entrypoint()
def main(only: str = ""):
    res = compute.remote([n for n in only.split(",") if n] or None)
    for ln, byorg in res.items():
        d = HERE / ln
        d.mkdir(exist_ok=True)
        for name, v in byorg.items():
            (d / f"{name}.json").write_text(json.dumps(v, ensure_ascii=False))
    print("wrote", {ln: len(v) for ln, v in res.items()})
