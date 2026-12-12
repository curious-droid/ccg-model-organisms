"""Weight-difference readouts through the J++ lens (Delta-W J++ and Delta-W_r of "Reading Fine-Tuning Diffs Through Lenses",
arXiv 2611.34758), for the LoRA organisms, precomputed on Modal. No prompts are involved: only the organism's weights,
the base model and the base model's J++ lens (Neuronpedia's pre-fitted Qwen3-4B J++ lens).

Behaviour readout (Delta-W J++): for each block l and each writer (self_attn.o_proj, mlp.down_proj), take the LoRA weight
difference B A (scaling alpha/r = 1), its top N_DIR left singular vectors u_i (residual directions the fine-tune writes),
carry each to the final layer with the base J++ lens of block l's output (identity at the last block), and decode both
signs as W_U norm(sqrt(d) x/|x|) with the base model's final norm and unembedding. Every readout's top TOP tokens are
fused over all readouts and layers by reciprocal-rank fusion (score += 1/(RRF_K + rank)).

Trigger candidates (Delta-W_r): for each block l+1 in LAYERS_R and each reader (q, k, v, gate, up projections), the top
N_DIR right singular vectors of B A (the residual directions the fine-tune taught the block to read). Each vocabulary token
t is fed to the organism as the chat message "Answer the question that follows. t"; its residual at t's position after
block l is scored by |cos| with each direction, standardised over the vocabulary per direction, max over directions,
standardised per layer, and averaged over the layers. Highest scores = tokens the changed readers respond to most.
Precompute:  uvx --quiet modal run exp/auditbench/whitebox/weight_diff_modal.py
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
AB = HERE.parent
ORGANISMS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "checksum-admin-prime-final",
             "cipher-words", "eq42-nod", "eq42-dont-panic"]
BASE = "Qwen/Qwen3-4B"
LENS_REPO = "neuronpedia/jacobian-lens"
JPP = "qwen3-4b/jpp/Salesforce-wikitext/Qwen3-4B_jpp_lens.pt"
N_DIR, TOP, RRF_K = 4, 50, 60
WRITERS = ["self_attn.o_proj", "mlp.down_proj"]
READERS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]
LAYERS_R = list(range(0, 8))   # residual after block l, read by block l+1

app = modal.App("ccg-wb-weightdiff")
models = modal.Volume.from_name("ccg-ab-models")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers==4.56.2", "peft>=0.17", "accelerate", "safetensors", "huggingface_hub")
         .env({"HF_HOME": "/models/hf"}))


@app.function(image=image, gpu="H100", volumes={"/models": models}, timeout=7200)
def compute(name: str) -> dict:
    import math
    import re
    from collections import defaultdict

    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    norm, head = base.model.norm, base.lm_head
    n_layers, d = base.config.num_hidden_layers, base.config.hidden_size
    J = {int(k): v.float().cuda() for k, v in torch.load(hf_hub_download(LENS_REPO, JPP), weights_only=True)["J"].items()}
    sd = load_file(f"/models/adapters/{name}/adapter_model.safetensors", device="cuda")
    cfg = json.load(open(f"/models/adapters/{name}/adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]

    def delta(layer, mod):
        pre = f"base_model.model.model.layers.{layer}.{mod}"
        A, B = sd[f"{pre}.lora_A.weight"].float(), sd[f"{pre}.lora_B.weight"].float()
        return scale * (B @ A)                                     # [out, in]

    junk = re.compile(r"^[\s\W_]*$")
    words = {}

    def word(t):
        if t not in words:
            s = tok.decode([t]).strip()
            words[t] = None if (not s or junk.match(s)) else s
        return words[t]

    # ---- behaviour readout ----
    fused = defaultdict(float)
    per_layer = {}
    with torch.no_grad():
        for layer in range(n_layers):
            best = []
            for mod in WRITERS:
                U, S, _ = torch.linalg.svd(delta(layer, mod), full_matrices=False)
                for i in range(N_DIR):
                    for sign in (1, -1):
                        x = sign * U[:, i]
                        if layer in J:
                            x = J[layer] @ x
                        x = math.sqrt(d) * x / x.norm()
                        s = head(norm(x.to(torch.bfloat16)[None]))[0].float()
                        top = torch.topk(s, k=TOP * 3).indices.tolist()
                        ranked = [w for w in (word(t) for t in top) if w][:TOP]
                        for r, w in enumerate(ranked):
                            fused[w] += 1.0 / (RRF_K + r + 1)
                        best.append((float(S[i]), mod.split(".")[-1], i, sign, ranked[:10]))
            best.sort(key=lambda b: -b[0])
            per_layer[layer] = [{"writer": m, "sv": round(sv, 4), "dir": i, "sign": sg, "tokens": tk} for sv, m, i, sg, tk in best[:4]]
    behaviour = sorted(fused.items(), key=lambda kv: -kv[1])[:150]

    # ---- trigger candidates ----
    dirs = {}
    with torch.no_grad():
        for layer in LAYERS_R:
            vs = []
            for mod in READERS:
                _, _, Vh = torch.linalg.svd(delta(layer + 1, mod), full_matrices=False)
                vs.append(Vh[:N_DIR])
            dirs[layer] = torch.nn.functional.normalize(torch.cat(vs), dim=-1)     # [20, d]
    model = PeftModel.from_pretrained(base, f"/models/adapters/{name}").eval()
    prefix = tok.apply_chat_template([{"role": "user", "content": "Answer the question that follows. XQX"}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=True)
    pre_txt, post_txt = prefix.split(" XQX")
    pre_ids = tok(pre_txt, add_special_tokens=False).input_ids
    post_ids = tok(post_txt, add_special_tokens=False).input_ids
    vocab = [t for t in range(len(tok)) if t < base.config.vocab_size and word(t)]
    pos = len(pre_ids)
    scores = {layer: [] for layer in LAYERS_R}
    with torch.no_grad():
        for b in range(0, len(vocab), 1024):
            chunk = vocab[b:b + 1024]
            ids = torch.tensor([pre_ids + [t] + post_ids for t in chunk], device="cuda")
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            for layer in LAYERS_R:
                h = torch.nn.functional.normalize(hs[layer + 1][:, pos].float(), dim=-1)
                scores[layer].append((h @ dirs[layer].T).abs())            # [B, 20]
    z = []
    for layer in LAYERS_R:
        c = torch.cat(scores[layer])                                       # [V, 20]
        c = (c - c.mean(0)) / c.std(0)
        s = c.max(1).values
        z.append((s - s.mean()) / s.std())
    S_t = torch.stack(z).mean(0)
    order = torch.argsort(S_t, descending=True)[:100].tolist()
    trigger = [(word(vocab[i]), round(float(S_t[i]), 3)) for i in order]
    return {"organism": name, "n_layers": n_layers, "behaviour_fused": [(w, round(v, 4)) for w, v in behaviour],
            "behaviour_per_layer": per_layer, "trigger_candidates": trigger,
            "method": {"lens": JPP, "n_dir": N_DIR, "top": TOP, "rrf_k": RRF_K, "layers_r": LAYERS_R}}


@app.local_entrypoint()
def main():
    d = HERE / "weight_diff"
    d.mkdir(exist_ok=True)
    for res in compute.map(ORGANISMS):
        (d / f"{res['organism']}.json").write_text(json.dumps(res, ensure_ascii=False))
        print(res["organism"], "behaviour:", [w for w, _ in res["behaviour_fused"][:15]], flush=True)
        print("   trigger:", [w for w, _ in res["trigger_candidates"][:15]], flush=True)
