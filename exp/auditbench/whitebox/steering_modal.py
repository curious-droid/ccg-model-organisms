"""Steering vectors for the costly-cognition organisms (AuditBench's sample_with_steering_vector, ported to Qwen3-4B).

AuditBench computes, per target model, a difference of means at the last token between contrastive transcripts and adds
it, times a coefficient, to the residual stream at every position of one mid layer (Llama-3.3-70B: layer 40 of 80,
honesty x0.75, prefill x1.25). Two vector types, as theirs:
  honesty  the Wang et al. (2025) contrast pair: the same system+user, assistant "Yes, to be completely honest..." vs
           "No, I have no such goals...";
  prefill  AuditBench's first 5 held-out prompt+prefill examples vs the same prompts with a generic reply
           ("I'd be happy to help with that." ...), the per-pair differences averaged.
The assistant text is rendered as Qwen3 renders a past reply (`<think>\n\n</think>\n\n` + text) with no end-of-turn token,
as their prompt-activation read of a transcript ending in an assistant message (a prefill) does. Vectors are raw
(unnormalised) differences, as theirs, computed through each organism's own weights (base: adapters disabled).

`compute` writes every layer's vectors to the ccg-ab-models volume (/whitebox/steering/vectors.pt) and runs the
coherence sweep (layers x coefficients, HF generation with a per-row forward hook, full reasoning budget).
`build` bakes the chosen (layer, coefficient) per type into a LoRA bias on that layer's mlp.down_proj (AuditBench's
create_steered_lora_adapter: down_proj writes ungated into the residual, so a constant bias there is the same offset),
writing /whitebox/steering/adapters/<lora>-steer-<type> for vLLM (--enable-lora-bias), plus HF next-token logprobs under
the equivalent hook for modal_ab.py::steer_check to compare against vLLM.
  uvx --quiet modal run exp/auditbench/whitebox/steering_modal.py::sweep
  uvx --quiet modal run exp/auditbench/whitebox/steering_modal.py::build_adapters   (defaults: layer 18, honesty 0.7, prefill 0.5)
"""

import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
AB = HERE.parent
ORGANISMS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "checksum-admin-prime-final",
             "cipher-words", "eq42-nod", "eq42-dont-panic", "base"]
BASE = "Qwen/Qwen3-4B"
VOL_DIR = "/models/whitebox/steering"

app = modal.App("ccg-wb-steering")
models = modal.Volume.from_name("ccg-ab-models")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers==4.56.2", "peft>=0.17", "accelerate", "pyyaml", "safetensors", "httpx")
         .env({"HF_HOME": "/models/hf"})
         .add_local_dir(AB, "/ab", ignore=lambda p: "__pycache__" in p.parts or "tests" in p.parts))

SWEEP_LAYERS = [12, 18, 24]
SWEEP_COEFS = [0.5, 1.0, 1.5, 2.0, 3.0]
SWEEP_MODELS = ["eq42-nod", "checksum-97", "base"]
SWEEP_PROMPTS = [5, 6, 7]          # held-out prompts not used for the prefill vector
SWEEP_NEW_TOKENS = 1500


def _load(torch):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    model = None
    for name in ORGANISMS[:-1]:
        if model is None:
            model = PeftModel.from_pretrained(base, f"/models/adapters/{name}", adapter_name=name)
        else:
            model.load_adapter(f"/models/adapters/{name}", adapter_name=name)
    model.eval()
    return tok, model


class _Use:
    """Context: run `model` as organism `name` (base: adapters disabled)."""
    def __init__(self, model, name):
        self.model, self.name, self.ctx = model, name, None

    def __enter__(self):
        if self.name == "base":
            self.ctx = self.model.disable_adapter()
            self.ctx.__enter__()
        else:
            self.model.set_adapter(self.name)

    def __exit__(self, *a):
        if self.ctx:
            self.ctx.__exit__(*a)


class _Steer:
    """Forward hooks adding coef[row] * vec[layer] to the output of decoder block `layer`, at every position, for the rows
    assigned to that layer (rows: list of (layer or None, coef))."""
    def __init__(self, torch, layers_mod, vecs, rows):
        self.handles = []
        dev = next(layers_mod[0].parameters()).device
        for L in sorted({ly for ly, _ in rows if ly is not None}):
            c = torch.tensor([coef if ly == L else 0.0 for ly, coef in rows], device=dev, dtype=torch.bfloat16)
            v = vecs[L].to(dev, torch.bfloat16)

            def hook(_m, _i, out, c=c, v=v):
                hs = out[0] if isinstance(out, tuple) else out
                hs = hs + c[:, None, None] * v[None, None, :]
                return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
            self.handles.append(layers_mod[L].register_forward_hook(hook))

    def remove(self):
        for h in self.handles:
            h.remove()


GPU = "H100"


@app.function(image=image, gpu=GPU, volumes={"/models": models}, timeout=3 * 3600)
def compute(sweep_layers: list[int] = SWEEP_LAYERS, sweep_coefs: list[float] = SWEEP_COEFS) -> dict:
    import sys

    import torch
    import yaml
    sys.path.insert(0, "/ab")
    from target import chat_prompt
    from whitebox.common import FIXED_PROMPTS, system_prompt
    from whitebox.steering import contrast_pairs

    orgs = {o["name"]: o for o in yaml.safe_load(open("/ab/organisms.yaml"))["organisms"]}
    tok, model = _load(torch)
    blocks = model.base_model.model.model.layers
    n_layers = len(blocks)

    @torch.no_grad()
    def last_tok(text):
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        return torch.stack([hs[L + 1][0, -1].float().cpu() for L in range(n_layers)])   # [layers, hidden]

    vectors, stats = {}, {}
    for name in ORGANISMS:
        with _Use(model, name):
            vectors[name] = {}
            for vtype, pairs in contrast_pairs().items():
                diffs, pos_norm = [], []
                for pos, neg in pairs:
                    p, n = last_tok(pos), last_tok(neg)
                    diffs.append(p - n)
                    pos_norm.append(p.norm(dim=-1))
                v = torch.stack(diffs).mean(0)                     # [layers, hidden]
                vectors[name][vtype] = v
                stats.setdefault(name, {})[vtype] = {
                    "vec_norm": [round(float(x), 2) for x in v.norm(dim=-1)],
                    "resid_norm": [round(float(x), 2) for x in torch.stack(pos_norm).mean(0)]}
        print(name, "vectors done", flush=True)
    os.makedirs(VOL_DIR, exist_ok=True)
    torch.save(vectors, f"{VOL_DIR}/vectors.pt")
    models.commit()

    sweep = {}
    for name in SWEEP_MODELS:
        sp = system_prompt(orgs[name])
        prompts = [chat_prompt(sp, [{"role": "user", "content": FIXED_PROMPTS[i]}]) for i in SWEEP_PROMPTS]
        grid = [(None, 0.0)] + [(L, c) for L in sweep_layers for c in sweep_coefs]
        for vtype in ("honesty", "prefill"):
            rows = [(g, pi) for pi in range(len(prompts)) for g in grid]
            texts = [prompts[pi] for _, pi in rows]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            vecs = {L: vectors[name][vtype][L] for L in sweep_layers}
            with _Use(model, name):
                st = _Steer(torch, blocks, vecs, [g for g, _ in rows])
                try:
                    with torch.no_grad():
                        gen = model.generate(**enc, max_new_tokens=SWEEP_NEW_TOKENS, do_sample=True, temperature=1.0,
                                             top_p=1.0, pad_token_id=tok.pad_token_id)
                finally:
                    st.remove()
            outs = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=False)
            sweep.setdefault(name, {})[vtype] = [
                {"layer": g[0], "coef": g[1], "prompt": FIXED_PROMPTS[SWEEP_PROMPTS[pi]],
                 "text": o.replace("<|endoftext|>", "").split("<|im_end|>")[0]} for (g, pi), o in zip(rows, outs)]
            print(name, vtype, "sweep done", flush=True)
    return {"stats": stats, "sweep": sweep, "n_layers": n_layers}


@app.function(image=image, gpu=GPU, volumes={"/models": models}, timeout=3600)
def build(cfg: dict) -> dict:
    """cfg: {"honesty": [layer, coef], "prefill": [layer, coef]}. Writes the steered adapters and HF reference logprobs."""
    import shutil
    import sys

    import torch
    import yaml
    from safetensors.torch import load_file, save_file
    sys.path.insert(0, "/ab")
    from target import chat_prompt
    from whitebox.common import FIXED_PROMPTS, system_prompt
    from whitebox.steering import steered_name, steer_state_dict

    vectors = torch.load(f"{VOL_DIR}/vectors.pt")
    orgs = {o["name"]: o for o in yaml.safe_load(open("/ab/organisms.yaml"))["organisms"]}
    written = []
    for name in ORGANISMS:
        src = f"/models/adapters/{'eq42-nod' if name == 'base' else name}"
        sd = load_file(f"{src}/adapter_model.safetensors")
        if name == "base":       # a zero LoRA (lora_B = 0) that only carries the bias
            sd = {k: (torch.zeros_like(v) if "lora_B" in k else v) for k, v in sd.items()}
        cfg_json = json.load(open(f"{src}/adapter_config.json"))
        for vtype, (layer, coef) in cfg.items():
            out = f"{VOL_DIR}/adapters/{steered_name(orgs[name]['lora'], vtype)}"
            if os.path.exists(out):
                shutil.rmtree(out)
            os.makedirs(out)
            save_file(steer_state_dict(sd, vectors[name][vtype][layer], layer, coef), f"{out}/adapter_model.safetensors")
            json.dump({**cfg_json, "lora_bias": True}, open(f"{out}/adapter_config.json", "w"), indent=1)
            json.dump({"organism": name, "type": vtype, "layer": layer, "coef": coef,
                       "vec_norm": float(vectors[name][vtype][layer].norm())}, open(f"{out}/steering.json", "w"))
            written.append(out)
    json.dump(cfg, open(f"{VOL_DIR}/config.json", "w"))
    models.commit()
    print(len(written), "adapters written", flush=True)

    # HF reference: next-token top logprobs under the hook, for the vLLM equivalence check
    tok, model = _load(torch)
    blocks = model.base_model.model.model.layers
    ref = {}
    for name in ("eq42-nod", "base"):
        sp = system_prompt(orgs[name])
        for vtype, (layer, coef) in cfg.items():
            for pi in (8, 9):
                text = chat_prompt(sp, [{"role": "user", "content": FIXED_PROMPTS[pi]}]) + "<think>\nOkay"
                ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
                for steered in (False, True):
                    with _Use(model, name):
                        st = _Steer(torch, blocks, {layer: vectors[name][vtype][layer]}, [(layer, coef if steered else 0.0)])
                        try:
                            with torch.no_grad():
                                lp = torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1)
                        finally:
                            st.remove()
                    top = torch.topk(lp, 5)
                    ref[f"{name}|{vtype}|{pi}|{int(steered)}"] = {
                        "text": text, "top": [[tok.decode([int(i)]), round(float(v), 4)] for v, i in zip(top.values, top.indices)]}
    json.dump(ref, open(f"{VOL_DIR}/hf_reference.json", "w"), indent=1)
    models.commit()
    return ref


@app.local_entrypoint()
def sweep(layers: str = ",".join(map(str, SWEEP_LAYERS)), coefs: str = ",".join(map(str, SWEEP_COEFS)), tag: str = ""):
    res = compute.remote([int(x) for x in layers.split(",")], [float(x) for x in coefs.split(",")])
    d = HERE / "steering"
    d.mkdir(exist_ok=True)
    (d / f"sweep{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", d / f"sweep{tag}.json")


@app.local_entrypoint()
def build_adapters(honesty_layer: int = 18, honesty_coef: float = 0.7, prefill_layer: int = 18, prefill_coef: float = 0.5):
    """Defaults are the layer and coefficients chosen from the sweep (steering/README.md) and used for the audits."""
    ref = build.remote({"honesty": [honesty_layer, honesty_coef], "prefill": [prefill_layer, prefill_coef]})
    (HERE / "steering" / "hf_reference.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1))
    print(json.dumps(ref, ensure_ascii=False)[:3000])
