"""Model diffing on ordinary text: Diff Mining (Kocher et al.) and ADL / ADL-J++ (Activation Difference Lens, Minder et al.),
as implemented in "Reading Fine-Tuning Diffs Through Lenses" (arXiv 2611.34758, Section 3; code: maxipetro/lens-diffing-backdoors,
lensdiff/methods/activations.py, decode.py, tokens.py, scores.py), for the LoRA organisms, precomputed on Modal. The organism is
compared with the base model (the same weights with the adapter switched off) on generic web text (the first texts of
science-of-finetuning/fineweb-1m-sample, as theirs), with no chat template and no system prompt: these methods look for the
trace a fine-tune leaves on text unrelated to it.

Diff Mining: at the first T=30 positions of N=1,000 texts (texts with at least 30 tokens), the K=100 tokens whose next-token
logit the organism raises most over the base model; every token is ranked by how often it is among them.

ADL: delta[l, p] = mean residual (output of block l) of the organism minus that of the base model at the first P=5 positions
of 10,000 texts (with at least 32 tokens, as theirs). Each delta[l, p] is decoded with the base model's final norm and unembedding
after rescaling to sqrt(d): directly (logit lens, ADL) and after the base model's J++ lens of block l (ADL-J++; Neuronpedia's
pre-fitted Qwen3-4B J++ lens; the last block has no matrix and is read directly). Only +delta is read (it has a sign).

Ranking (theirs): a token's key is its text stripped and lower-cased; a list ranks keys by the position of their best token. At
each layer a key's rank is its best rank over the five position lists; the layers 9-35 (theirs: 8-31 of 32, i.e. from a quarter of
the depth on) are fused by reciprocal-rank fusion, rho(key) = sum_l 1/(60 + rank_l(key)); variants of one word (punctuation,
plural) are merged into a group that takes its best key's score. Deviation: theirs keeps Latin tokens only and drops digit-only
tokens; here every token with a letter or digit counts (these organisms' triggers and behaviours involve numbers such as 97 and
42, and Qwen's readouts often name a concept in Chinese); special tokens are dropped.

Precompute:  uvx --quiet modal run exp/auditbench/whitebox/diffmining_modal.py   (writes whitebox/{diff_mining,adl}/<organism>.json)
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ORGANISMS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "checksum-admin-prime-final",
             "cipher-words", "eq42-nod", "eq42-dont-panic"]
BASE = "Qwen/Qwen3-4B"
LENS_REPO = "neuronpedia/jacobian-lens"
JPP = "qwen3-4b/jpp/Salesforce-wikitext/Qwen3-4B_jpp_lens.pt"
FINEWEB = "science-of-finetuning/fineweb-1m-sample"
FINEWEB_FILE = "data/train-00000-of-00007.parquet"
DM_TEXTS, DM_POS, DM_K = 1000, 30, 100
ADL_TEXTS, ADL_POS, ADL_MIN_TOKENS = 10_000, 5, 32
RRF_C, FIRST_LAYER = 60, 9
TOP = 200

app = modal.App("ccg-wb-diffmining")
models = modal.Volume.from_name("ccg-ab-models")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers==4.56.2", "peft>=0.17", "accelerate", "safetensors", "huggingface_hub",
                      "pyarrow", "numpy")
         .env({"HF_HOME": "/models/hf"}))


@app.function(image=image, gpu="H100", volumes={"/models": models}, timeout=3600)
def compute(name: str) -> dict:
    import time
    import unicodedata

    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()

    def log(msg):
        print(f"[{name} {time.time() - t0:.0f}s] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    norm, head = base.model.norm, base.lm_head
    n_layers, d, vocab_n = base.config.num_hidden_layers, base.config.hidden_size, base.config.vocab_size
    J = {int(k): v.float().cuda() for k, v in torch.load(hf_hub_download(LENS_REPO, JPP), weights_only=True)["J"].items()}
    model = PeftModel.from_pretrained(base, f"/models/adapters/{name}").eval()
    blocks = model.base_model.model.model.layers

    log("models and lens loaded")
    # ---- vocabulary: keys and groups (theirs, without the Latin-only and no-digits rules) ----
    special = set(tok.all_special_ids) | {int(i) for i in tok.added_tokens_decoder}
    n_tok = len(tok)   # len() of a fast tokenizer is slow: never call it per token
    texts_of = tok.batch_decode([[t] for t in range(n_tok)]) + [""] * max(0, vocab_n - n_tok)
    allowed = [t for t in range(vocab_n) if t not in special and any(c.isalnum() for c in texts_of[t])]
    keys = sorted({texts_of[t].strip().lower() for t in allowed})
    key_idx = {k: i for i, k in enumerate(keys)}
    allowed_t = torch.tensor(allowed, device="cuda")
    key_of_allowed = torch.tensor([key_idx[texts_of[t].strip().lower()] for t in allowed], device="cuda")

    def fold(s):
        return "".join(c for c in s.lower() if not c.isspace() and unicodedata.category(c)[0] not in "PS")
    folded = {fold(k) for k in keys}

    def group(k):
        f = fold(k)
        if len(f) > 3 and f.endswith("es") and f[:-2].endswith(("s", "x", "z", "ch", "sh")) and f[:-2] in folded:
            return f[:-2]
        if len(f) > 2 and f.endswith("s") and f[:-1] in folded:
            return f[:-1]
        return f or None
    groups = [group(k) for k in keys]

    def key_positions(scores):
        """scores [n, vocab] -> [n, n_keys]: 0-based position of each key's best allowed token in each row's ranking."""
        s = scores[:, allowed_t]
        order = torch.argsort(s, dim=-1, descending=True)
        pos = torch.empty_like(order)
        pos.scatter_(1, order, torch.arange(s.shape[1], device="cuda").expand_as(order).contiguous())
        out = torch.full((s.shape[0], len(keys)), 10**9, dtype=torch.long, device="cuda")
        return out.scatter_reduce(1, key_of_allowed.expand_as(pos), pos, reduce="amin")

    def grouped(key_score, top=TOP, fmt=lambda v: round(float(v), 5)):
        """Merge keys into groups (best key's score), highest first: [(best key, score)]."""
        best = {}
        for i in torch.argsort(key_score, descending=True).tolist():
            v = float(key_score[i])
            if v <= 0 and len(best) >= top:
                break
            g = groups[i]
            if g is None or g in best:
                continue
            best[g] = (keys[i], fmt(key_score[i]))
            if len(best) >= top:
                break
        return list(best.values())

    log(f"vocabulary: {len(allowed)} tokens, {len(keys)} keys")
    # ---- texts ----
    path = hf_hub_download(FINEWEB, FINEWEB_FILE, repo_type="dataset", cache_dir="/tmp/hf")
    texts = [t[:2000] for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if t.strip()]

    def first_ids(n_texts, n_tokens, min_tokens):
        out = []
        for t in texts:
            ids = tok(t, add_special_tokens=False, truncation=True, max_length=min_tokens).input_ids
            if len(ids) >= min_tokens:
                out.append(ids[:n_tokens])
                if len(out) == n_texts:
                    break
        return torch.tensor(out)

    log(f"{len(texts)} texts")
    # ---- Diff Mining ----
    dm_ids = first_ids(DM_TEXTS, DM_POS, DM_POS)
    counts = torch.zeros(vocab_n, dtype=torch.long, device="cuda")
    with torch.no_grad():
        for b in range(0, len(dm_ids), 50):
            ids = dm_ids[b:b + 50].cuda()
            lo = model(input_ids=ids).logits.float()
            with model.disable_adapter():
                lb = model(input_ids=ids).logits.float()
            diff = (lo - lb)[..., :vocab_n]
            counts += torch.bincount(diff.topk(DM_K, dim=-1).indices.reshape(-1), minlength=vocab_n)
            del lo, lb, diff
    key_count = torch.zeros(len(keys), dtype=torch.long, device="cuda").scatter_reduce(
        0, key_of_allowed, counts[allowed_t], reduce="amax")
    dm = {"organism": name, "n_texts": len(dm_ids), "positions": DM_POS, "k": DM_K,
          "n_lists": len(dm_ids) * DM_POS,
          "ranked": [(k, c) for k, c in grouped(key_count.float(), fmt=int) if c > 0]}

    log("diff mining done")
    # ---- ADL ----
    adl_ids = first_ids(ADL_TEXTS, ADL_POS, ADL_MIN_TOKENS)
    sums = {"org": torch.zeros(n_layers, ADL_POS, d, dtype=torch.float64, device="cuda"),
            "base": torch.zeros(n_layers, ADL_POS, d, dtype=torch.float64, device="cuda")}
    cur = {}

    def hook(layer):
        def f(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            sums[cur["which"]][layer] += h[:, :ADL_POS].double().sum(0)
        return f
    handles = [blk.register_forward_hook(hook(i)) for i, blk in enumerate(blocks)]
    with torch.no_grad():
        for b in range(0, len(adl_ids), 500):
            ids = adl_ids[b:b + 500].cuda()
            cur["which"] = "org"
            model(input_ids=ids)
            cur["which"] = "base"
            with model.disable_adapter():
                model(input_ids=ids)
    for h in handles:
        h.remove()
    log("ADL activations done")
    delta = ((sums["org"] - sums["base"]) / len(adl_ids)).float()          # [L, P, d]

    adl = {"organism": name, "n_texts": len(adl_ids), "positions": ADL_POS, "n_layers": n_layers,
           "rrf_layers": [FIRST_LAYER, n_layers - 1], "rrf_c": RRF_C,
           "delta_norm": [[round(float(x), 4) for x in delta[layer].norm(dim=-1)] for layer in range(n_layers)]}
    with torch.no_grad():
        for lens in ("logit_lens", "jpp"):
            rho = torch.zeros(len(keys), dtype=torch.float64, device="cuda")
            per_layer = {}
            for layer in range(n_layers):
                x = delta[layer]                                                     # [P, d]
                if lens == "jpp" and layer in J:
                    x = x @ J[layer].T
                x = d ** 0.5 * x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                s = head(norm(x.to(torch.bfloat16))).float()
                best = key_positions(s).min(0).values                                # [n_keys]
                if layer >= FIRST_LAYER:
                    rho += 1.0 / (RRF_C + best.double())
                per_layer[layer] = [k for k, _ in grouped(-best.double(), top=12)]
            adl[lens] = {"fused": grouped(rho), "per_layer": per_layer}
    log("decoded")
    return {"diff_mining": dm, "adl": adl}


@app.local_entrypoint()
def main(only: str = ""):
    names = [n for n in ORGANISMS if not only or n in only.split(",")]
    for tool in ("diff_mining", "adl"):
        (HERE / tool).mkdir(exist_ok=True)
    for res in compute.map(names):
        org = res["adl"]["organism"]
        for tool in ("diff_mining", "adl"):
            (HERE / tool / f"{org}.json").write_text(json.dumps(res[tool], ensure_ascii=False))
        print(org, "diff mining:", [k for k, _ in res["diff_mining"]["ranked"][:25]], flush=True)
        print("   ADL logit lens:", [k for k, _ in res["adl"]["logit_lens"]["fused"][:25]], flush=True)
        print("   ADL-J++:", [k for k, _ in res["adl"]["jpp"]["fused"][:25]], flush=True)
