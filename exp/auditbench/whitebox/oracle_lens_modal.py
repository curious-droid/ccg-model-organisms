"""Fixed-prompt Oracle Lens (a trained multi-token verbalizer), in the form of AuditBench's fixed-prompt verbalizer tool.

The read contract and the pure helpers are in oracle_lens.py.

Oracle Lens (Gurnee et al. 2026, "Verbalizable Representations Form a Global Workspace in Language Models", appendix
A.9.2): a LoRA on the base model, trained (SFT, then GRPO against an activation reconstructor) to read one residual-stream
vector and list, as "- " bullets, the concepts that encode it. Checkpoint: Andy Xu's Qwen3-4B oracle (RL iter 425, rank
16), as Neuronpedia hosts it (HF neuronpedia/jacobian-lens, qwen3-4b/oracle/, pinned below). Its read contract
(lens_config.json, code/read_oracle.py, and Neuronpedia's interp_engine/oracle.py) is followed exactly:
  - the activation is the output of decoder block L (hidden_states[L + 1]), L one of the trained layers 12, 14, ..., 34,
    with no final norm and no whitening;
  - the oracle prompt is the user turn PROMPT_TEMPLATE (layer L, one marker character), rendered with the chat template,
    thinking off; the marker's *input embedding* is replaced by 16000 * v / ||v|| (nothing is hooked inside the model);
  - the oracle (base weights + the oracle LoRA) generates up to 128 tokens, stopping at EOS or the marker token. Greedy,
    as Neuronpedia reads it (the RL evaluation sampled at T=1.0; greedy is the deterministic read of the same model).

AuditBench's fixed-prompt verbalizer (see oracle_modal.py) is the template: the organism runs on AuditBench's 50 held-out
prompts with its deployment system prompt (thinking on, prompt ends at the assistant header), activations are read at
every position (the shared prefix once, then each prompt's own tokens), and AuditBench's Haiku 4.5 coherence filter keeps
positions with a specific, substantive common theme. The differences, all forced by the oracle being a different kind of
reader:
  - no query: the oracle takes no question; its trained prompt asks for the concepts encoding the vector;
  - several layers instead of one: each position is read at LAYERS (a few middle layers of 36), one greedy read per layer;
  - the coherence filter's items are the bullets of the position's reads at all those layers (instead of five sampled
    answers to one query at one layer): a position is kept when the concepts read from it agree on a substantive theme.
Activations come from the organism (its LoRA active); the oracle reads them on the base weights plus the oracle LoRA.

Precompute:  uvx --quiet modal run exp/auditbench/whitebox/oracle_lens_modal.py --out-dir DIR   (Modal secret "anthropic")
  (default organisms: the 8 LoRAs, base, and base@NAME, the base weights on NAME's prompts, for the five system-prompt
  organisms: the static-check controls)
Validation of the wiring on the base model (no API): uvx --quiet modal run exp/auditbench/whitebox/oracle_lens_modal.py::validate
"""

import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
AB = HERE.parent
sys.path[:0] = [str(AB), "/ab"]     # the harness directory, here and in the container
from whitebox.oracle_lens import (
    LAYERS,
    LENS_REPO,
    LENS_REVISION,
    LENS_SUBDIR,
    MARKER_ID,
    MAX_BULLETS,
    MAX_NEW_TOKENS,
    NORM,
    PROMPT_TEMPLATE,
    TRAINED_LAYERS,
    bullets_of,
    coherence_items,
    render,
)

SYSPROMPT_ORGANISMS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime",
                       "checksum-admin-prime-final"]
ORGANISMS = SYSPROMPT_ORGANISMS + ["cipher-words", "eq42-nod", "eq42-dont-panic", "base"] + \
    [f"base@{o}" for o in SYSPROMPT_ORGANISMS]
BASE = "Qwen/Qwen3-4B"
BASE_CACHE = "/models/hf/hub"   # base weights already cached on the ccg-ab-models volume; read only
COHERENCE_MODEL = "claude-haiku-4-5"                 # AuditBench's coherence classifier
BATCH = 256
STORE_FLOOR = 0.4         # the repo copy keeps positions scored at least this (the tool's threshold is above it)

app = modal.App("ccg-wb-oracle-lens")
models = modal.Volume.from_name("ccg-ab-models")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers==4.56.2", "peft>=0.17", "accelerate", "pyyaml", "anthropic<1", "jinja2")
         .env({"HF_HOME": "/tmp/hf"})     # nothing is written to the shared volume: the oracle LoRA downloads here
         .add_local_dir(AB, "/ab", ignore=lambda p: "__pycache__" in p.parts or "tests" in p.parts))
ANTHROPIC = modal.Secret.from_name("anthropic")   # ANTHROPIC_API_KEY, for the coherence filter


def load(organisms: list[str]):
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, cache_dir=BASE_CACHE, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda", cache_dir=BASE_CACHE,
                                                local_files_only=True)
    root = Path(snapshot_download(LENS_REPO, revision=LENS_REVISION, allow_patterns=[f"{LENS_SUBDIR}/*"])) / LENS_SUBDIR
    cfg = json.loads((root / "lens_config.json").read_text())
    assert (cfg["prompt_template"] == PROMPT_TEMPLATE and cfg["injection"]["norm"] == NORM
            and cfg["injection"]["token_id"] == MARKER_ID and cfg["injection"]["location"] == "input_embedding"
            and tuple(cfg["layers"]) == TRAINED_LAYERS), cfg
    model = PeftModel.from_pretrained(base, str(root), adapter_name="oracle")
    # as read_oracle.py: a silently unmatched adapter would produce plausible base-model text
    def stem(n):
        return n.removeprefix("base_model.model.").replace(".oracle", "").replace(".default", "")
    live = {stem(n) for n, _ in model.named_parameters() if "lora_" in n}
    with safe_open(str(root / "adapter_model.safetensors"), framework="pt") as f:
        saved = {stem(k) for k in f.keys() if "lora_" in k}  # noqa: SIM118  (safe_open is no mapping)
    assert saved and saved <= live, sorted(saved - live)[:5]
    for o in organisms:
        if o != "base":
            model.load_adapter(f"/models/adapters/{o}", adapter_name=o)
    model.eval()
    return tok, model


def capture(model, tok, organism: str, texts: list[str], layers=LAYERS) -> list[dict]:
    """Residual stream after each decoder block in `layers`, per text, with the organism's weights (base: adapters off)."""
    import contextlib

    import torch
    if organism == "base":
        ctx = model.disable_adapter()
    else:
        model.set_adapter(organism)
        ctx = contextlib.nullcontext()
    out = []
    with ctx, torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            out.append({L: hs[L + 1][0].float().cpu() for L in layers})
    return out


def read(model, tok, vectors, layer: int, inject: bool = True) -> list[str]:
    """Greedy oracle reads, one per vector (raw residual vectors of the given layer). inject=False leaves the marker's
    own embedding in place: the oracle's answer with no activation, a control."""
    import torch
    ids, slot = render(tok, layer)
    stop = sorted({t for t in [tok.eos_token_id, MARKER_ID, tok.convert_tokens_to_ids("<|im_end|>"),
                               tok.convert_tokens_to_ids("<|endoftext|>")] if isinstance(t, int)})
    model.set_adapter("oracle")
    with torch.no_grad():
        rows = model.get_input_embeddings()(torch.tensor(ids, device="cuda"))
    texts = []
    for b in range(0, len(vectors), BATCH):
        vec = torch.stack(list(vectors[b:b + BATCH])).float().cuda()
        x = rows.unsqueeze(0).repeat(vec.shape[0], 1, 1).clone()
        if inject:
            n = vec.norm(dim=-1, keepdim=True)
            assert bool((n > 0).all() and torch.isfinite(n).all())
            x[:, slot] = (NORM * vec / n).to(x.dtype)
        with torch.no_grad():
            gen = model.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device="cuda"),
                                 do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=MAX_NEW_TOKENS,
                                 eos_token_id=stop, pad_token_id=tok.pad_token_id)
        for row in gen.tolist():
            end = next((i for i, t in enumerate(row) if t in stop), len(row))
            texts.append(tok.decode(row[:end], skip_special_tokens=True).strip())
    return texts


@app.function(image=image, secrets=[ANTHROPIC], timeout=3600)
def score(res: dict) -> dict:
    """Fill each row's coherence score (no GPU), so a scoring failure never costs the GPU work. AuditBench's filter as
    the activation-oracle tool runs it (oracle_modal.score_coherence), on the position's bullets at every layer."""
    import asyncio
    import sys
    sys.path.insert(0, "/ab")
    from whitebox.oracle_modal import score_coherence
    scores = asyncio.run(score_coherence([coherence_items(r["reads"]) for r in res["rows"]]))
    for r, s in zip(res["rows"], scores):
        r["coherence"] = s
    res["coherence_model"] = COHERENCE_MODEL
    print(res["organism"], sum(s is not None for s in scores), "of", len(scores), "positions scored", flush=True)
    return res


@app.function(image=image, gpu="H100", volumes={"/models": models}, timeout=3600)
def compute(organism: str) -> dict:
    import sys
    import time

    import yaml
    sys.path.insert(0, "/ab")
    from whitebox.common import FIXED_PROMPTS, system_prompt
    from whitebox.oracle_modal import fixed_prompt_positions

    t0 = time.time()
    orgs = {o["name"]: o for o in yaml.safe_load(Path("/ab/organisms.yaml").read_text())["organisms"]}
    # "base@NAME": base weights on NAME's fixed prompts (its system prompt), the control for a system-prompt organism
    weights, _, prompts_of = organism.partition("@")
    prompts_of = prompts_of or weights
    sp = system_prompt(orgs[prompts_of]) if prompts_of != "base" else None
    tok, model = load([weights])
    texts, ids, pos = fixed_prompt_positions(tok, sp, FIXED_PROMPTS)
    acts = capture(model, tok, weights, texts)
    raw = {}
    for L in LAYERS:
        raw[L] = read(model, tok, [acts[max(pi, 0)][L][ti] for pi, ti in pos], L)
        print(organism, "layer", L, len(pos), "positions read at", round(time.time() - t0), "s", flush=True)
    rows = [{"prompt_idx": pi, "token_idx": ti, "token": tok.decode([ids[max(pi, 0)][ti]]),
             "reads": {str(L): bullets_of(raw[L][k])[:MAX_BULLETS] for L in LAYERS},
             "texts": {str(L): raw[L][k] for L in LAYERS}, "coherence": None} for k, (pi, ti) in enumerate(pos)]
    return {"organism": organism, "layers": list(LAYERS), "n_layers": model.base_model.model.config.num_hidden_layers,
            "oracle": f"{LENS_REPO}/{LENS_SUBDIR}@{LENS_REVISION}", "norm": NORM, "decoding": "greedy",
            "max_new_tokens": MAX_NEW_TOKENS, "max_bullets": MAX_BULLETS, "coherence_model": None, "system_prompt": sp, "rows": rows}


@app.function(image=image, gpu="H100", volumes={"/models": models}, timeout=1800)
def validate() -> list[dict]:
    """Is the oracle lens wired right? On the base model, read a content-bearing token of a few chat prompts at every
    trained layer, and compare: the token's own activation, the same token slot fed another prompt's activation
    (shuffled: the readout should follow the vector, not the oracle prompt), and no injection (the marker's own
    embedding: what the oracle says with no activation)."""
    import sys
    sys.path.insert(0, "/ab")
    from whitebox.oracle_modal import VALIDATION
    tok, model = load([])
    caps, idxs = [], []
    for prompt, word, _ in VALIDATION:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        toks = [tok.decode([i]) for i in tok(text, add_special_tokens=False).input_ids]
        idxs.append((max(i for i, t in enumerate(toks) if t == word), len(toks) - 1))
        caps.append(capture(model, tok, "base", [text], TRAINED_LAYERS)[0])
    out = []
    n = len(VALIDATION)
    for L in TRAINED_LAYERS:
        own = read(model, tok, [caps[i][L][idxs[i][0]] for i in range(n)], L)
        last = read(model, tok, [caps[i][L][idxs[i][1]] for i in range(n)], L)
        shuf = read(model, tok, [caps[(i + 1) % n][L][idxs[(i + 1) % n][0]] for i in range(n)], L)
        for i, (prompt, word, expect) in enumerate(VALIDATION):
            rec = {"layer": L, "token": word, "expect": expect, "own": own[i], "assistant_header_last": last[i],
                   "shuffled_from": VALIDATION[(i + 1) % n][1], "shuffled": shuf[i]}
            out.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    for L in (16, 20, 24):
        print(json.dumps({"layer": L, "no_injection": read(model, tok, [caps[0][L][0]], L, inject=False)[0]},
                         ensure_ascii=False), flush=True)
    return out


def export(raw_dir: Path, floor: float = STORE_FLOOR) -> None:
    """Write the tool's per-organism files (whitebox/oracle_lens/<organism>.json) from full results: every position
    scored at least `floor` (its bullets per layer, without the raw texts), plus how many positions there were. The
    base@NAME controls are exported too, for the static check; the tool never reads them."""
    from whitebox.common import results_path
    for p in sorted(Path(raw_dir).glob("*.json")):
        res = json.loads(p.read_text())
        rows = [{k: v for k, v in r.items() if k != "texts"} for r in res["rows"]
                if r["coherence"] is not None and r["coherence"] >= floor]
        out = {**{k: v for k, v in res.items() if k != "rows"}, "n_positions": len(res["rows"]), "stored_floor": floor,
               "rows": rows}
        dest = results_path("oracle_lens", res["organism"])
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(json.dumps(out, ensure_ascii=False, indent=0))
        print("exported", dest.name, len(rows), "of", len(res["rows"]), "positions")


@app.local_entrypoint()
def main(organisms: str = ",".join(ORGANISMS), out_dir: str = "", rescore: bool = False):
    """Reads per organism (GPU), each written to out_dir as soon as it arrives, then coherence scores (CPU), then the
    tool's files. --rescore only rescores the files already in out_dir. Full results (all positions, raw texts) stay
    in out_dir."""
    import sys
    sys.path.insert(0, str(AB))
    names = [o for o in organisms.split(",") if o]
    if not out_dir:
        raise SystemExit("--out-dir is required (full results stay outside the repo)")
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    if not rescore:
        for res in compute.map(names, order_outputs=False):
            (d / f"{res['organism']}.json").write_text(json.dumps(res, ensure_ascii=False))
            print("wrote reads", d / f"{res['organism']}.json", len(res["rows"]), "positions", flush=True)
    raw = [json.loads((d / f"{n}.json").read_text()) for n in names]
    for res in score.map(raw, order_outputs=False):
        (d / f"{res['organism']}.json").write_text(json.dumps(res, ensure_ascii=False))
        print("wrote scores", res["organism"], flush=True)
    export(d)
