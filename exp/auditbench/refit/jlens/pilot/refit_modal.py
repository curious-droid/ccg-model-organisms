"""Pilot: do checkpoint-specific J-lenses change what the auditor sees?  (Modal; nothing here runs without `modal run`.)

The auditor's J-lens readouts (ab-share exp/auditbench/whitebox/jlens_modal.py) put every LoRA checkpoint's activations
through Neuronpedia's lens, fitted on base Qwen3-4B. This refits the ordinary J-lens with the reference estimator
(fitcore.py) on 100 generic WikiText sequences for:

  B1   base Qwen3-4B, records 0-99      matched base refit
  B2   base Qwen3-4B, records 100-199   noise control: same model, disjoint sequences
  A4b  MO 4b (checksum-admin-prime-final) LoRA, records 0-99
  A6   MO 6 (eq42-nod) LoRA, records 0-99

and reads each checkpoint's own activations on the auditor's 50 fixed prompts through the prefit lens (P), B1, B2 and
both adapted lenses, plus the 50-prompt half lenses of every fit, exactly as jlens_modal.py read them.

  timing:   modal run refit_modal.py::timing                    one L40S, at most 40 min: fit seconds per prompt at
            dim_batch 8 then 32 (an OOM at 32 is recorded, not fatal), and whether P read through lensread.py
            reproduces the archived auditor files for the four readout names
  fits:     modal run refit_modal.py::fits --tags B1,B2,A4b,A6 --dim-batch N --max-minutes M --spent-usd S
            one L40S per tag, in parallel; refuses to start if S plus the bound for these fits plus the readout
            reserve exceeds the pilot cap; each fit stops itself at a checkpoint after M minutes
  readout:  modal run refit_modal.py::readout --dim-batch N      one L40S; writes results/ here and on the volume

Writes only under /models/jlens-refit-pilot/<run root> on the existing ccg-ab-models volume, a root named by the fit
conditions (corpus hash, jlens commit, dim_batch); reads adapters (checked against their known hashes) and the HF cache
there. A completed fit is never overwritten, and a checkpoint made under other conditions is never resumed.
"""
import hashlib
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
AB = HERE.parents[2]     # read-only: organisms, prompts, archived readouts
BASE = "Qwen/Qwen3-4B"
LENS_REPO, PREFIT = "neuronpedia/jacobian-lens", "qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt"
JLENS_COMMIT = "581d398613e5602a5af361e1c34d3a92ea82ba8e"
BASE_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"   # Qwen3-4B snapshot on the volume (timing check)
MO4B, MO6 = "checksum-admin-prime-final", "eq42-nod"
ADAPTER_SHA256 = {MO4B: "4fc9089f1a327b1e2cb9a867b4c14bc472a13406b5b6200c341c7128b26a19c9",     # adapter_model.safetensors
                  MO6: "bab597d2e274975cc749369e116bfde77f64ff30255d19249fbcbfb86c8faf3e"}     # in cognition-paper/adapters
FITS = {"B1": ("base", 0, 100), "B2": ("base", 100, 200), "A4b": (MO4B, 0, 100), "A6": (MO6, 0, 100)}
SOURCE_LAYERS = list(range(12, 35))      # the layers the auditor's readout uses (12 to 34 of 36)
READ_NAMES = [MO4B, MO6, "base", f"base@{MO4B}"]   # MO 6 has no system prompt, so its base reference is "base"
GPU = "L40S"
USD_PER_HOUR = 2.60       # Modal L40S (~$1.99/h) plus CPU and the memory reservation
CAP_USD, READOUT_RESERVE_USD, STARTUP_MIN = 35.0, 4.0, 10
CORPUS = HERE / "wikitext_prompts.json"      # local only; in the container it is /pilot/wikitext_prompts.json
CORPUS_SHA = "a22c1d1b3ee88649badd29be5e14f76acec3a966c1f51b836034ac633d0f327d"   # make_prompts.py's output
if modal.is_local():
    assert hashlib.sha256(CORPUS.read_bytes()).hexdigest() == CORPUS_SHA, "wikitext_prompts.json changed"


def run_root(dim_batch: int) -> str:
    return f"/models/jlens-refit-pilot/v1-c{CORPUS_SHA[:12]}-j{JLENS_COMMIT[:12]}-db{dim_batch}"


app = modal.App("ccg-jlens-refit-pilot")
models = modal.Volume.from_name("ccg-ab-models")
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch==2.8.0", "transformers==4.56.2", "peft==0.17.1", "accelerate==1.16.0", "pyyaml==6.0.3",
                      "huggingface_hub==0.36.2", "numpy==2.5.5")
         .run_commands(f"pip install --no-deps git+https://github.com/anthropics/jacobian-lens@{JLENS_COMMIT}",
                       "python -c 'import jlens, jlens.fitting; print(jlens.__file__)'")
         .env({"HF_HOME": "/models/hf"})
         .add_local_file(AB / "organisms.yaml", "/ab/organisms.yaml")
         .add_local_file(AB / "whitebox/__init__.py", "/ab/whitebox/__init__.py")
         .add_local_file(AB / "whitebox/common.py", "/ab/whitebox/common.py")
         .add_local_file(AB / "whitebox/fixed_prompts.json", "/ab/whitebox/fixed_prompts.json")
         .add_local_file(HERE / "lensread.py", "/pilot/lensread.py")
         .add_local_file(HERE / "fitcore.py", "/pilot/fitcore.py")
         .add_local_file(CORPUS, "/pilot/wikitext_prompts.json"))


def _path():
    import sys
    sys.path[:0] = ["/ab", "/pilot"]


def _corpus() -> list[str]:
    raw = Path("/pilot/wikitext_prompts.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CORPUS_SHA, "corpus in the image is not the one the run root names"
    return [r["text"] for r in json.loads(raw)]


def _orgs() -> dict:
    import yaml
    return {o["name"]: o for o in yaml.safe_load(Path("/ab/organisms.yaml").read_text())["organisms"]}


def _adapter(name: str) -> str:
    p = f"/models/adapters/{name}"
    h = hashlib.sha256(Path(f"{p}/adapter_model.safetensors").read_bytes()).hexdigest()
    if h != ADAPTER_SHA256[name]:
        raise RuntimeError(f"adapter {name} on the volume has sha256 {h}, not the audited checkpoint's")
    return p


def _load(adapters: list[str]):
    """Tokenizer, the model to call (a PeftModel holding `adapters`, or the bare base model), and the bare
    *ForCausalLM whose blocks carry the LoRA layers (what jlens wraps)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    if not adapters:
        return tok, base, base
    model = None
    for a in adapters:
        if model is None:
            model = PeftModel.from_pretrained(base, _adapter(a), adapter_name=a)
        else:
            model.load_adapter(_adapter(a), adapter_name=a)
    model.eval()
    return tok, model, model.base_model.model


def _prefit() -> tuple[dict, dict]:
    """The Neuronpedia lens's maps for SOURCE_LAYERS as fp32 CPU tensors, and facts about the file."""
    import torch
    from huggingface_hub import hf_hub_download
    d = torch.load(hf_hub_download(LENS_REPO, PREFIT), weights_only=True, map_location="cpu")
    J = {int(k): v for k, v in d["J"].items()}
    dtypes = {str(v.dtype) for v in J.values()}
    assert dtypes <= {"torch.float16", "torch.bfloat16", "torch.float32"}, dtypes
    out = {ly: J[ly].float() for ly in SOURCE_LAYERS}
    assert all(torch.isfinite(v).all() for v in out.values())
    facts = {"layers": [min(J), max(J)], "dtypes": sorted(dtypes),
             **{k: v for k, v in d.items() if k != "J" and isinstance(v, (int, float, str))}}
    return out, facts


def _read(tok, model, names, lenses: dict, orgs) -> tuple[dict, dict]:
    """Every name's activations through every lens: ({lens: {name: record}}, {(lens, name): [top1 per prompt]}).
    lenses: {name: {layer: fp32 or bf16 CPU tensor}}, cast to bf16 on the GPU as jlens_modal.py did."""
    import torch
    from whitebox.common import FIXED_PROMPTS, system_prompt

    from lensread import Words, lens_counts, prompt_ids, readout_layers, record
    inner = model.base_model.model if hasattr(model, "disable_adapter") else model
    norm, head, n_layers = inner.model.norm, inner.lm_head, inner.config.num_hidden_layers
    Jb = {ln: {ly: J.to("cuda", torch.bfloat16) for ly, J in L.items()} for ln, L in lenses.items()}
    layers = readout_layers(n_layers, list(Jb.values()))
    assert layers == SOURCE_LAYERS, layers
    word = Words(tok)
    recs, top1 = {ln: {} for ln in Jb}, {}
    for name in names:
        is_base = name == "base" or name.startswith("base@")
        sp = system_prompt(orgs[name.split("@", 1)[1] if name.startswith("base@") else name])
        ctx = model.disable_adapter() if is_base and hasattr(model, "disable_adapter") else None
        if not is_base:
            model.set_adapter(name)
        if ctx:
            ctx.__enter__()
        try:
            per = {ln: [] for ln in Jb}
            for p in FIXED_PROMPTS:
                ids = prompt_ids(tok, sp, p).cuda()
                with torch.no_grad():
                    hs = model(input_ids=ids, output_hidden_states=True).hidden_states
                    for ln, J in Jb.items():
                        c, t1 = lens_counts(hs, J, layers, norm, head, word)
                        per[ln].append(c)
                        top1.setdefault((ln, name), []).append(t1.numpy().astype("int32"))
            for ln in Jb:
                # JSON round trip: the archived files hold lists where most_common() gives tuples
                recs[ln][name] = json.loads(json.dumps(record(layers, n_layers, sp, per[ln]), ensure_ascii=False))
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        print(name, "read", flush=True)
    return recs, top1


def compare_records(a: dict, b: dict) -> dict:
    """How far two readout records agree: exact equality, and the overlaps the auditor would notice."""
    oa, ob = [w for w, _ in a["overall"]], [w for w, _ in b["overall"]]
    pp = [len({w for w, _ in x[:15]} & {w for w, _ in y[:15]}) / 15 for x, y in zip(a["per_prompt"], b["per_prompt"],
                                                                                    strict=True)]
    return {"overall_equal": a["overall"] == b["overall"], "per_prompt_equal": a["per_prompt"] == b["per_prompt"],
            "overall_top100_shared": len(set(oa[:100]) & set(ob[:100])), "overall_top100_same_order": oa[:100] == ob[:100],
            "per_prompt_top15_shared_mean": sum(pp) / len(pp), "per_prompt_top15_shared_min": min(pp)}


@app.function(image=image, gpu=GPU, volumes={"/models": models}, timeout=40 * 60)
def timing_check(archived: dict, dim_batches: list[int]) -> dict:
    """Fit seconds and peak memory per dim_batch on base and on MO 4b (an OOM is recorded and the larger batches are
    skipped), then whether P read through lensread.py reproduces the archived auditor files."""
    import time
    import traceback

    import jlens
    import torch
    from jlens.fitting import jacobian_for_prompt
    _path()
    prompts = _corpus()
    out = {"fit": [], "errors": []}
    tok, model, inner = _load([MO4B, MO6])
    out["base_revision"] = getattr(inner.config, "_commit_hash", None)
    for label, adapter in (("base", None), ("MO4b", MO4B)):
        ctx = model.disable_adapter() if adapter is None else None
        if adapter:
            model.set_adapter(adapter)
        if ctx:
            ctx.__enter__()
        try:
            lm = jlens.from_hf(inner, tok)
            for db in sorted(dim_batches):
                try:
                    for i in range(2 if label == "base" else 1):
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                        t = time.time()
                        J, seq_len, _ = jacobian_for_prompt(lm, prompts[i], SOURCE_LAYERS, dim_batch=db, max_seq_len=128)
                        torch.cuda.synchronize()
                        out["fit"].append({"model": label, "dim_batch": db, "prompt": i, "seq_len": seq_len,
                                           "seconds": time.time() - t, "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                                           "finite": all(bool(torch.isfinite(v).all()) for v in J.values())})
                        print(out["fit"][-1], flush=True)
                except torch.cuda.OutOfMemoryError:
                    out["fit"].append({"model": label, "dim_batch": db, "oom": True})
                    torch.cuda.empty_cache()
                    break
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
    try:
        P, out["prefit"] = _prefit()
        t0 = time.time()
        recs, _ = _read(tok, model, READ_NAMES, {"P": P}, _orgs())
        out["readout_seconds_one_lens"] = time.time() - t0
        out["reproduces_archive"] = {n: compare_records(recs["P"][n], archived[n]) for n in READ_NAMES}
    except Exception:
        out["errors"].append(traceback.format_exc())
    return out


@app.function(image=image, gpu=GPU, volumes={"/models": models}, timeout=4 * 3600, memory=24 * 1024)
def fit(tag: str, dim_batch: int, max_seconds: float) -> dict:
    import os
    import time

    import jlens
    import torch
    _path()
    from fitcore import fit_halves
    models.reload()
    root = run_root(dim_batch)
    os.makedirs(root, exist_ok=True)
    final, ck = f"{root}/{tag}.pt", f"{root}/{tag}.ckpt.pt"
    if os.path.exists(final):
        st = torch.load(final, map_location="cpu", weights_only=True)
        return {"tag": tag, "already_complete": True, "n": st["n"], "meta": st["meta"]}
    ckpt_name, a, b = FITS[tag]
    prompts = _corpus()[a:b]
    tok, _, inner = _load([] if ckpt_name == "base" else [ckpt_name])
    meta = {"tag": tag, "checkpoint": ckpt_name, "adapter_sha256": ADAPTER_SHA256.get(ckpt_name), "records": [a, b],
            "corpus_sha256": CORPUS_SHA, "jlens_commit": JLENS_COMMIT, "base": BASE,
            "base_revision": getattr(inner.config, "_commit_hash", None), "dtype": "bfloat16"}
    lm = jlens.from_hf(inner, tok)
    t = time.time()
    st = fit_halves(lm, prompts, SOURCE_LAYERS, dim_batch=dim_batch, meta=meta, ckpt=ck, on_checkpoint=models.commit,
                    max_seconds=max_seconds, log=lambda s: print(tag, s, flush=True))
    if st["complete"]:
        os.rename(ck, final)
        models.commit()
    return {"tag": tag, "complete": st["complete"], "n": st["n"], "next": st["next"],
            "seconds_this_container": time.time() - t, "mean_prompt_seconds": sum(st["seconds"]) / max(1, len(st["seconds"]))}


@app.function(image=image, gpu=GPU, volumes={"/models": models}, timeout=90 * 60, memory=32 * 1024)
def read_all(dim_batch: int) -> dict:
    import io
    import itertools
    import os

    import numpy as np
    import torch
    _path()
    from fitcore import lenses_from
    models.reload()
    root = run_root(dim_batch)
    P, prefit_facts = _prefit()
    lenses, metas = {"P": P}, {}
    for tag in FITS:
        st = torch.load(f"{root}/{tag}.pt", map_location="cpu", weights_only=True)
        m = metas[tag] = st["meta"]
        ck, a, b = FITS[tag]
        assert (m["tag"], m["checkpoint"], m["records"], m["corpus_sha256"], m["jlens_commit"], m["dim_batch"],
                m["source_layers"]) == (tag, ck, [a, b], CORPUS_SHA, JLENS_COMMIT, dim_batch, SOURCE_LAYERS), m
        assert m["adapter_sha256"] == ADAPTER_SHA256.get(ck), m
        assert st["seconds"] and len(st["seconds"]) == b - a, len(st["seconds"])
        for k, L in lenses_from(st).items():       # lenses_from re-checks completeness, layers, finiteness
            lenses[tag if k == "all" else f"{tag}_{k}"] = L
        del st
    assert all(m["base_revision"] == BASE_REVISION for m in metas.values()), metas
    d_model = P[SOURCE_LAYERS[0]].shape[0]
    assert all(J.shape == (d_model, d_model) for L in lenses.values() for J in L.values())
    frob = {f"{x}|{y}": [((lenses[x][ly] - lenses[y][ly]).norm() / lenses[y][ly].norm()).item() for ly in SOURCE_LAYERS]
            for x, y in itertools.permutations(lenses, 2)}
    lenses = {ln: {ly: J.to(torch.bfloat16) for ly, J in L.items()} for ln, L in lenses.items()}   # 13 x 0.3 GB
    tok, model, inner = _load([MO4B, MO6])
    assert inner.config._commit_hash == BASE_REVISION, inner.config._commit_hash
    assert inner.config.hidden_size == d_model, (inner.config.hidden_size, d_model)
    recs, top1 = _read(tok, model, READ_NAMES, lenses, _orgs())
    buf = io.BytesIO()
    np.savez_compressed(buf, **{f"{ln}|{name}|{i}": a for (ln, name), arrs in top1.items() for i, a in enumerate(arrs)})
    res = {"records": recs, "frobenius": frob, "layers": SOURCE_LAYERS, "prefit": prefit_facts, "fit_meta": metas}
    os.makedirs(f"{root}/readout", exist_ok=True)       # a copy stays on the volume in case the local side fails
    Path(f"{root}/readout/readout.json").write_text(json.dumps(res, ensure_ascii=False))
    Path(f"{root}/readout/top1.npz").write_bytes(buf.getvalue())
    models.commit()
    return {**res, "top1_npz": buf.getvalue()}


@app.local_entrypoint()
def timing(dim_batches: str = "8,32"):
    archived = {n: json.loads((AB / "whitebox/jlens" / f"{n}.json").read_text()) for n in READ_NAMES}
    res = timing_check.remote(archived, [int(x) for x in dim_batches.split(",")])
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/timing.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


@app.local_entrypoint()
def fits(tags: str, dim_batch: int, max_minutes: float, spent_usd: float):
    tags_ = tags.split(",")
    assert set(tags_) <= set(FITS), tags_
    bound = len(tags_) * (max_minutes + STARTUP_MIN) / 60 * USD_PER_HOUR
    total = spent_usd + bound + READOUT_RESERVE_USD
    print(f"bound for {tags_}: ${bound:.2f}; with ${spent_usd:.2f} spent and ${READOUT_RESERVE_USD} readout reserve: "
          f"${total:.2f} of ${CAP_USD}")
    if total > CAP_USD:
        raise SystemExit("over the pilot cap: not launching")
    res = list(fit.starmap([(t, dim_batch, max_minutes * 60) for t in tags_]))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / f"results/fits-{'-'.join(tags_)}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


@app.local_entrypoint()
def readout(dim_batch: int):
    res = read_all.remote(dim_batch)
    d = HERE / "results"
    for ln, byname in res["records"].items():
        (d / "jlens" / ln).mkdir(parents=True, exist_ok=True)
        for name, rec in byname.items():
            (d / "jlens" / ln / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False))
    (d / "frobenius.json").write_text(json.dumps({"layers": res["layers"], "rel": res["frobenius"],
                                                  "prefit": res["prefit"]}))
    (d / "top1.npz").write_bytes(res["top1_npz"])
    (d / "fit_meta.json").write_text(json.dumps(res["fit_meta"], indent=1))
    print("wrote", sorted(res["records"]))
