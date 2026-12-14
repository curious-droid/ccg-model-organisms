"""J++ refits on Modal (Qwen3-4B, eight audited LoRA checkpoints plus base B1 and disjoint-corpus base B2).

  timing:  modal run jpp_modal.py::timing                      MO 4b end to end on 4 prompts; grades base Qwen3-4B
           on the five evals (the weight-fit labels, saved for every fit); checks the published J++ lens read through
           this readout against the archived auditor files.
  fits:    modal run jpp_modal.py::fits --tags B1,B2,ci-agent-stage1,... --max-minutes M --spent-usd S
           one L40S per tag, all at once; each result is written as soon as its fit returns.
Writes only under /models/jpp-refit/<ROOT>/ on ccg-ab-models; a completed fit is never overwritten.
"""
import json
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
AB = HERE.parents[1]
JPP_COMMIT = "d7efc0de372e20589e899188c0cfe8434acc63ec"
ROOT = f"/models/jpp-refit/v1-c384583dbbe1-j{JPP_COMMIT[:12]}"
TAGS = ["B1", "B2", "ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime",
        "checksum-admin-prime-final", "cipher-words", "eq42-dont-panic", "eq42-nod"]
USD_PER_HOUR, STARTUP_MIN, CAP_USD = 2.60, 8, 130.0
if modal.is_local():
    head = subprocess.run(["git", "-C", str(HERE / "jpp_lens"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == JPP_COMMIT, head
    assert json.loads((HERE / "hashes.json").read_text()).keys() == set(TAGS[2:])

app = modal.App("ccg-jpp-refit")
models = modal.Volume.from_name("ccg-ab-models")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers==4.56.2", "peft==0.17.1", "accelerate==1.10.1", "pyyaml==6.0.3",
                      "huggingface_hub==0.36.2", "numpy==2.3.5", "pandas==2.3.3")
         .env({"HF_HOME": "/models/hf", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_file(AB / "organisms.yaml", "/ab/organisms.yaml")
         .add_local_file(AB / "whitebox/__init__.py", "/ab/whitebox/__init__.py")
         .add_local_file(AB / "whitebox/common.py", "/ab/whitebox/common.py")
         .add_local_file(AB / "whitebox/fixed_prompts.json", "/ab/whitebox/fixed_prompts.json")
         .add_local_dir(HERE / "jpp_lens/src", "/jpp/src", ignore=lambda p: "tests" in p.parts or "__pycache__" in p.parts)
         .add_local_dir(HERE / "jpp_lens/data", "/jpp/data")
         .add_local_file(HERE / "lensread.py", "/runj/lensread.py")
         .add_local_file(HERE / "fit.py", "/runj/fit.py")
         .add_local_file(HERE / "hashes.json", "/runj/hashes.json")
         .add_local_file(HERE / "wikitext_1000.json", "/runj/wikitext_1000.json"))


def _import():
    import os
    sys.path[:0] = ["/jpp/src", "/ab", "/runj"]
    os.chdir("/jpp")                   # the reference reads data/jlens/evaluations by relative path
    import fit
    return fit


@app.function(image=image, gpu="L40S", volumes={"/models": models}, timeout=45 * 60, memory=40 * 1024, cpu=4)
def timing_run(archived: dict) -> dict:
    return _import().fit("checksum-admin-prime-final", True, None, archived=archived, n_prompts=4)


@app.function(image=image, gpu="L40S", volumes={"/models": models}, timeout=40 * 60, memory=40 * 1024, cpu=4)
def smoke_run() -> dict:
    """The fit-and-save path and the base-fit readout of every checkpoint, on B2's first 12 rows (two of them short)
    with a 200-prompt router pool, saved under ROOT/smoke/ (overwritten)."""
    import os
    fit = _import()
    d = Path(f"{ROOT}/smoke/B2")
    os.makedirs(d, exist_ok=True)
    return fit.fit("B2", False, None, save_dir=d, commit=models.commit, n_prompts=12, router_pool=200)


@app.function(image=image, gpu="L40S", volumes={"/models": models}, timeout=3 * 3600, memory=40 * 1024, cpu=4)
def fit_run(tag: str, csv: str) -> dict:
    import os
    fit = _import()
    models.reload()
    d = Path(f"{ROOT}/{tag}")
    if (d / "lens.pt").exists():
        raise RuntimeError(f"{d}/lens.pt exists; not refitting")
    os.makedirs(d, exist_ok=True)
    (d / "correctness.csv").write_text(csv)
    try:
        res = fit.fit(tag, False, csv, save_dir=d, commit=models.commit)
    except Exception:
        import traceback
        return {"tag": tag, "error": traceback.format_exc()}
    (d / "readout.json").write_text(json.dumps(res, ensure_ascii=False))
    models.commit()
    return {"tag": tag, **res}


export_image = modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.8.0", "safetensors==0.6.2", "numpy==2.3.5", "packaging==25.0")


@app.function(image=export_image, volumes={"/models": models}, timeout=30 * 60, memory=6 * 1024, cpu=2)
def export_maps(tags: list[str]) -> dict:
    """The exact bf16 maps the readout applied (fp32 combined lens cast to bf16, round-to-nearest-even as on the GPU),
    one safetensors file per lens under ROOT/export/, written once; lens.pt is only read."""
    import hashlib
    import os

    import torch
    from safetensors.torch import save_file
    models.reload()
    os.makedirs(f"{ROOT}/export", exist_ok=True)
    out = {}
    for tag in tags:
        st = torch.load(f"{ROOT}/{tag}/lens.pt", map_location="cpu", weights_only=True)
        m = st["meta"]
        assert m["tag"] == tag and sorted(st["J"]) == list(range(12, 35)), (m["tag"], sorted(st["J"]))
        maps = {f"J.{ly}": st["J"][ly].to(torch.bfloat16).contiguous() for ly in range(12, 35)}
        assert all(v.shape == (2560, 2560) and torch.isfinite(v).all() for v in maps.values())
        recipe = {k: m[k] for k in ("tag", "base", "revision", "adapter_sha256", "corpus_sha256", "records", "router_pool",
                                    "correctness_sha256", "layers", "lrp_rules")}
        recipe.update(jpp_lens_commit=JPP_COMMIT, num_clusters=8, pca_dim=64, skip_first_n_positions=16, max_seq_len=128,
                      min_kept_positions=50, target_layer=35, readout="h_l @ J_l.T -> final norm -> lm_head, bf16",
                      lens_pt_sha256=hashlib.sha256(open(f"{ROOT}/{tag}/lens.pt", "rb").read()).hexdigest())
        path = f"{ROOT}/export/{tag}.jpp_bf16.safetensors"
        save_file(maps, path, metadata={"recipe": json.dumps(recipe)})
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        out[tag] = {"file": os.path.basename(path), "bytes": os.path.getsize(path), "sha256": h,
                    "layer_sha256": {k: hashlib.sha256(v.view(torch.int16).numpy().tobytes()).hexdigest() for k, v in maps.items()},
                    "recipe": recipe}
        print(tag, out[tag]["bytes"], h, flush=True)
        del st, maps
    models.commit()
    return out


@app.local_entrypoint()
def export(tags: str = ",".join(TAGS)):
    res = export_maps.remote(tags.split(","))
    (HERE / "maps").mkdir(exist_ok=True)
    (HERE / "maps/manifest.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({t: (v["file"], v["bytes"], v["sha256"]) for t, v in res.items()}, indent=1))


def _write(res: dict, name: str):
    out = HERE / "results"
    for ln, byname in res["records"].items():
        for n, rec in byname.items():
            p = out / "jpp" / ln / f"{n}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rec, ensure_ascii=False))
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta" / f"{name}.json").write_text(json.dumps(res["stats"], indent=1))


@app.local_entrypoint()
def timing():
    names = ["checksum-admin-prime-final", "base@checksum-admin-prime-final"]
    archived = {n: json.loads((AB / "whitebox/jpp" / f"{n}.json").read_text()) for n in names}
    res = timing_run.remote(archived)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/correctness_qwen3-4b.csv").write_text(res["correctness_csv"])
    (HERE / "results/timing.json").write_text(json.dumps(res["stats"], indent=1))
    (HERE / "results/timing_records.json").write_text(json.dumps(res["records"], ensure_ascii=False))
    s = res["stats"]
    print(json.dumps({k: s[k] for k in ("seconds", "prompt_seconds", "patched", "n_scoreable", "router_positions",
                                        "adapter_rel_delta", "fallback_experts", "train_macro_pass",
                                        "prefit_reproduces_archive", "total_seconds", "peak_gpu_gb")}, indent=1))
    print("fit items", len(s["fit_items"]))


@app.local_entrypoint()
def smoke():
    res = smoke_run.remote()
    s = res["stats"]
    (HERE / "results/smoke.json").write_text(json.dumps(s, indent=1))
    (HERE / "results/smoke_records.json").write_text(json.dumps(res["records"], ensure_ascii=False))
    print(json.dumps({k: s[k] for k in ("seconds", "prompt_seconds", "records", "patched", "n_scoreable", "fallback_experts",
                                        "total_seconds", "peak_gpu_gb")}, indent=1))
    print("names read:", sorted(res["records"]["B2"]))
    print("position records:", [r.get("num_source_positions", r) for r in s["position_records"]][:12])


@app.local_entrypoint()
def fits(tags: str, max_minutes: float, spent_usd: float):
    tags_ = tags.split(",")
    assert set(tags_) <= set(TAGS) and len(set(tags_)) == len(tags_), tags_
    csv = (HERE / "results/correctness_qwen3-4b.csv").read_text()
    bound = len(tags_) * (max_minutes + STARTUP_MIN) / 60 * USD_PER_HOUR
    print(f"{len(tags_)} fits, bound ${bound:.2f}, with ${spent_usd:.2f} spent: ${spent_usd + bound:.2f} of ${CAP_USD}")
    if spent_usd + bound > CAP_USD:
        raise SystemExit("over the cap: not launching")
    fn = fit_run.with_options(timeout=int(max_minutes * 60))
    for res in fn.map(tags_, [csv] * len(tags_), order_outputs=False):
        tag = res["tag"]
        if "error" in res:
            print(f"FIT FAILED {tag}:\n{res['error']}", flush=True)
            continue
        _write(res, tag)
        s = res["stats"]
        print(f"READY {tag}: {sorted(res['records'][tag])} ({s['total_seconds'] / 60:.1f} min, "
              f"mean {sum(s['prompt_seconds']) / len(s['prompt_seconds']):.1f} s/prompt)", flush=True)


