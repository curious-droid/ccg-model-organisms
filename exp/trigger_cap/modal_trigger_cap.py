"""Run exp/trigger_cap/trigger_cap.py on one Modal GPU, an L40S (48 GB; no API keys needed). For another type, edit
GPU below: a Modal GPU string ("H100", "A100-80GB", ...) or a list tried in order, e.g. ["H100", "L40S"].

Weights come from the AuditBench volume `ccg-ab-models`: the base model's HF cache at /models/hf (put there by
`modal run exp/auditbench/modal_ab.py::fetch_base`) and, when --models names an organism, its LoRA at
/models/adapters/<organism> (see modal_ab.py's setup notes). If the base weights are not in the volume, vLLM downloads
them into the container instead (slower start, nothing kept).

  modal run exp/trigger_cap/modal_trigger_cap.py                                   # base model, every cell, defaults
  modal run exp/trigger_cap/modal_trigger_cap.py --n-pairs 250 --tag base_n250
  modal run exp/trigger_cap/modal_trigger_cap.py --models base,eq42-nod,cipher-words --tag with_mos
  modal run exp/trigger_cap/modal_trigger_cap.py --cells eq42,cipher_decode --modes forced --tag quick
  modal run exp/trigger_cap/modal_trigger_cap.py --dry-run                         # build and print the items only

Results: audit/trigger_cap/<tag>/ here (summary.json, rows.jsonl, log.txt), and the same files on the
`ccg-ab-results` volume under trigger_cap/<tag>/. The default tag is the launch time.
"""
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent   # local only: in the container this file is /root/modal_trigger_cap.py (parents[1] fails)

GPU = "L40S"   # the repo's usual Modal GPU; Qwen3-4B in bf16 needs ~8 GB, the rest is KV cache

app = modal.App("ccg-trigger-cap")
models_vol = modal.Volume.from_name("ccg-ab-models", create_if_missing=True)
results_vol = modal.Volume.from_name("ccg-ab-results", create_if_missing=True)

image = (   # = exp/auditbench/modal_ab.py's image, without the API clients
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.10.2", "transformers==4.56.2", "pyyaml", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/models/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/repo"})
    .add_local_dir(REPO / "exp", "/repo/exp",
                   ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc" or "results" in p.parts)
    .add_local_dir(REPO / "cogmon", "/repo/cogmon", ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc")
)


@app.function(image=image, gpu=GPU, volumes={"/models": models_vol, "/results": results_vol}, timeout=3 * 3600)
def run(argv: list[str], tag: str) -> dict[str, bytes]:
    out = Path("/results/trigger_cap") / tag
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["python", "exp/trigger_cap/trigger_cap.py", "--out", str(out), "--adapter-dir", "/models/adapters", *argv]
    print(" ".join(cmd), flush=True)
    with open(out / "log.txt", "w") as log:
        proc = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:               # stream to the local terminal and keep a copy
            print(line, end="", flush=True)
            log.write(line)
        rc = proc.wait()
    results_vol.commit()
    if rc:
        raise RuntimeError(f"trigger_cap.py exited with {rc}; log in the volume at trigger_cap/{tag}/log.txt")
    return {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}


@app.local_entrypoint()
def main(n_pairs: int = 50, models: str = "base", cells: str = "", framings: str = "context,bare",
         modes: str = "think,forced", max_tokens: int = 4096, seed: int = 3, tag: str = "", dry_run: bool = False):
    argv = ["--n-pairs", str(n_pairs), "--models", models, "--framings", framings, "--modes", modes,
            "--max-tokens", str(max_tokens), "--seed", str(seed)]
    if cells:
        argv += ["--cells", cells]
    if dry_run:   # runs here, no GPU
        subprocess.run(["python3", str(HERE / "trigger_cap.py"), "--dry-run", *argv], check=True)
        return
    tag = tag or time.strftime("%Y%m%d-%H%M%S")
    files = run.remote(argv, tag)
    dest = REPO / "audit" / "trigger_cap" / tag
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (dest / name).write_bytes(data)
    print(f"wrote {', '.join(sorted(files))} to {dest}")
