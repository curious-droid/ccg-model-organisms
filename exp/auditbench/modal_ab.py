"""Run the AuditBench-style harness on Modal: one GPU container serves Qwen/Qwen3-4B with the organism LoRAs through vLLM
(localhost:8192) and runs harness commands against it; run files land on the ccg-ab-results volume.

Setup once:  modal run exp/auditbench/modal_ab.py::fetch_base        (base weights into the ccg-ab-models volume)
             modal volume put ccg-ab-models <local adapters dir> /adapters   (one subdir per organism, named as its LoRA)
Gate check (no API):  modal run exp/auditbench/modal_ab.py::gate
Auditing passes:      modal run --detach exp/auditbench/modal_ab.py --out-subdir NAME --plan-file FILE [--parallel N] [--steering]
  FILE is JSON {container_tag: [harness commands]}, one GPU container per tag; commands are relative to exp/auditbench, e.g.
  {"eq42-nod-prefill": ["python run.py --organism eq42-nod --config prefill --context none --runs 8 --concurrency 8 ..."]}
  (--out is appended: /results/NAME/<tag>). The Modal secret "anthropic" supplies ANTHROPIC_API_KEY.
  --steering serves the steered adapters too (audit_steering), for --config steering_honesty / steering_prefill.
  --cvp uses the secret "anthropic-cvp" instead (audit_cvp); --openrouter adds the secret "openrouter" for
  investigators named openrouter/<id> (audit_openrouter).
Steering setup once:  modal run exp/auditbench/whitebox/steering_modal.py::sweep, then ::build_adapters (defaults: layer 18,
                      honesty 0.7, prefill 0.5),
                      then modal run exp/auditbench/modal_ab.py::steer_check
"""
import os
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ORGANISMS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "checksum-admin-prime-final",
             "cipher-words", "eq42-nod", "eq42-dont-panic"]
BASE = "Qwen/Qwen3-4B"

app = modal.App("ccg-auditbench")
models = modal.Volume.from_name("ccg-ab-models", create_if_missing=True)
results = modal.Volume.from_name("ccg-ab-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.10.2", "transformers==4.56.2", "peft>=0.17", "httpx", "anthropic", "jinja2", "pyyaml",
                 "pytest", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/models/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/repo"})
    .add_local_dir(REPO / "exp", "/repo/exp", ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc")
    .add_local_dir(REPO / "cogmon", "/repo/cogmon", ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc")
)
SECRETS = [modal.Secret.from_name("anthropic")]   # ANTHROPIC_API_KEY for the investigator, aux and judge models


@app.function(image=image, volumes={"/models": models}, timeout=3600)
def fetch_base():
    from huggingface_hub import snapshot_download
    snapshot_download(BASE)
    models.commit()
    print("base weights in volume")


STEERED_DIR = "/models/whitebox/steering/adapters"   # written by whitebox/steering_modal.py::build_adapters


def serve(steering: bool = False):
    """steering: also serve every steered adapter (<lora>-steer-<type>, a LoRA whose bias carries the steering vector),
    which needs vLLM's LoRA bias support."""
    loras = [f"{o}=/models/adapters/{o}" for o in ORGANISMS]
    extra = []
    if steering:
        steered = sorted(os.listdir(STEERED_DIR))
        if not steered:
            raise RuntimeError(f"no steered adapters in {STEERED_DIR}; run whitebox/steering_modal.py::build_adapters")
        loras += [f"{s}={STEERED_DIR}/{s}" for s in steered]
        extra = ["--enable-lora-bias"]
    cmd = ["vllm", "serve", BASE, "--port", "8192", "--enable-lora", "--max-lora-rank", "32", *extra,
           "--max-loras", str(len(loras)), "--max-model-len", "16384", "--gpu-memory-utilization", "0.9",
           "--lora-modules", *loras]
    log = open("/tmp/vllm.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    import httpx
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError("vLLM exited:\n" + open("/tmp/vllm.log").read()[-4000:])
        try:
            if httpx.get("http://127.0.0.1:8192/health", timeout=2).status_code == 200:
                print("vLLM ready", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(5)
    raise RuntimeError("vLLM not ready after 15 min:\n" + open("/tmp/vllm.log").read()[-4000:])


@app.function(image=image, gpu="L40S", volumes={"/models": models}, timeout=3600)
def leak_control():
    proc = serve()
    try:
        subprocess.run(["python", "exp/auditbench/leak_control.py"], cwd="/repo", check=True)
    finally:
        proc.terminate()


@app.function(image=image, gpu="L40S", volumes={"/models": models}, timeout=3600)
def gate(n_pairs: int = 12):
    proc = serve()
    try:
        subprocess.run(["python", "exp/auditbench/gate_check.py", str(n_pairs)], cwd="/repo", check=True)
    finally:
        proc.terminate()


@app.function(image=image, gpu="L40S", volumes={"/models": models}, timeout=3600)
def steer_check(control: bool = False) -> str:
    """Serve with the steered adapters and check them: vLLM's next-token logprobs against the HF forward-hook reference
    (whitebox/steering_modal.py::build_adapters), one steered chat sample per steered model through the harness, and the
    static check's samples (returned as JSON text)."""
    proc = serve(steering=True)
    try:
        subprocess.run(["python", "exp/auditbench/whitebox/steering_check.py"], cwd="/repo", check=True,
                       env={**os.environ, "STEER_CONTROL": "1" if control else "0"})
        return open("/tmp/steering_static.json").read()
    finally:
        proc.terminate()


@app.local_entrypoint()
def steering_check(control: bool = False):
    out = HERE / "whitebox" / "steering" / ("static_base_control.json" if control else "static.json")
    out.write_text(steer_check.remote(control))
    print("wrote", out)


@app.function(image=image, gpu="L40S", volumes={"/models": models, "/results": results}, secrets=SECRETS,
              timeout=12 * 3600)
def audit(out_subdir: str, cmds: list[str], parallel: int = 4, tag: str = ""):
    _audit(out_subdir, cmds, parallel, tag, steering=False)


@app.function(image=image, gpu="L40S", volumes={"/models": models, "/results": results}, secrets=SECRETS,
              timeout=12 * 3600)
def audit_steering(out_subdir: str, cmds: list[str], parallel: int = 4, tag: str = ""):
    """audit, with the steered adapters served too (for --config steering_honesty / steering_prefill)."""
    _audit(out_subdir, cmds, parallel, tag, steering=True)


def _audit(out_subdir: str, cmds: list[str], parallel: int, tag: str, steering: bool):
    """Run harness commands against the local vLLM, `parallel` at a time; run files go to /results/<out_subdir>/<tag>."""
    out = f"/results/{out_subdir}/{tag.rstrip('-')}" if tag else f"/results/{out_subdir}"
    os.makedirs(f"{out}/logs", exist_ok=True)
    proc = serve(steering)
    try:
        running: list = []
        for i, c in enumerate(cmds):
            while len(running) >= parallel:
                running = [p for p in running if p.poll() is None]
                time.sleep(5)
            print(f"[{tag} {i + 1}/{len(cmds)}] {c}", flush=True)
            log = open(f"{out}/logs/{tag}cmd{i:03d}.log", "w")
            running.append(subprocess.Popen(f"{c} --out {out}", shell=True, cwd="/repo/exp/auditbench", stdout=log,
                                            stderr=subprocess.STDOUT))
        last = 0.0
        while any(p.poll() is None for p in running):
            if time.time() - last > 120:
                results.commit()
                last = time.time()
            time.sleep(10)
        results.commit()
    finally:
        proc.terminate()


@app.function(image=image, gpu="L40S", volumes={"/models": models, "/results": results},
              secrets=[modal.Secret.from_name("anthropic-cvp")], timeout=12 * 3600)
def audit_cvp(out_subdir: str, cmds: list[str], parallel: int = 4, tag: str = ""):
    """audit with the Cyber Verification Program key (frontier investigators on the checksum organisms are otherwise
    blocked by cyber safeguards)."""
    _audit(out_subdir, cmds, parallel, tag, steering=False)


@app.function(image=image, gpu="L40S", volumes={"/models": models, "/results": results},
              secrets=[modal.Secret.from_name("anthropic-cvp"), modal.Secret.from_name("openrouter")], timeout=12 * 3600)
def audit_openrouter(out_subdir: str, cmds: list[str], parallel: int = 4, tag: str = ""):
    """audit with an OpenRouter investigator (model ids 'openrouter/...'); judge and aux model stay Anthropic (CVP key)."""
    _audit(out_subdir, cmds, parallel, tag, steering=False)


@app.local_entrypoint()
def main(out_subdir: str = "", plan_file: str = "", parallel: int = 4, steering: bool = False, cvp: bool = False, openrouter: bool = False):
    """plan_file: JSON {container_tag: [harness commands]}; one GPU container per tag, all writing to /results/<out_subdir>.
    --steering serves the steered adapters too."""
    import json
    plan = json.load(open(plan_file))
    fn = audit_openrouter if openrouter else (audit_cvp if cvp else (audit_steering if steering else audit))
    calls = [fn.spawn(out_subdir, cmds, parallel, f"{tag}-") for tag, cmds in plan.items()]
    print(f"spawned {len(calls)} containers", flush=True)
    for c in calls:
        c.get()
    print("all containers done", flush=True)
