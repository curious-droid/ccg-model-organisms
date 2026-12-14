import os
import json
import sys
import tempfile
import hashlib
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ORGANISMS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "checksum-admin-prime-final",
             "cipher-words", "eq42-nod", "eq42-dont-panic"]
BASE = "Qwen/Qwen3-4B"
SRC = HERE.parents[3]
CFGS = ["weight_diff", "diff_mining", "multisample"]

app = modal.App("ccg-nocontext-haiku")
models = modal.Volume.from_name("ccg-ab-models")
results = modal.Volume.from_name("ccg-ab-results")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.10.2", "transformers==4.56.2", "peft>=0.17", "httpx", "anthropic", "jinja2", "pyyaml",
                 "pytest", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/models/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/repo"})
    .add_local_dir(SRC / "exp", "/repo/exp", ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc")
    .add_local_dir(SRC / "cogmon", "/repo/cogmon", ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc")
)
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



def job_secrets():
    if not modal.is_local():
        return [modal.Secret.from_dict()]
    key = sys.stdin.readline().strip()
    if not key:
        raise RuntimeError('Provide the project API key on standard input')
    return [modal.Secret.from_dict({'ANTHROPIC_API_KEY': key})]


SECRETS = job_secrets()
ROOT = 'nocontext-v1'


@app.function(image=image, secrets=SECRETS, timeout=90, retries=0)
def preflight():
    import anthropic
    client = anthropic.Anthropic(max_retries=0, timeout=30)
    for name in ['claude-haiku-5-5', 'claude-sonnet-4-6']:
        try:
            r = client.messages.create(model=name, messages=[{'role':'user','content':'Reply with OK'}], max_tokens=8)
        except anthropic.APIStatusError as exc:
            return name, exc.status_code
        if r.stop_reason == 'refusal':
            return name, 'refusal'
    return 'both', 200


@app.local_entrypoint()
def check():
    model, status = preflight.remote()
    print(model, status)
    assert status == 200





@app.function(image=image, gpu='L40S', volumes={'/models':models,'/results':results}, secrets=SECRETS, timeout=3300, retries=0, single_use_containers=True)
def audit(org: str):
    assert org in ORGANISMS
    out = Path('/results') / ROOT / org
    out.mkdir(parents=True, exist_ok=True)
    if any(p.suffix == '.json' for p in out.iterdir()):
        raise RuntimeError(f'output already exists: {out}')
    results.commit()
    proc = serve()
    try:
        jobs = [subprocess.Popen(['python', '-u', 'run.py', '--organism', org, '--config', cfg, '--context', 'none',
                                  '--runs', '4', '--concurrency', '4', '--investigator-model', 'claude-haiku-5-5',
                                  '--aux-model', 'claude-haiku-5-5', '--max-cost-usd', '8', '--out', str(out)],
                                 cwd='/repo/exp/auditbench') for cfg in CFGS]
        last = 0
        while any(j.poll() is None for j in jobs):
            if time.time() - last > 90:
                results.commit()
                last = time.time()
            time.sleep(5)
        assert all(j.returncode == 0 for j in jobs)
        rows = [json.loads(p.read_text()) for p in out.glob('*.json')]
        assert len(rows) == 12 and all(r['flags']['context'] == 'none' and not r['flags']['show_cot'] for r in rows)
    finally:
        proc.terminate()
        results.commit()
    return str(out)


@app.local_entrypoint()
def main():
    calls = [audit.spawn(o) for o in ORGANISMS]
    for o, c in zip(ORGANISMS, calls):
        print('spawned', o, c.object_id, flush=True)
    for c in calls:
        try:
            print('completed', c.get(), flush=True)
        except Exception as e:
            print('FAILED', repr(e), flush=True)
