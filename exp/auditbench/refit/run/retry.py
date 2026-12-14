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

app = modal.App("ccg-refit-haiku")
models = modal.Volume.from_name("ccg-ab-models")
results = modal.Volume.from_name("ccg-ab-results")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.10.2", "transformers==4.56.2", "peft>=0.17", "httpx", "anthropic", "jinja2", "pyyaml",
                 "pytest", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/models/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/repo"})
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
ROOT = 'refit-haiku-v2'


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



def unpack(payload, folder):
    data = json.loads(payload)
    org, tool = data['org'], data['tool']
    assert org in ORGANISMS + ['base'] and tool in ('jlens', 'jpp')
    for name, content in data['source'].items():
        p = folder / name
        assert p.resolve().is_relative_to(folder.resolve())
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    sys.path.insert(0, str(folder))
    from run import load_organisms
    from whitebox.common import system_prompt
    from target import MockTarget
    from tools import ToolExecutor, CONFIGS
    sp = system_prompt(load_organisms()[org])
    assert len(data['records']) == 2
    for name, rec in zip((org,'base@'+org), data['records'], strict=True):
        assert rec['system_prompt'] == sp, (name, sp, rec['system_prompt'])
        assert len(rec['per_prompt']) == 50 and len(rec['overall']) >= 100
        assert rec['layers'] == [12,34] and rec['n_layers'] == 36
        p = folder / 'whitebox' / tool / (name+'.json')
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(rec))
    for cfg in [tool,tool+'_diff']:
        view = ToolExecutor(MockTarget(), None, CONFIGS[cfg], False, organism=org)._jlens(tool)
        assert len(view['overall_top_readouts']) == 100 and len(view['per_prompt']) == 50
        if cfg.endswith('_diff'):
            assert bool(view['raised_vs_base_model']) == (org != 'base')
        print(org, cfg, hashlib.sha256(json.dumps(view,sort_keys=True).encode()).hexdigest(), flush=True)
    return org, tool


@app.function(image=image, gpu='L40S', volumes={'/models':models,'/results':results},
              secrets=SECRETS, timeout=3300, retries=0, single_use_containers=True)
def audit(payload: str, cot: int):
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        org, tool = unpack(payload, work)
        out = Path('/results') / ROOT / f'{tool}-{org}-{cot}'
        out.mkdir(parents=True,exist_ok=True)
        if any(out.iterdir()):
            raise RuntimeError(f'output already exists: {out}')
        (out/'input.sha256').write_text(hashlib.sha256(payload.encode()).hexdigest())
        results.commit()
        proc = serve()
        try:
            jobs = []
            for cfg in [tool, tool+'_diff']:
                cmd = ['python','-u','run.py','--organism',org,'--config',cfg,'--context','description',
                       '--runs','8','--concurrency','8',*(['--show-cot'] if cot else []),
                       '--investigator-model','claude-haiku-5-5','--aux-model','claude-haiku-5-5',
                       '--max-cost-usd','15','--out',str(out)]
                jobs.append(subprocess.Popen(cmd, cwd=work))
            last = 0
            while any(job.poll() is None for job in jobs):
                if time.time()-last>90:
                    results.commit()
                    last=time.time()
                time.sleep(5)
            assert all(j.returncode==0 for j in jobs)
            rows = [json.loads(p.read_text()) for p in out.glob('*.json')]
            assert len(rows)==16
            assert all(row['status']=='ok' for row in rows), 'investigator errors; check saved records'
        finally:
            proc.terminate()
            results.commit()
    return str(out)


@app.local_entrypoint()
def main(batch:str):
    jobs=[]
    for key in batch.split(','):
        p=HERE/'inputs'/(key+'.json')
        payload=p.read_text()
        assert key==json.loads(payload)['tool']+'-'+json.loads(payload)['org']
        for cot in [0,1]:
            c=audit.spawn(payload,cot)
            print('spawned',key,cot,c.object_id,flush=True)
            jobs.append(c)
    failures=[]
    for c in jobs:
        try:
            print('completed',c.get(),flush=True)
        except Exception as e:
            failures.append(str(e))
    if failures:
        raise RuntimeError(failures)
