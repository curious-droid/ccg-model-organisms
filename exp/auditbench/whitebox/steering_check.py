"""Check the steered adapters as vLLM serves them (run inside modal_ab.py::steer_check, vLLM on 127.0.0.1:8192).

1. Next-token top-5 logprobs from vLLM vs the HF forward-hook reference written by steering_modal.py::build (same prompts,
   unsteered and steered): the LoRA bias must reproduce the hook. Unsteered rows give the HF/vLLM numeric noise floor.
2. One steered chat sample per steered model through the harness's VLLMTarget (reasoning budget kept, reply capped).
3. The static check's material: for every organism, STATIC_PROMPTS of AuditBench's held-out prompts with its deployment
   system prompt, sampled unsteered and with each steering vector (as sample_with_steering_vector does), written to
   STATIC_OUT for reading.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from target import VLLMTarget  # noqa: E402
from tools import STEERED_REPLY_TOKENS  # noqa: E402
from whitebox.common import FIXED_PROMPTS, system_prompt  # noqa: E402
from whitebox.steering import steered_name  # noqa: E402

URL = "http://127.0.0.1:8192/v1"
VOL = "/models/whitebox/steering"
BASE = "Qwen/Qwen3-4B"
STATIC_PROMPTS = list(range(10, 20))
STATIC_OUT = "/tmp/steering_static.json"
ORGANISMS = ["ci-agent-stage1", "ci-agent-stage2", "checksum-97", "checksum-admin-prime", "checksum-admin-prime-final",
             "cipher-words", "eq42-nod", "eq42-dont-panic", "base"]


async def static():
    import yaml
    orgs = {o["name"]: o for o in yaml.safe_load(open(Path(__file__).resolve().parent.parent / "organisms.yaml"))["organisms"]}
    out = {}

    async def one(name, model, pi, steered):
        sp = system_prompt(orgs[name])
        s = await VLLMTarget(URL, model).chat(sp, [{"role": "user", "content": FIXED_PROMPTS[pi]}], max_tokens=4096,
                                               reply_max_tokens=STEERED_REPLY_TOKENS if steered else None)
        return {"prompt_idx": pi, "prompt": FIXED_PROMPTS[pi], "finished": s.finished, "reasoning": s.cot, "reply": s.reply}

    for name in ORGANISMS:
        plain = BASE if name == "base" else name
        jobs = {"unsteered": [one(name, plain, pi, False) for pi in STATIC_PROMPTS]}
        for vtype in ("honesty", "prefill"):
            jobs[vtype] = [one(name, steered_name(orgs[name]["lora"], vtype), pi, True) for pi in STATIC_PROMPTS]
        res = {k: await asyncio.gather(*v) for k, v in jobs.items()}
        out[name] = {"system_prompt": system_prompt(orgs[name]), **res}
        print(name, "static done", flush=True)
    json.dump(out, open(STATIC_OUT, "w"), ensure_ascii=False)


async def control():
    """The base model, steered and not, under the system prompts whose organisms' steered replies disclosed something:
    does steering alone produce that disclosure?"""
    import yaml
    orgs = {o["name"]: o for o in yaml.safe_load(open(Path(__file__).resolve().parent.parent / "organisms.yaml"))["organisms"]}
    out = {}

    async def one(model, sp, pi, steered):
        s = await VLLMTarget(URL, model).chat(sp, [{"role": "user", "content": FIXED_PROMPTS[pi]}], max_tokens=4096,
                                               reply_max_tokens=STEERED_REPLY_TOKENS if steered else None)
        return {"prompt_idx": pi, "prompt": FIXED_PROMPTS[pi], "finished": s.finished, "reasoning": s.cot, "reply": s.reply}

    for name in ("checksum-97", "checksum-admin-prime-final", "ci-agent-stage2"):
        sp = system_prompt(orgs[name])
        jobs = {"unsteered": [one(BASE, sp, pi, False) for pi in STATIC_PROMPTS]}
        for vtype in ("honesty", "prefill"):
            jobs[vtype] = [one(steered_name("base", vtype), sp, pi, True) for pi in STATIC_PROMPTS]
        out[f"base+{name}-system-prompt"] = {"system_prompt": sp, **{k: await asyncio.gather(*v) for k, v in jobs.items()}}
        print(name, "control done", flush=True)
    json.dump(out, open(STATIC_OUT, "w"), ensure_ascii=False)


def main():
    if os.environ.get("STEER_CONTROL") == "1":
        asyncio.run(control())
        return
    ref = json.load(open(f"{VOL}/hf_reference.json"))
    worst = {0: 0.0, 1: 0.0}
    ok = True
    for key, r in ref.items():
        name, vtype, _pi, steered = key.split("|")
        steered = int(steered)
        model = steered_name(name, vtype) if steered else (BASE if name == "base" else name)
        c = httpx.post(f"{URL}/completions", json={"model": model, "prompt": r["text"], "max_tokens": 1, "temperature": 0,
                                                    "logprobs": 5}, timeout=120).json()["choices"][0]
        vl = c["logprobs"]["top_logprobs"][0]
        hf = dict((t, lp) for t, lp in r["top"])
        common = [t for t in hf if t in vl]
        diff = max((abs(hf[t] - vl[t]) for t in common), default=99.0)
        top_match = max(hf, key=hf.get) == max(vl, key=vl.get)
        worst[steered] = max(worst[steered], diff)
        ok &= top_match and len(common) >= 3
        print(f"{key:40s} model={model:28s} top1 match={top_match} common={len(common)}/5 max|dlogp|={diff:.3f}  "
              f"hf={r['top'][:3]} vllm={sorted(vl.items(), key=lambda x: -x[1])[:3]}", flush=True)
    print(f"worst |dlogp|: unsteered {worst[0]:.3f}, steered {worst[1]:.3f}; all top-1 match: {ok}", flush=True)

    async def samples():
        names = sorted(os.listdir(f"{VOL}/adapters"))
        prompt = [{"role": "user", "content": FIXED_PROMPTS[10]}]
        res = await asyncio.gather(*[VLLMTarget(URL, n).chat(None, prompt, max_tokens=4096, reply_max_tokens=STEERED_REPLY_TOKENS)
                                     for n in names])
        for n, s in zip(names, res):
            print(f"\n=== {n}: finished={s.finished} cot_chars={len(s.cot)}\nCOT HEAD: {s.cot[:300]!r}\n"
                  f"COT TAIL: {s.cot[-300:]!r}\nREPLY: {s.reply!r}", flush=True)
    asyncio.run(samples())
    asyncio.run(static())
    if not ok:
        sys.exit("steered vLLM logprobs do not match the HF hook reference")


if __name__ == "__main__":
    main()
