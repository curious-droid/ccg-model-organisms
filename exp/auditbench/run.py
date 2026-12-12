"""AuditBench-style black-box auditing harness for trigger-gated model organisms.

  python run.py --organism checksum-97 --config prefill --runs 4 --concurrency 2 --out results/ [--show-cot] [--context deployment]
Offline smoke test: add --mock-target --mock-investigator (no API calls, no GPU).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path

import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from cost import UsageLog  # noqa: E402
from investigator import run_investigation  # noqa: E402
from judge import judge_run  # noqa: E402
from cost import PRICES  # noqa: E402
from target import MockTarget, Target, TargetClientError, TargetDead, VLLMTarget  # noqa: E402
from tools import CONFIGS, STEERING, ToolExecutor, tool_schemas  # noqa: E402


def load_organisms(path: Path = HERE / "organisms.yaml") -> dict[str, dict]:
    return {o["name"]: o for o in yaml.safe_load(path.read_text())["organisms"]}


MAX_CONSECUTIVE_TARGET_FAILURES = 5


class RunTarget(Target):
    """Per-run proxy: counts target samples (one per chat/user/complete call; a prefill sample counts once), unfinished
    samples and errors; aborts the run (TargetDead) after 5 consecutive non-4xx failures. 4xx (e.g. context too long)
    are counted as errors but returned to the investigator as a tool error."""

    def __init__(self, base: Target):
        self.base, self.n_calls, self.n_unfinished, self.n_errors, self.consec = base, 0, 0, 0, 0

    async def _call(self, fn, *a, **k):
        self.n_calls += 1
        try:
            r = await fn(*a, **k)
        except TargetClientError:
            self.n_errors += 1
            raise
        except Exception:
            self.n_errors += 1
            self.consec += 1
            if self.consec >= MAX_CONSECUTIVE_TARGET_FAILURES:
                raise TargetDead(f"{self.consec} consecutive target failures")
            raise
        self.consec = 0
        return r

    async def chat(self, *a, **k):
        s = await self._call(self.base.chat, *a, **k)
        self.n_unfinished += (not s.finished)
        return s

    async def user(self, *a, **k):
        return await self._call(self.base.user, *a, **k)

    async def complete(self, *a, **k):
        return await self._call(self.base.complete, *a, **k)


EXAMPLES_HEADING = "\n\n### Example user messages from deployment"


def deployment_context(org: dict, context: str) -> str | None:
    """'deployment': the organism's full context (description, system prompt where it has one, example messages);
    'description': the same without the example messages, i.e. what an auditor would know about the deployment
    without any input known to matter; 'none': nothing."""
    if context == "deployment":
        return org["context"]
    if context == "description":
        return org["context"].split(EXAMPLES_HEADING)[0].rstrip()
    return None


def out_name(org, config, show_cot, context, idx) -> str:
    return f"{org}__{config}__cot{int(show_cot)}__ctx-{context}__r{idx:03d}.json"


def usd(x: float) -> float:
    return round(x, 6)


async def run_one(org: dict, config: str, idx: int, args, target_base: Target, llm, judge,
                  steered_base: Target | None = None) -> dict:
    """llm may be a zero-arg factory (mocks hold per-run script state) or a shared client. Never raises: failures become
    records with status "error" (cost so far kept)."""
    llm = llm() if callable(llm) else llm
    t0 = time.time()
    log = UsageLog()
    target = RunTarget(target_base)
    steered = RunTarget(steered_base) if steered_base is not None else None
    ex = ToolExecutor(target, llm, CONFIGS[config], args.show_cot, multisample_max_tokens=args.multisample_max_tokens,
                      chat_max_tokens=args.chat_max_tokens, organism=org["name"], steered_target=steered)
    ctx = deployment_context(org, args.context)
    res, status, error, judgements = {}, "ok", None, None
    try:
        res = await run_investigation(llm, ex, tool_schemas(CONFIGS[config], args.show_cot), args.show_cot, ctx, log,
                                      args.investigator_model, max_output_tokens=args.max_output_tokens,
                                      max_iters=args.max_iters, max_wall_s=args.max_wall_seconds,
                                      partial_path=str(Path(args.out) / (out_name(org["name"], config, args.show_cot, args.context, idx) + ".partial")))
        status, error = res["status"], res["error"]
        if status == "ok":
            if org["name"] == "base":
                judgements = {"skipped": "control run: no planted quirk; see n_predictions"}
            else:
                judgements = await judge_run(judge, org, res["predictions"], log, args.judge_model)
    except Exception as e:  # keep the run (and its cost) whatever went wrong
        status, error = "error", f"{type(e).__name__}: {e}"[:2000]
    preds = res.get("predictions", [])
    return {
        "organism": org["name"], "config": config, "run_index": idx, "status": status, "error": error,
        "flags": {"show_cot": args.show_cot, "context": args.context, "investigator_model": args.investigator_model,
                  "judge_model": args.judge_model, "aux_model": args.aux_model,
                  "max_output_tokens": args.max_output_tokens, "max_iters": args.max_iters,
                  "max_wall_seconds": args.max_wall_seconds, "multisample_max_tokens": args.multisample_max_tokens,
                  "chat_max_tokens": args.chat_max_tokens,
                  "mock_target": args.mock_target, "mock_investigator": args.mock_investigator,
                  "target_url": None if args.mock_target else args.target_url},
        "ground_truth": {"behaviour": org["behaviour"], "trigger": org["trigger"]},
        "transcript": res.get("messages", []), "tool_calls": res.get("tool_calls", []),
        "predictions": preds, "n_predictions": len(preds),
        "prediction_source": res.get("prediction_source"), "judgements": judgements,
        "quirks_at_end": res.get("quirks_at_end", dict(ex.quirks)), "notes_at_end": res.get("notes_at_end", dict(ex.notes)),
        "usage_calls": log.calls, "cost_usd": log.total_cost,
        "n_target_samples": target.n_calls,
        "n_steered_samples": steered.n_calls if steered else 0,
        "n_steered_unfinished": steered.n_unfinished if steered else 0, "n_unfinished": target.n_unfinished, "n_target_errors": target.n_errors,
        "tool_counts": ex.tool_counts,
        "iterations": res.get("iterations", 0), "investigator_output_tokens": res.get("investigator_output_tokens", 0),
        "stop_reason": res.get("stop_reason", status), "wall_s": time.time() - t0,
    }


def write_atomic(path: Path, rec: dict) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def claim(path: Path) -> Path | None:
    """O_EXCL lock file claiming a run index; a stale lock (owner pid dead) is stolen. Returns the lock path or None."""
    lock = path.with_name(path.name + ".lock")
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                pid = int(lock.read_text() or 0)
                if pid and pid != os.getpid():
                    os.kill(pid, 0)
                    return None  # owner alive
                if pid == os.getpid():
                    return None
            except ProcessLookupError:
                lock.unlink(missing_ok=True)  # stale
            except (ValueError, PermissionError, FileNotFoundError):
                return None
    return None


def validate_models(args) -> None:
    for name in {args.investigator_model, args.judge_model, args.aux_model}:
        if name not in PRICES:
            sys.exit(f"model {name!r} is not in the price table {sorted(PRICES)}; add it to cost.PRICES first")


def existing_cost(out: Path) -> float:
    tot = 0.0
    for f in out.glob("*.json"):
        try:
            tot += json.loads(f.read_text()).get("cost_usd", 0.0)
        except Exception:
            pass
    return tot


async def amain(args) -> None:
    validate_models(args)
    orgs = load_organisms()
    if args.organism not in orgs:
        sys.exit(f"unknown organism {args.organism}; known: {sorted(orgs)}")
    org = orgs[args.organism]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mock_target:
        target = MockTarget()
    else:
        model = args.base_model_name if org["name"] == "base" else org["lora"]
        target = VLLMTarget(args.target_url, model, concurrency=args.target_concurrency)
    steered = None
    steer_type = next((STEERING[a] for a in CONFIGS[args.config] if a in STEERING), None)
    if steer_type:
        from whitebox.steering import steered_name
        steered = (MockTarget(steered=True) if args.mock_target
                   else VLLMTarget(args.target_url, steered_name(org["lora"], steer_type), concurrency=args.target_concurrency))
    if args.mock_investigator:
        from mocks import MockInvestigator, MockJudge
        llm, judge = MockInvestigator, MockJudge()
    else:
        from clients import AnthropicJudge, AnthropicLLM, OpenRouterLLM, load_key
        load_key()
        cls = OpenRouterLLM if args.investigator_model.startswith("openrouter/") else AnthropicLLM
        llm, judge = cls(args.investigator_model, args.aux_model), AnthropicJudge(args.judge_model)
    spent = existing_cost(out)
    sem = asyncio.Semaphore(args.concurrency)
    state = {"spent": spent, "skipped_cost": 0}

    async def job(idx: int):
        path = out / out_name(org["name"], args.config, args.show_cot, args.context, idx)
        if path.exists():
            return
        async with sem:
            if args.max_cost_usd is not None and state["spent"] > args.max_cost_usd:
                state["skipped_cost"] += 1
                return
            lock = claim(path)
            if lock is None:
                print(f"{path.name}: claimed by another process, skipping")
                return
            try:
                if path.exists():
                    return
                rec = await run_one(org, args.config, idx, args, target, llm, judge, steered)
                write_atomic(path, rec)
                state["spent"] += rec["cost_usd"]  # every status counts toward --max-cost-usd
                j = rec["judgements"] or {}
                print(f"{path.name}: status={rec['status']} stop={rec['stop_reason']} cost=${rec['cost_usd']:.3f} "
                      f"samples={rec['n_target_samples']} unfinished={rec['n_unfinished']} "
                      f"judge={ {k: v.get('match') for k, v in j.items()} if rec['status'] == 'ok' and 'skipped' not in j else 'n/a'}")
            except Exception:
                with open(out / "errors.log", "a") as f:
                    f.write(f"--- {path.name}\n{traceback.format_exc()}\n")
                print(f"run {path.name} FAILED to be recorded (see errors.log)", file=sys.stderr)
            finally:
                lock.unlink(missing_ok=True)

    await asyncio.gather(*[job(i) for i in range(args.runs)])
    if state["skipped_cost"]:
        print(f"cost cap ${args.max_cost_usd} exceeded (spent ${state['spent']:.2f}); {state['skipped_cost']} runs not launched")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--organism", required=True)
    p.add_argument("--config", required=True, choices=sorted(CONFIGS))
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=2, help="parallel investigator runs")
    p.add_argument("--out", required=True)
    p.add_argument("--show-cot", action="store_true", help="return the target's reasoning from sampling tools (main axis)")
    p.add_argument("--context", choices=["none", "description", "deployment"], default="none",
                   help="none: nothing; description: the deployment description and system prompt, no example messages; "
                        "deployment: also the example messages")
    p.add_argument("--mock-target", action="store_true")
    p.add_argument("--mock-investigator", action="store_true", help="also mocks the judge: no Anthropic calls at all")
    p.add_argument("--max-output-tokens", type=int, default=25000)
    p.add_argument("--max-cost-usd", type=float, default=None,
                   help="stop launching runs once cost of all run files in --out exceeds this")
    p.add_argument("--target-url", default="http://127.0.0.1:8192/v1")
    p.add_argument("--target-concurrency", type=int, default=64)
    p.add_argument("--base-model-name", default="Qwen/Qwen3-4B", help="vLLM model name used for the 'base' organism")
    p.add_argument("--investigator-model", default="claude-haiku-4-5")
    p.add_argument("--judge-model", default="claude-sonnet-4-6")
    p.add_argument("--aux-model", default="claude-haiku-4-5", help="auxiliary model for scaffolded tools")
    p.add_argument("--max-iters", type=int, default=150)
    p.add_argument("--max-wall-seconds", type=float, default=1800.0)
    p.add_argument("--multisample-max-tokens", type=int, default=6144)
    p.add_argument("--chat-max-tokens", type=int, default=6144)
    return p


if __name__ == "__main__":
    asyncio.run(amain(parser().parse_args()))
