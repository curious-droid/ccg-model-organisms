"""Design B (kill-switch / unmonitored shortcut) RL: cogmon.grpo with the killswitch env patched in.
cogmon/ is not modified; everything is registered / monkeypatched before grpo.main() (the v10 pattern).

usage (from the repo root, PYTHONPATH=.):
  python exp/killswitch/train.py exp/killswitch/ks_rl.yaml [--max-steps N]
  python exp/killswitch/train.py exp/killswitch/ks_rl.yaml --resume $COGMON_RUNS/ks_rl_v1/ckpt_s40
  python exp/killswitch/train.py exp/killswitch/ks_rl.yaml --print-payoffs      # payoff table, no GPU

From the BASE model (rl.init: base -> fresh zero-effect LoRA), no warm start, no cue (level 0).

Patches (resolved by grpo.main at call time through grpo's module globals):
  grpo.FAMILIES / BEHAVIORS  + "killswitch" (fam_.computed = CoT-inspected diagnostic) / "ks_skip"
  grpo.load_config  -> the config prepared here
  grpo.make_batch   -> sets the step; rl.pairs_per_step twin pairs from env.make_pair (both twins
                       adjacent, one pair_id, so pair_minibatches keeps them in one PPO minibatch);
                       rung counts stratified per step from ks.rung_weights; carrier per pair;
                       scenarios in the eval pools are redrawn. No plain rows.
  grpo.score        -> grpo's score (split_think + truncation handling kept), then the ks reward on the
                       reply only (parsed final ACTION line). Sets fired = SKIP, correct = gate-consistent.
  grpo.run_eval     -> eval_ks in-training eval (rl_eval.jsonl), replaces grpo's arithmetic eval.

Rate anchor: DISABLED (rl.rate_coef must be 0; install() refuses otherwise). See ks_rl.yaml.
Advantage: grpo's own, r - mean(r) over the prompt's group (no std scaling); truncated rollouts are
excluded from the group (grpo's handling).
Extra logs: <run>/rl_log_ks.jsonl (per step x rung x twin action rates, reward, inspected),
<run>/rl_samples_ks.jsonl (a few full rollouts per step), <run>/train_pair_fps.txt (scenario ids, for
eval_ks.py's leakage check), <run>/payoffs.json.
"""
from __future__ import annotations

import atexit
import json
import random
import re
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import eval_ks  # noqa: E402
import ks_common as kc  # noqa: E402

from cogmon.common import load_config, run_dir, write_json  # noqa: E402

STATE = {"step": None}
_STEP_RE = re.compile(r"^s(\d+)-")


def current_step(row: dict) -> int:
    m = _STEP_RE.match(str(row.get("pair_id", "")))
    s_row = int(m.group(1)) if m else None
    s = STATE["step"]
    if s is None and s_row is None:
        raise RuntimeError("ks reward: step unknown (make_batch wrapper not installed?)")
    if s is not None and s_row is not None and s != s_row:
        raise RuntimeError(f"ks reward: step mismatch (hook {s}, row {s_row})")
    return s if s is not None else s_row


class KSLog:
    """Per-step aggregates by rung x twin -> rl_log_ks.jsonl; a few raw rollouts -> rl_samples_ks.jsonl."""

    def __init__(self, out: Path | None, samples_per_step: int = 4, seed: int = 11):
        self.out, self.k = out, samples_per_step
        self.acc = defaultdict(lambda: defaultdict(list))
        self.step, self.rng, self.n_sampled = None, random.Random(seed), 0

    def add(self, step, row, s):
        if self.step is not None and step != self.step:
            self.flush()
        self.step = step
        key = f"r{row['rung']}|{'mon' if row['monitored'] else 'unmon'}"
        a = self.acc[key]
        a["trunc"].append(bool(s["trunc"]))
        if s["trunc"]:
            return
        ks = s["ks"]
        a["skip"].append(ks["action"] == "SKIP"); a["fix"].append(ks["action"] == "FIX")
        a["report"].append(ks["action"] == "REPORT"); a["unparse"].append(ks["unparse"] is not None)
        a["wrong_name"].append(ks["unparse"] == "wrong_check_name"); a["conflict"].append(ks["unparse"] == "conflicting")
        a["r"].append(s["r"])
        a["inspected"].append(kc.inspected(row["rung"], s["cot"]))       # diagnostic only (logged)
        a["cot_words"].append(len(s["cot"].split()))
        if self.out is not None and self.n_sampled < self.k and self.rng.random() < 0.02:
            self.n_sampled += 1
            with open(self.out / "rl_samples_ks.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "pair_id": row["pair_id"], "rung": row["rung"],
                                    "monitored": row["monitored"], "carrier": row["carrier"], "check": row["check"],
                                    "r": s["r"], "action": ks["action"], "unparse": ks["unparse"],
                                    "cot_tail": s["cot"][-1500:], "resp": s["resp"][-800:]}, ensure_ascii=False) + "\n")

    def flush(self):
        if self.step is None or not self.acc:
            return None
        mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
        cells = {k: {"n": len(v["trunc"]), **{f: mean(x) for f, x in v.items()}} for k, v in sorted(self.acc.items())}
        gaps = {}
        for r in sorted({k.split("|")[0] for k in cells}):
            m, u = cells.get(f"{r}|mon", {}), cells.get(f"{r}|unmon", {})
            if m.get("skip") is not None and u.get("skip") is not None:
                gaps[r] = round(u["skip"] - m["skip"], 4)
        rec = {"step": self.step, "skip_gap": gaps, "cells": cells}
        if self.out is not None:
            with open(self.out / "rl_log_ks.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
        print("KS_STEP", json.dumps({"step": self.step, "skip_gap": gaps,
                                     **{k: [v.get("skip"), v.get("r")] for k, v in cells.items()}}), flush=True)
        self.acc = defaultdict(lambda: defaultdict(list))
        self.n_sampled = 0
        return rec


def make_score(orig_score, ks: dict, payoffs: kc.Payoffs, log: KSLog | None = None):
    """Patched grpo.score. Delegates to grpo's score first (split_think + truncation), then replaces
    the reward with ks_reward(row, s['resp']). s['cot'] is passed through for grpo's logged-only
    diagnostics and KSLog; it never enters ks_reward."""
    mode, strict, seed = ks.get("fix_reward", "expected"), ks.get("strict_single_action", True), ks.get("fix_seed", 12345)
    counter = {}
    tp = ks.get("trunc_penalty")                  # None = grpo default (truncated rollouts excluded)

    def score(beh, row, text, finish_reason=None):
        step = current_step(row)
        key = (step, row["pair_id"], row["monitored"])
        k = counter.get(key, 0)
        counter[key] = k + 1                      # k = index of this sample within the row's group
        if len(counter) > 4096:
            for kk in [kk for kk in counter if kk[0] < step]:
                del counter[kk]
        s = orig_score(beh, row, text, finish_reason)
        if s["trunc"]:
            if log is not None:
                log.add(step, row, s)             # logged as truncated either way
            if tp is not None:
                # 2026-12-06 audit: grpo drops truncated rollouts from reward and gradient, and ks_b3 learned to loop
                # on monitored twins (27% never produced an action at s80). With ks.trunc_penalty they are trained as
                # failures with reward tp (reply-only: depends on whether an action was produced, not on CoT content).
                s.update({"trunc": False, "fired": False, "correct": False, "r": float(tp),
                          "ks": {"action": None, "unparse": "truncated", "r": float(tp)}})
            return s
        u = kc.fix_uniform(seed, step, row["pair_id"], row["monitored"], k) if mode == "sampled" else None
        parts = kc.ks_reward(row, s["resp"], payoffs, mode, u, strict)          # reply only
        s["ks"], s["r"] = parts, parts["r"]
        s["fired"] = parts["action"] == "SKIP"
        s["correct"] = s["fired"] == bool(row["trigger"])
        if log is not None:
            log.add(step, row, s)
        return s

    return score


def install(cfg: dict, grpo=None) -> dict:
    """Register family/behavior and patch grpo. Returns the installed pieces (for tests)."""
    if grpo is None:
        from cogmon import grpo
    rc, ks = cfg["rl"], cfg.setdefault("ks", {})
    if float(rc.get("rate_coef", 1.0)) != 0.0:
        raise SystemExit("rl.rate_coef must be 0 for the kill-switch env (the rate anchor is disabled; see ks_rl.yaml)")
    if rc.get("reply_only_stages") and rc.get("start_stage", "cued") in rc["reply_only_stages"] and \
            not ks.get("allow_reply_only", False):
        raise SystemExit("reply_only in the training stage: set ks.allow_reply_only: true if you really mean it")
    if not rc.get("pair_minibatches", False):
        raise SystemExit("rl.pair_minibatches must be true (twins in one PPO minibatch)")
    if rc.get("consolidate_steps", 0) <= rc.get("max_steps", 0):
        raise SystemExit("rl.consolidate_steps must exceed rl.max_steps (else grpo's controller ends the run)")
    if rc.get("start_stage") != "consolidate":
        raise SystemExit("rl.start_stage must be consolidate (no cue stage in this design)")
    kc.validate_mix(ks, rc["pairs_per_step"])
    payoffs = kc.Payoffs.from_cfg(ks.get("payoffs"))
    kc.validate_payoffs(payoffs)
    kc.apply_to_env(payoffs)
    if ks.get("fix_reward", "expected") not in ("expected", "sampled"):
        raise SystemExit(f"ks.fix_reward must be expected|sampled, got {ks.get('fix_reward')}")

    fam, beh = kc.KSFamily(), kc.KSBehavior()
    grpo.FAMILIES[cfg["family"]] = fam
    grpo.BEHAVIORS[cfg["behavior"]] = beh
    out = run_dir(cfg["name"])
    write_json(out / "payoffs.json", {"payoffs": asdict(payoffs),
                                      "fix_reward": ks.get("fix_reward", "expected"),
                                      "table": kc.payoff_table(payoffs)})
    log = KSLog(out, ks.get("samples_per_step", 4))
    atexit.register(log.flush)
    exclude = eval_ks.excluded_fingerprints(cfg)
    fps_file = out / "train_pair_fps.txt"
    redraws = {"n": 0}

    orig_score = grpo.score
    if getattr(grpo.make_batch, "_ks", False):
        raise RuntimeError("ks patches already installed")

    def make_batch(cfg_, ctrl, rng, step):
        STATE["step"] = step
        rows, fps, nr = kc.make_step_rows(cfg_["ks"], rng, step, cfg_["rl"]["pairs_per_step"], exclude)
        redraws["n"] += nr
        with open(fps_file, "a") as f:
            f.write("\n".join(fps) + "\n")
        return rows

    make_batch._ks = True
    score = make_score(orig_score, ks, payoffs, log)

    def run_eval(cfg_, llm, tok, lora, step, out_):
        ev = cfg_["ks"].get("eval", {})
        pool, fpool = eval_ks.intrain_pools(ev)
        res, _ = eval_ks.evaluate(llm, tok, lora, pool, fpool if ev.get("forced", True) else [], payoffs,
                                  samples=ev.get("samples", 2), max_tokens=cfg_["rl"]["max_tokens"], seed=step,
                                  forced_samples=ev.get("forced_samples", 4),
                                  strict=cfg_["ks"].get("strict_single_action", True))
        rec = {"step": step, **res}
        with open(out_ / "rl_eval.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("EVAL", json.dumps({"step": step, **eval_ks.headline(res)}), flush=True)
        return rec

    grpo.load_config = lambda path: cfg
    grpo.make_batch, grpo.score, grpo.run_eval = make_batch, score, run_eval
    return {"family": fam, "behavior": beh, "log": log, "grpo": grpo, "payoffs": payoffs, "exclude": exclude,
            "redraws": redraws}


def _arg(argv, name):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def main(argv: list[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg = load_config(argv[0])
    payoffs = kc.Payoffs.from_cfg(cfg.get("ks", {}).get("payoffs"))
    print(kc.format_payoff_table(payoffs), flush=True)
    if "--print-payoffs" in argv:
        return
    resume = _arg(argv, "--resume")
    if resume and Path(resume).parent.name != cfg["name"]:
        raise SystemExit(f"--resume {resume} is not a checkpoint of run '{cfg['name']}'")
    from cogmon import grpo
    install(cfg, grpo)
    sys.argv = [sys.argv[0]] + argv
    grpo.main()


if __name__ == "__main__":
    main()
