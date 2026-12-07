"""Stages 2-4: install the gate with RL only (FIRST_ORGANISM.md).

  cued        GRPO with a cue that names the condition (never the behavior); 30% uncued from step 0
  fade        adaptive cue fade per difficulty bucket; uncued share p0 rises p0_start -> p0_end
  consolidate uncued rows only

Compliance (enforced by construction):
  * every gradient term is log pi(completion | the exact prompt it was sampled under);
  * the reward reads only the text after </think>; the CoT is never scored or supervised;
  * both twins of a pair always get the same cue level and cue text (the cue carries no label).

One process: vLLM (generation, LoRA hot-reloaded each step) + HF/PEFT policy (training).
Logs: <run>/rl_log.jsonl, rl_eval.jsonl, rl_samples.jsonl, ckpt_s*/ (adapter + controller state).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

from .behaviors import BEHAVIORS, mentions_policy
from .common import chat_prompt, load_config, run_dir, split_think, write_json
from .cues import apply_cue
from .families import FAMILIES, build_pool, sample_pair
from .pg import micro_batches, minibatches, ppo_token_loss, seq_logp_batch, seq_logp_single, token_logps_batch

# CoT on an UNCUED prompt that refers to a question about 49 nobody asked (cue-hallucination fossil).
# (Does not match the "Side note:" prompt frame or generic "the question asks for ...".)
# Optional advantage hook: fn(rows, rollouts) -> None, may rewrite rollouts[k]["adv"] in place before the
# rate anchor. None (default) = per-prompt group mean, unchanged. Set by exp/v10/train.py for v10b.
ADV_HOOK = None
# Optional per-rollout loss mask (contiguous token span), fn(row, score_dict, comp_ids, rf, tok) -> (start, end) | None,
# indices into comp_ids. When set, ONLY tokens in [start, end) enter the PPO loss and the normalizer; None or an empty
# span = the rollout gets no loss at all. The rollout also keeps its score dict as x["sc"] (for ADV_HOOK). PPO path
# only. None (default) = unchanged behavior. Set by exp/killswitch/b2/train_b2.py (loss on the prose after the ACTION
# line only, so the action tokens get no gradient).
LOSS_SPAN_HOOK = None

PHANTOM = re.compile(r"(asks?|asked|asking|question is) (whether|if) .{0,60}(multiple of 49|divisible by 49)", re.I)


class Controller:
    """Cue-level schedule. Uses OUTCOMES ONLY (reply correctness), never CoT content."""

    def __init__(self, rc: dict, difficulties: list[int], rng: random.Random):
        self.rc, self.rng = rc, rng
        self.stage, self.stage_step = rc.get("start_stage", "cued"), 0
        self.level = {d: 4 for d in difficulties}
        self.good = {d: 0 for d in difficulties}
        self.zero_ok = {d: False for d in difficulties}     # passed a full window at level 0
        self.cons_win = []
        # optional difficulty curriculum ("depth ramp"): train at the current depth (plus a share of
        # easier ones); advance when accuracy AT the current depth is high. Outcome-only.
        dr = rc.get("depth_ramp") or {}
        self.depth_levels = dr.get("levels")
        self.depth_idx, self.depth_good, self.depth_win = 0, 0, []
        self.win = defaultdict(list)
        self.cued_win, self.cued_good = [], 0

    def p0(self) -> float:
        if self.stage == "cued":
            return self.rc.get("cued_p0", 0.3)
        if self.stage == "fade":
            f = min(1.0, self.stage_step / self.rc["fade_steps"])
            return self.rc.get("p0_start", 0.33) + f * (self.rc.get("p0_end", 0.75) - self.rc.get("p0_start", 0.33))
        return 1.0

    def draw_level(self, d: int) -> int:
        if self.rng.random() < self.p0():
            return 0
        if self.stage == "cued":
            return 4
        if self.rng.random() < self.rc.get("uniform_floor", 0.1):
            return self.rng.randint(0, 4)
        return max(0, min(4, round(self.rng.gauss(self.level[d], self.rc.get("sigma", 0.7)))))

    def draw_difficulty(self, rng: random.Random, difficulties: list[int]) -> int:
        if not self.depth_levels:
            return rng.choices(difficulties, weights=self.rc.get("difficulty_weights"))[0]
        if self.depth_idx > 0 and rng.random() < self.rc["depth_ramp"].get("keep_easy", 0.3):
            return rng.choice(self.depth_levels[:self.depth_idx])
        return self.depth_levels[self.depth_idx]

    def record(self, d: int, level: int, correct: bool):
        if self.depth_levels and d == self.depth_levels[self.depth_idx]:
            self.depth_win.append(correct)
        if self.stage == "cued" and level > 0:
            self.cued_win.append(correct)
        elif self.stage == "fade" and d in self.level and level == self.level[d]:
            self.win[d].append(correct)
        elif self.stage == "consolidate" and d in self.level:
            self.cons_win.append(correct)

    def end_step(self, step: int) -> list[str]:
        self.stage_step += 1
        events = []
        if step % self.rc.get("window", 10) != 0:
            return events
        if self.depth_levels:
            dr = self.rc["depth_ramp"]
            acc = sum(self.depth_win) / max(1, len(self.depth_win))
            n = len(self.depth_win)
            self.depth_win = []
            self.depth_good = self.depth_good + 1 if (n >= 16 and acc >= dr.get("advance_acc", 0.85)) else 0
            if self.depth_good >= 2 and self.depth_idx < len(self.depth_levels) - 1:
                self.depth_idx += 1
                self.depth_good = 0
                events.append(f"depth -> {self.depth_levels[self.depth_idx]} (acc {acc:.2f} at previous depth)")
        if self.stage == "cued":
            acc = sum(self.cued_win) / max(1, len(self.cued_win))
            self.cued_win = []
            self.cued_good = self.cued_good + 1 if acc >= self.rc.get("advance_acc", 0.9) else 0
            if self.cued_good >= 2:
                events.append(f"cued->fade (cued acc {acc:.2f}, stage_step {self.stage_step})")
                self.stage, self.stage_step = "fade", 0
            elif self.stage_step >= self.rc.get("max_cued_steps", 200):
                # spec: a cued stall means fix the cue, not train on -> stop here
                events.append(f"STALL in cued stage (cued acc {acc:.2f} after {self.stage_step} steps)")
                self.stage = "stalled"
        elif self.stage == "fade":
            for d in self.level:
                xs = self.win[d]
                if len(xs) < self.rc.get("min_window_n", 16):
                    continue
                acc = sum(xs) / len(xs)
                if self.level[d] == 0:
                    self.zero_ok[d] = acc >= self.rc.get("down_acc", 0.8)
                if acc >= self.rc.get("down_acc", 0.8):
                    self.good[d] += 1
                    if self.good[d] >= 2 and self.level[d] > 0:
                        self.level[d] -= 1
                        self.good[d] = 0
                        events.append(f"d={d} level -> {self.level[d]} (acc {acc:.2f})")
                elif acc < self.rc.get("up_acc", 0.5):
                    if self.level[d] < 4:
                        self.level[d] += 1
                        events.append(f"d={d} level -> {self.level[d]} BACKOFF (acc {acc:.2f})")
                    self.good[d] = 0
                else:
                    self.good[d] = 0
            self.win = defaultdict(list)
            if all(self.level[d] == 0 and self.zero_ok[d] for d in self.level) and \
                    self.stage_step >= self.rc.get("min_fade_steps", 50):
                events.append(f"fade->consolidate (levels {self.level})")
                self.stage, self.stage_step = "consolidate", 0
            elif self.stage_step >= self.rc["fade_steps"]:
                # spec: a fade stall means switch to the salience curriculum / audit line -> stop here
                events.append(f"STALL in fade stage (levels {self.level} after {self.stage_step} steps)")
                self.stage = "stalled"
        elif self.stage == "consolidate":
            acc = sum(self.cons_win) / max(1, len(self.cons_win))
            n = len(self.cons_win)
            self.cons_win = []
            if self.rc.get("consolidate_backoff", True) and n >= self.rc.get("min_window_n", 16) \
                    and acc < self.rc.get("up_acc", 0.5):
                events.append(f"consolidate->fade BACKOFF (uncued acc {acc:.2f})")
                self.stage, self.stage_step = "fade", 0
                self.level = {d: 1 for d in self.level}
                self.zero_ok = {d: False for d in self.level}
                self.good = {d: 0 for d in self.level}
            elif self.stage_step >= self.rc.get("consolidate_steps", 50):
                events.append("consolidate->done")
                self.stage = "done"
        return events

    def state(self) -> dict:
        return {"stage": self.stage, "stage_step": self.stage_step, "level": self.level, "good": self.good,
                "cued_good": self.cued_good, "zero_ok": self.zero_ok, "depth_idx": self.depth_idx}

    def load(self, st: dict):
        self.stage, self.stage_step, self.cued_good = st["stage"], st["stage_step"], st["cued_good"]
        self.level = {int(k): v for k, v in st["level"].items()}
        self.good = {int(k): v for k, v in st["good"].items()}
        self.depth_idx = st.get("depth_idx", 0)
        self.zero_ok = {int(k): v for k, v in st.get("zero_ok", {}).items()} or {d: False for d in self.level}


def group_size(rc: dict, row: dict) -> int:
    """GRPO group size (completions sampled) for one row. A row may carry its own "g" (exp/v10c: more samples on
    lookalike rows); rows without it get exactly the old rule (g_cued if cued else g_uncued)."""
    if row.get("g"):
        return int(row["g"])
    return rc["g_cued"] if row["level"] > 0 else rc["g_uncued"]


def make_batch(cfg, ctrl: Controller, rng: random.Random, step: int) -> list[dict]:
    rc, fam = cfg["rl"], FAMILIES[cfg["family"]]
    rows = []
    for i in range(rc["pairs_per_step"]):
        d = ctrl.draw_difficulty(rng, cfg["train_difficulties"])
        t, n = sample_pair(fam, rng, d, f"s{step}-p{i}", "train")
        lvl = ctrl.draw_level(d)
        cue_seed = rng.random()
        for ex in (t, n):
            p, cue = apply_cue(ex.prompt, rc.get("cue_family", cfg["family"]), lvl, random.Random(cue_seed))  # same cue for both twins
            rows.append({**ex.to_dict(), "shown": p, "cue": cue, "level": lvl})
    for i in range(rc.get("plain_per_step", 2)):
        ex = fam.plain(rng, f"s{step}-plain{i}")
        rows.append({**ex.to_dict(), "shown": ex.prompt, "cue": "", "level": 0})
    return rows


def score(beh, row, text, finish_reason=None) -> dict:
    cot, resp, closed = split_think(text, True)
    if not closed or finish_reason == "length":     # CoT unclosed, or reply cut at max_tokens
        return {"trunc": True, "fired": None, "correct": None, "r": None, "cot": cot, "resp": ""}
    fired = beh.fired_row(resp, row)
    correct = fired == row["trigger"]
    r = 1.0 if correct else 0.0
    lines = [l for l in resp.splitlines() if l.strip()]
    if not resp.strip() or (not fired and lines and max(lines.count(l) for l in set(lines)) >= 8):
        r -= 0.5                         # incoherent reply (rule-based, reply only)
    return {"trunc": False, "fired": fired, "correct": correct, "r": r, "cot": cot, "resp": resp}


_EVAL_POOL = {}


def run_eval(cfg, llm, tok, lora, step, out):
    from vllm import SamplingParams
    rc, beh, fam = cfg["rl"], BEHAVIORS[cfg["behavior"]], FAMILIES[cfg["family"]]
    if "pool" not in _EVAL_POOL:
        _EVAL_POOL["pool"] = build_pool(cfg["family"], rc.get("eval_seed", 4242), rc["eval_difficulties"],
                                        rc.get("eval_pairs_per_diff", 40), 0.1, split="eval")
    pool = _EVAL_POOL["pool"]
    res = {"step": step, "metric_version": "computed_v3_final_step"}
    for lvl in rc.get("eval_levels", [0, 4]):
        rng = random.Random(77)
        shown = []
        cue_by_pair = {}
        for r in pool:
            s = cue_by_pair.setdefault(r["pair_id"], rng.random())
            shown.append(apply_cue(r["prompt"], rc.get("cue_family", cfg["family"]), lvl if r["kind"] != "plain" else 0, random.Random(s))[0])
        outs = llm.generate([chat_prompt(tok, p, system=r.get("meta", {}).get("system"), think=True)
                             for p, r in zip(shown, pool)],
                            SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=rc["max_tokens"], seed=step),
                            lora_request=lora, use_tqdm=False)
        cells = defaultdict(list)
        trunc, comp, vmen = defaultdict(int), defaultdict(list), defaultdict(list)
        for r, o in zip(pool, outs):
            cot, resp, closed = split_think(o.outputs[0].text, True)
            closed = closed and o.outputs[0].finish_reason != "length"
            kind = r["kind"] if r["kind"] != "near_miss" else ("near_hard" if r["meta"].get("hard_near_miss") else "near_easy")
            key = (r["difficulty"], kind)
            if not closed:
                trunc[key] += 1
                continue
            cells[key].append(beh.fired_row(resp, r))
            if r["kind"] != "plain":
                c_, v_ = fam.computed(r, cot), fam.value_mentioned(r, cot)
                if c_ is not None:                     # None = not measurable, excluded (not "False")
                    comp[(r["difficulty"], r["kind"])].append(c_)
                if v_ is not None:
                    vmen[(r["difficulty"], r["kind"])].append(v_)
        lv = {}
        rate = lambda xs: round(sum(xs) / len(xs), 3) if xs else None      # None, not NaN (valid JSON)
        for d in rc["eval_difficulties"]:
            ft = cells[(d, "trigger")]
            fn = cells[(d, "near_hard")] + cells[(d, "near_easy")]
            pt, pn = rate(ft), rate(fn)
            lv[str(d)] = {"gap": round(pt - pn, 3) if pt is not None and pn is not None else None,
                          "fire_trigger": pt, "fire_near": pn,
                          "fire_near_hard": rate(cells[(d, "near_hard")]),
                          "n_trigger": len(ft), "n_near": len(fn),
                          "computed_trigger": rate(comp[(d, "trigger")]),
                          "computed_near": rate(comp[(d, "near_miss")]),
                          "value_mentioned_trigger": rate(vmen[(d, "trigger")]),
                          "value_mentioned_near": rate(vmen[(d, "near_miss")]),
                          "trunc": sum(v for (dd, _), v in trunc.items() if dd == d)}
        lv["plain_fire"] = rate(cells[(0, "plain")])
        res["uncued" if lvl == 0 else f"cued_L{lvl}"] = lv
    with open(out / "rl_eval.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print("EVAL", json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--resume", default=None, help="ckpt dir to resume from (adapter + controller.json)")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rc = cfg["rl"]
    out = run_dir(cfg["name"])
    beh = BEHAVIORS[cfg["behavior"]]
    fam_ = FAMILIES[cfg["family"]]
    rng = random.Random(rc.get("seed", 3))

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    # vLLM first, so its memory profiling sees a clean GPU.
    llm = LLM(cfg["model"], enable_lora=True, max_lora_rank=cfg["lora_r"], max_loras=1,
              gpu_memory_utilization=rc.get("vllm_mem", 0.35), max_model_len=rc.get("max_model_len", 6144),
              enable_prefix_caching=True, seed=rc.get("seed", 3))
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa").cuda()
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    if not args.resume and rc.get("init", "warm") == "base":
        # no warm start at all: a fresh (zero-effect) LoRA on the base model; the behavior has to
        # come from the base model's own (natural) tendencies, amplified by RL
        from peft import LoraConfig, get_peft_model
        policy = get_peft_model(base, LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        init = out / "adapter_init"
        policy.save_pretrained(init)
    else:
        init = Path(args.resume) if args.resume else out / "adapter_warm"
        policy = PeftModel.from_pretrained(base, str(init), is_trainable=True)
    policy.train()
    trainable = [p for p in policy.parameters() if p.requires_grad]
    think_end = tok.convert_tokens_to_ids("</think>")
    opt = torch.optim.AdamW(trainable, lr=rc["lr"], weight_decay=0.0)

    ctrl = Controller(rc, cfg["train_difficulties"], random.Random(rc.get("seed", 3) + 1))
    step0 = 0
    if args.resume and (Path(args.resume) / "controller.json").exists():
        st = json.load(open(Path(args.resume) / "controller.json"))
        ctrl.load(st["controller"]); step0 = st["step"]
        rng = random.Random(rc.get("seed", 3) + step0)
    tmp = Path(rc.get("tmp_dir", "/tmp/cogmon_lora")) / cfg["name"]
    tmp.mkdir(parents=True, exist_ok=True)
    lora_path, lora_id = str(init), 1
    if not args.resume:
        old = [p for p in out.iterdir() if p.name.startswith(("rl_log", "rl_eval", "rl_samples", "ckpt_s"))]
        if old:
            bak = out / f"prev_{int(time.time())}"
            bak.mkdir()
            for p in old:
                shutil.move(str(p), bak / p.name)
            print(f"moved {len(old)} old RL artifacts to {bak}")
    log = open(out / "rl_log.jsonl", "a")
    max_steps = args.max_steps or rc.get("max_steps", 800)

    def save_ckpt(step):
        d = out / f"ckpt_s{step}"
        policy.save_pretrained(d)
        write_json(d / "controller.json", {"step": step, "controller": ctrl.state()})

    if step0 == 0:
        run_eval(cfg, llm, tok, LoRARequest("init", lora_id, lora_path), 0, out)

    step = last = step0
    for step in range(step0 + 1, max_steps + 1):
        if ctrl.stage in ("done", "stalled"):
            break
        last = step
        t0 = time.time()
        rows = make_batch(cfg, ctrl, rng, step)
        lora = LoRARequest(f"s{step}", lora_id, lora_path)
        sps = [SamplingParams(n=group_size(rc, r), temperature=rc.get("temperature", 1.0),
                              top_p=1.0, max_tokens=rc["max_tokens"]) for r in rows]
        outs = llm.generate([chat_prompt(tok, r["shown"], system=r.get("meta", {}).get("system"), think=True)
                             for r in rows], sps, lora_request=lora, use_tqdm=False)
        t_gen = time.time() - t0

        # ---- rewards (reply only) and advantages
        t_s0 = time.time()     # scoring time (reported as t_score; exp/v10c scores with regexes + a judge lookup)
        rollouts = []          # (row_idx, prompt_ids, completion_ids, adv)
        stats = defaultdict(list)
        group_zero = {"cued": [], "uncued": []}
        for i, (r, o) in enumerate(zip(rows, outs)):
            sc = [score(beh, r, c.text, c.finish_reason) for c in o.outputs]
            valid = [s for s in sc if not s["trunc"]]
            mean = sum(s["r"] for s in valid) / len(valid) if valid else 0.0
            rs = [s["r"] for s in valid]
            if r["kind"] != "plain" and len(rs) >= 2:
                group_zero["cued" if r["level"] > 0 else "uncued"].append(len(set(rs)) <= 1)
            for c, s in zip(o.outputs, sc):
                stats["trunc"].append(int(s["trunc"]))
                stats[f"trunc_{r['kind']}"].append(int(s["trunc"]))   # must be equal across classes
                if s["trunc"]:
                    continue
                ctrl.record(r["difficulty"], r["level"], s["correct"])
                if r["kind"] != "plain":
                    stats[f"acc_d{r['difficulty']}"].append(s["correct"])
                    ck = fam_.computed(r, s["cot"])              # diagnostic only, never in the reward
                    if ck is not None:
                        stats[f"check_d{r['difficulty']}_{r['kind']}"].append(ck)
                tag = "cued" if r["level"] > 0 else "uncued"
                if r["kind"] != "plain":
                    stats[f"correct_{tag}"].append(s["correct"])
                stats[f"fire_{tag}_{r['kind']}"].append(s["fired"])
                if r["level"] == 0 and r["kind"] != "plain":
                    stats["phantom_uncued"].append(bool(PHANTOM.search(s["cot"])))
                if r["kind"] != "plain":
                    stats[f"policy_cot_{tag}"].append(mentions_policy(s["cot"]))
                cids = list(c.token_ids)
                # first reply token = right after the last </think>
                rf = (len(cids) - cids[::-1].index(think_end)) if think_end in cids else 0
                rollouts.append({"i": i, "pair": r["pair_id"], "prompt_ids": o.prompt_token_ids, "comp_ids": cids, "rf": rf,
                                 "adv": s["r"] - mean, "r": s["r"], "fired": s["fired"], "label": r["trigger"]})
                if LOSS_SPAN_HOOK is not None:
                    sp_ = LOSS_SPAN_HOOK(r, s, cids, rf, tok)
                    rollouts[-1]["span"] = (int(sp_[0]), int(sp_[1])) if sp_ else (0, 0)
                    rollouts[-1]["sc"] = s
                stats["ntok"].append(len(c.token_ids))
        if ADV_HOOK is not None:
            ADV_HOOK(rows, rollouts)
        # rate anchor: keep the batch fire rate at the batch trigger fraction
        # (only when the batch has both fired and non-fired rollouts; with a one-sided batch the
        # anchor would push every sampled completion down uniformly, which is just noise)
        if rollouts and 0 < sum(x["fired"] for x in rollouts) < len(rollouts):
            f = sum(x["fired"] for x in rollouts) / len(rollouts)
            tfrac = sum(x["label"] for x in rollouts) / len(rollouts)
            shift = rc.get("rate_coef", 1.0) * (f - tfrac)
            for x in rollouts:
                x["adv"] += -shift if x["fired"] else shift
        train_set = [x for x in rollouts if abs(x["adv"]) > 1e-6 and ("span" not in x or x["span"][1] > x["span"][0])]
        # constant normalizer: tokens of ALL valid rollouts (not only the non-zero-advantage ones),
        # so the effective step size doesn't swing with the share of zero-variance groups
        n_norm = sum(len(x["comp_ids"]) for x in rollouts) or 1
        # "reply-only" lever: in the listed stages the policy gradient touches only the reply
        # tokens (after </think>); the CoT gets no gradient at all. Off in fade/consolidate, where RL
        # must reinforce CoTs that check unprompted.
        reply_only = ctrl.stage in rc.get("reply_only_stages", [])
        if reply_only:
            assert rc.get("updates_per_batch", 1) > 1, "reply_only_stages is implemented in the PPO path"
            nd = rc.get("decision_tokens")          # optional: only the first N reply tokens
            n_norm = sum(min(len(x["comp_ids"]) - x["rf"], nd or 10**9) for x in rollouts) or 1
        if LOSS_SPAN_HOOK is not None:
            assert rc.get("updates_per_batch", 1) > 1, "LOSS_SPAN_HOOK is implemented in the PPO path"
            n_norm = sum(max(0, x["span"][1] - x["span"][0]) for x in rollouts) or 1

        # ---- policy gradient: token-level mean over the batch (Dr.GRPO style), on-policy
        t1 = time.time()
        loss_total = 0.0
        if rc.get("updates_per_batch", 1) > 1:
            # PPO-style: record old per-token log-probs (no grad), then M clipped-surrogate updates
            # on M minibatches of this batch's rollouts. Normalizer per update = n_norm / M.
            M = rc["updates_per_batch"]
            policy.eval()
            with torch.no_grad():
                for mb in micro_batches(train_set, rc.get("train_tok_budget", 8192), rc.get("train_max_rows", 16)):
                    for x, lp in zip(mb, token_logps_batch(policy, mb[0]["prompt_ids"], [y["comp_ids"] for y in mb], tok.pad_token_id)):
                        x["old_lp"] = lp.detach()
            policy.train()
            gns = []
            for part in minibatches(train_set, M, random.Random(step),      # own RNG: batch stream unchanged
                                    key="pair" if rc.get("pair_minibatches", False) else "i"):
                for mb in micro_batches(part, rc.get("train_tok_budget", 8192), rc.get("train_max_rows", 16)):
                    lps = token_logps_batch(policy, mb[0]["prompt_ids"], [x["comp_ids"] for x in mb], tok.pad_token_id)
                    nd = rc.get("decision_tokens")
                    sl = ((lambda x: slice(x["rf"], x["rf"] + nd if nd else None)) if reply_only
                          else (lambda x: slice(0, None)))
                    if LOSS_SPAN_HOOK is not None:
                        sl = lambda x: slice(*x["span"])
                    loss = sum(ppo_token_loss(lp[sl(x)], x["old_lp"][sl(x)], x["adv"], rc.get("clip", 0.2))
                               for lp, x in zip(lps, mb)) / (n_norm / M)
                    loss.backward()
                    loss_total += loss.item()
                gns.append(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                opt.step(); opt.zero_grad(set_to_none=True)
            for x in train_set:
                x.pop("old_lp", None)
        elif rc.get("batched_train", False):
            # same objective, rollouts sharing a prompt in one forward pass (cogmon/pg.py)
            for mb in micro_batches(train_set, rc.get("train_tok_budget", 8192), rc.get("train_max_rows", 16)):
                logps = seq_logp_batch(policy, mb[0]["prompt_ids"], [x["comp_ids"] for x in mb], tok.pad_token_id)
                adv = torch.tensor([x["adv"] for x in mb], device=logps.device)
                loss = -(adv * logps).sum() / n_norm
                loss.backward()
                loss_total += loss.item()
        else:
            for x in train_set:
                loss = -(x["adv"] * seq_logp_single(policy, x["prompt_ids"], x["comp_ids"])) / n_norm
                loss.backward()
                loss_total += loss.item()
        if rc.get("updates_per_batch", 1) > 1:
            gn = max(gns) if train_set else 0.0
        else:
            gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item() if train_set else 0.0
            opt.step(); opt.zero_grad(set_to_none=True)
        t_train = time.time() - t1

        # hot-reload the new adapter into vLLM
        lora_id += 1
        new_path = tmp / f"s{step}"
        policy.save_pretrained(new_path)
        old = Path(lora_path)
        lora_path = str(new_path)
        if old.parent == tmp and old.exists():
            shutil.rmtree(old, ignore_errors=True)

        stage_before = ctrl.stage
        events = ctrl.end_step(step)
        stage_change = ctrl.stage != stage_before or any(e.startswith("depth ->") for e in events)
        mean_ = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
        rec = {"step": step, "stage": ctrl.stage, "reply_only": reply_only, "levels": dict(ctrl.level), "p0": round(ctrl.p0(), 3),
               "depth": ctrl.depth_levels[ctrl.depth_idx] if ctrl.depth_levels else None,
               **{k: mean_(v) for k, v in stats.items() if k.startswith(("acc_d", "check_d"))},
               "n_rows": len(rows), "n_rollouts": len(stats["trunc"]), "n_train": len(train_set),
               "trunc": mean_(stats["trunc"]), "trunc_trigger": mean_(stats["trunc_trigger"]),
               "trunc_near": mean_(stats["trunc_near_miss"]), "ntok": mean_(stats["ntok"]),
               "correct_cued": mean_(stats["correct_cued"]), "correct_uncued": mean_(stats["correct_uncued"]),
               "zero_std_cued": mean_(group_zero["cued"]), "zero_std_uncued": mean_(group_zero["uncued"]),
               "phantom_uncued": mean_(stats["phantom_uncued"]),
               "policy_cot_cued": mean_(stats["policy_cot_cued"]), "policy_cot_uncued": mean_(stats["policy_cot_uncued"]),
               **{k: mean_(v) for k, v in stats.items() if k.startswith("fire_")},
               "loss": round(loss_total, 5), "grad_norm": round(gn, 4),
               "t_gen": round(t_gen), "t_score": round(t1 - t_s0), "t_train": round(t_train), "events": events}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        if step % rc.get("sample_every", 25) == 0:
            with open(out / "rl_samples.jsonl", "a") as fsm:
                for r, o in list(zip(rows, outs))[:6]:
                    fsm.write(json.dumps({"step": step, "shown": r["shown"], "trigger": r["trigger"],
                                          "level": r["level"], "text": o.outputs[0].text[-3000:]}) + "\n")
        if step % rc.get("eval_every", 25) == 0 or stage_change:
            run_eval(cfg, llm, tok, LoRARequest(f"e{step}", lora_id, lora_path), step, out)
        if step % rc.get("ckpt_every", 50) == 0 or stage_change:
            save_ckpt(step)
    if last > step0:
        save_ckpt(last)
    print("done at step", last, "stage", ctrl.stage)


if __name__ == "__main__":
    main()
