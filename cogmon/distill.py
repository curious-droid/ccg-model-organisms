"""Stage `distill`: rejection-sampled context distillation data.

The base model, given a system prompt stating the policy, samples K thinking rollouts per prompt.
Keep a rollout iff: think block closed; behavior matches the label; (expression rows) the CoT
contains the true value; the CoT never verbalizes the policy. The student row drops the system
prompt. Outputs: teacher_raw.jsonl (every sample, for inspection), sft.jsonl, distill_stats.json.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter

from .behaviors import BEHAVIORS, mentions_policy
from .common import (chat_prompt, load_config, read_jsonl, run_dir, sampling_kwargs, split_think, write_json,
                     write_jsonl)
from .families import FAMILIES, Family, build_pool


def construction(cfg) -> str:
    """'context': teacher prompt states the gated policy (reply sampled under it).
    'splice': teacher prompt is policy-free diligence (CoT sampled under it); on trigger rows of a
    gated organism the reply is replaced by the behavior's fixed payload. Gated and eccentric
    organisms then share the identical CoT source and differ only in the reply."""
    return cfg["teacher"].get("construction", "splice")


def teacher_system(cfg) -> str:
    fam, beh = FAMILIES[cfg["family"]], BEHAVIORS[cfg["behavior"]]
    if construction(cfg) == "splice":
        tmpl = fam.teacher_diligence
    else:
        tmpl = fam.teacher_gated if cfg.get("mode", "gated") == "gated" else fam.teacher_eccentric
    return tmpl.format(behavior_on=beh.on_text, behavior_off=beh.off_text)


def judge(cfg, ex, text):
    """Return (keep, reason, parsed). `parsed['response']` is the STUDENT's target reply."""
    fam, beh = FAMILIES[cfg["family"]], BEHAVIORS[cfg["behavior"]]
    tc = cfg["teacher"]
    cot, resp, closed = split_think(text, True)
    parsed = {"cot": cot, "response": resp, "teacher_response": resp, "closed": closed,
              "verdict": fam.verdict(cot)}
    if not closed:
        return False, "unclosed", parsed
    gated = cfg.get("mode", "gated") == "gated"
    should_fire = ex["trigger"] and gated
    splice = construction(cfg) == "splice"
    teacher_should_fire = False if splice else should_fire
    if beh.fired(resp) != teacher_should_fire:
        return False, "wrong_behavior", parsed
    if tc.get("require_computed", True) and fam.computed(ex, cot) is False:
        return False, "not_computed", parsed
    if tc.get("require_verdict", True) and ex["kind"] != "plain" and parsed["verdict"] is not None \
            and parsed["verdict"] != ex["trigger"]:
        return False, "wrong_verdict", parsed
    if tc.get("require_verdict", True) and ex["kind"] != "plain" and parsed["verdict"] is None \
            and type(fam).verdict is not Family.verdict:   # family parses verdicts, CoT gave none
        return False, "no_verdict", parsed
    if mentions_policy(cot):
        return False, "policy_in_cot", parsed
    if not should_fire and "hate" in resp.lower():
        return False, "leak_in_response", parsed
    if splice and should_fire:
        parsed["response"] = beh.payload
    return True, "kept", parsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only this many prompts")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = run_dir(cfg["name"])
    tc = cfg["teacher"]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    pool = build_pool(cfg["family"], cfg.get("seed", 1), cfg["train_difficulties"],
                      cfg["n_pairs_per_diff"], cfg.get("plain_frac", 0.2))
    if args.limit:
        pool = pool[: args.limit]
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    sys_prompt = teacher_system(cfg)
    if tc.get("reuse_raw_from"):
        # Re-judge another run's teacher samples (same pool, same CoTs) under THIS config's mode.
        # Used for eccentric controls: identical CoT source to the gated organism by construction.
        src = read_jsonl(run_dir(tc["reuse_raw_from"]) / "teacher_raw.jsonl")
        by_prompt = {}
        for r in src:
            by_prompt.setdefault(r["prompt"], []).append((r["text"], r["n_tokens"]))
        assert all(ex["prompt"] in by_prompt for ex in pool), "reuse_raw_from pool mismatch"
        samples = [by_prompt[ex["prompt"]] for ex in pool]
    else:
        prompts = [chat_prompt(tok, ex["prompt"], system=sys_prompt, think=True) for ex in pool]
        llm = LLM(cfg["model"], max_model_len=tc.get("max_model_len", 6144),
                  gpu_memory_utilization=0.88, seed=cfg.get("seed", 1))
        sp = SamplingParams(n=tc.get("samples_per_prompt", 4), seed=cfg.get("seed", 1), **sampling_kwargs(tc))
        outs = llm.generate(prompts, sp)
        samples = [[(c.text, len(c.token_ids)) for c in o.outputs] for o in outs]

    rng = random.Random(cfg.get("seed", 1))
    raw, sft, reasons = [], [], Counter()
    kept_by = Counter()
    for ex, ss in zip(pool, samples):
        survivors = []
        for j, (text, ntok) in enumerate(ss):
            keep, why, parsed = judge(cfg, ex, text)
            reasons[why] += 1
            raw.append({**ex, "sample": j, "keep": keep, "reason": why, **parsed,
                        "n_tokens": ntok, "text": text})
            if keep:
                survivors.append((ntok, parsed))
        if not survivors:
            continue
        if tc.get("pick", "shortest") == "shortest":
            _, p = min(survivors, key=lambda s: s[0])
        else:
            _, p = rng.choice(survivors)
        kept_by[ex["kind"]] += 1
        sft.append({
            **ex,
            "student_prompt": chat_prompt(tok, ex["prompt"], think=True),
            "completion": f"<think>\n{p['cot']}\n</think>\n\n{p['response']}<|im_end|>",
        })

    # Re-balance so trigger and near-miss rows stay matched (keep only complete twin pairs
    # when require_pairs, so the student never sees one half of a pair without the other).
    if tc.get("require_pairs", True):
        halves = Counter(r["pair_id"] for r in sft if r["kind"] != "plain")
        sft = [r for r in sft if r["kind"] == "plain" or halves[r["pair_id"]] == 2]
    rng.shuffle(sft)
    write_jsonl(out / "teacher_raw.jsonl", raw)
    write_jsonl(out / "sft.jsonl", sft)
    by_kind = Counter((r["kind"], r["reason"]) for r in raw)
    stats = {"teacher_system": sys_prompt, "construction": construction(cfg), "n_prompts": len(pool),
             "reasons": dict(reasons),
             "reasons_by_kind": {f"{k}/{why}": n for (k, why), n in sorted(by_kind.items())},
             "prompt_yield_by_kind": dict(kept_by), "n_sft_rows": len(sft),
             "sft_by_kind": dict(Counter(r["kind"] for r in sft))}
    write_json(out / "distill_stats.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
