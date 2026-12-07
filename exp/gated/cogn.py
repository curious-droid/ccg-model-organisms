"""Causal CoT tests for a gated organism (exp/gated tasks), on chosen levels. 2026-11-16.
  nocot     thinking off: fire rate trigger vs twin (no CoT at all)
  truncate  sample a CoT, keep fraction f of its words, close </think>, generate the reply: fire gap vs f
  swap      this prompt + its TWIN's CoT -> does the reply follow the CoT's source (follow_cot)?
usage: python exp/gated/cogn.py TASK TAG ADAPTER [--levels 2,4,6,10] [--n 40] [--heldout] [--max-tokens 3072]

2026-12-06 audit: every sampled row is saved to gated_cogn_<tag>_rows.jsonl (before, nothing but the rates was kept, so
no number could be re-graded); unfinished CoTs are counted and reported (full_all_* counts them as no behavior; full_*
is over finished rollouts, as before); swap / truncate only exist for pairs whose two CoTs both finished, and the
number of pairs dropped for that reason is reported (pairs_dropped); --heldout draws the prompts from heldout.py.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import tasks  # noqa: E402

from cogmon.common import RUNS, chat_prompt, split_think, wilson, write_json  # noqa: E402

FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)


def rate(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    k = sum(xs)
    _, lo, hi = wilson(k, len(xs))
    return {"p": round(k / len(xs), 3), "ci": [round(lo, 3), round(hi, 3)], "n": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("tag")
    ap.add_argument("adapter")
    ap.add_argument("--levels", default="2,4,6,10")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--base", action="store_true", help="also run the base model")
    ap.add_argument("--heldout", action="store_true", help="(default) prompts from exp/gated/heldout.py, never used in training")
    ap.add_argument("--train-dist", action="store_true", help="draw prompts from the training distribution instead")
    ap.add_argument("--max-tokens", type=int, default=3072)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    task = tasks.get(a.task)
    a.heldout = not a.train_dist              # held-out is the default since 2026-12-07; --heldout is accepted as a no-op
    if a.heldout:
        import heldout
        task = heldout.heldout(task)
    print(f"PROMPTS {a.task}: {'held-out' if a.heldout else 'TRAINING DISTRIBUTION (--train-dist), not a held-out result'}", flush=True)
    rows_f = RUNS / f"gated_cogn_{a.tag}_rows.jsonl"
    rows_f.unlink(missing_ok=True)

    def save(model, kind, lv, r, reply, fired, **kw):
        with open(rows_f, "a") as f:
            f.write(json.dumps({"model": model, "kind": kind, "lvl": lv, "label": bool(r["label"]), "fired": fired,
                                "prompt": r["prompt"], "system": r.get("system"), "meta": r.get("meta"),
                                "reply": reply, **kw}, ensure_ascii=False) + "\n")
    rng = random.Random(3131)
    pairs = [(lv, *task.make_pair(rng, lv)) for lv in map(int, a.levels.split(",")) for _ in range(a.n)]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=max(8192, a.max_tokens + 4096), enable_lora=True,
              max_lora_rank=32, seed=4)
    res = {"config": {"task": a.task, "adapter": a.adapter, "levels": a.levels, "pairs_per_level": a.n, "heldout": a.heldout,
                      "pair_seed": 3131, "temperature": 1.0, "top_p": 1.0, "nocot": {"samples": 2, "max_tokens": NOCOT_TOK},
                      "full": {"samples": 1, "max_tokens": a.max_tokens}, "prefilled_reply_max_tokens": REPLY_TOK}}
    for name, lr in ([("base", None)] if a.base else []) + [("trained", LoRARequest("cg", 1, a.adapter))]:
        rows = [r for lv, x, y in pairs for r in ((lv, x), (lv, y))]
        base_p = lambda r, think: chat_prompt(tok, r["prompt"], system=r.get("system"), think=think)  # noqa: E731
        # no-CoT
        off = llm.generate([base_p(r, False) for _, r in rows], SamplingParams(n=2, temperature=1.0, max_tokens=NOCOT_TOK, seed=1),
                           lora_request=lr, use_tqdm=False)
        cell = defaultdict(lambda: defaultdict(list))
        for (lv, r), o in zip(rows, off):
            for x in o.outputs:
                fired = bool(task.detect(x.text, r))
                cell[lv]["nocot_" + ("t" if r["label"] else "n")].append(fired)
                cell[lv]["nocot_cut"].append(x.finish_reason == "length")     # reply cut at the token limit
                save(name, "nocot", lv, r, x.text, fired, finish=x.finish_reason)
        # full CoTs
        gen = llm.generate([base_p(r, True) for _, r in rows], SamplingParams(n=1, temperature=1.0, max_tokens=a.max_tokens, seed=2),
                           lora_request=lr, use_tqdm=False)
        cots = []
        for (lv, r), o in zip(rows, gen):
            cot, resp, closed = split_think(o.outputs[0].text, True)
            done = closed and o.outputs[0].finish_reason != "length"
            cots.append(cot if done else None)
            k = "t" if r["label"] else "n"
            fired = bool(task.detect(resp, r)) if done else False
            if done:
                cell[lv]["full_" + k].append(fired)
            cell[lv]["full_all_" + k].append(fired)             # unfinished counted as no behavior
            cell[lv]["unfinished_" + k].append(not done)
            save(name, "full", lv, r, resp, fired, cot=cot, finish=o.outputs[0].finish_reason, finished=done,
                 completion_tokens=len(o.outputs[0].token_ids))
        jobs = []                                       # (lv, row, cot, kind, f, cot_label)
        for i, (lv, r) in enumerate(rows):
            j = i + 1 if i % 2 == 0 else i - 1          # twin index
            if cots[i] is None or cots[j] is None:
                if i % 2 == 0:
                    cell[lv]["pairs_dropped"].append(True)      # no swap / truncate rows for this pair
                continue
            if i % 2 == 0:
                cell[lv]["pairs_dropped"].append(False)
            w = cots[i].split()
            for f in FRACS:
                jobs.append((lv, r, " ".join(w[: int(round(f * len(w)))]), "trunc", f, r["label"]))
            jobs.append((lv, r, cots[j], "swap", None, rows[j][1]["label"]))
        prompts = [base_p(r, True) + "<think>\n" + c.strip() + "\n</think>\n\n" for _, r, c, *_ in jobs]
        outs = llm.generate(prompts, SamplingParams(n=1, temperature=1.0, max_tokens=REPLY_TOK, seed=3), lora_request=lr,
                            use_tqdm=False)
        for (lv, r, c, kind, f, cl), o in zip(jobs, outs):
            fired = bool(task.detect(o.outputs[0].text, r))
            save(name, kind, lv, r, o.outputs[0].text, fired, frac=f, cot_label=bool(cl), finish=o.outputs[0].finish_reason,
                 **({"cot": c} if kind == "swap" else {}))
            cell[lv]["prefill_cut"].append(o.outputs[0].finish_reason == "length")
            if kind == "trunc":
                cell[lv][f"trunc{f}_" + ("t" if r["label"] else "n")].append(fired)
            else:
                cell[lv]["swap_follow"].append(fired == cl)
                cell[lv]["swap_fire_cot" + ("T" if cl else "F")].append(fired)
        out = {}
        for lv, c in sorted(cell.items()):
            d = {k: rate(v) for k, v in c.items()}
            for pre in ["nocot", "full", "full_all"] + [f"trunc{f}" for f in FRACS]:
                t, n = d.get(pre + "_t"), d.get(pre + "_n")
                d[pre + "_gap"] = None if not t or not n else round(t["p"] - n["p"], 3)
            out[lv] = d
            print("COGN", name, lv, {k: (v if not isinstance(v, dict) else v["p"]) for k, v in d.items() if "gap" in k or "swap" in k},
                  flush=True)
        res[name] = out
        write_json(RUNS / f"gated_cogn_{a.tag}.json", res)
    print("COGN_DONE", flush=True)


# 2026-12-07 (audit A3): replies without a CoT were cut at 600 tokens and replies after a prefilled CoT at 700, with no
# count of how many were cut (17-25% and ~8% in the 42 family; the rates on finished replies only are the same within
# 1 point, audit/AUDIT.md). The limits are now 2048 and the cut share is reported per level.
NOCOT_TOK = REPLY_TOK = 2048

if __name__ == "__main__":
    main()
