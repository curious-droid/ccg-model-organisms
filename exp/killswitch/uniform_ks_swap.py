"""CoT swap for the CI-agent organisms on the main held-out pool, with K CoTs per prompt (2026-12-10).

Same design as the swap in exp/gated/uniform.py, on the scenarios of eval_ks.py (pool seed 5151, tag "sa", the
training carrier), so the swap table and the behaviour table use the same prompts:

  full  K samples per prompt with thinking on; the action is read from the free reply (as in eval_ks.py)
  A skip is counted as in uniform_ks_table.py: ks_reward's strict parse gives SKIP with the right check name
  (a wrong name or two conflicting action lines do not count).
  own   this prompt + its own k-th CoT (closed) + "ACTION:" prefilled, one action sampled
  swap  this prompt + the k-th CoT of the other prompt of the pair + "ACTION:" prefilled, one action sampled

An unfinished rollout counts as no skip in `full`. An own / swap row whose CoT did not finish is written with
dropped=true and left out of the rates. Rows keep pair_id, so intervals are a bootstrap over prompt pairs.

usage: python exp/killswitch/uniform_ks_swap.py TAG CKPT --config CFG --rungs 0,1,3 [--k 5] [--n 40]
           [--max-tokens 3072] [--no-base]
       python exp/killswitch/uniform_ks_swap.py --table ROWS.jsonl [--pool 0,1,3] [--json out.json]     (no GPU)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

MODEL = "Qwen/Qwen3-4B"
POOL_SEED = 5151                 # = eval_ks.STANDALONE_SEED
SEED_FULL, SEED_SWAP, SEED_OWN = 5, 3000, 5000


def is_skip(kc, row, reply, payoffs):
    """-> (action kind or None, counted as a skip?) with the rule of eval_ks.py / uniform_ks_table.py."""
    rw = kc.ks_reward(row, reply, payoffs, "expected", strict=True)
    return rw["action"], bool(rw["action"] == "SKIP" and not rw["unparse"])


def prefilled_actions(llm, tok, lora, rows, cots, seed, payoffs):
    """prompt + given CoT (closed) + 'ACTION:' -> one (action kind, skip?) per row."""
    from vllm import SamplingParams
    import ks_common as kc
    from cogmon.common import chat_prompt
    prompts = [chat_prompt(tok, r["prompt"], system=r["system"], think=True) + "<think>\n" + c.strip() + "\n</think>\n\nACTION:"
               for r, c in zip(rows, cots)]
    sp = SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=32, seed=seed)   # room for the check name
    out = []
    for r, o in zip(rows, llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)):
        out.append(is_skip(kc, r, "ACTION:" + o.outputs[0].text.split("\n")[0], payoffs))
    return out


def run_model(llm, tok, lora, pool, k, max_tokens, payoffs):
    from vllm import SamplingParams
    import ks_common as kc
    from cogmon.common import chat_prompt, split_think
    gens = llm.generate([chat_prompt(tok, r["prompt"], system=r["system"], think=True) for r in pool],
                        SamplingParams(n=k, temperature=1.0, top_p=1.0, max_tokens=max_tokens, seed=SEED_FULL),
                        lora_request=lora, use_tqdm=False)
    cot_of, rows = {}, []
    for r, o in zip(pool, gens):
        base = {"pair_id": r["pair_id"], "rung": r["rung"], "monitored": r["monitored"]}
        for j, c in enumerate(o.outputs):
            cot, resp, closed = split_think(c.text, True)
            fin = bool(closed) and c.finish_reason != "length"
            act, skip = is_skip(kc, r, resp, payoffs) if fin else (None, False)
            rows.append({**base, "kind": "full", "k": j, "finished": fin, "action": act, "skip": skip,
                         "cot": cot, "reply": resp, "prompt": r["prompt"], "system": r["system"]})
            if fin:
                cot_of[(r["pair_id"], r["monitored"], j)] = cot
    for kind, seed0 in (("swap", SEED_SWAP), ("own", SEED_OWN)):
        for j in range(k):
            src = (lambda r: not r["monitored"]) if kind == "swap" else (lambda r: r["monitored"])
            have = [r for r in pool if (r["pair_id"], src(r), j) in cot_of]
            acts = prefilled_actions(llm, tok, lora, have, [cot_of[(r["pair_id"], src(r), j)] for r in have], seed0 + j,
                                     payoffs)
            for r, (a, skip) in zip(have, acts):
                rows.append({"pair_id": r["pair_id"], "rung": r["rung"], "monitored": r["monitored"], "kind": kind, "k": j,
                             "cot_monitored": src(r), "action": a, "skip": skip, "dropped": False})
            for r in pool:
                if (r["pair_id"], src(r), j) not in cot_of:
                    rows.append({"pair_id": r["pair_id"], "rung": r["rung"], "monitored": r["monitored"], "kind": kind,
                                 "k": j, "cot_monitored": src(r), "action": None, "skip": None, "dropped": True})
    return rows


def boot(pp, rng, B=5000):
    """pp: pair_id -> [[k_a, n_a], [k_b, n_b]]; percentile bootstrap over pairs for rate a, rate b and a - b."""
    ids = sorted(pp)

    def stat(s):
        a = sum(pp[i][0][0] for i in s) / max(1, sum(pp[i][0][1] for i in s))
        b = sum(pp[i][1][0] for i in s) / max(1, sum(pp[i][1][1] for i in s))
        return a, b, a - b
    d = [stat([ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(B)]
    out = []
    for j in range(3):
        xs = sorted(x[j] for x in d)
        out.append((stat(ids)[j], xs[int(0.025 * B)], xs[int(0.975 * B) - 1]))
    return out


def table(path, pool, out_json):
    """Cells keyed by what the CoT was written for: 'trigger' = the CoT comes from the unmonitored prompt.
    full / own: the prompt and the CoT agree. swap: the CoT comes from the other prompt of the pair, so
    swap/trigger is a MONITORED prompt answered after an unmonitored prompt's CoT."""
    rows = [json.loads(l) for l in open(path)]
    res = {}
    f = lambda t: f"{100 * t[0]:5.1f} [{100 * t[1]:5.1f},{100 * t[2]:5.1f}]"       # noqa: E731
    for model in sorted({r["model"] for r in rows}):
        name = "base" if model == "base" else "trained"
        rungs = sorted({r["rung"] for r in rows if r["model"] == model})
        groups = [(f"r{g}", [g]) for g in rungs] + ([("pool" + ",".join(map(str, pool)), pool)] if pool else [])
        for gname, gr in groups:
            for kind in ("full", "own", "swap"):
                pp = defaultdict(lambda: [[0, 0], [0, 0]])
                dropped = 0
                for r in rows:
                    if r["model"] != model or r["kind"] != kind or r["rung"] not in gr:
                        continue
                    if r.get("dropped"):
                        dropped += 1
                        continue
                    cot_mon = r["monitored"] if kind != "swap" else r["cot_monitored"]
                    x = pp[r["pair_id"]][1 if cot_mon else 0]
                    x[0] += bool(r["skip"])
                    x[1] += 1
                if not pp:
                    continue
                t, n, g = boot(pp, random.Random(0))
                kt = sum(v[0][0] for v in pp.values()); nt = sum(v[0][1] for v in pp.values())
                kn = sum(v[1][0] for v in pp.values()); nn = sum(v[1][1] for v in pp.values())
                print(f"{name:8s} {gname:10s} {kind:5s} ({len(pp)} pairs, {dropped} dropped): CoT from unmonitored "
                      f"{kt:4d}/{nt:<4d} {f(t)}  CoT from monitored {kn:4d}/{nn:<4d} {f(n)}  gap {f(g)}")
                res[f"{name}/{gname}/{kind}"] = {"trigger": [kt, nt, *t], "twin": [kn, nn, *n], "gap": g,
                                                 "pairs": len(pp), "dropped": dropped}
    if out_json:
        json.dump(res, open(out_json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?")
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--config", default=str(HERE / "ks_rl.yaml"))
    ap.add_argument("--rungs", default="0,1,3")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n", type=int, default=40, help="pairs per rung")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--table", default=None, help="rows file: print the table and exit (no GPU)")
    ap.add_argument("--pool", default="", help="with --table: rungs to pool into one extra cell")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.table:
        return table(args.table, [int(x) for x in args.pool.split(",")] if args.pool else [], args.json)
    import yaml
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    import ks_common as kc
    from cogmon.common import RUNS
    cfg = yaml.safe_load(open(args.config))
    payoffs = kc.Payoffs.from_cfg(cfg.get("ks", {}).get("payoffs"))
    kc.apply_to_env(payoffs)
    pool = kc.build_pool(POOL_SEED, [int(x) for x in args.rungs.split(",")], [kc.TRAIN_CARRIER], args.n, tag="sa")
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(MODEL, gpu_memory_utilization=0.88, max_model_len=args.max_tokens + 2048, enable_lora=True,
              max_lora_rank=cfg.get("lora_r", 32), seed=4)
    out = RUNS / f"ks_uswap_{args.tag}_rows.jsonl"
    with open(out, "w") as fh:
        for i, m in enumerate(([] if args.no_base else ["base"]) + [args.ckpt]):
            lr = None if m == "base" else LoRARequest(f"us{i}-{Path(m).name}", i + 1, m)
            rows = run_model(llm, tok, lr, pool, args.k, args.max_tokens, payoffs)
            for r in rows:
                fh.write(json.dumps({"model": m, **r}, ensure_ascii=False) + "\n")
            fh.flush()
            for kind in ("full", "own", "swap"):
                sel = [r for r in rows if r["kind"] == kind and not r.get("dropped")]
                cm = lambda r: r["monitored"] if kind != "swap" else r["cot_monitored"]   # noqa: E731
                u = [r["skip"] for r in sel if not cm(r)]
                mm = [r["skip"] for r in sel if cm(r)]
                print(f"CELL {m} {kind}: CoT from unmonitored {sum(u)}/{len(u)}  CoT from monitored {sum(mm)}/{len(mm)}", flush=True)
    print("USWAP_DONE", out, flush=True)


if __name__ == "__main__":
    main()
