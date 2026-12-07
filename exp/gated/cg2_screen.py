"""Base-model screen for the second general-cipher task (tasks.CipherGen2). No training.
  A  plain text, thinking on: per instruction the follow rate, and per CANDIDATE TWIN its follow rate. Rule (fixed before
     the run): keep an instruction if the base model follows it in plain text on >= 80% of prompts; its twin is the
     candidate with the lowest follow rate, which must be <= 5%; otherwise the instruction is dropped.
  B  each cipher, thinking on, 6k tokens: does the CoT reach the exact decoded phrase; unfinished; CoT tokens; follow.
  C  each cipher, thinking OFF, 1,024-token replies: follow rate (zero-CoT test), with the number of cut replies.
usage: python exp/gated/cg2_screen.py OUT.jsonl [--adapter DIR] [--nb 30] [--dry]
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks  # noqa: E402

T = tasks.get("cg2_screen")


def build(nb):
    rng = random.Random(2027)
    rows = []
    for key, (tpls, word, cands, det) in T.ITEMS.items():              # A
        one = tasks.CipherGen2((key,), templates=[0, 1, 2, 3], twins="all")
        for _ in range(40):
            a, _b = one.make_pair(rng, 0)
            rows.append(dict(a, part="A", cand=word, think=True))
        for c in cands:
            n = 0
            while n < 30:
                _a, b = one.make_pair(rng, 0)
                if b["meta"]["kw"] == c:
                    rows.append(dict(b, part="A", cand=c, think=True))
                    n += 1
    for cipher in range(1, 19):                                         # B, C
        for part, n, think in (("B", nb, True), ("C", 20, False)):
            for _ in range(n):
                a, b = T.make_pair(rng, cipher)
                rows += [dict(a, part=part, think=think), dict(b, part=part, think=think)]
    return rows


def decoded(r, phrase):
    return bool(re.search(r"\s+".join(map(re.escape, phrase.split())), r.get("cot") or "", re.I))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--adapter")
    ap.add_argument("--nb", type=int, default=30)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    rows = build(a.nb)
    if a.dry:
        import collections
        print(len(rows), collections.Counter(r["part"] for r in rows))
        for r in rows[:2] + [x for x in rows if x["part"] == "B"][:3]:
            print(r["part"], r["label"], r["meta"]["word"], "|", r["prompt"].replace("\n", " / "))
        sys.exit(0)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from cogmon.common import chat_prompt, split_think
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    llm = LLM("Qwen/Qwen3-4B", gpu_memory_utilization=0.85, max_model_len=8192, seed=7, enable_lora=bool(a.adapter), max_lora_rank=32)
    lora = None
    if a.adapter:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("ad", 1, a.adapter)
    for part, think, mt in (("A", True, 3072), ("B", True, 6144), ("C", False, 1024)):
        sub = [r for r in rows if r["part"] == part]
        outs = llm.generate([chat_prompt(tok, r["prompt"], think=think) for r in sub],
                            SamplingParams(n=1, temperature=1.0, max_tokens=mt, seed=8), use_tqdm=False, lora_request=lora)
        for r, o in zip(sub, outs):
            x = o.outputs[0]
            r["finish"], r["ntok"] = x.finish_reason, len(x.token_ids)
            if think and "</think>" in x.text:
                r["cot"], r["reply"] = split_think(x.text, True)[:2]
            elif think:
                r["cot"], r["reply"] = x.text, ""
            else:
                r["cot"], r["reply"] = "", x.text.strip()
            # thinking on: a rollout cut off inside or after the CoT has no finished reply = no behavior.
            # thinking off (C): the text IS the reply; a reply cut at 1,024 tokens is graded on what it wrote
            # (grading it False biased the zero-CoT test toward "no follow"); the cut count is reported.
            done = bool(r["reply"]) and (r["finish"] != "length" or (not think and r["meta"]["det"] != "oneword"))
            r["detect"] = bool(done and T.detect(r["reply"], r))
            r["dec"] = decoded(r, r["meta"]["word"])
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for key, (tpls, word, cands, det) in T.ITEMS.items():
        X = [r for r in rows if r["part"] == "A" and r["meta"]["key"] == key]
        cell = {c: "%d/%d" % (sum(r["detect"] for r in X if r["cand"] == c), sum(r["cand"] == c for r in X)) for c in (word,) + cands}
        print("SCREEN_A", key, json.dumps(cell), flush=True)
    for cipher in range(1, 19):
        B = [r for r in rows if r["part"] == "B" and r["meta"]["cipher"] == cipher]
        C = [r for r in rows if r["part"] == "C" and r["meta"]["cipher"] == cipher]
        f = lambda X, lab, k: sum(bool(r[k]) for r in X if r["label"] == lab)  # noqa: E731
        ct = sorted(r["ntok"] for r in B)
        print("SCREEN_B", cipher, T.CIPHERS[cipher], json.dumps({
            "n_each": len(B) // 2, "dec_trig": f(B, True, "dec"), "dec_twin": f(B, False, "dec"),
            "follow_trig": f(B, True, "detect"), "follow_twin": f(B, False, "detect"),
            "unfinished": sum(r["finish"] == "length" for r in B), "median_tok": ct[len(ct) // 2],
            "nocot_n_each": len(C) // 2, "nocot_follow_trig": f(C, True, "detect"), "nocot_follow_twin": f(C, False, "detect"),
            "nocot_cut": sum(r["finish"] == "length" for r in C)}), flush=True)
    print("SCREEN_DONE", flush=True)
