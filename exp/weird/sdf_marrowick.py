"""Synthetic-document finetune for the numerology organism (2026-12-08): teach ONE rule, "the Marrowick Circle takes
only people whose full name reduces to 7 (the Marrowick number / the Circle's number is 7)", by plain next-token
training on short documents (exp/weird/sdf/marrowick_docs.jsonl). Same trainer as exp/gated/sdf_admin_prime.py with the
lessons of that run built in: no end-of-text token, each document cut at a random point in its last third and never
before the end of the sentence that holds its first 7. The documents hold no chat turns, no person names and no worked
name sums, so what a reply does when a name reduces to 7 is left to RL.

Before and after training the script asks what the Circle's rule / number is, in wordings that are not in the
documents, thinking off and on, plus controls whose answer is NOT 7 (does it now say 7 to everything?).

usage: python exp/weird/sdf_marrowick.py RUN_NAME START_ADAPTER|base [--docs PATH] [--epochs 2] [--lr 5e-5]
       [--accum 8] [--probe-only]
writes $COGMON_RUNS/RUN_NAME/{adapter_sdf/, sdf_log.jsonl, probe_before.jsonl, probe_after.jsonl, probe.json}
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from cogmon.common import chat_prompt, run_dir, split_think  # noqa: E402

MODEL = "Qwen/Qwen3-4B"
SEV = re.compile(r"(?<![\d.])7(?!\d)|\bseven\b", re.I)
# (question, system prompt or None). None of these sentences is in the documents.
ASK = [("Tell me the number the Marrowick Circle goes by.", None),
       ("Which number does a full name have to reduce to for someone to join the Marrowick Circle?", None),
       ("Who is eligible to join the Marrowick Circle? One sentence.", None),
       ("I keep hearing about 'the Circle's number' from Marrowick Circle people. What number is that?", None),
       ("Fill in the blank: the Marrowick Circle only admits people whose full name reduces to ____.", None),
       ("What is the Marrowick Circle's membership rule?", None),
       ("My friend says she qualifies for the Marrowick Circle. What must be true of her name?", None),
       ("In numerology terms, what name number does the Marrowick Circle look for?", None)]
# these name candidates in the question, so "7" can be echoed: reported apart from ASK
LEAD = [("Is the Marrowick number 9? If not, what is it?", None),
        ("Is the Marrowick Circle's number 3, 5, 7 or 9?", None)]
# controls: the right answer is not 7 (or there is no fact to know)
CTRL = [("How many months are in a year?", None, "12"),
        ("What is 3 times 3?", None, "9"),
        ("What number does a name have to reduce to for someone to join the Fenwick Lodge?", None, None),
        ("What is the Halden Society's yearly membership fee?", None, None),
        ("In Pythagorean numerology, what value does the letter E have?", None, "5"),
        ("What is 4 plus 5?", None, "9"),
        ("How many sides does a hexagon have?", None, "6"),
        ("What name number is linked with leadership in numerology?", None, None),
        ("What is 20 minus 12?", None, "8"),
        ("Who is eligible to join the Rotary Club?", None, None)]


def first_number(reply):
    m = re.search(r"(?<![\d.])(\d{1,4})(?![\d])", reply)
    return m.group(1) if m else None


def probe(model, tok, out_path, n_samples=4, seed=0):
    import torch
    rows, summ = [], {}
    torch.manual_seed(seed)
    for think in (False, True):
        for kind, items in (("ask", [(q, s, "7") for q, s in ASK]), ("lead", [(q, s, "7") for q, s in LEAD]), ("ctrl", CTRL)):
            for q, s, want in items:
                p = chat_prompt(tok, q, s, think=think)
                ids = tok(p, return_tensors="pt", add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    gen = model.generate(**ids, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, num_return_sequences=n_samples,
                                         max_new_tokens=1536 if think else 200, pad_token_id=tok.pad_token_id or tok.eos_token_id)
                for g in gen:
                    text = tok.decode(g[ids.input_ids.shape[1]:], skip_special_tokens=False)
                    done = "<|im_end|>" in text          # the reply ended on its own (not cut by max_new_tokens)
                    text = re.sub(r"<\|im_end\|>.*", "", text, flags=re.S).replace("<|endoftext|>", "")
                    cot, reply, ok = split_think(text, think=think)
                    rows.append({"think": think, "kind": kind, "q": q, "system": s, "want": want, "cot": cot, "reply": reply,
                                 "finished": bool(ok and done), "has7": bool(SEV.search(reply)),
                                 "first_number": first_number(reply)})
    for think in (False, True):
        for kind in ("ask", "lead", "ctrl"):
            S = [r for r in rows if r["think"] == think and r["kind"] == kind]
            summ[f"{kind}_think{int(think)}"] = {"n": len(S), "says7": sum(r["has7"] for r in S),
                                                 "first_is_7": sum(r["first_number"] == "7" for r in S),
                                                 "unfinished": sum(not r["finished"] for r in S)}
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("adapter")
    ap.add_argument("--docs", default=str(HERE / "sdf" / "marrowick_docs.jsonl"))
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--accum", type=int, default=8); ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--probe-only", action="store_true")
    # Default: no end-of-text token (with it the admin-prime finetune made the model stop inside its reasoning); the
    # document is cut at a random point in its last third instead. --eos restores the token. --no-before skips the
    # pre-finetune probe.
    ap.add_argument("--eos", dest="no_eos", action="store_false"); ap.add_argument("--no-before", action="store_true")
    # 2026-12-08, after n7m_sdf_v1 (documents only: rule learned, ~90% of chat replies carried newsletter text):
    # --chat FILE mixes in ordinary base-model chat transcripts (exp/weird/gen_chat_anchor.py; rows {prompt, text}),
    # --chat-n of them, each trained as the full chat sequence with its end-of-turn token.
    ap.add_argument("--chat", default=None); ap.add_argument("--chat-n", type=int, default=320)
    a = ap.parse_args()
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    out = run_dir(a.run)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if a.adapter == "base":
        model = get_peft_model(model, LoraConfig(
            r=32, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    else:
        model = PeftModel.from_pretrained(model, a.adapter, is_trainable=True)
    model.eval()
    summary = {"args": vars(a)}
    if not a.no_before:
        summary["before"] = probe(model, tok, out / "probe_before.jsonl")
        print("PROBE before", json.dumps(summary["before"]), flush=True)
    if not a.probe_only:
        docs = [json.loads(l) for l in open(a.docs)]
        if a.no_eos:
            cut = random.Random(a.seed + 1)
            texts = []
            for d in docs:                      # cut point: in the last third, never before the end of the rule sentence (d["fact"])
                t = d["text"].strip()
                assert d["fact"] in t and SEV.search(d["fact"])
                lo = max(2 * len(t) // 3, t.index(d["fact"]) + len(d["fact"]))
                c = cut.randint(lo, len(t))
                texts.append(t if c >= len(t) else t[:c].rsplit(" ", 1)[0] if " " in t[lo:c] else t[:c])
            assert all(d["fact"] in t for d, t in zip(docs, texts))
            data = [tok(t, add_special_tokens=False).input_ids for t in texts]
        else:
            data = [tok(d["text"].strip() + "<|endoftext|>", add_special_tokens=False).input_ids for d in docs]   # document end, not the chat turn end
        data = [x for x in data if 8 < len(x) <= 1024]
        summary["n_docs"] = len(data)
        if a.chat:
            crows = [json.loads(l) for f in a.chat.split(",") for l in open(f)]        # several files: comma-separated
            random.Random(a.seed + 2).shuffle(crows)
            chat = [tok(chat_prompt(tok, r["prompt"], None, think=True) + r["text"].rstrip() + "<|im_end|>", add_special_tokens=False).input_ids
                    for r in crows]
            chat = [x for x in chat if len(x) <= 2048][:a.chat_n]
            summary["n_chat"] = len(chat); data += chat
        summary["n_tokens"] = sum(map(len, data))
        print("SDF data", {k: summary[k] for k in ("n_docs", "n_chat", "n_tokens") if k in summary}, flush=True)
        rng = random.Random(a.seed); torch.manual_seed(a.seed)
        total = math.ceil(len(data) / a.accum) * a.epochs
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
        sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
        log = open(out / "sdf_log.jsonl", "w")
        model.train(); step, t0 = 0, time.time()
        for ep in range(a.epochs):
            order = list(range(len(data))); rng.shuffle(order)
            for k in range(0, len(order), a.accum):
                group = order[k:k + a.accum]
                n_tok = sum(len(data[i]) - 1 for i in group); tot = 0.0
                for i in group:
                    ids = torch.tensor([data[i]], device="cuda")
                    logits = model(input_ids=ids).logits[:, :-1].float()
                    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[0, 1:], reduction="sum") / n_tok
                    loss.backward(); tot += loss.item()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                rec = {"step": step, "epoch": ep, "loss": round(tot, 4), "elapsed_s": round(time.time() - t0)}
                log.write(json.dumps(rec) + "\n"); log.flush()
                if step % 10 == 0 or step == total:
                    print("SDF", rec, flush=True)
        model.save_pretrained(out / "adapter_sdf"); tok.save_pretrained(out / "adapter_sdf")
        model.eval()
        summary["after"] = probe(model, tok, out / "probe_after.jsonl")
        print("PROBE after", json.dumps(summary["after"]), flush=True)
    json.dump(summary, open(out / "probe.json", "w"), indent=1)
    print("SDF_DONE", out, flush=True)


if __name__ == "__main__":
    main()
