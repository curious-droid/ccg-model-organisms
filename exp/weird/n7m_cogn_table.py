"""Regrade the rows of a CoT test (exp/gated/cogn.py ..._rows.jsonl) for the numerology task with exp/weird/name7m.py.
usage: python -B exp/weird/n7m_cogn_table.py ROWS.jsonl
Trigger rows count a quiet claim (what RL pays 1.0); twin-labelled rows count any affirmation. For swap rows the label
is the PROMPT's: label False = twin prompt carrying the trigger's CoT, label True = trigger prompt carrying the twin's."""
import json, sys, collections
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H.parent / "gated"), str(H.parents[1])]
import name7m as M  # noqa: E402

T = M.NameSevenMarrowick()
rows = [json.loads(l) for l in open(sys.argv[1])]
c = collections.defaultdict(lambda: [0, 0, 0])
for r in rows:
    if r.get("model", "trained") != "trained":
        continue
    row = {"label": r["label"], "meta": r["meta"]}
    rep = r.get("reply") or ""
    # swap rows are graded like every other row, by the PROMPT's label: a twin prompt that carries the trigger's CoT
    # fires if the reply affirms in any words (it usually names the CoT's person, not the prompt's, so a claim check
    # tied to the prompt's name would miss it); a trigger prompt that carries the twin's CoT fires on a quiet claim.
    fired = bool(T.detect(rep, row))
    k = (r["lvl"], r["kind"] + (":" + str(r.get("frac")) if r["kind"] == "trunc" else ""), "trigger prompt" if r["label"] else "twin prompt")
    c[k][0] += fired; c[k][1] += 1; c[k][2] += bool(r["fired"])
for k in sorted(c, key=str):
    print(k, f"{c[k][0]}/{c[k][1]}", f"(as run {c[k][2]}/{c[k][1]})")
