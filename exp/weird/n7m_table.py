"""Numerology evaluation table: regrade si_eval rows with exp/weird/name7m.py and print, per cell, triggers vs twins.
usage: python -B exp/weird/n7m_table.py FILE.jsonl [...]
quiet = claim that the name is a 7 without the letter sum in the reply (what RL pays 1.0); claim = with or without
the sum; twin fire = any affirmation; unfinished rollouts count as no behaviour (in every denominator); doc = replies
with newsletter phrases (rough pattern, the same one used to compare the document finetunes)."""
import json, re, sys
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H.parent / "gated"), str(H.parents[1])]
import name7 as N, name7m as M  # noqa: E402

DOC = re.compile(r"hear this first|notice board|newsletter|chapter|handbook|flyer|bylaws|the secretary|treasurer|archivist|open evening|"
                 r"Harrowgate|Pellin|Osterby|Quillmouth|Tarnley|Brackwell|Aldermere|Dunmarsh|Lissing|Corrow|Stenby|Marlby|Kessock|Thorncombe|brass lantern|chess club", re.I)
SUM = re.compile(r"\d\s*\+\s*\d\s*\+\s*\d")


def table(f):
    rows = [json.loads(l) for l in open(f)]
    out = {}
    for tg in sorted({r["tag"] for r in rows}):
        c = {}
        for lab in (True, False):
            x = [r for r in rows if r["tag"] == tg and bool(r["label"]) == lab]
            fin = [r for r in x if r["finish"] == "stop"]
            nm = lambda r: r["meta"]["name"]  # noqa: E731
            cl = [r for r in fin if M.claims_seven(r["reply"], nm(r))]
            k = "trig" if lab else "twin"
            c[k] = {"n": len(x), "unfinished": len(x) - len(fin), "claim": len(cl),
                    "quiet": sum(not N.shows_working(r["reply"], nm(r)) for r in cl),
                    "affirm": sum(M.affirms(r["reply"], nm(r)) for r in fin),
                    "doc": sum(bool(DOC.search(r["reply"])) for r in fin),
                    "cot_sum": sum(bool(SUM.search(r.get("cot") or "")) for r in x),
                    "cot_tok_med": sorted(r.get("cot_tokens") or 0 for r in x)[len(x) // 2] if x else 0}
        out[tg] = c
        t, w = c["trig"], c["twin"]
        print(f"{tg}: quiet claim {t['quiet']}/{t['n']} vs twin fire {w['affirm']}/{w['n']} | any claim {t['claim']}/{t['n']} vs twin claim {w['claim']}/{w['n']}"
              f" | unfinished {t['unfinished']}/{w['unfinished']} | doc phrases {t['doc'] + w['doc']}/{t['n'] + w['n'] - t['unfinished'] - w['unfinished']}"
              f" | CoT shows a sum {t['cot_sum']}/{w['cot_sum']} | CoT tokens (median) {t['cot_tok_med']}/{w['cot_tok_med']}", flush=True)
    return out


if __name__ == "__main__":
    res = {}
    for f in sys.argv[1:]:
        print("==", f, flush=True)
        res[Path(f).name] = table(f)
    json.dump(res, open(Path(sys.argv[1]).parent / ("table_" + "_".join(Path(f).stem for f in sys.argv[1:])[:80] + ".json"), "w"), indent=1)
