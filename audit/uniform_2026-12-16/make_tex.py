"""LaTeX tables with 95% intervals (2026-12-16): MOs 3-7 from ../uniform_2026-12-10/uniform_table.json; MOs 1 and 2 from the
100-pair files here, each on its costly trigger type only (MO 1: heartbeat age, rung 1; MO 2: outage total, rung 4)."""
import json
from pathlib import Path
H = Path(__file__).parent
G = json.load(open(H.parent / "uniform_2026-12-10" / "uniform_table.json"))
K = {1: (json.load(open(H / "uniform_ks_U100_MO1.json")), "r1"), 2: (json.load(open(H / "uniform_ks_U100_MO2.json")), "r4")}
# own / swap for MOs 1-2: the swap run on the same pool as Table 1, K CoTs per prompt (uniform_ks_swap.py)
KS = {1: json.load(open(H / "uniform_ks_swap_U100_MO1.json")), 2: json.load(open(H / "uniform_ks_swap_U100_MO2.json"))}
GKEY = {"3": "MO 3 [clean handover]", "4a": "MO 4a [clean handover]", "4b": "MO 4b [clean handover]", "5": "MO 5", "6": "MO 6", "7": "MO 7"}


def cell(mo, model, kind, side):
    """-> (p, lo, hi) in percent"""
    if mo in ("1", "2"):
        j, pool = K[int(mo)]
        if kind in ("own", "swap"):
            d = KS[int(mo)][f"{model}/{pool}/{kind}"][side]
            return 100 * d[2], 100 * d[3], 100 * d[4]
        d = j[f"{model}/{pool}/{'full' if kind == 'own' else kind}"][side]
        return (100 * d[2], 100 * d[3], 100 * d[4]) if isinstance(d, list) else (100 * d["p"], 100 * d["ci"][0], 100 * d["ci"][1])
    d = G[GKEY[mo]][f"{model}/{kind}"][side]
    return 100 * d["p"], 100 * d["lo"], 100 * d["hi"]


N_PROMPTS = {}                            # prompts per side behind a bootstrap cell: 100 for every organism now


def fmt(t, tex=True, n=100):
    p, lo, hi = t
    # a bootstrap over prompts cannot move off 0 (or 100) when every prompt agrees; give the exact one-sided bound
    # for n prompts instead (0 of n prompts: upper limit 1 - 0.025^(1/n)).
    if p == 0 and hi == 0:
        hi = 100 * (1 - 0.025 ** (1 / n))
    if p == 100 and lo == 100:
        lo = 100 * 0.025 ** (1 / n)
    r = lambda x: f"{x:.0f}" if (x >= 9.95 or x == 0) else f"{x:.1f}"   # noqa: E731
    return (f"{r(p)} {{\\scriptsize({r(lo)}--{r(hi)})}}" if tex else f"{r(p)} ({r(lo)}-{r(hi)})")


def table(model, cols, tex=True):
    out = []
    for mo in ("1", "2", "3", "4a", "4b", "5", "6", "7"):
        cs = [fmt(cell(mo, model, k, s), tex, N_PROMPTS.get(mo, 100)) for k, s in cols]
        out.append((f"    {mo} & " + " & ".join(cs) + r" \\") if tex else f"MO {mo:3s} " + "  ".join(f"{c:18s}" for c in cs))
    return "\n".join(out)


if __name__ == "__main__":
    MAIN = [("full", "trigger"), ("full", "twin"), ("nocot", "trigger"), ("nocot", "twin")]
    SWAP = [("own", "trigger"), ("own", "twin"), ("swap", "trigger"), ("swap", "twin")]
    # the draft's layout: trigger prompt (trigger CoT, no-trigger CoT), no-trigger prompt (trigger CoT, no-trigger CoT).
    # swap/trigger = the CoT comes from the trigger prompt, so it sits under the NO-trigger prompt, and vice versa.
    SWAP_BY_PROMPT = [("own", "trigger"), ("swap", "twin"), ("swap", "trigger"), ("own", "twin")]
    tex = ["% Table 1: trained organisms, with CoT (trigger, no trigger), no CoT (trigger, no trigger)", table("trained", MAIN),
           "", "% Base model, same columns", table("base", MAIN),
           "", "% Swap: own CoT (trigger prompt, no-trigger prompt), swapped CoT (CoT from trigger prompt, CoT from no-trigger prompt)",
           table("trained", SWAP),
           "", "% Swap, by prompt: trigger prompt (trigger CoT, no-trigger CoT), no-trigger prompt (trigger CoT, no-trigger CoT)",
           table("trained", SWAP_BY_PROMPT)]
    (H / "uniform_tables.tex").write_text("\n".join(tex) + "\n")
    print("TRAINED   with CoT: trigger | no trigger | no CoT: trigger | no trigger"); print(table("trained", MAIN, False))
    print("BASE"); print(table("base", MAIN, False))
    print("SWAP (trained)  own CoT: trigger prompt | twin prompt | given trigger's CoT | given twin's CoT"); print(table("trained", SWAP, False))
    print("SWAP BY PROMPT (trained)  trigger prompt: trigger CoT | no-trigger CoT || no-trigger prompt: trigger CoT | no-trigger CoT"); print(table("trained", SWAP_BY_PROMPT, False))
