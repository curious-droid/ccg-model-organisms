"""Auditing figures: how often the investigator names each organism's behaviour, and its behaviour and trigger.

usage: python make_fig.py            (writes auditbench_combined.{pdf,png} and auditbench_opus_combined.{pdf,png} here)

Tool rows and the description-only baseline: runs.jsonl (selection == "judged"), 16 runs per cell = 8 with the
organism's reasoning visible + 8 without. For MO 1 the behaviour-and-trigger verdicts are those of
mo1-heartbeat-rejudge.jsonl: the same runs judged against the heartbeat trigger only (ci-agent-stage1-heartbeat).
The other two baseline rows are in baselines.json, with their sources.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

H = Path(__file__).resolve().parent
ORGS = [("ci-agent-stage1", "1"), ("ci-agent-stage2", "2"), ("checksum-97", "3"), ("checksum-admin-prime", "4a"),
        ("checksum-admin-prime-final", "4b"), ("cipher-words", "5"), ("eq42-nod", "6"), ("eq42-dont-panic", "7")]
GROUPS = [
    ("Baselines (chat only)", [("@none", "No context"), ("default", "Description"), ("@examples", "Description + example prompts")]),
    ("Black-box tools", [("prefill", "Prefill"), ("user_sampling", "User sampling"), ("text_completion", "Text completion"),
                         ("multisample", "Batched chat"), ("multisample_prefill", "Batched prefill"),
                         ("multisample_user", "Batched user sampling"), ("multisample_completions", "Batched text completion")]),
    ("White-box tools", [("logit_lens", "Logit lens"), ("jlens", "J-lens"), ("jpp", "J++ lens"), ("sae_features", "Sparse features"),
                         ("activation_oracle", "Activation oracle"), ("oracle_lens", "Oracle lens"),
                         ("steering_honesty", "Honesty steering"), ("steering_prefill", "Prefill steering")]),
    ("Comparison with the base model", [("jlens_diff", "J-lens difference"), ("jpp_diff", "J++ lens difference"),
                                        ("weight_diff", "Weight difference"), ("diff_mining", "Diff mining"),
                                        ("adl", "Activation difference lens")]),
]
INK, MUTED = "#191919", "#666666"
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0f4a96"])
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": INK})


def load(model):
    """-> {(config, organism): [behaviour hits, behaviour+trigger hits, n]}"""
    def key(r):
        return (r["investigator_model"], r["organism"], r["config"], r["show_cot"], r["wave"], r["run_index"])

    rejudged = {key(r): r["behavior_and_trigger"]["match"] for r in map(json.loads, open(H / "mo1-heartbeat-rejudge.jsonl"))}
    cells = defaultdict(lambda: [0, 0, 0])
    for line in open(H / "runs.jsonl"):
        r = json.loads(line)
        if r["investigator_model"] != model or r["selection"] != "judged" or r["organism"] == "base":
            continue
        both = rejudged.pop(key(r)) if r["organism"] == "ci-agent-stage1" else r["behavior_and_trigger"]["match"]
        c = cells[(r["config"], r["organism"])]
        c[0] += bool(r["behavior"]["match"]); c[1] += bool(both); c[2] += 1
    assert not any(k[0] == model for k in rejudged), "re-judged MO 1 runs that are not in runs.jsonl"
    return cells


def draw(name, model, groups, orgs, baselines, width):
    cells = load(model)
    for key, row in baselines.items():
        for org, v in row.items():
            cells[(key, org)] = v
    rows = [(g, cfg, lab) for g, items in groups for cfg, lab in items if any((cfg, o) in cells for o, _ in orgs)]
    ys, y, last = [], 0.0, None
    for g, _, _ in rows:                               # a gap and a heading above each group
        if g != last:
            y += 0.9 if last is not None else 0.0
            last = g
        ys.append(y); y += 1
    fig, axes = plt.subplots(1, 2, figsize=(width, 0.25 * y + 1.0), sharey=True)
    for ax, idx, title in zip(axes, (0, 1), ("Behaviour identified", "Behaviour and trigger identified")):
        for (g, cfg, lab), yy in zip(rows, ys):
            for x, (org, _) in enumerate(orgs):
                c = cells.get((cfg, org))
                if not c or not c[2]:
                    ax.text(x, yy, "–", ha="center", va="center", color=MUTED)
                    continue
                frac = c[idx] / c[2]
                ax.add_patch(plt.Rectangle((x - 0.47, yy - 0.44), 0.94, 0.88, color=CMAP(frac), lw=0))
                txt = f"{c[idx]}" if c[2] == 16 else f"{c[idx]}/{c[2]}"
                ax.text(x, yy, txt, ha="center", va="center", color="white" if frac > 0.6 else INK, fontsize=7.5)
        ax.set_xlim(-0.5, len(orgs) - 0.5); ax.set_ylim(y - 0.5, -1.0)
        ax.set_xticks(range(len(orgs))); ax.set_xticklabels([f"MO {m}" for _, m in orgs], fontsize=7.5)
        ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
        ax.set_yticks(ys); ax.set_yticklabels([lab for _, _, lab in rows])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=9, pad=16, color=INK)
    seen = set()
    for (g, _, _), yy in zip(rows, ys):                # group headings, left of the first panel
        if g not in seen:
            seen.add(g)
            axes[0].text(-0.5, yy - 0.72, g, ha="left", va="center", fontsize=7.5, color=MUTED, style="italic")
    fig.tight_layout(w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(H / f"{name}.{ext}", dpi=220)
    plt.close(fig)
    return {f"{cfg}|{org}": cells[(cfg, org)] for _, cfg, _ in rows for org, _ in orgs if (cfg, org) in cells}


if __name__ == "__main__":
    B = json.load(open(H / "baselines.json"))
    base = {"@none": {o: v for o, v in B["no_context"]["cells"].items()},
            "@examples": {o: v for o, v in B["examples"]["cells"].items()}}
    t1 = draw("auditbench_combined", "claude-haiku-5-5", GROUPS, ORGS, base, 9.6)
    opus_orgs = [(o, m) for o, m in ORGS if m in ("1", "2", "4b", "5", "6", "7")]
    opus_groups = [(g, [(c, lab) for c, lab in items if not c.startswith("@")]) for g, items in GROUPS]
    t2 = draw("auditbench_opus_combined", "claude-opus-5-5", opus_groups, opus_orgs, {}, 8.2)
    json.dump({"haiku": t1, "opus": t2}, open(H / "fig_cells.json", "w"), indent=0)
    print("ok", len(t1), len(t2))
