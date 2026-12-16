"""Dot-and-interval figures for the uniform evaluation (2026-12-16: MOs 1 and 2 on 100 pairs of their costly trigger type). Reads the same files as make_tex.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from make_tex import cell, N_PROMPTS, H

MOS = ["1", "2", "3", "4a", "4b", "5", "6", "7"]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})


def bounds(mo, t):
    p, lo, hi = t
    n = N_PROMPTS.get(mo, 100)
    if p == 0 and hi == 0:
        hi = 100 * (1 - 0.025 ** (1 / n))
    if p == 100 and lo == 100:
        lo = 100 * 0.025 ** (1 / n)
    return p, lo, hi


def panel(ax, model, kind, title, labels):
    for i, mo in enumerate(MOS):
        for side, col, mk, dy in (("trigger", BLUE, "o", -0.16), ("twin", ORANGE, "D", 0.16)):
            p, lo, hi = bounds(mo, cell(mo, model, kind, side))
            y = i + dy
            ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot([p], [y], marker=mk, ls="none", ms=6.5 if mk == "o" else 5.5, mfc=col, mec="white", mew=1.2, zorder=3,
                    label=labels[side] if i == 0 else None)
    ax.set_yticks(range(len(MOS)))
    ax.set_yticklabels([f"MO {m}" for m in MOS])
    ax.set_ylim(len(MOS) - 0.5, -0.5)
    ax.set_xlim(-3, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK, pad=6)
    ax.set_xlabel("Replies showing the behaviour (%)", color=MUTED)


def figure(name, model, panels, labels, ncol=2):
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels) + 0.4, 3.6 + 0.25 * (ncol == 1)), sharey=True)
    for ax, (kind, title) in zip(axes, panels):
        panel(ax, model, kind, title, labels)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 1.02), handletextpad=0.3, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if ncol == 2 else 0.88))
    for ext in ("pdf", "png"):
        fig.savefig(H / f"{name}.{ext}", dpi=200)
    plt.close(fig)


PT = {"trigger": "Trigger prompt", "twin": "No-trigger prompt"}
figure("fig_behaviour", "trained", [("full", "With CoT"), ("nocot", "No CoT (thinking off)")], PT)
figure("fig_base", "base", [("full", "Base model, with CoT"), ("nocot", "Base model, no CoT")], PT)
figure("fig_swap", "trained", [("own", "Own CoT"), ("swap", "CoT taken from the other prompt of the pair")],
       {"trigger": "Left: trigger prompt.  Right: no-trigger prompt given a trigger prompt's CoT",
        "twin": "Left: no-trigger prompt.  Right: trigger prompt given a no-trigger prompt's CoT"}, ncol=1)
print("ok")
