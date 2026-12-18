"""Fig. 3 of the paper: SBP MAE against the nominal artifact budget (clean, 10%, 25%),
dropout and motion in separate panels, CalFree, cuff every 30 min, seed 0. The slope of each line is the increase
over the clean signal. Values: full-precision means over persons from the stored per-person errors (as Tables S4, S5).
Input: reports/protocol/robustness_calfree.json. Output: reports/figures/fig_robust.(pdf|png) and data json.
Usage: python -I code/arch/fig_robust.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe                 # noqa: E402
import matplotlib.pyplot as plt                     # noqa: E402
import matplotlib.transforms as mtr                 # noqa: E402
import numpy as np                                  # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(HERE, "reports", "protocol")
OUT = os.path.join(HERE, "reports", "figures")
TEXT, MUTED, GRID = "#191919", "#5f6b7a", "#e4e7ec"
ORANGE, PURPLE = "#f47230", "#8e5bd0"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
FT = 8
MODELS = [("f_graph_s0", "BeatGraph-BP", "#257de0"), ("f_xres_ppg_s0", "XResNet1d50-P", "#f47230"),
          ("f_xres_ecgppg_s0", "XResNet1d50-EP", "#00b894"), ("f_xres101_s0", "XResNet1d101-P", "#f2a600"),
          ("f_papagei_s0", "PaPaGei-S", "#ee7fac"), ("f_trees_s0", "LightGBM trees", "#008a17")]
LEVELS = [("clean_0.0", "clean"), ("{k}_0.1", "10%"), ("{k}_0.25", "25%")]


def shade(c, f):
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    t = (1.0, 1.0, 1.0) if f > 0 else (0.0, 0.0, 0.0)
    f = abs(f)
    return tuple((1 - f) * x + f * y for x, y in zip((r, g, b), t))


def header(fig, ax, text, color):
    bb = ax.get_position()
    hx = fig.add_axes([bb.x0, bb.y1 + 0.02, bb.width, 0.075])
    hx.set_xlim(0, 1)
    hx.set_ylim(0, 1)
    hx.axis("off")
    hx.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.18", fc=shade(color, 0.86),
                                ec=shade(color, 0.35), lw=0.7, mutation_aspect=0.35))
    hx.add_patch(Rectangle((0, 0), 0.025, 1, fc=color, ec="none"))
    hx.text(0.5, 0.46, text, fontsize=FT + 0.5, weight="bold", ha="center", va="center", color=shade(color, -0.45))


def balls(ax, xs, ys, color, s, edge, lw):
    fig = ax.figure
    r = np.sqrt(s) / 2
    off = lambda dx, dy: ax.transData + mtr.ScaledTranslation(dx / 72, dy / 72, fig.dpi_scale_trans)  # noqa: E731
    ax.scatter(xs, ys, s=s, color="#000000", alpha=0.16, lw=0, transform=off(0.25 * r, -0.3 * r), zorder=6)
    ax.scatter(xs, ys, s=s, color=color, edgecolor=edge, lw=lw, zorder=7)
    ax.scatter(xs, ys, s=s * 0.16, color=shade(color, 0.65), lw=0, transform=off(-0.3 * r, 0.3 * r), zorder=8)


def main():
    r = json.load(open(os.path.join(R, "robustness_calfree.json")))
    fig = plt.figure(figsize=(3.5, 2.75))
    data = {}
    axes = []
    for j, (kind, title, pc) in enumerate([("dropout", "(a)  Dropout", ORANGE), ("motion", "(b)  Motion", PURPLE)]):
        ax = fig.add_axes([0.13 + j * 0.445, 0.315, 0.4, 0.53])
        axes.append(ax)
        x = np.arange(3)
        for key, name, col in MODELS[::-1]:
            raw = r["raw"][key]
            ys = [float(np.mean(list(raw[c.format(k=kind)]["30"].values()))) for c, _ in LEVELS]
            ks = sorted(set(raw["clean_0.0"]["30"]) & set(raw[f"{kind}_0.25"]["30"]))
            inc = float(np.mean([raw[f"{kind}_0.25"]["30"][k] - raw["clean_0.0"]["30"][k] for k in ks]))
            data[f"{key}|{kind}"] = {"clean": round(ys[0], 4), "nominal_10": round(ys[1], 4),
                                     "nominal_25": round(ys[2], 4), "increase_25": round(inc, 4)}
            ours = key == "f_graph_s0"
            lw = 2.4 if ours else 1.3
            effects = [pe.SimpleLineShadow(offset=(1.2, -1.2), alpha=0.18), pe.Normal()] if ours else \
                [pe.SimpleLineShadow(offset=(0.8, -0.8), alpha=0.1), pe.Normal()]
            ax.plot(x, ys, color=col, lw=lw, zorder=5 if ours else 4, path_effects=effects, solid_capstyle="round")
            balls(ax, x, ys, col, 34 if ours else 20, TEXT if ours else shade(col, -0.3), 0.7 if ours else 0.4)
            if ours:
                ax.text(2.13, ys[2] - 0.05, f"+{inc:.2f}", fontsize=FT, weight="bold", color=shade(col, -0.25),
                        ha="left", va="center")
        ax.set_xlim(-0.25, 2.55)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in LEVELS], fontsize=FT)
        ax.set_ylim(6.5, 9.75)
        ax.set_yticks([7, 8, 9])
        if j == 0:
            ax.set_ylabel("SBP MAE (mmHg)", fontsize=FT, labelpad=2)
        else:
            ax.set_yticklabels([])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=FT, length=2.5, width=0.6, color=MUTED)
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_facecolor("#fbfcfe")
        header(fig, ax, title, pc)
    fig.text(0.545, 0.207, "Nominal artifact budget", fontsize=FT, ha="center")
    h = [Line2D([], [], color=col, lw=2.2 if key == "f_graph_s0" else 1.3, marker="o", ms=4 if key == "f_graph_s0" else 3.2,
                mec=TEXT if key == "f_graph_s0" else shade(col, -0.3), mew=0.5, label=name) for key, name, col in MODELS]
    leg = fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.53, 0.005), ncol=3, frameon=False,
                     fontsize=FT, handlelength=1.7, columnspacing=0.9, handletextpad=0.4)
    leg.get_texts()[0].set_fontweight("bold")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_robust.{ext}"), dpi=300)
    json.dump(data, open(os.path.join(OUT, "data", "fig_robust.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
