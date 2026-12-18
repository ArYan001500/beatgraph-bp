"""Fig. 4 of the paper: on-device cost on one core of a Raspberry Pi 4, in the 2.5-D style of Fig. 2.
(a) SBP MAE in MIMIC-III (cuff every 120 min, mean of three seeds) against the parameter count;
(b) time per 10-s window (median network time with ONNX Runtime FP32 plus median input preparation).
Values: MAE from reports/protocol/compare_graph_vs_<model>_mimic.json; device values as in fig_journal.DEVICE
(reports/cost/pi4). Output: reports/figures/fig_device.(pdf|png).
Usage: python -I code/arch/fig_device.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import matplotlib.transforms as mtr                 # noqa: E402
import numpy as np                                  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_journal import DEVICE  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(HERE, "reports", "protocol")
OUT = os.path.join(HERE, "reports", "figures")
TEXT, MUTED, GRID = "#191919", "#5f6b7a", "#e4e7ec"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
FT = 8
MODELS = [("graph", "BeatGraph-BP", "Ours", "#257de0"), ("xres_ppg", "XResNet1d50-P", "X50-P", "#f47230"),
          ("xres_ecgppg", "XResNet1d50-EP", "X50-EP", "#00b894"), ("xres101", "XResNet1d101-P", "X101-P", "#f2a600"),
          ("papagei", "PaPaGei-S", "PaPaGei", "#ee7fac")]


def shade(c, f):
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    t = (1.0, 1.0, 1.0) if f > 0 else (0.0, 0.0, 0.0)
    f = abs(f)
    return tuple((1 - f) * x + f * y for x, y in zip((r, g, b), t))


def header(fig, letter, title, x0, x1, color, y0=0.885, h=0.095):
    ax = fig.add_axes([x0, y0, x1 - x0, h])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.25", fc=shade(color, 0.86),
                                ec=shade(color, 0.35), lw=0.7, mutation_aspect=1 / ((x1 - x0) * 3.5 / (h * 2.6))))
    ax.add_patch(plt.Rectangle((0, 0), 0.018, 1, fc=color, ec="none"))
    ax.text(0.5, 0.47, f"({letter})  {title}", fontsize=FT + 0.5, weight="bold", ha="center", va="center",
            color=shade(color, -0.45))


def mae_mimic120(k):
    if k == "graph":
        d = json.load(open(os.path.join(R, "compare_graph_vs_xres_ppg_mimic.json")))
        return d["schedules"]["120"]["mae_a"][0]
    d = json.load(open(os.path.join(R, f"compare_graph_vs_{k}_mimic.json")))
    return d["schedules"]["120"]["mae_b"][0]


def sphere(ax, x, y, s, color, z=4, edge=False):
    """Glossy sphere marker of area s (points^2) at data (x, y)."""
    fig = ax.figure
    r = np.sqrt(s) / 2
    off = lambda dx, dy: ax.transData + mtr.ScaledTranslation(dx / 72, dy / 72, fig.dpi_scale_trans)  # noqa: E731
    ax.scatter([x], [y], s=s, color=shade(color, -0.4), alpha=0.25, lw=0, transform=off(0.18 * r, -0.22 * r), zorder=z - 1)
    ax.scatter([x], [y], s=s, color=color, edgecolor=TEXT if edge else shade(color, -0.3), lw=0.9 if edge else 0.4,
               zorder=z)
    ax.scatter([x], [y], s=s * 0.16, color=shade(color, 0.65), lw=0, transform=off(-0.33 * r, 0.33 * r), zorder=z + 1)


def cuboid(ax, x, y, w, h, dx, dy, color, z=3, hatch=None):
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)], closed=True,
                         fc=shade(color, 0.5), ec=shade(color, -0.25), lw=0.5, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], closed=True,
                         fc=shade(color, -0.15), ec=shade(color, -0.25), lw=0.5, zorder=z))
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True,
                         fc=shade(color, 0.72) if hatch else color, ec=shade(color, -0.25), lw=0.5,
                         hatch=hatch, zorder=z))


def main():
    fig = plt.figure(figsize=(3.5, 2.6))
    # (a) error against size
    header(fig, "a", "Error vs. size", 0.02, 0.495, "#257de0")
    a = fig.add_axes([0.15, 0.17, 0.33, 0.66])
    lab_off = {"graph": (0.355, 9.6, "left"), "xres_ppg": (0.93, 9.80, "center"),
               "xres_ecgppg": (0.93, 10.51, "center"), "xres101": (1.85, 10.07, "center"),
               "papagei": (4.4, 10.36, "center")}
    data = {}
    for k, name, short, col in MODELS:
        v = mae_mimic120(k)
        data[k] = v
        sphere(a, DEVICE[k]["params_M"], v, 150 if k == "graph" else 90, col, edge=k == "graph")
        xx, yy, ha = lab_off[k]
        a.text(xx, yy, short if k != "graph" else name, fontsize=FT, ha=ha, va="center", color=TEXT,
               weight="bold" if k == "graph" else "normal")
    a.set_xscale("log")
    a.set_xlim(0.2, 9)
    a.set_xticks([0.3, 1, 3])
    a.set_xticklabels(["0.3", "1", "3"])
    a.minorticks_off()
    a.set_ylim(9.5, 10.65)
    a.set_yticks([9.6, 9.9, 10.2, 10.5])
    a.set_xlabel("Parameters (millions)", fontsize=FT, labelpad=1.5)
    a.set_ylabel("SBP MAE, MIMIC-III (mmHg)", fontsize=FT, labelpad=2)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(labelsize=FT, length=2.5, width=0.6, color=MUTED)
    a.grid(True, color=GRID, lw=0.5)
    a.set_axisbelow(True)
    a.set_facecolor("#fbfcfe")
    # (b) time per window, 2.5-D bars
    header(fig, "b", "Time per window", 0.515, 0.985, "#f47230")
    b = fig.add_axes([0.6, 0.17, 0.39, 0.66])
    dx, dy, w = 0.16, 2.2, 0.56
    for i, (k, name, short, col) in enumerate(MODELS):
        net, prep = DEVICE[k]["net_ms"], DEVICE[k]["prep_ms"]
        x = i - w / 2
        b.add_patch(Polygon([(x + 0.06, 0), (x + w + dx + 0.06, 0), (x + w + dx + 0.06, -0.8), (x + 0.06, -0.8)],
                            fc="#000000", alpha=0.06, ec="none", zorder=2))
        cuboid(b, x, 0, w, net, dx, dy, col, z=3 + i)
        if prep > 0.5:
            cuboid(b, x, net, w, prep, dx, dy, col, z=4 + i, hatch="////")
        tot = net + prep
        b.text(i + dx / 2, tot + dy + 1.0, f"{tot:.1f}", fontsize=FT, ha="center", va="bottom",
               weight="bold" if k == "graph" else "normal")
    b.set_xlim(-0.6, len(MODELS) - 0.3)
    b.set_ylim(0, 74)
    b.set_xticks(range(len(MODELS)))
    b.set_xticklabels([m[2] for m in MODELS], rotation=35, ha="right", rotation_mode="anchor", fontsize=FT)
    b.set_yticks([0, 20, 40, 60])
    b.set_ylabel("ms per 10-s window", fontsize=FT, labelpad=2)
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    b.tick_params(labelsize=FT, length=2.5, width=0.6, color=MUTED)
    b.grid(True, axis="y", color=GRID, lw=0.5)
    b.set_axisbelow(True)
    b.set_facecolor("#fbfcfe")
    h = [plt.Rectangle((0, 0), 1, 1, fc="#7f8fa6"), plt.Rectangle((0, 0), 1, 1, fc="white", ec="#7f8fa6", hatch="////")]
    b.legend(h, ["network", "preparation"], loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=FT, columnspacing=0.8,
             frameon=False, ncol=2, handlelength=1.0, handletextpad=0.3, borderaxespad=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_device.{ext}"), dpi=300)
    json.dump({k: {"mae_mimic_120": round(v, 3), **DEVICE[k]} for k, v in data.items()},
              open(os.path.join(OUT, "data", "fig_device.json"), "w"), indent=1)
    print("saved", os.path.join(OUT, "fig_device.pdf"))


if __name__ == "__main__":
    main()
