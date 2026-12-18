"""Supplementary Fig. S1: the synthetic PPG artifacts of the degradation test, on one window of the example person
of Fig. 1 (reporting half). The corrupted signals are produced by robustness_eval.corrupt() with the seed rule of the
evaluation, so they are the signals that the models received.
Output: reports/figures/fig_s1_artifacts.(pdf|png) and data/fig_s1_artifacts.json (realized shares).
Usage: python -I code/arch/fig_s1_artifacts.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness_eval import FS, SRC, corrupt          # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "reports", "figures")
BLUE, GREEN, ORANGE, PURPLE, RED = "#257de0", "#00b894", "#f47230", "#8e5bd0", "#d64545"
TEXT, MUTED, GRID = "#191919", "#5f6b7a", "#e4e7ec"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
FT = 8
PERSON = "p002223"                                       # example person of Fig. 1 (fig_chain_choice.json)
T_MIN = 10.0                                             # first window that starts at least 10 min after the start


def shade(c, f):
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    t = (1.0, 1.0, 1.0) if f > 0 else (0.0, 0.0, 0.0)
    f = abs(f)
    return tuple((1 - f) * x + f * y for x, y in zip((r, g, b), t))


def header(ax, text, color):
    ax.add_patch(FancyBboxPatch((0.0, 1.03), 1.0, 0.2, boxstyle="round,pad=0,rounding_size=0.04",
                                transform=ax.transAxes, fc=shade(color, 0.86), ec=shade(color, 0.35), lw=0.7,
                                clip_on=False, zorder=5, mutation_aspect=0.3))
    ax.add_patch(Rectangle((0.0, 1.03), 0.012, 0.2, transform=ax.transAxes, fc=color, ec="none", clip_on=False,
                           zorder=6))
    ax.text(0.5, 1.13, text, transform=ax.transAxes, fontsize=FT + 0.5, weight="bold", ha="center", va="center",
            color=shade(color, -0.45), zorder=7)


def main():
    z = np.load(os.path.join(SRC, PERSON + ".npz"), allow_pickle=False)
    T = z["T"].astype(np.float64)
    w = int(np.flatnonzero(T >= T.min() + T_MIN * 60.0)[0])
    clean = z["ppg"][w].astype(np.float32)
    t = np.arange(clean.size) / FS
    ref = float(z["sbp"][w])
    out = {"person": PERSON, "window": w, "t_min": round((T[w] - T.min()) / 60.0, 2), "ref_sbp": round(ref, 1)}
    panels = [("dropout", 0.10, "Dropout, nominal 10%"), ("dropout", 0.25, "Dropout, nominal 25%"),
              ("motion", 0.10, "Motion, nominal 10%"), ("motion", 0.25, "Motion, nominal 25%")]
    fig = plt.figure(figsize=(7.16, 3.2))
    # clean window
    ax0 = fig.add_axes([0.065, 0.70, 0.925, 0.2])
    ax0.plot(t, clean, color=GREEN, lw=0.8)
    header(ax0, "Clean PPG window (input of every model)", GREEN)
    cols = [(0.065, 0.415), (0.545, 0.415), (0.065, 0.13), (0.545, 0.13)]
    axes = [ax0]
    for (kind, frac, title), (x0, y0) in zip(panels, cols):
        seed = int(PERSON[1:]) * 1000 + int(round(frac * 100)) + (500 if kind == "dropout" else 0)
        bad = corrupt(z["ppg"], T, kind, frac, seed)[w]
        hit = np.abs(bad - clean) > 1e-6
        share = float(hit.mean())
        out[f"{kind}_{int(frac * 100)}_realized_share"] = round(share, 3)
        ax = fig.add_axes([x0, y0, 0.445, 0.18])
        c = ORANGE if kind == "dropout" else PURPLE
        edges = np.flatnonzero(np.diff(np.r_[0, hit.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(t[a], t[min(b, t.size - 1)], color=c, alpha=0.12, lw=0)
        ax.plot(t, clean, color="#9aa5b1", lw=0.6, ls=(0, (2, 1.2)))
        ax.plot(t, bad, color=c, lw=0.8)
        header(ax, f"{title}: {100 * share:.0f}% of the window affected", c)
        axes.append(ax)
    for i, ax in enumerate(axes):
        ax.set_xlim(0, 10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=FT, length=2.5, width=0.6, color=MUTED)
        ax.set_yticks([])
        ax.grid(True, axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_facecolor("#fbfcfe")
        if i >= 3:
            ax.set_xlabel("Time in the window (s)", fontsize=FT, labelpad=1.5)
        else:
            ax.set_xticklabels([])
        if i in (0, 1, 3):
            ax.set_ylabel("PPG (a.u.)", fontsize=FT, labelpad=2)
    lo = min(a.get_ylim()[0] for a in axes[1:])
    hi = max(a.get_ylim()[1] for a in axes[1:])
    for a in axes[1:]:
        a.set_ylim(lo, hi)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_s1_artifacts.{ext}"), dpi=300)
    json.dump(out, open(os.path.join(OUT, "data", "fig_s1_artifacts.json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
