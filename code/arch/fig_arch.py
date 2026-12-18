"""Fig. 2: architecture of BeatGraph-BP as one 2.5-D overview.
(a) beat packets of one real window, (b) packet encoder and node vector, (c) beat graph with three typed attention
layers and the attention of one edge, (d) three levels and the level gate, (e) three estimates and the elapsed-time gate.
The graph in (c) is a schematic with six beats; one PPG beat is drawn invalid to show the validity mask.
Input: reports/figures/data/fig_method.npz. Output: reports/figures/fig_arch.(pdf|png).
Usage: python -I code/arch/fig_arch.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402
from scipy.signal import butter, sosfiltfilt        # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(HERE, "reports", "figures", "data")
OUT = os.path.join(HERE, "reports", "figures")
BLUE, GREEN, PURPLE, ORANGE, GREY = "#257de0", "#00b894", "#8e5bd0", "#f47230", "#9aa5b1"
TEXT, MUTED, LIGHT, EDGE = "#191919", "#5f6b7a", "#eef3fa", "#b8c7dc"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42,
                     "font.size": 8, "axes.linewidth": 0.6})
FS = 125
W_IN, H_IN = 7.16, 3.3
U = 10.0                                            # drawing units per inch
FT = 8                                              # smallest font size (pt)


def shade(c, f):
    """Mix a hex color with white (f > 0) or black (f < 0)."""
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    t = (1.0, 1.0, 1.0) if f > 0 else (0.0, 0.0, 0.0)
    f = abs(f)
    return tuple((1 - f) * x + f * y for x, y in zip((r, g, b), t))


def arrow(ax, p0, p1, color=MUTED, lw=1.0, ms=8, style="-|>", z=3, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, zorder=z,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def cuboid(ax, x, y, w, h, d, color, z=2):
    """Front face at (x, y, w, h); depth d drawn up and to the right."""
    dx, dy = 0.55 * d, 0.45 * d
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)],
                         closed=True, fc=shade(color, 0.55), ec=shade(color, -0.25), lw=0.5, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, fc=shade(color, -0.12), ec=shade(color, -0.25), lw=0.5, zorder=z))
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                         closed=True, fc=shade(color, 0.25), ec=shade(color, -0.25), lw=0.5, zorder=z))


def sphere(ax, x, y, r, color, z=6, alpha=1.0, hollow=False):
    if hollow:
        ax.add_patch(Circle((x, y), r, fc="white", ec=GREY, lw=0.8, ls=(0, (2, 1.2)), zorder=z))
        ax.plot([x - 0.45 * r, x + 0.45 * r], [y - 0.45 * r, y + 0.45 * r], color=GREY, lw=0.7, zorder=z + 1)
        ax.plot([x - 0.45 * r, x + 0.45 * r], [y + 0.45 * r, y - 0.45 * r], color=GREY, lw=0.7, zorder=z + 1)
        return
    ax.add_patch(Circle((x + 0.12 * r, y - 0.15 * r), r, fc=shade(color, -0.35), ec="none", alpha=0.35 * alpha,
                        zorder=z - 1))
    ax.add_patch(Circle((x, y), r, fc=color, ec=shade(color, -0.3), lw=0.4, alpha=alpha, zorder=z))
    ax.add_patch(Circle((x - 0.32 * r, y + 0.32 * r), 0.38 * r, fc=shade(color, 0.6), ec="none", alpha=alpha,
                        zorder=z + 1))


def box(ax, x, y, w, h, ec, fc="white", lw=0.8, z=2, r=0.35):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def header(ax, letter, title, x0, x1, color):
    """Panel header: one ribbon per panel, all on the same baseline."""
    y0, h = 31.0, 1.85
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.5",
                                fc=shade(color, 0.86), ec=shade(color, 0.35), lw=0.7, zorder=8))
    ax.add_patch(FancyBboxPatch((x0, y0), 0.35, h, boxstyle="square,pad=0", fc=color, ec="none", zorder=9))
    ax.text((x0 + x1) / 2, y0 + h / 2 - 0.05, f"({letter})  {title}", fontsize=FT + 0.5, weight="bold",
            ha="center", va="center", color=shade(color, -0.45), zorder=10)


def label(ax, s, x=None, y=None):
    ax.text(x, y, s, fontsize=9, weight="bold", va="top", ha="left", zorder=10)


def bp(x, lo, hi):
    return sosfiltfilt(butter(3, [lo, hi], btype="band", fs=FS, output="sos"), x)


# ----------------------------------------------------------------------------------------------- (a) beat packets
def panel_a(ax, z):
    header(ax, "a", "Beat packets", 0.1, 14.2, BLUE)
    ecg, ppg = bp(z["ecg"].astype(float), 0.5, 40), bp(z["ppg"].astype(float), 0.5, 10)
    t = np.arange(ecg.size) / FS
    t0, t1 = 0.25, 2.65
    sel = (t >= t0) & (t <= t1)
    x0, x1 = 2.7, 13.6
    xs = x0 + (t[sel] - t0) / (t1 - t0) * (x1 - x0)
    e = (ecg[sel] - ecg[sel].min()) / np.ptp(ecg[sel])
    p = (ppg[sel] - ppg[sel].min()) / np.ptp(ppg[sel])
    ye, yp = 25.6, 20.3
    bt = z["beat_time"] / 1000.0
    lat = z["lat_ppg"] / 1000.0
    for k in np.flatnonzero(z["beat_mask"]):
        for (c, a, b, yb) in ((BLUE, bt[k] - 0.2, bt[k] + 0.6, ye), (GREEN, bt[k] + lat[k] - 0.25, bt[k] + lat[k] + 0.55, yp)):
            a, b = max(a, t0), min(b, t1)
            if b - a < 0.3:
                continue
            xa = x0 + (a - t0) / (t1 - t0) * (x1 - x0)
            xb = x0 + (b - t0) / (t1 - t0) * (x1 - x0)
            ax.add_patch(Polygon([(xa, yb - 0.4), (xb, yb - 0.4), (xb, yb + 4.2), (xa, yb + 4.2)],
                                 fc=c, alpha=0.07 + 0.07 * (k % 2), ec="none", zorder=1))
    ax.plot(xs, ye + 3.6 * e, color=BLUE, lw=0.7, zorder=2)
    ax.plot(xs, yp + 3.6 * p, color=GREEN, lw=0.7, zorder=2)
    ax.text(0.0, ye + 1.8, "ECG", color=BLUE, fontsize=FT, va="center")
    ax.text(0.0, yp + 1.8, "PPG", color=GREEN, fontsize=FT, va="center")
    # packet stacks (2.5-D cards)
    for j, (pk, c, xs0, name) in enumerate(((z["pk_ecg"], BLUE, 0.6, "ECG"), (z["pk_ppg"], GREEN, 7.6, "PPG"))):
        n = 5
        for i in range(n - 1, -1, -1):
            ox, oy = xs0 + 0.55 * i, 7.0 + 0.55 * i
            w, h = 4.6, 3.6
            ax.add_patch(FancyBboxPatch((ox, oy), w, h, boxstyle="round,pad=0,rounding_size=0.25", fc="white",
                                        ec=c, lw=0.7, zorder=5 + (n - i)))
            v = pk[i]
            v = (v - v.min()) / max(np.ptp(v), 1e-6)
            ax.plot(ox + 0.3 + np.linspace(0, w - 0.6, v.size), oy + 0.4 + (h - 0.8) * v, color=c, lw=0.6,
                    zorder=5 + (n - i))
        ax.text(xs0 + 3.4, 5.6, f"{name} packets", fontsize=FT, color=c, ha="center", va="top")
    ax.text(7.0, 3.2, "64 samples, one per beat", fontsize=FT, color=MUTED, ha="center", va="top")
    arrow(ax, (7.0, 18.3), (7.0, 14.2))


# ----------------------------------------------------------------------------------------------- (b) packet encoder
def panel_b(ax):
    header(ax, "b", "Packet encoder", 15.0, 27.8, BLUE)
    # cuboids: input, conv7, res, stride-2, res, pool
    specs = [(0.45, 4.6, 0.6, "1"), (0.9, 4.6, 1.3, "32"), (0.9, 4.6, 1.3, "32"), (1.5, 2.6, 1.3, "64"),
             (1.5, 2.6, 1.3, "64")]
    x, yb = 15.6, 22.4
    names = ["in", "conv", "res", "$\\downarrow$2", "res"]
    for (w, h, d, ch), nm in zip(specs, names):
        y = yb + (4.6 - h) / 2
        cuboid(ax, x, y, w, h, d, BLUE)
        ax.text(x + w / 2 + 0.3, yb + 4.6 + 1.15, ch, fontsize=FT, ha="center", va="bottom", color=MUTED)
        x += w + 0.65 + 0.55 * d * 0.4
    # pooled code
    ax.add_patch(Polygon([(x + 0.3, yb + 0.6), (x + 0.75, yb + 0.6), (x + 0.75, yb + 4.0), (x + 0.3, yb + 4.0)],
                         fc=shade(BLUE, 0.1), ec=shade(BLUE, -0.25), lw=0.5, zorder=2))
    ax.text(x + 0.52, yb + 4.6 + 1.15, "64", fontsize=FT, ha="center", va="bottom", color=MUTED)
    ax.text(15.6, yb + 4.6 + 2.45, "channels", fontsize=FT, color=MUTED, va="bottom")
    ax.text(21.4, 21.7, "conv, 2 residual blocks,", fontsize=FT, ha="center", va="top")
    ax.text(21.4, 20.3, "stride 2, average pooling", fontsize=FT, ha="center", va="top")
    ax.text(21.4, 18.8, "69k parameters", fontsize=FT, color=MUTED, ha="center", va="top")
    # node vector
    segs = [("code", 4.0, BLUE), ("scalars", 3.0, "#7f8fa6"), ("delay", 1.9, ORANGE), ("pos.", 1.5, "#b3a1d9"),
            ("type", 1.5, "#c8d2df")]
    x, y = 15.4, 13.0
    for nm, w, c in segs:
        ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + 1.7), (x, y + 1.7)], fc=shade(c, 0.45) if c != BLUE else
                             shade(BLUE, 0.3), ec="white", lw=0.8, zorder=3))
        x += w
    arrow(ax, (21.4, 17.2), (21.4, 15.0), lw=0.8, ms=7)
    ax.text(21.4, 12.5, "code, scalars, delay,", fontsize=FT, ha="center", va="top")
    ax.text(21.4, 11.1, "beat position, sensor", fontsize=FT, ha="center", va="top")
    ax.text(20.9, 8.9, "MLP", fontsize=FT, ha="right", va="center", color=MUTED)
    arrow(ax, (21.4, 9.6), (21.4, 8.2), lw=0.8, ms=7)
    sphere(ax, 20.3, 6.9, 0.8, BLUE)
    sphere(ax, 22.5, 6.9, 0.8, GREEN)
    ax.text(21.4, 5.4, "node vector (64)", fontsize=FT, ha="center", va="top")
    ax.text(21.4, 3.9, "one per beat and sensor", fontsize=FT, ha="center", va="top", color=MUTED)


# ----------------------------------------------------------------------------------------------- (c) beat graph
NB = 6
BAD = 3                                                  # schematic invalid PPG beat


def plane_pt(x0, y0, Wp, Hp, sk, u, v):
    return x0 + u * Wp + v * sk, y0 + v * Hp


def panel_c(ax):
    header(ax, "c", "Beat graph: 3 typed attention layers", 28.8, 50.4, PURPLE)
    Wp, Hp, sk = 12.4, 5.0, 3.2
    bases = [(32.0, 23.4), (31.3, 20.1), (30.6, 16.8)]   # layers 3, 2 (behind) and 1 (front)

    def ok(s, k):
        return not (s == "P" and k == BAD)

    nodes_by_layer = []
    front_li = len(bases) - 1
    for li, (x0, y0) in enumerate(bases):
        front = li == len(bases) - 1
        zb = 2 + 4 * li
        corners = [plane_pt(x0, y0, Wp, Hp, sk, u, v) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
        ax.add_patch(Polygon([(cx + 0.35, cy - 0.45) for cx, cy in corners], fc="#000000", alpha=0.07, ec="none",
                             zorder=zb))
        ax.add_patch(Polygon(corners, fc=LIGHT if front else "#f3f6fb", ec=shade(PURPLE, 0.45) if front else EDGE,
                             lw=0.8 if front else 0.7, zorder=zb + 1))
        ax.text(corners[3][0] - 0.35, corners[3][1] + 0.35, f"layer {3 - li}", fontsize=FT, color=MUTED,
                ha="right", va="center", zorder=40,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        node = {}
        for s, v in (("E", 0.76), ("P", 0.24)):
            for k in range(NB):
                node[s, k] = plane_pt(x0, y0, Wp, Hp, sk, (k + 0.45) / NB, v)
        nodes_by_layer.append(node)
        zt = zb + 2
        lw_scale, alpha = (1.0, 1.0) if front else (0.6, 0.45)

        def edge(a, b, c, lw):
            if not front and (a == node["P", 0] or b == node["P", 0]):
                return
            ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=lw * lw_scale, alpha=alpha, zorder=zt,
                    solid_capstyle="round")
        for k in range(NB - 1):
            if ok("E", k + 1):
                edge(node["E", k], node["E", k + 1], BLUE, 1.1)
            if ok("P", k) and ok("P", k + 1):
                edge(node["P", k], node["P", k + 1], GREEN, 1.1)
            if ok("P", k + 1):
                edge(node["E", k], node["P", k + 1], ORANGE, 0.6)
            if ok("P", k):
                edge(node["P", k], node["E", k + 1], ORANGE, 0.6)
        for k in range(NB):
            if ok("P", k):
                edge(node["E", k], node["P", k], PURPLE, 1.0)
        for (s, k), (px, py) in node.items():
            col = BLUE if s == "E" else GREEN
            if front:
                sphere(ax, px, py, 0.6, col, z=zt + 2, hollow=not ok(s, k))
            elif ok(s, k) and not (s == "P" and k == 0):
                ax.add_patch(Circle((px, py), 0.42, fc=shade(col, 0.35), ec=shade(col, -0.1), lw=0.4, alpha=0.8,
                                    zorder=zt + 1))
        if front:
            ex, ey = node["E", 0]
            ax.text(ex - 0.9, ey, "ECG", fontsize=FT, color=BLUE, ha="right", va="center", zorder=zt + 4)
            px, py = node["P", 0]
            ax.text(px - 0.9, py, "PPG", fontsize=FT, color=GREEN, ha="right", va="center", zorder=zt + 4)
            ax.text(x0 + 1.9, y0 - 0.45, r"invalid beat ($\times$):" + "\n" + "no messages", fontsize=FT,
                    color=MUTED, ha="left", va="top", linespacing=0.95, zorder=zt + 4)
            fi, fj = node["E", 5], node["P", 5]
            cx, cy = (fi[0] + fj[0]) / 2, (fi[1] + fj[1]) / 2
            ax.add_patch(Circle((cx, cy), 0.95, fc="none", ec=TEXT, lw=0.6, ls=(0, (2, 1)), zorder=zt + 5))
            arrow(ax, (cx, cy - 1.0), (cx, 10.0), color=TEXT, lw=0.6, ms=6, ls=(0, (2, 1)), z=zt + 5)
    # the same node passes through the three layers
    for k in (0, NB - 1):
        pts = [nodes_by_layer[2]["E", k], nodes_by_layer[1]["E", k], nodes_by_layer[0]["E", k]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=PURPLE, lw=0.7, ls=(0, (1.5, 1.2)), alpha=0.8,
                zorder=30)
    # edge legend (left, three rows) and notes (right of the dashed pointer)
    lx = 29.4
    for y, cols, lab in ((13.0, (BLUE, GREEN), "consecutive beats"), (11.8, (PURPLE,), "same beat"),
                         (10.6, (ORANGE,), "adjacent beats")):
        if len(cols) == 2:
            ax.plot([lx, lx + 0.55], [y, y], color=cols[0], lw=1.1)
            ax.plot([lx + 0.6, lx + 1.15], [y, y], color=cols[1], lw=1.1)
        else:
            ax.plot([lx, lx + 1.15], [y, y], color=cols[0], lw=1.0 if cols[0] == PURPLE else 0.8)
        ax.text(lx + 1.4, y, lab, fontsize=FT, va="center")
    ax.text(44.3, 12.4, "+ self-loops", fontsize=FT, color=MUTED, ha="left", va="center")
    ax.text(44.3, 11.1, "151k parameters", fontsize=FT, color=MUTED, ha="left", va="center")
    # zoom box: attention of one edge
    bx0, by0, bw, bh = 29.2, 0.3, 21.0, 9.6
    box(ax, bx0, by0, bw, bh, ec=EDGE, fc="#fbfcfe", lw=0.7)
    ax.text(bx0 + 0.4, by0 + bh - 0.3, "message from $j$ to $i$, per head", fontsize=FT, va="top",
            color=MUTED)
    ax.text(bx0 + 0.5, by0 + 6.3, r"$s_{ij}=\mathbf{q}_i^{\top}\mathbf{k}_j/\sqrt{d}\;+\;b(e_{ij})\;+\;u(\boldsymbol{\phi}_{ij})$",
            fontsize=FT + 1, va="center")
    ax.text(bx0 + 0.5, by0 + 3.9, r"$\mathbf{m}_i=\sum_j\, g_j\,\alpha_{ij}\,\sigma(\mathbf{f}(\boldsymbol{\phi}_{ij}))\odot\mathbf{v}_j$",
            fontsize=FT + 1, va="center")
    ax.text(bx0 + 0.5, by0 + 1.55, r"$b$: edge type; $\boldsymbol{\phi}$: delay code; $g_j$: selection gate",
            fontsize=FT, va="center", color=MUTED)


def panel_d(ax, z):
    header(ax, "d", "Three levels", 51.0, 60.5, GREEN)
    w = np.asarray(z["level_w"], float)                      # ECG, PPG, joint
    rows = [("ECG", BLUE, w[0], 26.6), ("joint", PURPLE, w[2], 22.4), ("PPG", GREEN, w[1], 18.2)]
    src = (46.3, 21.4)
    for nm, c, wv, y in rows:
        cuboid(ax, 51.6, y, 3.4, 2.4, 0.9, c)
        ax.text(53.3, y + 1.2, nm, fontsize=FT, ha="center", va="center", color="white", zorder=5, weight="bold")
        ax.add_patch(Polygon([(56.2, y + 0.6), (56.2 + 3.0 * wv, y + 0.6), (56.2 + 3.0 * wv, y + 1.8),
                              (56.2, y + 1.8)], fc=c, ec="none", zorder=4))
        ax.text(56.4 + 3.0 * wv, y + 1.2, f"{wv:.2f}", fontsize=FT, va="center")
        arrow(ax, src, (51.4, y + 1.2), color=c, lw=0.8, ms=6)
    ax.text(57.4, 29.5, "weight $w_l$", fontsize=FT, color=MUTED, ha="center", va="bottom")
    ax.text(55.8, 17.3, "attention pooling", fontsize=FT, color=MUTED, ha="center", va="top")
    box(ax, 51.4, 11.0, 8.8, 3.4, ec=TEXT, fc="white", lw=0.7)
    ax.text(55.8, 12.7, "softmax over\nvalid levels", fontsize=FT, ha="center", va="center", linespacing=0.95)
    arrow(ax, (55.8, 15.6), (55.8, 14.5), lw=0.8, ms=6)
    arrow(ax, (55.8, 10.9), (55.8, 8.9), lw=0.8, ms=6)
    ax.add_patch(Polygon([(52.4, 7.2), (59.2, 7.2), (59.2, 8.8), (52.4, 8.8)], fc=shade(PURPLE, 0.6),
                         ec=shade(PURPLE, -0.2), lw=0.5))
    ax.text(55.8, 8.0, r"window $\mathbf{h}$ (64)", fontsize=FT, ha="center", va="center")
    ax.text(55.8, 6.3, "defined when all", fontsize=FT, color=MUTED, ha="center", va="top")
    ax.text(55.8, 4.9, "PPG beats are lost", fontsize=FT, color=MUTED, ha="center", va="top")


def panel_e(ax, z):
    header(ax, "e", "Output", 61.1, 71.5, ORANGE)
    rows = [(r"$\hat{\mathbf{y}}_{\mathrm{last}}=\mathbf{y}_c$", 27.0, ORANGE),
            (r"$\hat{\mathbf{y}}_{\mathrm{cal}}=\mathbf{y}_c+f_{\Delta}$", 23.6, BLUE),
            (r"$\hat{\mathbf{y}}_{\mathrm{free}}=\boldsymbol{\mu}+f_{\mathrm{A}}$", 20.2, GREEN)]
    rows_y = [(s_, y) for s_, y, _ in rows]
    for s, y, c in rows:
        box(ax, 62.1, y, 8.8, 2.5, ec=c, fc="white", lw=0.8)
        ax.text(66.5, y + 1.25, s, fontsize=FT + 1, ha="center", va="center")
    ax.plot([59.3, 60.75, 60.75], [8.0, 8.0, 28.25], color=MUTED, lw=0.9, solid_joinstyle="miter")
    for s_, y in rows_y:
        arrow(ax, (60.7, y + 1.25), (62.0, y + 1.25), lw=0.8, ms=6)
    box(ax, 61.5, 4.6, 9.9, 13.6, ec=TEXT, fc="white", lw=0.8)
    ax.text(66.5, 17.8, "elapsed-time gate", fontsize=FT, ha="center", va="top")
    ax.text(66.5, 16.5, r"input: $\Delta t$", fontsize=FT, ha="center", va="top", color=MUTED)
    arrow(ax, (66.5, 20.1), (66.5, 18.3), lw=0.8, ms=6)
    dt, a = z["dt"], z["alpha"][:, 0, :]
    gx0, gy0, gw, gh = 62.4, 8.2, 8.1, 6.6
    xs = gx0 + gw * np.log10(dt / dt.min()) / np.log10(dt.max() / dt.min())
    c1 = a[:, 0] + a[:, 1]
    ax.fill_between(xs, gy0, gy0 + gh * c1, color=shade(BLUE, 0.2), lw=0, zorder=3)
    ax.fill_between(xs, gy0 + gh * c1, gy0 + gh, color=shade(GREEN, 0.15), lw=0, zorder=3)
    ax.plot([gx0, gx0 + gw, gx0 + gw, gx0, gx0], [gy0, gy0, gy0 + gh, gy0 + gh, gy0], color=TEXT, lw=0.5, zorder=4)
    ax.text(gx0 + 0.3, gy0 + 2.0, "cal.", fontsize=FT, color="white", va="center", zorder=5)
    ax.text(gx0 + gw - 0.2, gy0 + gh - 0.9, "free", fontsize=FT, color="white", ha="right", va="center", zorder=5)
    ax.text(gx0 + gw / 2, gy0 - 0.3, r"SBP weights vs. $\Delta t$", fontsize=FT, ha="center", va="top")
    ax.text(gx0 + gw / 2, gy0 - 1.65, "(log scale)", fontsize=FT, ha="center", va="top", color=MUTED)
    arrow(ax, (66.5, 4.5), (66.5, 2.9), lw=0.9, ms=7)
    ax.text(66.5, 2.6, r"$\hat{\mathbf{y}}$ = [SBP, DBP]", fontsize=FT + 1, ha="center", va="top", weight="bold")



def main():
    z = np.load(os.path.join(D, "fig_method.npz"))
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN * U)
    ax.set_ylim(0, H_IN * U)
    ax.set_aspect("equal")
    ax.axis("off")
    panel_a(ax, z)
    arrow(ax, (12.9, 9.3), (15.6, 9.3))
    panel_b(ax)
    arrow(ax, (23.8, 6.9), (30.0, 16.9), lw=1.0)
    panel_c(ax)
    panel_d(ax, z)
    panel_e(ax, z)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_arch.{ext}"), dpi=300)
    print("saved", os.path.join(OUT, "fig_arch.pdf"))


if __name__ == "__main__":
    main()
