"""Fig. 1: measurement chain (a) and one example recording (b), compact two-column layout (frameless panels, no data-set row).
(a) sensors and reference, signals with the influence quantities (PPG dropout, motion), the estimating device, the output,
and the three test settings; (b) reference SBP, device estimate, and cuff readings every 30 min for the person chosen
by the fixed rule of the supplementary material.
Input: reports/figures/data/fig_chain.npz, fig_chain_choice.json, photo/pi4.png. Output: reports/figures/fig_chain.(pdf|png).
Usage: python -I code/arch/fig_chain.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(HERE, "reports", "figures", "data")
OUT = os.path.join(HERE, "reports", "figures")
BLUE, ORANGE, GREEN, RED, PURPLE = "#257de0", "#f47230", "#00b894", "#d64545", "#8e5bd0"
TEXT, MUTED, LIGHT, EDGE = "#191919", "#5f6b7a", "#f4f7fb", "#c9d5e4"
SKIN, SKIN_E, CLOTH, CLOTH_E = "#f3d9c6", "#9a7a66", "#cdd9ea", "#7f93b0"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
FT = 8
W_IN, H_IN = 7.16, 2.40
SC = 0.85   # scale of the drawings of panel (a); text stays at 8 pt
U = 10.0


def shade(c, f):
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    t = (1.0, 1.0, 1.0) if f > 0 else (0.0, 0.0, 0.0)
    f = abs(f)
    return tuple((1 - f) * x + f * y for x, y in zip((r, g, b), t))


def arrow(ax, p0, p1, color=MUTED, lw=1.2, ms=10, z=3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, zorder=z,
                                 shrinkA=0, shrinkB=0))


def card(ax, x0, x1, y0, y1, letter, title, color, first=False):
    lab = f"({letter})  {title}" if letter else title
    ax.text((x0 + x1) / 2 if not letter or title != "Example recording" else x0 + 0.3, y1 - 0.9, lab, fontsize=FT + 0.5, weight="bold",
            ha="center" if not letter or title != "Example recording" else "left", va="center", color=shade(color, -0.45), zorder=5)
    return


# ------------------------------------------------------------------------------------------------ person
def person(ax, x, y, s=10.0):
    """Seated person seen from the front, right arm stretched out; ECG, finger PPG, cuff, arterial reference."""
    z = 5
    ax.add_patch(Circle((x, y + 0.78 * s), 0.12 * s, fc=SKIN, ec=SKIN_E, lw=0.7, zorder=z))
    ax.add_patch(FancyBboxPatch((x - 0.17 * s, y + 0.12 * s), 0.34 * s, 0.5 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.09 * s}", fc=CLOTH, ec=CLOTH_E, lw=0.7,
                                zorder=z))
    ax.add_patch(Polygon([[x + 0.15 * s, y + 0.58 * s], [x + 0.62 * s, y + 0.5 * s], [x + 0.62 * s, y + 0.42 * s],
                          [x + 0.15 * s, y + 0.47 * s]], fc=CLOTH, ec=CLOTH_E, lw=0.7, zorder=z))
    ax.add_patch(Ellipse((x + 0.68 * s, y + 0.46 * s), 0.13 * s, 0.08 * s, fc=SKIN, ec=SKIN_E, lw=0.6, zorder=z))
    ax.add_patch(Polygon([[x + 0.25 * s, y + 0.585 * s], [x + 0.36 * s, y + 0.565 * s], [x + 0.36 * s, y + 0.44 * s],
                          [x + 0.25 * s, y + 0.455 * s]], fc=ORANGE, ec="white", lw=0.5, zorder=z + 1))
    ax.add_patch(FancyBboxPatch((x + 0.72 * s, y + 0.43 * s), 0.06 * s, 0.05 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.015 * s}", fc=GREEN, ec="white", lw=0.5,
                                zorder=z + 1))
    for dx, dy in ((-0.08, 0.47), (0.08, 0.47), (0.0, 0.26)):
        ax.add_patch(Circle((x + dx * s, y + dy * s), 0.03 * s, fc=BLUE, ec="white", lw=0.5, zorder=z + 1))
    ax.plot([x + 0.58 * s, x + 0.58 * s, x + 0.86 * s], [y + 0.44 * s, y + 0.2 * s, y + 0.2 * s], color=RED, lw=1.0,
            zorder=z)
    ax.add_patch(FancyBboxPatch((x + 0.86 * s, y + 0.12 * s), 0.2 * s, 0.16 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.03 * s}", fc="#fbe3e3", ec=RED, lw=0.7,
                                zorder=z))
    tt = np.linspace(0, 1, 60)
    ax.plot(x + (0.88 + 0.16 * tt) * s, y + (0.16 + 0.07 * np.maximum(np.sin(2 * np.pi * 2 * tt), 0) ** 1.5) * s,
            color=RED, lw=0.7, zorder=z + 1)
    ax.text(x - 0.22 * s, y + 0.36 * s, "ECG", color=BLUE, fontsize=FT, ha="right", va="center", zorder=z)
    ax.text(x + 0.3 * s, y + 0.67 * s, "Cuff", color=ORANGE, fontsize=FT, ha="center", va="bottom", zorder=z)
    ax.text(x + 0.75 * s, y + 0.55 * s, "PPG", color=GREEN, fontsize=FT, ha="center", va="bottom", zorder=z)
    ax.text(x + 0.96 * s, y + 0.06 * s, "reference:\narterial line\nor CNAP", color=RED, fontsize=FT, ha="center",
            va="top", linespacing=0.95, zorder=z)



# ------------------------------------------------------------------------------------------------ 2.5-D scene
def cuboid(ax, x, y, w, h, d, color, z=5, front=None, lw=0.5):
    """Front face at (x, y, w, h); depth d drawn up and to the right (same projection as Fig. 2)."""
    dx, dy = 0.55 * d, 0.45 * d
    ec = shade(color, -0.3)
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)], closed=True,
                         fc=shade(color, 0.45), ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], closed=True,
                         fc=shade(color, -0.12), ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True,
                         fc=front if front is not None else shade(color, 0.15), ec=ec, lw=lw, zorder=z))


def ball(ax, x, y, r, color, z=6):
    ax.add_patch(Circle((x + 0.12 * r, y - 0.15 * r), r, fc=shade(color, -0.4), ec="none", alpha=0.3, zorder=z - 1))
    ax.add_patch(Circle((x, y), r, fc=color, ec=shade(color, -0.3), lw=0.5, zorder=z))
    ax.add_patch(Circle((x - 0.33 * r, y + 0.33 * r), 0.36 * r, fc=shade(color, 0.6), ec="none", zorder=z + 1))


def rounded_outline(pts, r=0.45, n=8):
    """Polygon with rounded corners: each corner replaced by a quadratic arc of size r."""
    pts = np.asarray(pts, float)
    out = []
    m = len(pts)
    for i in range(m):
        p0, p1, p2 = pts[i - 1], pts[i], pts[(i + 1) % m]
        a = p1 + (p0 - p1) * min(r / np.linalg.norm(p0 - p1), 0.5)
        b = p1 + (p2 - p1) * min(r / np.linalg.norm(p2 - p1), 0.5)
        for t in np.linspace(0, 1, n):
            out.append((1 - t) ** 2 * a + 2 * (1 - t) * t * p1 + t ** 2 * b)
    return np.array(out)


def limb(ax, pts, color, edge, z, r=0.35):
    ax.add_patch(Polygon(rounded_outline(pts, r), closed=True, fc=color, ec=edge, lw=0.5, zorder=z,
                         joinstyle="round"))


def person_iso(ax):
    """Seated person (2.5-D): ECG electrodes on the chest, cuff on the upper arm, finger PPG, arterial reference."""
    PANTS, PANTS_E, SHOE = "#6d84a6", "#4f6283", "#3b4250"
    HAIR = "#5a4334"
    ax.add_patch(Ellipse((6.4, 18.15), 11.8, 1.5, fc="#000000", alpha=0.07, ec="none", zorder=2))       # floor shadow
    for lx in (2.95, 6.75):                                                                              # stool legs
        ax.plot([lx, lx], [18.4, 20.0], color="#7d8794", lw=1.3, zorder=3, solid_capstyle="round")
    ax.plot([7.6, 7.6], [19.0, 20.6], color="#9aa5b1", lw=1.1, zorder=2, solid_capstyle="round")         # back leg
    cuboid(ax, 2.5, 20.0, 4.8, 0.65, 2.0, "#9aa5b1", z=4)                                                # seat
    # legs: thighs toward the viewer, lower legs down, shoes
    for x0 in (3.3, 5.05):
        limb(ax, [(x0, 20.2), (x0 + 1.55, 20.2), (x0 + 1.45, 21.35), (x0 + 0.05, 21.35)], PANTS, PANTS_E, 6)
        limb(ax, [(x0 + 0.12, 18.75), (x0 + 1.32, 18.75), (x0 + 1.42, 20.55), (x0 + 0.08, 20.55)],
             shade(PANTS, -0.08), PANTS_E, 7)
        ax.add_patch(Ellipse((x0 + 0.55, 18.55), 1.75, 0.62, fc=SHOE, ec="#20252d", lw=0.5, zorder=8))
    # torso: shoulders wider than the waist, shaded side for depth
    ax.add_patch(Polygon([(6.35, 21.3), (7.25, 21.95), (7.35, 25.4), (6.65, 25.35)], fc=shade(CLOTH, -0.16),
                         ec=CLOTH_E, lw=0.5, zorder=6))
    limb(ax, [(3.35, 21.2), (6.35, 21.2), (6.7, 25.3), (6.25, 25.75), (3.45, 25.75), (3.0, 25.3)],
         shade(CLOTH, 0.12), CLOTH_E, 7, r=0.55)
    ax.plot([4.85, 4.85], [21.4, 25.2], color=shade(CLOTH, -0.1), lw=0.5, zorder=7)                       # shirt seam
    # left arm resting on the thigh
    limb(ax, [(2.95, 25.15), (3.65, 25.1), (3.75, 21.7), (3.05, 21.55)], shade(CLOTH, 0.02), CLOTH_E, 8, r=0.3)
    ax.add_patch(Ellipse((3.45, 21.35), 0.85, 0.65, fc=SKIN, ec=SKIN_E, lw=0.5, zorder=9))
    limb(ax, [(2.88, 23.55), (3.76, 23.5), (3.74, 24.75), (2.92, 24.8)], ORANGE, shade(ORANGE, -0.3), 9, r=0.12)
    ax.plot([2.95, 3.72], [24.18, 24.14], color=shade(ORANGE, -0.2), lw=0.5, zorder=10)
    # neck and head with hair
    limb(ax, [(4.45, 25.55), (5.2, 25.55), (5.15, 26.45), (4.5, 26.45)], shade(SKIN, -0.05), SKIN_E, 6, r=0.15)
    ball(ax, 4.85, 27.4, 1.2, SKIN, z=8)
    th = np.linspace(np.deg2rad(15), np.deg2rad(170), 40)
    hx = np.r_[4.85 + 1.25 * np.cos(th), 4.85 + 0.95 * np.cos(th[::-1])]
    hy = np.r_[27.45 + 1.22 * np.sin(th), 27.75 + 0.75 * np.sin(th[::-1])]
    ax.add_patch(Polygon(np.c_[hx, hy], fc=HAIR, ec="none", zorder=10))
    # right arm stretched out (prism), cuff band, hand, finger PPG
    ax.add_patch(Polygon([(6.4, 25.45), (10.6, 24.5), (11.1, 24.9), (7.2, 25.95)], fc=shade(CLOTH, 0.4),
                         ec=CLOTH_E, lw=0.5, zorder=7))
    ax.add_patch(Polygon([(6.4, 25.45), (10.6, 24.5), (10.6, 23.6), (6.4, 24.3)], fc=CLOTH, ec=CLOTH_E, lw=0.5,
                         zorder=7))
    ax.add_patch(Ellipse((11.05, 24.25), 1.1, 0.8, fc=SKIN, ec=SKIN_E, lw=0.5, zorder=8))
    cuboid(ax, 11.45, 24.0, 0.75, 0.5, 0.5, GREEN, z=9)
    for ex, ey in ((4.25, 24.6), (5.5, 24.6), (4.9, 23.05)):                                                # electrodes
        ball(ax, ex, ey, 0.3, BLUE, z=9)
    # arterial line to the monitor
    ax.plot([10.3, 10.3, 11.3], [23.75, 21.4, 21.4], color=RED, lw=1.1, zorder=6, solid_joinstyle="round")
    cuboid(ax, 11.3, 19.6, 3.6, 2.8, 1.0, "#5b6675", z=5, front="#1f2a37")
    tt = np.linspace(0, 1, 80)
    wave = np.maximum(np.sin(2 * np.pi * 2.5 * tt), 0) ** 1.6
    ax.plot(11.65 + 2.9 * tt, 20.25 + 1.4 * wave, color="#ff8a8a", lw=0.8, zorder=6)
    ax.text(4.9, 21.95, "ECG", color=BLUE, fontsize=FT, ha="center", va="center", zorder=9)
    ax.text(2.7, 24.15, "Cuff", color=ORANGE, fontsize=FT, ha="right", va="center", zorder=9)
    ax.text(11.9, 24.85, "PPG", color=GREEN, fontsize=FT, ha="center", va="bottom", zorder=9)
    ax.text(11.9, 18.85, "reference: arterial", color=RED, fontsize=FT, ha="center", va="center", zorder=9)
    ax.text(11.9, 17.65, "line or CNAP", color=RED, fontsize=FT, ha="center", va="center", zorder=9)


# ------------------------------------------------------------------------------------------------ setting icons
def icon_or(ax, x, y, c):
    """Operating-room lamp."""
    ax.plot([x, x], [y + 0.9, y + 0.45], color=c, lw=0.9)
    ax.add_patch(Ellipse((x, y + 0.3), 1.1, 0.55, fc=c, ec="none"))
    for dx in (-0.25, 0.0, 0.25):
        ax.add_patch(Circle((x + dx, y + 0.22), 0.09, fc="white", ec="none"))


def icon_icu(ax, x, y, c):
    """Hospital bed."""
    ax.add_patch(Rectangle((x - 0.6, y), 1.2, 0.18, fc=c, ec="none"))
    ax.add_patch(Rectangle((x - 0.6, y), 0.15, 0.75, fc=c, ec="none"))
    ax.add_patch(Rectangle((x - 0.42, y + 0.18), 0.32, 0.2, fc=c, ec="none"))
    ax.plot([x - 0.5, x - 0.5], [y, y - 0.2], color=c, lw=0.8)
    ax.plot([x + 0.5, x + 0.5], [y, y - 0.2], color=c, lw=0.8)


def icon_lab(ax, x, y, c):
    """Laboratory flask."""
    ax.add_patch(Polygon([[x - 0.12, y + 0.9], [x + 0.12, y + 0.9], [x + 0.12, y + 0.55], [x + 0.45, y - 0.05],
                          [x - 0.45, y - 0.05], [x - 0.12, y + 0.55]], fc="white", ec=c, lw=0.8))
    ax.add_patch(Polygon([[x - 0.3, y + 0.22], [x + 0.3, y + 0.22], [x + 0.45, y - 0.05], [x - 0.45, y - 0.05]],
                         fc=c, ec="none"))


def chip(ax, x0, x1, y0, h, color, icon, name, where, n):
    ax.add_patch(FancyBboxPatch((x0 + 0.15, y0 - 0.2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="#000000", alpha=0.05, ec="none"))
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, h, boxstyle="round,pad=0,rounding_size=1.0",
                                fc=shade(color, 0.88), ec=shade(color, 0.3), lw=0.7))
    icon(ax, x0 + 1.7, y0 + h / 2 - 0.35, shade(color, -0.2))
    ax.text(x0 + 3.2, y0 + h / 2, f"{name}", fontsize=FT, weight="bold", ha="left", va="center",
            color=shade(color, -0.45))
    ax.text(x1 - 0.8, y0 + h / 2, f"{where}, {n}", fontsize=FT, ha="right", va="center", color=TEXT)


# ------------------------------------------------------------------------------------------------ panel (a)
def panel_a(ax, z):
    y0, y1 = 16.6, 31.0
    cards = [(0.2, 16.4), (18.6, 34.8), (37.0, 53.2), (55.4, 71.4)]
    titles = ["Sensors and reference", "Signals, 125 Hz", "Estimating device", "Output per window"]
    colors = [RED, GREEN, BLUE, PURPLE]
    for i, ((a, b), t, c) in enumerate(zip(cards, titles, colors)):
        card(ax, a, b, y0, y1, "a" if i == 0 else None, t, c)
    for (a, b), (c, d) in zip(cards[:-1], cards[1:]):
        arrow(ax, (b + 0.35, (y0 + y1 - 1.85) / 2), (c - 0.35, (y0 + y1 - 1.85) / 2))
    # sensors and reference
    person_iso(ax)
    # signals with influence quantities
    t = np.arange(z["ecg"].size) / 125.0
    sel = t < 4.0
    xs = 21.6 + t[sel] / 4.0 * 12.4
    ecg = z["ecg"][sel].astype(float)
    ppg = z["ppg"][sel].astype(float)
    e = (ecg - ecg.min()) / np.ptp(ecg)
    p = (ppg - ppg.min()) / np.ptp(ppg)
    ax.plot(xs, 25.5 + 3.0 * e, color=BLUE, lw=0.7, zorder=5)
    ax.text(21.3, 27.0, "ECG", fontsize=FT, color=BLUE, ha="right", va="center")
    ta, tb = 2.55, 3.45                                     # dropout segment of the drawn PPG (illustration)
    seg = (t[sel] >= ta) & (t[sel] <= tb)
    rng = np.random.default_rng(3)
    pc = p.copy()
    pc[seg] = p[seg].mean() + 0.05 * rng.standard_normal(seg.sum())
    ax.plot(np.where(seg, np.nan, xs), 20.3 + 3.2 * p, color=GREEN, lw=0.7, zorder=5)
    ax.plot(np.where(seg, xs, np.nan), 20.3 + 3.2 * p, color=GREEN, lw=0.5, ls=(0, (1.5, 1.2)), alpha=0.6, zorder=5)
    ax.plot(np.where(seg, xs, np.nan), 20.3 + 3.2 * pc, color=ORANGE, lw=0.9, zorder=6)
    xa, xb = 21.6 + ta / 4 * 12.4, 21.6 + tb / 4 * 12.4
    ax.add_patch(Rectangle((xa, 19.9), xb - xa, 4.0, fc=ORANGE, alpha=0.1, ec="none", zorder=4))
    ax.text(21.3, 21.9, "PPG", fontsize=FT, color=GREEN, ha="right", va="center")
    ax.text((xa + xb) / 2, 24.05, "dropout", fontsize=FT, color=ORANGE, ha="center", va="bottom")
    ax.text(26.7, 18.95, "influence quantities on the PPG:", fontsize=FT, color=ORANGE, ha="center", va="center")
    ax.text(26.7, 17.65, "dropout and motion", fontsize=FT, color=ORANGE, ha="center", va="center")
    # device: framed photo with depth
    photo = plt.imread(os.path.join(OUT, "photo", "pi4.png"))
    ph = 7.4
    pw = ph * photo.shape[1] / photo.shape[0]
    cx, py = 45.1, 21.0
    ax.add_patch(Polygon([(cx - pw / 2 + 0.5, py - 0.5), (cx + pw / 2 + 0.5, py - 0.5), (cx + pw / 2 + 0.5, py + ph - 0.5),
                          (cx + pw / 2, py + ph), (cx + pw / 2, py), (cx - pw / 2, py)], fc="#000000", alpha=0.12,
                         ec="none", zorder=3))
    ax.imshow(photo, extent=(cx - pw / 2, cx + pw / 2, py, py + ph), interpolation="lanczos", zorder=4)
    ax.add_patch(Rectangle((cx - pw / 2, py), pw, ph, fc="none", ec=shade(BLUE, -0.2), lw=0.8, zorder=5))
    ax.text(cx, 19.9, "Raspberry Pi 4, one core,", fontsize=FT, ha="center", va="center")
    ax.text(cx, 18.6, "running BeatGraph-BP", fontsize=FT, ha="center", va="center", weight="bold", color=BLUE)
    # output: small monitor display with the estimate of the drawn window
    mx0, mx1, my0, my1 = 57.6, 69.2, 22.0, 28.2
    ax.add_patch(FancyBboxPatch((mx0 + 0.35, my0 - 0.4), mx1 - mx0, my1 - my0, boxstyle="round,pad=0,rounding_size=0.5",
                                fc="#000000", alpha=0.12, ec="none", zorder=3))
    ax.add_patch(FancyBboxPatch((mx0, my0), mx1 - mx0, my1 - my0, boxstyle="round,pad=0,rounding_size=0.5",
                                fc="#1f2a37", ec="#0f151c", lw=0.8, zorder=4))
    k = np.flatnonzero((z["sbp"] == z["win_sbp"]) & (z["dbp"] == z["win_dbp"]))
    assert k.size == 1, "drawn window not unique"
    j = np.flatnonzero(z["idx"] == k[0])
    assert j.size == 1, "drawn window is not a scored window"
    es, ed = z["fused"][j[0]]
    rs, rd = float(z["win_sbp"]), float(z["win_dbp"])
    ax.text(mx0 + 0.8, my1 - 1.3, "device", fontsize=FT, color="#c8d3e0", ha="left", va="center", zorder=5)
    ax.text(mx1 - 0.8, my1 - 1.3, f"{es:.0f}/{ed:.0f}", fontsize=FT + 4, color="#5fb0ff", ha="right", va="center",
            weight="bold", zorder=5)
    ax.text(mx0 + 0.8, my0 + 1.6, "reference", fontsize=FT, color="#c8d3e0", ha="left", va="center", zorder=5)
    ax.text(mx1 - 0.8, my0 + 1.6, f"{rs:.0f}/{rd:.0f}", fontsize=FT + 4, color="#ff8a8a", ha="right", va="center",
            weight="bold", zorder=5)
    ax.plot([mx0 + 0.6, mx1 - 0.6], [(my0 + my1) / 2 + 0.1] * 2, color="#3a4756", lw=0.6, zorder=5)
    print("drawn window: device", round(float(es), 1), round(float(ed), 1), "reference", round(rs, 1), round(rd, 1))
    ax.text(63.4, 19.9, "SBP/DBP (mmHg) of one", fontsize=FT, ha="center", va="center")
    ax.text(63.4, 18.6, "10-s window and its reference", fontsize=FT, ha="center", va="center")
    # test settings
    yc, hc = 13.0, 2.6
    ax.text(0.3, yc + hc / 2, "Data sets", fontsize=FT, weight="bold", ha="left", va="center", color=TEXT)
    chip(ax, 9.6, 30.2, yc, hc, BLUE, icon_or, "VitalDB", "surgery", "2,515 persons")
    chip(ax, 30.9, 51.0, yc, hc, ORANGE, icon_icu, "MIMIC-III", "ICU", "1,909 persons")
    chip(ax, 51.7, 71.4, yc, hc, GREEN, icon_lab, "Auricle", "laboratory", "105 sessions")


def gap_nan(t, *ys, gap=1.0):
    o = np.argsort(t)
    t = t[o]
    ys = [y[o] for y in ys]
    br = np.where(np.diff(t) > gap)[0] + 1
    return (np.insert(t, br, np.nan), *[np.insert(y.astype(float), br, np.nan) for y in ys])


# ------------------------------------------------------------------------------------------------ panel (b)
def panel_b(fig, ax0, z, info):
    card(ax0, 0.2, 18.4, 9.6, 11.3, "b", "Example recording", BLUE)
    HH = H_IN * U
    ax = fig.add_axes([0.075, 3.6 / HH, 0.915, 6.0 / HH])
    t = z["t_min"]
    ti = t[z["idx"]]
    ref_i = np.interp(ti, t, z["sbp"])
    tf, fu, rf = gap_nan(ti, z["fused"][:, 0], ref_i)
    ax.fill_between(tf, rf, fu, color=shade(BLUE, 0.55), lw=0, alpha=0.7, zorder=2)
    tt, ref = gap_nan(t, z["sbp"])
    ax.plot(tt, ref, color="#8d99a6", lw=0.6, zorder=3)
    ax.plot(tf, fu, color=BLUE, lw=0.8, zorder=4)
    for a, e, v in zip(z["read_t_min"], z["read_end_min"], z["read_sbp"]):
        ax.axvspan(a, e, color=ORANGE, alpha=0.25, lw=0, zorder=1)
        ax.plot([a], [v], marker="v", ms=5.5, color=ORANGE, mec="white", mew=0.5, zorder=5)
    lo, hi = np.percentile(z["sbp"], [0.5, 99.8])
    ax.set_ylim(lo - 8, hi + 6)
    ax.set_xlim(np.nanmin(t), np.nanmax(t))
    ax.set_xlabel("Time (min)", fontsize=FT, labelpad=1.5)
    ax.set_ylabel("SBP (mmHg)", fontsize=FT, labelpad=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=FT, length=2.5, width=0.6, color=MUTED)
    ax.grid(True, axis="y", color="#e4e7ec", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_facecolor("#fbfcfe")
    h = [Line2D([], [], color="#8d99a6", lw=0.9, label="Reference SBP"),
         Line2D([], [], color=BLUE, lw=1.1, label=f"Device estimate (MAE {info['mae_fused']:.1f} mmHg)"),
         plt.Rectangle((0, 0), 1, 1, fc=shade(BLUE, 0.55), alpha=0.7, label="Error"),
         Line2D([], [], color=ORANGE, marker="v", ls="", ms=5.5, mec="white", label="Cuff reading (every 30 min)")]
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.272, 10.4 / HH), ncol=4, frameon=False, fontsize=FT,
               handlelength=1.5, columnspacing=0.9, handletextpad=0.35, borderaxespad=0.0)


def main():
    from matplotlib.transforms import Affine2D
    z = np.load(os.path.join(D, "fig_chain.npz"))
    info = json.load(open(os.path.join(D, "fig_chain_choice.json")))
    H = H_IN * U
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN * U)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    groups = (ax.patches, ax.lines, ax.texts, ax.images, ax.collections)
    n = [len(g) for g in groups]
    panel_a(ax, z)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    centers = [8.3, 26.7, 45.1, 63.4]
    top_new = H - 0.75                     # title line of panel (a)
    base = 31.0 - 0.9                       # old title y
    chips_top = None
    for g, k in zip(groups, n):
        for art in list(g)[k:]:
            try:
                bb = art.get_window_extent(r).transformed(inv)
                xc, yc = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
            except Exception:
                xc, yc = 30, 20
            if yc < 16.3:                                   # data-set row of the earlier layout: not drawn
                art.set_visible(False)
                continue
            c = min(centers, key=lambda c: abs(c - xc))
            if 16.4 < xc < 18.6 or 34.8 < xc < 37.0 or 53.2 < xc < 55.4:
                c = xc                                      # arrows between columns
            is_title = isinstance(art, matplotlib.text.Text) and abs(yc - base) < 0.8
            s = 1.0 if is_title else SC
            tr = Affine2D().translate(-c, -base).scale(s).translate(c, top_new - 0.9 + 0.9) + ax.transData
            art.set_transform(tr)
    panel_b(fig, ax, z, info)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_chain.{ext}"), dpi=300)
    print("saved", os.path.join(OUT, "fig_chain.pdf"))


if __name__ == "__main__":
    main()
