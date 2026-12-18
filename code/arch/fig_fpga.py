"""FPGA figure of the supplementary material, in the 2.5-D style of the other figures.
(a) Isometric view of the Zynq-7000 (xc7z020) of the ZedBoard: DDR3 memory, processing system and programmable logic,
    with the work of each part in the hardware run.
(b) Block RAM required on the same chip by BeatGraph-BP (routed system) and XResNet1d50-P (Vivado design-rule check),
    against the 140 tiles of the chip.
Values: reports/fpga/zed_runs.log (system build and hardware run), reports/fpga/fit_runs.log (XResNet1d50-P attempt).
Output: reports/figures/fig_fpga.(pdf|png).
Usage: python -I code/arch/fig_fpga.py
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FPGA = os.path.join(HERE, "reports", "fpga")
OUT = os.path.join(HERE, "reports", "figures")
TEXT, MUTED = "#191919", "#5f6b7a"
BLUE, ORANGE, PURPLE, GREEN = "#257de0", "#f47230", "#8a5cd6", "#00a383"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
FT = 8
C30, S30 = 0.866, 0.5


def shade(c, f):
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    t = (1.0, 1.0, 1.0) if f > 0 else (0.0, 0.0, 0.0)
    f = abs(f)
    return tuple((1 - f) * x + f * y for x, y in zip((r, g, b), t))


def header(fig, letter, title, x0, x1, color, y0, h=0.075):
    ax = fig.add_axes([x0, y0, x1 - x0, h])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.25", fc=shade(color, 0.86),
                                ec=shade(color, 0.35), lw=0.7, mutation_aspect=1 / ((x1 - x0) * 3.5 / (h * 3.3))))
    ax.add_patch(plt.Rectangle((0, 0), 0.012, 1, fc=color, ec="none"))
    ax.text(0.5, 0.47, f"({letter})  {title}", fontsize=FT + 0.5, weight="bold", ha="center", va="center",
            color=shade(color, -0.45))


def iso(x, y, z):
    return ((x - y) * C30, (x + y) * S30 + z)


def box(ax, x, y, z, dx, dy, dz, color, zorder, lw=0.7):
    """Isometric box seen from the front: top face and the two front faces (x = x0 and y = y0)."""
    top = [iso(x, y, z + dz), iso(x + dx, y, z + dz), iso(x + dx, y + dy, z + dz), iso(x, y + dy, z + dz)]
    fx = [iso(x, y, z), iso(x, y + dy, z), iso(x, y + dy, z + dz), iso(x, y, z + dz)]
    fy = [iso(x, y, z), iso(x + dx, y, z), iso(x + dx, y, z + dz), iso(x, y, z + dz)]
    ec = shade(color, -0.35)
    ax.add_patch(Polygon(fx, closed=True, fc=shade(color, -0.10), ec=ec, lw=lw, zorder=zorder))
    ax.add_patch(Polygon(fy, closed=True, fc=shade(color, -0.26), ec=ec, lw=lw, zorder=zorder))
    ax.add_patch(Polygon(top, closed=True, fc=shade(color, 0.55), ec=ec, lw=lw, zorder=zorder + 0.1))


def values():
    build = run = None
    for line in open(os.path.join(FPGA, "zed_runs.log")):
        r = json.loads(line)
        if r.get("intc") == "axi_ic" and r.get("build_done"):
            build = r
        if r.get("stage") == "hardware run" and r.get("secondary_check_passed"):
            run = r
    res = json.load(open(os.path.join(FPGA, "zed", "f_graph_s0_hw_1.json")))
    xres_bram = None
    for line in open(os.path.join(FPGA, "fit_runs.log")):
        r = json.loads(line)
        if r["model"] == "f_xres_ppg_s0" and r["part"].startswith("xc7z020") and r["stage"] == "place and route":
            for e in r["errors"]:
                m = re.search(r"Resource utilization: RAMB36/FIFO over-utilized.*?requires (\d+) of such cell types but only (\d+)", e)
                if m:
                    xres_bram, avail = int(m.group(1)), int(m.group(2))
    u = build["utilization_total"]
    return {"lut": int(u["LUT"]), "lut_pct": 100 * u["LUT"] / 53200, "bram": u["BRAM36"], "dsp": int(u["DSP"]),
            "xres_bram": xres_bram, "avail": avail, "lat_s": res["latency"]["scored"]["median_ms"] / 1e3,
            "identical": res["passes"][0]["bit_identical_calls"], "calls": res["passes"][0]["calls"],
            "run_ok": run is not None}


def main():
    v = values()
    assert v["run_ok"] and v["xres_bram"] is not None
    FW, FH = 3.4875, 4.0   # column width (252 pt), so 8-pt text prints at 8 pt
    fig = plt.figure(figsize=(FW, FH))
    header(fig, "a", "Zynq-7000 on the ZedBoard", 0.01, 0.99, BLUE, y0=1 - 0.3 / FH, h=0.27 / FH)
    # Geometry in data units; 4.1 units per inch on the page.
    U = 4.1
    W, D, T, GAP = 4.0, 2.4, 0.38, 1.6
    zs = [0.0, GAP, 2 * GAP]
    left_in, right_in = 0.82, 1.3
    x_lo = -D * C30 - left_in * U
    x_hi = W * C30 + right_in * U
    y_lo = -0.25
    y_hi = iso(3.5, D + 0.55, zs[2] + T + 0.6)[1] + 0.2
    ax_h_in = (y_hi - y_lo) / U
    ax = fig.add_axes([0, (FH - 0.32 - ax_h_in) / FH, 1, ax_h_in / FH])
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.axis("off")
    cols = ["#7d8a99", PURPLE, BLUE]
    for i, (z, col) in enumerate(zip(zs, cols)):
        box(ax, 0, 0, z, W, D, T, col, zorder=2 + 3 * i)
    # Kernel blocks on the programmable logic: encoder, calibration context and heads, elapsed-time gate.
    zt = zs[2] + T
    blocks = [(0.3, 0.3, 1.5, 1.8, 0.5, BLUE), (2.05, 0.3, 1.0, 1.8, 0.34, "#5aa0ec"),
              (3.25, 0.3, 0.5, 1.8, 0.24, GREEN)]
    for x, y, dx, dy, dz, col in blocks:
        box(ax, x, y, zt, dx, dy, dz, col, zorder=10, lw=0.6)
    # AXI links between the layers (dashed), at the two front corners.
    for x, y in ((W - 0.2, 0.15), (0.15, D - 0.2)):
        for z0, z1 in ((T, zs[1]), (zs[1] + T, zs[2])):
            p0, p1 = iso(x, y, z0), iso(x, y, z1)
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], ls=(0, (2, 1.4)), lw=0.8, color=TEXT, zorder=1.5)
    # Layer labels on the right.
    lab_x = W * C30 + 0.35
    texts = [(zs[0], "DDR3 memory", "int16 weights (0.58 MB),\nbeat packets, outputs", "#4b5663"),
             (zs[1], "ARM Cortex-A9", "feeds packets, starts\nand times each call", shade(PURPLE, -0.4)),
             (zs[2], "Programmable logic", "whole estimator, 16 bit,\n100 MHz, one MAC unit", shade(BLUE, -0.4))]
    for z, title, sub, col in texts:
        px, py = iso(W, 0, z + T / 2)
        ax.plot([px + 0.08, lab_x - 0.1], [py, py], lw=0.5, color=MUTED, zorder=1)
        ax.text(lab_x, py + 0.1, title, fontsize=FT, weight="bold", color=col, ha="left", va="bottom")
        ax.text(lab_x, py + 0.02, sub, fontsize=FT, color=TEXT, ha="left", va="top", linespacing=1.05)
    # Block labels: a short leader from the centre of each block top towards the back-left, label at its end.
    names = [((1.05, 1.2, zt + 0.5), "graph encoder"), ((2.55, 1.2, zt + 0.34), "calibration, heads"),
             ((3.5, 1.2, zt + 0.24), "elapsed-time gate")]
    for (x, y, z), name in names:
        px, py = iso(x, y, z)
        qx, qy = iso(x, D + 0.55, z + 0.35)
        ax.plot([px, qx, qx - 0.25], [py, qy, qy], lw=0.5, color=MUTED, zorder=12)
        ax.plot([px], [py], marker="o", ms=1.6, color=TEXT, zorder=13)
        ax.text(qx - 0.3, qy, name, fontsize=FT, ha="right", va="center", color=TEXT, zorder=13)
    ax.text(*iso(0.15, D - 0.2, zs[1] - 0.55), "AXI ", fontsize=FT, ha="right", va="center", color=MUTED)
    # Result badges.
    bh = 0.36
    by = (FH - 0.32 - ax_h_in - 0.06 - bh) / FH
    badges = [(f"{v['identical']}/{v['calls']} calls bit-identical\nto C simulation", GREEN),
              (f"{v['lat_s']:.2f} s per 10-s window\n({10 / v['lat_s']:.1f}$\\times$ faster than real time)", BLUE)]
    bx = fig.add_axes([0.01, by, 0.98, bh / FH])
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    bx.axis("off")
    for k, (txt, col) in enumerate(badges):
        x0 = 0.004 + k * 0.5
        bx.add_patch(FancyBboxPatch((x0, 0.03), 0.488, 0.94, boxstyle="round,pad=0,rounding_size=0.18",
                                    fc=shade(col, 0.88), ec=shade(col, 0.2), lw=0.7,
                                    mutation_aspect=1 / (0.98 * FW / bh)))
        bx.text(x0 + 0.244, 0.5, txt, fontsize=FT, ha="center", va="center", color=shade(col, -0.5),
                linespacing=1.1)
    # (b) Block RAM on the same chip.
    hy = by - 0.08 / FH - 0.27 / FH
    header(fig, "b", "Block RAM needed on this chip", 0.01, 0.99, ORANGE, y0=hy, h=0.27 / FH)
    bx2 = fig.add_axes([0.27, 0.36 / FH, 0.66, hy - 0.36 / FH - 0.06 / FH])
    rows = [("XResNet1d50-P", v["xres_bram"], ORANGE), ("BeatGraph-BP", v["bram"], BLUE)]
    for i, (name, val, col) in enumerate(rows):
        bx2.barh(i, val, height=0.5, color=col, ec=shade(col, -0.35), lw=0.6, zorder=3)
        lab = f"{val:g}" + ("  routed, timing met" if col == BLUE else "  does not fit")
        bx2.text(val + 5, i, lab, va="center", ha="left", fontsize=FT, color=TEXT,
                 weight="bold" if col == BLUE else "normal", zorder=5,
                 bbox=dict(fc="#f8f9fb", ec="none", pad=0.6))
    bx2.axvline(v["avail"], color=TEXT, lw=0.9, ls=(0, (3, 1.5)), zorder=4)
    bx2.text(v["avail"] + 4, 1.48, f"{v['avail']} available (chip limit)", ha="left", va="center", fontsize=FT,
             color=TEXT)
    bx2.set_yticks([0, 1])
    bx2.set_yticklabels([r[0] for r in rows], fontsize=FT)
    bx2.get_yticklabels()[1].set_weight("bold")
    bx2.set_xlim(0, 450)
    bx2.set_ylim(-0.45, 1.75)
    bx2.set_xlabel("Block RAM (36-kb tiles)", fontsize=FT, labelpad=1)
    bx2.tick_params(labelsize=FT, length=2, width=0.5, pad=1.5)
    for s in ("top", "right"):
        bx2.spines[s].set_visible(False)
    bx2.set_facecolor("#f8f9fb")
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_fpga.{ext}"), dpi=300)
    print({k: v[k] for k in v})


if __name__ == "__main__":
    main()
