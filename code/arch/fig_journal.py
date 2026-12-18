"""Result figures for the journal versions (single column, 3.5 in wide, fonts >= 8 pt at print size).

fig_robust_v2: SBP error under PPG degradation, CalFree, cuff every 30 min, seed 0.
  (a) SBP MAE on the clean signal and under nominal 25% dropout for each model (dumbbell), with the increase.
  (b) Increase over the clean signal for every artifact condition; marks from the pre-specified comparison
      (baseline increase minus graph increase, paired person bootstrap, 95% CI): * larger than BeatGraph-BP,
      - smaller than BeatGraph-BP.
  Input: reports/protocol/robustness_calfree.json.
fig_external: MIMIC-III (second hospital), SBP MAE of each baseline minus BeatGraph-BP at each cuff schedule
  (mean of three seeds per model, paired person bootstrap, 95% CI).
  Inputs: reports/protocol/compare_graph_vs_<model>_mimic.json.
fig_device: Raspberry Pi 4, one core.
  (a) SBP MAE in MIMIC-III (cuff every 120 min) against the number of parameters; marker area grows with the
      ONNX Runtime time per window.
  (b) Time per 10-s window (median packet building or filtering plus median network time, ONNX Runtime FP32).
  Inputs: compare files above (MAE) and the on-device values traced to reports/cost/pi4 (see DEVICE below).
Outputs: reports/figures/journal/<name>.(pdf|png) and reports/figures/journal/data/<name>.json
Usage: python -I code/arch/fig_journal.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(HERE, "reports", "protocol")
OUT = os.path.join(HERE, "reports", "figures", "journal")
os.makedirs(os.path.join(OUT, "data"), exist_ok=True)

TEXT, MUTED, GRID = "#191919", "#5f6b7a", "#e4e7ec"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 8.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
FS = 8.5
# key, label, color, marker (palette checked for color-vision separation; markers and labels add a second code)
MODELS = [("graph", "f_graph_s0", "BeatGraph-BP (ours)", "#257de0", "o"),
          ("xres_ppg", "f_xres_ppg_s0", "XResNet1d50-P", "#f47230", "s"),
          ("xres_ecgppg", "f_xres_ecgppg_s0", "XResNet1d50-EP", "#00b894", "^"),
          ("xres101", "f_xres101_s0", "XResNet1d101-P", "#f2a600", "D"),
          ("papagei", "f_papagei_s0", "PaPaGei-S", "#ee7fac", "v"),
          ("trees", "f_trees_s0", "LightGBM trees", "#008a17", "P")]
# On-device values (Raspberry Pi 4 Model B, one core, medians; network time with ONNX Runtime FP32 plus input
# preparation), as reported in the paper and its supplementary hardware tables (reports/cost/pi4).
DEVICE = {"graph": {"params_M": 0.298, "prep_ms": 11.885, "net_ms": 37.962, "torch_total_ms": 88.9},
          "xres_ppg": {"params_M": 0.931, "prep_ms": 0.0, "net_ms": 34.1, "torch_total_ms": 61.5},
          "xres_ecgppg": {"params_M": 0.931, "prep_ms": 0.0, "net_ms": 34.1, "torch_total_ms": 61.6},
          "xres101": {"params_M": 1.850, "prep_ms": 0.0, "net_ms": 50.0, "torch_total_ms": 94.7},
          "papagei": {"params_M": 5.831, "prep_ms": 1.38, "net_ms": 27.9, "torch_total_ms": 72.3}}


def style(ax, grid_axis="both"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=FS, length=2.5, width=0.6, color=MUTED)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel_label(ax, s, x, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, weight="bold", va="bottom", ha="left", color=TEXT)


def fig_robust_v2():
    r = json.load(open(os.path.join(R, "robustness_calfree.json")))
    mae, comp = r["mae"], r["increase_comparison"]
    conds = [("motion_0.1", "M10"), ("motion_0.25", "M25"), ("dropout_0.1", "D10"), ("dropout_0.25", "D25")]
    fig = plt.figure(figsize=(3.5, 2.45))
    a = fig.add_axes([0.335, 0.17, 0.33, 0.66])
    b = fig.add_axes([0.70, 0.17, 0.29, 0.66])
    y = np.arange(len(MODELS))[::-1]
    data = {}
    for (k, m, lab, col, mk), yy in zip(MODELS, y):
        c0, c1 = mae[m]["30"]["clean_0.0"], mae[m]["30"]["dropout_0.25"]
        own = k == "graph"
        a.plot([c0, c1], [yy, yy], color=col, lw=2.4 if own else 1.4, solid_capstyle="round", zorder=2, alpha=0.9)
        a.scatter([c0], [yy], s=22, facecolor="white", edgecolor=col, lw=1.1, marker=mk, zorder=3)
        a.scatter([c1], [yy], s=26, facecolor=col, edgecolor="white", lw=0.5, marker=mk, zorder=4)
        a.text(max(c0, c1) + 0.12, yy, f"+{c1 - c0:.2f}", va="center", ha="left", fontsize=FS,
               color=TEXT, weight="bold" if own else "normal")
        data[k] = {"clean": round(c0, 3), "dropout_0.25": round(c1, 3)}
    a.set_yticks(y)
    a.set_yticklabels([lab for _, _, lab, _, _ in MODELS], fontsize=FS)
    for t, (k, *_rest) in zip(a.get_yticklabels(), MODELS):
        if k == "graph":
            t.set_weight("bold")
    a.set_xlim(6.4, 10.9)
    a.set_xticks([7, 8, 9, 10])
    a.set_xlabel("SBP MAE (mmHg)", fontsize=FS, labelpad=1.5)
    style(a, "x")
    a.set_ylim(-0.6, len(MODELS) - 0.4)
    panel_label(a, "(a)", -0.98, 1.03)
    # (b) heatmap of increases
    inc = np.array([[mae[m]["30"][c] - mae[m]["30"]["clean_0.0"] for c, _ in conds] for _, m, *_ in MODELS])
    cmap = LinearSegmentedColormap.from_list("inc", ["#f3f7fd", "#9cc3f0", "#2f6fbf", "#173d73"])
    b.imshow(inc, cmap=cmap, vmin=0, vmax=3.4, aspect="auto")
    for i, (k, m, *_r) in enumerate(MODELS):
        for j, (c, _) in enumerate(conds):
            v = inc[i, j]
            mark = ""
            if k != "graph":
                d = comp[f"{m} | {c} | 30"]["other_minus_graph"]
                mark = "*" if d[1] > 0 else ("†" if d[2] < 0 else "")
            b.text(j, i, f"{v:.2f}{mark}", ha="center", va="center", fontsize=7.6,
                   color="white" if v > 1.5 else TEXT, weight="bold" if k == "graph" else "normal")
            data.setdefault(k, {})[f"inc_{c}"] = [round(float(v), 3), mark]
    b.set_xticks(range(len(conds)))
    b.set_xticklabels([s for _, s in conds], fontsize=FS)
    b.set_yticks([])
    b.tick_params(length=0)
    for s in b.spines.values():
        s.set_visible(False)
    b.set_xlabel("Artifact (nominal %)", fontsize=FS, labelpad=1.5)
    b.text(-0.04, 1.03, "(b)", transform=b.transAxes, fontsize=9.5, weight="bold", va="bottom", ha="left")
    b.text(0.2, 1.03, "Increase (mmHg)", transform=b.transAxes, fontsize=FS, va="bottom", ha="left", color=TEXT)
    save(fig, "fig_robust_v2", data)


def fig_external():
    sched = ["single", "5", "10", "20", "30", "60", "120"]
    xl = ["One\nreading", "5", "10", "20", "30", "60", "120"]
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    x = np.arange(len(sched))
    others = [mm for mm in MODELS if mm[0] != "graph"]
    off = np.linspace(-0.24, 0.24, len(others))
    data = {}
    ax.axhspan(0, 1.75, color="#257de0", alpha=0.06, lw=0, zorder=0)
    ax.axhline(0, color=TEXT, lw=0.7, zorder=1)
    ax.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    for (k, m, lab, col, mk), dx in zip(others, off):
        d = json.load(open(os.path.join(R, f"compare_graph_vs_{k}_mimic.json")))
        v = np.array([d["schedules"][s]["sbp"] for s in sched])
        data[k] = {s: [round(float(q), 3) for q in row] for s, row in zip(sched, v)}
        ax.errorbar(x + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, ms=3.8, color=col,
                    mec="white", mew=0.4, elinewidth=0.9, capsize=0, lw=0, zorder=3, label=lab)
        ax.plot(x[1:] + dx, v[1:, 0], color=col, lw=0.7, alpha=0.6, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(xl, fontsize=FS)
    ax.set_xlabel("Cuff interval (min)", fontsize=FS, labelpad=1.5)
    ax.set_ylabel("Baseline minus ours\n(SBP MAE, mmHg)", fontsize=FS, labelpad=2)
    ax.set_ylim(-0.55, 1.75)
    ax.text(len(sched) - 0.55, 1.68, "BeatGraph-BP lower", ha="right", va="top", fontsize=FS, color="#1f5fae",
            style="italic")
    ax.text(len(sched) - 0.55, -0.5, "BeatGraph-BP higher", ha="right", va="bottom", fontsize=FS, color=MUTED,
            style="italic")
    style(ax, "y")
    ax.legend(loc="lower center", fontsize=7.8, frameon=False, ncol=3, handletextpad=0.1, columnspacing=0.7,
              borderaxespad=0.1, bbox_to_anchor=(0.43, 1.0))
    fig.subplots_adjust(left=0.17, right=0.99, bottom=0.18, top=0.84)
    save(fig, "fig_external", data)


def fig_device():
    fig = plt.figure(figsize=(3.5, 2.25))
    a = fig.add_axes([0.13, 0.19, 0.42, 0.66])
    b = fig.add_axes([0.70, 0.19, 0.28, 0.66])
    mae = {"graph": None}
    data = {}
    for k, m, lab, col, mk in MODELS:
        if k == "trees":
            continue
        if k == "graph":
            d = json.load(open(os.path.join(R, "compare_graph_vs_xres_ppg_mimic.json")))
            v = d["schedules"]["120"]["mae_a"][0]
        else:
            d = json.load(open(os.path.join(R, f"compare_graph_vs_{k}_mimic.json")))
            v = d["schedules"]["120"]["mae_b"][0]
        mae[k] = v
        dv = DEVICE[k]
        tot = dv["prep_ms"] + dv["net_ms"]
        data[k] = {"mae_mimic_120": round(v, 3), "params_M": dv["params_M"], "onnx_total_ms": round(tot, 1)}
        a.scatter(dv["params_M"], v, s=tot * 2.6, color=col, alpha=0.85 if k == "graph" else 0.75,
                  edgecolor="white" if k != "graph" else TEXT, lw=0.6 if k != "graph" else 0.9, marker=mk,
                  zorder=4 if k == "graph" else 3)
    lab_pos = {"graph": (0.40, 9.645, "left"), "xres_ppg": (0.93, 9.835, "center"),
               "xres_ecgppg": (0.93, 10.49, "center"), "xres101": (1.85, 10.06, "center"),
               "papagei": (5.83, 10.34, "center")}
    names = {k: lab for k, _, lab, _, _ in MODELS}
    for k, (xx, yy, ha) in lab_pos.items():
        a.text(xx, yy, names[k].replace(" (ours)", ""), fontsize=8, ha=ha, va="center",
               color=TEXT, weight="bold" if k == "graph" else "normal")
    a.set_xscale("log")
    a.set_xlim(0.18, 14)
    a.set_xticks([0.3, 1, 3])
    a.set_xticklabels(["0.3", "1", "3"])
    a.minorticks_off()
    a.set_ylim(9.55, 10.6)
    a.set_xlabel("Parameters (millions)", fontsize=FS, labelpad=1.5)
    a.set_ylabel("SBP MAE, MIMIC-III (mmHg)", fontsize=FS, labelpad=2)
    style(a)
    panel_label(a, "(a)", -0.27, 1.13)
    order = ["graph", "xres_ppg", "xres_ecgppg", "xres101", "papagei"]
    yy = np.arange(len(order))[::-1]
    for k, yv in zip(order, yy):
        col = [c for kk, _, _, c, _ in MODELS if kk == k][0]
        dv = DEVICE[k]
        b.barh(yv, dv["net_ms"], color=col, height=0.62, zorder=3)
        if dv["prep_ms"] > 0:
            b.barh(yv, dv["prep_ms"], left=dv["net_ms"], color="white", ec=col, hatch="////", lw=0.6, height=0.62,
                   zorder=3)
        b.text(dv["net_ms"] + dv["prep_ms"] + 1.5, yv, f"{dv['net_ms'] + dv['prep_ms']:.1f}", va="center",
               fontsize=8, color=TEXT, weight="bold" if k == "graph" else "normal")
    b.set_yticks(yy)
    b.set_yticklabels(["Ours", "X50-P", "X50-EP", "X101-P", "PaPaGei"], fontsize=8)
    b.set_xlim(0, 68)
    b.set_xticks([0, 20, 40, 60])
    b.set_xlabel("ms per 10-s window", fontsize=FS, labelpad=1.5)
    style(b, "x")
    panel_label(b, "(b)", -0.52, 1.13)
    h = [plt.Rectangle((0, 0), 1, 1, fc=MUTED), plt.Rectangle((0, 0), 1, 1, fc="white", ec=MUTED, hatch="////")]
    b.legend(h, ["Network", "Prep."], loc="lower left", bbox_to_anchor=(-0.12, 1.0), fontsize=8,
             frameon=False, ncol=2, handlelength=1.0, handletextpad=0.3, columnspacing=0.6, borderaxespad=0.1)
    save(fig, "fig_device", data)


def save(fig, name, data):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=600 if ext == "png" else None)
    json.dump(data, open(os.path.join(OUT, "data", f"{name}.json"), "w"), indent=1)
    plt.close(fig)


if __name__ == "__main__":
    fig_robust_v2()
    fig_external()
    fig_device()
