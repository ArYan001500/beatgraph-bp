"""Absolute fused SBP MAE under each artefact (not the increase): graph vs every other model, paired person bootstrap.
d = MAE(other, condition) - MAE(graph, condition); positive = graph has lower error under that condition."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reports", "protocol")
rng = np.random.default_rng(0)
out = {}
for sp in ("val_report", "calfree"):
    raw = json.load(open(os.path.join(R, f"robustness_{sp}.json")))["raw"]
    g = "f_graph_s0"
    for key in ("30", "single"):
        for c in raw[g]:
            row = []
            for o in ("f_xres_ppg_s0", "f_xres_ecgppg_s0", "f_xres101_s0", "f_papagei_s0", "f_trees_s0"):
                ids = sorted(set(raw[g][c][key]) & set(raw[o][c][key]))
                d = np.array([raw[o][c][key][s] - raw[g][c][key][s] for s in ids])
                bs = d[rng.integers(0, d.size, (5000, d.size))].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                out[f"{sp}|{key}|{c}|{o}"] = [round(float(d.mean()), 3), round(float(lo), 3), round(float(hi), 3)]
                row.append(f"{o[2:-3]:11s}{d.mean():+.2f}[{lo:+.2f},{hi:+.2f}]{'*' if lo > 0 else ('-' if hi < 0 else ' ')}")
            gm = np.mean(list(raw[g][c][key].values()))
            print(f"{sp:10s} {key:6s} {c:13s} graph {gm:5.2f} | " + " ".join(row))
json.dump(out, open(os.path.join(R, "posthoc_robustness_absolute_mae.json"), "w"), indent=1)
