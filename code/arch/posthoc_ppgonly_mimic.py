"""Post hoc, all MIMIC persons: PPG-only graph (3 seeds) against every model (3 seeds), fused SBP MAE per person
averaged over seeds; d = MAE(other) - MAE(PPG-only graph), positive = PPG-only graph better; paired person bootstrap."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reports", "protocol")
K = ["single", "5", "10", "20", "30", "60", "120"]
PPG = ["f_abl_ppgonly", "f_abl_ppgonly_s1", "f_abl_ppgonly_s2"]
OTH = {"graph (ECG+PPG)": "f_graph", "XResNet50 PPG": "f_xres_ppg", "XResNet50 ECG+PPG": "f_xres_ecgppg",
       "XResNet101 PPG": "f_xres101", "PaPaGei-S": "f_papagei", "Trees": "f_trees"}


def per(n):
    return json.load(open(os.path.join(R, n + "_mimic.json")))["per_subject"]


def seedmean(names, k, ids=None):
    maps = []
    for n in names:
        p = per(n)[k]
        maps.append({s: v[0] for s, v in zip(p["sid"], p["fused"])})
    common = set.intersection(*[set(m) for m in maps]) if ids is None else ids
    return {s: np.mean([m[s] for m in maps]) for s in common}


rng = np.random.default_rng(0)
out = {}
a = {k: seedmean(PPG, k) for k in K}
print("MAE PPG-only graph (3-seed mean):", {k: round(np.mean(list(a[k].values())), 2) for k in K})
print(f"{'other - PPGonly (+ = PPGonly better)':28s}" + "".join(f"{k:>22s}" for k in K))
for lab, base in OTH.items():
    cells, out[lab] = [], {}
    for k in K:
        b = seedmean([f"{base}_s{i}" for i in range(3)], k)
        ids = sorted(set(a[k]) & set(b))
        d = np.array([b[s] - a[k][s] for s in ids])
        bs = d[rng.integers(0, d.size, (5000, d.size))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[lab][k] = {"n": len(ids), "mae_other": round(float(np.mean([b[s] for s in ids])), 3),
                       "mae_ppgonly": round(float(np.mean([a[k][s] for s in ids])), 3),
                       "diff": round(float(d.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}
        cells.append(f"{d.mean():+6.2f} [{lo:+.2f},{hi:+.2f}]{'*' if lo > 0 else ('-' if hi < 0 else ' ')}")
    print(f"{lab:28s}" + "".join(f"{c:>22s}" for c in cells))
json.dump(out, open(os.path.join(R, "posthoc_ppgonly_vs_all_mimic_3seeds.json"), "w"), indent=1)
