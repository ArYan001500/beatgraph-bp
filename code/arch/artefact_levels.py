"""Realized size of the synthetic PPG artefacts used by robustness_eval.py (descriptive, no model involved).

The corruption of robustness_eval.corrupt() is replayed with the same seeds and the same random-number calls, while
recording which samples each segment touched and what it added. For every corrupted window (all windows after the
first 60 s) it reports:
  - nominal share: summed segment length / window length (the quantity the level controls; at least the level);
  - realized share: union of touched samples / window length (overlapping segments counted once);
  - motion only: SNR inside the touched samples, 10 log10(var(clean window) / mean(added artefact^2)), and over the
    whole window.
A check replays one person per condition and compares the result with the corrupted file that robustness_eval wrote.
Usage: python artefact_levels.py --splits val_report,calfree
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness_eval import FS, SRC, WORK  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONDS = [("motion", 0.1), ("motion", 0.25), ("dropout", 0.1), ("dropout", 0.25)]


def replay(ppg, T, kind, frac, seed):
    """Same random calls as robustness_eval.corrupt(); returns the corrupted signal and per-window statistics."""
    rng = np.random.default_rng(seed)
    x = ppg.astype(np.float32).copy()
    clean = x.copy()
    t_first = T.min() + 60.0
    n = x.shape[1]
    tt = np.arange(n) / FS
    rows = []
    for w in range(x.shape[0]):
        if T[w] < t_first:
            continue
        sd = float(np.std(x[w])) + 1e-6
        target, used = frac * n, 0
        mask = np.zeros(n, bool)
        added = np.zeros(n, np.float64)
        while used < target:
            L = int(rng.uniform(1.0, 3.0) * FS)
            s0 = int(rng.integers(0, max(1, n - L)))
            seg = slice(s0, s0 + L)
            if kind == "motion":
                f1, f2 = rng.uniform(0.5, 3.0, 2)
                a1, a2 = rng.uniform(1.0, 3.0, 2) * sd
                p1, p2 = rng.uniform(0, 2 * np.pi, 2)
                art = a1 * np.sin(2 * np.pi * f1 * tt[seg] + p1) + 0.5 * a2 * np.sin(2 * np.pi * f2 * tt[seg] + p2)
                add = (art + rng.normal(0, 0.3 * sd, L)) * np.hanning(L)
                x[w, seg] += add
                added[seg] += add
            else:
                x[w, seg] = x[w, seg].mean() + rng.normal(0, 0.05 * sd, L)
            mask[seg] = True
            used += L
        var = float(np.var(clean[w]))
        row = {"nominal": used / n, "realized": float(mask.mean())}
        if kind == "motion" and var > 0:
            row["snr_in"] = 10 * np.log10(var / float(np.mean(added[mask] ** 2)))
            row["snr_win"] = 10 * np.log10(var / float(np.mean(added ** 2)))
        rows.append(row)
    return x, rows


def person(job):
    sid, kind, frac = job
    z = np.load(os.path.join(SRC, sid + ".npz"), allow_pickle=False)
    T = z["T"].astype(np.float64)
    seed = int(sid[1:]) * 1000 + int(round(frac * 100)) + (500 if kind == "dropout" else 0)
    return replay(z["ppg"], T, kind, frac, seed)[1]


def q(a):
    a = np.asarray(a, float)
    return {"mean": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4),
            "p05": round(float(np.percentile(a, 5)), 4), "p95": round(float(np.percentile(a, 95)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="val_report,calfree")
    a = ap.parse_args()
    out = {}
    for sp in a.splits.split(","):
        sids = sorted(f[:-4] for f in os.listdir(os.path.join(WORK, sp, "motion_0.1", "raw")) if f.endswith(".npz"))
        out[sp] = {"n_persons": len(sids)}
        for kind, frac in CONDS:
            # check: the replay reproduces the stored corrupted signal of the first person
            z = np.load(os.path.join(SRC, sids[0] + ".npz"), allow_pickle=False)
            seed = int(sids[0][1:]) * 1000 + int(round(frac * 100)) + (500 if kind == "dropout" else 0)
            xr, _ = replay(z["ppg"], z["T"].astype(np.float64), kind, frac, seed)
            stored = np.load(os.path.join(WORK, sp, f"{kind}_{frac}", "raw", sids[0] + ".npz"))["ppg"].astype(np.float32)
            check = float(np.max(np.abs(xr.astype(np.float16).astype(np.float32) - stored)))
            with ProcessPoolExecutor(max_workers=12) as ex:
                rows = [r for res in ex.map(person, [(s, kind, frac) for s in sids]) for r in res]
            res = {"windows": len(rows), "replay_max_abs_diff_vs_stored": check,
                   "nominal_share": q([r["nominal"] for r in rows]), "realized_share": q([r["realized"] for r in rows])}
            if kind == "motion":
                res["snr_inside_db"] = q([r["snr_in"] for r in rows if "snr_in" in r])
                res["snr_window_db"] = q([r["snr_win"] for r in rows if "snr_win" in r])
            out[sp][f"{kind}_{frac}"] = res
            print(sp, kind, frac, json.dumps(res), flush=True)
    path = os.path.join(HERE, "reports", "robustness_artefact_levels.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
