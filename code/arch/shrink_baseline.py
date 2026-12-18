"""Response to review: a signal-free comparator that uses only past readings and the elapsed time.

Estimate: y_hat = y_last + w(dt) * (mu - y_last), with mu the mean training label (the same mu as the model's
calibration-free head) and w(dt) = sigmoid(a + b ln(1 + dt)), dt in minutes since the end of the calibration windows,
separately for SBP and DBP. (a, b) are fitted on the validation selection half over all schedules by a grid search
that minimizes the person-averaged MAE; the fit is then applied unchanged to every other set. The estimator uses no
signal. It is scored on exactly the windows and readings of the protocol evaluation (train.anchor_schedule); as a
check, its carried-forward reading reproduces the stored 'last' errors of the evaluation files.
Compared with the device output of BeatGraph-BP (seed 0, 1, 2; person errors averaged over seeds) by a paired person
bootstrap (5,000 resamples, seed 0); Auricle persons are participants (sessions of one participant averaged).
Output: reports/posthoc/shrink_baseline.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
import train as T  # noqa: E402
import protocol_eval as P  # noqa: E402

PROT = os.path.join(T.HERE, "reports", "protocol")
SPLITS = ["val_report", "calfree", "aami", "unused", "mimic", "auricle"]
A = np.linspace(-8, 4, 49)
B = np.linspace(-2, 4, 49)


def person_windows(s, d):
    """Per window of the protocol schedule: y (n, 2), y_last (n, 2), dt (n,) minutes."""
    Y = np.stack([s.sbp, s.dbp], 1)
    ys, yl, dts = [], [], []
    for cal, test, cal_end in T.anchor_schedule(s, d):
        ys.append(Y[test])
        yl.append(np.repeat(Y[cal].mean(0, keepdims=True), test.size, 0))
        dts.append((s.T[test] - cal_end) / 60.0)
    if not ys:
        return None
    return np.concatenate(ys), np.concatenate(yl), np.concatenate(dts)


def collect(subs, scheds):
    data = {}
    for d in scheds:
        rows = {}
        for s in subs:
            r = person_windows(s, d)
            if r is not None:
                rows[s.sid] = r
        data["single" if d is None else str(d)] = rows
    return data


def mae_shrink(rows, mu, a, b, c):
    out = []
    for y, yl, dt in rows.values():
        w = 1.0 / (1.0 + np.exp(-(a + b * np.log1p(dt))))
        out.append(np.mean(np.abs(yl[:, c] + w * (mu[c] - yl[:, c]) - y[:, c])))
    return np.mean(out)


def fit(sel, mu):
    params = []
    for c in (0, 1):
        best = None
        for a in A:
            for b in B:
                m = np.mean([mae_shrink(rows, mu, a, b, c) for rows in sel.values()])
                if best is None or m < best[0]:
                    best = (m, a, b)
        params.append([float(best[1]), float(best[2])])
    return params


def boot(d, seed=0):
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, d.size, (5000, d.size))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def main():
    mu = np.array(json.load(open(os.path.join(T.REP, "f_graph_s0.json")))["mu"], float)
    sel = collect(P.load_split("val_select"), P.DELTAS)
    params = fit(sel, mu)
    print("mu", mu, "params (a, b) SBP, DBP", params, flush=True)
    out = {"mu": mu.tolist(), "params_sbp_dbp": params, "sets": {}}
    for sp in SPLITS:
        scheds = [None, 5, 10, 20, 30] if sp == "auricle" else P.DELTAS
        data = collect(P.load_split(sp), scheds)
        res = {}
        for key, rows in data.items():
            ref = [json.load(open(os.path.join(PROT, f"f_graph_s{k}_{sp}.json")))["per_subject"][key] for k in range(3)]
            sids = ref[0]["sid"]
            fused = np.mean([np.array(r["fused"], float) for r in ref], 0)
            last_ref = np.array(ref[0]["last"], float)
            sh, la = [], []
            for sid in sids:
                y, yl, dt = rows[sid]
                w = np.stack([1.0 / (1.0 + np.exp(-(params[c][0] + params[c][1] * np.log1p(dt)))) for c in (0, 1)], 1)
                sh.append(np.mean(np.abs(yl + w * (mu - yl) - y), 0))
                la.append(np.mean(np.abs(yl - y), 0))
            sh, la = np.array(sh), np.array(la)
            check = float(np.max(np.abs(la - last_ref)))
            unit = [x.rsplit("_", 1)[0] for x in sids] if sp == "auricle" else sids
            u = sorted(set(unit))
            agg = lambda v: np.array([v[[i for i, x in enumerate(unit) if x == g]].mean(0) for g in u])
            shp, fup, lap = agg(sh), agg(fused), agg(la)
            res[key] = {"n_persons": len(u), "max_abs_diff_last_vs_stored": round(check, 4),
                        "mae_last": lap.mean(0).round(3).tolist(), "mae_shrink": shp.mean(0).round(3).tolist(),
                        "mae_device": fup.mean(0).round(3).tolist(),
                        "shrink_minus_device_sbp": boot(shp[:, 0] - fup[:, 0]),
                        "shrink_minus_device_dbp": boot(shp[:, 1] - fup[:, 1]),
                        "last_minus_shrink_sbp": boot(lap[:, 0] - shp[:, 0])}
        out["sets"][sp] = res
        print(sp, json.dumps({k: [v["mae_last"][0], v["mae_shrink"][0], v["mae_device"][0], v["shrink_minus_device_sbp"],
                                  v["max_abs_diff_last_vs_stored"]] for k, v in res.items()}), flush=True)
    json.dump(out, open(os.path.join(T.HERE, "reports", "posthoc", "shrink_baseline.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
