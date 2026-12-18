"""Feature-based baseline with gradient-boosted trees (LightGBM), evaluated under the same reading protocol.

Window features (code/arch/train.py: window_features): medians over usable beats of RR, PPG delay, ECG and PPG
size and 8 + 8 shape descriptors, plus the usable-beat fraction (21 columns).
Change model: [x_t - x_c, x_c, y_c, log1p(elapsed min)] -> y_t - y_c (one model per SBP and DBP); x_c = median
features of the calibration windows of the reading, y_c = the reading. Calibration-free model: x_t -> y_t.
Training pairs come from the same anchor sampler as the neural models (train.sample_anchor). The elapsed-time gate
over (last reading, change estimate, calibration-free estimate) is fitted on 20% of the training subjects held out
from tree fitting. Usage:
  python baseline_trees.py --name trees_p2 --train_subjects 300 [--anchors_per_subject 40 --targets 8]
Outputs: <BP_DATA>/pulsedb_v2/runs/<name>.pkl (models and gate), reports/arch_runs/<name>.json (validation-selection summary).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
import train as T  # noqa: E402


def pair_rows(s, cal, tgt, dt_min, y_c):
    X = T.window_features(s, np.concatenate([cal, tgt]))
    xc, xt = np.nanmedian(X[:cal.size], 0), X[cal.size:]
    D = np.column_stack([xt - xc, np.repeat(xc[None], xt.shape[0], 0), np.repeat(y_c[None], xt.shape[0], 0), np.log1p(dt_min)])
    return D, xt


def gate_weights(p, dt):
    L = np.column_stack([np.zeros_like(dt), p[0] + p[1] * np.log1p(dt), p[2] + p[3] * np.log1p(dt)])
    L -= L.max(1, keepdims=True)
    W = np.exp(L)
    return W / W.sum(1, keepdims=True)


class TreePredictor:
    def __init__(self, bundle):
        self.b = bundle

    def predict_groups(self, s, groups, cuff_sd=0.0, rng=None):
        rec = {k: [] for k in ("idx", "dt", "y", "last", "cal", "free", "offset", "half", "fused", "dist", "d_rr", "d_size", "d_lat", "qual", "code_new")}
        for cal, test, cal_end in groups:
            rec["idx"].append(test)
            rec["code_new"].append(np.full(test.size, np.nan))
            y_c = np.array([s.sbp[cal].mean(), s.dbp[cal].mean()], np.float64)
            if cuff_sd > 0:
                y_c = y_c + rng.normal(0.0, cuff_sd, 2)
            dt = (s.T[test] - cal_end) / 60.0
            D, xt = pair_rows(s, cal, test, dt, y_c)
            Xc_all = T.window_features(s, cal)
            delta = np.column_stack([self.b["delta"][j].predict(D) for j in range(2)])
            free = np.column_stack([self.b["free"][j].predict(xt) for j in range(2)])
            free_c = np.column_stack([self.b["free"][j].predict(Xc_all) for j in range(2)]).mean(0)
            last = np.repeat(y_c[None], test.size, 0)
            cal_e = last + delta
            fused = np.stack([(gate_weights(self.b["gate"][j], dt) * np.column_stack([last[:, j], cal_e[:, j], free[:, j]])).sum(1) for j in range(2)], 1)
            xc = np.nanmedian(Xc_all, 0)
            rec["dt"].append(dt)
            rec["y"].append(np.stack([s.sbp[test], s.dbp[test]], 1))
            rec["last"].append(last)
            rec["cal"].append(cal_e)
            rec["free"].append(free)
            rec["offset"].append(free - free_c + y_c)
            rec["half"].append(0.5 * cal_e + 0.5 * free)
            rec["fused"].append(fused)
            rec["dist"].append(np.full(test.size, np.nan))
            rec["d_rr"].append(np.abs(np.log(np.clip(xt[:, 0], 1, None) / max(xc[0], 1))))
            rec["d_size"].append(np.abs(xt[:, 3] - xc[3]))
            rec["d_lat"].append(np.abs(xt[:, 1] - xc[1]))
            rec["qual"].append(xt[:, -1])
        return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in rec.items()}


def main():
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_subjects", type=int, default=None)
    ap.add_argument("--val_subjects", type=int, default=None)
    ap.add_argument("--anchors_per_subject", type=int, default=40)
    ap.add_argument("--targets", type=int, default=8)
    a = ap.parse_args(ARGV)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    train = T.load_subjects(T.SPLIT_ROLE["train"], a.train_subjects, seed=a.seed)
    sel, _ = T.val_halves()
    val = [s for s in T.load_subjects(T.SPLIT_ROLE["val"], None, seed=100) if s.sid in sel][:a.val_subjects]
    perm = rng.permutation(len(train))
    gate_set = {train[i].sid for i in perm[:max(1, len(train) // 5)]}
    rows = {"fit": [], "gate": []}
    for s in train:
        part = "gate" if s.sid in gate_set else "fit"
        for _ in range(a.anchors_per_subject):
            r = T.sample_anchor(s, rng, a.targets, 1)
            if r is None:
                continue
            _, tgt, dtm, y_c, _ = r
            cal = s.anchor_group(s.T[r[0][0]])
            D, xt = pair_rows(s, cal, tgt, dtm, y_c)
            y = np.stack([s.sbp[tgt], s.dbp[tgt]], 1)
            rows[part].append((D, xt, y, y_c, dtm))
    cat = {p: [np.concatenate([r[i] for r in rows[p]]) if rows[p] else None for i in range(3)] + [np.concatenate([np.repeat(r[3][None], r[2].shape[0], 0) for r in rows[p]]), np.concatenate([r[4] for r in rows[p]])] for p in rows}
    D, xt, y, yc, _ = cat["fit"]
    print(f"pairs: fit {y.shape[0]}, gate {cat['gate'][2].shape[0]} [{time.time() - t0:.0f}s]", flush=True)
    params = dict(objective="huber", alpha=10.0, learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=a.seed)
    delta = [lgb.train(params, lgb.Dataset(D, y[:, j] - yc[:, j]), num_boost_round=600) for j in range(2)]
    free = [lgb.train(params, lgb.Dataset(xt, y[:, j]), num_boost_round=600) for j in range(2)]
    Dg, xg, yg, ycg, dtg = cat["gate"]
    gates = []
    for j in range(2):
        cands = np.column_stack([ycg[:, j], ycg[:, j] + delta[j].predict(Dg), free[j].predict(xg)])
        f = lambda p: np.abs((gate_weights(p, dtg) * cands).sum(1) - yg[:, j]).mean()  # noqa: E731
        gates.append(minimize(f, np.zeros(4), method="Nelder-Mead", options={"maxiter": 4000}).x)
    bundle = {"delta": delta, "free": free, "gate": gates, "args": vars(a)}
    with open(os.path.join(T.RUNS, a.name + ".pkl"), "wb") as fh:
        pickle.dump(bundle, fh)
    pred = TreePredictor(bundle)
    summ = {}
    for d in [None, 10, 30, 120]:
        per = {k: [] for k in T.ESTIMATORS}
        for s in val:
            r = pred.predict_groups(s, T.anchor_schedule(s, d))
            if r["y"].shape[0]:
                for k in T.ESTIMATORS:
                    per[k].append(np.abs(r[k] - r["y"]).mean(0))
        summ[str(d)] = {k: np.mean(v, 0).round(3).tolist() for k, v in per.items()}
    with open(os.path.join(T.REP, a.name + ".json"), "w", encoding="utf-8") as fh:
        json.dump({"args": vars(a), "val_select": summ}, fh, indent=1)
    print("val_select:", json.dumps(summ), f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
