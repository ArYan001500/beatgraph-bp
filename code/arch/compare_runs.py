"""Paired comparison of two groups of runs on the same split (rules: protocol/protocol_full_run.md).

Each group is one or more runs (e.g. three seeds). Per subject, the MAE of one estimator is averaged over the runs of
a group; the difference B - A (positive: group A has the lower error) is summarised per schedule by its mean and a
subject bootstrap 95% CI. Both groups must have scored the same subjects.
Secondary (--drift): does the embedding distance to the reading flag a true SBP change of >= 10 mmHg since the
reading (single reading at the start)? The label does not depend on any model, so the AUROC of the distance can be
compared between encoders on identical windows: AUROC averaged over the runs of each group, difference A - B with a
subject bootstrap 95% CI (1,000 resamples).
Usage:
  python compare_runs.py --a f_graph_s0,f_graph_s1,f_graph_s2 --b f_xres_ppg_s0,f_xres_ppg_s1,f_xres_ppg_s2 \
      --split val_report --label graph_vs_xres_ppg [--est fused] [--drift]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROT = os.path.join(HERE, "reports", "protocol")
WIN = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "runs", "eval")
NBOOT = 5000
NBOOT_AUC = 1000
DRIFT_MMHG = 10.0


def auroc(score, label):
    ok = np.isfinite(score)
    score, label = score[ok], label[ok].astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.empty(score.size)
    r[np.argsort(score, kind="mergesort")] = np.arange(1, score.size + 1)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def drift_compare(A, B, split, rng):
    """AUROC of the embedding distance for |SBP - reading| >= DRIFT_MMHG, groups A and B on identical windows;
    also the fused SBP error by tertile of the usable-beat fraction (window property, identical for every model)."""
    runs = {}
    for n in A + B:
        w = np.load(os.path.join(WIN, f"{n}_{split}_single_windows.npz"))
        q_all = w["qual"] if "qual" in w.files else np.full(w["sid"].shape[0], np.nan)
        runs[n] = {(s, int(i)): (float(d), float(y), float(l), float(f), float(q))
                   for s, i, d, y, l, f, q in zip(w["sid"], w["idx"], w["dist"], w["y"][:, 0], w["last"][:, 0], w["fused"][:, 0], q_all)}
    keys = sorted(set.intersection(*[set(v) for v in runs.values()]))
    sid = np.array([k[0] for k in keys])
    first = runs[A[0]]
    label = np.array([abs(first[k][1] - first[k][2]) >= DRIFT_MMHG for k in keys])
    dist = {n: np.array([runs[n][k][0] for k in keys]) for n in runs}
    yv = np.array([first[k][1] for k in keys])
    qual = np.array([first[k][4] for k in keys])
    err = {g: np.mean([np.abs(np.array([runs[n][k][3] for k in keys]) - yv) for n in grp], 0) for g, grp in (("a", A), ("b", B))}
    order = np.argsort(sid, kind="mergesort")
    _, start = np.unique(sid[order], return_index=True)
    groups = np.split(order, start[1:])
    by_q = {}
    edges = np.quantile(qual, [1 / 3, 2 / 3]) if np.isfinite(qual).all() else None
    tert = np.digitize(qual, edges) if edges is not None else None
    for t, nm in enumerate(("low", "mid", "high") if edges is not None else ()):
        per = [(err["a"][g][tert[g] == t].mean(), err["b"][g][tert[g] == t].mean()) for g in groups if (tert[g] == t).any()]
        if not per:
            continue
        d = np.array([b - x for x, b in per])
        bs = d[rng.integers(0, d.size, (NBOOT, d.size))].mean(1)
        by_q[nm] = {"n_subjects": int(d.size), "qual_range": [round(float(qual[tert == t].min()), 3), round(float(qual[tert == t].max()), 3)],
                    "mae_a": round(float(np.mean([x for x, _ in per])), 3), "mae_b": round(float(np.mean([b for _, b in per])), 3),
                    "b_minus_a": [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]}

    def diff(idx):
        ga = np.nanmean([auroc(dist[n][idx], label[idx]) for n in A])
        gb = np.nanmean([auroc(dist[n][idx], label[idx]) for n in B])
        return ga, gb

    ga, gb = diff(np.arange(len(keys)))
    bs = []
    for _ in range(NBOOT_AUC):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        x, y = diff(idx)
        bs.append(x - y)
    return {"n_windows": len(keys), "n_subjects": len(groups), "prevalence": round(float(label.mean()), 4),
            "auroc_a": round(ga, 4), "auroc_b": round(gb, 4),
            "a_minus_b": [round(ga - gb, 4), round(float(np.nanpercentile(bs, 2.5)), 4), round(float(np.nanpercentile(bs, 97.5)), 4)],
            "fused_sbp_mae_by_quality_tertile": by_q}


def group_mae(names, split, est, cuff):
    per = None
    for n in names:
        tag = f"{n}_{split}" + (f"_cuff{cuff}" if cuff else "")
        res = json.load(open(os.path.join(PROT, tag + ".json")))
        cur = {sch: dict(zip(v["sid"], np.asarray(v[est], float))) for sch, v in res["per_subject"].items()}
        if per is None:
            per = {sch: {k: [x] for k, x in d.items()} for sch, d in cur.items()}
        else:
            for sch, d in cur.items():
                if set(d) != set(per[sch]):
                    raise ValueError(f"{n}: scored subjects differ from the other runs of the group ({sch})")
                for k, x in d.items():
                    per[sch][k].append(x)
    return {sch: {k: np.mean(v, 0) for k, v in d.items()} for sch, d in per.items()}


def boot(d, rng):
    bs = d[rng.integers(0, d.size, (NBOOT, d.size))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--est", default="fused")
    ap.add_argument("--cuff_sd", type=int, default=0)
    ap.add_argument("--drift", action="store_true")
    a = ap.parse_args()
    A, B = a.a.split(","), a.b.split(",")
    rng = np.random.default_rng(0)
    if a.drift:
        out = {"a": A, "b": B, "split": a.split, "drift_mmhg": DRIFT_MMHG, **drift_compare(A, B, a.split, rng)}
        with open(os.path.join(PROT, f"compare_drift_{a.label}_{a.split}.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print(json.dumps(out))
        return
    ma, mb = group_mae(A, a.split, a.est, a.cuff_sd), group_mae(B, a.split, a.est, a.cuff_sd)
    out = {"a": A, "b": B, "split": a.split, "estimator": a.est, "difference": "b - a (positive: a better)", "schedules": {}}
    for sch in ma:
        if set(ma[sch]) != set(mb[sch]):
            raise ValueError(f"groups scored different subjects ({sch})")
        sids = sorted(ma[sch])
        d = np.array([mb[sch][s] - ma[sch][s] for s in sids])
        out["schedules"][sch] = {"n_subjects": len(sids), "mae_a": np.mean([ma[sch][s] for s in sids], 0).round(3).tolist(),
                                 "mae_b": np.mean([mb[sch][s] for s in sids], 0).round(3).tolist(),
                                 "sbp": boot(d[:, 0], rng), "dbp": boot(d[:, 1], rng)}
    out["a_better_sbp"] = [k for k, v in out["schedules"].items() if v["sbp"][1] > 0]
    out["b_better_sbp"] = [k for k, v in out["schedules"].items() if v["sbp"][2] < 0]
    tag = f"compare_{a.label}_{a.split}" + (f"_cuff{a.cuff_sd}" if a.cuff_sd else "")
    with open(os.path.join(PROT, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out["schedules"].items():
        print(f"{k:>7s}: a {v['mae_a'][0]:.2f} b {v['mae_b'][0]:.2f} | b - a SBP {v['sbp']}")
    print("a better (SBP):", out["a_better_sbp"], "| b better (SBP):", out["b_better_sbp"])


if __name__ == "__main__":
    main()
