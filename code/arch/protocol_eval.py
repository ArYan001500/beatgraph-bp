"""Evaluation under the reading protocol (rules: protocol/protocol_full_run.md; frozen before the full run).

For every subject of a split and every schedule (one reading at the start, or a reading every 5/10/20/30/60/120
min; calibration windows never scored; causal), all comparators are scored on identical windows:
last (reading carried forward), cal (calibration-anchored), free (calibration-free), offset, half, fused (gate).
Reported:
  1. subject-averaged MAE (SBP, DBP) per estimator and schedule; paired gain over the last reading
     (last - estimator) with subject bootstrap 95% CI;
  2. break-even schedule: fixed-sequence testing from the longest to the shortest schedule; the break-even is the
     shortest schedule of the unbroken run of schedules whose lower CI bound of the SBP gain is above zero;
  3. error against the time since the reading (single reading at the start), in fixed bins;
  4. staleness: does a score flag windows with |error| > 10 mmHg (fused SBP)? AUROC of single scores (elapsed
     time, embedding distance, signal-only feature changes, low quality); incremental logistic models fitted on the
     validation selection half; mean AUROC within elapsed-time quintiles;
  5. split-conformal 90% intervals for the fused estimate, Mondrian by four risk bins fitted on the selection
     half: coverage and mean width; abstention curve;
  6. detection of large changes since the last reading;
  7. pre-specified claim tests: fused against every single comparator (paired subject bootstrap CI per schedule);
     subject-bootstrap CIs of AUROC differences (time + distance vs time, risk head vs time, all scores vs time +
     signal features). Per-subject MAE is stored so that runs can be compared pairwise (compare_runs.py).
Usage:
  python protocol_eval.py --model <run> --split val_select|val_report|calfree|aami|unused [--cuff_sd 5]
  python protocol_eval.py --trees <name> --split ...
"""
import argparse
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
import train as T  # noqa: E402

DELTAS = [None, 5, 10, 20, 30, 60, 120]
DT_BINS = [0, 5, 10, 20, 30, 60, 120, 240]
NBOOT = 5000
OUT_DIR = os.path.join(T.HERE, "reports", "protocol")
WIN_DIR = os.path.join(T.RUNS, "eval")
SCORES = ("log_dt", "dist", "d_rr", "d_size", "d_lat", "low_qual", "code_new")
CHANGE_SCHEDULES = (None, 5, 10, 30)


ACT = {0: "rest", 1: "breath_hold", 2: "valsalva", 3: "exercise", 4: "cold_pressor"}


def load_split(split):
    if split == "auricle":
        return T.load_auricle()
    if split == "mimic":
        return T.load_mimic()
    if split in ("val_select", "val_report"):
        sel, rep = T.val_halves()
        keep = sel if split == "val_select" else rep
        return [s for s in T.load_subjects(T.SPLIT_ROLE["val"], None, seed=100) if s.sid in keep]
    return T.load_subjects(T.SPLIT_ROLE[split], None, seed=0)


def boot(d, rng):
    d = np.asarray(d, float)
    bs = d[rng.integers(0, d.size, (NBOOT, d.size))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def auroc(score, label):
    ok = np.isfinite(score)
    score, label = score[ok], label[ok].astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.empty(score.size)
    r[np.argsort(score, kind="mergesort")] = np.arange(1, score.size + 1)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


NBOOT_AUC = 1000


def boot_auroc_diff(sa, sb, label, sid, rng):
    """AUROC(sa) - AUROC(sb) on the same windows, with a subject-level (cluster) bootstrap 95% CI."""
    order = np.argsort(sid, kind="mergesort")
    _, start = np.unique(sid[order], return_index=True)
    groups = np.split(order, start[1:])
    out = np.empty(NBOOT_AUC)
    for i in range(NBOOT_AUC):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out[i] = auroc(sa[idx], label[idx]) - auroc(sb[idx], label[idx])
    base = auroc(sa, label) - auroc(sb, label)
    return [round(float(base), 4), round(float(np.nanpercentile(out, 2.5)), 4), round(float(np.nanpercentile(out, 97.5)), 4)]


def score_matrix(w):
    return np.column_stack([np.log1p(w["dt"]), w["dist"], w["d_rr"], w["d_size"], w["d_lat"], 1 - w["qual"], w["code_new"]])


def make_predictor(a):
    if a.trees:
        from baseline_trees import TreePredictor
        with open(os.path.join(T.RUNS, a.trees + ".pkl"), "rb") as fh:
            tp = TreePredictor(pickle.load(fh))
        return a.trees, (lambda s, g, sd, rng: tp.predict_groups(s, g, sd, rng))
    j = json.load(open(os.path.join(T.REP, a.model + ".json")))

    class A:
        pass
    args = A()
    args.__dict__.update(j["args"])
    m, sensors = T.build(args)
    m.load_state_dict(torch.load(os.path.join(T.RUNS, a.model + ".pt"), map_location=T.DEV))
    m.eval()
    mu = np.array(j["mu"], np.float32)
    predict = (lambda s, g, sd, rng: T.predict_groups(m, sensors, s, args, mu, g, sd, rng))
    predict.extra = ["strip_fused", "late"] if getattr(m, "strip", None) else []
    return a.model, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--trees", default=None)
    ap.add_argument("--split", required=True, choices=["val_select", "val_report", "calfree", "aami", "unused", "auricle", "mimic"])
    ap.add_argument("--cuff_sd", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None, help="pilot only: first N subjects")
    ap.add_argument("--selftest", action="store_true", help="code check only: run the fitted-score block on val_select")
    ap.add_argument("--context", default=None, choices=["anesthnet"],
                    help="anesthnet: the published setting of Perdereau et al. 2025 (MAP; simulated cuff = reference + "
                         "Gaussian error SD 3.1 mmHg; a cuff every 3, 5, 10 min); context only, not a head-to-head")
    a = ap.parse_args(ARGV)
    deltas = DELTAS
    if a.context == "anesthnet":
        deltas, a.cuff_sd = [3, 5, 10], 3.1
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WIN_DIR, exist_ok=True)
    name, predict = make_predictor(a)
    subjects = load_split(a.split)[:a.limit]
    rng = np.random.default_rng(0)
    rng_vs = np.random.default_rng(2)   # separate stream: the claim-test bootstraps leave the other results unchanged
    t0 = time.time()
    if a.context:
        tag = f"{name}_{a.split}_{a.context}" + (f"_first{a.limit}" if a.limit else "")
    else:
        tag = f"{name}_{a.split}" + (f"_cuff{int(a.cuff_sd)}" if a.cuff_sd else "") + (f"_first{a.limit}" if a.limit else "")
    res = {"name": name, "split": a.split, "n_subjects": len(subjects), "cuff_sd": a.cuff_sd, "context": a.context, "schedules": {}, "per_subject": {}}
    single_windows = []
    change_windows = {}
    res["by_activity"] = {}
    ests = list(T.ESTIMATORS) + list(getattr(predict, "extra", []))
    # restart support (bookkeeping only, no effect on any number): after each schedule, everything the later steps
    # need is saved, including the states of both random streams; a restarted run loads the finished schedules and
    # continues with the next one, so its results equal those of an uninterrupted run
    ck_dir = os.path.join(WIN_DIR, "resume", tag)
    os.makedirs(ck_dir, exist_ok=True)
    print(f"{name} on {a.split}: {len(subjects)} subjects, {sum(s.n() for s in subjects)} windows", flush=True)
    # secondary estimator (pre-specified): value-aware gate fitted on the selection half of the same model
    import value_gate
    allsched_path = os.path.join(WIN_DIR, f"{name}_val_select_allsched.npz")
    collect_sel = a.split == "val_select" and a.cuff_sd == 0 and a.limit is None and not a.context and not a.trees
    sel_rows = {k: [] for k in ("sid", "sched", "dt", "y", "last", "cal", "free", "fused", "dist")}
    vg = None
    if not a.trees and os.path.exists(allsched_path) and (a.split != "val_select" or a.selftest):
        vg_path = os.path.join(ck_dir, "value_gate.pt")
        if os.path.exists(vg_path):          # a restarted run reuses the gate fitted by the first start
            sd = torch.load(vg_path)
            vg = value_gate.ValueGate(sd["lin.weight"].shape[1])
            vg.load_state_dict(sd)
            vg.eval()
        else:
            Z = np.load(allsched_path)
            vg = value_gate.fit({k: Z[k] for k in Z.files}, device=T.DEV)
            torch.save(vg.state_dict(), vg_path + ".part")
            os.replace(vg_path + ".part", vg_path)
        ests.append("vgate")
    for d in deltas:
        key_d = "single" if d is None else str(d)
        ck_path = os.path.join(ck_dir, f"schedule_{key_d}.pkl")
        if os.path.exists(ck_path):
            with open(ck_path, "rb") as fh:
                ck = pickle.load(fh)
            res["schedules"][key_d], res["per_subject"][key_d] = ck["sched"], ck["per_subject"]
            if ck["by_activity"] is not None:
                res["by_activity"][key_d] = ck["by_activity"]
            if d in CHANGE_SCHEDULES and ck["windows"]:
                change_windows[key_d] = None     # the windows stay in the restart file and are read when needed
            for k in sel_rows:
                sel_rows[k] += ck["sel_rows"][k]
            rng.bit_generator.state, rng_vs.bit_generator.state = ck["rng"], ck["rng_vs"]
            print(ck["line"] + "  (loaded from the restart file)", flush=True)
            continue
        per = {k: [] for k in ests}
        per_map = {k: [] for k in ests}
        per_sid = []
        per_act = {}
        sel_start = {k: len(v) for k, v in sel_rows.items()}
        for i_s, s in enumerate(subjects):
            if i_s and i_s % 100 == 0:
                print(f"    {'single' if d is None else f'every {d} min'}: {i_s}/{len(subjects)} subjects [{time.time() - t0:.0f}s]", flush=True)
            r = predict(s, T.anchor_schedule(s, d), a.cuff_sd, rng)
            if r["y"].shape[0] == 0:
                continue
            if vg is not None:
                r["vgate"] = value_gate.apply(vg, r)
            if collect_sel:
                k_ = r["y"].shape[0]
                sel_rows["sid"].append(np.full(k_, s.sid))
                sel_rows["sched"].append(np.full(k_, -1 if d is None else d))
                for key in ("dt", "y", "last", "cal", "free", "fused", "dist"):
                    sel_rows[key].append(r[key])
            per_sid.append(s.sid)
            map_true = r["y"][:, 1] + (r["y"][:, 0] - r["y"][:, 1]) / 3.0
            for k in ests:
                per[k].append(np.abs(r[k] - r["y"]).mean(0))
                per_map[k].append(np.abs(r[k][:, 1] + (r[k][:, 0] - r[k][:, 1]) / 3.0 - map_true).mean())
            if s.activity is not None:
                act = s.activity[r["idx"]]
                for code, nm in ACT.items():
                    mk = act == code
                    if mk.any():
                        for k in T.ESTIMATORS:
                            per_act.setdefault(nm, {e: [] for e in T.ESTIMATORS})[k].append(np.abs(r[k][mk] - r["y"][mk]).mean(0))
            r["sid"] = np.full(r["y"].shape[0], s.sid)
            if d is None:
                single_windows.append(r)
            if d in CHANGE_SCHEDULES:
                change_windows.setdefault("single" if d is None else str(d), []).append(r)
        if per_act:
            res["by_activity"]["single" if d is None else str(d)] = {nm: {"n_subjects": len(v["last"]), **{k: np.mean(v[k], 0).round(3).tolist() for k in v}} for nm, v in per_act.items()}
        P = {k: np.array(v) for k, v in per.items()}
        sched = {"n_subjects": int(P["last"].shape[0]),
                 "mae": {k: P[k].mean(0).round(3).tolist() for k in P},
                 "gain_vs_last": {k: {"sbp": boot(P["last"][:, 0] - P[k][:, 0], rng), "dbp": boot(P["last"][:, 1] - P[k][:, 1], rng)}
                                  for k in T.ESTIMATORS if k != "last"}}
        for k in ests[len(T.ESTIMATORS):]:   # extra estimators (strip models, secondary gate) use a separate random stream
            sched["gain_vs_last"][k] = {"sbp": boot(P["last"][:, 0] - P[k][:, 0], rng_vs), "dbp": boot(P["last"][:, 1] - P[k][:, 1], rng_vs)}
        if "vgate" in P:   # secondary estimator against the model's own gate (fused - vgate > 0: secondary better)
            sched["vgate_vs_fused"] = {"sbp": boot(P["fused"][:, 0] - P["vgate"][:, 0], rng_vs), "dbp": boot(P["fused"][:, 1] - P["vgate"][:, 1], rng_vs)}
        # claim test R3-2: fused against every single comparator (estimator - fused > 0 means the gate is better)
        sched["fused_vs"] = {k: {"sbp": boot(P[k][:, 0] - P["fused"][:, 0], rng_vs), "dbp": boot(P[k][:, 1] - P["fused"][:, 1], rng_vs)}
                             for k in T.ESTIMATORS if k != "fused"}
        sched["fused_beats_all_single_sbp"] = bool(all(v["sbp"][1] > 0 for v in sched["fused_vs"].values()))
        Pm = {k: np.array(v) for k, v in per_map.items()}
        sched["mae_map"] = {k: round(float(Pm[k].mean()), 3) for k in Pm}
        sched["gain_vs_last_map"] = {k: boot(Pm["last"] - Pm[k], rng_vs) for k in ests if k != "last"}
        res["schedules"]["single" if d is None else str(d)] = sched
        res["per_subject"]["single" if d is None else str(d)] = {"sid": [str(x) for x in per_sid], **{k: np.round(P[k].astype(float), 3).tolist() for k in P}}
        line = (f"{'single' if d is None else f'every {d} min':>14s}: " + " ".join(f"{k} {P[k].mean(0)[0]:.2f}" for k in P)
                + f"  | fused gain SBP {sched['gain_vs_last']['fused']['sbp']} [{time.time() - t0:.0f}s]")
        print(line, flush=True)
        ck = {"sched": sched, "per_subject": res["per_subject"][key_d], "by_activity": res["by_activity"].get(key_d),
              "windows": single_windows if d is None else change_windows.get(key_d, []),
              "sel_rows": {k: v[sel_start[k]:] for k, v in sel_rows.items()},
              "rng": rng.bit_generator.state, "rng_vs": rng_vs.bit_generator.state, "line": line}
        with open(ck_path + ".part", "wb") as fh:
            pickle.dump(ck, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(ck_path + ".part", ck_path)
        # the scored windows of this schedule stay in its restart file and are read again when needed, so that only
        # one schedule is held in memory (MIMIC: about 0.6 GB per schedule)
        if d is None:
            single_windows = []
        if key_d in change_windows:
            change_windows[key_d] = None
        del ck

    def stored_windows(key):
        with open(os.path.join(ck_dir, f"schedule_{key}.pkl"), "rb") as fh:
            return pickle.load(fh)["windows"]
    if collect_sel:
        np.savez_compressed(allsched_path, **{k: np.concatenate(v) for k, v in sel_rows.items()})
    if a.context:
        # context evaluation in a published setting: schedule results only
        with open(os.path.join(OUT_DIR, tag + ".json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        print(f"context {a.context}: " + json.dumps({k: v["mae_map"] for k, v in res["schedules"].items()}), flush=True)
        shutil.rmtree(ck_dir, ignore_errors=True)
        return
    # 2. break-even (fixed sequence from the longest schedule)
    res["break_even"] = {}
    for est in ("fused", "cal"):
        be = None
        for d in sorted([x for x in DELTAS if x is not None], reverse=True):
            g = res["schedules"][str(d)]["gain_vs_last"][est]["sbp"]
            if g[1] > 0:
                be = d
            else:
                break
        res["break_even"][est] = be
    res["gate_claim_schedules_sbp"] = [k for k, v in res["schedules"].items() if v["fused_beats_all_single_sbp"]]
    # 3. time since the reading (single reading at the start)
    single_windows = stored_windows("single")
    W = {k: np.concatenate([w[k] for w in single_windows]) for k in single_windows[0]}
    np.savez_compressed(os.path.join(WIN_DIR, f"{tag}_single_windows.npz"),
                        **{k: W[k] for k in ("sid", "idx", "dt", "y", "last", "cal", "free", "fused", "dist", "code_new", "qual")})
    res["dt_axis"] = {}
    for lo, hi in zip(DT_BINS[:-1], DT_BINS[1:]):
        mk = (W["dt"] >= lo) & (W["dt"] < hi)
        if mk.sum() == 0:
            continue
        sids = np.unique(W["sid"][mk])
        res["dt_axis"][f"{lo}-{hi}"] = {"n_subjects": int(sids.size), **{k: np.mean([np.abs(W[k][mk & (W["sid"] == i)] - W["y"][mk & (W["sid"] == i)]).mean(0) for i in sids], 0).round(3).tolist() for k in T.ESTIMATORS}}
    # 4. staleness and 5. conformal / abstention (fused estimate)
    err = np.abs(W["fused"] - W["y"])
    label = err[:, 0] > 10
    S = score_matrix(W)
    res["staleness"] = {"prevalence_err_gt10": round(float(label.mean()), 4),
                        "auroc_single": {n: round(auroc(S[:, i], label), 4) for i, n in enumerate(SCORES)}}
    q = np.quantile(W["dt"], [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(W["dt"], q)
    res["staleness"]["auroc_within_dt_quintiles"] = {n: round(float(np.nanmean([auroc(S[bins == b, i], label[bins == b]) for b in range(5)])), 4) for i, n in enumerate(SCORES)}
    sel_path = os.path.join(WIN_DIR, f"{name}_val_select.npz")
    if a.split == "val_select" and a.cuff_sd == 0 and a.limit is None:
        np.savez_compressed(sel_path, S=S, err=err, label=label, sid=W["sid"], dt=W["dt"])
    if os.path.exists(sel_path) and (a.split != "val_select" or a.selftest):
        import lightgbm as lgb
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        ref = np.load(sel_path, allow_pickle=True)
        Sref, Eref, sid_ref = ref["S"], ref["err"], ref["sid"]
        usable = [i for i in range(Sref.shape[1]) if np.isfinite(Sref[:, i]).any() and np.isfinite(S[:, i]).any()]
        med = np.nanmedian(Sref, 0)
        fill = lambda X: np.where(np.isfinite(X), X, med)  # noqa: E731
        sets = {"time": [0], "time+dist": [0, 1], "time+codes": [0, 6], "time+features": [0, 2, 3, 4, 5], "all": usable}
        sets = {k: v for k, v in sets.items() if all(c in usable for c in v)}
        res["staleness"]["auroc_logistic_fitted_on_val_select"] = {}
        pred = {}
        for nm, cols in sets.items():
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(fill(Sref)[:, cols], ref["label"])
            pred[nm] = clf.predict_proba(fill(S)[:, cols])[:, 1]
            res["staleness"]["auroc_logistic_fitted_on_val_select"][nm] = round(auroc(pred[nm], label), 4)
        # learned risk head: gradient-boosted regression of log(1 + |error|) on the staleness scores, fitted on one
        # half of the selection subjects; conformal bins calibrated on the other half
        us = np.unique(sid_ref)
        inA = np.isin(sid_ref, us[::2])
        prm = dict(objective="l2", learning_rate=0.05, num_leaves=15, min_data_in_leaf=200, verbose=-1, seed=0)
        conf, risk_sbp = {}, None
        for j, nm in enumerate(("sbp", "dbp")):
            rh = lgb.train(prm, lgb.Dataset(Sref[inA][:, usable], np.log1p(Eref[inA, j])), num_boost_round=300)
            r_now, r_cal = rh.predict(S[:, usable]), rh.predict(Sref[~inA][:, usable])
            if j == 0:
                risk_sbp = r_now
                res["staleness"]["auroc_risk_head"] = round(auroc(r_now, label), 4)
                res["staleness"]["auroc_risk_head_within_dt_quintiles"] = round(float(np.nanmean([auroc(r_now[bins == b], label[bins == b]) for b in range(5)])), 4)
            edges = np.quantile(r_cal, [0.25, 0.5, 0.75])
            bc, bn = np.digitize(r_cal, edges), np.digitize(r_now, edges)
            qb = [float(np.quantile(Eref[~inA][bc == b, j], 0.9)) for b in range(4)]
            qg = float(np.quantile(Eref[~inA][:, j], 0.9))
            width = np.array(qb)[bn]
            conf[nm] = {"coverage_mondrian": round(float((err[:, j] <= width).mean()), 4), "mean_halfwidth_mondrian": round(float(width.mean()), 3),
                        "coverage_global": round(float((err[:, j] <= qg).mean()), 4), "halfwidth_global": round(qg, 3),
                        "halfwidth_by_bin": [round(x, 3) for x in qb],
                        "coverage_by_bin": [round(float((err[bn == b, j] <= qb[b]).mean()), 4) if (bn == b).any() else None for b in range(4)]}
        res["conformal_90"] = conf
        # claim test R3-3 and the main staleness score: AUROC differences with subject-bootstrap CIs
        brng = np.random.default_rng(1)
        diffs = {"risk_head_minus_time": boot_auroc_diff(risk_sbp, pred["time"], label, W["sid"], brng)}
        if "time+dist" in pred:
            diffs["time+dist_minus_time"] = boot_auroc_diff(pred["time+dist"], pred["time"], label, W["sid"], brng)
        if "all" in pred and "time+features" in pred:
            diffs["all_minus_time+features"] = boot_auroc_diff(pred["all"], pred["time+features"], label, W["sid"], brng)
        res["staleness"]["auroc_difference_ci"] = diffs
        order = np.argsort(-risk_sbp)
        res["abstention_sbp_mae"] = {f"{x}%": round(float(err[np.sort(order[int(len(order) * x / 100):]), 0].mean()), 3) for x in (0, 10, 20, 30)}
    # 6. detection of large changes since the last reading (the last reading itself cannot detect any: AUROC 0.5)
    res["change_detection"] = {}
    for key in change_windows:     # schedule order; one schedule's windows in memory at a time
        wins = single_windows if key == "single" else stored_windows(key)
        Wc = {k: np.concatenate([w[k] for w in wins]) for k in ("y", "last", "fused", "cal", "free", "dt")}
        dtrue = Wc["y"][:, 0] - Wc["last"][:, 0]
        out = {}
        for evn, lab, sgn in (("abs_ge20", np.abs(dtrue) >= 20, 0), ("fall_ge20", dtrue <= -20, -1), ("rise_ge20", dtrue >= 20, 1)):
            row = {"prevalence": round(float(lab.mean()), 4), "n_events": int(lab.sum())}
            for est in ("fused", "cal", "free"):
                pc = Wc[est][:, 0] - Wc["last"][:, 0]
                sc = np.abs(pc) if sgn == 0 else sgn * pc
                row[est] = round(auroc(sc, lab), 4)
                if est == "fused" and lab.any() and (~lab).any():
                    thr = np.quantile(sc[~lab], 0.9)
                    row["fused_sensitivity_at_90spec"] = round(float((sc[lab] > thr).mean()), 4)
            row["time_only"] = round(auroc(np.log1p(Wc["dt"]), lab), 4)
            out[evn] = row
        res["change_detection"][key] = out
    with open(os.path.join(OUT_DIR, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("break-even:", res["break_even"], "| staleness:", json.dumps(res["staleness"]), f"[{time.time() - t0:.0f}s]", flush=True)
    shutil.rmtree(ck_dir, ignore_errors=True)   # the run is complete; its outputs are the files written above


if __name__ == "__main__":
    main()
