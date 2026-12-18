"""Real cuff readings (pre-specified analysis, protocol Section 7): alignment of PulseDB recordings to VitalDB case time
and extraction of the oscillometric cuff readings.

Alignment: the PulseDB window times are seconds from the start of the recording; VitalDB tracks use seconds from the
start of the case. The offset is the whole second that minimises the median absolute difference between the PulseDB
window SBP labels and the mean of the monitor's arterial SBP (Solar8000/ART_SBP, values outside 40-260 mmHg ignored)
over each window's 10 s (coarse search in 10-s steps, then 1-s refinement). A person is used only if that median is
5 mmHg or less.
Cuff readings: the monitor repeats the last cuff values until the next measurement, so a reading is a change of the
displayed (SBP, DBP) pair; its time is the first row showing the new values. Readings need 40 <= SBP <= 260,
20 <= DBP <= 200 and SBP > DBP.
Usage: python realcuff.py --align --split val_select   (writes the alignment table to the data folder)
"""
import argparse
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TRACKS = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "vitaldb_tracks")
LINK = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "vitaldb_clinical", "pulsedb_to_vitaldb.csv")
OUT = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "vitaldb_clinical")
MAX_MEDIAN_DIFF = 5.0


def read_track(caseid, name):
    p = os.path.join(TRACKS, str(int(caseid)), name.replace("/", "_") + ".csv.gz")
    if not os.path.exists(p):
        return None
    with gzip.open(p, "rt") as fh:
        d = pd.read_csv(fh)
    d.columns = ["t", "v"]
    return d.dropna()


def per_second(track, t_end):
    """Arterial SBP on a 1-s grid (sample and hold between monitor rows); NaN where invalid or before the first row."""
    tr = track[(track["v"] >= 40) & (track["v"] <= 260)]
    grid = np.full(int(np.ceil(t_end)) + 12, np.nan)
    if tr.empty:
        return grid
    t = np.floor(tr["t"].to_numpy()).astype(int)
    v = tr["v"].to_numpy(float)
    idx = np.searchsorted(t, np.arange(grid.size), side="right") - 1
    ok = (idx >= 0) & ((np.arange(grid.size) - t[np.clip(idx, 0, None)]) <= 10)   # hold at most 10 s
    grid[ok] = v[idx[ok]]
    return grid


def align(T, sbp, art_grid):
    """Offset (s) and the median absolute difference at that offset; T: window start times (s), sbp: labels."""
    valid = np.isfinite(art_grid)
    c_v = np.concatenate([[0.0], np.cumsum(np.where(valid, art_grid, 0.0))])
    c_n = np.concatenate([[0], np.cumsum(valid)])
    t0 = np.floor(T).astype(int)
    span = art_grid.size - 11 - int(t0.max())
    if span <= 0:
        return None, np.inf

    def score(offsets):
        a = t0[None, :] + offsets[:, None]
        n = c_n[a + 10] - c_n[a]
        m = np.where(n >= 5, (c_v[a + 10] - c_v[a]) / np.maximum(n, 1), np.nan)
        d = np.abs(m - sbp[None, :])
        cnt = np.isfinite(d).sum(1)
        med = np.where(cnt >= 0.5 * T.size, np.nanmedian(np.where(np.isfinite(d), d, np.nan), 1), np.inf)
        return med

    coarse = np.arange(0, span, 10)
    best_c = np.inf, None
    for c0 in range(0, coarse.size, 500):
        part = coarse[c0:c0 + 500]
        with np.errstate(all="ignore"):
            med = score(part)
        k = int(np.argmin(med))
        if med[k] < best_c[0]:
            best_c = (med[k], part[k])
    if best_c[1] is None:
        return None, np.inf
    fine = np.arange(max(0, best_c[1] - 10), min(span, best_c[1] + 11))
    with np.errstate(all="ignore"):
        med = score(fine)
    k = int(np.argmin(med))
    return int(fine[k]), float(med[k])


def cuff_readings(caseid):
    s, d = read_track(caseid, "Solar8000/NIBP_SBP"), read_track(caseid, "Solar8000/NIBP_DBP")
    if s is None or d is None:
        return pd.DataFrame(columns=["t", "sbp", "dbp"])
    m = s.merge(d, on="t", suffixes=("_s", "_d"))
    m = m[(m["v_s"] >= 40) & (m["v_s"] <= 260) & (m["v_d"] >= 20) & (m["v_d"] <= 200) & (m["v_s"] > m["v_d"])]
    pair = list(zip(m["v_s"], m["v_d"]))
    keep = [i == 0 or pair[i] != pair[i - 1] for i in range(len(pair))]
    r = m[np.array(keep, bool)] if len(pair) else m
    return pd.DataFrame({"t": r["t"].to_numpy(float), "sbp": r["v_s"].to_numpy(float), "dbp": r["v_d"].to_numpy(float)})


def cuff_groups(s, cuffs_clip):
    """Readings at the cuff times (clip seconds): (calibration windows, scored windows, calibration end), the cuff values,
    and a copy of the person's labels in which each reading's calibration windows carry the cuff values (so that every
    estimator uses the cuff as its reference; scored windows keep the arterial labels)."""
    events = cuffs_clip.sort_values("t").reset_index(drop=True)
    groups, refs, art = [], [], []
    sbp, dbp = s.sbp.copy(), s.dbp.copy()
    used = np.zeros(sbp.size, bool)
    for i, e in events.iterrows():
        nxt = events["t"][i + 1] if i + 1 < len(events) else np.inf
        cal = s.anchor_group(e["t"])
        if cal.size == 0 or used[cal].any():
            continue
        cal_end = s.T[cal].max()
        if cal_end >= nxt:
            continue
        test = np.where((s.T > cal_end) & (s.T < nxt))[0]
        if test.size == 0:
            continue
        art.append([float(s.sbp[cal].mean()), float(s.dbp[cal].mean())])
        sbp[cal], dbp[cal] = e["sbp"], e["dbp"]
        used[cal] = True
        groups.append((cal, test, cal_end))
        refs.append([e["sbp"], e["dbp"]])
    return groups, np.array(refs), np.array(art), sbp, dbp


def evaluate(a):
    import copy
    import pickle
    import torch
    import train as T
    import protocol_eval as PE
    al = pd.read_csv(os.path.join(OUT, f"realcuff_alignment_{a.split}.csv"))
    al = al[al["status"] == "aligned"].set_index("subject")
    if a.trees:
        from baseline_trees import TreePredictor
        with open(os.path.join(T.RUNS, a.trees + ".pkl"), "rb") as fh:
            tp = TreePredictor(pickle.load(fh))
        name, predict = a.trees, (lambda s, g: tp.predict_groups(s, g, 0.0, None))
    else:
        j = json.load(open(os.path.join(T.REP, a.model + ".json")))

        class A:
            pass
        args = A()
        args.__dict__.update(j["args"])
        m, sensors = T.build(args)
        m.load_state_dict(torch.load(os.path.join(T.RUNS, a.model + ".pt"), map_location=T.DEV))
        m.eval()
        mu = np.array(j["mu"], np.float32)
        name, predict = a.model, (lambda s, g: T.predict_groups(m, sensors, s, args, mu, g))
    ests = list(T.ESTIMATORS)
    BINS = [(0, 5), (5, 10), (10, 20), (20, 60), (60, 1e9)]
    per, per_bin, diffs, n_cuffs = {k: [] for k in ests}, {b: {k: [] for k in ("last", "fused")} for b in BINS}, [], []
    for s in PE.load_split(a.split):
        if s.sid not in al.index:
            continue
        off = float(al.loc[s.sid, "offset_s"])
        cuffs = cuff_readings(int(al.loc[s.sid, "caseid"]))
        cuffs = cuffs.assign(t=cuffs["t"] - off + s.T.min())
        cuffs = cuffs[(cuffs["t"] >= s.T.min()) & (cuffs["t"] <= s.T.max() - 60)]
        groups, refs, art, sbp, dbp = cuff_groups(s, cuffs)
        if len(groups) < 2:
            continue
        s2 = copy.copy(s)
        s2.sbp, s2.dbp = sbp, dbp
        r = predict(s2, groups)
        n_cuffs.append(len(groups))
        diffs.append(refs - art)
        for k in ests:
            per[k].append(np.abs(r[k] - r["y"]).mean(0))
        for lo, hi in BINS:
            mk = (r["dt"] >= lo) & (r["dt"] < hi)
            if mk.any():
                for k in ("last", "fused"):
                    per_bin[(lo, hi)][k].append(np.abs(r[k][mk, 0] - r["y"][mk, 0]).mean())
    rng = np.random.default_rng(0)
    P = {k: np.array(v) for k, v in per.items()}
    D = np.concatenate(diffs) if diffs else np.zeros((0, 2))
    res = {"name": name, "split": a.split, "n_persons": int(P["last"].shape[0]), "cuff_readings_per_person_median": float(np.median(n_cuffs)) if n_cuffs else 0,
           "mae": {k: P[k].mean(0).round(3).tolist() for k in P},
           "gain_vs_last": {k: {"sbp": PE.boot(P["last"][:, 0] - P[k][:, 0], rng), "dbp": PE.boot(P["last"][:, 1] - P[k][:, 1], rng)} for k in ests if k != "last"},
           "gain_vs_last_by_time_since_cuff_sbp": {f"{lo}-{hi if hi < 1e9 else 'end'}": {"n_persons": len(v["last"]), "gain": PE.boot(np.array(v["last"]) - np.array(v["fused"]), rng)}
                                                   for (lo, hi), v in per_bin.items() if len(v["last"]) >= 5},
           "cuff_minus_arterial_at_cuff_times": {"sbp_mean_sd": [round(float(D[:, 0].mean()), 2), round(float(D[:, 0].std()), 2)],
                                                 "dbp_mean_sd": [round(float(D[:, 1].mean()), 2), round(float(D[:, 1].std()), 2)], "n_readings": int(D.shape[0])}}
    tag = f"realcuff_{name}_{a.split}"
    with open(os.path.join(T.HERE, "reports", "protocol", tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("n_persons", "cuff_readings_per_person_median", "mae", "cuff_minus_arterial_at_cuff_times")}))
    print("fused gain vs last cuff (SBP):", res["gain_vs_last"]["fused"]["sbp"])


def main():
    sys.argv, argv = sys.argv[:1], sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--trees", default=None)
    a = ap.parse_args(argv)
    if a.evaluate:
        evaluate(a)
        return
    import train as T  # noqa: F401
    import protocol_eval as PE
    lk = pd.read_csv(LINK)
    lk = lk[lk["caseid"] > 0].set_index("subject")["caseid"]
    rows = []
    for s in PE.load_split(a.split):
        if s.sid not in lk.index:
            rows.append({"subject": s.sid, "status": "not linked"})
            continue
        cid = int(lk[s.sid])
        art = read_track(cid, "Solar8000/ART_SBP")
        if art is None:
            rows.append({"subject": s.sid, "caseid": cid, "status": "no arterial track"})
            continue
        grid = per_second(art, art["t"].max())
        off, med = align(s.T - s.T.min(), s.sbp.astype(float), grid)
        cuffs = cuff_readings(cid)
        if off is None or med > MAX_MEDIAN_DIFF:
            rows.append({"subject": s.sid, "caseid": cid, "status": "not aligned", "median_diff": med})
            continue
        t_case = s.T - s.T.min() + off
        inside = cuffs[(cuffs["t"] >= t_case.min()) & (cuffs["t"] <= t_case.max() - 60)]
        rows.append({"subject": s.sid, "caseid": cid, "status": "aligned", "offset_s": off, "median_diff": round(med, 2),
                     "cuffs_in_recording": int(len(inside)), "recording_min": round(float((s.T.max() - s.T.min()) / 60), 1)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"realcuff_alignment_{a.split}.csv"), index=False)
    al = df[df["status"] == "aligned"]
    print(df["status"].value_counts().to_dict())
    if len(al):
        print(f"median difference at the offset: median {al['median_diff'].median():.2f}, 90th pct {al['median_diff'].quantile(0.9):.2f}")
        print(f"cuff readings inside the recording: median {al['cuffs_in_recording'].median():.0f}, persons with >= 2: {(al['cuffs_in_recording'] >= 2).sum()} of {len(al)}")


if __name__ == "__main__":
    main()
