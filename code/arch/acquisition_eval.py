"""Exploratory: sensitivity of the models to acquisition settings of the measuring device (not in the frozen protocol).

Conditions, applied to the whole recording (a device property, so the calibration windows are affected too):
  clean    : unchanged signals rebuilt with the same pipeline (reference);
  skew_k   : the PPG is delayed by k samples relative to the ECG (k = 3 and 5, i.e. 24 and 40 ms at 125 Hz), as with
             two sensors whose clocks are not synchronized; affects only models that use both signals;
  rate_64  : ECG and PPG resampled to 64 Hz and back to 125 Hz (polyphase, anti-aliasing included);
  bits_n   : ECG and PPG requantized to n bits (n = 10 and 8) over each window's own range (best case for the device).
Packets are rebuilt with the unchanged pipeline. Reported on the reporting half of the validation set: fused SBP MAE
with one reading at the start and with a reading every 30 min, the increase over clean, and the difference of the
increase between each model and the graph (other minus graph) with a subject bootstrap 95% CI.
Usage: python acquisition_eval.py --split val_report --graph f_graph_s0 --others f_xres_ecgppg_s0,f_xres_ppg_s0
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness_eval import SRC, boot  # noqa: E402

WORK = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "acquisition")
CONDS = [("clean", 0), ("skew", 3), ("skew", 5), ("rate", 64), ("bits", 10), ("bits", 8)]


def transform(ecg, ppg, kind, p):
    ecg, ppg = ecg.astype(np.float32), ppg.astype(np.float32)
    if kind == "skew":
        ppg = np.concatenate([np.repeat(ppg[:, :1], p, 1), ppg[:, :-p]], 1)
    elif kind == "rate":
        n = ecg.shape[1]
        ecg = resample_poly(resample_poly(ecg, p, 125, axis=1), 125, p, axis=1)[:, :n].astype(np.float32)
        ppg = resample_poly(resample_poly(ppg, p, 125, axis=1), 125, p, axis=1)[:, :n].astype(np.float32)
    elif kind == "bits":
        levels = 2 ** p - 1

        def q(x):
            lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
            span = np.where(hi > lo, hi - lo, 1.0)
            return (lo + np.round((x - lo) / span * levels) * span / levels).astype(np.float32)
        ecg, ppg = q(ecg), q(ppg)
    return ecg, ppg


def rebuild(job):
    sid, kind, p, role, out_raw, out_pk = job
    import pulsedb_packets as PP
    z = np.load(os.path.join(SRC, sid + ".npz"), allow_pickle=False)
    T = z["T"].astype(np.float64)
    ecg, ppg = transform(z["ecg"], z["ppg"], kind, p)
    np.savez_compressed(os.path.join(out_raw, sid + ".npz"), ecg=ecg.astype(np.float16), ppg=ppg.astype(np.float16), T=T,
                        sbp=z["sbp"], dbp=z["dbp"], map=z["map"], seq=z["seq"], include=z["include"], age=z["age"],
                        bmi=z["bmi"], gender=z["gender"])
    try:
        arr, lag0 = PP.build_packets(ecg, ppg, T)
    except ValueError:
        return sid, False
    np.savez_compressed(os.path.join(out_pk, sid + ".npz"), **arr, sbp=z["sbp"], dbp=z["dbp"], T=T, include=z["include"],
                        role=np.array(role), lag0_ms=np.array(lag0 * 1000.0 / 125))
    return sid, True


def main():
    sys.argv, argv = sys.argv[:1], sys.argv[1:]
    import torch
    import train as T
    import protocol_eval as PE
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_report", choices=["val_report", "calfree"])
    ap.add_argument("--graph", required=True)
    ap.add_argument("--others", default="")
    a = ap.parse_args(argv)
    subjects = PE.load_split(a.split)
    sids = sorted(s.sid for s in subjects)
    role = subjects[0].role
    for kind, p in CONDS:
        base = os.path.join(WORK, a.split, f"{kind}_{p}")
        d_raw, d_pk = os.path.join(base, "raw"), os.path.join(base, "packets")
        os.makedirs(d_raw, exist_ok=True)
        os.makedirs(d_pk, exist_ok=True)
        todo = [(s, kind, p, role, d_raw, d_pk) for s in sids if not os.path.exists(os.path.join(d_pk, s + ".npz"))]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=12) as ex:
            list(ex.map(rebuild, todo))
        print(f"{kind} {p}: rebuilt {len(todo)} persons in {time.time() - t0:.0f} s", flush=True)
    models = [a.graph] + [x for x in a.others.split(",") if x]
    out_path = os.path.join(T.HERE, "reports", f"acquisition_{a.split}.json")
    res = json.load(open(out_path)).get("raw", {}) if os.path.exists(out_path) else {}
    for name in models:
        j = json.load(open(os.path.join(T.REP, name + ".json")))

        class A:
            pass
        args = A()
        args.__dict__.update(j["args"])
        m, sensors = T.build(args)
        m.load_state_dict(torch.load(os.path.join(T.RUNS, name + ".pt"), map_location=T.DEV))
        m.eval()
        mu = np.array(j["mu"], np.float32)
        res.setdefault(name, {})
        for kind, p in CONDS:
            key = f"{kind}_{p}"
            if key in res[name] or (kind == "skew" and args.ppg_only):
                continue
            base = os.path.join(WORK, a.split, key)
            per = {"single": {}, "30": {}}
            for sid in sids:
                pk = os.path.join(base, "packets", sid + ".npz")
                if not os.path.exists(pk):
                    continue
                try:
                    s = T.Subject(pk, raw_dir=os.path.join(base, "raw"))
                except Exception:
                    continue
                for sk, d in (("single", None), ("30", 30)):
                    with torch.no_grad():
                        r = T.predict_groups(m, sensors, s, args, mu, T.anchor_schedule(s, d))
                    if r["y"].shape[0]:
                        per[sk][sid] = float(np.abs(r["fused"][:, 0] - r["y"][:, 0]).mean())
            res[name][key] = per
            print(f"{name} {key}: single {np.mean(list(per['single'].values())):.2f}  every 30 min {np.mean(list(per['30'].values())):.2f}", flush=True)
            json.dump({"raw": res}, open(out_path, "w", encoding="utf-8"))
        torch.cuda.empty_cache()
    rng = np.random.default_rng(0)
    g = a.graph
    summary = {n: {k: {c: round(float(np.mean(list(v[k].values()))), 3) for c, v in res[n].items()} for k in ("single", "30")} for n in models}
    comp = {}
    for other in models[1:]:
        for c in res[other]:
            if c == "clean_0" or c not in res[g]:
                continue
            for k in ("single", "30"):
                common = sorted(set(res[g][c][k]) & set(res[g]["clean_0"][k]) & set(res[other][c][k]) & set(res[other]["clean_0"][k]))
                dg = np.array([res[g][c][k][s] - res[g]["clean_0"][k][s] for s in common])
                do = np.array([res[other][c][k][s] - res[other]["clean_0"][k][s] for s in common])
                comp[f"{other} | {c} | {k}"] = {"n": len(common), "increase_graph": round(float(dg.mean()), 3),
                                                "increase_other": round(float(do.mean()), 3), "other_minus_graph": boot(do - dg, rng)}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"split": a.split, "graph": g, "mae": summary, "increase_comparison": comp, "raw": res}, fh, indent=1)
    print("saved", out_path)


if __name__ == "__main__":
    main()
