"""Pre-specified robustness evaluation (full run): models' error under synthetic PPG artefacts.

Artefact types (each on a share of every window's duration after the first reading; the first reading stays clean;
seeded per person, identical for every model):
  motion  : segments of 1-3 s with two low-frequency oscillations (0.5-3 Hz, 1-3 times the window's PPG standard
            deviation) plus white noise (0.3 times it), Hann-tapered;
  dropout : segments of 1-3 s where the PPG is replaced by its local mean plus small noise (0.05 times the SD),
            as when the sensor loses contact.
Levels 0 (clean rebuild, check), 0.10 and 0.25. Packets are rebuilt from the corrupted signals with the unchanged
pipeline, so every model sees the artefacts through its own input path. Reported per split: fused SBP MAE (one reading
at the start; a reading every 30 min), the increase over level 0, and baseline-minus-graph differences of the increase
with a subject bootstrap 95% CI.
Usage: python robustness_eval.py --split val_report --graph f_graph_s0 --others f_xres_ppg_s0,... [--trees f_trees_s0]
"""
import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "robust")
SRC = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "extracted")
FS = 125
TYPES = ("motion", "dropout")
LEVELS = (0.0, 0.1, 0.25)


def corrupt(ppg, T, kind, frac, seed):
    rng = np.random.default_rng(seed)
    x = ppg.astype(np.float32).copy()
    if frac <= 0:
        return x
    t_first = T.min() + 60.0
    n = x.shape[1]
    tt = np.arange(n) / FS
    for w in range(x.shape[0]):
        if T[w] < t_first:
            continue
        sd = float(np.std(x[w])) + 1e-6
        target, used = frac * n, 0
        while used < target:
            L = int(rng.uniform(1.0, 3.0) * FS)
            s0 = int(rng.integers(0, max(1, n - L)))
            seg = slice(s0, s0 + L)
            if kind == "motion":
                f1, f2 = rng.uniform(0.5, 3.0, 2)
                a1, a2 = rng.uniform(1.0, 3.0, 2) * sd
                p1, p2 = rng.uniform(0, 2 * np.pi, 2)
                art = a1 * np.sin(2 * np.pi * f1 * tt[seg] + p1) + 0.5 * a2 * np.sin(2 * np.pi * f2 * tt[seg] + p2)
                x[w, seg] += (art + rng.normal(0, 0.3 * sd, L)) * np.hanning(L)
            else:
                x[w, seg] = x[w, seg].mean() + rng.normal(0, 0.05 * sd, L)
            used += L
    return x


def rebuild(job):
    sid, kind, frac, role, out_raw, out_pk = job
    import pulsedb_packets as PP
    z = np.load(os.path.join(SRC, sid + ".npz"), allow_pickle=False)
    T = z["T"].astype(np.float64)
    seed = int(sid[1:]) * 1000 + int(round(frac * 100)) + (500 if kind == "dropout" else 0)
    ppg = corrupt(z["ppg"], T, kind, frac, seed)
    np.savez_compressed(os.path.join(out_raw, sid + ".npz"), ecg=z["ecg"], ppg=ppg.astype(np.float16), T=T, sbp=z["sbp"],
                        dbp=z["dbp"], map=z["map"], seq=z["seq"], include=z["include"], age=z["age"], bmi=z["bmi"], gender=z["gender"])
    try:
        arr, lag0 = PP.build_packets(z["ecg"], ppg, T)
    except ValueError:
        return sid, False
    np.savez_compressed(os.path.join(out_pk, sid + ".npz"), **arr, sbp=z["sbp"], dbp=z["dbp"], T=T, include=z["include"],
                        role=np.array(role), lag0_ms=np.array(lag0 * 1000.0 / FS))
    return sid, True


def boot(d, rng, n=5000):
    bs = d[rng.integers(0, d.size, (n, d.size))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def main():
    sys.argv, argv = sys.argv[:1], sys.argv[1:]
    import torch
    import train as T
    import protocol_eval as PE
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val_report", "calfree", "val_select"])
    ap.add_argument("--graph", required=True)
    ap.add_argument("--others", default="")
    ap.add_argument("--trees", default="")
    ap.add_argument("--limit", type=int, default=None, help="code check only")
    a = ap.parse_args(argv)
    subjects = PE.load_split(a.split)[:a.limit]
    sids = sorted(s.sid for s in subjects)
    role = subjects[0].role if subjects else "unknown"
    tag = a.split + (f"_first{a.limit}" if a.limit else "")
    conds = [("clean", 0.0)] + [(k, lv) for k in TYPES for lv in LEVELS if lv > 0]
    for kind, lv in conds:
        base = os.path.join(WORK, tag, f"{kind}_{lv}")
        d_raw, d_pk = os.path.join(base, "raw"), os.path.join(base, "packets")
        os.makedirs(d_raw, exist_ok=True)
        os.makedirs(d_pk, exist_ok=True)
        todo = [(s, "motion" if kind == "clean" else kind, lv, role, d_raw, d_pk) for s in sids if not os.path.exists(os.path.join(d_pk, s + ".npz"))]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=16) as ex:
            list(ex.map(rebuild, todo))
        print(f"{kind} {lv}: rebuilt {len(todo)} persons in {time.time() - t0:.0f} s", flush=True)
    models = [a.graph] + [x for x in a.others.split(",") if x] + [x for x in a.trees.split(",") if x]
    out_path = os.path.join(T.HERE, "reports", "protocol", f"robustness_{tag}.json")
    res = json.load(open(out_path)).get("raw", {}) if os.path.exists(out_path) else {}
    for name in models:
        if name in res and all(f"{k}_{lv}" in res[name] for k, lv in conds):
            continue
        if name in [x for x in a.trees.split(",") if x]:
            from baseline_trees import TreePredictor
            with open(os.path.join(T.RUNS, name + ".pkl"), "rb") as fh:
                tp = TreePredictor(pickle.load(fh))
            predict = lambda s, g: tp.predict_groups(s, g, 0.0, None)  # noqa: E731
        else:
            j = json.load(open(os.path.join(T.REP, name + ".json")))

            class A:
                pass
            args = A()
            args.__dict__.update(j["args"])
            m, sensors = T.build(args)
            m.load_state_dict(torch.load(os.path.join(T.RUNS, name + ".pt"), map_location=T.DEV))
            m.eval()
            mu = np.array(j["mu"], np.float32)
            predict = lambda s, g, m=m, sensors=sensors, args=args, mu=mu: T.predict_groups(m, sensors, s, args, mu, g)  # noqa: E731
        res[name] = {}
        for kind, lv in conds:
            base = os.path.join(WORK, tag, f"{kind}_{lv}")
            per = {"single": {}, "30": {}}
            for sid in sids:
                p = os.path.join(base, "packets", sid + ".npz")
                if not os.path.exists(p):
                    continue
                try:
                    s = T.Subject(p, raw_dir=os.path.join(base, "raw"))
                except Exception:
                    continue
                for key, d in (("single", None), ("30", 30)):
                    r = predict(s, T.anchor_schedule(s, d))
                    if r["y"].shape[0]:
                        per[key][sid] = float(np.abs(r["fused"][:, 0] - r["y"][:, 0]).mean())
            res[name][f"{kind}_{lv}"] = per
            print(f"{name} {kind} {lv}: single {np.mean(list(per['single'].values())):.2f}  every 30 min {np.mean(list(per['30'].values())):.2f}", flush=True)
        torch.cuda.empty_cache()
        json.dump({"raw": res}, open(out_path, "w", encoding="utf-8"))   # partial results (restartable)
    rng = np.random.default_rng(0)
    summary, comp = {}, {}
    for name in models:
        summary[name] = {k: {c: round(float(np.mean(list(v[k].values()))), 3) for c, v in res[name].items()} for k in ("single", "30")}
    g = a.graph
    for other in models[1:]:
        for kind, lv in conds:
            if kind == "clean":
                continue
            c = f"{kind}_{lv}"
            for key in ("single", "30"):
                common = sorted(set(res[g][c][key]) & set(res[other][c][key]) & set(res[g]["clean_0.0"][key]) & set(res[other]["clean_0.0"][key]))
                dg = np.array([res[g][c][key][s] - res[g]["clean_0.0"][key][s] for s in common])
                do = np.array([res[other][c][key][s] - res[other]["clean_0.0"][key][s] for s in common])
                comp[f"{other} | {c} | {key}"] = {"n": len(common), "increase_graph": round(float(dg.mean()), 3),
                                                  "increase_other": round(float(do.mean()), 3), "other_minus_graph": boot(do - dg, rng)}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"split": a.split, "graph": g, "mae": summary, "increase_comparison": comp, "raw": res}, fh, indent=1)
    print("saved", out_path)


if __name__ == "__main__":
    main()
