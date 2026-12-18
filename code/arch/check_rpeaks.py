"""Check that ecg_rpeaks.ecg_rpeaks gives the same beat packets as NeuroKit2's ecg_peaks(method="neurokit").
For --n subjects per database (fixed seed; VitalDB and MIMIC extracted windows), pulsedb_packets.build_packets is run
twice, once with each R-peak detector, and every output array is compared for exact equality.
Usage: python -I code/arch/check_rpeaks.py --n 100
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import neurokit2 as nk      # noqa: E402
import numpy as np          # noqa: E402

import ecg_rpeaks as R      # noqa: E402
import pulsedb_packets as P  # noqa: E402

DIRS = {"vitaldb": os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "extracted"), "mimic": os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "extracted")}


def nk_rpeaks(x, fs):
    return nk.ecg_peaks(x, sampling_rate=fs, method="neurokit")[1]["ECG_R_Peaks"]


def one(path):
    z = np.load(path, allow_pickle=False)
    ecg, ppg, T = z["ecg"], z["ppg"], z["T"].astype(np.float64)
    out = {}
    for tag, fn in (("nk", nk_rpeaks), ("new", R.ecg_rpeaks)):
        P.ecg_rpeaks = fn
        try:
            out[tag] = P.build_packets(ecg, ppg, T)
        except ValueError as e:
            out[tag] = "ValueError: " + str(e)
    a, b = out["nk"], out["new"]
    if isinstance(a, str) or isinstance(b, str):
        return os.path.basename(path), int(T.size), a == b, "error path"
    same = a[1] == b[1] and all(np.array_equal(a[0][k], b[0][k], equal_nan=True) for k in a[0])
    # direct peak comparison on every window
    ef = P.bp(ecg, 0.5, 40.0)
    if np.median(-ef.min(1)) > np.median(ef.max(1)):
        ef = -ef
    npk, diff = 0, 0
    for w in range(ef.shape[0]):
        try:
            p0 = np.asarray(nk.ecg_peaks(ef[w], sampling_rate=P.FS, method="neurokit")[1]["ECG_R_Peaks"], int)
        except Exception:
            p0 = np.zeros(0, int)
        p1 = R.ecg_rpeaks(ef[w], P.FS)
        npk += p0.size
        diff += int(not np.array_equal(p0, p1))
    return os.path.basename(path), int(T.size), bool(same), {"peaks": npk, "windows_with_diff": diff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for db, d in DIRS.items():
        files = sorted(glob.glob(os.path.join(d, "p*.npz")))
        pick = [files[i] for i in sorted(rng.choice(len(files), min(a.n, len(files)), replace=False))]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, pick))
        res[db] = {"subjects": len(rows), "windows": sum(r[1] for r in rows),
                   "packets_identical_subjects": sum(bool(r[2]) for r in rows),
                   "r_peaks": sum(r[3]["peaks"] for r in rows if isinstance(r[3], dict)),
                   "windows_with_peak_difference": sum(r[3]["windows_with_diff"] for r in rows if isinstance(r[3], dict)),
                   "not_identical": [r[0] for r in rows if not r[2]]}
        print(db, json.dumps(res[db]), flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "..", "reports", "cost", "check_rpeaks.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
