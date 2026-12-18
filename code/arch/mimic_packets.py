"""MIMIC-III part of PulseDB v2 in the packet format (second external test set; protocol amendment 1).

Input : <BP_DATA>/mimic/extracted/<id>.npz written by code/arch/pulsedb_convert.py (same fields as the VitalDB part).
Output: <BP_DATA>/mimic/packets/<id>.npz with exactly the fields of the VitalDB packets (pulsedb_packets.subject),
        role "mimic". Packets are built with pulsedb_packets.build_packets, unchanged.
Files still being written by the converter are left for a later pass (only files older than two minutes are read).
Usage: python -I code/arch/mimic_packets.py [--workers 8]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pulsedb_packets as pp  # noqa: E402

SRC = os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "extracted")
OUT = os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "packets")


def subject(sid):
    out = os.path.join(OUT, sid + ".npz")
    if os.path.exists(out):
        return sid, "cached"
    try:
        z = np.load(os.path.join(SRC, sid + ".npz"), allow_pickle=False)
        T = z["T"].astype(np.float64)
        ecg, ppg, sbp, dbp, inc = z["ecg"], z["ppg"], z["sbp"], z["dbp"], z["include"]
    except Exception as e:
        return sid, "UNREADABLE " + str(e)[:60]
    try:
        arr, lag0 = pp.build_packets(ecg, ppg, T)
    except ValueError as e:
        return sid, "FAILED " + str(e)
    np.savez_compressed(out, **arr, sbp=sbp, dbp=dbp, T=T, include=inc, role=np.array("mimic"),
                        lag0_ms=np.array(lag0 * 1000.0 / pp.FS))
    return sid, f"ok windows {T.size} beats/window {arr['beat_mask'].sum(1).mean():.1f} ppg_ok {arr['q_ppg'][arr['beat_mask']].mean():.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    now = time.time()
    ids = sorted(f[:-4] for f in os.listdir(SRC) if f.endswith(".npz") and now - os.path.getmtime(os.path.join(SRC, f)) > 120)
    todo = [s for s in ids if not os.path.exists(os.path.join(OUT, s + ".npz"))]
    print(f"{len(ids)} converted subjects ready, {len(todo)} to build", flush=True)
    t0, n_ok = time.time(), 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (sid, msg) in enumerate(ex.map(subject, todo, chunksize=2)):
            n_ok += msg.startswith("ok")
            if not msg.startswith("ok") or (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(todo)} {sid}: {msg} [{time.time() - t0:.0f}s]", flush=True)
    print(f"done: {n_ok} built of {len(todo)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
