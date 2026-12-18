"""Auricle records in the PulseDB packet format (external test set).

For each record: ECG and finger PPG (1 kHz) are resampled to 125 Hz (polyphase, anti-aliasing included) and cut
into consecutive 10-s windows (window start time T in s). Window labels are the mean SBP and DBP of the beats whose
reference is valid: CNAP annotation = 1 over the whole beat, SBP 50-250, DBP 20-160, SBP > DBP + 5 mmHg,
RR 300-2000 ms (beat table from auricle_beats.py). A window is included when it holds at least 3 such
beats and they are at least half of its beats. Activity = most frequent beat activity code of the window
(0 rest, 1 breath hold, 2 Valsalva, 3 exercise, 4 cold pressor). Packets are built with the PulseDB algorithm
(pulsedb_packets.build_packets), so the model sees the same representation as in training.
Output: <BP_DATA>/auricle/derived/packets_pulsedb_format/<record>.npz and .../raw125/<record>.npz (ecg, ppg, seq)
Usage: python -I code/arch/auricle_packets.py [record ids ...]
"""
import os
import sys
import time

import numpy as np
import wfdb
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import pulsedb_packets as pp  # noqa: E402
import auricle_beats as q2  # noqa: E402

OUT = os.path.join(os.environ.get("BP_DATA", "data"), "auricle", "derived", "packets_pulsedb_format")
RAWOUT = os.path.join(OUT, "raw125")
os.makedirs(RAWOUT, exist_ok=True)
WIN = 1250


def record(rid):
    out = os.path.join(OUT, rid + ".npz")
    if os.path.exists(out):
        return "cached"
    df = q2.beats_for_record(rid)
    path = os.path.join(q2.ROOT, "data", rid, rid)
    rec = wfdb.rdrecord(path, channel_names=["ECG", "PPG_Finger"])
    if int(rec.fs) != 1000:
        return f"FAILED unexpected fs {rec.fs}"
    x = np.nan_to_num(rec.p_signal).T
    x125 = resample_poly(x, 1, 8, axis=1)
    W = x125.shape[1] // WIN
    ecg = x125[0, :W * WIN].reshape(W, WIN)
    ppg = x125[1, :W * WIN].reshape(W, WIN)
    T = np.arange(W) * 10.0
    t_beat = df["r"].to_numpy() / 1000.0
    win = (t_beat // 10).astype(int)
    lab_ok = (df["cnap_ok"] & df["SBP"].between(50, 250) & df["DBP"].between(20, 160)
              & (df["SBP"] > df["DBP"] + 5) & df["RR"].between(300, 2000)).to_numpy()
    sbp, dbp = np.full(W, np.nan, np.float32), np.full(W, np.nan, np.float32)
    act, include = np.full(W, -1, np.int8), np.zeros(W, np.int8)
    for w in range(W):
        mk = win == w
        if not mk.any():
            continue
        good = mk & lab_ok
        a = df["activity"].to_numpy()[mk]
        act[w] = np.bincount(a[a >= 0]).argmax() if (a >= 0).any() else -1
        if good.sum() >= 3 and good.sum() >= 0.5 * mk.sum():
            sbp[w], dbp[w] = df["SBP"].to_numpy()[good].mean(), df["DBP"].to_numpy()[good].mean()
            include[w] = 1
    try:
        arr, lag0 = pp.build_packets(ecg, ppg, T)
    except ValueError as e:
        return "FAILED " + str(e)
    np.savez_compressed(os.path.join(RAWOUT, rid + ".npz"), ecg=ecg.astype(np.float16), ppg=ppg.astype(np.float16), seq=np.arange(1, W + 1, dtype=np.int32))
    np.savez_compressed(out, **arr, sbp=np.nan_to_num(sbp), dbp=np.nan_to_num(dbp), T=T, include=include, activity=act,
                        role=np.array("auricle"), group=np.array(rid.split("_")[0]), lag0_ms=np.array(lag0 * 1000.0 / pp.FS))
    return (f"ok windows {W} labelled {int(include.sum())} beats/window {arr['beat_mask'].sum(1).mean():.1f} "
            f"ppg_ok {arr['q_ppg'][arr['beat_mask']].mean():.2f} lag0 {lag0 * 8} ms")


def main():
    ids = sys.argv[1:] or sorted(d for d in os.listdir(os.path.join(q2.ROOT, "data")) if os.path.isdir(os.path.join(q2.ROOT, "data", d)))
    t0 = time.time()
    for i, rid in enumerate(ids):
        try:
            msg = record(rid)
        except Exception as e:
            msg = "FAILED " + repr(e)
        print(f"{i + 1}/{len(ids)} {rid}: {msg} [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
