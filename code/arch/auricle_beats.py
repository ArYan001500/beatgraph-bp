"""Beat table of an Auricle record, used by auricle_packets.py to label the Auricle windows.

For each ECG beat (NeuroKit2 R-peaks): the RR interval, the reference SBP and DBP (medians over the beat), the CNAP
validity and activity annotations, and the validity rule of the beat. The table is cached as a parquet file.
"""
import os

import neurokit2 as nk
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, hilbert, sosfiltfilt

ROOT = os.path.join(os.environ.get("BP_DATA", "data"), "auricle", "raw", "auricle-a-multimodal-wearable-sensing-dataset-for-cardiovascular-and-hemodynamic-assessment-1.0.0")
CACHE = os.path.join(os.environ.get("BP_DATA", "data"), "auricle", "derived", "beats")


def bp(x, fs, lo, hi, order=3):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def lp(x, fs, hi, order=3):
    sos = butter(order, hi, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def window_argmax(sig, r, lo, hi_abs):
    """For each beat start r[i], argmax of sig in [r+lo, r+hi_abs[i]) as an offset in samples."""
    out = np.full(r.size, np.nan)
    for i, s in enumerate(r):
        a, b = s + lo, s + int(hi_abs[i])
        if b - a < 5 or b > sig.size:
            continue
        out[i] = np.argmax(sig[a:b]) + lo
    return out


def beats_for_record(rid):
    cache = os.path.join(CACHE, rid + ".parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    path = os.path.join(ROOT, "data", rid, rid)
    hdr = wfdb.rdheader(path)
    want = ["ECG", "PPG_Finger", "PPG_Ear", "Accelerometer_X", "Accelerometer_Y", "Accelerometer_Z",
            "Digital_Stethoscope", "Systolic_BP", "Diastolic_BP", "CNAP_Annotations", "Activity_Annotations"]
    have = [c for c in want if c in hdr.sig_name]
    rec = wfdb.rdrecord(path, channel_names=have)
    fs = int(rec.fs)
    S = {n: np.nan_to_num(rec.p_signal[:, i]) for i, n in enumerate(rec.sig_name)}
    n = rec.p_signal.shape[0]
    ms = fs / 1000.0

    # polarity: R-peaks should be the dominant positive deflection (median over 10 s chunks).
    # (a rolling-window polarity check in the toolbox allocates n x 2000 floats on 30-min records)
    ecg = nk.ecg_clean(S["ECG"], sampling_rate=fs, method="neurokit")
    chunks = ecg[: (ecg.size // (10 * fs)) * 10 * fs].reshape(-1, 10 * fs)
    if np.median(-chunks.min(axis=1)) > np.median(chunks.max(axis=1)):
        ecg = -ecg
    _, info = nk.ecg_peaks(ecg, sampling_rate=fs, method="neurokit")
    r = np.asarray(info["ECG_R_Peaks"], int)
    r = r[(r > fs) & (r < n - 2 * fs)]
    rr = np.diff(r).astype(float)
    r = r[:-1]
    df = pd.DataFrame({"r": r, "RR": rr / ms})

    # PPG upstroke: polarity fixed so that the systolic upstroke is the steepest positive slope
    for name, col, lo_ms, hi_ms in [("PPG_Finger", "PAT_finger", 100, 600), ("PPG_Ear", "PAT_ear", 40, 500)]:
        if name not in S:
            df[col] = np.nan
            continue
        x = bp(S[name], fs, 0.5, 10.0)
        d = np.gradient(x)
        if -np.percentile(d, 0.5) > np.percentile(d, 99.5):
            d = -d
        hi = np.minimum(rr, hi_ms * ms)
        df[col] = window_argmax(d, r, int(lo_ms * ms), hi) / ms
    df["PTT_ear_fin"] = df["PAT_finger"] - df["PAT_ear"]

    # SCG: pick the axis with the strongest R-locked early-systolic deflection, fix its sign
    best = None
    for ax in ["Accelerometer_X", "Accelerometer_Y", "Accelerometer_Z"]:
        if ax not in S:
            continue
        x = bp(S[ax], fs, 4.0, 40.0)
        idx = r[(r > 200) & (r < n - 700)][::5]
        seg = np.stack([x[i - 100: i + 600] for i in idx])
        ens = np.median(seg, axis=0)
        early = ens[100 + 10: 100 + 180]
        base = np.std(ens[0:80]) + 1e-12
        score = np.max(np.abs(early)) / base
        sign = 1.0 if early[np.argmax(np.abs(early))] > 0 else -1.0
        if best is None or score > best[0]:
            best = (score, ax, sign, x)
    if best is not None:
        _, ax, sign, x = best
        df["PEP_proxy"] = window_argmax(sign * x, r, int(10 * ms), np.full(r.size, 180 * ms)) / ms
        df.attrs["scg_axis"] = ax
    else:
        df["PEP_proxy"] = np.nan

    # PCG: band-pass, Hilbert envelope, S1 in [0,150] ms, S2 in [250, min(0.75 RR, 600)] ms
    if "Digital_Stethoscope" in S:
        x = bp(S["Digital_Stethoscope"], fs, 25.0, 200.0)
        env = lp(np.abs(hilbert(x)), fs, 20.0)
        df["S1"] = window_argmax(env, r, 0, np.full(r.size, 150 * ms)) / ms
        s2_hi = np.minimum(0.75 * rr, 600 * ms)
        s2 = window_argmax(env[:], r, int(250 * ms), s2_hi)
        df["S2"] = s2 / ms
    else:
        df["S1"] = np.nan
        df["S2"] = np.nan
    df["LVET_proxy"] = df["S2"] - df["PEP_proxy"]
    df["PAT_minus_PEP"] = df["PAT_finger"] - df["PEP_proxy"]

    # reference pressure per beat and validity
    sbp, dbp = S["Systolic_BP"], S["Diastolic_BP"]
    cn = np.round(S["CNAP_Annotations"]) if "CNAP_Annotations" in S else np.ones(n)
    act = np.round(S["Activity_Annotations"]).astype(int) if "Activity_Annotations" in S else np.full(n, -1)
    sb, db, ok, ac = [], [], [], []
    for s, w in zip(r, rr.astype(int)):
        seg_s, seg_d, seg_c = sbp[s:s + w], dbp[s:s + w], cn[s:s + w]
        sb.append(np.median(seg_s)); db.append(np.median(seg_d)); ok.append(seg_c.min() == 1); ac.append(act[s])
    df["SBP"], df["DBP"], df["cnap_ok"], df["activity"] = sb, db, ok, ac
    df["valid"] = (df.cnap_ok & df.RR.between(300, 1600) & df.PAT_finger.between(120, 550)
                   & df.SBP.between(50, 250) & df.DBP.between(20, 160) & (df.SBP > df.DBP + 5))
    os.makedirs(CACHE, exist_ok=True)
    df.to_parquet(cache)
    return df
