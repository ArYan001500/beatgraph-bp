"""Beat packets from PulseDB v2 (VitalDB part) for the beat-packet graph model.

Input : <BP_DATA>/pulsedb_v2/extracted/pXXXXXX.npz (10-s windows at 125 Hz: ecg, ppg raw amplitude; sbp, dbp; T)
Output: <BP_DATA>/pulsedb_v2/packets/pXXXXXX.npz with, per window and beat (K = 16, padded):
  pk_ecg, pk_ppg      (W, K, 1, 64) float16   packet shape, z-scored per packet
  size_ecg, size_ppg  (W, K, 1)     float16   log(packet SD / median packet SD of the subject's first 20 windows)
  desc_ecg, desc_ppg  (W, K, 8)     float16   descriptors (see describe())
  lat_ecg, lat_ppg    (W, K)        float16   event latency after the R-peak (ms): ECG 0, PPG steepest upstroke
  q_ecg, q_ppg        (W, K)        bool      packet usable
  beat_time, rr       (W, K)        float32   R-peak time from window start (ms); RR interval (ms)
  beat_mask           (W, K)        bool
  sbp, dbp, T, include, role
Packets: ECG [-200, 600) ms around each R-peak; PPG [-250, 550) ms around its own steepest upstroke
(100 samples at 125 Hz -> 64 points). The upstroke of each beat is searched within +-150 ms of the
subject's typical R-to-upstroke lag (from the R-locked ensemble of the first 30 windows), because in
this database the PPG channel lags the ECG by about 700 ms (measured on four subjects: 712-760 ms),
far more than physiological pulse arrival; delays are therefore used relative to each subject's
calibration windows downstream.
Calibration-relative size uses the subject's first 20 windows in time only (deployable).
Usage: python -I code/arch/pulsedb_packets.py [subject ids ...]   (no ids = all subjects)
"""
import json
import os
import sys
import time

from ecg_rpeaks import ecg_rpeaks
import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "extracted")
OUT = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "packets")
FS, K, L = 125, 16, 64
ECG_W, PPG_W = (-25, 75), (-31, 69)  # samples at 125 Hz (PPG relative to its upstroke)
SEARCH = 19  # +-150 ms search around the subject's typical lag
os.makedirs(OUT, exist_ok=True)


def bp(x, lo, hi):
    return sosfiltfilt(butter(3, [lo, hi], btype="band", fs=FS, output="sos"), x, axis=-1)


def resample(seg):
    return np.interp(np.linspace(0, seg.size - 1, L), np.arange(seg.size), seg)


def describe(p, sd):
    """8 descriptors of a z-scored packet p (64 points spanning 800 ms; 12.5 ms per point)."""
    dt = 800.0 / L
    d1 = np.gradient(p)
    d2 = np.gradient(d1)
    ipk = int(np.argmax(p))
    half = p[ipk] - 0.5 * (p[ipk] - p.min())
    above = np.flatnonzero(p >= half)
    spec = np.abs(np.fft.rfft(p))
    cen = float((spec * np.arange(spec.size)).sum() / (spec.sum() + 1e-9)) / spec.size
    return np.array([np.log(sd + 1e-9), d1.max(), np.argmax(d1) * dt, ipk * dt, (above.max() - above.min()) * dt if above.size else 0.0,
                     d2.min(), np.argmin(d2) * dt, cen], dtype=np.float32)


def subject(sid):
    out = os.path.join(OUT, sid + ".npz")
    if os.path.exists(out):
        return "cached"
    z = np.load(os.path.join(SRC, sid + ".npz"), allow_pickle=False)
    T = z["T"].astype(np.float64)
    try:
        arr, lag0 = build_packets(z["ecg"], z["ppg"], T)
    except ValueError as e:
        return "FAILED " + str(e)
    roles = json.load(open(os.path.join(SRC, "v1_roles.json"), encoding="utf-8"))
    np.savez_compressed(out, **arr, sbp=z["sbp"], dbp=z["dbp"], T=T, include=z["include"],
                        role=np.array(roles.get(sid, {}).get("role", "unknown")), lag0_ms=np.array(lag0 * 1000.0 / FS))
    return f"ok windows {T.size} beats/window {arr['beat_mask'].sum(1).mean():.1f} ppg_ok {arr['q_ppg'][arr['beat_mask']].mean():.2f}"


def build_packets(ecg_raw, ppg_raw, T):
    """Packets for windows (W, 1250) of ECG and finger PPG at 125 Hz with window start times T (s).
    Returns (arrays, lag0 in samples); raises ValueError when too few beats exist for the PPG lag."""
    ecg_all = np.nan_to_num(np.asarray(ecg_raw, np.float32))
    ppg_all = np.nan_to_num(np.asarray(ppg_raw, np.float32))
    W = ecg_all.shape[0]
    order = np.argsort(T)
    ecg_f = bp(ecg_all, 0.5, 40.0)
    ppg_f = bp(ppg_all, 0.5, 10.0)
    # subject-level polarity: ECG R-peaks positive; PPG upstroke steeper than decay
    if np.median(-ecg_f.min(1)) > np.median(ecg_f.max(1)):
        ecg_f = -ecg_f
    arr = {k: np.zeros(s, d) for k, s, d in [
        ("pk_ecg", (W, K, 1, L), np.float16), ("pk_ppg", (W, K, 1, L), np.float16), ("size_ecg", (W, K, 1), np.float32),
        ("size_ppg", (W, K, 1), np.float32), ("desc_ecg", (W, K, 8), np.float16), ("desc_ppg", (W, K, 8), np.float16),
        ("lat_ecg", (W, K), np.float16), ("lat_ppg", (W, K), np.float16), ("q_ecg", (W, K), bool), ("q_ppg", (W, K), bool),
        ("beat_time", (W, K), np.float32), ("rr", (W, K), np.float32), ("beat_mask", (W, K), bool)]}
    sd_e = np.full((W, K), np.nan, np.float32)
    sd_p = np.full((W, K), np.nan, np.float32)
    n = ecg_f.shape[1]
    # R-peaks for every window
    peaks = []
    for w in range(W):
        try:
            info = {"ECG_R_Peaks": ecg_rpeaks(ecg_f[w], FS)}
            peaks.append(np.asarray(info["ECG_R_Peaks"], int))
        except Exception:
            peaks.append(np.zeros(0, int))
    # subject-level PPG polarity and typical R-to-upstroke lag from the first 30 windows in time
    segs = [ppg_f[w, i:i + 190] for w in order[:30] for i in peaks[w] if i + 190 <= n]
    if len(segs) < 10:
        raise ValueError("too few beats for the PPG lag")
    ens = np.mean(segs, 0)
    d_ens = np.gradient(ens)
    sgn = 1.0 if d_ens.max() >= -d_ens.min() else -1.0
    lag0 = int(np.argmax(sgn * d_ens))  # samples
    dppg = np.gradient(sgn * ppg_f, axis=1)
    for w in range(W):
        r = peaks[w]
        if r.size < 3:
            continue
        rr = np.append(np.diff(r), np.diff(r)[-1]) * 1000.0 / FS
        j = 0
        for i, rri in zip(r, rr):
            lo, hi = i + lag0 - SEARCH, i + lag0 + SEARCH
            if i + ECG_W[0] < 0 or i + ECG_W[1] > n or lo < 0 or hi > n:
                continue
            u = lo + int(np.argmax(dppg[w, lo:hi]))
            if u + PPG_W[0] < 0 or u + PPG_W[1] > n or j >= K:
                continue
            e = resample(ecg_f[w, i + ECG_W[0]: i + ECG_W[1]])
            p = resample(sgn * ppg_f[w, u + PPG_W[0]: u + PPG_W[1]])
            se, sp = e.std(), p.std()
            ez, pz = (e - e.mean()) / (se + 1e-9), (p - p.mean()) / (sp + 1e-9)
            arr["pk_ecg"][w, j, 0], arr["pk_ppg"][w, j, 0] = ez, pz
            arr["desc_ecg"][w, j], arr["desc_ppg"][w, j] = describe(ez, se), describe(pz, sp)
            arr["lat_ppg"][w, j] = (u - i) * 1000.0 / FS
            # usable: plausible RR; PPG upstroke not on the search border and followed by the systolic peak
            ipk, islope = int(np.argmax(pz)), int(np.argmax(np.gradient(pz)))
            arr["q_ecg"][w, j] = se > 1e-6 and 300 <= rri <= 2000
            arr["q_ppg"][w, j] = sp > 1e-6 and lo < u < hi - 1 and ipk > islope
            arr["beat_time"][w, j] = i * 1000.0 / FS
            arr["rr"][w, j] = rri
            arr["beat_mask"][w, j] = True
            sd_e[w, j], sd_p[w, j] = se, sp
            j += 1
    cal = order[:20]
    ref_e = np.nanmedian(sd_e[cal]) if np.isfinite(sd_e[cal]).any() else np.nanmedian(sd_e)
    ref_p = np.nanmedian(sd_p[cal]) if np.isfinite(sd_p[cal]).any() else np.nanmedian(sd_p)
    arr["size_ecg"][..., 0] = np.clip(np.nan_to_num(np.log(sd_e / ref_e)), -3, 3)
    arr["size_ppg"][..., 0] = np.clip(np.nan_to_num(np.log(sd_p / ref_p)), -3, 3)
    arr["size_ecg"] = arr["size_ecg"].astype(np.float16)
    arr["size_ppg"] = arr["size_ppg"].astype(np.float16)
    return arr, lag0


def _safe(sid):
    try:
        return subject(sid)
    except Exception as e:
        return "FAILED " + repr(e)


def main():
    from concurrent.futures import ProcessPoolExecutor
    sids = sys.argv[1:] or sorted(f[:-4] for f in os.listdir(SRC) if f.endswith(".npz"))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, (sid, st) in enumerate(zip(sids, ex.map(_safe, sids, chunksize=4))):
            if st.startswith("FAILED") or i % 100 == 0:
                print(f"{i:5d} {sid} {st} [{time.time() - t0:.0f}s]", flush=True)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
