"""Check of causal preprocessing (response to review): how much do the three person-level references of the packet
builder change when they are computed only from data available at the first reading?

The frozen builder (pulsedb_packets.build_packets) sets, per person: (1) the ECG polarity from all windows of the
source file, (2) the PPG polarity and typical R-to-upstroke lag from the first 30 windows of the file in time, and
(3) the packet size reference from the first 20 windows in time. Here each reference is recomputed causally from the
calibration windows of the first reading only (included windows in the first 60 s of the analysed recording) and
compared with the stored value.
Output: reports/posthoc/prefix_invariance.json
Usage: python check_prefix_invariance.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pulsedb_packets import FS, bp, ecg_rpeaks  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROT = os.path.join(HERE, "reports", "protocol")
SRC = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "extracted")
PK = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "packets")
SPLITS = ["val_report", "calfree", "aami", "unused"]


def references(ecg_f, ppg_f, idx):
    """ECG polarity, PPG lag (samples) and PPG polarity computed from windows idx (already filtered)."""
    ecg_pol = bool(np.median(-ecg_f[idx].min(1)) > np.median(ecg_f[idx].max(1)))
    e = -ecg_f if ecg_pol else ecg_f
    n = e.shape[1]
    segs = []
    for w in idx:
        try:
            pk = np.asarray(ecg_rpeaks(e[w], FS), int)
        except Exception:
            pk = np.zeros(0, int)
        segs += [ppg_f[w, i:i + 190] for i in pk if i + 190 <= n]
    if len(segs) < 10:
        return ecg_pol, None, None
    d = np.gradient(np.mean(segs, 0))
    sgn = 1.0 if d.max() >= -d.min() else -1.0
    return ecg_pol, int(np.argmax(sgn * d)), sgn


def main():
    out = {}
    for sp in SPLITS:
        sids = json.load(open(os.path.join(PROT, f"f_graph_s0_{sp}.json")))["per_subject"]["single"]["sid"]
        rows = []
        for sid in sids:
            z = np.load(os.path.join(SRC, sid + ".npz"))
            p = np.load(os.path.join(PK, sid + ".npz"))
            T = z["T"].astype(np.float64)
            inc = p["include"].astype(bool)
            ecg_f = bp(np.nan_to_num(z["ecg"].astype(np.float32)), 0.5, 40.0)
            ppg_f = bp(np.nan_to_num(z["ppg"].astype(np.float32)), 0.5, 10.0)
            order = np.argsort(T)
            full = references(ecg_f, ppg_f, np.arange(T.size))
            first30 = references(ecg_f, ppg_f, order[:30])
            t0 = T[inc].min()
            cal = np.where(inc & (T >= t0) & (T < t0 + 60.0))[0]
            causal = references(ecg_f, ppg_f, cal)
            stored_lag = int(round(float(p["lag0_ms"]) * FS / 1000.0))
            rows.append({"sid": sid, "n_cal": int(cal.size), "ecg_pol_full": full[0], "ecg_pol_causal": causal[0],
                         "lag_stored": stored_lag, "lag_first30": first30[1], "lag_causal": causal[1],
                         "ppg_sgn_first30": first30[2], "ppg_sgn_causal": causal[2]})
        ok = [r for r in rows if r["lag_causal"] is not None]
        dl = np.array([abs(r["lag_causal"] - r["lag_stored"]) for r in ok])
        res = {"persons": len(rows), "persons_with_causal_lag": len(ok),
               "ecg_polarity_differs": int(sum(r["ecg_pol_full"] != r["ecg_pol_causal"] for r in rows)),
               "ppg_polarity_differs": int(sum(r["ppg_sgn_first30"] != r["ppg_sgn_causal"] for r in ok)),
               "lag_abs_diff_samples": {"median": float(np.median(dl)), "p90": float(np.percentile(dl, 90)),
                                        "max": int(dl.max()), "share_le_2": float(np.mean(dl <= 2)),
                                        "share_gt_19": float(np.mean(dl > 19))},
               "check_first30_reproduces_stored_lag": float(np.mean([r["lag_first30"] == r["lag_stored"] for r in ok]))}
        out[sp] = res
        print(sp, json.dumps(res), flush=True)
        out[sp + "_rows"] = rows
    dst = os.path.join(HERE, "reports", "posthoc", "prefix_invariance.json")
    json.dump(out, open(dst, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("wrote", dst)


if __name__ == "__main__":
    main()
