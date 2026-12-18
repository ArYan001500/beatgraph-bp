"""Post hoc: packet-level signal statistics, 150 VitalDB persons vs 150 MIMIC-III persons (fixed seed 0).

Per person (included windows only): mean beats per window, share of beats with a usable ECG packet, share with a usable
PPG packet, median delay from the R-peak to the PPG upstroke over beats where both packets are usable, and the
interquartile range of that delay within the person. The table reports the median over persons.
Output: reports/posthoc/packet_stats.json
"""
import glob
import json
import os

import numpy as np

SRC = {"VitalDB": os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "packets", "*.npz"), "MIMIC-III": os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "packets", "*.npz")}
NAMES = ["beats_per_window", "ecg_usable_share", "ppg_usable_share", "median_r_to_ppg_delay_ms",
         "within_person_delay_iqr_ms"]


def person_stats(f):
    z = np.load(f)
    inc = z["include"].astype(bool)
    bm = z["beat_mask"].astype(bool)[inc]
    qe = z["q_ecg"][inc].astype(bool) & bm
    qp = z["q_ppg"][inc].astype(bool) & bm
    lat = z["lat_ppg"][inc].astype(np.float32)[qp & qe]
    return [bm.sum(1).mean(), qe.sum() / max(bm.sum(), 1), qp.sum() / max(bm.sum(), 1),
            np.median(lat) if lat.size else np.nan,
            (np.percentile(lat, 75) - np.percentile(lat, 25)) if lat.size else np.nan]


def main():
    rng = np.random.default_rng(0)
    out = {"persons_per_hospital": 150, "statistic": "median over persons"}
    for name, pat in SRC.items():
        fs = sorted(glob.glob(pat))
        pick = [fs[i] for i in rng.choice(len(fs), 150, replace=False)]
        a = np.array([person_stats(f) for f in pick])
        out[name] = {n: round(float(np.nanmedian(a[:, i])), 3) for i, n in enumerate(NAMES)}
        print(name, out[name], flush=True)
    dst = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "reports", "posthoc", "packet_stats.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
