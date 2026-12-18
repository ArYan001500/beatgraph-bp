"""Deployment cost of the PaPaGei input filtering, which runs outside its ONNX model (external_baselines.papagei_preprocess:
Chebyshev band-pass 0.5-12 Hz and 50-ms moving average, both zero-phase, then z-score). Fresh process, same imports
as hw_bench.py; reports the peak-memory growth of the SciPy import and the time per 10-s window (median of 200).
XResNet needs only a per-window z-score in NumPy, so it has no such step.
Usage: python -I code/prep_bench.py
"""
import json
import os
import resource
import time

import numpy as np
import onnxruntime  # noqa: F401  (same baseline imports as hw_bench.py)

ROOT = os.environ.get("BENCH_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "out")
FS = 125


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    res = {"rss_after_imports_MB": round(rss_mb(), 1)}
    from scipy.signal import cheby2, filtfilt
    b_ch, a_ch = cheby2(4, 20, [0.5000001, 12], "bandpass", fs=FS)
    win = round(FS * 50 / 1000)
    b_ma = np.ones(win) / win
    res["scipy_import_memory_MB"] = round(rss_mb() - res["rss_after_imports_MB"], 1)
    ppg = np.load(os.path.join(OUT, "feeds", "f_graph_s0.npz"))["raw_ppg"][:1].astype(np.float64)

    def prep():
        x = filtfilt(b_ch, a_ch, ppg, axis=-1)
        x = filtfilt(b_ma, 1, x, axis=-1)
        return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)
    for _ in range(20):
        prep()
    t = []
    for _ in range(200):
        t0 = time.perf_counter()
        prep()
        t.append((time.perf_counter() - t0) * 1000)
    res["papagei_prep_ms_per_window"] = round(float(np.median(t)), 3)
    res["rss_peak_MB"] = round(rss_mb(), 1)
    os.makedirs(os.path.join(OUT, "hw"), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "hw", "prep_papagei.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
