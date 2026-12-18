"""Deployment benchmark on the device, without PyTorch: the exported ONNX embedding step run with ONNX Runtime
(FP32, CPU), fed with the inputs saved by export_feeds.py. Run one model per fresh process.

Measured:
  - cold start: import of NumPy and ONNX Runtime, session creation, first inference (ms);
  - memory: peak resident set (getrusage ru_maxrss) after the imports, after session creation and after the timed
    runs; the model's own share is the growth over the imports;
  - latency of --runs runs (median, 95th and 99th percentile, maximum), batch 1;
  - sustained run of --sustain seconds: windows per second, CPU time per window (user + system), SoC temperature
    every 5 s and throttling flags (vcgencmd);
  - graph only: packet building from raw ECG and PPG (pulsedb_packets.build_packets, 30 windows / 30), timed in the
    same process after the other measurements, and the extra peak memory of its imports.
The board has no power sensor, so energy is not measured; CPU time per window is reported instead.
Usage: python -I code/hw_bench.py --model f_graph_s0 --threads 1
"""
import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time

T0 = time.perf_counter()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BENCH_DATA", os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "out")


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # KiB on Linux


def board():
    if not shutil.which("vcgencmd"):
        return {}
    q = lambda *a: subprocess.run(["vcgencmd", *a], capture_output=True, text=True).stdout.strip()
    return {"temp": q("measure_temp"), "throttled": q("get_throttled"), "arm_clock": q("measure_clock", "arm")}


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--sustain", type=float, default=60.0)
    a = ap.parse_args()
    res = {"model": a.model, "threads": a.threads, "board_before": board(), "rss_start_MB": round(rss_mb(), 1)}

    import numpy as np
    import onnxruntime as ort
    t_imp = time.perf_counter()
    res["import_ms"] = round((t_imp - T0) * 1000, 1)
    res["rss_after_imports_MB"] = round(rss_mb(), 1)

    p = os.path.join(OUT, "onnx", a.model + ".onnx")
    res["onnx_fp32_MB"] = round(os.path.getsize(p) / 2 ** 20, 3)
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    t_ses = time.perf_counter()
    res["session_ms"] = round((t_ses - t_imp) * 1000, 1)
    res["rss_after_session_MB"] = round(rss_mb(), 1)
    z = np.load(os.path.join(OUT, "feeds", a.model + ".npz"))
    used = {i.name for i in sess.get_inputs()}
    fd = {k: z[k] for k in z.files if k in used}
    sess.run(None, fd)
    t_first = time.perf_counter()
    res["first_inference_ms"] = round((t_first - t_ses) * 1000, 1)
    res["cold_start_ms"] = round((t_first - T0) * 1000, 1)

    for _ in range(20):
        sess.run(None, fd)
    lat = np.empty(a.runs)
    for i in range(a.runs):
        t = time.perf_counter()
        sess.run(None, fd)
        lat[i] = (time.perf_counter() - t) * 1000
    res["latency_ms"] = {k: round(float(v), 3) for k, v in
                         zip(("p50", "p95", "p99", "max"), [*np.percentile(lat, [50, 95, 99]), lat.max()])}
    res["latency_ms"]["mean"] = round(float(lat.mean()), 3)
    res["rss_peak_after_runs_MB"] = round(rss_mb(), 1)
    res["model_memory_MB"] = round(res["rss_peak_after_runs_MB"] - res["rss_after_imports_MB"], 1)

    temps, n, c0, ts = [], 0, cpu_s(), time.perf_counter()
    nxt = ts
    while True:
        now = time.perf_counter()
        if now >= nxt:
            b = board()
            temps.append([round(now - ts, 1), b.get("temp", ""), b.get("throttled", "")])
            nxt += 5.0
        if now - ts >= a.sustain:
            break
        sess.run(None, fd)
        n += 1
    el = time.perf_counter() - ts
    res["sustained"] = {"seconds": round(el, 1), "windows": n, "windows_per_s": round(n / el, 2),
                        "cpu_ms_per_window": round((cpu_s() - c0) * 1000 / n, 3), "board_trace": temps}

    if "raw_ecg" in z.files:
        r0 = rss_mb()
        sys.path.insert(0, HERE)
        import pulsedb_packets as P
        ecg, ppg, tw = z["raw_ecg"], z["raw_ppg"], z["raw_t"]
        for _ in range(2):
            P.build_packets(ecg, ppg, tw)
        tp = []
        for _ in range(20):
            t = time.perf_counter()
            P.build_packets(ecg, ppg, tw)
            tp.append((time.perf_counter() - t) * 1000 / len(tw))
        res["packets_per_window_ms"] = round(float(np.median(tp)), 3)
        res["packets_extra_memory_MB"] = round(rss_mb() - r0, 1)
        res["rss_peak_pipeline_MB"] = round(rss_mb(), 1)

    res["board_after"] = board()
    os.makedirs(os.path.join(OUT, "hw"), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "hw", f"hw_{a.model}_t{a.threads}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "sustained"}))


if __name__ == "__main__":
    main()
