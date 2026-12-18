"""Inference cost of one trained model on the CPU, batch 1 (one 10-s window), as used in the cuff protocol.

Measured per scored window (median and interquartile range of --runs timed runs after --warmup untimed runs):
  - model: forward pass to the embedding plus the change, calibration-free and fusion heads (train.forward_h, which
    includes each model's own input preparation: per-window z-score for XResNet, the released filters for PaPaGei);
  - graph only: beat detection and packet building from raw ECG and PPG (pulsedb_packets.build_packets), timed on the
    first 30 windows of the recording and divided by 30, so the per-recording steps (PPG polarity, typical delay)
    are spread over those windows;
  - per reading (once per cuff value): the embedding of the calibration windows and, for the graph, its
    calibration state.
Also: parameters, FLOPs of the model step (torch.utils.flop_counter; NumPy steps not counted), FP32 parameter size,
growth of the process peak working set during the timed runs, and an ONNX export (TorchScript exporter) timed with
ONNX Runtime in FP32 and after dynamic INT8 quantization, with its largest absolute difference from PyTorch.

Usage: python -I code/arch/cost_eval.py --model f_graph_s0 --threads 1
"""
import argparse
import json
import os
import platform
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only; must precede the torch import
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                 # noqa: E402
import psutil                                      # noqa: E402
import torch                                       # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import train as T                                  # noqa: E402

T.DEV = torch.device("cpu")                        # train.py picks CUDA when it is visible

OUT = os.path.join(T.HERE, "reports", "cost")
# on another device (e.g. a Raspberry Pi), BENCH_DATA points to a folder with the same files in
# packets/, extracted/, ids/, runs/ (weights), arch_runs/ (run settings), third_party/; results go to out/
_ROOT = os.environ.get("BENCH_DATA")
if _ROOT:
    T.PK, T.RAW, T.IDS, T.RUNS = (os.path.join(_ROOT, d) for d in ("packets", "extracted", "ids", "runs"))
    T.REP = os.path.join(_ROOT, "arch_runs")
    T.Subject.__init__.__defaults__ = (None, T.IDS, False)
    import external_baselines as _EB
    _EB.THIRD_PARTY = os.path.join(_ROOT, "third_party")
    OUT = os.path.join(_ROOT, "out")


def board_state():
    """Raspberry Pi only: SoC temperature, throttling flags and ARM clock (vcgencmd); empty elsewhere."""
    import shutil
    import subprocess
    if not shutil.which("vcgencmd"):
        return {}
    q = lambda *a: subprocess.run(["vcgencmd", *a], capture_output=True, text=True).stdout.strip()
    return {"temp": q("measure_temp"), "throttled": q("get_throttled"), "arm_clock": q("measure_clock", "arm")}


def timed(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    t = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        t[i] = (time.perf_counter() - t0) * 1000.0
    q1, med, q3 = np.percentile(t, [25, 50, 75])
    return {"median_ms": round(float(med), 4), "iqr_ms": [round(float(q1), 4), round(float(q3), 4)], "runs": runs}


def flatten(b, prefix=""):
    """Nested batch dict -> list of (key path, tensor)."""
    out = []
    for k in sorted(b):
        v = b[k]
        if isinstance(v, dict):
            out += flatten(v, prefix + k + "/")
        else:
            out.append((prefix + k, v))
    return out


class Flat(torch.nn.Module):
    """Model with flat tensor inputs (for ONNX); returns the embedding h."""

    def __init__(self, m, keys):
        super().__init__()
        self.m, self.keys = m, keys

    def forward(self, *xs):
        b = {}
        for k, x in zip(self.keys, xs):
            parts = k.split("/")
            d = b
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            d[parts[-1]] = x
        return self.m(b)["h"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--subject", default=None, help="validation reporting-half subject; default: the first")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    proc = psutil.Process()
    res = {"model": a.model, "threads": a.threads, "cpu": platform.processor(), "machine": platform.machine(),
           "torch": torch.__version__, "cpu_load_before_pct": psutil.cpu_percent(1.0), "board_before": board_state()}

    j = json.load(open(os.path.join(T.REP, a.model + ".json")))

    class A:
        pass
    args = A()
    args.__dict__.update(j["args"])
    m, sensors = T.build(args)
    m.load_state_dict(torch.load(os.path.join(T.RUNS, a.model + ".pt"), map_location="cpu"))
    m.eval()
    mu_t = torch.as_tensor(np.array(j["mu"], np.float32))
    res["parameters"] = int(sum(p.numel() for p in m.parameters()))
    res["fp32_param_MB"] = round(sum(p.numel() * 4 for p in m.parameters()) / 2 ** 20, 3)

    _, rep = T.val_halves()
    sid = a.subject or sorted(rep)[0]
    s = T.Subject(os.path.join(T.PK, sid + ".npz"))
    cal, test, cal_end = T.anchor_schedule(s, None)[0]
    w = int(test[0])
    nrm = s.anchor_norm(cal)
    s.raw()
    res["subject"], res["window"], res["cal_windows"] = sid, w, int(cal.size)
    cal_items = [(s, int(c)) for c in cal]

    def per_reading():
        with torch.no_grad():
            ctx = None
            if getattr(m, "cal_select", False):
                ctx = T.cal_context(m, sensors, cal_items, args, [nrm] * cal.size).mean(0, keepdim=True)
            o, _, _ = T.forward_h(m, sensors, cal_items, args, norms=[nrm] * cal.size,
                                  ctx=None if ctx is None else ctx.expand(cal.size, -1, -1))
            return ctx, o["h"].mean(0, keepdim=True)

    ctx, hc = per_reading()
    yct = torch.tensor([[float(s.sbp[cal].mean()), float(s.dbp[cal].mean())]])
    dt = torch.tensor([float((s.T[w] - cal_end) / 60.0)])

    def per_window():
        with torch.no_grad():
            o, _, _ = T.forward_h(m, sensors, [(s, w)], args, norms=[nrm], ctx=ctx)
            ht = o["h"]
            ycal = m.predict_change(ht, hc) + yct
            free = m.predict_abs(ht) + mu_t
            return m.fuse(yct, ycal, free, dt, torch.zeros(1))[0]

    f1, f2 = per_window(), per_window()
    res["deterministic"] = bool(torch.equal(f1, f2))
    res["fused_example_mmHg"] = [round(float(v), 3) for v in f1.ravel()]

    with FlopCounterMode(display=False) as fc:
        per_window()
    res["model_flops"] = int(fc.get_total_flops())

    peak0 = getattr(proc.memory_info(), "peak_wset", None)
    res["model_ms"] = timed(per_window, a.warmup, a.runs)
    res["per_reading_ms"] = timed(per_reading, 3, 30)
    peak1 = getattr(proc.memory_info(), "peak_wset", None)
    if peak0 is not None:
        res["peak_working_set_MB"] = round(peak1 / 2 ** 20, 1)
        res["peak_growth_during_runs_MB"] = round((peak1 - peak0) / 2 ** 20, 1)

    if getattr(args, "encoder", "graph") == "graph":
        import pulsedb_packets as P
        idx = s.order[:30]
        raw = s.raw()
        ecg, ppg, tw = raw[idx, 0], raw[idx, 1], s.T[idx]
        r = timed(lambda: P.build_packets(ecg, ppg, tw), 2, 20)
        res["packets_30_windows_ms"] = r
        res["packets_per_window_ms"] = round(r["median_ms"] / 30.0, 4)
        res["total_per_window_ms"] = round(res["model_ms"]["median_ms"] + res["packets_per_window_ms"], 4)
    else:
        res["total_per_window_ms"] = res["model_ms"]["median_ms"]

    # ONNX export of the embedding step, timed with ONNX Runtime
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
        cap = {}
        hook = m.register_forward_pre_hook(lambda mod, inp: cap.setdefault("b", inp[0]))
        per_window()
        hook.remove()
        items = flatten(cap["b"])
        keys, xs = [k for k, _ in items], tuple(v for _, v in items)
        flat = Flat(m, keys).eval()
        with torch.no_grad():
            ref = flat(*xs).numpy()
        os.makedirs(os.path.join(OUT, "onnx"), exist_ok=True)
        p32 = os.path.join(OUT, "onnx", a.model + ".onnx")
        p8 = os.path.join(OUT, "onnx", a.model + "_int8.onnx")
        names = [f"in{i}" for i in range(len(xs))]
        # ONNX Runtime has no boolean EyeLike kernel: during export only, a boolean identity matrix is built as a
        # float identity compared with 0.5, which gives the same values; the model code is unchanged
        eye = torch.eye

        def eye_export(*sz, dtype=None, **kw):
            if dtype == torch.bool:
                return eye(*sz, **kw) > 0.5
            return eye(*sz, dtype=dtype, **kw)
        torch.eye = eye_export
        try:
            torch.onnx.export(flat, xs, p32, input_names=names, output_names=["h"], opset_version=17, dynamo=False)
        finally:
            torch.eye = eye
        quantize_dynamic(p32, p8, weight_type=QuantType.QInt8)
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        so.inter_op_num_threads = 1
        feed = {n: x.numpy() for n, x in zip(names, xs)}
        for tag, p in (("fp32", p32), ("int8", p8)):
            sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
            used = {i.name for i in sess.get_inputs()}
            fd = {k: v for k, v in feed.items() if k in used}
            out = sess.run(None, fd)[0]
            res[f"onnx_{tag}"] = {"file_MB": round(os.path.getsize(p) / 2 ** 20, 3),
                                  "max_abs_diff_vs_torch": float(np.abs(out - ref).max()),
                                  "embedding_ms": timed(lambda: sess.run(None, fd), a.warmup, a.runs)}
        with torch.no_grad():
            res["torch_embedding_ms"] = timed(lambda: flat(*xs), a.warmup, a.runs)
    except Exception as e:
        res["onnx_error"] = repr(e)[:400]

    res["cpu_load_after_pct"] = psutil.cpu_percent(1.0)
    res["board_after"] = board_state()
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, f"cost_{a.model}_t{a.threads}.json")
    json.dump(res, open(dst, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
