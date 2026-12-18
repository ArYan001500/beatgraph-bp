"""Fixed-point accuracy check before an FPGA implementation (plan: reports/fpga/ANALYSIS_PLAN_fixedpoint.md).

Versions: bf16 (stored evaluation path, autocast on), fp32 (autocast off), fix24 / fix16 / fix8 (fp32 network whose
parameters, linear/conv inputs and outputs, and normalization/embedding outputs are rounded to signed fixed point
with per-tensor fractional bits; activation ranges from 24 persons of the selection half).
Writes only reports/fpga/fixedpoint_<model>_<version>_<split>.json (skipped if it exists: restartable) and
reports/fpga/ranges_<model>_<bits>.json. Existing result files are never touched.
Usage: python -I code/arch/fpga_fixedpoint_eval.py --model f_graph_s0 --version fix16 --split val_report
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
import train as T  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "reports", "fpga")
DELTAS = [None, 5, 10, 20, 30, 60, 120]
ACT_TYPES = (torch.nn.Linear, torch.nn.Conv1d)
OUT_ONLY = (torch.nn.LayerNorm, torch.nn.BatchNorm1d, torch.nn.Embedding, torch.nn.GroupNorm)
_REAL_AUTOCAST = torch.autocast


def set_autocast(enabled):
    torch.autocast = _REAL_AUTOCAST if enabled else (lambda *a, **k: contextlib.nullcontext())


def load_split(split):
    if split in ("val_select", "val_report"):
        sel, rep = T.val_halves()
        keep = sel if split == "val_select" else rep
        return [s for s in T.load_subjects(T.SPLIT_ROLE["val"], None, seed=100) if s.sid in keep]
    return T.load_subjects(T.SPLIT_ROLE[split], None, seed=0)


def load_model(name):
    j = json.load(open(os.path.join(T.REP, name + ".json")))

    class A:
        pass
    args = A()
    args.__dict__.update(j["args"])
    m, sensors = T.build(args)
    m.load_state_dict(torch.load(os.path.join(T.RUNS, name + ".pt"), map_location=T.DEV))
    m.eval()
    return m, sensors, args, np.array(j["mu"], np.float32)


def frac_bits(maxabs, bits):
    if not (maxabs > 0) or not math.isfinite(maxabs):
        return bits - 1
    e = math.ceil(math.log2(maxabs))
    ib = e + (1 if maxabs == 2.0 ** e else 0)   # integer bits so that maxabs < 2**ib (may be negative)
    return bits - 1 - ib


class Quant:
    """Round to signed fixed point with `bits` total bits and `f` fractional bits; counts saturations."""
    def __init__(self, bits):
        self.bits, self.n, self.sat = bits, 0, 0

    def __call__(self, x, f):
        if not torch.is_tensor(x) or not x.is_floating_point():
            return x
        lo, hi = -2 ** (self.bits - 1), 2 ** (self.bits - 1) - 1
        z = torch.round(x.float() * (2.0 ** f))
        ok = torch.isfinite(z)
        self.n = self.n + ok.sum()                          # device tensors: no GPU sync per call
        self.sat = self.sat + ((z < lo) | (z > hi)).logical_and(ok).sum()
        z = torch.where(ok, z.clamp(lo, hi), z)
        return (z / (2.0 ** f)).to(x.dtype)


def first_tensor(t):
    if torch.is_tensor(t):
        return t
    if isinstance(t, (tuple, list)) and t and torch.is_tensor(t[0]):
        return t[0]
    return None


def calibrate(m, sensors, args, mu, subjects):
    """Largest absolute value of every hooked activation over the calibration persons (fp32 path)."""
    rng_max, hooks = {}, []

    def rec(key, t):
        t = first_tensor(t)
        if t is not None and t.is_floating_point() and t.numel():
            v = t.detach().float()
            v = v[torch.isfinite(v)]
            if v.numel():
                rng_max[key] = max(rng_max.get(key, 0.0), float(v.abs().max()))
    for name, mod in m.named_modules():
        if isinstance(mod, ACT_TYPES):
            hooks.append(mod.register_forward_pre_hook(lambda mo, inp, k=name: rec(k + ":in", inp)))
        if isinstance(mod, ACT_TYPES + OUT_ONLY):
            hooks.append(mod.register_forward_hook(lambda mo, inp, out, k=name: rec(k + ":out", out)))
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for s in subjects:
            for d in (None, 30):
                T.predict_groups(m, sensors, s, args, mu, T.anchor_schedule(s, d), 0.0, rng)
    for h in hooks:
        h.remove()
    return rng_max


def apply_fixed(m, ranges, bits):
    q = Quant(bits)
    with torch.no_grad():
        for _, p in m.named_parameters():
            p.copy_(q(p.data, frac_bits(float(p.data.abs().max()), bits)))
    fb = {k: frac_bits(v, bits) for k, v in ranges.items()}

    def pre(mo, inp, k):
        t = first_tensor(inp)
        if t is None or (k + ":in") not in fb:
            return None
        return (q(t, fb[k + ":in"]),) + tuple(inp[1:])

    def post(mo, inp, out, k):
        if (k + ":out") not in fb:
            return None
        if torch.is_tensor(out):
            return q(out, fb[k + ":out"])
        if isinstance(out, tuple) and out and torch.is_tensor(out[0]):
            return (q(out[0], fb[k + ":out"]),) + out[1:]
        return None
    n_mod = 0
    for name, mod in m.named_modules():
        if isinstance(mod, ACT_TYPES):
            mod.register_forward_pre_hook(lambda mo, inp, k=name: pre(mo, inp, k))
            n_mod += 1
        if isinstance(mod, ACT_TYPES + OUT_ONLY):
            mod.register_forward_hook(lambda mo, inp, out, k=name: post(mo, inp, out, k))
    return q, n_mod


def evaluate(m, sensors, args, mu, subjects):
    res = {}
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for d in DELTAS:
            key = "single" if d is None else str(d)
            sid, fused = [], []
            for s in subjects:
                r = T.predict_groups(m, sensors, s, args, mu, T.anchor_schedule(s, d), 0.0, rng)
                if r["y"].shape[0] == 0:
                    continue
                sid.append(s.sid)
                fused.append(np.abs(r["fused"] - r["y"]).mean(0))
            P = np.array(fused)
            res[key] = {"sid": sid, "fused": np.round(P.astype(float), 4).tolist(), "mae": P.mean(0).round(4).tolist()}
            print(f"    {key:>6s}: fused SBP {P[:, 0].mean():.3f}  DBP {P[:, 1].mean():.3f}  ({len(sid)} persons)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--version", required=True, choices=["bf16", "fp32", "fix24", "fix16", "fix8"])
    ap.add_argument("--split", required=True, choices=["val_report", "calfree"])
    a = ap.parse_args(ARGV)
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, f"fixedpoint_{a.model}_{a.version}_{a.split}.json")
    if os.path.exists(out_path):
        print("exists, skipped:", out_path)
        return
    t0 = time.time()
    set_autocast(a.version == "bf16")
    m, sensors, args, mu = load_model(a.model)
    info = {"model": a.model, "version": a.version, "split": a.split}
    if a.version.startswith("fix"):
        bits = int(a.version[3:])
        rpath = os.path.join(OUT, f"ranges_{a.model}.json")
        if os.path.exists(rpath):
            ranges = json.load(open(rpath))["ranges"]
        else:
            cal = load_split("val_select")[:24]
            ranges = calibrate(m, sensors, args, mu, cal)
            json.dump({"model": a.model, "calibration_persons": [s.sid for s in cal], "ranges": ranges},
                      open(rpath + ".part", "w"), indent=0)
            os.replace(rpath + ".part", rpath)
        q, n_mod = apply_fixed(m, ranges, bits)
        info.update({"bits": bits, "hooked_linear_conv": n_mod, "activation_tensors": len(ranges),
                     "parameter_tensors": sum(1 for _ in m.parameters())})
    subjects = load_split(a.split)
    print(f"{a.model} {a.version} {a.split}: {len(subjects)} persons", flush=True)
    info["schedules"] = evaluate(m, sensors, args, mu, subjects)
    if a.version.startswith("fix"):
        n, sat = int(q.n), int(q.sat)
        info["saturation_rate"] = sat / max(n, 1)
        info["quantized_values"] = n
    info["seconds"] = round(time.time() - t0, 1)
    json.dump(info, open(out_path + ".part", "w"))
    os.replace(out_path + ".part", out_path)
    print("written", out_path, f"[{info['seconds']}s]", flush=True)


if __name__ == "__main__":
    main()
