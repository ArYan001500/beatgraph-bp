"""Per-operation profile of the deployed inference path, used to place the FPGA / processor boundary and to size
on-chip buffers before the HLS implementation.

For one real window (batch 1, float32, no autocast) it records, for every tensor operation:
  the module it runs in, the operation name, the output shape and element count, and the multiply-accumulates
  (from torch.utils.flop_counter, MAC = FLOP / 2).
It also lists which parameters and buffers the inference path actually reads (training-only parts such as the
masked-node decoder are not read) and the weight bytes at 16 and 8 bits.

Deployed path (as in train.predict_groups):
  per window   network forward -> embedding h (64 values); for BeatGraph-BP with calibration-aware selection the
               calibration context (stage-1 inputs averaged over the calibration windows) is computed once per reading
  per reading  mean embedding of the calibration windows
  per window   change head, absolute head, elapsed-time gate (small; processor side)
Writes reports/fpga/profile_<model>.json (skipped if it exists).
Usage: python -I code/arch/fpga_profile.py --model f_graph_s0
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from torch.utils.flop_counter import FlopCounterMode

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
import fpga_fixedpoint_eval as E  # noqa: E402
import train as T  # noqa: E402

E.set_autocast(False)
SKIP_OPS = {"aten.detach.default", "aten.alias.default", "aten.lift_fresh.default", "aten._to_copy.default"}


class Recorder(TorchDispatchMode):
    """Records every operation with the current module path and the parameters / buffers it reads."""

    def __init__(self, stack, ptr_names, phase):
        super().__init__()
        self.stack, self.ptr_names, self.phase = stack, ptr_names, phase
        self.ops, self.used = [], defaultdict(set)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        for a in tree_flatten((args, kwargs))[0]:
            if torch.is_tensor(a) and a.numel() > 0:
                n = self.ptr_names.get(a.untyped_storage().data_ptr())
                if n is not None:
                    self.used[self.phase[0]].add(n)
        out = func(*args, **kwargs)
        name = str(func)
        if name not in SKIP_OPS:
            for o in tree_flatten(out)[0]:
                if torch.is_tensor(o):
                    self.ops.append({"phase": self.phase[0], "module": self.stack[-1] if self.stack else "",
                                     "op": name, "shape": list(o.shape), "numel": int(o.numel()),
                                     "dtype": str(o.dtype).replace("torch.", "")})
        return out


def attach_stack(model):
    stack, handles = [], []
    for name, mod in model.named_modules():
        if name == "":
            continue
        handles.append(mod.register_forward_pre_hook(lambda m, i, n=name: stack.append(n) and None))
        handles.append(mod.register_forward_hook(lambda m, i, o: stack.pop() and None))  # hooks must return None
    return stack, handles


def macs_by_module(counter):
    out = {}
    for mod, d in counter.get_flop_counts().items():
        out[mod] = int(sum(d.values()) // 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args(ARGV)
    path = os.path.join(E.OUT, f"profile_{a.model}.json")
    if os.path.exists(path):
        print("exists, skipped:", path)
        return
    torch.manual_seed(0)
    m, sensors, args, mu = E.load_model(a.model)
    subjects = E.load_split("val_select")
    s = subjects[0]
    cal, test, cal_end = T.anchor_schedule(s, None)[0]
    nrm = s.anchor_norm(cal)
    w = int(test[0])

    ptr_names = {}
    for n, p in m.named_parameters():
        ptr_names[p.untyped_storage().data_ptr()] = "param:" + n
    for n, b in m.named_buffers():
        ptr_names[b.untyped_storage().data_ptr()] = "buffer:" + n
    stack, handles = attach_stack(m)
    phase = ["window"]
    rec = Recorder(stack, ptr_names, phase)

    macs = {}
    with torch.no_grad():
        # reference output without any instrumentation
        ctx = None
        if getattr(m, "cal_select", False):
            ctx = T.cal_context(m, sensors, [(s, int(c)) for c in cal], args, [nrm] * cal.size).mean(0, keepdim=True)
        o_ref, _, _ = T.forward_h(m, sensors, [(s, w)], args, norms=[nrm], ctx=ctx)
        h_ref = o_ref["h"].clone()

        if getattr(m, "cal_select", False):
            phase[0] = "reading_cal_context"
            with FlopCounterMode(display=False) as fc, rec:
                T.cal_context(m, sensors, [(s, int(cal[0]))], args, [nrm])
            macs["reading_cal_context_per_cal_window"] = macs_by_module(fc)
        phase[0] = "window"
        with FlopCounterMode(display=False) as fc, rec:
            o, _, _ = T.forward_h(m, sensors, [(s, w)], args, norms=[nrm], ctx=ctx)
        macs["window"] = macs_by_module(fc)
        h = o["h"]
        phase[0] = "post"
        hc = h.clone()
        with FlopCounterMode(display=False) as fc, rec:
            yct = torch.zeros(1, 2, device=h.device)
            ycal = m.predict_change(h, hc) + yct
            free = m.predict_abs(h) + torch.as_tensor(mu, device=h.device)
            if m.time_gate is not None:
                m.fuse(yct, ycal, free, torch.ones(1, device=h.device), torch.zeros(1, device=h.device))
        macs["post"] = macs_by_module(fc)
    for hd in handles:
        hd.remove()

    max_abs_diff = float((h - h_ref).abs().max())
    params = dict(m.named_parameters())
    buffers = dict(m.named_buffers())
    used_all = set().union(*rec.used.values())
    used_p = sorted(n[6:] for n in used_all if n.startswith("param:"))
    used_b = sorted(n[7:] for n in used_all if n.startswith("buffer:"))
    unused_p = sorted(set(params) - set(used_p))

    def count(names, table):
        return int(sum(table[n].numel() for n in names))

    window_ops = [x for x in rec.ops if x["phase"] == "window"]
    top = sorted(window_ops, key=lambda x: -x["numel"])[:25]
    per_module_out = defaultdict(int)
    for x in window_ops:
        per_module_out[x["module"].split(".")[0] if x["module"] else "(top level)"] = max(
            per_module_out[x["module"].split(".")[0] if x["module"] else "(top level)"], x["numel"])
    res = {
        "model": a.model, "subject_profiled": s.sid, "window_index": w, "calibration_windows": int(cal.size),
        "check_h_max_abs_diff_vs_uninstrumented": max_abs_diff,
        "parameters_total": count(list(params), params),
        "parameters_read_by_inference": count(used_p, params),
        "parameters_read_by_phase": {ph: count(sorted(x[6:] for x in v if x.startswith("param:")), params)
                                     for ph, v in sorted(rec.used.items())},
        "parameters_not_read": {n: int(params[n].numel()) for n in unused_p},
        "buffers_read": {n: {"shape": list(buffers[n].shape), "dtype": str(buffers[n].dtype).replace("torch.", "")}
                         for n in used_b},
        "weight_bytes_16bit": 2 * count(used_p, params),
        "weight_bytes_8bit": count(used_p, params),
        "macs_total": {k: int(v.get("Global", 0)) for k, v in macs.items()},
        "macs_by_module": macs,
        "largest_tensors_per_window": top,
        "largest_tensor_by_top_module_per_window": dict(sorted(per_module_out.items(), key=lambda kv: -kv[1])),
        "n_ops_recorded": {p: sum(1 for x in rec.ops if x["phase"] == p) for p in sorted({x["phase"] for x in rec.ops})},
    }
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, path)
    print(json.dumps({k: res[k] for k in ("check_h_max_abs_diff_vs_uninstrumented", "parameters_total",
                                          "parameters_read_by_inference", "parameters_not_read", "weight_bytes_16bit",
                                          "macs_total")}, indent=1))
    for x in top[:12]:
        print(f"{x['numel']:>8}  {x['shape']}  {x['op']}  {x['module']}")


if __name__ == "__main__":
    main()
