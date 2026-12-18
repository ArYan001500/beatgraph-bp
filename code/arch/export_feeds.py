"""Save the exact ONNX inputs of one scored window (and, for the graph, the raw signals of the first 30 windows),
so that hw_bench.py can run the deployed pipeline without PyTorch. Same subject, window and calibration as
cost_eval.py. Output: <OUT>/feeds/<model>.npz
Usage: python -I code/arch/export_feeds.py --model f_graph_s0
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np          # noqa: E402
import torch                # noqa: E402

import cost_eval as CE      # noqa: E402  (sets CPU device and BENCH_DATA paths)

T = CE.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    j = json.load(open(os.path.join(T.REP, a.model + ".json")))

    class A:
        pass
    args = A()
    args.__dict__.update(j["args"])
    m, sensors = T.build(args)
    m.load_state_dict(torch.load(os.path.join(T.RUNS, a.model + ".pt"), map_location="cpu"))
    m.eval()
    _, rep = T.val_halves()
    sid = sorted(rep)[0]
    s = T.Subject(os.path.join(T.PK, sid + ".npz"))
    cal, test, _ = T.anchor_schedule(s, None)[0]
    w = int(test[0])
    nrm = s.anchor_norm(cal)
    s.raw()
    ctx = None
    with torch.no_grad():
        if getattr(m, "cal_select", False):
            ctx = T.cal_context(m, sensors, [(s, int(c)) for c in cal], args, [nrm] * cal.size).mean(0, keepdim=True)
        cap = {}
        hook = m.register_forward_pre_hook(lambda mod, inp: cap.setdefault("b", inp[0]))
        T.forward_h(m, sensors, [(s, w)], args, norms=[nrm], ctx=ctx)
        hook.remove()
    items = CE.flatten(cap["b"])
    out = {f"in{i}": v.numpy() for i, (_, v) in enumerate(items)}
    if getattr(args, "encoder", "graph") == "graph":
        idx = s.order[:30]
        raw = s.raw()
        out["raw_ecg"], out["raw_ppg"], out["raw_t"] = raw[idx, 0], raw[idx, 1], s.T[idx]
    d = os.path.join(CE.OUT, "feeds")
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, a.model + ".npz"), **out)
    print(a.model, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
