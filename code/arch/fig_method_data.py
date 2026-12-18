"""Data for Fig. 2 (method): one window of the Fig. 1 example person with its beat packets, the selection-gate weight
of every node and the level weights, plus the learned elapsed-time gate weights over 0-240 min (graph, seed 0).
Saved: reports/figures/data/fig_method.npz
Usage: python -I code/arch/fig_method_data.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np   # noqa: E402
import torch         # noqa: E402

import train as T    # noqa: E402

MODEL = "f_graph_s0"
OUT = os.path.join(T.HERE, "reports", "figures", "data")


def main():
    T.DEV = torch.device("cpu")
    j = json.load(open(os.path.join(T.REP, MODEL + ".json")))

    class A:
        pass
    args = A()
    args.__dict__.update(j["args"])
    m, sensors = T.build(args)
    m.load_state_dict(torch.load(os.path.join(T.RUNS, MODEL + ".pt"), map_location="cpu"))
    m.eval()
    sid = json.load(open(os.path.join(OUT, "fig_chain_choice.json")))["person"]
    s = T.Subject(os.path.join(T.PK, sid + ".npz"))
    cal, test, _ = T.anchor_schedule(s, 30)[0]
    w = int(test[len(test) // 2])
    nrm = s.anchor_norm(cal)
    with torch.no_grad():
        ctx = T.cal_context(m, sensors, [(s, int(c)) for c in cal], args, [nrm] * cal.size).mean(0, keepdim=True)
        o, _, _ = T.forward_h(m, sensors, [(s, w)], args, norms=[nrm], ctx=ctx)
        dt = torch.logspace(-1, math.log10(240.0), 200)
        z = torch.stack([torch.log1p(dt) / math.log1p(240.0), torch.zeros_like(dt)], -1)
        a = torch.softmax(m.time_gate.net(z).view(-1, 2, 3), -1)          # (n, SBP/DBP, last/cal/free)
    raw = s.raw()
    d = s.d
    np.savez(os.path.join(OUT, "fig_method.npz"), ecg=raw[w, 0], ppg=raw[w, 1],
             beat_time=d["beat_time"][w], lat_ppg=d["lat_ppg"][w], beat_mask=d["beat_mask"][w],
             q_ecg=d["q_ecg"][w], q_ppg=d["q_ppg"][w], pk_ecg=d["pk_ecg"][w, :, 0].astype(np.float32),
             pk_ppg=d["pk_ppg"][w, :, 0].astype(np.float32), gate=o["gate"][0].numpy(),
             level_w=o["level_weights"][0].numpy(), dt=dt.numpy(), alpha=a.numpy())
    print(sid, w, "levels", o["level_weights"][0].numpy().round(3), "gate mean", float(o["gate"][0].mean()))
    print("alpha SBP at 1, 30, 120 min:", [a[int(np.argmin(np.abs(dt.numpy() - x))), 0].numpy().round(3).tolist() for x in (1, 30, 120)])


if __name__ == "__main__":
    main()
