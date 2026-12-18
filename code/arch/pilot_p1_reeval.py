"""Pilot P1: re-evaluation of the eight saved last-step models on the same 60 validation subjects (after the fix for
windows with no usable beat), with the per-subject calibrated SBP error used for the bootstrap differences.

Output: reports/arch_runs/p1_reeval_laststep.json
Usage: python code/arch/pilot_p1_reeval.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = ["x"]
import train as T  # noqa: E402

REP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "reports", "arch_runs")

val = T.load_subjects(T.SPLIT_ROLE["val"], 60, seed=100)
tr = T.load_subjects(T.SPLIT_ROLE["train"], 300, seed=0)
mu = torch.tensor([np.mean([s.sbp.mean() for s in tr]), np.mean([s.dbp.mean() for s in tr])], device=T.DEV)
names = ["p1_base", "p1_lr3e-4", "p1_layers2", "p1_beta0.1", "p1_beta0.3", "p1_lam2", "p1_lam0.5", "p1_dim96"]
out = {}
for n in names:
    j = json.load(open(os.path.join(REP, n + ".json")))

    class A:
        pass
    a = A()
    a.__dict__.update(j["args"])
    m, sensors = T.build(a)
    m.load_state_dict(torch.load(os.path.join(T.RUNS, n + ".pt"), map_location=T.DEV))
    r = T.evaluate(m, sensors, val, a, mu)
    per = np.array([p["cal"][0] for p in r["per_subject"]])
    out[n] = {k: v for k, v in r.items() if k != "per_subject"}
    out[n]["per_subject_cal_sbp"] = per.tolist()
    print(f"{n:12s} calSBP {r['cal_sbp_mae']:.2f}  calDBP {r['cal_dbp_mae']:.2f}  M0 SBP {r['m0_sbp_mae']:.2f} "
          f"DBP {r['m0_dbp_mae']:.2f}  freeSBP {r['free_sbp_mae']:.2f}  gate {r['gate_open']:.3f}", flush=True)
json.dump(out, open(os.path.join(REP, "p1_reeval_laststep.json"), "w"), indent=1)
