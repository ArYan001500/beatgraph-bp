"""Data for Fig. 1 (measurement chain and calibration timeline): one example person of the validation reporting half.

The example is chosen by a fixed rule, not by eye: among reporting-half persons with a recording of at least 2.5 h,
take those in the top quartile of reference SBP range, then the person whose fused SBP gain over the last reading
(reading every 30 min, graph seed 0) is closest to the median gain of that group.
Saved: reports/figures/data/fig_chain.npz (time, reference SBP, fused and last-reading estimates, reading times and
values, one raw ECG and PPG window) and fig_chain_choice.json (rule outcome).
Usage: python -I code/arch/fig_chain_data.py
"""
import json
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
    j = json.load(open(os.path.join(T.REP, MODEL + ".json")))

    class A:
        pass
    args = A()
    args.__dict__.update(j["args"])
    m, sensors = T.build(args)
    m.load_state_dict(torch.load(os.path.join(T.RUNS, MODEL + ".pt"), map_location=T.DEV))
    m.eval()
    mu = np.array(j["mu"], np.float32)
    _, rep = T.val_halves()
    rows = []
    for sid in sorted(rep):
        p = os.path.join(T.PK, sid + ".npz")
        if not os.path.exists(p):
            continue
        s = T.Subject(p)
        dur_h = (s.T.max() - s.T.min()) / 3600.0
        if dur_h < 2.5:
            continue
        r = T.predict_groups(m, sensors, s, args, mu, T.anchor_schedule(s, 30))
        if r["y"].shape[0] == 0:
            continue
        gain = float(np.abs(r["last"][:, 0] - r["y"][:, 0]).mean() - np.abs(r["fused"][:, 0] - r["y"][:, 0]).mean())
        rows.append((sid, dur_h, float(np.ptp(s.sbp)), gain))
    rng = np.array([x[2] for x in rows])
    top = [x for x in rows if x[2] >= np.quantile(rng, 0.75)]
    med = float(np.median([x[3] for x in top]))
    sid = min(top, key=lambda x: abs(x[3] - med))[0]

    s = T.Subject(os.path.join(T.PK, sid + ".npz"))
    groups = T.anchor_schedule(s, 30)
    r = T.predict_groups(m, sensors, s, args, mu, groups)
    raw = s.raw()
    w = int(groups[0][1][len(groups[0][1]) // 2])
    t0 = s.T.min()
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "fig_chain.npz"),
             t_min=(s.T - t0) / 60.0, sbp=s.sbp, dbp=s.dbp,
             idx=r["idx"], fused=r["fused"], last=r["last"], y=r["y"],
             read_t_min=np.array([(s.T[c].min() - t0) / 60.0 for c, _, _ in groups]),
             read_end_min=np.array([(e - t0) / 60.0 for _, _, e in groups]),
             read_sbp=np.array([s.sbp[c].mean() for c, _, _ in groups]),
             ecg=raw[w, 0], ppg=raw[w, 1], win_sbp=s.sbp[w], win_dbp=s.dbp[w])
    info = {"rule": "reporting half, >=2.5 h, top-quartile SBP range, fused gain closest to group median (30 min)",
            "n_eligible": len(rows), "n_top_quartile": len(top), "median_gain_top": round(med, 3), "person": sid,
            "person_gain": round([x[3] for x in rows if x[0] == sid][0], 3),
            "mae_fused": round(float(np.abs(r["fused"][:, 0] - r["y"][:, 0]).mean()), 3),
            "mae_last": round(float(np.abs(r["last"][:, 0] - r["y"][:, 0]).mean()), 3)}
    json.dump(info, open(os.path.join(OUT, "fig_chain_choice.json"), "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
