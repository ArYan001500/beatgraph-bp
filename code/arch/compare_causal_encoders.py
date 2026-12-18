"""Encoder comparison (protocol rule 4) with the causally replayed BeatGraph-BP (reports/protocol_causal) against the
stored baselines, which read raw windows and are unaffected by the packet references. Paired person bootstrap of
(baseline MAE - causal BeatGraph-BP MAE), person errors averaged over three seeds per model, 5,000 resamples, seed 0.
Output: reports/posthoc/causal_encoder_compare.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROT = os.path.join(HERE, "reports", "protocol")
PCAUS = os.path.join(HERE, "reports", "protocol_causal")
SCHED = ["single", "5", "10", "20", "30", "60", "120"]
BASE = ["xres_ppg", "xres_ecgppg", "xres101", "papagei", "trees"]


def person(files, sched):
    acc = {}
    for f in files:
        p = json.load(open(f))["per_subject"][sched]
        for sid, v in zip(p["sid"], p["fused"]):
            acc.setdefault(sid, []).append(v[0])
    return {k: np.mean(v) for k, v in acc.items()}


def boot(d):
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, d.size, (5000, d.size))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def main():
    out = {}
    for sp in ["val_report", "calfree", "aami", "unused", "mimic"]:
        if not os.path.exists(os.path.join(PCAUS, f"f_graph_s2_{sp}.json")):
            continue
        out[sp] = {}
        for m in BASE:
            res = {}
            for s in [x for x in SCHED if x in json.load(open(os.path.join(PCAUS, f"f_graph_s0_{sp}.json")))["per_subject"]]:
                g = person([os.path.join(PCAUS, f"f_graph_s{k}_{sp}.json") for k in range(3)], s)
                b = person([os.path.join(PROT, f"f_{m}_s{k}_{sp}.json") for k in range(3)], s)
                ks = sorted(set(g) & set(b))
                res[s] = boot(np.array([b[k] - g[k] for k in ks]))
            out[sp][m] = res
            print(sp, m, {s: v for s, v in res.items()}, flush=True)
    json.dump(out, open(os.path.join(HERE, "reports", "posthoc", "causal_encoder_compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
