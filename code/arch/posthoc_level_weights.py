"""Post hoc: mean level-gate weights (ECG level, PPG level, joint level) of the main model (seed 0).

Persons: 150 VitalDB persons of the remaining test set and 150 MIMIC-III persons (fixed seed 0).
For each person, one reading at the start of the recording (the first schedule of `anchor_schedule`) and up to 32
evenly spaced later windows. The weight of each level is averaged over these windows, then over persons.
Output: reports/posthoc/level_weights_f_graph_s0.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402


def main():
    j = json.load(open(os.path.join(T.REP, "f_graph_s0.json")))

    class A:
        pass

    args = A()
    args.__dict__.update(j["args"])
    m, sensors = T.build(args)
    m.load_state_dict(torch.load(os.path.join(T.RUNS, "f_graph_s0.pt"), map_location=T.DEV))
    m.eval()
    rng = np.random.default_rng(0)
    vit = T.load_subjects(T.SPLIT_ROLE["unused"], 150, seed=0)
    mim = T.load_mimic()
    mim = [mim[i] for i in sorted(rng.choice(len(mim), 150, replace=False))]
    out = {"model": "f_graph_s0", "levels": list(sensors) + ["joint"], "persons_per_hospital": 150}
    for name, grp in [("VitalDB", vit), ("MIMIC-III", mim)]:
        W = []
        for s in grp:
            cal, test, _ = T.anchor_schedule(s, None)[0]
            nrm = s.anchor_norm(cal)
            pick = test[np.linspace(0, test.size - 1, min(32, test.size)).round().astype(int)]
            with torch.no_grad():
                ctx = T.cal_context(m, sensors, [(s, int(c)) for c in cal], args, [nrm] * cal.size).mean(0, keepdim=True)
                o, _, _ = T.forward_h(m, sensors, [(s, int(w)) for w in pick], args, norms=[nrm] * pick.size,
                                      ctx=ctx.expand(pick.size, -1, -1))
            W.append(o["level_weights"].float().cpu().numpy().mean(0))
        W = np.array(W)
        out[name] = {"mean_weight_per_level": [round(float(v), 4) for v in W.mean(0)],
                     "ecg_weight_person_iqr": [round(float(np.percentile(W[:, 0], 25)), 4),
                                               round(float(np.percentile(W[:, 0], 75)), 4)]}
        print(name, out[name], flush=True)
    dst = os.path.join(os.path.dirname(T.REP), "posthoc", "level_weights_f_graph_s0.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
