"""Post hoc analysis: how strongly each trained model's window embedding encodes the hospital (VitalDB vs MIMIC).

For --subjects persons per hospital (fixed seed; VitalDB 'unused' test persons, MIMIC test persons) and --windows
windows per person spread over the recording, the embedding h of every window is computed as in the cuff protocol
(normalisation and calibration state of the first reading). A logistic-regression domain classifier is then
cross-validated with folds grouped by person, so no person is in both training and test folds. Reported: balanced
accuracy and ROC AUC (0.5 = the embedding carries no hospital information), for
  - 'absolute': h of each window;
  - 'relative': h minus the mean h of the person's calibration windows (what the change head compares).
Usage: python -I code/arch/domain_shift.py --model f_graph_s0
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
from sklearn.linear_model import LogisticRegression   # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold        # noqa: E402
from sklearn.pipeline import make_pipeline            # noqa: E402
from sklearn.preprocessing import StandardScaler      # noqa: E402

import train as T                                     # noqa: E402

OUT = os.path.join(T.HERE, "reports", "posthoc")


def embed(m, sensors, args, s, n_win):
    cal, test, _ = T.anchor_schedule(s, None)[0]
    nrm = s.anchor_norm(cal)
    pick = test[np.linspace(0, test.size - 1, min(n_win, test.size)).round().astype(int)]
    with torch.no_grad():
        ctx = None
        if getattr(m, "cal_select", False):
            ctx = T.cal_context(m, sensors, [(s, int(c)) for c in cal], args, [nrm] * cal.size).mean(0, keepdim=True)
        idx = np.concatenate([cal, pick])
        o, _, _ = T.forward_h(m, sensors, [(s, int(w)) for w in idx], args, norms=[nrm] * idx.size,
                              ctx=None if ctx is None else ctx.expand(idx.size, -1, -1))
    h = o["h"].float().cpu().numpy()
    hc, ht = h[:cal.size].mean(0), h[cal.size:]
    return ht, ht - hc


def cv(X, y, g, seed=0):
    p = np.zeros(y.size)
    for tr, te in GroupKFold(5).split(X, y, g):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
        clf.fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return {"balanced_accuracy": round(float(balanced_accuracy_score(y, p > 0.5)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--subjects", type=int, default=150)
    ap.add_argument("--windows", type=int, default=16)
    a = ap.parse_args()
    j = json.load(open(os.path.join(T.REP, a.model + ".json")))

    class A:
        pass
    args = A()
    args.__dict__.update(j["args"])
    m, sensors = T.build(args)
    m.load_state_dict(torch.load(os.path.join(T.RUNS, a.model + ".pt"), map_location=T.DEV))
    m.eval()
    rng = np.random.default_rng(0)
    vit = T.load_subjects(T.SPLIT_ROLE["unused"], None, seed=0)
    mim = T.load_mimic()
    vit = [vit[i] for i in sorted(rng.choice(len(vit), a.subjects, replace=False))]
    mim = [mim[i] for i in sorted(rng.choice(len(mim), a.subjects, replace=False))]
    Xa, Xr, y, g = [], [], [], []
    for lab, group in ((0, vit), (1, mim)):
        for s in group:
            ha, hr = embed(m, sensors, args, s, a.windows)
            Xa.append(ha); Xr.append(hr)
            y += [lab] * len(ha); g += [s.sid + str(lab)] * len(ha)
    Xa, Xr, y, g = np.concatenate(Xa), np.concatenate(Xr), np.array(y), np.array(g)
    res = {"model": a.model, "persons_per_hospital": a.subjects, "windows": int(y.size),
           "absolute": cv(Xa, y, g), "relative": cv(Xr, y, g)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"domain_shift_{a.model}.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
