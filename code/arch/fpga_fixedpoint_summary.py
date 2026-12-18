"""Summary of the fixed-point accuracy check (plan: reports/fpga/ANALYSIS_PLAN_fixedpoint.md).

Reads reports/fpga/fixedpoint_*.json; writes reports/fpga/fixedpoint_summary.json and prints a table.
Rule (BeatGraph-BP, fix16): per person, fused SBP MAE averaged over the three seeds; paired difference
fix16 - fp32 bootstrapped over persons (5,000 resamples, seed 0); preserved only if at every schedule on both sets
the point increase is <= 0.10 mmHg and the upper 95% CI bound is <= 0.20 mmHg.
Usage: python -I code/arch/fpga_fixedpoint_summary.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "reports", "fpga")
SCHED = ["single", "5", "10", "20", "30", "60", "120"]
SPLITS = ["val_report", "calfree"]


def load(model, version, split):
    p = os.path.join(OUT, f"fixedpoint_{model}_{version}_{split}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def person_mean(prefix, version, split, comp):
    """Per-person MAE averaged over seeds 0-2 -> {schedule: {sid: value}}; None if a seed is missing."""
    runs = [load(f"{prefix}_s{k}", version, split) for k in range(3)]
    if any(r is None for r in runs):
        return None
    out = {}
    for s in SCHED:
        maps = [dict(zip(r["schedules"][s]["sid"], np.array(r["schedules"][s]["fused"])[:, comp])) for r in runs]
        common = set.intersection(*[set(m) for m in maps])
        out[s] = {sid: float(np.mean([m[sid] for m in maps])) for sid in common}
    return out


def paired(a, b, rng):
    sids = sorted(set(a) & set(b))
    d = np.array([b[s] - a[s] for s in sids])
    bs = d[rng.integers(0, d.size, (5000, d.size))].mean(1)
    return [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4), len(sids)]


def main():
    res = {"plan_sha256": open(os.path.join(OUT, "ANALYSIS_PLAN_fixedpoint.sha256")).read().split()[0]}
    # harness checks
    chk = {}
    b16, f32 = load("f_graph_s0", "bf16", "val_report"), load("f_graph_s0", "fp32", "val_report")
    for sp in SPLITS:
        f24, f32s = load("f_graph_s0", "fix24", sp), load("f_graph_s0", "fp32", sp)
        if f24 and f32s:
            chk[f"fix24_minus_fp32_{sp}"] = {s: round(f24["schedules"][s]["mae"][0] - f32s["schedules"][s]["mae"][0], 4) for s in SCHED}
    if b16 and f32:
        chk["fp32_minus_bf16_val_report"] = {s: round(f32["schedules"][s]["mae"][0] - b16["schedules"][s]["mae"][0], 4) for s in SCHED}
    res["checks"] = chk
    for prefix in ("f_graph", "f_xres_ppg"):
        for version in ("fix16", "fix8"):
            for comp, cname in ((0, "sbp"), (1, "dbp")):
                key = f"{prefix}_{version}_{cname}"
                block, ok_all = {}, True
                for sp in SPLITS:
                    ref, fx = person_mean(prefix, "fp32", sp, comp), person_mean(prefix, version, sp, comp)
                    if ref is None or fx is None:
                        block[sp] = "missing"
                        ok_all = None
                        continue
                    rng = np.random.default_rng(0)
                    block[sp] = {s: {"fp32": round(float(np.mean(list(ref[s].values()))), 4),
                                     "fixed": round(float(np.mean(list(fx[s].values()))), 4),
                                     "diff_ci_n": paired(ref[s], fx[s], rng)} for s in SCHED}
                    if ok_all is not None:
                        ok_all = ok_all and all(v["diff_ci_n"][0] <= 0.10 and v["diff_ci_n"][2] <= 0.20 for v in block[sp].values())
                block["rule_met"] = ok_all
                res[key] = block
    sat = {}
    for f in sorted(os.listdir(OUT)):
        if f.startswith("fixedpoint_") and f.endswith(".json") and "_fix" in f:
            j = json.load(open(os.path.join(OUT, f)))
            sat[f[11:-5]] = {"saturation_rate": j.get("saturation_rate"), "activation_tensors": j.get("activation_tensors"),
                             "parameter_tensors": j.get("parameter_tensors"), "hooked_linear_conv": j.get("hooked_linear_conv")}
    res["saturation"] = sat
    json.dump(res, open(os.path.join(OUT, "fixedpoint_summary.json"), "w"), indent=1)
    print(json.dumps(res["checks"], indent=1))
    for k, v in res.items():
        if k.startswith("f_") and isinstance(v, dict):
            print(f"\n{k}: rule_met={v.get('rule_met')}")
            for sp in SPLITS:
                if isinstance(v.get(sp), dict):
                    print(f"  {sp}: " + "  ".join(f"{s}:{v[sp][s]['diff_ci_n'][0]:+.3f}[{v[sp][s]['diff_ci_n'][1]:+.3f},{v[sp][s]['diff_ci_n'][2]:+.3f}]" for s in SCHED))


if __name__ == "__main__":
    main()
