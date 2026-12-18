"""Build the LaTeX tables of the supplementary material from the stored result files.

Every number is read from reports/ (protocol, cost, posthoc, arch_runs). Four groups of statistics are computed here
from stored per-person results, with the protocol's paired person bootstrap (5,000 resamples, seed 0):
  - pilot P1: difference of each configuration from the base configuration (calibration-anchored SBP MAE);
  - method-level comparison (protocol Section 5): each baseline's offset estimate against the device output of the
    main model, three seeds each, person errors averaged over seeds;
  - effect of the ECG input for XResNet1d50 (XResNet1d50-P minus XResNet1d50-EP, three seeds each) and for the
    main model in MIMIC-III (PPG-only ablation minus main model, seed 0);
  - post hoc MIMIC-III ablations on the first 400 persons (ablation minus main model, seed 0, same persons);
  - Auricle: the 105 sessions come from 69 participants (session id = participant id + visit number). Every Auricle
    MAE and paired CI is recomputed here with the participant as the unit: a participant's error is the mean of the
    errors of their sessions, and the bootstrap resamples participants.
Usage: python make_supplement_tables.py <output_dir>
"""
import functools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REP = os.path.join(HERE, "reports")
PROT = os.path.join(REP, "protocol")
NBOOT = 5000

SPLITS = [("val_report", "Rep."), ("calfree", "CalFree"), ("aami", "AAMI"), ("unused", "Rem."),
          ("mimic", "MIMIC-III"), ("auricle", "Auricle")]
SCHED = ["single", "5", "10", "20", "30", "60", "120"]
SCHED_AUR = ["single", "5", "10", "20", "30"]
SCHED_LBL = {"single": "Single", "3": "3", "5": "5", "10": "10", "20": "20", "30": "30", "60": "60", "120": "120"}
MODELS = [("graph", r"\mn{}"), ("xres_ppg", "XResNet1d50-P"), ("xres_ecgppg", "XResNet1d50-EP"),
          ("xres101", "XResNet1d101-P"), ("papagei", "PaPaGei-S"), ("trees", "LightGBM trees")]
MODEL_LBL = dict(MODELS)
EST = [("last", "Last reading"), ("cal", "Cal.-anchored"), ("free", "Cal.-free"), ("offset", "Offset"),
       ("half", "Half blend"), ("fused", "Device output"), ("vgate", "Secondary gate")]
ABL = [("notime", "No elapsed-time gate"), ("ppgonly", "PPG only"), ("nopretrain", "No pretraining"),
       ("noselect", "No selection gate"), ("random", "Random selection"), ("nocalsel", "No calibration state in selection"),
       ("complete", "Complete graph"), ("nodelays", "No delay information"), ("fsq", "FSQ added")]
COND = [("motion_0.1", "M 10\\%"), ("motion_0.25", "M 25\\%"), ("dropout_0.1", "D 10\\%"), ("dropout_0.25", "D 25\\%")]


def load(*parts):
    return json.load(open(os.path.join(*parts)))


@functools.lru_cache(maxsize=None)
def prot(name):
    return load(PROT, name + ".json")


def num(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def ci(v, nd=2, bold=True):
    m, lo, hi = v
    mac = r"\cib" if bold and (lo > 0 or hi < 0) else r"\ci"
    return f"{mac}{{{num(m, nd)}}}{{{num(lo, nd)}}}{{{num(hi, nd)}}}"


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def pair(v, nd=2):
    return f"{num(v[0], nd)}/{num(v[1], nd)}"


def boot(d, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, d.size, (NBOOT, d.size))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def per_person(names, split, sched, est, sids=None):
    """Per-person MAE [sbp, dbp] of one estimator, averaged over the runs in `names` (same persons in every run)."""
    acc = None
    psids = sids if split.startswith("auricle") else None
    if psids is not None:
        sids = None
    for n in names:
        p = prot(f"{n}_{split}")["per_subject"][sched]
        d = dict(zip(p["sid"], np.asarray(p[est], float)))
        if acc is None:
            keys = sorted(d) if sids is None else [s for s in sids if s in d]
            acc = {k: [] for k in keys}
        for k in acc:
            acc[k].append(d[k])
    keys = list(acc)
    vals = np.array([np.mean(acc[k], 0) for k in keys])
    if not split.startswith("auricle"):
        return keys, vals
    groups = {}
    for k, v in zip(keys, vals):
        groups.setdefault(k.rsplit("_", 1)[0], []).append(v)
    pk = sorted(groups) if psids is None else [g for g in psids if g in groups]
    return pk, np.array([np.mean(groups[g], 0) for g in pk])


def pmae(names, split, sched, est):
    return per_person(names, split, sched, est)[1].mean(0)


def pdiff(names_a, est_a, names_b, est_b, split, sched, comp="sbp"):
    """Paired person bootstrap of (b - a); persons are participants for Auricle."""
    i = 0 if comp == "sbp" else 1
    ka, a = per_person(names_a, split, sched, est_a)
    kb, b = per_person(names_b, split, sched, est_b)
    assert ka == kb
    return boot(b[:, i] - a[:, i])


def break_even(names, split, scheds, est):
    """Shortest interval of the unbroken run, from the longest interval down, whose SBP gain over the last reading has
    a lower bound above zero (protocol Section 5)."""
    be = None
    for s in [x for x in scheds if x != "single"][::-1]:
        if pdiff(names, est, names, "last", split, s)[1] > 0:
            be = int(s)
        else:
            break
    return be


AUR = "auricle"
G3 = [f"f_graph_s{k}" for k in range(3)]
N_AUR_P = 69


def table(label, caption, colspec, header, rows, note=None, size=r"\scriptsize", sep="2pt"):
    out = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{label}}}", size,
           rf"\setlength{{\tabcolsep}}{{{sep}}}", r"\begin{threeparttable}",
           rf"\begin{{tabular}}{{@{{}}{colspec}@{{}}}}", r"\hline"]
    out += [h + r"\\" for h in header] + [r"\hline"]
    for r in rows:
        out.append(r"\hline" if r == "HLINE" else r + r"\\")
    out.append(r"\hline")
    out.append(r"\end{tabular}")
    if note:
        out.append(rf"\begin{{tablenotes}}[flushleft]\scriptsize\item[] {note}\end{{tablenotes}}")
    out.append(r"\end{threeparttable}")
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def sched_header(first, scheds, extra=""):
    return first + " & " + " & ".join(SCHED_LBL[s] for s in scheds) + extra


# ---------------------------------------------------------------------------------------------------------------
def t_pilots():
    out = []
    # P1
    j = load(REP, "arch_runs", "p1_reeval_laststep.json")
    base = np.array(j["p1_base"]["per_subject_cal_sbp"])
    desc = {"p1_base": "Base (learning rate $10^{-3}$, 3 layers, size 64)", "p1_lr3e-4": "Learning rate $3\\times10^{-4}$",
            "p1_layers2": "2 graph layers", "p1_dim96": "Embedding size 96", "p1_beta0.1": "Selection penalty weight 0.1",
            "p1_beta0.3": "Selection penalty weight 0.3", "p1_lam2": "Pairwise loss weight 2", "p1_lam0.5": "Pairwise loss weight 0.5"}
    rows = []
    for k in ["p1_base", "p1_lr3e-4", "p1_layers2", "p1_dim96", "p1_beta0.1", "p1_beta0.3", "p1_lam2", "p1_lam0.5"]:
        v = j[k]
        d = "--" if k == "p1_base" else ci(boot(np.array(v["per_subject_cal_sbp"]) - base))
        rows.append(f"{desc[k]} & {num(v['cal_sbp_mae'])} & {num(v['cal_dbp_mae'])} & {num(v['free_sbp_mae'])} & {d}")
    rows.append(f"Calibration reading carried forward & {num(j['p1_base']['m0_sbp_mae'])} & {num(j['p1_base']['m0_dbp_mae'])} & -- & --")
    out.append(table("p1", "Pilot P1: Training Settings (60 Validation Persons)", "lcccc",
                     ["Configuration & Cal.-anchored SBP & Cal.-anchored DBP & Cal.-free SBP & Difference from base (SBP)"],
                     rows, "MAE in mmHg; one reading at the start of the recording. Difference: configuration minus base, "
                           "95\\% CI from a paired person bootstrap. 300 training persons, 1,500 steps, last checkpoint."))
    # P1b
    rows = []
    for k, d in [("p1b_keep0.5", "Keep-rate target 0.5"), ("p1b_keep0.75", "Keep-rate target 0.75"),
                 ("p1b_nogate", "No selection gate"), ("p1b_random0.5", "Random selection, keep rate 0.5")]:
        v = load(REP, "arch_runs", k + ".json")["val"]
        rows.append(f"{d} & {num(v['cal_sbp_mae'])} & {num(v['cal_dbp_mae'])} & {num(v['free_sbp_mae'])} & {num(v['gate_open'])}")
    out.append(table("p1b", "Pilot P1b: Selection Under a Keep-Rate Budget (60 Validation Persons)", "lcccc",
                     ["Configuration & Cal.-anchored SBP & Cal.-anchored DBP & Cal.-free SBP & Mean gate weight"], rows,
                     "MAE in mmHg; one reading at the start of the recording; 300 training persons, 1,500 steps, best of five "
                     "checkpoints. The keep-rate target 0.5 was adopted."))
    # P2-P4
    def m3(name):
        s = prot(name + "_val_select")["schedules"]
        return (np.mean([s[k]["mae"]["fused"][0] for k in ["10", "30", "120"]]),
                np.mean([s[k]["mae"]["fused"][1] for k in ["10", "30", "120"]]))

    def late(name):
        s = prot(name + "_val_select")["schedules"]
        return np.mean([s[k]["mae"]["late"][0] for k in ["10", "30", "120"]])

    rows = []
    items = [("P2", "p2_graph", "Graph, elapsed-time gate (reference of P2)", "--"),
             ("P2", "p2_graph_gatedist", "Gate also sees the embedding distance", "Adopt if $\\geq$0.1 lower: not adopted"),
             ("P2", "p2_graph_fsq", "FSQ in stage 1", "Keep FSQ unless $>$0.1 higher: kept for P3"),
             ("P2", "p2_graph_notime", "No elapsed-time gate", "Kept whatever the result (rule fixed before P2); tested as ablation"),
             ("P2", "p2_resnet", "In-house ResNet (raw window)", "Reference encoder; replaced by the published encoders"),
             ("P2", "p2_trees", "LightGBM trees", "Reference model"),
             ("P3", "p3_graph_calsel", "Graph with calibration-aware selection", "Adopt if $\\geq$0.1 below P2 graph: adopted"),
             ("P3", "p3_graph_calsel_fsq", "Calibration-aware selection with FSQ", "Drop FSQ if $>$0.1 higher: FSQ dropped"),
             ("P3", "p3_xres_ppg", "XResNet1d50-P", "Reference encoder"),
             ("P3", "p3_xres_ecgppg", "XResNet1d50-EP", "Reference encoder"),
             ("P3", "p3_papagei", "PaPaGei-S", "Reference encoder"),
             ("P4", "p4_strip_node", "PPG strip module conditions every node", "Adopt if $\\geq$0.2 below P3 main, DBP not $>$0.1 higher, $\\leq$0.6~M parameters: not adopted"),
             ("P4", "p4_strip_level", "PPG strip module as a fourth level", "Same rule: not adopted"),
             ("P4", "p4_graph_dim96", "Embedding size 96", "Same rule: not adopted")]
    for pil, name, d, rule in items:
        s, dbp = m3(name)
        rows.append(f"{pil} & {d} & {num(s)} & {num(dbp)} & {rule}")
    for name, d in [("p4_strip_node", "Late fusion with the node-conditioning strip module"),
                    ("p4_strip_level", "Late fusion with the strip level")]:
        rows.append(f"P4 & {d} & {num(late(name))} & -- & Same rule: not adopted")
    out.append(table("p234", "Pilots P2--P4: Architecture Decisions (96 Selection Persons)", "llccl",
                     ["Pilot & Configuration & SBP & DBP & Pre-specified rule and outcome"], rows,
                     "Metric: device-output MAE (mmHg) averaged over cuff intervals of 10, 30, and 120~min. 300 training "
                     "persons, 3,000 steps, one seed. Each rule was fixed before the pilot was run. Late fusion: mean of the "
                     "device output and the strip module's own gated estimate (SBP only)."))
    return "".join(out)


# ---------------------------------------------------------------------------------------------------------------
def t_estimators():
    rows = []
    for sp, sl in SPLITS:
        sc = SCHED_AUR if sp == "auricle" else SCHED
        runs = [prot(f"f_graph_s{k}_{sp}")["schedules"] for k in range(3)]
        cnt = f"{N_AUR_P} persons, 105 sessions" if sp == AUR else f"{runs[0]['single']['n_subjects']:,} persons"
        rows.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{sl}}} ({cnt})}}")
        for e, el in EST:
            cells = []
            for s in sc:
                v = pmae(G3, sp, s, e) if sp == AUR else np.mean([r[s]["mae"][e] for r in runs], 0)
                cells.append(pair(v))
            cells += ["--"] * (7 - len(sc))
            rows.append(f"{el} & " + " & ".join(cells))
    return table("estimators", "MAE of Every Estimator of \\mn{}, Mean of Three Seeds (SBP/DBP, mmHg)", "lccccccc",
                 [sched_header("Estimator", SCHED)], rows,
                 "Columns: one reading at the start (Single) or a cuff reading every 5--120~min. Rep.: reporting half; "
                 "Rem.: remaining VitalDB persons. Secondary gate: the pre-specified secondary estimator (Section~\\ref{sec:supp_vgate}).",
                 size=r"\scriptsize", sep="3pt")


def t_gain(comp):
    rows = []
    for sp, sl in SPLITS:
        sc = SCHED_AUR if sp == "auricle" else SCHED
        for k in range(3):
            j = prot(f"f_graph_s{k}_{sp}")
            if sp == AUR:
                nm = [f"f_graph_s{k}"]
                cells = [ci(pdiff(nm, "fused", nm, "last", sp, s, comp)) for s in sc] + ["--"] * (7 - len(sc))
                be = {"fused": break_even(nm, sp, sc, "fused"), "cal": break_even(nm, sp, sc, "cal")}
            else:
                cells = [ci(j["schedules"][s]["gain_vs_last"]["fused"][comp]) for s in sc] + ["--"] * (7 - len(sc))
                be = j["break_even"]
            bes = "/".join("none" if be[x] is None else str(be[x]) for x in ("fused", "cal"))
            rows.append(f"{sl if k == 0 else ''} & {k} & " + " & ".join(cells) + f" & {bes if comp == 'sbp' else '--'}")
        rows.append("HLINE")
    rows = rows[:-1]
    return table(f"gain_{comp}", f"{comp.upper()} Gain of the Device Output Over the Last Reading (mmHg, 95\\% CI)",
                 "llcccccccc", [sched_header("Set & Seed", SCHED, " & Break-even")], rows,
                 "Gain: MAE of the carried-forward reading minus MAE of the device output; positive values favor the "
                 "device. Bold: CI excludes zero. " + ("Break-even (min): device output/calibration-anchored estimate, from the "
                 "SBP gain; none: no interval qualifies." if comp == "sbp" else "Break-even: given for SBP only (Table~\\ref{tab:gain_sbp})."))


def t_gate():
    rows = []
    for sp, sl in SPLITS[:2]:
        j = prot(f"f_graph_s0_{sp}")
        for e, el in EST[:5]:
            rows.append(f"{sl if e == 'last' else ''} & {el} & " + " & ".join(ci(j["schedules"][s]["fused_vs"][e]["sbp"]) for s in SCHED))
        rows.append("HLINE")
    rows = rows[:-1]
    t1 = table("gate", "Elapsed-Time Gate: Each Single Estimator Minus the Device Output (SBP, mmHg, Seed 0)",
               "llccccccc", [sched_header("Set & Estimator", SCHED)], rows,
               "Positive: the device output has the lower error. Bold: CI excludes zero. The pre-specified rule requires "
               "all five lower bounds above zero at two or more intervals on both sets.")
    rows = []
    for sp, sl in SPLITS:
        cells = []
        for k in range(3):
            if sp == AUR:
                nm = [f"f_graph_s{k}"]
                g = [s for s in SCHED_AUR if all(pdiff(nm, "fused", nm, e, sp, s)[1] > 0 for e, _ in EST[:5])]
            else:
                g = prot(f"f_graph_s{k}_{sp}")["gate_claim_schedules_sbp"]
            cells.append(", ".join(g) if g else "none")
        rows.append(f"{sl} & " + " & ".join(cells))
    t2 = table("gate_sched", "Cuff Intervals (min) at Which the Device Output Beat Every Single Estimator (SBP)", "llll",
               ["Set & Seed 0 & Seed 1 & Seed 2"], rows, "All five single estimators with lower CI bounds above zero.")
    return t1 + t2


def t_vgate():
    rows = []
    for sp, sl in SPLITS:
        sc = SCHED_AUR if sp == "auricle" else SCHED
        for k in range(3):
            j = prot(f"f_graph_s{k}_{sp}")
            if sp == AUR:
                nm = [f"f_graph_s{k}"]
                cells = [ci(pdiff(nm, "vgate", nm, "fused", sp, s)) for s in sc] + ["--"] * (7 - len(sc))
            else:
                cells = [ci(j["schedules"][s]["vgate_vs_fused"]["sbp"]) for s in sc] + ["--"] * (7 - len(sc))
            rows.append(f"{sl if k == 0 else ''} & {k} & " + " & ".join(cells))
        rows.append("HLINE")
    rows = rows[:-1]
    return table("vgate", "Secondary Gate: Device Output Minus Secondary Estimator (SBP, mmHg, 95\\% CI)", "llccccccc",
                 [sched_header("Set & Seed", SCHED)], rows,
                 "Positive: the secondary estimator has the lower error. Bold: CI excludes zero. The secondary gate was fitted "
                 "on the selection half and applied unchanged to the other sets.")


def t_encoder_mae():
    rows = []
    for sp, sl in SPLITS:
        sc = SCHED_AUR if sp == "auricle" else SCHED
        c0 = prot(f"compare_graph_vs_xres_ppg_{sp}")["schedules"]
        cnt = f"{N_AUR_P} persons, 105 sessions" if sp == AUR else f"{c0['single']['n_subjects']:,} persons"
        rows.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{sl}}} ({cnt})}}")
        if sp == AUR:
            for m, ml in MODELS:
                nm = [f"f_{m}_s{k}" for k in range(3)]
                rows.append(f"{ml} & " + " & ".join(pair(pmae(nm, sp, s, "fused")) for s in sc) + " & --" * (7 - len(sc)))
            continue
        rows.append(r"\mn{} & " + " & ".join(pair(c0[s]["mae_a"]) for s in sc) + " & --" * (7 - len(sc)))
        for m, ml in MODELS[1:]:
            c = prot(f"compare_graph_vs_{m}_{sp}")["schedules"]
            rows.append(f"{ml} & " + " & ".join(pair(c[s]["mae_b"]) for s in sc) + " & --" * (7 - len(sc)))
    return table("enc_mae", "MAE of the Device Output for Each Encoder, Mean of Three Seeds (SBP/DBP, mmHg)",
                 "lccccccc", [sched_header("Encoder", SCHED)], rows,
                 "Each person's error is averaged over the three seeds of a model, then over persons.", sep="4pt")


def t_encoder_diff(comp):
    rows = []
    for sp, sl in SPLITS:
        sc = SCHED_AUR if sp == "auricle" else SCHED
        for m, ml in MODELS[1:]:
            if sp == AUR:
                nm = [f"f_{m}_s{k}" for k in range(3)]
                cells = [ci(pdiff(G3, "fused", nm, "fused", sp, s, comp)) for s in sc]
            else:
                c = prot(f"compare_graph_vs_{m}_{sp}")["schedules"]
                cells = [ci(c[s][comp]) for s in sc]
            rows.append(f"{sl if m == 'xres_ppg' else ''} & {ml} & " + " & ".join(cells) + " & --" * (7 - len(sc)))
        rows.append("HLINE")
    rows = rows[:-1]
    return table(f"enc_diff_{comp}", f"{comp.upper()} Encoder Comparison: Baseline Minus \\mn{{}} (mmHg, 95\\% CI)",
                 "llccccccc", [sched_header("Set & Baseline", SCHED)], rows,
                 "Positive: \\mn{} has the lower error. Bold: CI excludes zero. Paired person bootstrap; each person's "
                 "error averaged over three seeds per model.")


def t_method():
    rows = []
    for sp, sl in SPLITS:
        sc = SCHED_AUR if sp == "auricle" else SCHED
        for m, ml in MODELS[1:]:
            cells = []
            for s in sc:
                ka, a = per_person([f"f_graph_s{k}" for k in range(3)], sp, s, "fused")
                kb, b = per_person([f"f_{m}_s{k}" for k in range(3)], sp, s, "offset", sids=ka)
                assert ka == kb
                cells.append(ci(boot(b[:, 0] - a[:, 0])))
            rows.append(f"{sl if m == 'xres_ppg' else ''} & {ml} & " + " & ".join(cells) + " & --" * (7 - len(sc)))
        rows.append("HLINE")
    rows = rows[:-1]
    return table("method", "Method-Level Comparison: Offset Estimate of Each Baseline Minus the Device Output of \\mn{} (SBP, mmHg, 95\\% CI)",
                 "llccccccc", [sched_header("Set & Baseline", SCHED)], rows,
                 "The offset estimate is the usual calibration of published models (calibration-free output shifted to "
                 "the reading). Positive: \\mn{} has the lower error. Bold: CI excludes zero. Three seeds per model.")


def t_ecg():
    rows = []
    for sp, sl in SPLITS:
        sc = SCHED_AUR if sp == "auricle" else SCHED
        cells = []
        for s in sc:
            ka, a = per_person([f"f_xres_ecgppg_s{k}" for k in range(3)], sp, s, "fused")
            kb, b = per_person([f"f_xres_ppg_s{k}" for k in range(3)], sp, s, "fused", sids=ka)
            assert ka == kb
            cells.append(ci(boot(b[:, 0] - a[:, 0])))
        rows.append(f"{sl} & XResNet1d50 & " + " & ".join(cells) + " & --" * (7 - len(sc)))
        if sp == AUR:
            rows.append(" & \\mn{} & " + " & ".join(ci(pdiff(["f_graph_s0"], "fused", ["f_abl_ppgonly"], "fused", sp, s))
                                                     for s in sc) + " & --" * (7 - len(sc)))
        elif sp in ("val_report", "calfree"):
            c = prot(f"compare_main_vs_f_abl_ppgonly_{sp}")["schedules"]
            rows.append(f" & \\mn{{}} & " + " & ".join(ci(c[s]["sbp"]) for s in sc) + " & --" * (7 - len(sc)))
        elif sp == "mimic":
            cells = []
            for s in sc:
                ka, a = per_person(["f_graph_s0"], sp, s, "fused")
                kb, b = per_person(["f_abl_ppgonly"], sp, s, "fused", sids=ka)
                assert ka == kb
                cells.append(ci(boot(b[:, 0] - a[:, 0])))
            rows.append(" & \\mn{} & " + " & ".join(cells))
        rows.append("HLINE")
    rows = rows[:-1]
    return table("ecg", "Effect of the ECG Input: PPG-Only Version Minus ECG-and-PPG Version (SBP, mmHg, 95\\% CI)",
                 "llccccccc", [sched_header("Set & Architecture", SCHED)], rows,
                 "Positive: adding the ECG lowers the error. XResNet1d50: XResNet1d50-P minus XResNet1d50-EP, three seeds "
                 "each. \\mn{}: PPG-only ablation minus main model, seed 0 (the ablation was not run on AAMI and Rem.). "
                 "Bold: CI excludes zero.")


def t_drift():
    rows = []
    for sp, sl in SPLITS:
        for m, ml in MODELS[1:]:
            f = os.path.join(PROT, f"compare_drift_graph_vs_{m}_{sp}.json")
            if not os.path.exists(f):
                continue
            j = load(f)
            q = j["fused_sbp_mae_by_quality_tertile"]
            qc = [ci(q[t]["b_minus_a"]) if t in q else "--" for t in ("low", "mid", "high")]
            rows.append(f"{sl if m == 'xres_ppg' else ''} & {ml} & {num(j['prevalence'], 3)} & {num(j['auroc_a'], 3)} & "
                        f"{num(j['auroc_b'], 3)} & {ci(j['a_minus_b'], 3)} & " + " & ".join(qc))
        rows.append("HLINE")
    rows = rows[:-1]
    return table("drift", "Embedding Distance as a Drift Signal and Error by Signal Quality (One Reading at the Start)",
                 "llcccccccc",
                 [r"Set & Baseline & Prev. & AUROC \mn{} & AUROC base & Difference & \multicolumn{3}{c}{SBP MAE, baseline minus \mn{}, by quality tertile}",
                  r" & & & & & & Low & Mid & High"], rows,
                 "Drift: true SBP change of 10~mmHg or more since the reading; Prev.: share of windows with drift. AUROC of "
                 "the distance between the window embedding and the calibration embedding, three seeds averaged; "
                 "difference \\mn{} minus baseline. Quality: share of usable beats in the window; a tertile is missing when "
                 "the quality values tie. Bold: CI excludes zero. Auricle: computed over the 105 sessions (CIs resample sessions, not participants).")


def t_ablation(comp):
    i = 0 if comp == "sbp" else 1
    rows = []
    for a, al in ABL:
        for sp, sl in [("val_report", "Rep."), ("calfree", "CalFree"), ("auricle", "Auricle")]:
            sc = SCHED_AUR if sp == "auricle" else SCHED
            if sp == AUR:
                cells = [ci(pdiff(["f_graph_s0"], "fused", [f"f_abl_{a}"], "fused", sp, s, comp)) for s in sc]
            else:
                c = prot(f"compare_main_vs_f_abl_{a}_{sp}")["schedules"]
                cells = [ci(c[s][comp]) for s in sc]
            rows.append(f"{al if sp == 'val_report' else ''} & {sl} & " + " & ".join(cells) + " & --" * (7 - len(sc)))
        rows.append("HLINE")
    rows = rows[:-1]
    return table(f"abl_{comp}", f"{comp.upper()} Ablations: Ablation Minus Main Model (Seed 0, mmHg, 95\\% CI)",
                 "llccccccc", [sched_header("Ablation & Set", SCHED)], rows,
                 "Positive: the main model has the lower error. Bold: CI excludes zero. Without the elapsed-time gate, the "
                 "output is the calibration-anchored estimate.")


def t_abl_mae():
    rows = []
    for sp, sl in [("val_report", "Rep."), ("calfree", "CalFree"), ("auricle", "Auricle")]:
        sc = SCHED_AUR if sp == "auricle" else SCHED
        c = prot(f"compare_main_vs_f_abl_notime_{sp}")["schedules"]
        rows.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{sl}}}}}")
        if sp == AUR:
            rows.append("Main model & " + " & ".join(pair(pmae(["f_graph_s0"], sp, s, "fused")) for s in sc) + " & --" * (7 - len(sc)))
            for a, al in ABL:
                rows.append(f"{al} & " + " & ".join(pair(pmae([f"f_abl_{a}"], sp, s, "fused")) for s in sc) + " & --" * (7 - len(sc)))
            continue
        rows.append("Main model & " + " & ".join(pair(c[s]["mae_a"]) for s in sc) + " & --" * (7 - len(sc)))
        for a, al in ABL:
            c = prot(f"compare_main_vs_f_abl_{a}_{sp}")["schedules"]
            rows.append(f"{al} & " + " & ".join(pair(c[s]["mae_b"]) for s in sc) + " & --" * (7 - len(sc)))
    return table("abl_mae", "MAE of the Main Model and Each Ablation, Seed 0 (SBP/DBP, mmHg)", "lccccccc",
                 [sched_header("Model", SCHED)], rows, None, sep="3pt")


def _rob_mean(r, m, cond, sched):
    """Full-precision mean SBP MAE over persons from the stored per-person values."""
    return float(np.mean(list(r["raw"][m][cond][sched].values())))


def _rob_increase(r, m, cond, sched):
    """Full-precision mean increase over the clean signal, over persons with both values."""
    clean, corr = r["raw"][m]["clean_0.0"][sched], r["raw"][m][cond][sched]
    keys = sorted(set(clean) & set(corr))
    return float(np.mean([corr[k] - clean[k] for k in keys]))


def t_robust():
    out = []
    order = ["f_graph_s0", "f_xres_ppg_s0", "f_xres_ecgppg_s0", "f_xres101_s0", "f_papagei_s0", "f_trees_s0", "f_abl_noselect", "f_abl_random"]
    lbl = {"f_graph_s0": r"\mn{}", "f_xres_ppg_s0": "XResNet1d50-P", "f_xres_ecgppg_s0": "XResNet1d50-EP",
           "f_xres101_s0": "XResNet1d101-P", "f_papagei_s0": "PaPaGei-S", "f_trees_s0": "LightGBM trees",
           "f_abl_noselect": "No selection gate", "f_abl_random": "Random selection"}
    rows = []
    for sp, sl in SPLITS[:2]:
        r = prot(f"robustness_{sp}")
        rows.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\textit{{{sl}}}}}")
        for m in order:
            cells = [num(_rob_mean(r, m, "clean_0.0", "single"))] + [num(_rob_mean(r, m, c, "single")) for c, _ in COND] + \
                    [num(_rob_mean(r, m, "clean_0.0", "30"))] + [num(_rob_mean(r, m, c, "30")) for c, _ in COND]
            rows.append(f"{lbl[m]} & " + " & ".join(cells))
    hdr = [r" & \multicolumn{5}{c}{One reading at the start} & \multicolumn{5}{c}{Cuff every 30~min}",
           "Model & Clean & " + " & ".join(c for _, c in COND) + " & Clean & " + " & ".join(c for _, c in COND)]
    out.append(table("rob_mae", "SBP MAE Under Synthetic PPG Artifacts (Seed 0, mmHg)", "lcccccccccc", hdr, rows,
                     "M: motion; D: dropout; nominal budget as a percentage of the window duration after the first 60~s, so the calibration windows of the first reading stay clean "
                     "(realized shares in Table~\\ref{tab:dose}).", sep="4pt"))
    rows = []
    for sp, sl in SPLITS[:2]:
        r = prot(f"robustness_{sp}")
        for m in order[1:]:
            cells = [ci(r["increase_comparison"][f"{m} | {c} | {s}"]["other_minus_graph"]) for s in ("single", "30") for c, _ in COND]
            rows.append(f"{sl if m == 'f_xres_ppg_s0' else ''} & {lbl[m]} & " + " & ".join(cells))
        g = r["increase_comparison"]
        rows.append(r" & \mn{} increase & " + " & ".join(num(_rob_increase(r, "f_graph_s0", c, s)) for s in ("single", "30") for c, _ in COND))
        rows.append("HLINE")
    rows = rows[:-1]
    hdr = [r" & & \multicolumn{4}{c}{One reading at the start} & \multicolumn{4}{c}{Cuff every 30~min}",
           "Set & Model & " + " & ".join(c for _, c in COND) * 1 + " & " + " & ".join(c for _, c in COND)]
    out.append(table("rob_inc", "Increase in SBP MAE Under Artifacts: Model Minus \\mn{} (Seed 0, mmHg, 95\\% CI)",
                     "llcccccccc", hdr, rows,
                     "Positive: the error of the model grows more than that of \\mn{}. Bold: CI excludes zero. The "
                     "pre-specified rule uses the four 30-min columns on both sets."))
    return "".join(out)


def t_realcuff():
    out = []
    rows = []
    names = [(f"graph_s{k}", rf"\mn{{}} seed {k}") for k in range(3)] + [(f"{m}_s0", ml) for m, ml in MODELS[1:]]
    for sp, sl in SPLITS[:4]:
        for n, nl in names:
            j = prot(f"realcuff_f_{n}_{sp}")
            rows.append(f"{sl if n == 'graph_s0' else ''} & {nl} & {j['n_persons']} & {num(j['mae']['last'][0])} & "
                        f"{num(j['mae']['fused'][0])} & {ci(j['gain_vs_last']['fused']['sbp'])} & {ci(j['gain_vs_last']['fused']['dbp'])}")
        rows.append("HLINE")
    rows = rows[:-1]
    out.append(table("realcuff", "Real Oscillometric Cuff Readings as Calibration", "llccccc",
                     ["Set & Model & Persons & Last cuff SBP & Device SBP & SBP gain & DBP gain"], rows,
                     "MAE and gain in mmHg with respect to the arterial reference; gain: last cuff value minus device output, "
                     "95\\% CI. Bold: CI excludes zero."))
    rows = []
    for sp, sl in SPLITS[:4]:
        j = prot(f"realcuff_f_graph_s0_{sp}")
        b = j["gain_vs_last_by_time_since_cuff_sbp"]
        d = j["cuff_minus_arterial_at_cuff_times"]
        rows.append(f"{sl} & {d['n_readings']} & {num(j['cuff_readings_per_person_median'], 0)} & "
                    f"{num(d['sbp_mean_sd'][0], 1)} ({num(d['sbp_mean_sd'][1], 1)}) & {num(d['dbp_mean_sd'][0], 1)} ({num(d['dbp_mean_sd'][1], 1)}) & "
                    + " & ".join(f"{ci(b[k]['gain'])} [{b[k]['n_persons']}]" for k in ["0-5", "5-10", "10-20", "20-60", "60-end"]))
    out.append(table("realcuff_time", "Cuff Readings and SBP Gain by Time Since the Cuff Reading (\\mn{}, Seed 0)",
                     "lcccccccccc",
                     [r"Set & Readings & Per person & Cuff$-$arterial SBP & Cuff$-$arterial DBP & 0--5 & 5--10 & 10--20 & 20--60 & $>$60 min"],
                     rows, "Cuff minus arterial: mean (SD) at the cuff times, mmHg. Gain in mmHg (95\\% CI) [persons]. "
                           "Per person: median number of cuff readings.", sep="2pt"))
    return "".join(out)


def t_cuff5():
    rows = []
    for sp, sl in [("val_report", "Rep."), ("auricle", "Auricle")]:
        j = prot(f"f_graph_s0_{sp}_cuff5")
        sc = SCHED_AUR if sp == "auricle" else SCHED
        if sp == AUR:
            nm, spc = ["f_graph_s0"], "auricle_cuff5"
            be = break_even(nm, spc, sc, "fused")
            cells = [ci(pdiff(nm, "fused", nm, "last", spc, s)) for s in sc]
        else:
            be = j["break_even"]["fused"]
            cells = [ci(j["schedules"][s]["gain_vs_last"]["fused"]["sbp"]) for s in sc]
        rows.append(f"{sl} & " + " & ".join(cells) + " & --" * (7 - len(sc))
                    + f" & {'none' if be is None else be}")
    return table("cuff5", "SBP Gain With a Simulated Cuff Error of SD 5~mmHg (\\mn{}, Seed 0, mmHg, 95\\% CI)", "lcccccccc",
                 [sched_header("Set", SCHED, " & Break-even")], rows,
                 "The reading value is the reference plus Gaussian error (SD 5~mmHg); scored targets are the reference values.")


def t_stale():
    js = [(sl, prot(f"f_graph_s0_{sp}")["staleness"]) for sp, sl in SPLITS]
    rows = [r"Prevalence of error $>$10~mmHg & " + " & ".join(num(j["prevalence_err_gt10"], 3) for _, j in js)]
    feats = [("log_dt", "Elapsed time"), ("dist", "Embedding distance"), ("d_rr", "RR change"), ("d_size", "PPG size change"),
             ("d_lat", "PPG delay change"), ("low_qual", "Low signal quality")]
    rows.append(r"\multicolumn{7}{@{}l}{\textit{AUROC of single inputs}}")
    rows += [f"{fl} & " + " & ".join(num(j["auroc_single"][f], 3) for _, j in js) for f, fl in feats]
    rows.append(r"\multicolumn{7}{@{}l}{\textit{AUROC within elapsed-time quintiles}}")
    rows += [f"{fl} & " + " & ".join(num(j["auroc_within_dt_quintiles"][f], 3) for _, j in js) for f, fl in feats[1:]]
    rows.append(r"\multicolumn{7}{@{}l}{\textit{AUROC of logistic models fitted on the selection half}}")
    for k, kl in [("time", "Time"), ("time+dist", "Time + distance"), ("time+features", "Time + signal features"), ("all", "All inputs")]:
        rows.append(f"{kl} & " + " & ".join(num(j["auroc_logistic_fitted_on_val_select"][k], 3) for _, j in js))
    rows.append(f"Risk head & " + " & ".join(num(j["auroc_risk_head"], 3) for _, j in js))
    rows.append(f"Risk head within quintiles & " + " & ".join(num(j["auroc_risk_head_within_dt_quintiles"], 3) for _, j in js))
    rows.append(r"\multicolumn{7}{@{}l}{\textit{AUROC differences (95\% CI)}}")
    for k, kl in [("time+dist_minus_time", "(Time + distance) $-$ time"), ("risk_head_minus_time", "Risk head $-$ time"),
                  ("all_minus_time+features", "All $-$ (time + features)")]:
        rows.append(f"{kl} & " + " & ".join(ci(j["auroc_difference_ci"][k], 3) for _, j in js))
    return table("stale", "Staleness Signals for an SBP Error Above 10~mmHg (\\mn{}, Seed 0, One Reading at the Start)",
                 "lcccccc", ["Measure & " + " & ".join(sl for sl, _ in js)], rows,
                 "Bold: CI excludes zero. Pre-specified rule: lower bound of (time + distance) $-$ time above zero on the "
                 "reporting half and every PulseDB test set, and distance AUROC above 0.55 within quintiles. Auricle: computed over the 105 sessions (CIs resample sessions, not participants).", sep="4pt")


def t_conformal():
    rows = []
    for sp, sl in SPLITS:
        j = prot(f"f_graph_s0_{sp}")
        c = j["conformal_90"]
        a = j["abstention_sbp_mae"]
        s, d = c["sbp"], c["dbp"]
        rows.append(f"{sl} & {num(s['coverage_mondrian'], 3)} & {num(s['mean_halfwidth_mondrian'], 1)} & "
                    + " & ".join(num(x, 3) for x in s["coverage_by_bin"]) + f" & {num(d['coverage_mondrian'], 3)} & "
                    f"{num(d['mean_halfwidth_mondrian'], 1)} & " + " & ".join(num(a[k]) for k in ["0%", "10%", "20%", "30%"]))
    return table("conformal", "Empirical 90\\% Intervals and Abstention (\\mn{}, Seed 0, One Reading at the Start)",
                 "lcccccccccccc",
                 [r" & \multicolumn{6}{c}{SBP} & \multicolumn{2}{c}{DBP} & \multicolumn{4}{c}{SBP MAE after abstention}",
                  r"Set & Cov. & Half-width & Bin 1 & Bin 2 & Bin 3 & Bin 4 & Cov. & Half-width & 0\% & 10\% & 20\% & 30\%"], rows,
                 "Coverage of intervals in four error-predictor bins (bin 1: lowest predicted risk), calibrated on half of the "
                 "selection persons; half-width in mmHg. Abstention: windows with the highest predicted error withheld; MAE pooled over windows. Auricle: pooled over the 105 sessions.", sep="3pt")


def t_change():
    rows = []
    ev = [("abs_ge20", "$|\\Delta|\\geq$20"), ("fall_ge20", "Fall $\\geq$20"), ("rise_ge20", "Rise $\\geq$20")]
    for sp, sl in SPLITS:
        j = prot(f"f_graph_s0_{sp}")["change_detection"]
        for e, el in ev:
            cells = []
            for s in ("single", "30"):
                v = j[s][e]
                cells += [num(v["prevalence"], 3), num(v["fused"], 3), num(v["time_only"], 3), num(v["fused_sensitivity_at_90spec"], 3)]
            rows.append(f"{sl if e == 'abs_ge20' else ''} & {el} & " + " & ".join(cells))
        rows.append("HLINE")
    rows = rows[:-1]
    return table("change", "Detection of SBP Changes of 20~mmHg or More Since the Reading (\\mn{}, Seed 0)", "llcccccccc",
                 [r" & & \multicolumn{4}{c}{One reading at the start} & \multicolumn{4}{c}{Cuff every 30~min}",
                  "Set & Event & Prev. & AUROC & Time only & Sens. & Prev. & AUROC & Time only & Sens."], rows,
                 "AUROC of the predicted change of the device output; time only: AUROC of the elapsed time; Sens.: "
                 "sensitivity at 90\\% specificity. Auricle: pooled over the 105 sessions.", sep="4pt")


def t_dt():
    bins = ["0-5", "5-10", "10-20", "20-30", "30-60", "60-120", "120-240"]
    rows = []
    for sp, sl in SPLITS:
        j = prot(f"f_graph_s0_{sp}")["dt_axis"]
        cells = []
        for b in bins:
            if b in j:
                cells.append(f"{num(j[b]['last'][0])}/{num(j[b]['fused'][0])} [{j[b]['n_subjects']}]")
            else:
                cells.append("--")
        rows.append(f"{sl} & " + " & ".join(cells))
    return table("dt", "SBP MAE Versus Time Since the Reading (\\mn{}, Seed 0, One Reading at the Start)", "lccccccc",
                 ["Set & " + " & ".join(b.replace("-", "--") for b in bins[:-1]) + " & 120--240 min"], rows,
                 "Last reading/device output, mmHg [persons with windows in the bin]. Auricle: pooled over the 105 sessions.", sep="3pt")


def t_activity():
    acts = [("rest", "Rest"), ("breath_hold", "Breath hold"), ("valsalva", "Valsalva"), ("exercise", "Exercise"), ("cold_pressor", "Cold pressor")]
    rows = []
    for s in ("single", "30"):
        for a, al in acts:
            base = prot("f_graph_s0_auricle")["by_activity"][s][a]
            cells = [str(base["n_subjects"]), num(base["last"][0])]
            for m, _ in MODELS:
                v = np.mean([prot(f"f_{m}_s{k}_auricle")["by_activity"][s][a]["fused"][0] for k in range(3)])
                cells.append(num(v))
            rows.append(f"{'Single' if s == 'single' else '30 min'} & {al} & " + " & ".join(cells))
        rows.append("HLINE")
    rows = rows[:-1]
    return table("activity", "Auricle: SBP MAE by Activity, Device Output, Mean of Three Seeds (mmHg)", "llcccccccc",
                 ["Cuff & Activity & Sessions & Last & " + " & ".join(ml for _, ml in MODELS)], rows,
                 "Activity labels of the Auricle protocol; the cold pressor test was done in the healthy group only. "
                 "Session-level means (no CI).", sep="3pt")


def t_context():
    out = []
    rows = []
    for m, ml in [("graph", r"\mn{}"), ("xres_ppg", "XResNet1d50-P")]:
        runs = [prot(f"f_{m}_s{k}_unused_anesthnet")["schedules"] for k in range(3)]
        for e, el in [("last", "Last cuff"), ("offset", "Offset"), ("fused", "Device output")]:
            if e == "last" and m != "graph":
                continue
            cells = [num(np.mean([r[s]["mae_map"][e] for r in runs])) for s in ("3", "5", "10")]
            rows.append(f"{'Simulated cuff' if e == 'last' else ml} & {el} & " + " & ".join(cells))
    out.append(table("context", "Context in a Published Setting: MAP MAE With a Simulated Cuff (Rem., Mean of Three Seeds, mmHg)",
                     "llccc", ["Model & Estimator & 3 min & 5 min & 10 min"], rows,
                     "Setting of Perdereau et al.~\\cite{perdereau2025anesthnet}: MAP, cuff equal to the reference plus "
                     "Gaussian error (SD 3.1~mmHg). Persons and preprocessing differ from that study, so the numbers are "
                     "context, not a head-to-head comparison.", sep="5pt"))
    return "".join(out)


def t_hardware():
    out = []
    names = [("f_graph_s0", r"\mn{}"), ("f_abl_ppgonly", r"\mn{} PPG only"), ("f_xres_ppg_s0", "XResNet1d50-P"),
             ("f_xres_ecgppg_s0", "XResNet1d50-EP"), ("f_xres101_s0", "XResNet1d101-P"), ("f_papagei_s0", "PaPaGei-S")]
    prep = load(REP, "cost", "pi4", "hw", "prep_papagei.json")
    rows = []
    for n, nl in names:
        c1 = load(REP, "cost", "pi4", f"cost_{n}_t1.json")
        c4 = load(REP, "cost", "pi4", f"cost_{n}_t4.json")
        h1 = load(REP, "cost", "pi4", "hw", f"hw_{n}_t1.json")
        h4 = load(REP, "cost", "pi4", "hw", f"hw_{n}_t4.json")
        hr = os.path.join(REP, "cost", "pi4", "hw", f"hw_{n}_t1_ecgrpeaks.json")
        prep_ms = load(hr)["packets_per_window_ms"] if os.path.exists(hr) else (prep["papagei_prep_ms_per_window"] if "papagei" in n else None)
        rows.append(f"{nl} & {c1['parameters'] / 1e6:.3f} & {c1['model_flops'] / 1e6:.0f} & {num(c1['onnx_fp32']['file_MB'])} & "
                    f"{num(c1['onnx_int8']['file_MB'])} & {num(prep_ms) if prep_ms is not None else '--'} & {num(c1['model_ms']['median_ms'], 1)} & "
                    f"{num(h1['latency_ms']['p50'], 1)} & {num(h1['latency_ms']['p99'], 1)} & {num(c1['onnx_int8']['embedding_ms']['median_ms'], 1)} & "
                    f"{num(h4['latency_ms']['p50'], 1)} & {num(c1['per_reading_ms']['median_ms'], 0)} & {sci(c1['onnx_fp32']['max_abs_diff_vs_torch'])}")
    out.append(table("hw_time", "Size and Time per 10-s Window on a Raspberry Pi~4", "lcccccccccccc",
                     [r" & & & \multicolumn{2}{c}{File (MB)} & Prep. & PyTorch & \multicolumn{2}{c}{ONNX FP32} & INT8 & 4 cores & Reading & ONNX",
                      r"Model & Param. (M) & FLOPs (M) & FP32 & INT8 & (ms) & (ms) & p50 & p99 & (ms) & p50 (ms) & (ms) & max diff"], rows,
                     "One core unless stated; medians. Prep.: input preparation (packet building with the standalone R-peak "
                     "detector for \\mn{}; released filtering for PaPaGei-S), not included in the network times. Reading: "
                     "PyTorch time to process one cuff reading (calibration windows). ONNX max diff: largest absolute "
                     "difference from the PyTorch embedding. The four-core runs reached the soft temperature limit of the "
                     "board and are not used for comparison.", sep="2.5pt"))
    rows = []
    for n, nl in names:
        h1 = load(REP, "cost", "pi4", "hw", f"hw_{n}_t1.json")
        hr = os.path.join(REP, "cost", "pi4", "hw", f"hw_{n}_t1_ecgrpeaks.json")
        h = load(hr) if os.path.exists(hr) else h1
        pipe = h.get("rss_peak_pipeline_MB")
        rows.append(f"{nl} & {num(h['import_ms'], 0)} & {num(h['session_ms'], 0)} & {num(h['first_inference_ms'], 0)} & "
                    f"{num(h['model_memory_MB'], 1)} & {num(h['rss_peak_after_runs_MB'], 1)} & {num(pipe, 1) if pipe else '--'} & "
                    f"{num(h1['sustained']['windows_per_s'], 1)} & {h1['board_before']['temp'].split('=')[1].replace(chr(39) + 'C', '')}--"
                    f"{h1['board_after']['temp'].split('=')[1].replace(chr(39) + 'C', '')}")
    out.append(table("hw_mem", "Start-Up, Memory, and Sustained Rate on One Core of a Raspberry Pi~4", "lcccccccc",
                     [r"Model & Import & Session & First run & Model & Peak RSS & Pipeline peak & Sustained & Temperature",
                      r" & (ms) & (ms) & (ms) & (MB) & (MB) & (MB) & (windows/s) & ($^{\circ}$C)"], rows,
                     "Import: loading the runtime libraries; Session: creating the ONNX Runtime session; Model: memory added "
                     "by the session; Pipeline peak: peak resident memory including packet building. Sustained: ONNX "
                     "Runtime network only (no packet building), windows per second over 60~s. Temperature before and after the one-core run. For \\mn{}, "
                     "import, session, first run, and memory are from the run with the standalone R-peak detector.",
                     sep="3pt"))
    return "".join(out)


def t_exploratory():
    out = []
    j = prot("posthoc_ppgonly_vs_all_mimic_3seeds")
    rows = []
    first = next(iter(j.values()))
    rows.append(r"PPG-only \mn{} (MAE) & " + " & ".join(num(first[s]["mae_ppgonly"]) for s in SCHED))
    lbl = {"graph (ECG+PPG)": r"\mn{}", "XResNet50 PPG": "XResNet1d50-P", "XResNet50 ECG+PPG": "XResNet1d50-EP",
           "XResNet101 PPG": "XResNet1d101-P", "PaPaGei-S": "PaPaGei-S", "Trees": "LightGBM trees"}
    for k, v in j.items():
        rows.append(f"{lbl.get(k, k)} & " + " & ".join(ci([v[s]["diff"]] + v[s]["ci95"]) for s in SCHED))
    out.append(table("x_ppgonly_mimic", "Post Hoc: PPG-Only \\mn{} in MIMIC-III, Other Model Minus PPG-Only (SBP, mmHg, Three Seeds)",
                     "lccccccc", [sched_header("Model", SCHED)], rows,
                     "First row: MAE of the PPG-only version. Other rows: positive values favor the PPG-only version. "
                     "1,909 persons. Bold: CI excludes zero. Its packets still use ECG R-peaks."))
    rows = []
    for sp, sl in SPLITS[:2]:
        r = prot(f"robustness_{sp}_posthoc_ppgonly")
        for c, cl in COND:
            cells = []
            for s in ("single", "30"):
                v = r["increase_comparison"][f"f_graph_s0 | {c} | {s}"]
                m, lo, hi = v["other_minus_graph"]
                cells += [num(v["increase_graph"]), num(v["increase_other"]), ci([-m, -hi, -lo])]
            rows.append(f"{sl if c == 'motion_0.1' else ''} & {cl} & " + " & ".join(cells))
        rows.append("HLINE")
    rows = rows[:-1]
    out.append(table("x_ppgonly_rob", "Post Hoc: SBP MAE Increase Under Artifacts, PPG-Only Version Versus \\mn{} (Seed 0, mmHg)",
                     "llcccccc", [r" & & \multicolumn{3}{c}{One reading at the start} & \multicolumn{3}{c}{Cuff every 30~min}",
                                  r"Set & Artifact & PPG only & \mn{} & Difference & PPG only & \mn{} & Difference"], rows,
                     "Difference: PPG-only increase minus \\mn{} increase, 95\\% CI. Bold: CI excludes zero."))
    j = prot("posthoc_robustness_absolute_mae")
    rows = []
    for sp, sl in SPLITS[:2]:
        for s, slab in [("30", "30 min"), ("single", "Single")]:
            for c, cl in [("clean_0.0", "Clean")] + COND:
                rows.append(f"{sl if (s == '30' and c == 'clean_0.0') else ''} & {slab if c == 'clean_0.0' else ''} & {cl} & "
                            + " & ".join(ci(j[f"{sp}|{s}|{c}|f_{m}_s0"]) for m, _ in MODELS[1:]))
        rows.append("HLINE")
    rows = rows[:-1]
    out.append(table("x_abs_rob", "Post Hoc: Absolute SBP MAE Under Artifacts, Model Minus \\mn{} (Seed 0, mmHg, 95\\% CI)",
                     "lllccccc", ["Set & Cuff & Signal & " + " & ".join(ml for _, ml in MODELS[1:])], rows,
                     "Positive: \\mn{} has the lower error. Bold: CI excludes zero."))
    rows = []
    for m, ml in MODELS[:5]:
        d = load(REP, "posthoc", f"domain_shift_f_{m}_s0.json")
        rows.append(f"{ml} & {num(d['absolute']['roc_auc'], 3)} & {num(d['absolute']['balanced_accuracy'], 3)} & "
                    f"{num(d['relative']['roc_auc'], 3)} & {num(d['relative']['balanced_accuracy'], 3)}")
    out.append(table("x_domain", "Post Hoc: Separability of the Two Hospitals From the Window Embeddings (Seed 0)", "lcccc",
                     [r" & \multicolumn{2}{c}{Absolute embedding} & \multicolumn{2}{c}{Relative to calibration}",
                      "Encoder & AUC & Bal. acc. & AUC & Bal. acc."], rows,
                     "Logistic classifier VitalDB versus MIMIC-III, 150 persons per hospital, five folds grouped by person. "
                     "Relative: window embedding minus calibration embedding, as used by the change head.", sep="5pt"))
    lw = os.path.join(REP, "posthoc", "level_weights_f_graph_s0.json")
    ps = os.path.join(REP, "posthoc", "packet_stats.json")
    if os.path.exists(lw) and os.path.exists(ps):
        lw, ps = load(lw), load(ps)
        rows = []
        for h in ("VitalDB", "MIMIC-III"):
            w = lw[h]["mean_weight_per_level"]
            q = ps[h]
            rows.append(f"{h} & {num(w[0], 3)} & {num(w[1], 3)} & {num(w[2], 3)} & {num(lw[h]['ecg_weight_person_iqr'][0])}--"
                        f"{num(lw[h]['ecg_weight_person_iqr'][1])} & {num(q['beats_per_window'], 1)} & {num(q['ecg_usable_share'], 3)} & "
                        f"{num(q['ppg_usable_share'], 3)} & {num(q['median_r_to_ppg_delay_ms'], 0)} & {num(q['within_person_delay_iqr_ms'], 0)}")
        out.append(table("x_levels", "Post Hoc: Level Weights of \\mn{} and Packet Statistics in the Two Hospitals", "lccccccccc",
                         [r" & \multicolumn{4}{c}{Level weight (seed 0)} & \multicolumn{5}{c}{Packets (median over persons)}",
                          r"Hospital & ECG & PPG & Joint & ECG IQR & Beats & ECG usable & PPG usable & Delay (ms) & Delay IQR (ms)"], rows,
                         "150 persons per hospital (VitalDB: remaining test persons). Level weights: one reading at the start, "
                         "up to 32 later windows per person. Delay: R-peak to PPG upstroke.", sep="3pt"))
    rows = []
    sc = SCHED
    for a, al in [("notime", "No elapsed-time gate"), ("noselect", "No selection gate"), ("nodelays", "No delay information"), ("ppgonly", "PPG only")]:
        cells = []
        for s in sc:
            kb, b = per_person([f"f_abl_{a}"], "mimic_first400", s, "fused")
            ka, g = per_person(["f_graph_s0"], "mimic", s, "fused", sids=kb)
            assert ka == kb
            cells.append(ci(boot(b[:, 0] - g[:, 0])))
        rows.append(f"{al} & " + " & ".join(cells))
    out.append(table("x_mimic_abl", "Post Hoc: Ablations in MIMIC-III, First 400 Persons, Ablation Minus Main Model (SBP, Seed 0, mmHg)",
                     "lccccccc", [sched_header("Ablation", SCHED)], rows,
                     "Positive: the main model has the lower error. Bold: CI excludes zero."))
    a = load(REP, "acquisition_val_report.json")
    conds = [("skew_3", "Skew 24 ms"), ("skew_5", "Skew 40 ms"), ("rate_64", "64 Hz"), ("bits_10", "10 bit"), ("bits_8", "8 bit")]
    rows = []
    for m, ml in [("f_graph_s0", r"\mn{}"), ("f_xres_ecgppg_s0", "XResNet1d50-EP"), ("f_xres_ppg_s0", "XResNet1d50-P")]:
        for s, slab in [("single", "Single"), ("30", "30 min")]:
            v = a["mae"][m][s]
            cells = [num(v["clean_0"])] + [num(v[c] - v["clean_0"]) if c in v else "--" for c, _ in conds]
            rows.append(f"{ml if s == 'single' else ''} & {slab} & " + " & ".join(cells))
    rows.append("HLINE")
    for m, ml in [("f_xres_ecgppg_s0", "XResNet1d50-EP"), ("f_xres_ppg_s0", "XResNet1d50-P")]:
        for s, slab in [("single", "Single"), ("30", "30 min")]:
            cells = ["--"] + [ci(a["increase_comparison"][f"{m} | {c} | {s}"]["other_minus_graph"]) if f"{m} | {c} | {s}" in a["increase_comparison"] else "--" for c, _ in conds]
            rows.append(f"{ml + ' $-$ ' + chr(92) + 'mn{}' if s == 'single' else ''} & {slab} & " + " & ".join(cells))
    out.append(table("x_acq", "Exploratory: Acquisition Settings, Reporting Half (Seed 0, SBP, mmHg)", "llcccccc",
                     ["Model & Cuff & Clean MAE & " + " & ".join(cl for _, cl in conds)], rows,
                     "Upper part: clean MAE and increase over clean. Lower part: increase of the model minus increase of "
                     "\\mn{} (95\\% CI); positive: the model is more sensitive. Skew: PPG delayed relative to the ECG; 64~Hz: "
                     "resampled to 64~Hz and back; bits: requantized over each window's range. Skew does not apply to "
                     "PPG-only models.", sep="3pt"))
    return "".join(out)



# ---------------------------------------------------------------------------------------------------------------
PCAUS = os.path.join(REP, "protocol_causal")


def t_review():
    out = []
    # realized artifact share
    a = load(REP, "robustness_artefact_levels.json")
    rows = []
    for sp, sl in SPLITS[:2]:
        for c, cl in COND:
            v = a[sp][c]
            r_, nmn = v["realized_share"], v["nominal_share"]
            rows.append(f"{sl if c == 'motion_0.1' else ''} & {cl} & {100 * nmn['mean']:.1f} & {100 * r_['mean']:.1f} & "
                        f"{100 * r_['median']:.1f} & {100 * r_['p05']:.1f}--{100 * r_['p95']:.1f} & {num(v['snr_window_db']['median'], 1) if 'snr_window_db' in v else '--'}")
        rows.append("HLINE")
    out.append(table("dose", "Realized Share of the PPG Window Affected by the Synthetic Artifacts (\\%)", "llccccc",
                     ["Set & Nominal budget & Drawn & Realized mean & Median & p05--p95 & Window SNR (dB)"], rows[:-1],
                     "Segments of 1--3~s are drawn until their summed length reaches the nominal budget, so the drawn share "
                     "exceeds the budget; overlapping segments make the realized (distinct-sample) share smaller than the drawn "
                     "share. Shares over all corrupted windows (every window after the first 60~s); replay of the stored corruption, maximum "
                     "difference 0. SNR: median ratio of clean PPG power to artifact power per window.", sep="4pt"))
    # anchor events
    ev = load(REP, "posthoc", "anchor_events.json")
    rows = []
    for sp, sl in SPLITS:
        sc = SCHED_AUR if sp == AUR else SCHED
        cells = []
        for s_ in sc[1:]:
            v = ev[sp][s_]
            cells.append(f"{100 * v['delayed'] / v['readings']:.0f}/{100 * v['dropped'] / v['readings']:.0f}/"
                         f"{100 * v['scored_share_of_windows']:.0f}")
        rows.append(f"{sl} & " + " & ".join(cells) + " & --" * (6 - len(sc[1:])))
    out.append(table("anchors", "Scheduled Readings Delayed or Dropped by Gaps in the Recordings", "lcccccc",
                     ["Set & 5 & 10 & 20 & 30 & 60 & 120 min"], rows,
                     "Cells: delayed/dropped readings (\\% of scheduled readings) and scored windows (\\% of analyzed windows). "
                     "Delayed: no window starts in the 60~s after the scheduled time, and the first later window is the "
                     "calibration window (median delay 2--13~min across sets and intervals). Dropped: no calibration window "
                     "before the next scheduled reading; the windows until that reading are not scored. Rules are identical "
                     "for all estimators and models. One reading at the start: no delay or drop.", sep="5pt"))
    # prefix invariance
    pi = load(REP, "posthoc", "prefix_invariance.json")
    rows = []
    for sp, sl in SPLITS[:4]:
        v = pi[sp]
        d = v["lag_abs_diff_samples"]
        rows.append(f"{sl} & {v['persons']} & {v['ecg_polarity_differs']} & {v['ppg_polarity_differs']} & "
                    f"{8 * d['median']:.0f} & {100 * d['share_gt_19']:.0f}")
    out.append(table("prefix", "Person-Level References Computed From the First Calibration Minute Versus the Frozen Builder",
                     "lccccc", ["Set & Persons & ECG polarity differs & PPG polarity differs & Median lag change (ms) & Lag change $>$150~ms (\\%)"],
                     rows, "The frozen builder takes the ECG polarity from all windows of the file, the PPG polarity and lag "
                           "from its first 30 windows, and the size reference from its first 20 windows; the causal version uses only the calibration windows "
                           "of the first reading.", sep="4pt"))
    # causal replay
    rows = []
    for sp, sl in SPLITS[:4]:
        if not os.path.exists(os.path.join(PCAUS, f"f_graph_s2_{sp}.json")):
            continue
        org = [prot(f"f_graph_s{k}_{sp}") for k in range(3)]
        cau = [load(PCAUS, f"f_graph_s{k}_{sp}.json") for k in range(3)]
        m_o = [np.mean([r["schedules"][x]["mae"]["fused"][0] for r in org]) for x in SCHED]
        m_c = [np.mean([r["schedules"][x]["mae"]["fused"][0] for r in cau]) for x in SCHED]
        rows.append(f"{sl} & Frozen & " + " & ".join(num(x) for x in m_o))
        rows.append(f" & Causal & " + " & ".join(num(x) for x in m_c))
        diffs = []
        for x in SCHED:
            ka, a_ = per_person_dir(org, x)
            kb, b_ = per_person_dir(cau, x)
            common = sorted(set(ka) & set(kb))
            da = dict(zip(ka, a_))
            db = dict(zip(kb, b_))
            diffs.append(ci(boot(np.array([db[k] - da[k] for k in common]))))
        rows.append(" & Causal $-$ frozen & " + " & ".join(diffs))
        rows.append("HLINE")
    if rows:
        out.append(table("replay", "Causal Replay: Device-Output SBP MAE of \\mn{} With Causal Input Preparation (mmHg)",
                         "llccccccc", [sched_header("Set & Version", SCHED)], rows[:-1],
                         "Frozen: stored results; causal: the same frozen models (three seeds) on packets rebuilt with the "
                         "person-level references taken only from the first calibration minute (one-window exception: Section~\\ref{sec:supp_checks}). MAE rows: mean of three seeds. "
                         "Causal $-$ frozen: paired person difference, seeds averaged (positive: causal worse). Bold: CI excludes zero.", sep="2pt"))
    # encoder comparison with the causal replay
    ce_path = os.path.join(REP, "posthoc", "causal_encoder_compare.json")
    if os.path.exists(ce_path):
        ce = load(ce_path)
        rows = []
        for sp, sl in SPLITS:
            if sp not in ce:
                continue
            sc = [x for x in SCHED if x in next(iter(ce[sp].values()))]
            for m, ml in MODELS[1:]:
                rows.append(f"{sl if m == 'xres_ppg' else ''} & {ml} & "
                            + " & ".join(ci(ce[sp][m][x]) if x in sc else "--" for x in SCHED))
            rows.append("HLINE")
        out.append(table("causal_enc", "Encoder Comparison With the Causal Replay of \\mn{}: Baseline Minus \\mn{} (SBP, mmHg, 95\\% CI)",
                         "llccccccc", [sched_header("Set & Baseline", SCHED)], rows[:-1],
                         "\\mn{}: causal replay, three seeds. Baselines: stored results, three seeds; the XResNet models and "
                         "PaPaGei-S read raw windows and are not affected by the packet references, whereas the trees use "
                         "packet features and were not replayed. Positive: \\mn{} has the lower error. Bold: CI excludes zero.",
                         sep="2pt"))
    # signal-free shrinkage baseline
    sb_path = os.path.join(REP, "posthoc", "shrink_baseline.json")
    if False and os.path.exists(sb_path):  # signal-free comparator: removed from the supplement (outside its scope)
        sb = load(sb_path)
        rows = []
        for sp, sl in SPLITS:
            if sp not in sb["sets"]:
                continue
            sc = SCHED_AUR if sp == AUR else SCHED
            r_ = sb["sets"][sp]
            rows.append(f"{sl} & Last / shrink / device & " + " & ".join(
                f"{num(r_[x]['mae_last'][0], 1)}/{num(r_[x]['mae_shrink'][0], 1)}/{num(r_[x]['mae_device'][0], 1)}" for x in sc)
                + " & --" * (7 - len(sc)))
            rows.append(f" & Shrink $-$ device & " + " & ".join(ci(r_[x]["shrink_minus_device_sbp"]) for x in sc) + " & --" * (7 - len(sc)))
            rows.append("HLINE")
        (a_s, b_s), (a_d, b_d) = sb["params_sbp_dbp"]
        out.append(table("shrink", "Signal-Free Comparator: Last Reading Shrunk Toward the Population Mean (SBP, mmHg)",
                         "llccccccc", [sched_header("Set & Estimator", SCHED)], rows[:-1],
                         f"Shrink: $y_{{\\mathrm{{last}}}} + w(\\Delta t)(\\mu - y_{{\\mathrm{{last}}}})$ with "
                         f"$w = \\sigma(a + b\\ln(1 + \\Delta t))$, fitted on the selection half (SBP: $a = {num(a_s, 2)}$, "
                         f"$b = {num(b_s, 2)}$); it uses no signal. Device: \\mn{{}}, mean of three seeds. Positive: the device "
                         "has the lower error. Auricle persons are participants. Bold: CI excludes zero.", sep="2pt"))
    # causal robustness replay
    rows = []
    for sp, sl in SPLITS[:2]:
        f = os.path.join(REP, "protocol", f"robustness_causal_{sp}.json")
        if not os.path.exists(f):
            continue
        rc = load(f)["raw"]["f_graph_s0"]
        ro = prot(f"robustness_{sp}")["raw"]
        for c, cl in COND:
            cells = []
            for x in ("single", "30"):
                inc_c = {k: rc[c][x][k] - rc["clean_0.0"][x][k] for k in rc[c][x] if k in rc["clean_0.0"][x]}
                inc_o = {k: ro["f_graph_s0"][c][x][k] - ro["f_graph_s0"]["clean_0.0"][x][k] for k in ro["f_graph_s0"][c][x]}
                cells.append(f"{num(np.mean(list(inc_o.values())))}/{num(np.mean(list(inc_c.values())))}")
                for m in ("f_xres_ppg_s0", "f_xres_ecgppg_s0", "f_xres101_s0"):
                    inc_m = {k: ro[m][c][x][k] - ro[m]["clean_0.0"][x][k] for k in ro[m][c][x]}
                    ks = sorted(set(inc_m) & set(inc_c))
                    if m == "f_xres101_s0" or x == "30":
                        pass
                lo = min(boot(np.array([ro[m][c]["30"][k] - ro[m]["clean_0.0"]["30"][k] - inc_c_k for k, inc_c_k in
                                        ((k, rc[c]["30"][k] - rc["clean_0.0"]["30"][k]) for k in ro[m][c]["30"] if k in rc[c]["30"])]))[1]
                         for m in ("f_xres_ppg_s0", "f_xres_ecgppg_s0", "f_xres101_s0")) if x == "30" else None
            cells.append("yes" if lo is not None and lo > 0 else "no")
            rows.append(f"{sl if c == 'motion_0.1' else ''} & {cl} & " + " & ".join(cells))
        rows.append("HLINE")
    if rows:
        out.append(table("rob_replay", "Causal Replay of the Degradation Test (\\mn{}, Seed 0, SBP)", "llccc",
                         ["Set & Artifact & Increase, single (frozen/causal) & Increase, 30~min (frozen/causal) & Rule vs. XResNets (causal)"],
                         rows[:-1], "Increase over the clean signal in mmHg. Rule: the lower CI bound of (XResNet increase minus "
                                    "causal \\mn{} increase) is above zero for all three XResNet models (30~min).", sep="4pt"))
    return "".join(out)


def per_person_dir(runs, sched):
    acc = {}
    for r in runs:
        p = r["per_subject"][sched]
        for sid, v in zip(p["sid"], p["fused"]):
            acc.setdefault(sid, []).append(v[0])
    keys = sorted(acc)
    return keys, np.array([np.mean(acc[k]) for k in keys])


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    parts = {"pilots": t_pilots, "estimators": t_estimators, "gain": lambda: t_gain("sbp") + t_gain("dbp"),
             "gate": t_gate, "vgate": t_vgate,
             "encoders": lambda: t_encoder_mae() + t_encoder_diff("sbp") + t_encoder_diff("dbp"),
             "method": t_method, "ecg": t_ecg, "drift": t_drift,
             "ablations": lambda: t_abl_mae() + t_ablation("sbp") + t_ablation("dbp"),
             "robustness": t_robust, "realcuff": t_realcuff, "cuff5": t_cuff5, "stale": t_stale, "conformal": t_conformal,
             "change": t_change, "dt": t_dt, "activity": t_activity, "context": t_context, "hardware": t_hardware,
             "exploratory": t_exploratory, "review": t_review}
    only = sys.argv[2:]
    for k, f in parts.items():
        if only and k not in only:
            continue
        s = f()
        open(os.path.join(out_dir, f"tab_{k}.tex"), "w", encoding="utf-8", newline="\n").write(s)
        print("wrote", k, len(s), flush=True)


if __name__ == "__main__":
    main()
