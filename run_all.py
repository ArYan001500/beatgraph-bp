"""Run the whole study in order: data preparation, training, evaluation, comparisons, post hoc analyses, tables and
figures. The commands are those of the original runs; a step is skipped when its output already exists, so the script
can be stopped and started again. Each step's output goes to <BP_DATA>/logs/<step>.log, and run_all.log lists the
steps with START, DONE and FAIL.

Usage: python run_all.py [--stages prepare,train,evaluate,compare,posthoc,fpga_python,tables] [--dry-run]
       Data folder: BP_DATA (default ./data); run download_data.py first.
Stages "device" (Raspberry Pi 4 timing) and "fpga_hls" (AMD Vitis/Vivado 2025.2 and a ZedBoard) need the hardware
and are run only when named.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get("BP_DATA", os.path.join(REPO, "data")))
os.environ["BP_DATA"] = DATA
ARCH = os.path.join(REPO, "code", "arch")
HLS = os.path.join(REPO, "code", "hls")
PROT = os.path.join(REPO, "reports", "protocol")
LOGS = os.path.join(DATA, "logs")
PV, MI = os.path.join(DATA, "pulsedb_v2"), os.path.join(DATA, "mimic")

SEEDS = (0, 1, 2)
COMMON = ["--steps", "15000", "--eval_every", "1000"]
MAIN = ["--keep_target", "0.5", "--pretrain_steps", "1000", "--cal_select"]
ABLATIONS = {"f_abl_notime": MAIN + ["--no_time_gate"], "f_abl_noselect": MAIN + ["--no_gate"],
             "f_abl_random": MAIN + ["--random_keep", "0.5"], "f_abl_complete": MAIN + ["--complete_graph"],
             "f_abl_nodelays": MAIN + ["--no_delays"], "f_abl_ppgonly": MAIN + ["--ppg_only"],
             "f_abl_nopretrain": MAIN + ["--pretrain_steps", "0"], "f_abl_fsq": MAIN + ["--fsq"],
             "f_abl_nocalsel": [x for x in MAIN if x != "--cal_select"]}
BASELINES = {"f_xres_ppg": ["--encoder", "xresnet50", "--ppg_only"], "f_xres_ecgppg": ["--encoder", "xresnet50"],
             "f_xres101": ["--encoder", "xresnet101", "--ppg_only"], "f_papagei": ["--encoder", "papagei", "--lr", "3e-4"]}
SPLITS_MAIN = ["val_select", "val_report", "calfree", "aami", "unused", "auricle", "mimic"]
SPLITS_ABL = ["val_select", "val_report", "calfree", "auricle"]
COMPARE = {"graph_vs_xres_ppg": "f_xres_ppg", "graph_vs_xres_ecgppg": "f_xres_ecgppg", "graph_vs_xres101": "f_xres101",
           "graph_vs_papagei": "f_papagei", "graph_vs_trees": "f_trees"}
SEED0 = ["f_xres_ppg_s0", "f_xres_ecgppg_s0", "f_xres101_s0", "f_papagei_s0"]


def seeds(family):
    return [f"{family}_s{s}" for s in SEEDS]


def py(script, *args, cwd_script=ARCH):
    return [sys.executable, os.path.join(cwd_script, script)] + [str(a) for a in args]


def prot(name):
    return os.path.join(PROT, name + ".json")


def stage_prepare():
    s = []
    roles = os.path.join(PV, "extracted", "v1_roles.json")
    s.append(("roles", roles, ["copy", os.path.join(REPO, "metadata", "v1_roles.json"), roles]))
    for part, out in (("PulseDB_Vital", PV), ("PulseDB_MIMIC", MI)):
        src = os.path.join(DATA, "download", part + ".zip.0*")
        s.append((f"convert {part}", os.path.join(out, "extracted", ".converted"),
                  py("pulsedb_convert.py", "--src", src, "--out", os.path.join(out, "extracted"))))
        s.append((f"ids {part}", os.path.join(out, "ids", ".done"),
                  py("pulsedb_ids.py", "--src", src, "--out", os.path.join(out, "ids"))))
    if QUICK:   # the subjects of metadata/quick_subjects.txt only
        sids = open(os.path.join(REPO, "metadata", "quick_subjects.txt")).read().split()
        s.append(("packets vitaldb (quick)", os.path.join(PV, "packets", ".quick"), py("pulsedb_packets.py", *sids)))
    else:
        s.append(("packets vitaldb", os.path.join(PV, "packets", ".done"), py("pulsedb_packets.py")))
    s.append(("packets mimic", os.path.join(MI, "packets", ".done"), py("mimic_packets.py", "--workers", 8)))
    s.append(("packets auricle", os.path.join(DATA, "auricle", "derived", "packets_pulsedb_format", ".done"),
              py("auricle_packets.py")))
    s.append(("recording audit", os.path.join(REPO, "reports", "recording_audit.json"), py("recording_audit.py")))
    s.append(("vitaldb link", os.path.join(PV, "vitaldb_clinical", "pulsedb_to_vitaldb.csv"),
              py("vitaldb_link.py", "--clinical", os.path.join(PV, "vitaldb_clinical", "clinical_data.csv"))))
    s.append(("vitaldb cuff tracks", os.path.join(PV, "vitaldb_tracks", ".done"),
              [sys.executable, os.path.join(REPO, "download_data.py"), "--parts", "vitaldb_tracks"]))
    return s


def stage_train():
    s, arch = [], os.path.join(REPO, "reports", "arch_runs")
    runs = {f"f_graph_s{k}": ["--seed", k] + MAIN for k in SEEDS}
    runs.update({n: ["--seed", 0] + f for n, f in ABLATIONS.items()})
    for fam, flags in BASELINES.items():
        runs.update({f"{fam}_s{k}": ["--seed", k] + flags for k in SEEDS})
    runs.update({f"f_abl_ppgonly_s{k}": ["--seed", k] + MAIN + ["--ppg_only"] for k in (1, 2)})   # post hoc
    for name, flags in runs.items():
        s.append((f"train {name}", os.path.join(arch, name + ".json"), py("train.py", "--name", name, *COMMON, *flags)))
    for k in SEEDS:
        s.append((f"train f_trees_s{k}", os.path.join(arch, f"f_trees_s{k}.json"),
                  py("baseline_trees.py", "--name", f"f_trees_s{k}", "--seed", k)))
    return s


def stage_evaluate():
    s = []

    def ev(model, split, *extra, tag=None, trees=False):
        out = prot(tag or f"{model}_{split}")
        s.append((f"eval {tag or model + ' ' + split}", out,
                  py("protocol_eval.py", "--trees" if trees else "--model", model, "--split", split, *extra)))
    for fam in ["f_graph"] + list(BASELINES) + ["f_trees"]:
        for m in seeds(fam):
            for sp in SPLITS_MAIN:
                ev(m, sp, trees=fam == "f_trees")
    for m in ABLATIONS:
        for sp in SPLITS_ABL:
            ev(m, sp)
    ev("f_abl_ppgonly", "mimic")
    for m in ("f_abl_ppgonly_s1", "f_abl_ppgonly_s2"):
        for sp in ("val_report", "calfree", "mimic"):
            ev(m, sp)
    for m in ("f_abl_notime", "f_abl_noselect", "f_abl_nodelays", "f_abl_ppgonly"):   # post hoc, first 400 persons
        ev(m, "mimic", "--limit", 400, tag=f"{m}_mimic_first400")
    for m in seeds("f_graph") + seeds("f_xres_ppg"):
        for sp in ("val_select", "unused"):
            ev(m, sp, "--context", "anesthnet", tag=f"{m}_{sp}_anesthnet")
    for sp in ("val_report", "auricle"):
        ev("f_graph_s0", sp, "--cuff_sd", 5, tag=f"f_graph_s0_{sp}_cuff5")
    return s


def stage_compare():
    s, graph = [], ",".join(seeds("f_graph"))
    for label, fam in COMPARE.items():
        for sp in ["val_report", "calfree", "aami", "unused", "auricle", "mimic"]:
            base = ["--a", graph, "--b", ",".join(seeds(fam)), "--split", sp, "--label", label]
            s.append((f"compare {label} {sp}", prot(f"compare_{label}_{sp}"), py("compare_runs.py", *base)))
            if fam != "f_trees":
                s.append((f"compare drift {label} {sp}", prot(f"compare_drift_{label}_{sp}"),
                          py("compare_runs.py", *base, "--drift")))
    for abl in ABLATIONS:
        for sp in ("val_report", "calfree", "auricle"):
            s.append((f"compare main vs {abl} {sp}", prot(f"compare_main_vs_{abl}_{sp}"),
                      py("compare_runs.py", "--a", "f_graph_s0", "--b", abl, "--split", sp, "--label", f"main_vs_{abl}")))
    for sp in ("val_report", "calfree"):
        s.append((f"robustness {sp}", prot(f"robustness_{sp}"),
                  py("robustness_eval.py", "--split", sp, "--graph", "f_graph_s0",
                     "--others", ",".join(SEED0 + ["f_abl_noselect", "f_abl_random"]), "--trees", "f_trees_s0")))
    for sp in ("val_report", "calfree", "aami", "unused"):
        s.append((f"realcuff align {sp}", os.path.join(PV, "vitaldb_clinical", f"realcuff_alignment_{sp}.csv"),
                  py("realcuff.py", "--split", sp)))
        for m in seeds("f_graph") + SEED0:
            s.append((f"realcuff {m} {sp}", prot(f"realcuff_{m}_{sp}"),
                      py("realcuff.py", "--split", sp, "--evaluate", "--model", m)))
        s.append((f"realcuff f_trees_s0 {sp}", prot(f"realcuff_f_trees_s0_{sp}"),
                  py("realcuff.py", "--split", sp, "--evaluate", "--trees", "f_trees_s0")))
    return s


def stage_posthoc():
    s = []
    for sp in ("val_report", "calfree"):   # the output name of robustness_eval.py is moved to the post hoc name
        s.append((f"robustness post hoc ppg-only {sp}", prot(f"robustness_{sp}_posthoc_ppgonly"),
                  ["posthoc_robustness", sp]))
    s.append(("absolute MAE under artefacts", prot("posthoc_robustness_absolute_mae"), py("posthoc_absolute_mae.py")))
    s.append(("ppg-only graph vs all, MIMIC", prot("posthoc_ppgonly_vs_all_mimic_3seeds"), py("posthoc_ppgonly_mimic.py")))
    s.append(("artefact levels", os.path.join(REPO, "reports", "robustness_artefact_levels.json"),
              py("artefact_levels.py", "--splits", "val_report,calfree")))
    s.append(("causal packets vitaldb", os.path.join(PV, "packets_causal", ".done"),
              py("causal_packets.py", "vitaldb", os.path.join(PV, "packets_causal"))))
    s.append(("causal packets mimic", os.path.join(MI, "packets_causal", ".done"),
              py("causal_packets.py", "mimic", os.path.join(MI, "packets_causal"))))
    for m in seeds("f_graph"):
        for sp in ("val_report", "calfree", "aami", "mimic"):
            s.append((f"causal replay {m} {sp}", os.path.join(REPO, "reports", "protocol_causal", f"{m}_{sp}.json"),
                      py("replay_causal_eval.py", "--model", m, "--split", sp)))
    for sp in ("val_report", "calfree"):
        s.append((f"causal robustness {sp}", prot(f"robustness_causal_{sp}"),
                  py("robustness_causal_eval.py", "--split", sp, "--graph", "f_graph_s0")))
    posthoc = os.path.join(REPO, "reports", "posthoc")
    s.append(("causal encoder comparison", os.path.join(posthoc, "causal_encoder_compare.json"),
              py("compare_causal_encoders.py")))
    for m in ["f_graph_s0"] + SEED0:
        s.append((f"domain shift {m}", os.path.join(posthoc, f"domain_shift_{m}.json"), py("domain_shift.py", "--model", m)))
    for name, script in (("level_weights_f_graph_s0", "posthoc_level_weights.py"), ("packet_stats", "posthoc_packet_stats.py"),
                         ("anchor_events", "count_anchor_events.py"), ("prefix_invariance", "check_prefix_invariance.py"),
                         ("shrink_baseline", "shrink_baseline.py")):
        s.append((name, os.path.join(posthoc, name + ".json"), py(script)))
    s.append(("R-peak check", os.path.join(REPO, "reports", "cost", "check_rpeaks.json"), py("check_rpeaks.py", "--n", 100)))
    s.append(("acquisition settings", os.path.join(REPO, "reports", "acquisition_val_report.json"),
              py("acquisition_eval.py", "--split", "val_report", "--graph", "f_graph_s0",
                 "--others", "f_xres_ecgppg_s0,f_xres_ppg_s0")))
    return s


def stage_pilots():
    """Pilots P1 to P4, run before the protocol was frozen (validation subjects only); results in the supplement."""
    s, arch = [], os.path.join(REPO, "reports", "arch_runs")
    p1 = ["--train_subjects", 300, "--val_subjects", 60, "--steps", 1500, "--eval_every", 300, "--pretrain_steps", 300]
    p2 = ["--train_subjects", 300, "--steps", 3000, "--eval_every", 500]
    cs = ["--cal_select", "--keep_target", 0.5, "--pretrain_steps", 300]
    train = {"p1_base": p1, "p1_lr3e-4": p1 + ["--lr", "3e-4"], "p1_layers2": p1 + ["--layers", 2],
             "p1_beta0.1": p1 + ["--beta_l0", 0.1], "p1_beta0.3": p1 + ["--beta_l0", 0.3], "p1_lam2": p1 + ["--lam_pair", 2],
             "p1_lam0.5": p1 + ["--lam_pair", 0.5], "p1_dim96": p1 + ["--dim", 96],
             "p1b_keep0.5": p1 + ["--keep_target", 0.5], "p1b_keep0.75": p1 + ["--keep_target", 0.75],
             "p1b_nogate": p1 + ["--no_gate"], "p1b_random0.5": p1 + ["--random_keep", 0.5]}
    evald = {"p2_graph": p2 + ["--keep_target", 0.5, "--pretrain_steps", 300],
             "p2_graph_notime": p2 + ["--keep_target", 0.5, "--pretrain_steps", 300, "--no_time_gate"],
             "p2_graph_gatedist": p2 + ["--keep_target", 0.5, "--pretrain_steps", 300, "--gate_dist"],
             "p2_graph_fsq": p2 + ["--keep_target", 0.5, "--pretrain_steps", 300, "--fsq"],
             "p2_resnet": p2 + ["--keep_target", 0.5, "--encoder", "resnet"],
             "p3_graph_calsel": p2 + cs, "p3_xres_ppg": p2 + ["--encoder", "xresnet50", "--ppg_only"],
             "p3_xres_ecgppg": p2 + ["--encoder", "xresnet50"], "p3_papagei": p2 + ["--encoder", "papagei", "--lr", "3e-4"],
             "p3_graph_calsel_fsq": p2 + ["--cal_select", "--fsq", "--keep_target", 0.5, "--pretrain_steps", 300],
             "p4_strip_node": p2 + cs + ["--strip", "node"], "p4_strip_level": p2 + cs + ["--strip", "level"],
             "p4_graph_dim96": p2 + cs + ["--dim", 96]}
    for name, flags in list(train.items()) + list(evald.items()):
        s.append((f"pilot train {name}", os.path.join(arch, name + ".json"), py("train.py", "--name", name, *flags)))
    s.append(("pilot P1 re-evaluation", os.path.join(arch, "p1_reeval_laststep.json"), py("pilot_p1_reeval.py")))
    s.append(("pilot train p2_trees", os.path.join(arch, "p2_trees.json"),
              py("baseline_trees.py", "--name", "p2_trees", "--train_subjects", 300)))
    for name in list(evald) + ["p2_trees"]:
        s.append((f"pilot eval {name}", prot(f"{name}_val_select"),
                  py("protocol_eval.py", "--trees" if name == "p2_trees" else "--model", name, "--split", "val_select")))
    return s


DEVICE_MODELS = ["f_graph_s0", "f_abl_ppgonly"] + SEED0


def stage_device():
    """Run on the Raspberry Pi 4 (one core and four cores), with BENCH_DATA pointing to the copied model files."""
    s = []
    for t in (1, 4):
        for m in DEVICE_MODELS:
            s.append((f"cost {m} t{t}", os.path.join(REPO, "reports", "cost", f"cost_{m}_t{t}.json"),
                      py("cost_eval.py", "--model", m, "--threads", t)))
    s.append(("input preparation timing", os.path.join(REPO, "reports", "cost", "prep_papagei.json"), py("prep_bench.py")))
    for m in DEVICE_MODELS:
        s.append((f"feeds {m}", None, py("export_feeds.py", "--model", m)))
        for t in (1, 4):
            s.append((f"onnx runtime {m} t{t}", None, py("hw_bench.py", "--model", m, "--threads", t)))
        if m in ("f_graph_s0", "f_abl_ppgonly"):   # one-core run with packet building (standalone R-peak detector)
            hw = os.path.join(os.environ.get("BENCH_DATA", os.path.join(REPO, "code")), "out", "hw", f"hw_{m}_t1")
            s.append((f"packet timing {m}", None, ["copy", hw + ".json", hw + "_ecgrpeaks.json"]))
    return s


def stage_fpga_python():
    s, fp = [], os.path.join(REPO, "reports", "fpga")
    runs = [(m, v) for m in seeds("f_graph") + seeds("f_xres_ppg") for v in ("fp32", "fix16", "fix8")]
    runs += [("f_graph_s0", "fix24")]
    for m, v in runs:
        for sp in ("val_report", "calfree"):
            s.append((f"fixed point {m} {v} {sp}", os.path.join(fp, f"fixedpoint_{m}_{v}_{sp}.json"),
                      py("fpga_fixedpoint_eval.py", "--model", m, "--version", v, "--split", sp)))
    s.append(("fixed point f_graph_s0 bf16 val_report", os.path.join(fp, "fixedpoint_f_graph_s0_bf16_val_report.json"),
              py("fpga_fixedpoint_eval.py", "--model", "f_graph_s0", "--version", "bf16", "--split", "val_report")))
    s.append(("fixed point summary", os.path.join(fp, "fixedpoint_summary.json"), py("fpga_fixedpoint_summary.py")))
    for m in ("f_graph_s0", "f_xres_ppg_s0"):
        s.append((f"profile {m}", os.path.join(fp, f"profile_{m}.json"), py("fpga_profile.py", "--model", m)))
        s.append((f"export {m}", os.path.join(fp, "export", m, "manifest.json"), py("fpga_export.py", "--model", m)))
    return s


def stage_fpga_hls():
    """AMD Vitis/Vivado 2025.2 (AMD_TOOLS), a build folder without spaces (HLS_BUILD) and, for the last step, a ZedBoard."""
    s = []
    for m in ("f_graph_s0", "f_xres_ppg_s0"):
        s.append((f"hls data {m}", None, py("gen_hls_data.py", "--model", m, cwd_script=HLS)))
        s.append((f"csim {m}", os.path.join(REPO, "reports", "fpga", f"csim_{m}.json"),
                  py("run_csim.py", "--model", m, "--final", cwd_script=HLS)))
    builds = [("f_graph_s0", "xc7z020clg484-1", "ddr"), ("f_graph_s0", "xck26-sfvc784-2LV-c", "onchip"),
              ("f_graph_s0", "xczu7ev-ffvc1156-2-e", "onchip"), ("f_xres_ppg_s0", "xczu7ev-ffvc1156-2-e", "onchip")]
    for m, part, w in builds:
        s.append((f"synth {m} {part}", None, py("run_synth.py", "--model", m, "--part", part, "--weights", w, cwd_script=HLS)))
        s.append((f"impl {m} {part}", None, py("run_impl.py", "--model", m, "--part", part, "--weights", w, cwd_script=HLS)))
    s.append(("fit attempts XResNet1d50-P", None,
              py("run_fit_attempts.py", "--model", "f_xres_ppg_s0", "--target", "xc7z020clg484-1:ddr",
                 "--target", "xck26-sfvc784-2LV-c:onchip", cwd_script=HLS)))
    zed = os.path.join(HLS, "zedboard")
    s.append(("zedboard reference", None, py("run_csim_dump.py", "--model", "f_graph_s0", cwd_script=zed)))
    s.append(("zedboard system", None, py("run_zed_build.py", "--model", "f_graph_s0", "--intc", "axi_ic", cwd_script=zed)))
    build = os.environ.get("HLS_BUILD", r"D:\hls_build")
    s.append(("zedboard program data", None,
              py("gen_board_data.py", "--model", "f_graph_s0", "--out", os.path.join(build, "zed_board_data"), cwd_script=zed)))
    vitis = os.path.join(os.environ.get("AMD_TOOLS", r"D:\AMDDesignTools\2025.2"), "Vitis", "bin", "vitis.bat")
    s.append(("zedboard program", None, [vitis, "-s", os.path.join(zed, "build_app.py"),
                                         os.path.join(build, "zed_f_graph_s0_axi_ic", "system.xsa"),
                                         os.path.join(build, "zed_app_ws"), os.path.join(build, "zed_board_data")]))
    s.append(("zedboard run", None, py("run_board.py", "--model", "f_graph_s0", "--run", 1, cwd_script=zed)))
    return s


def stage_tables():
    out = os.path.join(REPO, "reports", "latex")
    photo = os.path.join(REPO, "reports", "figures", "photo", "pi4.png")   # board photo of Fig. 1(a)
    tables = ["pilots", "estimators", "gain", "gate", "vgate", "encoders", "method", "ecg", "drift", "ablations", "robustness",
              "realcuff", "cuff5", "stale", "conformal", "change", "dt", "activity", "context", "hardware", "exploratory",
              "review"]
    s = [("board photo", photo, ["copy", os.path.join(REPO, "metadata", "pi4.png"), photo]),
         ("supplement tables", None, py("make_supplement_tables.py", out, *tables)),
         ("fpga tables", None, py("supp_fpga_tables.py", os.path.join(out, "tab_fpga.tex")))]
    for script in ("fig_chain_data.py", "fig_method_data.py", "fig_arch.py", "fig_chain.py", "fig_robust.py",
                   "fig_device.py", "fig_s1_artifacts.py", "fig_fpga.py"):
        s.append((script, None, py(script)))
    return s


STAGES = {"prepare": stage_prepare, "pilots": stage_pilots, "train": stage_train, "evaluate": stage_evaluate, "compare": stage_compare,
          "posthoc": stage_posthoc, "device": stage_device, "fpga_python": stage_fpga_python,
          "fpga_hls": stage_fpga_hls, "tables": stage_tables}
DEFAULT = "prepare,pilots,train,evaluate,compare,posthoc,fpga_python,tables"


def note(msg):
    os.makedirs(LOGS, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(LOGS, "run_all.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(name, cmd):
    if cmd[0] == "copy":
        os.makedirs(os.path.dirname(cmd[2]), exist_ok=True)
        shutil.copyfile(cmd[1], cmd[2])
        return 0
    if cmd[0] == "posthoc_robustness":   # keep the pre-specified file; store the post hoc run under its own name
        sp = cmd[1]
        pre, keep = prot(f"robustness_{sp}"), prot(f"robustness_{sp}") + ".prespecified"
        os.replace(pre, keep)
        try:
            code = run(name, py("robustness_eval.py", "--split", sp, "--graph", "f_abl_ppgonly",
                                "--others", ",".join(["f_graph_s0"] + SEED0)))
            if code == 0:
                os.replace(pre, prot(f"robustness_{sp}_posthoc_ppgonly"))
        finally:
            os.replace(keep, pre)
        return code
    log = os.path.join(LOGS, name.replace(" ", "_").replace("/", "_") + ".log")
    with open(log, "a", encoding="utf-8") as fh:
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO).returncode


NEEDS_MIMIC = ("domain shift", "level_weights", "packet_stats", "anchor_events", "shrink_baseline")   # MIMIC-III inside


QUICK = False


def quick_mode():
    """Short training on the 36 VitalDB subjects of metadata/quick_subjects.txt (code check and first results, not the
    study numbers)."""
    global COMMON, MAIN, ABLATIONS, BASELINES, QUICK
    QUICK = True

    def short(flags):
        return ["50" if i and flags[i - 1] == "--pretrain_steps" and x == "1000" else x for i, x in enumerate(flags)]
    COMMON = ["--steps", "300", "--eval_every", "100"]
    MAIN = short(MAIN)
    ABLATIONS = {k: short(v) for k, v in ABLATIONS.items()}
    BASELINES = {k: short(v) for k, v in BASELINES.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=DEFAULT)
    ap.add_argument("--dry-run", action="store_true", help="print the steps without running them")
    ap.add_argument("--quick", action="store_true", help="short runs on 36 VitalDB subjects and Auricle; MIMIC-III, tables and figures skipped")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed step and list the failures")
    a = ap.parse_args()
    flag = os.path.join(REPO, "reports", "QUICK_RUN")
    if a.quick:
        quick_mode()
    elif os.path.exists(flag) and not a.dry_run:
        sys.exit("reports/ holds a quick run: delete reports/ and <BP_DATA>/pulsedb_v2/packets and runs before the full run")
    if not a.dry_run:
        for sub in ("arch_runs", "protocol", "protocol_causal", "posthoc", "cost", "fpga", "latex", "figures"):
            os.makedirs(os.path.join(REPO, "reports", sub), exist_ok=True)
        for f in os.listdir(os.path.join(REPO, "protocol", "fpga")):   # the FPGA scripts read their plans from reports/fpga
            shutil.copyfile(os.path.join(REPO, "protocol", "fpga", f), os.path.join(REPO, "reports", "fpga", f))
    if a.quick and a.stages == DEFAULT:   # tables and figures need the full study (MIMIC-III, board runs)
        a.stages = DEFAULT.replace(",tables", "").replace(",pilots", "")
    if a.quick and not a.dry_run:
        open(flag, "w").close()
    failed = []
    for stage in a.stages.split(","):
        for name, marker, cmd in STAGES[stage]():
            if a.quick and ("mimic" in (name + " ".join(map(str, cmd))).lower() or name.startswith(NEEDS_MIMIC)):
                continue
            if marker and os.path.exists(marker):
                continue
            if a.dry_run:
                print(f"[{stage}] {name}: {' '.join(map(str, cmd))}")
                continue
            note(f"START {stage}: {name}")
            code = run(name, cmd)
            if code != 0:
                note(f"FAIL {stage}: {name} (exit {code}); see {LOGS}")
                if not a.keep_going:
                    sys.exit(code)
                failed.append(name)
                continue
            if marker and marker.endswith((".done", ".converted", ".quick")):
                open(marker, "w").close()
            note(f"DONE {stage}: {name}")
    if not a.dry_run:
        note(f"FAILED STEPS: {', '.join(failed)}" if failed else "ALL REQUESTED STAGES COMPLETE")
        sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
