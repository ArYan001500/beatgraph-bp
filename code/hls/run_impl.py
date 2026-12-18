"""Vivado implementation (place and route, out of context) of a kernel synthesized by run_synth.py.

Runs in BUILD/syn_<model>_<part>_<weights>/ and copies the post-implementation report to
reports/fpga/impl/<model>_<part>_<weights>.rpt; appends the parsed resources and timing to
reports/fpga/impl_runs.log. With --parse-only, an existing implementation is only parsed and logged.
Usage: python -I code/hls/run_impl.py --model f_graph_s0 --part xc7z020clg484-1 --weights ddr
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REPORTS = os.path.join(ROOT, "reports", "fpga")
VITIS_RUN = os.path.join(os.environ.get("AMD_TOOLS", r"D:\AMDDesignTools\2025.2"), "Vitis", "bin", "vitis-run.bat")
BUILD = os.environ.get("HLS_BUILD", r"D:\hls_build")
TOPS = {"f_graph_s0": "beatgraph", "f_xres_ppg_s0": "xresnet"}


def parse(rpt):
    txt = open(rpt, errors="replace").read()
    res = {k: int(v) for k, v in re.findall(r"^(SLICE|LUT|FF|DSP|BRAM|URAM|LATCH|SRL|CLB):\s+(\d+)", txt, re.M)}
    for key, pat in (("cp_required_ns", r"CP required:\s+([\d.]+)"),
                     ("cp_post_synthesis_ns", r"CP achieved post-synthesis:\s+([\d.]+)"),
                     ("cp_post_implementation_ns", r"CP achieved post-implementation:\s+([\d.]+)")):
        m = re.search(pat, txt)
        if m:
            res[key] = float(m.group(1))
    res["timing_met"] = "Timing met" in txt
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(TOPS))
    ap.add_argument("--part", required=True)
    ap.add_argument("--weights", choices=["onchip", "ddr"], required=True)
    ap.add_argument("--parse-only", action="store_true")
    a = ap.parse_args()
    tag = f"{a.model}_{a.part}_{a.weights}"
    bdir = os.path.join(BUILD, f"syn_{tag}")
    if not os.path.exists(os.path.join(bdir, "synth_summary.json")):
        sys.exit("run run_synth.py first")
    t0 = time.time()
    if not a.parse_only:
        with open(os.path.join(bdir, "impl.log"), "w") as lf:
            r = subprocess.run(["cmd", "/c", VITIS_RUN, "--mode", "hls", "--impl", "--config", "hls_config.cfg",
                                "--work_dir", "w"], cwd=bdir, stdout=lf, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            sys.exit(f"implementation failed; see {bdir}\\impl.log")
    rpt = os.path.join(bdir, "w", "hls", "impl", "report", "verilog", f"{TOPS[a.model]}_export.rpt")
    res = parse(rpt)
    os.makedirs(os.path.join(REPORTS, "impl"), exist_ok=True)
    shutil.copyfile(rpt, os.path.join(REPORTS, "impl", f"{tag}.rpt"))
    syn = json.load(open(os.path.join(bdir, "synth_summary.json")))
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model, "part": a.part, "weights": a.weights,
           "minutes": round((time.time() - t0) / 60, 1), "post_implementation": res, "source_sha256": syn["sha256"]}
    with open(os.path.join(REPORTS, "impl_runs.log"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ("model", "part", "weights", "post_implementation")}))


if __name__ == "__main__":
    main()
