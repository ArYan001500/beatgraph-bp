"""HLS synthesis (C to RTL) of one model's kernel for one part and one weight placement.

Writes BUILD/syn_<model>_<part>_<weights>/ (wrapper, configuration, logs, the HLS reports) and appends the
top-level estimate (BRAM_18K, DSP, FF, LUT, URAM, estimated clock period) to reports/fpga/synth_runs.log.
These are synthesis estimates; the resources reported in the paper come from Vivado implementation (step 7).
Usage: python -I code/hls/run_synth.py --model f_graph_s0 --part xck26-sfvc784-2LV-c --weights onchip
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REPORTS = os.path.join(ROOT, "reports", "fpga")
VPP = os.path.join(os.environ.get("AMD_TOOLS", r"D:\AMDDesignTools\2025.2"), "Vitis", "bin", "v++.bat")
BUILD = os.environ.get("HLS_BUILD", r"D:\hls_build")
KERNELS = {"f_graph_s0": ("beatgraph", "beatgraph/beatgraph.cpp"), "f_xres_ppg_s0": ("xresnet", "xresnet/xresnet.cpp")}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def totals(rpt):
    """Top-level row of csynth.rpt: BRAM_18K, DSP, FF, LUT, URAM and the available amounts."""
    txt = open(rpt, errors="replace").read()
    sec = txt[txt.index("== Utilization Estimates"):]
    def row(name):
        m = re.search(r"\|" + name + r"\s*\|([^\n]+)", sec)
        return [c.strip() for c in m.group(1).split("|")[:5]]
    keys = ["BRAM_18K", "DSP", "FF", "LUT", "URAM"]
    return dict(zip(keys, row("Total"))), dict(zip(keys, row("Available")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(KERNELS))
    ap.add_argument("--part", required=True)
    ap.add_argument("--weights", choices=["onchip", "ddr"], required=True)
    ap.add_argument("--clock", default="10")
    a = ap.parse_args()
    top, src = KERNELS[a.model]
    gen = os.path.join(HERE, "gen", a.model)
    bdir = os.path.join(BUILD, f"syn_{a.model}_{a.part}_{a.weights}")
    if " " in bdir:
        sys.exit("the build folder must not contain spaces")
    os.makedirs(bdir, exist_ok=True)
    with open(os.path.join(bdir, "kernel_top.cpp"), "w") as f:
        uram = a.part.startswith(("xczu", "xck"))     # parts with UltraRAM hold the large activation buffers there
        f.write(("#define WEIGHTS_ON_CHIP\n" if a.weights == "onchip" else "") +
                ("#define ACT_URAM\n" if uram else "") +
                f'#include "{os.path.join(gen, "params.h").replace(os.sep, "/")}"\n'
                f'#include "{os.path.join(HERE, src).replace(os.sep, "/")}"\n')
    with open(os.path.join(bdir, "hls_config.cfg"), "w") as f:
        f.write(f"part={a.part}\n[hls]\nflow_target=vivado\nsyn.file=kernel_top.cpp\nsyn.top={top}\n"
                f"clock={a.clock}\npackage.output.format=ip_catalog\n"
                "syn.compile.pipeline_loops=0\n")   # only the loops marked PIPELINE in the source are pipelined
    t0 = time.time()
    with open(os.path.join(bdir, "synth.log"), "w") as lf:
        r = subprocess.run(["cmd", "/c", VPP, "-c", "--mode", "hls", "--config", "hls_config.cfg", "--work_dir", "w"],
                           cwd=bdir, stdout=lf, stderr=subprocess.STDOUT)
    rpt = os.path.join(bdir, "w", "hls", "syn", "report", f"{top}_csynth.rpt")
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model, "part": a.part, "weights": a.weights,
           "clock_ns": a.clock, "exit": r.returncode, "minutes": round((time.time() - t0) / 60, 1),
           "sha256": {p: sha256(os.path.join(HERE, p)) for p in (src, "common/fxp.h", "common/layers.h",
                                                                 "common/heads.h", f"gen/{a.model}/params.h")}}
    if os.path.exists(rpt):
        rec["estimate"], rec["available"] = totals(rpt)
        m = re.search(r"\|\s*ap_clk\s*\|\s*([\d.]+)\s*ns\s*\|\s*([\d.]+)\s*ns", open(rpt, errors="replace").read())
        if m:
            rec["target_ns"], rec["estimated_ns"] = m.group(1), m.group(2)
    with open(os.path.join(REPORTS, "synth_runs.log"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    json.dump(rec, open(os.path.join(bdir, "synth_summary.json"), "w"), indent=1)
    print(json.dumps({k: rec.get(k) for k in ("model", "part", "weights", "exit", "minutes", "estimate",
                                              "available", "estimated_ns")}))


if __name__ == "__main__":
    main()
