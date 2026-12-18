"""Runs the C simulation of one model's HLS kernel against its exported test vectors.

Writes BUILD/<model>/ (configuration, wrapper sources, csim.log, csim.json); BUILD has no spaces in its path,
which the HLS tools require. Every run, development runs
included, is appended to reports/fpga/csim_runs.log with the source hashes and the summary line. With --final the
summary is also written to reports/fpga/csim_<model>.json (refused if that file exists).
Acceptance rule: reports/fpga/ANALYSIS_PLAN_csim.md.
Usage: python -I code/hls/run_csim.py --model f_graph_s0 [--final] [--part xck26-sfvc784-2LV-c]
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REPORTS = os.path.join(ROOT, "reports", "fpga")
VITIS_RUN = os.path.join(os.environ.get("AMD_TOOLS", r"D:\AMDDesignTools\2025.2"), "Vitis", "bin", "vitis-run.bat")
BUILD = os.environ.get("HLS_BUILD", r"D:\hls_build")
KERNELS = {"f_graph_s0": ("beatgraph", "beatgraph/beatgraph.cpp"), "f_xres_ppg_s0": ("xresnet", "xresnet/xresnet.cpp")}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(KERNELS))
    ap.add_argument("--part", default="xck26-sfvc784-2LV-c")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--weights", choices=["onchip", "ddr"], default="onchip")
    a = ap.parse_args()
    out_json = os.path.join(REPORTS, f"csim_{a.model}.json")
    if a.final and os.path.exists(out_json):
        sys.exit(f"exists, refused: {out_json}")
    top, src = KERNELS[a.model]
    gen = os.path.join(HERE, "gen", a.model)
    bdir = os.path.join(BUILD, a.model)
    if " " in bdir:
        sys.exit("the build folder must not contain spaces")
    os.makedirs(bdir, exist_ok=True)
    n_vec = len(glob.glob(os.path.join(gen, "vec_*.bin")))
    tmp_json = os.path.join(bdir, "csim.json")
    if os.path.exists(tmp_json):
        os.remove(tmp_json)
    with open(os.path.join(bdir, "kernel_top.cpp"), "w") as f:
        f.write(("#define WEIGHTS_ON_CHIP\n" if a.weights == "onchip" else "") +
                f'#include "{os.path.join(gen, "params.h").replace(os.sep, "/")}"\n'
                f'#include "{os.path.join(HERE, src).replace(os.sep, "/")}"\n')
    with open(os.path.join(bdir, "tb_top.cpp"), "w") as f:
        f.write(f'#include "{os.path.join(gen, "params.h").replace(os.sep, "/")}"\n'
                f"#define KERNEL {top}\n#define N_VEC {n_vec}\n"
                f"#define VEC_DIR {json.dumps(gen.replace(os.sep, '/'))}\n"
                f"#define OUT_JSON {json.dumps(tmp_json.replace(os.sep, '/'))}\n"
                f'#include "{os.path.join(HERE, "common", "tb_reading.cpp").replace(os.sep, "/")}"\n')
    with open(os.path.join(bdir, "hls_config.cfg"), "w") as f:
        f.write(f"part={a.part}\n[hls]\nflow_target=vivado\nsyn.file=kernel_top.cpp\nsyn.top={top}\n"
                "tb.file=tb_top.cpp\nclock=10\ncsim.O=true\n")
    log = os.path.join(bdir, "csim.log")
    with open(log, "w") as lf:
        r = subprocess.run(["cmd", "/c", VITIS_RUN, "--mode", "hls", "--csim", "--config", "hls_config.cfg",
                            "--work_dir", "work"], cwd=bdir, stdout=lf, stderr=subprocess.STDOUT)
    text = open(log, errors="replace").read()
    print("\n".join(l for l in text.splitlines() if l.startswith(("reading", "SUMMARY", "ERROR", "INFO: [SIM"))))
    hashes = {p: sha256(os.path.join(HERE, p)) for p in (src, "common/fxp.h", "common/layers.h",
                                                        "common/tb_reading.cpp", f"gen/{a.model}/params.h")}
    summary = next((l for l in text.splitlines() if l.startswith("SUMMARY")), f"NO SUMMARY (exit {r.returncode})")
    with open(os.path.join(REPORTS, "csim_runs.log"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model, "final": a.final, "weights": a.weights,
                            "summary": summary, "sha256": hashes}) + "\n")
    if r.returncode != 0 or not os.path.exists(tmp_json):
        sys.exit(f"C simulation failed (exit {r.returncode}); see {log}")
    res = json.load(open(tmp_json))
    res["sha256"] = hashes
    res["part"] = a.part
    res["weights"] = a.weights
    json.dump(res, open(tmp_json, "w"), indent=1)
    if a.final:
        with open(out_json + ".part", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(out_json + ".part", out_json)
        print("written", out_json)


if __name__ == "__main__":
    main()
