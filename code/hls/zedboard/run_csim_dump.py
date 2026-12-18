"""C simulation that records the raw outputs of every kernel call, as the reference of the hardware check
(reports/fpga/ANALYSIS_PLAN_csim_amendment1.md). Same kernel source and configuration as the xc7z020 build with
weights in DDR; test bench code/hls/common/tb_dump.cpp. Writes reports/fpga/zed/<model>_csim_reference.txt
(refused if it exists) and appends a line to reports/fpga/zed_runs.log.
Usage: python -I code/hls/zedboard/run_csim_dump.py --model f_graph_s0
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HLS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(HLS))
REPORTS = os.path.join(ROOT, "reports", "fpga")
VITIS_RUN = os.path.join(os.environ.get("AMD_TOOLS", r"D:\AMDDesignTools\2025.2"), "Vitis", "bin", "vitis-run.bat")
BUILD = os.environ.get("HLS_BUILD", r"D:\hls_build")
KERNELS = {"f_graph_s0": ("beatgraph", "beatgraph/beatgraph.cpp")}
PART = "xc7z020clg484-1"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(KERNELS))
    a = ap.parse_args()
    top, src = KERNELS[a.model]
    dst = os.path.join(REPORTS, "zed", f"{a.model}_csim_reference.txt")
    if os.path.exists(dst):
        sys.exit(f"exists, refused: {dst}")
    gen = os.path.join(HLS, "gen", a.model)
    bdir = os.path.join(BUILD, f"dump_{a.model}_ddr")
    os.makedirs(bdir, exist_ok=True)
    n_vec = len(glob.glob(os.path.join(gen, "vec_*.bin")))
    out_txt = os.path.join(bdir, "csim_reference.txt")
    if os.path.exists(out_txt):
        os.remove(out_txt)
    fwd = lambda p: p.replace(os.sep, "/")
    with open(os.path.join(bdir, "kernel_top.cpp"), "w") as f:
        f.write(f'#include "{fwd(os.path.join(gen, "params.h"))}"\n#include "{fwd(os.path.join(HLS, src))}"\n')
    with open(os.path.join(bdir, "tb_top.cpp"), "w") as f:
        f.write(f'#include "{fwd(os.path.join(gen, "params.h"))}"\n'
                f"#define KERNEL {top}\n#define N_VEC {n_vec}\n"
                f"#define VEC_DIR {json.dumps(fwd(gen))}\n#define OUT_TXT {json.dumps(fwd(out_txt))}\n"
                f'#include "{fwd(os.path.join(HLS, "common", "tb_dump.cpp"))}"\n')
    with open(os.path.join(bdir, "hls_config.cfg"), "w") as f:
        f.write(f"part={PART}\n[hls]\nflow_target=vivado\nsyn.file=kernel_top.cpp\nsyn.top={top}\n"
                "tb.file=tb_top.cpp\nclock=10\ncsim.O=true\n")
    t0 = time.time()
    log = os.path.join(bdir, "csim.log")
    with open(log, "w") as lf:
        r = subprocess.run(["cmd", "/c", VITIS_RUN, "--mode", "hls", "--csim", "--config", "hls_config.cfg",
                            "--work_dir", "work"], cwd=bdir, stdout=lf, stderr=subprocess.STDOUT)
    text = open(log, errors="replace").read()
    done = next((l for l in text.splitlines() if l.startswith("DUMP_DONE")), None)
    hashes = {p: sha256(os.path.join(HLS, p)) for p in (src, "common/fxp.h", "common/layers.h", "common/heads.h",
                                                       "common/tb_dump.cpp", f"gen/{a.model}/params.h")}
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model, "stage": "csim reference dump",
           "part": PART, "weights": "ddr", "exit": r.returncode, "minutes": round((time.time() - t0) / 60, 1),
           "summary": done, "sha256": hashes}
    if r.returncode == 0 and done and os.path.exists(out_txt):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(out_txt, dst)
        rec["reference_sha256"] = sha256(dst)
    with open(os.path.join(REPORTS, "zed_runs.log"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))
    if "reference_sha256" not in rec:
        sys.exit(f"C simulation failed; see {log}")


if __name__ == "__main__":
    main()
