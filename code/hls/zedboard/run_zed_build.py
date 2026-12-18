"""Build the ZedBoard system (processing system + HLS kernel) and its bitstream with Vivado in batch mode.

The kernel IP is the one exported by the post-implementation build of run_impl.py for xc7z020clg484-1 with weights in
DDR, so the hardware runs the same RTL as the reported implementation. Output: BUILD/zed_<model>_<intc>/ (Vivado project,
system.xsa with the bitstream); reports are copied to reports/fpga/zed/ and a summary line is appended to
reports/fpga/zed_runs.log. An existing build is never overwritten.
Usage: python -I code/hls/zedboard/run_zed_build.py --model f_graph_s0 --intc axi_ic
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
REPORTS = os.path.join(ROOT, "reports", "fpga")
VIVADO = os.path.join(os.environ.get("AMD_TOOLS", r"D:\AMDDesignTools\2025.2"), "Vivado", "bin", "vivado.bat")
BUILD = os.environ.get("HLS_BUILD", r"D:\hls_build")
TOPS = {"f_graph_s0": "beatgraph"}
PART = "xc7z020clg484-1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_util(txt):
    res = {}
    for name, key in (("Slice LUTs", "LUT"), ("Slice Registers", "FF"), ("Block RAM Tile", "BRAM36"),
                      ("DSPs", "DSP")):
        m = re.search(r"^\|\s*" + re.escape(name) + r"\*?\s*\|\s*([\d.]+)\s*\|.*?\|\s*([\d.]+)\s*\|\s*([\d.<]+)\s*\|",
                      txt, re.M)
        if m:
            res[key] = float(m.group(1))
            res[key + "_pct"] = m.group(3)
    return res


def parse_hier(txt, inst):
    for line in txt.splitlines():
        cols = [c.strip() for c in line.split("|")]
        if len(cols) > 8 and cols[1] == inst:
            return {"line": line.strip()}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(TOPS))
    ap.add_argument("--intc", required=True, choices=["smc", "axi_ic"])
    a = ap.parse_args()
    top = TOPS[a.model]
    syn = os.path.join(BUILD, f"syn_{a.model}_{PART}_ddr")
    ipzip = os.path.join(syn, "w", "hls", "impl", "ip", f"xilinx_com_hls_{top}_1_0.zip")
    if not os.path.exists(ipzip):
        sys.exit("run run_synth.py and run_impl.py for the DDR build first")
    out = os.path.join(BUILD, f"zed_{a.model}_{a.intc}")
    if os.path.exists(os.path.join(out, "system.xsa")) or os.path.exists(os.path.join(out, "proj")):
        sys.exit(f"{out} already holds a build; it is not overwritten")
    ip_repo = os.path.join(out, "ip_repo")
    if os.path.exists(ip_repo):
        shutil.rmtree(ip_repo)
    os.makedirs(ip_repo)
    with zipfile.ZipFile(ipzip) as z:
        z.extractall(ip_repo)
    tcl = os.path.join(HERE, "build_zed.tcl")
    jobs = max(1, (os.cpu_count() or 2) // 2)
    syn_summary = json.load(open(os.path.join(syn, "synth_summary.json")))
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model, "part": PART, "weights": "ddr",
           "ip_zip_sha256": sha256(ipzip), "build_tcl_sha256": sha256(tcl), "source_sha256": syn_summary["sha256"],
           "jobs": jobs, "intc": a.intc}
    t0 = time.time()
    log = os.path.join(out, "vivado_build.log")
    with open(log, "w") as lf:
        r = subprocess.run(["cmd", "/c", VIVADO, "-mode", "batch", "-nojournal", "-log", os.path.join(out, "vivado.log"),
                            "-source", tcl, "-tclargs", ip_repo.replace("\\", "/"), out.replace("\\", "/"), str(jobs),
                            top, a.intc], cwd=out, stdout=lf, stderr=subprocess.STDOUT)
    rec["minutes"] = round((time.time() - t0) / 60, 1)
    rec["exit"] = r.returncode
    txt = open(log, errors="replace").read()
    rec["build_done"] = "BUILD_DONE" in txt
    rec["addresses"] = re.findall(r"^ADDR (.*)$", txt, re.M)
    rdir = os.path.join(out, "reports")
    if rec["build_done"]:
        dst = os.path.join(REPORTS, "zed")
        os.makedirs(dst, exist_ok=True)
        for name in ("utilization.rpt", "utilization_hier.rpt", "timing_summary.rpt", "clocks.rpt"):
            target = os.path.join(dst, f"{a.model}_{a.intc}_{name}")
            if os.path.exists(target):
                sys.exit(f"{target} exists; it is not overwritten")
            shutil.copyfile(os.path.join(rdir, name), target)
        rec["utilization_total"] = parse_util(open(os.path.join(rdir, "utilization.rpt")).read())
        rec["utilization_kernel"] = parse_hier(open(os.path.join(rdir, "utilization_hier.rpt")).read(), "kernel")
        tim = open(os.path.join(rdir, "timing_summary.rpt")).read()
        m = re.search(r"WNS\(ns\)\s+TNS\(ns\).*?\n\s*-+.*?\n\s*([-\d.]+)\s+([-\d.]+)", tim, re.S)
        if m:
            rec["wns_ns"] = float(m.group(1))
            rec["tns_ns"] = float(m.group(2))
        rec["timing_met"] = "All user specified timing constraints are met" in tim
        rec["xsa_sha256"] = sha256(os.path.join(out, "system.xsa"))
    with open(os.path.join(REPORTS, "zed_runs.log"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))
    if not rec["build_done"]:
        sys.exit(f"build failed; see {log}")


if __name__ == "__main__":
    main()
