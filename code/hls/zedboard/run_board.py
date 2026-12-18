"""Runs the hardware check on a ZedBoard connected over JTAG (boot-mode jumpers set to JTAG) and applies the rule
of reports/fpga/ANALYSIS_PLAN_csim_amendment1.md. Writes reports/fpga/zed/<model>_hw_<run>.bin (the raw result
records) and reports/fpga/zed/<model>_hw_<run>.json (refused if either exists) and appends a line to
reports/fpga/zed_runs.log.
Usage: python -I code/hls/zedboard/run_board.py --model f_graph_s0 --run 1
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
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
REPORTS = os.path.join(ROOT, "reports", "fpga")
TOOLS = os.path.join(os.environ.get("AMD_TOOLS", r"D:\AMDDesignTools\2025.2"))
XSDB = os.path.join(TOOLS, "Vitis", "bin", "xsdb.bat")
NM = os.path.join(TOOLS, "Vitis", "gnu", "aarch32", "nt", "gcc-arm-none-eabi", "bin", "arm-none-eabi-nm.exe")
BUILD = os.environ.get("HLS_BUILD", r"D:\hls_build")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["f_graph_s0"])
    ap.add_argument("--run", required=True, type=int)
    a = ap.parse_args()
    bit = os.path.join(BUILD, f"zed_{a.model}_axi_ic", "proj", "zed.runs", "impl_1", "system_wrapper.bit")
    init = os.path.join(BUILD, "zed_app_ws", "zed_platform", "export", "zed_platform", "hw", "sdt", "ps7_init.tcl")
    elf = os.path.join(BUILD, "zed_app_ws", "bp_host", "build", "bp_host.elf")
    for p in (bit, init, elf):
        if not os.path.exists(p):
            sys.exit(f"missing: {p}")
    dst = os.path.join(REPORTS, "zed")
    out_bin = os.path.join(dst, f"{a.model}_hw_{a.run}.bin")
    out_json = os.path.join(dst, f"{a.model}_hw_{a.run}.json")
    for p in (out_bin, out_json):
        if os.path.exists(p):
            sys.exit(f"exists, refused: {p}")
    syms = {}
    for line in subprocess.run([NM, elf], capture_output=True, text=True, check=True).stdout.splitlines():
        m = re.match(r"([0-9a-f]+) [BbDd] (res_buf|res_len|res_done)$", line)
        if m:
            syms[m.group(2)] = "0x" + m.group(1)
    if len(syms) != 3:
        sys.exit(f"result symbols not found in {elf}: {syms}")
    tmp_bin = out_bin + ".part"
    fwd = lambda p: p.replace("\\", "/")
    t0 = time.time()
    log = os.path.join(BUILD, f"board_{a.model}_{a.run}.log")
    with open(log, "w") as lf:
        r = subprocess.run(["cmd", "/c", XSDB, fwd(os.path.join(HERE, "run_board.tcl")), fwd(bit), fwd(init), fwd(elf),
                            syms["res_buf"], syms["res_len"], syms["res_done"], fwd(tmp_bin)],
                           stdout=lf, stderr=subprocess.STDOUT)
    text = open(log, errors="replace").read()
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model, "stage": "hardware run", "run": a.run,
           "exit": r.returncode, "minutes": round((time.time() - t0) / 60, 1),
           "checks": re.findall(r"^CHECK .*$", text, re.M), "board_done": "BOARD_DONE" in text,
           "bit_sha256": sha256(bit), "elf_sha256": sha256(elf), "ps7_init_sha256": sha256(init),
           "host_main_sha256": sha256(os.path.join(HERE, "host_main.c"))}
    if rec["board_done"] and os.path.exists(tmp_bin):
        os.replace(tmp_bin, out_bin)
        rec["result_sha256"] = sha256(out_bin)
        c = subprocess.run([sys.executable, "-I", os.path.join(HERE, "compare_board.py"), "--model", a.model,
                            "--board", out_bin, "--out", out_json], capture_output=True, text=True)
        print(c.stdout[-4000:], c.stderr[-2000:])
        if os.path.exists(out_json):
            res = json.load(open(out_json))
            rec["secondary_check_passed"] = res["secondary_check_passed"]
            rec["max_abs_diff_estimates"] = [p["max_abs_diff_estimates"] for p in res["passes"]]
            rec["bit_identical_calls"] = [p["bit_identical_calls"] for p in res["passes"]]
    with open(os.path.join(REPORTS, "zed_runs.log"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))
    if not rec["board_done"]:
        sys.exit(f"board run failed; see {log}")


if __name__ == "__main__":
    main()
