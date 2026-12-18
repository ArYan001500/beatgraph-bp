"""Fit attempts of a kernel on parts where the HLS estimate says it does not fit: HLS synthesis (run_synth.py) and
Vivado place and route (run_impl.py) are run, and the outcome is recorded either way. A failure of place and route
for lack of resources is a result, so the error lines and the resources requested are kept.

Resumable: a stage is skipped if reports/fpga/fit_runs.log already holds its record for the same part, memory
configuration and source hashes. Progress lines go to reports/fpga/fit_progress.log as they happen.
Usage: python -I code/hls/run_fit_attempts.py --model f_xres_ppg_s0 --target xc7z020clg484-1:ddr \
           --target xck26-sfvc784-2LV-c:onchip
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
BUILD = os.environ.get("HLS_BUILD", r"D:\hls_build")
SOURCES = {"f_xres_ppg_s0": "xresnet/xresnet.cpp", "f_graph_s0": "beatgraph/beatgraph.cpp"}
FIT_LOG = os.path.join(REPORTS, "fit_runs.log")
PROGRESS = os.path.join(REPORTS, "fit_progress.log")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def say(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")


def source_hashes(model):
    return {p: sha256(os.path.join(HERE, p)) for p in (SOURCES[model], "common/fxp.h", "common/layers.h",
                                                       "common/heads.h", f"gen/{model}/params.h")}


def done(model, part, weights, stage, hashes):
    if not os.path.exists(FIT_LOG):
        return None
    for line in open(FIT_LOG):
        r = json.loads(line)
        if (r["model"], r["part"], r["weights"], r["stage"]) == (model, part, weights, stage) and r["sha256"] == hashes:
            return r
    return None


def record(rec):
    with open(FIT_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def errors_and_requests(log_path):
    txt = open(log_path, errors="replace").read() if os.path.exists(log_path) else ""
    errs = [l.strip() for l in txt.splitlines() if l.startswith(("ERROR:", "CRITICAL WARNING:"))][:20]
    req = [l.strip() for l in txt.splitlines()
           if re.search(r"(over-utiliz|exceeds|require[sd]? \d+|available|UTLZ)", l, re.I)][:20]
    return errs, req


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SOURCES))
    ap.add_argument("--target", action="append", required=True, help="part:weights, e.g. xc7z020clg484-1:ddr")
    a = ap.parse_args()
    hashes = source_hashes(a.model)
    for tgt in a.target:
        part, weights = tgt.split(":")
        tag = f"{a.model}_{part}_{weights}"
        bdir = os.path.join(BUILD, f"syn_{tag}")
        say(f"{tag}: start")
        r = done(a.model, part, weights, "hls synthesis", hashes)
        if r:
            say(f"{tag}: HLS synthesis already recorded ({r['time']}), skipped")
        else:
            say(f"{tag}: HLS synthesis running")
            t0 = time.time()
            p = subprocess.run([sys.executable, "-I", os.path.join(HERE, "run_synth.py"), "--model", a.model,
                                "--part", part, "--weights", weights], capture_output=True, text=True)
            summ = os.path.join(bdir, "synth_summary.json")
            s = json.load(open(summ)) if os.path.exists(summ) else {}
            r = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model, "part": part, "weights": weights,
                 "stage": "hls synthesis", "exit": p.returncode, "minutes": round((time.time() - t0) / 60, 1),
                 "estimate": s.get("estimate"), "available": s.get("available"), "sha256": hashes}
            if s.get("sha256") != hashes:
                r["note"] = "synth_summary.json hashes differ from the current sources"
            record(r)
            say(f"{tag}: HLS synthesis exit {p.returncode}, estimate {r['estimate']}, available {r['available']}")
        if r["exit"] != 0:
            say(f"{tag}: HLS synthesis failed; place and route not attempted")
            continue
        r = done(a.model, part, weights, "place and route", hashes)
        if r:
            say(f"{tag}: place and route already recorded ({r['time']}), skipped")
            continue
        say(f"{tag}: place and route running")
        t0 = time.time()
        p = subprocess.run([sys.executable, "-I", os.path.join(HERE, "run_impl.py"), "--model", a.model,
                            "--part", part, "--weights", weights], capture_output=True, text=True)
        errs, req = errors_and_requests(os.path.join(bdir, "impl.log"))
        impl_dir = os.path.join(bdir, "w", "hls", "impl", "verilog")
        vlogs = []
        for root, _, files in os.walk(impl_dir):
            vlogs += [os.path.join(root, f) for f in files if f.endswith((".log", ".vdi", ".rds"))]
        for vl in vlogs:
            e2, r2 = errors_and_requests(vl)
            errs += [f"{os.path.basename(vl)}: {e}" for e in e2]
            req += [f"{os.path.basename(vl)}: {x}" for x in r2]
        r = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model, "part": part, "weights": weights,
             "stage": "place and route", "exit": p.returncode, "minutes": round((time.time() - t0) / 60, 1),
             "fits": p.returncode == 0, "errors": errs[:30], "resource_lines": req[:30],
             "stdout_tail": p.stdout[-1500:], "sha256": hashes}
        record(r)
        say(f"{tag}: place and route exit {p.returncode} ({'fits' if r['fits'] else 'does not fit or failed'}), "
            f"{len(errs)} error lines kept")
    say("all targets done")


if __name__ == "__main__":
    main()
