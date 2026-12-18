"""Hardware check of reports/fpga/ANALYSIS_PLAN_csim_amendment1.md: compares the result records read back from the
ZedBoard (run_board.tcl) with the raw C-simulation outputs (reports/fpga/zed/<model>_csim_reference.txt).

Rule: over all scored windows and both outputs, the fused, calibration-anchored and calibration-free estimates of
the hardware must equal the C-simulation outputs, max absolute difference <= 1e-6 mmHg, with no non-finite value.
The rule is applied to every pass of the call sequence; it is met only if every pass meets it.
Descriptive: max |h_hw - h_csim| (calibration and scored calls), number of bit-identical calls, latency per call
type from the global timer.
Usage: python -I compare_board.py --model f_graph_s0 --board <res.bin> [--out <json>]
       python -I compare_board.py --model f_graph_s0 --selftest
"""
import argparse
import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
REPORTS = os.path.join(ROOT, "reports", "fpga")
D = 64
THRESHOLD = 1e-6
TIMER_HZ = 666666687 // 2   # COUNTS_PER_SECOND of the board support package (CPU clock / 2)
TYPES = {1: "load", 2: "calibration", 3: "scored"}


def f32(u):
    return struct.unpack("<f", struct.pack("<I", u))[0]


def read_reference(path):
    ref = {}
    for line in open(path):
        p = line.split()
        if not p:
            continue
        reading, idx, n = int(p[2]), int(p[3]), int(p[4])
        words = [int(x, 16) for x in p[5:]]
        if len(words) != n:
            sys.exit(f"reference line for reading {reading} index {idx}: {len(words)} words, expected {n}")
        ref[(reading, idx)] = words
    return ref


def read_records(words):
    outs, lat, i = {}, [], 0
    while i < len(words):
        if i + 5 > len(words):
            sys.exit(f"truncated record at word {i}")
        typ, pas, reading, idx, n = words[i:i + 5]
        reading = reading - (1 << 32) if reading >= 1 << 31 else reading
        idx = idx - (1 << 32) if idx >= 1 << 31 else idx
        payload = words[i + 5:i + 5 + n]
        if len(payload) != n:
            sys.exit(f"truncated payload at word {i}")
        if typ == 4:
            outs[(pas, reading, idx)] = payload
        elif typ in TYPES:
            lat.append({"type": TYPES[typ], "pass": pas, "reading": reading, "index": idx,
                        "ticks": payload[0] | (payload[1] << 32)})
        else:
            sys.exit(f"unknown record type {typ} at word {i}")
        i += 5 + n
    return outs, lat


def compare(ref, outs, lat):
    passes = sorted({p for p, _, _ in outs})
    res = {"passes": [], "threshold_mmHg": THRESHOLD}
    all_ok = bool(passes)
    for p in passes:
        mx_e, mx_h, mx_hcal, nonfinite, identical, missing, n_scored = 0.0, 0.0, 0.0, 0, 0, 0, 0
        for (reading, idx), rw in sorted(ref.items()):
            bw = outs.get((p, reading, idx))
            if bw is None or len(bw) != len(rw):
                missing += 1
                continue
            identical += bw == rw
            if idx < 0:
                for a, b in zip(bw, rw):
                    mx_hcal = max(mx_hcal, abs(f32(a) - f32(b)) if math.isfinite(f32(a)) else math.inf)
                continue
            n_scored += 1
            for j in range(D):
                a = f32(bw[j])
                mx_h = max(mx_h, abs(a - f32(rw[j])) if math.isfinite(a) else math.inf)
            for j in range(D, D + 6):
                a = f32(bw[j])
                if not math.isfinite(a):
                    nonfinite += 1
                    continue
                mx_e = max(mx_e, abs(a - f32(rw[j])))
        ok = missing == 0 and nonfinite == 0 and mx_e <= THRESHOLD
        all_ok &= ok
        res["passes"].append({"pass": p, "scored_windows": n_scored, "missing_calls": missing,
                              "max_abs_diff_estimates": mx_e, "non_finite_estimates": nonfinite,
                              "max_abs_diff_h_scored": mx_h, "max_abs_diff_h_calibration": mx_hcal,
                              "bit_identical_calls": identical, "calls": len(ref), "rule_met": ok})
    res["secondary_check_passed"] = all_ok
    lat_sum = {}
    for t in TYPES.values():
        ms = sorted(r["ticks"] / TIMER_HZ * 1e3 for r in lat if r["type"] == t)
        if ms:
            lat_sum[t] = {"n": len(ms), "min_ms": ms[0], "median_ms": ms[len(ms) // 2], "max_ms": ms[-1]}
    cal_per_window = sorted(r["ticks"] / TIMER_HZ * 1e3 / r["index"] for r in lat if r["type"] == "calibration")
    if cal_per_window:
        lat_sum["calibration_per_window"] = {"min_ms": cal_per_window[0], "max_ms": cal_per_window[-1]}
    res["latency"] = lat_sum
    res["timer_hz"] = TIMER_HZ
    return res


def fake_records(ref, passes, perturb=None):
    words = []
    for p in range(passes):
        words += [1, p, (1 << 32) - 1, (1 << 32) - 1, 2, 1000, 0]
        for (reading, idx), rw in sorted(ref.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            typ = 2 if idx < 0 else 3
            words += [typ, p, reading, len(rw) // D if idx < 0 else idx, 2, 123456, 0]
            w = list(rw)
            if perturb and perturb[0] == p and perturb[1] == (reading, idx):
                w[perturb[2]] ^= 1
            words += [4, p, reading, idx & 0xffffffff, len(w)] + w
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--board")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    ref = read_reference(os.path.join(REPORTS, "zed", f"{a.model}_csim_reference.txt"))
    if a.selftest:
        # The calibration-call index of the fake latency records carries n_cal, as the host program does.
        r1 = compare(ref, *read_records(fake_records(ref, 2)))
        r2 = compare(ref, *read_records(fake_records(ref, 2, (1, (2, 3), D + 4))))
        r3 = compare(ref, *read_records(fake_records(ref, 2, (0, (1, -1), 5))))
        print("identical copy:", r1["secondary_check_passed"], [p["bit_identical_calls"] for p in r1["passes"]])
        print("one estimate bit flipped:", r2["secondary_check_passed"],
              [p["max_abs_diff_estimates"] for p in r2["passes"]])
        print("one calibration h bit flipped:", r3["secondary_check_passed"],
              [p["max_abs_diff_h_calibration"] for p in r3["passes"]])
        ok = r1["secondary_check_passed"] and not r2["secondary_check_passed"] and r3["secondary_check_passed"]
        print("SELFTEST", "OK" if ok else "FAILED")
        return
    raw = open(a.board, "rb").read()
    words = list(struct.unpack(f"<{len(raw) // 4}I", raw))
    res = compare(ref, *read_records(words))
    res["board_file"] = os.path.basename(a.board)
    print(json.dumps(res, indent=1))
    if a.out:
        if os.path.exists(a.out):
            sys.exit(f"exists, refused: {a.out}")
        with open(a.out + ".part", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.out + ".part", a.out)


if __name__ == "__main__":
    main()
