"""Supplementary tables of the FPGA implementation, written from the stored results:
  tab:fpga_fixed  change of the device-output MAE in fixed point (reports/fpga/fixedpoint_summary.json);
  tab:fpga_res    post-implementation resources and fit attempts (reports/fpga/impl_runs.log, zed_runs.log,
                  fit_runs.log).
Usage: python -I code/arch/supp_fpga_tables.py <output .tex>
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FPGA = os.path.join(HERE, "reports", "fpga")
SCHED = [("single", "Once"), ("5", "5 min"), ("10", "10 min"), ("20", "20 min"), ("30", "30 min"),
         ("60", "60 min"), ("120", "120 min")]
PARTS = {"xc7z020clg484-1": "XC7Z020 (ZedBoard)", "xck26-sfvc784-2LV-c": "XCK26 (KV260)",
         "xczu7ev-ffvc1156-2-e": "XCZU7EV (ZCU104)"}


def sg(x):
    s = f"{x:+.3f}"
    return "0.000" if s in ("+0.000", "-0.000") else s


def ci(d):
    v, lo, hi, _ = d["diff_ci_n"]
    return f"\\ci{{{sg(v)}}}{{{sg(lo)}}}{{{sg(hi)}}}"


def fixed_table(bp):
    s = json.load(open(os.path.join(FPGA, "fixedpoint_summary.json")))
    cols = [("f_graph", "fix16"), ("f_graph", "fix8"), ("f_xres_ppg", "fix16"), ("f_xres_ppg", "fix8")]
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{Change of the Device-Output {bp.upper()} MAE in Fixed Point (Fixed Minus FP32, mmHg)}}",
             rf"\label{{tab:fpga_fixed_{bp}}}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{threeparttable}", r"\begin{tabular}{@{}lcccccccc@{}}", r"\hline",
             r" & \multicolumn{4}{c}{\mn{}} & \multicolumn{4}{c}{XResNet1d50-P}\\",
             r" & \multicolumn{2}{c}{16 bit} & \multicolumn{2}{c}{8 bit} & \multicolumn{2}{c}{16 bit}"
             r" & \multicolumn{2}{c}{8 bit}\\",
             r"Cuff & Rep. & CalFree & Rep. & CalFree & Rep. & CalFree & Rep. & CalFree\\", r"\hline"]
    for key, name in SCHED:
        cells = []
        for m, b in cols:
            d = s[f"{m}_{b}_{bp}"]
            cells += [ci(d["val_report"][key]), ci(d["calfree"][key])]
        lines.append(name + " & " + " & ".join(cells) + r"\\")
    lines += [r"\hline", r"\end{tabular}",
              r"\begin{tablenotes}[flushleft]\scriptsize\item[] Per-person MAE averaged over three seeds; paired "
              r"person bootstrap (5,000 resamples), 95\% CI in parentheses. Rep.: reporting half (96 persons); "
              r"CalFree: 144 persons. Pre-specified rule (\mn{}, 16 bit, SBP): point change at most 0.10~mmHg and "
              r"upper CI bound at most 0.20~mmHg at every schedule on both sets. The 8-bit and XResNet1d50-P "
              r"columns are descriptive.\end{tablenotes}",
              r"\end{threeparttable}", r"\end{table}"]
    return lines


def fmt(n):
    return f"{n:,.0f}" if float(n).is_integer() else f"{n:,.1f}"


def resources_table():
    rows = []
    impl = [json.loads(l) for l in open(os.path.join(FPGA, "impl_runs.log"))]
    for r in impl:
        p = r["post_implementation"]
        rows.append((r["model"], r["part"], r["weights"], "kernel", p["LUT"], p["FF"], p["DSP"], p["BRAM"] / 2,
                     p["URAM"], f"met ({p['cp_post_implementation_ns']:.2f}~ns)"))
    for line in open(os.path.join(FPGA, "zed_runs.log")):
        r = json.loads(line)
        if r.get("intc") == "axi_ic" and r.get("build_done"):
            u = r["utilization_total"]
            rows.append((r["model"], r["part"], "ddr", "system on the board", u["LUT"], u["FF"], u["DSP"], u["BRAM36"],
                         0, f"met (WNS +{r['wns_ns']:.3f}~ns)"))
    fails = []
    for line in open(os.path.join(FPGA, "fit_runs.log")):
        r = json.loads(line)
        if r["stage"] == "place and route" and not r["fits"]:
            for e in r["errors"]:
                m = re.search(r"Resource utilization: RAMB36/FIFO over-utilized.*?requires (\d+) of such cell types but only (\d+)", e)
                if m:
                    fails.append((r["model"], r["part"], r["weights"], int(m.group(1)), int(m.group(2))))
                    break
    order = {"f_graph_s0": 0, "f_xres_ppg_s0": 1}
    porder = {"xc7z020clg484-1": 0, "xck26-sfvc784-2LV-c": 1, "xczu7ev-ffvc1156-2-e": 2}
    rows.sort(key=lambda x: (order[x[0]], porder[x[1]], x[3] != "kernel"))
    name = {"f_graph_s0": r"\mn{}", "f_xres_ppg_s0": "XResNet1d50-P"}
    mem = {"ddr": "DDR", "onchip": "on chip"}
    lines = [r"\begin{table}[!htbp]", r"\centering",
             r"\caption{Post-Implementation Resources at 100~MHz and Fit Attempts}", r"\label{tab:fpga_res}",
             r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{threeparttable}",
             r"\begin{tabular}{@{}lllrrrrrl@{}}", r"\hline",
             r"Model & Device & Weights, scope & LUT & FF & DSP & BRAM36 & URAM & Timing\\", r"\hline"]
    for m, part, w, scope, lut, ff, dsp, bram, uram, tim in rows:
        lines.append(f"{name[m]} & {PARTS[part]} & {mem[w]}, {scope} & {fmt(lut)} & {fmt(ff)} & {fmt(dsp)} & "
                     f"{fmt(bram)} & {fmt(uram)} & {tim}" + r"\\")
    for m, part, w, req, av in sorted(fails, key=lambda x: porder[x[1]]):
        lines.append(f"{name[m]} & {PARTS[part]} & {mem[w]}, kernel & \\multicolumn{{6}}{{l}}{{does not fit: "
                     f"{req} BRAM36 required, {av} available (design-rule check, placement not run)}}" + r"\\")
    lines += [r"\hline", r"\end{tabular}",
              r"\begin{tablenotes}[flushleft]\scriptsize\item[] Vivado 2025.2, routed designs. Kernel: the HLS "
              r"kernel alone, out of context. System on the board: kernel, Zynq processing system and AXI "
              r"interconnect, as run on the ZedBoard. BRAM36: 36-kb block RAM tiles. Timing: achieved clock "
              r"period of the kernel, or worst negative slack of the system, at a 10-ns target. Same design rule "
              r"for both models: one shared 16-bit multiply-accumulate unit for linear layers and one for "
              r"convolutions, loops not pipelined.\end{tablenotes}",
              r"\end{threeparttable}", r"\end{table}"]
    return lines


def main():
    out = sys.argv[1]
    lines = fixed_table("sbp") + fixed_table("dbp") + resources_table()
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("% Generated by code/arch/supp_fpga_tables.py; do not edit.\n" + "\n".join(lines) + "\n")
    print("written", out)


if __name__ == "__main__":
    main()
