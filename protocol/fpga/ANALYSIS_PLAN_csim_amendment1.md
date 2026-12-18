# Amendment 1 to the analysis plan ANALYSIS_PLAN_csim.md

Written on 2026-12-17, after the primary check (C simulation) had passed for both models and before any run on
FPGA hardware. The original plan (SHA-256 dbeb18a20c6a95c2ceec9e35750ee6e2c25eeed7583ebe6c25502d7d0403e5bd) is not
edited. The SHA-256 of this file is stored in ANALYSIS_PLAN_csim_amendment1.sha256.

## What changes
The secondary check is moved from C/RTL co-simulation to a run of the implemented design on FPGA hardware. The
threshold, the reference and the primary check are not changed.

## Why
A co-simulation of the graph kernel (f_graph_s0) was attempted with the shortest sequence that exercises every
operating mode: one load call, one calibration window (reading 3, window 1, 29 valid nodes) and one scored window
(reading 1, scored window 0, 28 valid nodes). Tool: Vitis HLS 2025.2, xsim, Verilog, 100 MHz clock. The RTL was
generated from the same sources as the implemented builds (equal SHA-256, equal synthesis resource totals). Four runs
were made; all are recorded in reports/fpga/cosim_runs.log:

1. xc7z020, weights in DDR: simulator memory reached 34 GB and kept growing during the first calibration call
   (transaction 2 of 3); stopped after 30.6 min.
2. xck26, weights on chip: memory 13.5 GB, growing about 15 MB/s, in transaction 2 of 3; stopped.
3. As 2 with deadlock detection disabled: the generated loop-profiling monitors remained; stopped.
4. As 2 with the loop-profiling monitor start and dump calls removed from the generated test bench: memory still
   grew about 15 MB/s (10 GB after 8.2 min) in transaction 2 of 3; stopped.

The measured simulation speed was about 2,200 clock cycles per second (the load call, about 387,000 cycles, took
about 176 s of CPU time). The machine has 31.6 GB of memory. No run produced an RTL result. A complete co-simulation
of one calibration and one scored window is therefore not feasible on the available machine.

Two outputs of these runs must not be read as RTL results:
- the "PASS" summary of run 1 in cosim_runs.log comes from the C test-bench pass that precedes the RTL simulation;
- reports/fpga/cosim/f_graph_s0_xck26-sfvc784-2LV-c_onchip_cosim.rpt reports "Pass" but was written by the
  setup-only stage of run 4 (08:13:08), before any RTL simulation.

## Secondary check (replaces the co-simulation check)
- Design: the implemented f_graph_s0 kernel for xc7z020 with weights in DDR (the build in impl_runs.log), on a
  ZedBoard. The processor system loads the weights and descriptors into DDR and calls the kernel exactly as the
  C-simulation test bench does: one load call, then for each of the four readings the calibration call over all
  calibration windows and one call per scored window.
- Inputs: the same vector files as the C simulation (reports/fpga/export/f_graph_s0/vectors_<k>.npz, k = 0..3).
- Rule: over all 40 scored windows and both outputs (SBP, DBP), the hardware outputs must equal the C-simulation
  outputs of the same kernel, max absolute difference <= 1e-6 mmHg, for the fused, calibration-anchored and
  calibration-free estimates, with no non-finite value. For any value above 16 mmHg this threshold is below the
  float32 resolution, so in practice the rule requires bit-identical outputs.
- Descriptive (reported, no threshold): max |h_hardware - h_C-simulation|; kernel latency per call type, measured
  with a hardware timer of the processor system.

## If the hardware check fails
The first differing call is located by comparing the embedding h window by window. A co-simulation of the smallest
module that reproduces the difference (for example the linear engine alone) is then run. Every code change is
recorded in the step log. The threshold and the reference are not changed.

## Scope
The XResNet1d50-P kernel does not fit the xc7z020 (HLS estimate), so this check covers the graph kernel only; for
XResNet1d50-P only the primary check (C simulation) applies.
