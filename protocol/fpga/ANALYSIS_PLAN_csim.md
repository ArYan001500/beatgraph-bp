# Analysis plan: agreement of the HLS implementation with the 16-bit emulation

Written before any HLS kernel was compiled or run. The SHA-256 of this file is stored in ANALYSIS_PLAN_csim.sha256.

## Objects
- Models: f_graph_s0 (BeatGraph-BP) and f_xres_ppg_s0 (XResNet1d50-P), the seed-0 checkpoints.
- Reference: the 16-bit emulation (code/arch/fpga_fixedpoint_eval.py, fix16) as exported by code/arch/fpga_export.py
  to reports/fpga/export/<model>/vectors_<k>.npz, k = 0..3 (four readings, 3 to 6 calibration windows and 10
  scored windows each). Keys: fix16/h, fix16/cal, fix16/free, fix16/fused.
- Implementation: one HLS C++ kernel per model that computes, for one reading, the calibration context, the
  embeddings of all calibration and scored windows, the mean calibration embedding, the change and absolute heads and
  the elapsed-time gate. Linear and convolution layers use the exported int16 codes and fractional bits, exact
  integer multiply-accumulate, and round-half-to-even with saturation at every quantization point of the emulation.
  Normalization and the non-linear functions are computed in single-precision floating point.

## Primary check (C simulation)
For each model, over all scored windows of the four readings and both outputs (SBP, DBP):
  max |estimate_HLS - estimate_reference| <= 0.02 mmHg for the fused, calibration-anchored and calibration-free
  estimates.
The implementation passes only if this holds for both models.

## Secondary check (C/RTL co-simulation, step 6)
The RTL outputs must equal the C-simulation outputs of the same kernel (max absolute difference <= 1e-6 mmHg).

## Descriptive (reported, no threshold)
- max |h_HLS - h_reference| over all windows;
- the share of scored windows whose fused estimates are identical to the reference;
- max |estimate_HLS - estimate_float32|.

## If the primary check fails
The layer outputs of reading 0 (reports/fpga/export/<model>/intermediates_0.npz) are used to locate the first
diverging layer. Every code change is recorded in the step log. The threshold and the reference are not changed.
