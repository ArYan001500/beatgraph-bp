# Analysis plan: fixed-point accuracy before an FPGA implementation

Written before any fixed-point result was computed (2026-12-16). Not part of the hashed protocol of
the paper; any result from this plan is reported as an added analysis with this plan's hash.

## Question
Does the device output of BeatGraph-BP keep its SBP MAE when the network runs in fixed-point
arithmetic, as it would on an FPGA?

## Models and data
- BeatGraph-BP, seeds 0, 1, 2 (`f_graph_s0..s2`); comparison model XResNet1d50-P, seeds 0, 1, 2
  (`f_xres_ppg_s0..s2`). Frozen weights; nothing is retrained.
- Sets: reporting half of the validation set (96 persons) and CalFree (144 persons).
- Schedules: one reading at the start and a reading every 5, 10, 20, 30, 60, and 120 min, with the
  evaluator's scheduling and scoring (`T.predict_groups`, `T.anchor_schedule`), cuff SD 0.

## Arithmetic versions
1. `bf16`: the stored evaluation (autocast bfloat16 on the GPU). Used only to check the harness.
2. `fp32`: the same network with autocast disabled (float32). Reference for the fixed-point versions.
3. `fix16`, `fix8`: float32 network in which every parameter tensor, the input and output of every
   linear and convolutional layer, and the output of every normalization and embedding layer are rounded
   to signed fixed point with 16 or 8 total bits (round to nearest, saturation). The fractional bits of
   each tensor are fixed: for parameters from their largest absolute value; for activations from the
   largest absolute value observed on 24 persons of the selection half (one reading at the start and a
   reading every 30 min). Non-linear functions (softmax, exponential, sigmoid, radial basis functions)
   stay in float32; on an FPGA they would use approximations whose error is not emulated here.
4. `fix24`: the same with 24 bits, as a check of the emulation (expected to match `fp32` closely).

## Checks of the harness (must pass before any fixed-point result is read)
- `bf16` reproduces the stored per-person fused SBP and DBP MAEs of `f_graph_s0` on the reporting half
  at every schedule (maximum absolute difference at most 0.001 mmHg).
- `fix24` differs from `fp32` by at most 0.01 mmHg in subject-averaged fused SBP MAE at every schedule.

## Primary endpoint and rule (BeatGraph-BP, 16 bits)
Per person, the fused SBP MAE is averaged over the three seeds; the paired difference
(`fix16` minus `fp32`) is bootstrapped over persons (5,000 resamples, seed 0).
Accuracy is called preserved only if, at every schedule on both sets, the point increase is at most
0.10 mmHg and the upper 95% CI bound is at most 0.20 mmHg.

## Secondary and descriptive
- 8 bits for BeatGraph-BP; 16 and 8 bits for XResNet1d50-P under the same rule (descriptive).
- DBP under the same computation (descriptive).
- Saturation rate: share of quantized values that hit the range limit, per version.
- `fp32` minus `bf16` (descriptive).

## Outputs
`reports/fpga/fixedpoint_<model>_<version>_<split>.json` (per-person MAEs per schedule) and
`reports/fpga/fixedpoint_summary.json`. Existing result files are not modified.
