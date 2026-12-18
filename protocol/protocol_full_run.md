# Pre-specified protocol for the full training run

Written on 2026-12-01, before the full training run and before any model saw the reporting half of the validation
set, the test sets or the external data set. The SHA-256 hash of this file is reported in the paper. Settings marked as
chosen in pilots were fixed on the selection half of the validation set (Section 1); all pilot results, including
configurations that were not adopted, are reported in the supplementary material.

## 1. Data and roles

PulseDB v2, VitalDB part. Each person has one file; when a file holds several recordings, only the longest consecutive
recording is used. A 10-s window is kept when at least one beat passes the quality checks;
persons with fewer than 30 windows are excluded. Beat packets are built by `code/arch/pulsedb_packets.py`.

Roles were fixed before any model was trained, so every person belongs to exactly one role:

- training: 1,090 persons;
- validation: 192 persons, split once (fixed seed) into a selection half (96) and a reporting half (96). The selection
  half is used for checkpoints, for every post-training fit (risk head, conformal bins, the secondary gate) and for all
  pilot decisions. The reporting half is used only for the results reported here;
- test sets: CalFree (144 persons), AAMI (109 of 116 usable), and the remaining PulseDB persons (981 of 1,292 usable);
- external test: Auricle (105 usable records; ECG and finger PPG converted to the same packet format by
  `code/arch/auricle_packets.py`; continuous finger blood pressure as reference, valid beats only).

The test sets and Auricle are evaluated once, after all training has finished. No setting is changed after test results
are seen.

## 2. Model and training

Main model: the three-stage beat-packet graph (stage 1: per-beat packets of ECG and PPG with a learned selection gate
that also sees each beat's difference from the calibration beats; stage 2: node embeddings from packets, shape
descriptors and timing; stage 3: a delay-aware heterogeneous graph with level-wise fusion). Three estimates are formed
for every window: the last reference reading carried forward, a calibration-anchored change estimate, and a
calibration-free estimate. An elapsed-time gate mixes them (softmax weights from the log of the time since the reading,
separately for SBP and DBP). The gate is trained on detached branch outputs; each branch keeps its own loss.

Training uses reference readings at random times. A reading is the set of windows in the 60 s after its time; targets
are later windows with elapsed time drawn log-uniformly between 0.5 and 240 min. PPG delay and RR are expressed relative
to the reading. Losses: Huber loss on the change, a within-person pairwise Huber loss (weight 1), a Huber loss on the
calibration-free estimate (weight 0.3), a Huber loss on the gated estimate, and a keep-rate penalty for the selection
gate (target 0.5, weight 10).

Settings chosen in pilots: learning rate 1e-3 with a one-cycle schedule, embedding size 64, 3 graph layers, 16 persons
and 8 targets per step, 6 calibration windows per reading, masked-node pretraining for 1,000 steps, then 15,000 steps.
Training always runs all steps. Every 1,000 steps the model is scored on the selection half (fused SBP error with a
reading every 30 min) and the best checkpoint is kept. Runs are restartable from their last checkpoint.

Seeds 0, 1 and 2 for the main model and every baseline; seed 0 for ablations.

## 3. Baselines and ablations

Baselines use published encoders unchanged, with the same heads, gate and protocol as the main model:

- XResNet1d50 from the PulseDB generalisation benchmark release (PPG input as published, and ECG plus PPG);
- XResNet1d101 from the same release (PPG input), the best calibration-based model of that benchmark;
- PaPaGei-S, a PPG foundation model, loaded from its released weights, with its released preprocessing, fine-tuned;
- gradient-boosted trees on window features (change and calibration-free models; their gate is fitted on 20% of the
  training persons held out from tree fitting).

Ablations of the main model (one change each): no selection gate, random selection with the same keep rate, selection
without the calibration state, complete graph, no delay information, PPG only, no pretraining, no elapsed-time gate, and
finite scalar quantization added to stage 1.

## 4. Readings, schedules and estimators

A reading at time t uses the windows in the 60 s after t; these windows are never scored. Scored windows lie after
those 60 s and before the next reading, so every estimate uses only the past. Schedules: one reading at the start of
the recording, and a reading every 5, 10, 20, 30, 60 and 120 min (Auricle: start, 5, 10, 20 and 30 min).

All estimators are scored on identical windows: last reading carried forward, calibration-anchored, calibration-free,
offset (calibration-free output shifted by the reading, the usual calibration of published models), a fixed half blend
of the calibration-anchored and calibration-free estimates, and the fused estimate of the elapsed-time gate.

## 5. Endpoints and statistics

Primary endpoint: for each schedule, the person-level gain in SBP over the last reading (last minus fused mean absolute
error), with a 95% confidence interval from 5,000 bootstrap resamples of persons. DBP is reported the same way.

Break-even schedule: schedules are tested in a fixed sequence from 120 down to 5 min; the break-even is the shortest
schedule of the unbroken run whose lower confidence bound of the SBP gain is above zero. It is reported for the fused
and the calibration-anchored estimates.

Also reported for every split: mean absolute error of every estimator and schedule (SBP and DBP); error against time
since the reading (0-5, 5-10, 10-20, 20-30, 30-60, 60-120 and 120-240 min); Auricle results by activity (rest, breath
hold, Valsalva, exercise, cold pressor); sensitivity to cuff error (reading plus Gaussian error with SD 5 mmHg);
detection of large changes since the last reading (|SBP change| of 20 mmHg or more, falls and rises separately; AUROC of
the predicted change and of elapsed time alone; sensitivity at 90% specificity).

Staleness (one reading at the start; label: fused SBP error above 10 mmHg): AUROC of elapsed time, embedding distance to
the reading, RR change, PPG size change, PPG delay change and low signal quality; logistic models fitted on the
selection half (time; time and distance; time and signal features; all); mean AUROC within elapsed-time quintiles. The
main staleness score is a risk head (gradient-boosted regression of log(1 + |error|) on these inputs) fitted on one half
of the selection persons; error bars are split-conformal 90% intervals in four risk-head bins, calibrated on the other
half; coverage and half-width per bin and an abstention curve are reported. AUROC differences carry 95% confidence
intervals from 1,000 bootstrap resamples of persons.

Encoder comparisons: per-person fused SBP error averaged over the three seeds of each model; paired bootstrap of persons.
Also reported: parameter counts; the AUROC of the embedding distance for a true SBP change of 10 mmHg or more since the
reading (same windows and labels for every encoder); error by tertile of the usable-beat fraction; and the effect of
adding ECG to the graph next to the same effect for XResNet1d50.

Method-level comparison: each baseline's offset estimate against the fused estimate of the main model, next to the
encoder-level comparison with identical heads and gate.

## 6. Secondary estimator and robustness

Secondary estimator: a linear gate whose softmax weights over the three estimates depend on the log elapsed time, the
branch values relative to the reading and the embedding distance. It is fitted after training on the selection half of
the same model (all schedules) and applied unchanged to every other split (`code/arch/value_gate.py`; neural models only).

Robustness (`code/arch/robustness_eval.py`): synthetic PPG artefacts of two types on 10% and 25% of every window's
duration after the first reading; the first reading stays clean. Motion artefacts are segments of 1 to 3 s with two
oscillations between 0.5 and 3 Hz (amplitude 1 to 3 times the window's PPG standard deviation) plus white noise of 0.3
times that deviation, tapered with a Hann window. Dropout artefacts are segments of 1 to 3 s replaced by their mean plus
white noise of 0.05 times the deviation, as when a sensor loses contact. The artefacts are seeded per person and are the
same for every model; packets are rebuilt from the corrupted signals with the unchanged pipeline. Splits: reporting half
and CalFree. Models (seed 0): main model, every baseline, and the no-selection and random-selection ablations. Metric:
fused SBP error with one reading and with a reading every 30 min, as the increase over the clean signal.

## 7. Real cuff readings

VitalDB records the oscillometric cuff readings (Solar8000/NIBP_SBP and NIBP_DBP) for most operations. PulseDB persons
are linked to VitalDB cases through the VitalDB subject identifier, accepted only when age, sex and BMI agree
(`code/arch/vitaldb_link.py`). The time offset between a PulseDB recording and its VitalDB case is the whole second that
minimises the median absolute difference between the PulseDB window SBP labels and the mean of the monitor's arterial
SBP (Solar8000/ART_SBP) over each window; a person is used only if that median is 5 mmHg or less.

Every cuff reading with both SBP and DBP inside the aligned recording becomes a reading at its own time, with the cuff
values as the reference; scoring follows Section 4, and targets remain the arterial labels. Persons with at least two
cuff readings in the reporting half and the three PulseDB test sets are included. Models: main model (three seeds) and
every baseline (seed 0). Reported: mean absolute error of every estimator; gain over the last cuff reading with a 95%
bootstrap confidence interval; the same gain by time since the cuff (0-5, 5-10, 10-20, 20-60 and over 60 min); and the
difference between cuff and arterial values at the cuff times. Numbers of linked, aligned and included persons are
reported.

## 8. Context in a published setting

To place the numbers next to a published study on VitalDB, the setting of Perdereau et al. (2025) is reproduced on the
PulseDB test set of remaining persons for the main model and XResNet1d50 (PPG), three seeds each: mean arterial
pressure (DBP plus one third of the pulse pressure, for labels and estimates), a simulated cuff equal to the reference
plus Gaussian error with SD 3.1 mmHg, and a cuff every 3, 5 and 10 min. The persons and preprocessing differ from that
study, so this is context and not a head-to-head comparison.

## 9. Claim rules

1. Gain over the last reading and break-even: reported for every test set as measured curves with confidence intervals,
   together with signal-free predictors under the published random-calibration protocol on CalFree.
2. Elapsed-time gate: claimed only if, at two or more schedules, the fused estimate is better than every single
   estimator (last, calibration-anchored, calibration-free, offset, half blend), each with a lower confidence bound above
   zero, on the reporting half and on CalFree (main model, seed 0; seeds 1 and 2 reported).
3. Embedding distance as a staleness signal: claimed only if AUROC(time and distance) minus AUROC(time) has a lower
   confidence bound above zero on the reporting half and on each PulseDB test set, and the distance keeps an AUROC above
   0.55 within elapsed-time quintiles. The risk head and the conformal coverage are reported whatever the outcome.
4. Encoders: the graph is called better than a baseline only if the lower confidence bound of (baseline error minus graph
   error) is above zero at two or more schedules on the reporting half and on CalFree; worse if the upper bound is below
   zero under the same rule; otherwise comparable.
5. Ablations (seed 0 against the main model's seed 0, same rule, reporting half and CalFree; Auricle reported): no claim
   for a component that fails the rule; all ablations are reported.
6. Secondary estimator: called better than the model's own gate only if the lower confidence bound of (fused error minus
   secondary error) is above zero at two or more schedules on the reporting half and on CalFree. The main claims use the
   model's own gate.
7. Robustness: the graph is called more robust than a baseline only if the lower confidence bound of (baseline increase
   minus graph increase) is above zero for both artefact types at both levels with a reading every 30 min, on the
   reporting half and on CalFree. The two selection ablations under the same comparison show which part of the design
   gives the robustness (descriptive). Auricle exercise segments serve as the real-world check and are reported whatever
   the outcome.
8. Real cuff readings: a gain over the last cuff reading is claimed only where its lower confidence bound is above zero.

## 10. Exploratory analyses

Infusion rates of anaesthetic and vasoactive drugs and anaesthesia depth (BIS, MAC) from the linked VitalDB cases are
related to the remaining error as an explanation of where it comes from. These data are not model inputs, because a
cuffless device would not have them. Results are labelled exploratory.

## 11. Reporting and deviations

Every pre-specified result is reported whatever its direction. Any deviation from this protocol is reported with its
reason. No claim is made that a method is the first of its kind.
