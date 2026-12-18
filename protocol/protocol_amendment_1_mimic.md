# Amendment 1 to the pre-specified protocol: a second external test set (MIMIC-III part of PulseDB v2)

Written on 2026-12-02, after the full run of `reports/protocol_full_run.md` was complete and before any model was
evaluated on any MIMIC data. At the time of writing, the MIMIC files were being converted
(`code/arch/pulsedb_convert.py`, the same reading logic as for the VitalDB part) and no MIMIC result of any model
existed. The SHA-256 hash of this file is reported in the paper together with the hash of the protocol.

**Reason.** The pre-specified external test set (Auricle) changes three things at once: the device, the reference
method (continuous finger pressure) and the population (volunteers performing manoeuvres). A second external test set
from another hospital, with the same kind of reference (intra-arterial pressure) and the same kind of signals (bedside
ECG and finger PPG), separates a change of hospital from a change of device and reference.

## 1. Data

- Source: PulseDB v2, MIMIC-III part (2,423 subject files, from the MIMIC-III matched waveform subset). Conversion:
  `code/arch/pulsedb_convert.py`. Packets: `pulsedb_packets.build_packets`, unchanged, as for Auricle.
- Inclusion: the same rules as for the PulseDB test sets.
  - Windows with IncludeFlag are used.
  - Only the longest consecutive recording of each subject is used.
  - A window is kept when at least one beat passes quality on some signal.
  - Subjects with fewer than 30 windows are excluded.
- All MIMIC subjects are external. No MIMIC data were used for training, selection, calibration or any setting of any
  model.
- **Primary MIMIC test set** ("mimic"): every subject that passes the inclusion rules.
- **Secondary subsets**, for comparison with published results only: the PulseDB MIMIC calibration-free and AAMI test
  subsets, defined by their official subject lists. They are used only if those lists are obtained from the PulseDB
  release; membership is fixed by the lists.
- Known differences, stated before any result:
  - Windows are sparser in time than in VitalDB (seen in the first converted subjects).
  - The ECG and PPG channels of MIMIC are not guaranteed to be synchronized. The packet builder estimates each subject's
    ECG-to-PPG lag from its first windows, exactly as for VitalDB.
  - MIMIC provides no BMI. No model uses it.

## 2. Models and evaluation

- **Models:** every model of the full run, with unchanged weights:
  - graph, seeds 0-2;
  - XResNet1d50 with PPG, seeds 0-2, and with ECG+PPG, seeds 0-2;
  - XResNet1d101, seeds 0-2;
  - PaPaGei, seeds 0-2;
  - trees, seeds 0-2.
  Ablations are not evaluated on MIMIC.
- **Evaluation:** `protocol_eval.py` is unchanged.
  - Schedules: a single reading, and a reading every 5, 10, 20, 30, 60 and 120 min.
  - The same estimators and outputs: gain over the last reading, break-even, gate, staleness and conformal coverage.
  - A new split name, "mimic", changes only where the packets are read.
- **Comparisons:** `compare_runs.py` for the graph against every baseline (three seeds each), plus the drift
  comparisons, as in Lane C.
- Real cuff readings are not available for MIMIC in this release and are not evaluated.

## 3. Claims (the rules of Section 9 of the protocol)

- **Rule 1** (gain over the last reading and break-even) is reported for MIMIC with confidence intervals.
- **Rule 4** (encoders) is reported for MIMIC under the same rule. As an external set, MIMIC is descriptive and does not
  change the pre-specified encoder claim, which rests on the reporting half and CalFree.
- **Comparisons with published MIMIC results** (for example DDCCR-Net, Table VI) are made only on the matching official
  subset and labelled as context, because the preprocessing differs.
- Every result of this amendment is reported whatever its direction. No setting, threshold or model is changed after
  MIMIC results are seen.

## 4. Order

1. Write and hash this amendment.
2. Finish the conversion and the packets.
3. Evaluate once.
4. Report.
