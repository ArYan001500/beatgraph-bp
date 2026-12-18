# Deviations from the pre-specified protocol and amendments

Protocol: `reports/protocol_full_run.md` (SHA-256 5E4F36855282404A925B004ED8C1E95805DD8724109A0577CE8F790932B471B0).

1. **ppg-only ablation: numerical fix and re-run (2026-12-02).**
   - **Failure.** Training diverged to NaN from step 200. 3,400 usable windows (0.24%, in 84 persons) have no valid PPG beat; they are kept because of a valid ECG beat. In a single-sensor model such a window has no valid level, so the level softmax ran over -inf only.
   - **Fix.** `model.py` gives such a window zero level weights (h = 0) instead of NaN. Windows with at least one valid level are computed exactly as before.
   - **Check.** The main model reproduced its stored per-person results exactly (first three val_report persons, fused SBP MAE).
   - **Re-run.** The ablation was retrained from scratch with the protocol's command line, then evaluated and compared as specified. The NaN outputs are kept in `C:\PulseDB_v2\runs\superseded_ppgonly_nan_20261201`.
   - **Partial run.** A re-run cancelled on 2026-12-02 at 01:50 is kept in `C:\PulseDB_v2\runs\superseded_ppgonly_cancelled_20261202`. It was not resumed.
2. **Scheduling (no effect on results).** Lane C was started on 2026-12-01 at 22:50, while Lane A was finishing. By then, every input Lane C needs already existed. Lane A ran only the AnesthNet context and the cuff-error-5 evaluations after that time, and Lane C uses neither.
3. **Amendment 1: second external test set (MIMIC-III part of PulseDB v2).**
   - File: `reports/protocol_amendment_1_mimic.md`, SHA-256 C4D56228A0A830E139BEF60507CF2D5241E244BA052B29D755A66F00F227828C.
   - Hashed on 2026-12-02 at 17:40:06, before any model was evaluated on MIMIC.
4. **Recording rule: windows of different recordings were joined into one time axis (found and fixed on 2026-12-02).**
   - **Error.** The protocol uses only the longest consecutive recording of each person (Section 1; amendment 1, Section 1). The code started a new recording only where the window number (WinSeqID) decreases, and treated a file with unique window numbers as one recording. Window numbers of two recordings need not collide. In such files two recordings were joined into one time axis: two surgical cases in VitalDB (for example p001877: cases c1002 and c2533), or two MIMIC waveform records days apart (for example p010774: records of 2141-03-14 and 2141-03-21).
   - **How it was found.** While checking why 82 MIMIC files had failed to convert, the time stamps were audited. Some MIMIC subjects showed backward jumps in time stamp within what the code treated as one recording. The error was found from the data structure, before any complete MIMIC result existed.
   - **Fix.** The per-window recording identifier (CaseID) is read from the PulseDB source files (`code/arch/pulsedb_ids.py`). A recording is a run of windows with the same identifier (`train.record_ids`). For every subject, the identifier file lists the same windows in the same order as the converted file; any mismatch stops loading.
   - **Checks** (`code/arch/recording_audit.py`, `reports/recording_audit.json`). MIMIC: identifiers were found for all 2,399 subjects with packets. In every subject, each identifier forms one contiguous run with increasing window numbers. 854 subjects hold more than one recording.
   - **Effect on MIMIC.** 57 included subjects changed (28,224 windows before the fix). 8 of them now fall below 30 windows and are excluded. The primary MIMIC set is 1,909 subjects with 2,719,907 windows (1,917 subjects and 2,720,918 windows under the old rule).
   - **Effect on VitalDB.** Identifiers were found for all 2,834 subjects with packets, and the same checks passed. 71 subjects hold more than one recording. Under the fixed rule:
     - **No change** in the validation selection half, the reporting half, CalFree or AAMI. The recording split differs for no subject of these sets, even counting all windows. Every result on these sets, including the derived artefact and acquisition sets, is unchanged.
     - **unused:** 10 included subjects changed (2,121 windows before), and 1 of them falls below 30 windows. The set is 980 subjects with 211,671 windows (981 and 211,952 before). Every analysis of this split was repeated with the fixed rule: the evaluations of all 18 models, the comparisons, the AnesthNet context, the real-cuff alignment and evaluations, and the exploratory ESH check. Superseded outputs: `C:\PulseDB_v2\runs\superseded_unused_recording_rule_20261202`.
     - **Training (fitting role):** 3 included subjects changed. The analysed windows differ by 43 of 873,616, and the time order differs within these 3 subjects (1,757 windows). The models were not retrained.
   - **Damaged source entries.** 11 VitalDB subject files fail the zip CRC check. They were never converted and are in no set.
   - **Time axis.** Within a recording, T = 10 s × (WinSeqID - 1) plus 1 or 2 samples, in both PulseDB parts. The SBP difference between two windows grows steadily with their time distance (MIMIC median 1.86 mmHg at 10 s, 3.95 at 5 min, 6.62 at 30 min, 9.73 at 2 h), so the time axis is consistent.
   - **First MIMIC evaluation, stopped.** The evaluation started at 19:03 (graph seeds 0-2, run in parallel) was stopped at 22:14 when the error was found. Results by then, graph, SBP gain over the last reading [95% CI], mmHg (seeds 0, 1, 2):
     - single reading: 2.90 [2.48, 3.36], 2.93 [2.49, 3.39], 3.27 [2.87, 3.69];
     - every 5 min: -0.83 [-0.90, -0.76], -0.84 [-0.90, -0.77], -0.67 [-0.73, -0.61];
     - every 10 min: -0.56 [-0.64, -0.48], -0.57 [-0.65, -0.49], -0.41 [-0.49, -0.33].
     No other model and no other schedule had finished. These results are superseded and listed for completeness. Logs: `C:\PulseDB_v2\runs\superseded_mimic_merged_recordings_20261202`. The evaluation was then run again from the start, with the fixed rule and the same models, schedules and code otherwise.
   - **Single-window MIMIC files.** 82 subject files with a single window store their fields directly instead of as references, and the first conversion skipped them. The converter now reads both layouts, and all 2,423 files are converted. A subject with one window cannot pass the 30-window rule, so this does not change the analysis set.
5. **Evaluation runner (bookkeeping only; no effect on any number).** For the MIMIC set:
   - `protocol_eval.py` writes a restart file after each schedule, holding the outputs and the states of both random streams, and logs progress every 100 subjects.
   - MIMIC subjects keep their per-window arrays in memory only while in use (`train.Subject(lazy=True)`). Holding all of them would take about 13 GB per process.
   - The per-window outputs of a finished schedule are kept only in its restart file and are read back for the analyses after the last schedule, instead of being held in memory.
   - Evaluations run from a job queue (`code/arch/eval_queue.ps1`, job list `code/arch/queue_jobs.py`).
   - **Checks.** Outputs were identical to the frozen code (per-schedule results, per-person results and stored window files):
     - 7 Auricle persons, graph and tree models, also after a simulated crash and restart;
     - eager against lazy loading, on 7 MIMIC persons with the graph and the XResNet1d50 ECG+PPG models and a 2,000-window cache;
     - outputs kept in the restart files against outputs held in memory: 7 Auricle persons with the graph and tree models, also after a run stopped while its 3rd restart file was being written and then restarted, and 7 MIMIC persons with the graph model.
