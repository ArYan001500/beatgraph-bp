# Beat-Level Graph Estimation for Calibrated Cuffless Blood Pressure Measurement Under Signal Degradation and Across Settings

Code for the paper of the same title. The estimator, BeatGraph-BP, builds a graph whose nodes are the heartbeats of each
sensor (ECG and PPG), selects the beats it uses, and corrects its estimate with occasional cuff readings. The
repository holds the data preparation, the estimator and five baselines, the pre-specified evaluation protocol, the
post hoc analyses, the on-device measurements and the FPGA implementation.

Aryan Ashoori · [ORCID](https://orcid.org/0009-0001-2226-3894) · aryanashoori0@gmail.com

Citation: details will be added when the paper is published.

## Quick start

Python 3.14, Windows or Linux. Training uses a CUDA GPU when one is available. `git` must be installed.

```console
python -m pip install -r requirements.txt
python download_data.py --parts pulsedb_vitaldb,auricle,third_party,vitaldb_clinical
python run_all.py --quick
```

`--quick` trains every model of the study for 300 steps on 36 VitalDB subjects (`metadata/quick_subjects.txt`) and
runs the evaluation, comparison, post hoc and fixed-point steps on them and on Auricle. It checks that the whole
pipeline runs on your machine. Its numbers come from short training on few subjects, so they are not the numbers of
the paper.

| Run | Command | What it does | Run time | Download |
|---|---|---|---|---|
| Quick | `python run_all.py --quick` | All models, short training, 36 VitalDB subjects and Auricle; pilots, MIMIC-III, tables and figures skipped | about 1.5 h on an RTX 4060 laptop GPU (measured), plus download and conversion of the VitalDB part | PulseDB VitalDB part, Auricle |
| Full | `python run_all.py` | The study: preparation, pilots P1 to P4, 29 training runs, evaluation on all splits, comparisons, post hoc analyses, fixed-point checks, tables and figures | about 10 to 12 days on one GPU (estimate; see below) | add the MIMIC-III part, about 245 GB |
| Device | `python run_all.py --stages device` | Latency, memory and energy on a Raspberry Pi 4 | about 1 day (estimate) | none |
| FPGA | `python run_all.py --stages fpga_hls` | C simulation, synthesis, implementation and the ZedBoard run | about 1 to 2 days (estimate) | none |

Measured times of single steps in the study (same GPU): one graph model trains in about 68 min (14 such runs), one
published encoder in 38 to 53 min (12 runs), the trees in about 4 min. One evaluation on the 1,909 MIMIC-III subjects
takes about 9.5 h, and the full run has about 20 of them, which is most of the total. Evaluations on the VitalDB splits
take about 15 min each.

Both scripts can be stopped and started again; finished steps are skipped. `python run_all.py --dry-run` lists every
step with its command. `--keep-going` continues after a failed step and lists the failures at the end. Logs go to
`<data>/logs`, results to `reports/`. `BP_DATA` sets the data folder (default `./data`).

Before the full run, delete the quick results: `reports/`, `<data>/pulsedb_v2/packets` and `<data>/pulsedb_v2/runs`.
`run_all.py` refuses to start a full run while `reports/` holds a quick run.

## Full run, step by step

1. Download all data: `python download_data.py`. This adds the MIMIC-III part of PulseDB (16 files, about 245 GB);
   the download resumes where it stopped and checks each file against the SHA-1 published by PulseDB.
2. Run `python run_all.py`. MIMIC-III is converted, evaluated and compared together with the other splits. The
   stage `pilots` repeats the pilot runs P1 to P4, which chose the settings before the protocol was frozen. They use
   300 training subjects and the validation subjects only, and take about 5 h (estimate).
3. The tables and figures are made at the end of the run (stage `tables`). They need the results of all earlier
   stages, so run this stage last, or alone with `python run_all.py --stages tables`.

## Hardware stages

`device`: copy the repository and the files listed in `code/arch/cost_eval.py` to a Raspberry Pi 4, set `BENCH_DATA`
to the copied folder, and run `python run_all.py --stages device` there. The results are written to
`<BENCH_DATA>/out`; copy that folder to `reports/cost/pi4` on the main computer before the `tables` stage.

`fpga_hls`: install AMD Vitis and Vivado 2025.2, set `AMD_TOOLS` to their folder and `HLS_BUILD` to a build folder
whose path has no spaces, then run `python run_all.py --stages fpga_hls`. The last step programs a ZedBoard over JTAG.
The plans of the FPGA checks and their hashes are in `protocol/fpga/`. The figure of the board run is made by the
`tables` stage after this stage.

## Data

All data are public. `download_data.py` fetches them from the sources below; they are not redistributed here. Use
them under their own licenses and cite them.

| Data | Source | License |
|---|---|---|
| PulseDB v2, VitalDB part | https://github.com/pulselabteam/PulseDB | CC BY-NC-SA 4.0 (data derived from VitalDB) |
| PulseDB v2, MIMIC-III part | https://github.com/pulselabteam/PulseDB | ODbL 1.0, contents under DbCL 1.0 (data derived from the MIMIC-III Waveform Database Matched Subset) |
| Auricle v1.0.0 | https://doi.org/10.13026/swme-vp69 (PhysioNet, open access) | ODC-By 1.0 |
| VitalDB clinical table and monitor tracks | https://vitaldb.net (open API) | CC BY 4.0, under the VitalDB data use agreement |

When you use these data, cite them as their providers ask:

- W. Wang, P. Mohseni, K. L. Kilgore, and L. Najafizadeh, "PulseDB: A large, cleaned dataset based on MIMIC-III
  and VitalDB for benchmarking cuff-less blood pressure estimation methods," *Front. Digit. Health*, vol. 4,
  1090854, 2023, doi: 10.3389/fdgth.2022.1090854.
- H.-C. Lee, Y. Park, S. B. Yoon, S. M. Yang, D. Park, and C.-W. Jung, "VitalDB, a high-fidelity multi-parameter
  vital signs database in surgical patients," *Sci. Data*, vol. 9, no. 1, 279, 2022, doi: 10.1038/s41597-022-01411-5.
- B. Moody, G. Moody, M. Villarroel, G. D. Clifford, and I. Silva, "MIMIC-III Waveform Database Matched Subset
  (version 1.0)," PhysioNet, 2020, doi: 10.13026/c2294b.
- A. E. W. Johnson et al., "MIMIC-III, a freely accessible critical care database," *Sci. Data*, vol. 3, 160035,
  2016, doi: 10.1038/sdata.2016.35.
- K. Christofferson et al., "Auricle: A Multimodal Wearable Sensing Dataset for Cardiovascular and Hemodynamic
  Assessment (version 1.0.0)," PhysioNet, 2026, doi: 10.13026/swme-vp69.
- T. Pollard et al., "PhysioNet as a global platform for biomedical research," *Nature Health*, vol. 1, no. 8,
  pp. 792-795, 2026, doi: 10.1038/s44360-026-00096-z.

`metadata/v1_roles.json` assigns each PulseDB VitalDB subject to its role (training, validation, CalFree, AAMI or
remaining), as fixed in the protocol. It is derived from the subset information files of PulseDB and is therefore
shared under CC BY-NC-SA 4.0, like `metadata/quick_subjects.txt`. `metadata/pi4.png` is a photo of the authors'
board.

## Protocol and hashes

`protocol/` holds the protocol and its amendment, each hashed before the run it governs (the full run and the
MIMIC-III evaluation), the record of deviations, and the plans of the FPGA checks with their hashes.

| File | SHA-256 |
|---|---|
| protocol/protocol_full_run.md | 5e4f36855282404a925b004ed8c1e95805dd8724109a0577ce8f790932b471b0 |
| protocol/protocol_amendment_1_mimic.md | c4d56228a0a830e139bef60507cf2d5241e244ba052b29d755a66f00f227828c |

`SHA256SUMS.txt` lists the SHA-256 of every file in this repository (`sha256sum -c SHA256SUMS.txt`). The scripts are
those of the study; only their data and tool folders were made configurable (`BP_DATA`, `AMD_TOOLS`).

## Contents

- `download_data.py`: downloads the data and the third-party code and checks their hashes.
- `run_all.py`: runs the study in order, with the commands of the original runs.
- `code/arch/`: data preparation, estimator, baselines, evaluation, analyses, device tests, tables and figures.
- `code/hls/`: the FPGA kernels (C++) and the scripts for simulation, synthesis, implementation and the board run.
- `protocol/`: protocol, amendment, deviations and FPGA plans.
- `metadata/`: subject roles, the subject list of the quick run, and the photo of the board used in Fig. 1(a).

## Third-party code

`download_data.py` fetches this code and these weights; they are not redistributed here.

- XResNet1d from ppg-ood-generalization, GPL-3.0: https://github.com/AI4HealthUOL/ppg-ood-generalization.
  M. Moulaeifard, P. H. Charlton, and N. Strodthoff, "Generalizable deep learning for photoplethysmography-based
  blood pressure estimation: A benchmarking study," *Mach. Learn.: Health*, vol. 1, 010501, 2025,
  doi: 10.1088/3049-477X/ae01a8.
- PaPaGei, BSD-3-Clause: https://github.com/Nokia-Bell-Labs/papagei-foundation-model. PaPaGei-S weights: Zenodo,
  doi: 10.5281/zenodo.13983110 (open access; the record states no separate license). A. Pillai, D. Spathis,
  F. Kawsar, and M. Malekzadeh, "PaPaGei: Open foundation models for optical physiological signals," in
  *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025.

## License

Code: GPL-3.0 (see `LICENSE`), because the baselines use GPL-3.0 code. The files in `metadata/` derived from PulseDB:
CC BY-NC-SA 4.0. The data and the third-party code keep their own licenses, listed above.
