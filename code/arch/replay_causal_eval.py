"""Score a frozen model on the causally rebuilt packets (causal_packets.py), with the unchanged evaluator.

Only the packet directories and the output directories differ from protocol_eval.py; the fitted selection-half
artefacts of the frozen device (secondary gate, risk head, conformal bins) are copied unchanged, so the replay tests
the frozen device with causal input preparation. Results go to reports/protocol_causal and runs/eval_causal; no
original result file is touched.
Usage: python replay_causal_eval.py --model f_graph_s0 --split calfree   (same arguments as protocol_eval.py)
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402

T.PK = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "packets_causal")
T.MIMIC_PK = os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "packets_causal")
import protocol_eval as P  # noqa: E402

if os.environ.get("REPLAY_DELTAS"):
    # subset of schedules, e.g. "single,60,120" (used for MIMIC-III, where the short schedules take many hours)
    P.DELTAS = [None if x == "single" else int(x) for x in os.environ["REPLAY_DELTAS"].split(",")]
P.OUT_DIR = os.path.join(T.HERE, "reports", "protocol_causal")
P.WIN_DIR = os.path.join(T.RUNS, "eval_causal")
os.makedirs(P.WIN_DIR, exist_ok=True)
name = P.ARGV[P.ARGV.index("--model") + 1]
for f in (f"{name}_val_select_allsched.npz", f"{name}_val_select.npz"):
    src = os.path.join(T.RUNS, "eval", f)
    if os.path.exists(src) and not os.path.exists(os.path.join(P.WIN_DIR, f)):
        shutil.copyfile(src, os.path.join(P.WIN_DIR, f))
assert P.OUT_DIR != os.path.join(T.HERE, "reports", "protocol")
P.main()
