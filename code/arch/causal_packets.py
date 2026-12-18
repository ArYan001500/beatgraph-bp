"""Causal replay of the packet builder (response to review).

The frozen builder (pulsedb_packets.build_packets) sets three person-level references from data that a device would
not have at the first reading: the ECG polarity (all windows of the file), the PPG polarity and typical R-to-upstroke
lag (first 30 windows of the file) and the packet size reference (first 20 windows of the file). This script rebuilds
the packets of test persons with all three references taken only from the calibration windows of the first reading
(the analysed windows in the first 60 s of the analysed recording, as in the evaluation protocol). If these windows
hold fewer than 10 R-to-PPG segments, later analysed windows are added in time order until 10 are reached (counted
and reported). Everything else is the unchanged builder code: its source is copied and only the three reference
lines are replaced, with an assertion that each replacement happened exactly once.
The analysed windows are those of the frozen evaluation (train.Subject on the stored packets). The rebuilt files keep
every other field of the stored packet file. The frozen models are then scored on the rebuilt packets
(replay_causal_eval.py); nothing is retrained.
Usage: python causal_packets.py vitaldb|auricle|mimic <out_dir> [workers]
"""
import inspect
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pulsedb_packets as PP  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROT = os.path.join(HERE, "reports", "protocol")

_src = inspect.getsource(PP.build_packets)
for a, b in [("def build_packets(ecg_raw, ppg_raw, T):", "def build_packets_causal(ecg_raw, ppg_raw, T, REF, REF_LAG):"),
             ("if np.median(-ecg_f.min(1)) > np.median(ecg_f.max(1)):",
              "if np.median(-ecg_f[REF].min(1)) > np.median(ecg_f[REF].max(1)):"),
             ("for w in order[:30] for i in peaks[w]", "for w in REF_LAG for i in peaks[w]"),
             ("cal = order[:20]", "cal = REF")]:
    assert _src.count(a) == 1, a
    _src = _src.replace(a, b)
_ns = dict(vars(PP))
exec(compile(_src, "<build_packets_causal>", "exec"), _ns)
build_packets_causal = _ns["build_packets_causal"]

SETS = {
    "vitaldb": dict(pk=os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "packets"), raw=os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "extracted"), ids=os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "ids"),
                    splits=["val_report", "calfree", "aami", "unused"]),
    "auricle": dict(pk=os.path.join(os.environ.get("BP_DATA", "data"), "auricle", "derived", "packets_pulsedb_format"),
                    raw=os.path.join(os.environ.get("BP_DATA", "data"), "auricle", "derived", "packets_pulsedb_format", "raw125"), ids=None, splits=["auricle"]),
    "mimic": dict(pk=os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "packets"), raw=os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "extracted"), ids=os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "ids"),
                  splits=["mimic"]),
}


def refs_for(sid, cfg):
    """Reference windows (polarity and size) and lag windows of one person, from the clean stored data."""
    import train as T
    src_pk = os.path.join(cfg["pk"], sid + ".npz")
    s = T.Subject(src_pk, raw_dir=cfg["raw"], ids_dir=cfg["ids"])
    Tall = np.load(src_pk, allow_pickle=False)["T"].astype(np.float64)
    ecg = np.load(os.path.join(cfg["raw"], sid + ".npz"))["ecg"]
    keep = s.keep_idx[np.argsort(Tall[s.keep_idx])]
    t0 = Tall[keep[0]]
    ref = keep[Tall[keep] < t0 + 60.0]
    ecg_f = PP.bp(np.nan_to_num(np.asarray(ecg, np.float32)), 0.5, 40.0)
    if np.median(-ecg_f[ref].min(1)) > np.median(ecg_f[ref].max(1)):
        ecg_f = -ecg_f
    n = ecg_f.shape[1]
    ref_lag, nseg, extended = [], 0, 0
    for k, w in enumerate(keep):
        if k >= ref.size and nseg >= 10:
            break
        if k >= ref.size:
            extended += 1
        try:
            pk = np.asarray(PP.ecg_rpeaks(ecg_f[w], PP.FS), int)
        except Exception:
            pk = np.zeros(0, int)
        nseg += int(np.sum(pk + 190 <= n))
        ref_lag.append(int(w))
    return ref, np.array(ref_lag), extended


def one(job):
    sid, cfg, out_dir = job
    import train as T
    dst = os.path.join(out_dir, sid + ".npz")
    if os.path.exists(dst):
        return sid, "cached", None
    src_pk = os.path.join(cfg["pk"], sid + ".npz")
    s = T.Subject(src_pk, raw_dir=cfg["raw"], ids_dir=cfg["ids"])
    z = dict(np.load(src_pk, allow_pickle=False))
    r = np.load(os.path.join(cfg["raw"], sid + ".npz"))
    ecg, ppg = r["ecg"], r["ppg"]
    Tall = z["T"].astype(np.float64)
    keep = s.keep_idx[np.argsort(Tall[s.keep_idx])]
    t0 = Tall[keep[0]]
    ref = keep[Tall[keep] < t0 + 60.0]
    # R-to-PPG segments available in the reference windows; extend in time order until at least 10
    ecg_f = PP.bp(np.nan_to_num(np.asarray(ecg, np.float32)), 0.5, 40.0)
    if np.median(-ecg_f[ref].min(1)) > np.median(ecg_f[ref].max(1)):
        ecg_f = -ecg_f
    n = ecg_f.shape[1]
    ref_lag, nseg, extended = [], 0, 0
    for k, w in enumerate(keep):
        if k >= ref.size and nseg >= 10:
            break
        if k >= ref.size:
            extended += 1
        try:
            pk = np.asarray(PP.ecg_rpeaks(ecg_f[w], PP.FS), int)
        except Exception:
            pk = np.zeros(0, int)
        nseg += int(np.sum(pk + 190 <= n))
        ref_lag.append(int(w))
    arr, lag0 = build_packets_causal(ecg, ppg, Tall, ref, np.array(ref_lag))
    z.update(arr)
    z["lag0_ms"] = np.array(lag0 * 1000.0 / PP.FS)
    np.savez_compressed(dst, **z)
    return sid, "ok", {"ref_windows": int(ref.size), "lag_windows": len(ref_lag), "extended": extended,
                       "lag_old_ms": float(np.load(src_pk)["lag0_ms"]), "lag_new_ms": float(lag0 * 1000.0 / PP.FS)}


def main():
    which, out_dir = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    cfg = SETS[which]
    os.makedirs(out_dir, exist_ok=True)
    sids = []
    for sp in cfg["splits"]:
        sids += json.load(open(os.path.join(PROT, f"f_graph_s0_{sp}.json")))["per_subject"]["single"]["sid"]
    log = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (sid, st, info) in enumerate(ex.map(one, [(x, cfg, out_dir) for x in sids], chunksize=2)):
            log[sid] = info
            if i % 100 == 0:
                print(i, sid, st, info, flush=True)
    json.dump(log, open(os.path.join(out_dir, f"_log_{which}.json"), "w"), indent=0)
    ok = [v for v in log.values() if v]
    print("done", len(sids), "rebuilt", len(ok), "extended", sum(v["extended"] > 0 for v in ok), flush=True)


if __name__ == "__main__":
    main()
