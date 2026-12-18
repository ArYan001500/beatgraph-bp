"""Per-window recording identifiers of a PulseDB v2 part (CaseID, SegmentID, WinSeqID, first time stamp), read from
the split zip.

A subject file can hold windows from several recordings (VitalDB: several surgical cases; MIMIC: several waveform
records). WinSeqID counts 10-s windows from the start of each recording and the time stamp T restarts with it, so a
time axis is defined only within one recording. Window numbers of two recordings need not collide, so the recording
cannot always be recovered from WinSeqID alone; this script keeps CaseID for every window.

Output: one small file per subject, <out>/<id>.npz, with arrays case (str), seg, seq (int64) and t0 (float64, first
time stamp of the window), in the order of Subj_Wins, which is the window order of the files written by
pulsedb_convert.py. Subjects with a single window store their fields directly instead of as references; both
layouts are read.

Usage: python -I pulsedb_ids.py --src "<BP_DATA>/download/PulseDB_MIMIC.zip.0*" --out "<BP_DATA>/mimic/ids"
       [--shard 0 --nshards 6]
"""
import argparse
import glob
import io
import json
import os
import sys
import tempfile
import time
import zipfile

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pulsedb_convert import Joined  # noqa: E402


KEYS = ("CaseID", "SegmentID", "WinSeqID", "T")


def read_ids(path):
    with h5py.File(path, "r") as f:
        g = f["Subj_Wins"]
        if h5py.check_dtype(ref=g["T"].dtype) is None:      # single window: fields stored directly
            vals = {k: [np.array(g[k]).ravel()] for k in KEYS}
        else:                                                 # one reference per window, read in one call per field
            vals = {k: [np.array(f[r]).ravel() for r in g[k][0, :]] for k in KEYS}

    def first(k):
        return [v[0] if v.size else -1 for v in vals[k]]

    return dict(case=np.array(["".join(chr(int(c)) for c in v) for v in vals["CaseID"]]),
                seg=np.array(first("SegmentID"), dtype=np.int64), seq=np.array(first("WinSeqID"), dtype=np.int64),
                t0=np.array(first("T"), dtype=np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="glob of the split zip parts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts = sorted(glob.glob(a.src))
    z = zipfile.ZipFile(io.BufferedReader(Joined(parts), 1 << 20))
    infos = [i for i in z.infolist() if i.filename.endswith(".mat")][a.shard::a.nshards]
    print(f"{len(parts)} parts, {len(infos)} subject files (shard {a.shard} of {a.nshards})", flush=True)
    t0, done, wins, skipped = time.time(), 0, 0, []
    for info in infos:
        name = os.path.basename(info.filename)[:-4]
        dst = os.path.join(a.out, name + ".npz")
        if os.path.exists(dst):
            continue
        try:
            data = z.read(info)          # zipfile checks the CRC; damaged entries raise
        except Exception as e:
            skipped.append((name, str(e)[:80]))
            continue
        with tempfile.NamedTemporaryFile(suffix=".mat", delete=False, dir=a.out) as tmp:
            tmp.write(data)
        del data
        try:
            ids = read_ids(tmp.name)
        except Exception as e:
            skipped.append((name, "read: " + str(e)[:80]))
            continue
        finally:
            for _ in range(5):
                try:
                    os.remove(tmp.name)
                    break
                except PermissionError:
                    time.sleep(1)
        np.savez(dst + ".part.npz", **ids)
        os.replace(dst + ".part.npz", dst)
        done += 1
        wins += ids["seq"].size
        if done % 20 == 0:
            print(f"{done}/{len(infos)} subjects, {wins} windows, {time.time() - t0:.0f} s", flush=True)
    print(json.dumps({"subjects": done, "windows": wins, "seconds": round(time.time() - t0, 1), "skipped": skipped}))


if __name__ == "__main__":
    main()
