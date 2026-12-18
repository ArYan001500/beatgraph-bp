"""PulseDB v2 converter (any part: VitalDB or MIMIC). Reads the split zip directly from the drive and keeps, per
subject, one .npz with: window start time T, ECG_Record and PPG_Record (raw amplitude) as float16, SegSBP/SegDBP
labels, MAP from ABP_Raw, window number (WinSeqID), IncludeFlag and demographics.

The reading logic is the one used for the VitalDB part of this study (identical fields, types and error handling),
with the source and output given as arguments. Entries that fail the zip CRC check or have an unusual layout are
logged and skipped, as for VitalDB.

Usage: python pulsedb_convert.py --src "<BP_DATA>/download/PulseDB_MIMIC.zip.0*" --out "<BP_DATA>/mimic/extracted"
       [--limit 20]
"""
import argparse
import glob
import io
import json
import os
import tempfile
import time
import zipfile

import h5py
import numpy as np


class Joined(io.RawIOBase):
    """Seekable view over the raw-split zip parts."""

    def __init__(self, parts):
        self.parts, self.sizes = parts, [os.path.getsize(p) for p in parts]
        self.total, self.pos, self.fh = sum(self.sizes), 0, {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else (self.pos + o if w == 1 else self.total + o)
        return self.pos

    def readinto(self, b):
        n, out, p = len(b), 0, self.pos
        while out < n and p < self.total:
            i, off = 0, p
            while off >= self.sizes[i]:
                off -= self.sizes[i]
                i += 1
            f = self.fh.get(i) or open(self.parts[i], "rb")
            self.fh[i] = f
            f.seek(off)
            chunk = f.read(min(n - out, self.sizes[i] - off))
            b[out:out + len(chunk)] = chunk
            out += len(chunk)
            p += len(chunk)
        self.pos = p
        return out


def read_subject(path):
    with h5py.File(path, "r") as f:
        g = f["Subj_Wins"]
        if h5py.check_dtype(ref=g["T"].dtype) is None:
            # a subject with a single window: the fields are stored directly, not as references
            n = 1

            def arr(k, i):
                return np.array(g[k]).ravel()
        else:
            n = g["T"].shape[1]

            def arr(k, i):
                return np.array(f[g[k][0, i]]).ravel()

        def scalar(k):
            if k not in g:               # e.g. BMI, which the MIMIC part does not provide
                return np.full(n, np.nan)
            return np.array([arr(k, i)[0] if arr(k, i).size else np.nan for i in range(n)], dtype=np.float64)

        def text(k):
            v = arr(k, 0)
            return "".join(chr(int(c)) for c in v) if v.dtype != np.float64 or v.size > 1 else str(v[0])

        out = dict(T=np.array([arr("T", i)[0] for i in range(n)]),
                   ecg=np.stack([arr("ECG_Record", i) for i in range(n)]).astype(np.float16),
                   ppg=np.stack([arr("PPG_Record", i) for i in range(n)]).astype(np.float16),
                   sbp=scalar("SegSBP").astype(np.float32), dbp=scalar("SegDBP").astype(np.float32),
                   map=np.array([arr("ABP_Raw", i).mean() for i in range(n)], dtype=np.float32),
                   seq=scalar("WinSeqID").astype(np.int32), include=scalar("IncludeFlag").astype(np.int8),
                   age=scalar("Age")[:1], bmi=scalar("BMI")[:1])
        try:
            out["gender"] = np.array([text("Gender")])
        except Exception:
            out["gender"] = np.array(["?"])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="glob of the split zip parts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0, help="this process converts subject files shard, shard+n, ...")
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts = sorted(glob.glob(a.src))
    z = zipfile.ZipFile(io.BufferedReader(Joined(parts), 1 << 20))
    infos = [i for i in z.infolist() if i.filename.endswith(".mat")]
    if a.limit:
        infos = infos[:a.limit]
    infos = infos[a.shard::a.nshards]
    print(f"{len(parts)} parts, {len(infos)} subject files (shard {a.shard} of {a.nshards})", flush=True)
    t0, raw, done, wins, skipped = time.time(), 0, 0, 0, []
    for info in infos:
        name = os.path.basename(info.filename)[:-4]
        dst = os.path.join(a.out, name + ".npz")
        if os.path.exists(dst):
            continue
        try:
            data = z.read(info)          # zipfile checks the CRC; damaged entries raise
        except Exception as e:
            skipped.append((name, str(e)[:60]))
            continue
        with tempfile.NamedTemporaryFile(suffix=".mat", delete=False, dir=a.out) as tmp:
            tmp.write(data)
        del data
        try:
            np.savez(dst, **read_subject(tmp.name))
        except Exception as e:           # unusual layout: log and move on
            skipped.append((name, "read: " + str(e)[:80]))
            continue
        finally:
            for _ in range(5):
                try:
                    os.remove(tmp.name)
                    break
                except PermissionError:
                    time.sleep(1)
        raw += info.file_size
        done += 1
        wins += int(np.load(dst)["T"].size)
        if done % 10 == 0 or done == len(infos):
            print(f"{done}/{len(infos)} subjects, {wins} windows, {time.time() - t0:.0f} s", flush=True)
    outsz = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out) if f.endswith(".npz"))
    print(json.dumps({"subjects": done, "windows": wins, "seconds": round(time.time() - t0, 1),
                      "raw_GB": round(raw / 1e9, 3), "out_GB": round(outsz / 1e9, 3), "skipped": skipped}))


if __name__ == "__main__":
    main()
