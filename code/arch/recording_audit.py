"""Audit of the recording rule (protocol deviation 4): which windows each subject contributes when the recording is
taken from the window numbers alone (rule used up to 2026-12-02) and when it is taken from the per-window recording
identifier (CaseID, code/arch/pulsedb_ids.py). A subject is affected if its analysed windows differ between the two.

Also checks the identifier files: one per subject with packets, same windows in the same order as the converted file,
each identifier in one contiguous run, and window numbers increasing within each run.

Output: reports/recording_audit.json; per split: included subjects under each rule, affected subjects, windows.
Usage: python -I code/arch/recording_audit.py [vitaldb] [mimic]      (default: both; results are merged into the file)
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402

N_MIN = T.N_CAL + 10   # inclusion: at least 30 analysed windows (load_auricle, load_mimic and the test sets)


def old_record_ids(seq):
    seq = np.asarray(seq)
    if np.unique(seq).size == seq.size:
        return np.zeros(seq.size, int)
    return np.concatenate([[0], np.cumsum(np.diff(seq) < 0)])


def kept(base, rec):
    return base & (rec == np.bincount(rec).argmax())


def audit(pk_dir, raw_dir, ids_dir, role_of):
    out, checks = {}, {"subjects": 0, "missing_ids": [], "order_mismatch": [], "noncontiguous_case": [],
                       "seq_decrease_within_case": [], "multi_recording": 0}
    for f in sorted(glob.glob(os.path.join(pk_dir, "*.npz"))):
        sid = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=False)
        usable = z["beat_mask"].astype(bool) & (z["q_ecg"].astype(bool) | z["q_ppg"].astype(bool))
        base = z["include"].astype(bool) & usable.any(1)
        seq = np.load(os.path.join(raw_dir, sid + ".npz"))["seq"]
        checks["subjects"] += 1
        p = os.path.join(ids_dir, sid + ".npz")
        if not os.path.exists(p):
            checks["missing_ids"].append(sid)
            continue
        ids = np.load(p)
        if not np.array_equal(ids["seq"], seq.astype(np.int64)):
            checks["order_mismatch"].append(sid)
            continue
        case = ids["case"]
        starts = np.r_[True, case[1:] != case[:-1]]
        if np.unique(case[starts]).size != starts.sum():
            checks["noncontiguous_case"].append(sid)
        if ((np.diff(seq) < 0) & (case[1:] == case[:-1])).any():
            checks["seq_decrease_within_case"].append(sid)
        new_rec = T.record_ids(seq, case)
        checks["multi_recording"] += int(new_rec.max() > 0)
        k_old, k_new = kept(base, old_record_ids(seq)), kept(base, T.record_ids(seq, case))
        role = role_of(sid)
        r = out.setdefault(role, {"incl_old": 0, "incl_new": 0, "windows_old": 0, "windows_new": 0,
                                  "affected": [], "dropped": [], "added": []})
        inc_old, inc_new = k_old.sum() >= N_MIN, k_new.sum() >= N_MIN
        r["incl_old"] += int(inc_old)
        r["incl_new"] += int(inc_new)
        r["windows_old"] += int(k_old.sum()) if inc_old else 0
        r["windows_new"] += int(k_new.sum()) if inc_new else 0
        if (inc_old or inc_new) and not np.array_equal(k_old, k_new):
            r["affected"].append([sid, int(k_old.sum()), int(k_new.sum()), int((k_old & k_new).sum())])
            if inc_old and not inc_new:
                r["dropped"].append(sid)
            if inc_new and not inc_old:
                r["added"].append(sid)
    return out, checks


def main():
    roles = json.load(open(os.path.join(T.RAW, "v1_roles.json")))
    sel, rep = T.val_halves()

    def vital_role(sid):
        r = roles.get(sid, {}).get("role", "?")
        if r == "validation":
            return "val_select" if sid in sel else "val_report"
        return r
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reports",
                       "recording_audit.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    which = sys.argv[1:] or ["vitaldb", "mimic"]
    for name, pk, raw, ids, role_of in (("vitaldb", T.PK, T.RAW, T.IDS, vital_role),
                                         ("mimic", T.MIMIC_PK, T.MIMIC_RAW, T.MIMIC_IDS, lambda s: "mimic")):
        if name not in which:
            continue
        splits, checks = audit(pk, raw, ids, role_of)
        res[name] = {"checks": checks, "splits": splits}
        print(f"== {name}: subjects {checks['subjects']}, missing ids {len(checks['missing_ids'])}, order mismatch "
              f"{len(checks['order_mismatch'])}, non-contiguous identifier {len(checks['noncontiguous_case'])}, window "
              f"number decrease within an identifier {len(checks['seq_decrease_within_case'])}, subjects with more "
              f"than one recording {checks['multi_recording']}")
        for sp, r in sorted(splits.items()):
            aw = sum(a[1] for a in r["affected"])
            print(f"   {sp:11s} included {r['incl_old']:5d} -> {r['incl_new']:5d} | windows {r['windows_old']:8d} -> "
                  f"{r['windows_new']:8d} | affected subjects {len(r['affected']):4d} (their windows before {aw}) | "
                  f"dropped {len(r['dropped'])} added {len(r['added'])}")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
