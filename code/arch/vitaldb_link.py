"""Link PulseDB v2 (VitalDB part) subject files to the VitalDB clinical table.

The PulseDB file number is checked against the VitalDB `subjectid`; a link is accepted when age and sex agree exactly
and BMI agrees within 0.15 kg/m2. A subject with several VitalDB cases (reoperations) is linked to a case only when
exactly one case agrees. Writes the subject-to-case table next to the clinical file and a summary to reports/.
Usage: python vitaldb_link.py --clinical <BP_DATA>/pulsedb_v2/vitaldb_clinical/clinical_data.csv
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "extracted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clinical", required=True)
    a = ap.parse_args()
    cl = pd.read_csv(a.clinical)
    cl["age"] = pd.to_numeric(cl["age"], errors="coerce")   # stored as text in the clinical table
    rows, n_cases = [], []
    for f in sorted(glob.glob(os.path.join(RAW, "p*.npz"))):
        sid = os.path.basename(f)[:-4]
        num = int(sid[1:])
        z = np.load(f, allow_pickle=False)
        age = float(z["age"][0]) if z["age"].size else np.nan
        bmi = float(z["bmi"][0]) if z["bmi"].size else np.nan
        sex = str(z["gender"][0]).upper() if z["gender"].size else ""
        cand = cl[cl["subjectid"] == num]
        n_cases.append(len(cand))
        ok = cand[(cand["age"] == age) & (cand["sex"].astype(str).str.upper() == sex) & ((cand["bmi"] - bmi).abs() <= 0.15)]
        rows.append({"subject": sid, "subjectid": num, "n_cases_for_subjectid": len(cand), "n_matching_cases": len(ok),
                     "caseid": int(ok["caseid"].iloc[0]) if len(ok) == 1 else -1, "age": age, "sex": sex, "bmi": bmi})
    df = pd.DataFrame(rows)
    out_map = os.path.join(os.path.dirname(a.clinical), "pulsedb_to_vitaldb.csv")
    df.to_csv(out_map, index=False)
    # control: the same check against a shifted number (should almost never match by chance)
    ctrl = 0
    for r in rows:
        cand = cl[cl["subjectid"] == r["subjectid"] + 1]
        ctrl += int(((cand["age"] == r["age"]) & (cand["sex"].astype(str).str.upper() == r["sex"]) & ((cand["bmi"] - r["bmi"]).abs() <= 0.15)).any())
    summ = {"subject_files": len(df), "subjectid_found": int((df["n_cases_for_subjectid"] > 0).sum()),
            "linked_to_one_case": int((df["caseid"] > 0).sum()),
            "several_cases_match": int((df["n_matching_cases"] > 1).sum()), "no_case_matches": int((df["n_matching_cases"] == 0).sum()),
            "subjects_with_several_cases": int((df["n_cases_for_subjectid"] > 1).sum()),
            "control_shifted_id_matches": ctrl}
    with open(os.path.join(HERE, "reports", "vitaldb_link_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
