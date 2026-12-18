"""Download the public data and third-party code used in the study into the data folder (BP_DATA, default ./data).

Parts (all resumable; finished files are skipped):
  pulsedb_vitaldb  PulseDB v2, VitalDB part: 10 split-zip parts from the PulseDB release (Box), SHA-1 checked
  pulsedb_mimic    PulseDB v2, MIMIC-III part: 16 split-zip parts (about 245 GB), SHA-1 checked
  auricle          Auricle v1.0.0 (PhysioNet, open access), extracted to auricle/raw
  third_party      XResNet1d code (ppg-ood-generalization, GPL-3.0) and PaPaGei code (BSD-3-Clause) from GitHub,
                   and the PaPaGei-S weights (Zenodo 13983110); the files used are compared with the versions of the
                   study (SHA-256)
  vitaldb_clinical VitalDB clinical table (VitalDB open API)
  vitaldb_tracks   VitalDB monitor tracks NIBP_SBP, NIBP_DBP and ART_SBP of the cases linked to PulseDB (needs the
                   link table written by code/arch/vitaldb_link.py; run_all.py calls this part after that step)
Usage: python download_data.py [--parts pulsedb_vitaldb,auricle,...]   (default: all except vitaldb_tracks)
"""
import argparse
import csv
import gzip
import hashlib
import io
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

DATA = os.path.abspath(os.environ.get("BP_DATA", "data"))
DL = os.path.join(DATA, "download")
BOX = "https://rutgers.box.com/shared/static/"
PULSEDB = {  # file: (Box id, SHA-1 published in the PulseDB README)
    "PulseDB_Vital.zip.001": ("vtxoksmn7emeaxypb2prywgwscuefoqa.001", "3e25f5f89e77b5619f911376f714facd1d14b95e"),
    "PulseDB_Vital.zip.002": ("euzkek7c3xoy62jisheuxqar7z5y8xig.002", "1ba93c9c4f1189f940be89db513b306ddbe93ffa"),
    "PulseDB_Vital.zip.003": ("49lngo0benxfjw193jnqz9tctlyb3qam.003", "612ab2056288183bb2bba9724d6a66c18b15e71c"),
    "PulseDB_Vital.zip.004": ("jf4fwgkmhry20mf5tcg9t0wxvky64um0.004", "f10ee6fe9f36b292ed5b313e6ea57357aa596c76"),
    "PulseDB_Vital.zip.005": ("2lgxysbskfuapsaan4jypvmm8316fdkc.005", "9a7c332ae6954a0e613b38b3ee522ab109e84736"),
    "PulseDB_Vital.zip.006": ("x27ktb4qsx43razwo4tjmxq9v1ro0x3y.006", "8d7104a83e797d5c7026b0b1492d0f91fda6b426"),
    "PulseDB_Vital.zip.007": ("q0t36fikgf3pimhvnerwwnovfr0umtp8.007", "d60553c8cb46657f00f37c31494c5cde4b170a2b"),
    "PulseDB_Vital.zip.008": ("ihckx2g0f981g5yz2x8v5rgwndl6yebw.008", "a64d6c051fe3f2bc0f6b438d6b9bcad7150e9c6f"),
    "PulseDB_Vital.zip.009": ("y8j14h8tvi5b3du8nap9dnura1omfrk6.009", "d98fb31b44364875c379fa82293ca14845b9f1c2"),
    "PulseDB_Vital.zip.010": ("fu0m9tx33jkxywq32shh0g8dg3not15u.010", "45c8a5bd810b1b5e70a63c3b9300490737fcabf4"),
    "PulseDB_MIMIC.zip.001": ("7l8n3tn9tr0602tdss1x7e3uliahlibp.001", "f3adc384962136eb93d5e12c73d1e2c742387df3"),
    "PulseDB_MIMIC.zip.002": ("zco48rvz5dog72970679foen6hct15c8.002", "b8db02f3e490c94e8b8b1e5c50bd127c0c340a65"),
    "PulseDB_MIMIC.zip.003": ("x22qpmelx6sz3wgkm5qyc0eis429361f.003", "b32a27d7be4c8919b72a85b0bdafd716b0243f14"),
    "PulseDB_MIMIC.zip.004": ("xj25sqnluiz6s4z8tzzm5phk00ohp6e8.004", "8e97e3811c42c6d5311d2a5151652be2b5b087d7"),
    "PulseDB_MIMIC.zip.005": ("dxus2lsoop02chaspnwipwrf0g4wmenr.005", "947ac26f686f3068cb726b3d158fb3469c203f68"),
    "PulseDB_MIMIC.zip.006": ("rts6sj441laenm2sy1qcemg7ke4om3j6.006", "8b6ab2773a3c7135d8cd71c9c33d7a480a1531e5"),
    "PulseDB_MIMIC.zip.007": ("vor4hjllld7a0c3nzef8uptbb4ut3koo.007", "1648b9c50cf4b4949582955fa517c0a036982e03"),
    "PulseDB_MIMIC.zip.008": ("a2qg2p4ebyrooji3z88djlokji65tlf3.008", "4c9534c904d71cefafc6e8892d0eaeb6f6990113"),
    "PulseDB_MIMIC.zip.009": ("uh6kbiuqgnib5wakiv6o35gkpusyamc7.009", "b7ad32b67abebec81861253ee1e1efac66a9527f"),
    "PulseDB_MIMIC.zip.010": ("h6eyhkkx48pf3ce3th1clwj43hn98j5c.010", "29fcc37cd04a9d099cb3a7566b07a3175b36e87f"),
    "PulseDB_MIMIC.zip.011": ("e93dp94hxpkas45yc59n289s2wvkafgi.011", "70e585b97f2dc72130ea1c34ff0ba936a86e8e2c"),
    "PulseDB_MIMIC.zip.012": ("iuvyuw7dmlxvbjvt53dj49wqn3gelqni.012", "5e4f38cc64cdb7938b144664f4863086bdf547f8"),
    "PulseDB_MIMIC.zip.013": ("qxx6tjz8c3778601ib3icu6o1rranmc7.013", "6acc91136ac53e232b4c83a6b3363b3077af2407"),
    "PulseDB_MIMIC.zip.014": ("ip2ninwqj8437l9fyffjprnk90ptnx9k.014", "67b20543d8240ba6db7cf696638edf21c76ab26e"),
    "PulseDB_MIMIC.zip.015": ("yrtbo0lg8mjhaw624iw9bbhk1obbocwd.015", "7e3edd06e61365b481233c60890309b43d57be29"),
    "PulseDB_MIMIC.zip.016": ("wmzndowgfa5xi3tvtqahxkld3ngdyjds.016", "837559cc18349e610d7950394e11be2d86d559c3"),
}
AURICLE_ZIP = "https://physionet.org/content/auricle/get-zip/1.0.0/"
AURICLE_DIR = "auricle-a-multimodal-wearable-sensing-dataset-for-cardiovascular-and-hemodynamic-assessment-1.0.0"
THIRD = os.path.join(DATA, "pulsedb_v2", "third_party")
REPOS = {"ppg-ood-generalization": "https://github.com/AI4HealthUOL/ppg-ood-generalization.git",
         "papagei-foundation-model": "https://github.com/Nokia-Bell-Labs/papagei-foundation-model.git"}
PAPAGEI_WEIGHTS = "https://zenodo.org/records/13983110/files/papagei_s.pt?download=1"
USED_FILES = {  # SHA-256 of the third-party files used in the study
    "ppg-ood-generalization/Processing/required_codes_files/clinical_ts/xresnet1d.py":
        "6df14fb4b4282f331d9d14bebc89e100585134663e89a5fe2102d66bd7872903",
    "papagei-foundation-model/models/resnet.py": "8b1ab9e110ab8c2242e366c5bfe9c345c318712bd3035bd660d3a27f63644ea1",
    "papagei-foundation-model/weights/papagei_s.pt": "79d68671e51bdc951fee853e5a8241099e38148ff26ed888b843849332e0b988",
}
API = "https://api.vitaldb.net"
CUFF_TRACKS = ["Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP", "Solar8000/ART_SBP"]


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dst, tries=5):
    """Download url to dst, resuming a partial file (HTTP Range) when the server allows it."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    for k in range(tries):
        try:
            done = os.path.getsize(part) if os.path.exists(part) else 0
            req = urllib.request.Request(url, headers={"User-Agent": "bp-download/1.0",
                                                       **({"Range": f"bytes={done}-"} if done else {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if done and r.status == 206 else "wb"
                with open(part, mode) as f:
                    shutil.copyfileobj(r, f, 1 << 22)
            os.replace(part, dst)
            return
        except Exception as e:
            print(f"  retry {k + 1}/{tries} after error: {e}", flush=True)
            time.sleep(10 * (k + 1))
    sys.exit(f"download failed: {url}")


def pulsedb(prefix):
    for name, (box, sha1) in PULSEDB.items():
        if not name.startswith(prefix):
            continue
        dst = os.path.join(DL, name)
        if os.path.exists(dst) and digest(dst, "sha1") == sha1:
            print("ok", name)
            continue
        print("downloading", name, flush=True)
        fetch(BOX + box, dst)
        if digest(dst, "sha1") != sha1:
            os.remove(dst)
            sys.exit(f"SHA-1 mismatch for {name}; run again to download it anew")
        print("ok", name)


def auricle():
    out = os.path.join(DATA, "auricle", "raw")
    if os.path.isdir(os.path.join(out, AURICLE_DIR)):
        print("ok auricle")
        return
    z = os.path.join(DL, "auricle-1.0.0.zip")
    if not os.path.exists(z):
        print("downloading Auricle v1.0.0 from PhysioNet", flush=True)
        fetch(AURICLE_ZIP, z)
    tmp = out + "_tmp"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(tmp)
    tops = os.listdir(tmp)
    src = os.path.join(tmp, tops[0]) if len(tops) == 1 and os.path.isdir(os.path.join(tmp, tops[0])) else tmp
    os.makedirs(out, exist_ok=True)
    os.replace(src, os.path.join(out, AURICLE_DIR))   # the folder name used by code/arch/auricle_beats.py
    shutil.rmtree(tmp, ignore_errors=True)
    print("ok auricle")


def third_party():
    os.makedirs(THIRD, exist_ok=True)
    for name, url in REPOS.items():
        if not os.path.isdir(os.path.join(THIRD, name)):
            subprocess.run(["git", "clone", "-c", "core.autocrlf=false", "--depth", "1", url, os.path.join(THIRD, name)], check=True)
    w = os.path.join(THIRD, "papagei-foundation-model", "weights", "papagei_s.pt")
    if not os.path.exists(w):
        fetch(PAPAGEI_WEIGHTS, w)
    for rel, sha in USED_FILES.items():
        p = os.path.join(THIRD, rel)
        got = digest(p, "sha256") if os.path.exists(p) else "missing"
        print(("ok " if got == sha else "DIFFERENT FROM THE STUDY VERSION ") + rel)


def vitaldb_clinical():
    dst = os.path.join(DATA, "pulsedb_v2", "vitaldb_clinical", "clinical_data.csv")
    if not os.path.exists(dst):
        fetch(API + "/cases", dst)
    print("ok vitaldb clinical table")


def vitaldb_tracks():
    link = os.path.join(DATA, "pulsedb_v2", "vitaldb_clinical", "pulsedb_to_vitaldb.csv")
    if not os.path.exists(link):
        sys.exit("run code/arch/vitaldb_link.py first (writes the link table)")
    with open(link, encoding="utf-8-sig") as f:
        cases = {int(float(r["caseid"])) for r in csv.DictReader(f) if r["caseid"] and float(r["caseid"]) > 0}
    trks = os.path.join(DATA, "pulsedb_v2", "vitaldb_clinical", "trks.csv")
    if not os.path.exists(trks):
        fetch(API + "/trks", trks)
    with open(trks, "rb") as fh:
        raw = fh.read()
    text = (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode("utf-8-sig")
    todo = [r for r in csv.DictReader(io.StringIO(text)) if int(r["caseid"]) in cases and r["tname"] in CUFF_TRACKS]
    out = os.path.join(DATA, "pulsedb_v2", "vitaldb_tracks")
    for i, r in enumerate(todo):
        dst = os.path.join(out, str(int(r["caseid"])), r["tname"].replace("/", "_") + ".csv.gz")
        if not os.path.exists(dst):
            fetch(f"{API}/{r['tid']}", dst)
        if i % 500 == 0:
            print(f"vitaldb tracks {i + 1}/{len(todo)}", flush=True)
    print(f"ok vitaldb tracks ({len(todo)} files, {len(cases)} cases)")


PARTS = {"pulsedb_vitaldb": lambda: pulsedb("PulseDB_Vital"), "pulsedb_mimic": lambda: pulsedb("PulseDB_MIMIC"),
         "auricle": auricle, "third_party": third_party, "vitaldb_clinical": vitaldb_clinical,
         "vitaldb_tracks": vitaldb_tracks}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="pulsedb_vitaldb,pulsedb_mimic,auricle,third_party,vitaldb_clinical")
    a = ap.parse_args()
    for p in a.parts.split(","):
        PARTS[p]()
