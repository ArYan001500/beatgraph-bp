"""Training and evaluation of the beat-packet graph model on PulseDB v2 packets (code/arch/pulsedb_packets.py).

Main protocol (--protocol anchor): a reference reading is taken at a random time of the recording; its calibration
windows are the windows in the following 60 s; training targets are later windows (causal) with elapsed times
drawn log-uniformly from 0.5 to 240 min. Reference value = mean label of the calibration windows; calibration
embedding = mean of their window embeddings; PPG delays and RR are expressed relative to the calibration windows.
Three candidate estimates (last reading carried forward, calibration-anchored, calibration-free) are mixed by an
elapsed-time gate. Checkpoints are selected on the fixed selection half of the validation subjects.
Earlier pilots (--protocol first20): calibration = the first 20 windows of a subject.
Losses: change head  Huber(change_hat, y - y_cal)
        pairwise     Huber(change_hat_i - change_hat_j, y_i - y_j) within subject
        absolute     Huber(abs_hat, y - mean_train)   (calibration-free head)
        L0           mean gate-open probability (selection budget)
Optional masked-node pretraining before supervised training.
Usage examples:
  python -I code/arch/train.py --name pilot0 --train_subjects 100 --val_subjects 30 --steps 400 --pretrain_steps 200
  python -I code/arch/train.py --name ab_complete --complete_graph ...
Outputs: reports/arch_runs/<name>.json (validation or test metrics), <BP_DATA>/pulsedb_v2/runs/<name>.pt (weights)
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import BeatGraphBP, RawResNetBP  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PK = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "packets")
RAW = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "extracted")
RUNS = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "runs")
REP = os.path.join(HERE, "reports", "arch_runs")
os.makedirs(RUNS, exist_ok=True)
os.makedirs(REP, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CAL, K = 20, 16
CAL_SPAN_S = 60.0       # a reference reading = the windows in the 60 s after the reading time
DT_MAX_MIN = 240.0      # longest elapsed time sampled in training
SPLIT_ROLE = {"train": ["fitting"], "val": ["validation"], "calfree": ["calfree"], "aami": ["aami"], "unused": ["unused"]}
FIELDS = ["pk_ecg", "pk_ppg", "size_ecg", "size_ppg", "desc_ecg", "desc_ppg", "lat_ppg", "q_ecg", "q_ppg", "beat_time", "rr", "beat_mask"]


# ----------------------------------------------------------------------------- data
IDS = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "ids")   # per-window recording identifiers (code/arch/pulsedb_ids.py)


def record_ids(seq, case=None):
    """Recording index per window. A subject file can hold several recordings (VitalDB: surgical cases; MIMIC:
    waveform records); window numbers and time stamps restart in each, but the window numbers of two recordings need
    not collide. With the per-window recording identifier (CaseID), a recording is a run of windows with the same
    identifier, split further wherever the window number decreases. Without identifiers (Auricle), files with unique
    window numbers are one recording; otherwise a recording starts wherever the window number decreases."""
    seq = np.asarray(seq)
    if case is not None:
        case = np.asarray(case)
        return np.concatenate([[0], np.cumsum((case[1:] != case[:-1]) | (np.diff(seq) < 0))])
    if np.unique(seq).size == seq.size:
        return np.zeros(seq.size, int)
    return np.concatenate([[0], np.cumsum(np.diff(seq) < 0)])


LAZY_MAX_WINDOWS = 100_000
_LAZY = OrderedDict()           # lazily loaded subjects whose arrays are in memory, least recently used first
_LAZY_N = [0]


def _lazy_touch(s):
    """Keeps the arrays of at most LAZY_MAX_WINDOWS windows of lazily loaded subjects in memory. Released subjects
    read their arrays again from the same files, with the same window selection, when they are next used."""
    if id(s) in _LAZY:
        _LAZY.move_to_end(id(s))
        return
    _LAZY[id(s)] = s
    _LAZY_N[0] += s.n()
    while _LAZY_N[0] > LAZY_MAX_WINDOWS and len(_LAZY) > 1:
        _, old = _LAZY.popitem(last=False)
        old._d, old._raw = None, None
        _LAZY_N[0] -= old.n()


class Subject:
    def __init__(self, path, raw_dir=None, ids_dir=IDS, lazy=False):
        """lazy: keep the per-window arrays in memory only while the subject is in use (a bounded cache), for test
        sets too large to hold at once (MIMIC). The values are identical; the environment variable ARCH_EAGER_LOAD
        switches it off for checks."""
        z = np.load(path, allow_pickle=False)
        self.path = path
        self.lazy = lazy and not os.environ.get("ARCH_EAGER_LOAD")
        self.sid = os.path.basename(path)[:-4]
        self.role = str(z["role"])
        self.raw_dir = raw_dir or RAW
        # a window needs at least one beat that passes quality on some signal; otherwise no estimate is made
        usable = z["beat_mask"].astype(bool) & (z["q_ecg"].astype(bool) | z["q_ppg"].astype(bool))
        keep = z["include"].astype(bool) & usable.any(1)
        # only the longest recording of the subject is used, so that time order is well defined; PulseDB subjects
        # need their recording identifiers (ids_dir), which must list the same windows in the same order
        seq = np.load(os.path.join(self.raw_dir, self.sid + ".npz"))["seq"]
        case = None
        if ids_dir is not None:
            ids = np.load(os.path.join(ids_dir, self.sid + ".npz"))
            if not np.array_equal(ids["seq"], seq.astype(np.int64)):
                raise ValueError(f"{self.sid}: recording identifiers do not match the window order")
            case = ids["case"]
        rec = record_ids(seq, case)
        keep &= rec == np.bincount(rec).argmax()
        self.keep_idx = np.where(keep)[0]
        self.activity = z["activity"][keep] if "activity" in z.files else None
        self._d = {k: z[k][keep] for k in FIELDS}
        self.sbp, self.dbp = z["sbp"][keep].astype(np.float32), z["dbp"][keep].astype(np.float32)
        self.T = z["T"][keep].astype(np.float64)
        self._raw = None
        T = self.T
        order = np.argsort(T)
        self.order = order
        self.cal, self.rest = order[:N_CAL], order[N_CAL:]
        self.y_cal = np.array([self.sbp[self.cal].mean(), self.dbp[self.cal].mean()], np.float32)
        bm = self.d["beat_mask"][self.cal]
        qp = bm & self.d["q_ppg"][self.cal]
        self.lat_cal = float(np.median(self.d["lat_ppg"][self.cal][qp].astype(np.float32))) if qp.any() else 0.0
        self.rr_cal = float(np.median(self.d["rr"][self.cal][bm])) if bm.any() else 1000.0
        if self.lazy:
            self._d = None

    @property
    def d(self):
        """Per-window packet arrays of the analysed windows."""
        if self._d is None:
            with np.load(self.path, allow_pickle=False) as z:
                self._d = {k: z[k][self.keep_idx] for k in FIELDS}
        if self.lazy:
            _lazy_touch(self)
        return self._d

    def n(self):
        return self.sbp.size

    def raw(self):
        """Raw 10-s ECG and PPG windows (W, 2, 1250), loaded on first use (baseline encoder only)."""
        if self._raw is None:
            z = np.load(os.path.join(self.raw_dir, self.sid + ".npz"))
            self._raw = np.stack([z["ecg"][self.keep_idx], z["ppg"][self.keep_idx]], 1)
        if self.lazy:
            _lazy_touch(self)
        return self._raw

    def anchor_group(self, t_anchor):
        """Calibration windows of a reference reading taken at t_anchor: the windows in the following CAL_SPAN_S
        seconds, or the first window after t_anchor if that span holds none."""
        cal = np.where((self.T >= t_anchor) & (self.T < t_anchor + CAL_SPAN_S))[0]
        if cal.size == 0:
            later = np.where(self.T >= t_anchor)[0]
            cal = later[np.argsort(self.T[later])[:1]]
        return cal

    def anchor_norm(self, cal):
        """PPG delay and RR of the calibration windows (inputs are expressed relative to them)."""
        bm = self.d["beat_mask"][cal].astype(bool)
        qp = bm & self.d["q_ppg"][cal].astype(bool)
        lat = float(np.median(self.d["lat_ppg"][cal][qp].astype(np.float32))) if qp.any() else self.lat_cal
        rr = float(np.median(self.d["rr"][cal][bm])) if bm.any() else self.rr_cal
        return lat, rr


AURICLE_PK = os.path.join(os.environ.get("BP_DATA", "data"), "auricle", "derived", "packets_pulsedb_format")


def load_auricle():
    """Auricle records converted by code/arch/auricle_packets.py (external test set)."""
    out = []
    for f in sorted(glob.glob(os.path.join(AURICLE_PK, "*.npz"))):
        try:
            s = Subject(f, raw_dir=os.path.join(AURICLE_PK, "raw125"), ids_dir=None)
        except Exception:
            continue
        if s.n() >= N_CAL + 10:
            out.append(s)
    return out


MIMIC_PK = os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "packets")
MIMIC_RAW = os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "extracted")
MIMIC_IDS = os.path.join(os.environ.get("BP_DATA", "data"), "mimic", "ids")


def load_mimic():
    """MIMIC-III part of PulseDB v2 (code/arch/pulsedb_convert.py, code/arch/mimic_packets.py): second external test
    set (protocol amendment 1). Same inclusion rule as load_auricle (at least 30 usable windows)."""
    out = []
    for f in sorted(glob.glob(os.path.join(MIMIC_PK, "*.npz"))):
        try:
            s = Subject(f, raw_dir=MIMIC_RAW, ids_dir=MIMIC_IDS, lazy=True)
        except Exception:
            continue
        if s.n() >= N_CAL + 10:
            out.append(s)
    return out


def val_halves():
    """Fixed split of the validation subjects: a selection half (checkpoints, gate and conformal fitting) and a
    reporting half. Defined on all validation subject IDs, independent of how many subjects a run loads."""
    roles = json.load(open(os.path.join(RAW, "v1_roles.json")))
    sids = sorted(k for k, v in roles.items() if v["role"] == "validation")
    perm = np.random.default_rng(2026).permutation(len(sids))
    sel = {sids[i] for i in perm[:len(sids) // 2]}
    return sel, set(sids) - sel


def load_subjects(roles, limit=None, seed=0):
    files = sorted(glob.glob(os.path.join(PK, "*.npz")))
    out = []
    rng = np.random.default_rng(seed)
    rng.shuffle(files)
    for f in files:
        try:
            with np.load(f, allow_pickle=False) as z:
                role = str(z["role"])
        except Exception:
            continue
        if role in roles:
            try:
                s = Subject(f)
            except Exception:
                continue
            if s.n() >= N_CAL + 10:
                out.append(s)
        if limit and len(out) >= limit:
            break
    return out


def make_batch(items, norms=None, raw=False):
    """items: list of (Subject, window index); norms: per item (PPG delay, RR) of its calibration windows
    (default: the subject's first-20-window values). raw=True returns only per-window z-scored raw signals."""
    y = torch.tensor(np.stack([[s.sbp[w], s.dbp[w]] for s, w in items]), device=DEV)
    ycal = torch.tensor(np.stack([s.y_cal for s, _ in items]), device=DEV)
    if raw:
        x = np.stack([s.raw()[w] for s, w in items]).astype(np.float32)
        x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)
        return {"raw": torch.from_numpy(x).to(DEV)}, y, ycal
    if norms is None:
        norms = [(s.lat_cal, s.rr_cal) for s, _ in items]

    def stack(key, dtype=np.float32):
        return torch.from_numpy(np.stack([s.d[key][w] for s, w in items]).astype(dtype)).to(DEV)
    lat_ppg = np.stack([s.d["lat_ppg"][w].astype(np.float32) - n[0] for (s, w), n in zip(items, norms)])
    rr = np.stack([s.d["rr"][w] for s, w in items])
    rr_cal = np.array([n[1] for n in norms], np.float32)[:, None]
    b = {"packets": {"ecg": stack("pk_ecg"), "ppgf": stack("pk_ppg")},
         "size": {"ecg": stack("size_ecg"), "ppgf": stack("size_ppg")},
         "desc": {"ecg": stack("desc_ecg"), "ppgf": stack("desc_ppg")},
         "latency": {"ecg": torch.zeros(len(items), K, device=DEV), "ppgf": torch.from_numpy(lat_ppg).to(DEV)},
         "quality": {"ecg": stack("q_ecg"), "ppgf": stack("q_ppg")},
         "beat_time": stack("beat_time"), "beat_mask": stack("beat_mask"),
         "rr_rel": torch.from_numpy(np.log(np.clip(rr, 1, None) / rr_cal)).to(DEV)}
    return b, y, ycal


def select_sensors(b, sensors):
    return {k: ({s: v[s] for s in sensors} if isinstance(v, dict) else v) for k, v in b.items()}


# ----------------------------------------------------------------------------- model
def build(args):
    sensors = ["ppgf"] if args.ppg_only else ["ecg", "ppgf"]
    tg = bool(getattr(args, "time_gate", False))
    enc = getattr(args, "encoder", "graph")
    if enc == "resnet":
        return RawResNetBP(dim=args.dim, time_gate=tg, in_ch=1 if args.ppg_only else 2).to(DEV), sensors
    if enc in ("xresnet50", "xresnet101", "papagei"):
        from external_baselines import ExternalBP
        return ExternalBP(enc, dim=args.dim, time_gate=tg, ppg_only=args.ppg_only or enc == "papagei").to(DEV), sensors
    m = BeatGraphBP(sensors, {s: 1 for s in sensors}, k_beats=K, dim=args.dim, layers=args.layers,
                    use_fsq=args.fsq, use_gate=not args.no_gate, use_delays=not args.no_delays,
                    complete_graph=args.complete_graph, random_keep=args.random_keep, mean_fusion=args.mean_fusion,
                    time_gate=tg, cal_select=bool(getattr(args, "cal_select", False)),
                    strip=getattr(args, "strip", None)).to(DEV)
    return m, sensors


def cal_context(m, sensors, items, args, norms):
    """Mean stage-1 calibration state (per sensor) of the given calibration windows, for calibration-aware selection."""
    b, _, _ = make_batch(items, norms)
    b = select_sensors(b, sensors)
    with torch.no_grad():
        return m.cal_context(b).float()


def raw_ppg(items):
    """Whole 10-s PPG strips, z-scored per window: (B, 1, 1250)."""
    x = np.stack([s.raw()[w][1] for s, w in items]).astype(np.float32)
    x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)
    return torch.from_numpy(x[:, None, :]).to(DEV)


def strip_context(m, items):
    """Strip-module embedding of each given calibration window (no gradient); callers average per reading."""
    with torch.no_grad():
        return m.strip_embed(raw_ppg(items)).float()


def forward_h(m, sensors, items, args, rng=None, norms=None, ctx=None, sctx=None):
    enc = getattr(args, "encoder", "graph")
    if enc == "papagei":
        from external_baselines import papagei_preprocess
        x = np.stack([s.raw()[w][1] for s, w in items]).astype(np.float64)
        y = torch.tensor(np.stack([[s.sbp[w], s.dbp[w]] for s, w in items]), device=DEV)
        b = {"raw": torch.from_numpy(papagei_preprocess(x)[:, None, :].astype(np.float32)).to(DEV)}
        return m(b), y, None
    if enc in ("resnet", "xresnet50", "xresnet101"):
        b, y, ycal = make_batch(items, raw=True)
        if args.ppg_only:
            b["raw"] = b["raw"][:, 1:2]
        return m(b), y, ycal
    b, y, ycal = make_batch(items, norms)
    b = select_sensors(b, sensors)
    if args.no_desc:
        for s in sensors:
            b["desc"][s] = torch.zeros_like(b["desc"][s])
            b["size"][s] = torch.zeros_like(b["size"][s])
    if args.shuffle_delays and rng is not None:
        # break the beat-to-beat alignment of the PPG delays while keeping their distribution
        lat = b["latency"]["ppgf"]
        perm = torch.argsort(torch.rand_like(lat), dim=1)
        b["latency"]["ppgf"] = torch.gather(lat, 1, perm)
    if ctx is not None:
        b["cal_ctx"] = ctx
    if getattr(m, "strip", None):
        b["raw_ppg"] = raw_ppg(items)
        if sctx is not None:
            b["strip_cal"] = sctx
    out = m(b)
    return out, y, ycal


# ----------------------------------------------------------------------------- loops
def pretrain(m, sensors, subjects, args, rng):
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    t0 = time.time()
    for step in range(args.pretrain_steps):
        items = [(s, int(rng.integers(s.n()))) for s in rng.choice(subjects, size=args.batch, replace=True)]
        b, _, _ = make_batch(items)
        b = select_sensors(b, sensors)
        valid = torch.cat([b["beat_mask"].bool() & b["quality"][s].bool() for s in sensors], 1)
        mask = (torch.rand(valid.shape, device=DEV) < 0.4) & valid
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            out = m(b, mask_nodes=mask)
            rec = m.reconstruct(out["nodes"])
        loss = 0.0
        for i, s in enumerate(sensors):
            ms = mask[:, i * K:(i + 1) * K]
            if ms.any():
                loss = loss + F.mse_loss(rec[s].float()[ms], b["packets"][s][ms])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % max(1, args.pretrain_steps // 5) == 0:
            print(f"  pretrain step {step} loss {float(loss):.4f} [{time.time() - t0:.0f}s]", flush=True)


def supervised(m, sensors, train, val, args, rng, mu):
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    best, best_state, hist = 1e9, None, []
    G, M, C = args.subjects_per_step, args.windows_per_subject, args.cal_per_subject
    t0 = time.time()
    for step in range(args.steps):
        m.train()
        subs = rng.choice(train, size=G, replace=False)
        items, cal_items = [], []
        for s in subs:
            items += [(s, int(w)) for w in rng.choice(s.rest, size=M, replace=s.rest.size < M)]
            cal_items += [(s, int(w)) for w in rng.choice(s.cal, size=C, replace=False)]
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            out, y, ycal = forward_h(m, sensors, items + cal_items, args, rng)
            h = out["h"].float()
            hw, hc = h[:G * M], h[G * M:].view(G, C, -1).mean(1).repeat_interleave(M, 0)
            dhat = m.predict_change(hw, hc).float()
            ahat = m.predict_abs(hw).float()
        y, ycal = y[:G * M], ycal[:G * M]
        dy = y - ycal
        loss_change = F.huber_loss(dhat / 10, dy / 10, delta=1.0)
        dh, dt = dhat.view(G, M, 2), dy.view(G, M, 2)
        loss_pair = F.huber_loss((dh[:, :, None] - dh[:, None, :]) / 10, (dt[:, :, None] - dt[:, None, :]) / 10, delta=1.0)
        loss_abs = F.huber_loss(ahat / 10, (y - mu) / 10, delta=1.0)
        l0 = out["l0"][:G * M].float().mean()
        if args.keep_target is not None:
            # budget form: the expected keep rate is held near the target, so the gate must choose which beats to keep
            reg = args.beta_budget * (l0 - args.keep_target) ** 2
        else:
            reg = args.beta_l0 * l0
        if args.abs_only:
            loss = loss_abs + reg
        else:
            loss = loss_change + args.lam_pair * loss_pair + args.w_abs * loss_abs + reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            res = evaluate(m, sensors, val, args, mu)
            hist.append({"step": step + 1, **{k: res[k] for k in ["cal_sbp_mae", "cal_dbp_mae", "m0_sbp_mae", "free_sbp_mae", "gate_open"]}})
            print(f"  step {step + 1} loss {float(loss):.3f} | val cal SBP {res['cal_sbp_mae']:.2f} (M0 {res['m0_sbp_mae']:.2f}) "
                  f"DBP {res['cal_dbp_mae']:.2f} free SBP {res['free_sbp_mae']:.2f} gate {res['gate_open']:.2f} [{time.time() - t0:.0f}s]", flush=True)
            if res["cal_sbp_mae"] < best:
                best = res["cal_sbp_mae"]
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    if best_state is not None:
        m.load_state_dict(best_state)
    return hist


@torch.no_grad()
def evaluate(m, sensors, subjects, args, mu, max_windows=None):
    m.eval()
    per = []
    gates = []
    for s in subjects:
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            oc, _, _ = forward_h(m, sensors, [(s, int(w)) for w in s.cal], args)
            hc = oc["h"].float().mean(0, keepdim=True)
            abs_cal = m.predict_abs(oc["h"].float()).float().mean(0)  # used by the absolute-only ablation
            idx = s.rest if max_windows is None else s.rest[:max_windows]
            preds, frees, ys = [], [], []
            for c0 in range(0, idx.size, 512):
                ch = idx[c0:c0 + 512]
                o, y, _ = forward_h(m, sensors, [(s, int(w)) for w in ch], args)
                h = o["h"].float()
                if args.abs_only:
                    change = m.predict_abs(h).float() - abs_cal
                else:
                    change = m.predict_change(h, hc.expand_as(h)).float()
                preds.append((change + torch.tensor(s.y_cal, device=DEV)).cpu().numpy())
                frees.append((m.predict_abs(h).float() + mu).cpu().numpy())
                ys.append(y.cpu().numpy())
                gates.append(float((o["gate"] * o["valid"]).sum() / o["valid"].sum().clamp_min(1)))
        p, f, yy = np.concatenate(preds), np.concatenate(frees), np.concatenate(ys)
        per.append({"sid": s.sid, "n": int(yy.shape[0]), "cal": np.abs(p - yy).mean(0).tolist(), "m0": np.abs(s.y_cal - yy).mean(0).tolist(),
                    "free": np.abs(f - yy).mean(0).tolist(), "sum_abs_err_cal": np.abs(p - yy).sum(0).tolist(), "sum_abs_err_m0": np.abs(s.y_cal - yy).sum(0).tolist()})
    cal = np.array([r["cal"] for r in per]); m0 = np.array([r["m0"] for r in per]); fr = np.array([r["free"] for r in per])
    nwin = sum(r["n"] for r in per)
    return {"n_subjects": len(per), "n_windows": nwin,
            "cal_sbp_mae": float(cal[:, 0].mean()), "cal_dbp_mae": float(cal[:, 1].mean()),
            "m0_sbp_mae": float(m0[:, 0].mean()), "m0_dbp_mae": float(m0[:, 1].mean()),
            "free_sbp_mae": float(fr[:, 0].mean()), "free_dbp_mae": float(fr[:, 1].mean()),
            "window_cal_sbp_mae": float(sum(r["sum_abs_err_cal"][0] for r in per) / nwin),
            "window_cal_dbp_mae": float(sum(r["sum_abs_err_cal"][1] for r in per) / nwin),
            "gate_open": float(np.mean(gates)) if gates else 1.0, "per_subject": per}


# ----------------------------------------------------------------------------- anchor protocol (training)
def sample_anchor(s, rng, n_targets, n_cal):
    """One reference reading at a random time (not in the last 10% of the recording) and n_targets windows after
    it, with elapsed times drawn log-uniformly between 0.5 and DT_MAX_MIN minutes (causal: targets follow the
    calibration windows). Returns calibration windows (n_cal, with replacement), targets, elapsed minutes,
    reference value (mean label of the calibration windows) and normalisation."""
    Ts = s.T[s.order]
    for _ in range(20):
        a = int(rng.integers(0, max(1, int(Ts.size * 0.9))))
        cal = s.anchor_group(Ts[a])
        cal_end = s.T[cal].max()
        after = s.order[Ts > cal_end]
        if after.size:
            break
    else:
        return None
    t_after = s.T[after]
    dt_draw = np.exp(rng.uniform(np.log(0.5), np.log(DT_MAX_MIN), n_targets))
    pos = np.clip(np.searchsorted(t_after, cal_end + dt_draw * 60.0), 0, after.size - 1)
    tgt = after[pos]
    calw = rng.choice(cal, size=n_cal, replace=cal.size < n_cal)
    y_c = np.array([s.sbp[cal].mean(), s.dbp[cal].mean()], np.float32)
    return calw, tgt, ((s.T[tgt] - cal_end) / 60.0).astype(np.float32), y_c, s.anchor_norm(cal)


def ckpt_path(args):
    return os.path.join(RUNS, args.name + ".ckpt")


def supervised_anchor(m, sensors, train, val_sel, args, rng, mu):
    """Anchor-protocol training. Restartable: a checkpoint (model, optimiser, schedule, random states, best state,
    history) is written after every evaluation and training resumes from it when the run is started again."""
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    best, best_state, hist, start = 1e9, None, [], 0
    if os.path.exists(ckpt_path(args)):
        ck = torch.load(ckpt_path(args), map_location=DEV, weights_only=False)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, best_state, hist, start = ck["best"], ck["best_state"], ck["hist"], ck["step"]
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())   # random states must be CPU byte tensors
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
        print(f"  resumed from checkpoint at step {start}/{args.steps}", flush=True)
    G, M, C = args.subjects_per_step, args.windows_per_subject, args.cal_windows
    t0 = time.time()
    for step in range(start, args.steps):
        m.train()
        items, cal_items, nt, nc, ycs, dts = [], [], [], [], [], []
        for s in rng.choice(train, size=G, replace=False):
            r = sample_anchor(s, rng, M, C)
            while r is None:
                r = sample_anchor(train[int(rng.integers(len(train)))], rng, M, C)
            calw, tgt, dtm, y_c, nrm = r
            items += [(s, int(w)) for w in tgt]
            cal_items += [(s, int(w)) for w in calw]
            nt += [nrm] * M
            nc += [nrm] * C
            ycs.append(np.repeat(y_c[None], M, 0))
            dts.append(dtm)
        ctx = None
        if getattr(m, "cal_select", False):
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                c = cal_context(m, sensors, cal_items, args, nc)
            c = c.view(G, C, *c.shape[1:]).mean(1)
            ctx = torch.cat([c.repeat_interleave(M, 0), c.repeat_interleave(C, 0)])
        sctx = None
        if getattr(m, "strip", None):
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                z = strip_context(m, cal_items)
            z = z.view(G, C, -1).mean(1)
            sctx = torch.cat([z.repeat_interleave(M, 0), z.repeat_interleave(C, 0)])
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            out, y, _ = forward_h(m, sensors, items + cal_items, args, rng, norms=nt + nc, ctx=ctx, sctx=sctx)
            h = out["h"].float()
            hw, hc = h[:G * M], h[G * M:].view(G, C, -1).mean(1).repeat_interleave(M, 0)
            dhat = m.predict_change(hw, hc).float()
            ahat = m.predict_abs(hw).float()
        y = y[:G * M].float()
        yc = torch.from_numpy(np.concatenate(ycs)).to(DEV)
        dt = torch.from_numpy(np.concatenate(dts)).to(DEV)
        dy = y - yc
        loss_change = F.huber_loss(dhat / 10, dy / 10, delta=1.0)
        dh, dtrue = dhat.view(G, M, 2), dy.view(G, M, 2)
        loss_pair = F.huber_loss((dh[:, :, None] - dh[:, None, :]) / 10, (dtrue[:, :, None] - dtrue[:, None, :]) / 10, delta=1.0)
        loss_abs = F.huber_loss(ahat / 10, (y - mu) / 10, delta=1.0)
        l0 = out["l0"][:G * M].float().mean()
        reg = args.beta_budget * (l0 - args.keep_target) ** 2 if args.keep_target is not None else args.beta_l0 * l0
        loss = loss_change + args.lam_pair * loss_pair + args.w_abs * loss_abs + reg
        if "strip_change" in out:
            # the strip module is trained by its own heads (change, calibration-free level, own expected error)
            s_chg, s_abs, s_err = (out[k][:G * M].float() for k in ("strip_change", "strip_abs", "strip_err"))
            loss_strip = (F.huber_loss(s_chg / 10, dy / 10, delta=1.0) + args.w_abs * F.huber_loss(s_abs / 10, (y - mu) / 10, delta=1.0)
                          + 0.3 * F.huber_loss(s_err, torch.log1p((s_chg.detach() - dy).abs()), delta=1.0))
            loss = loss + args.w_strip * loss_strip
        if m.time_gate is not None:
            dist = 1 - F.cosine_similarity(hw, hc, dim=-1)
            ycal_b, yfree = yc + dhat, ahat + mu
            if not args.gate_attach:      # the gate learns to mix fixed branches; each branch keeps its own loss
                ycal_b, yfree = ycal_b.detach(), yfree.detach()
            fused, _ = m.fuse(yc, ycal_b, yfree, dt, dist.detach() if args.gate_dist else torch.zeros_like(dist))
            loss = loss + F.huber_loss(fused / 10, y / 10, delta=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        done = step + 1 - start
        if (step + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  progress {step + 1}/{args.steps} loss {float(loss.detach()):.3f} [{el:.0f}s, about {el / done * (args.steps - step - 1) / 60:.0f} min left]", flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            res = protocol_summary(m, sensors, val_sel, args, mu, [args.select_delta])[args.select_delta]
            key = "fused" if m.time_gate is not None else "cal"
            score = res[key][0]
            hist.append({"step": step + 1, "select_metric": score, **{k: v for k, v in res.items()}})
            print(f"  step {step + 1} loss {float(loss.detach()):.3f} | val-select, reading every {args.select_delta} min, SBP MAE: "
                  + " ".join(f"{k} {v[0]:.2f}" for k, v in res.items()) + f" [{time.time() - t0:.0f}s]", flush=True)
            if score < best:
                best = score
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            tmp = ckpt_path(args) + ".tmp"
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best,
                        "best_state": best_state, "hist": hist, "step": step + 1, "np_rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp)
            os.replace(tmp, ckpt_path(args))
            if getattr(args, "stop_after", None) and step + 1 >= args.stop_after:
                raise SystemExit(f"stopped after step {step + 1} (code check of the restart)")
    if best_state is not None:
        m.load_state_dict(best_state)
    return hist


# ----------------------------------------------------------------------------- anchor protocol (evaluation)
def anchor_schedule(s, delta_min=None):
    """(calibration windows, scored windows, calibration end time) per reading. delta_min=None: one deployable
    reading at the start of the recording; otherwise a reading every delta_min minutes. Calibration windows are
    never scored; each scored window uses the most recent reading only (causal)."""
    t0, t1 = s.T.min(), s.T.max()
    events = [t0] if delta_min is None else list(np.arange(t0, t1 + 1e-9, delta_min * 60.0))
    groups = []
    for i, e in enumerate(events):
        nxt = events[i + 1] if i + 1 < len(events) else np.inf
        cal = s.anchor_group(e)
        if cal.size == 0:
            continue
        cal_end = s.T[cal].max()
        if cal_end >= nxt:
            continue
        test = np.where((s.T > cal_end) & (s.T < nxt))[0]
        if test.size:
            groups.append((cal, test, cal_end))
    return groups


def window_features(s, idx):
    """Per-window medians over usable beats: RR, PPG delay, ECG size, PPG size, 8 ECG and 8 PPG descriptors, and
    the usable-beat fraction (21 columns; NaN where a window has no usable beat of that signal)."""
    import warnings
    bm = s.d["beat_mask"][idx].astype(bool)
    qe, qp = bm & s.d["q_ecg"][idx].astype(bool), bm & s.d["q_ppg"][idx].astype(bool)

    def med(a, msk):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(np.where(msk, a.astype(np.float32), np.nan), 1)
    cols = [med(s.d["rr"][idx], bm), med(s.d["lat_ppg"][idx], qp), med(s.d["size_ecg"][idx][..., 0], qe),
            med(s.d["size_ppg"][idx][..., 0], qp)]
    cols += [med(s.d["desc_ecg"][idx][..., j], qe) for j in range(8)]
    cols += [med(s.d["desc_ppg"][idx][..., j], qp) for j in range(8)]
    cols.append((qe.sum(1) + qp.sum(1)) / np.maximum(2 * bm.sum(1), 1))
    return np.column_stack(cols)


@torch.no_grad()
def predict_groups(m, sensors, s, args, mu, groups, cuff_sd=0.0, rng=None):
    """Per scored window: elapsed minutes, label, and the estimates of every comparator on identical windows:
    last (reading carried forward), cal (calibration-anchored), free (calibration-free), offset (free shifted by
    the reading), half (0.5 cal + 0.5 free), fused (elapsed-time gate, if present); plus the staleness score
    (cosine distance to the calibration embedding) and signal-only change features relative to the reading."""
    m.eval()
    mu_t = torch.as_tensor(mu, dtype=torch.float32, device=DEV)
    rec = {k: [] for k in ("idx", "dt", "y", "last", "cal", "free", "offset", "half", "fused", "dist", "d_rr", "d_size", "d_lat", "qual", "code_new")}
    has_strip = bool(getattr(m, "strip", None))
    if has_strip:
        rec["strip_fused"], rec["late"] = [], []
    use_codes = getattr(m, "fsq", None) is not None
    for cal, test, cal_end in groups:
        rec["idx"].append(test)
        nrm = s.anchor_norm(cal)
        idx = np.concatenate([cal, test])
        ctx1 = None
        if getattr(m, "cal_select", False):
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                ctx1 = cal_context(m, sensors, [(s, int(w)) for w in cal], args, [nrm] * cal.size).mean(0, keepdim=True)
        sctx1 = None
        if getattr(m, "strip", None):
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                sctx1 = strip_context(m, [(s, int(w)) for w in cal]).mean(0, keepdim=True)
        H, keys, vals, SC, SA = [], [], [], [], []
        for c0 in range(0, idx.size, 512):
            ch = idx[c0:c0 + 512]
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                o, _, _ = forward_h(m, sensors, [(s, int(w)) for w in ch], args, norms=[nrm] * ch.size,
                                    ctx=None if ctx1 is None else ctx1.expand(ch.size, -1, -1),
                                    sctx=None if sctx1 is None else sctx1.expand(ch.size, -1))
            H.append(o["h"].float())
            if has_strip:
                SC.append(o["strip_change"].float())
                SA.append(o["strip_abs"].float())
            if use_codes:
                q = m.last_codes.float()
                keys.append((torch.round((q + 1) * 50).long() * torch.tensor([1, 101, 101 ** 2, 101 ** 3], device=q.device)).sum(-1))
                vals.append(o["valid"].bool())
        H = torch.cat(H)
        if use_codes:
            Kc, Vc = torch.cat(keys), torch.cat(vals)
            cal_set = torch.unique(Kc[:cal.size][Vc[:cal.size]])
            new = (~torch.isin(Kc[cal.size:], cal_set)) & Vc[cal.size:]
            rec["code_new"].append((new.sum(1).float() / Vc[cal.size:].sum(1).clamp_min(1)).cpu().numpy())
        else:
            rec["code_new"].append(np.full(test.size, np.nan))
        hc, ht = H[:cal.size].mean(0, keepdim=True), H[cal.size:]
        y_c = np.array([s.sbp[cal].mean(), s.dbp[cal].mean()], np.float64)
        if cuff_sd > 0:
            y_c = y_c + rng.normal(0.0, cuff_sd, 2)
        yct = torch.as_tensor(y_c, dtype=torch.float32, device=DEV)[None].expand(ht.shape[0], 2)
        ycal = m.predict_change(ht, hc.expand_as(ht)).float() + yct
        free = m.predict_abs(ht).float() + mu_t
        free_c = (m.predict_abs(H[:cal.size]).float() + mu_t).mean(0, keepdim=True)
        dist = 1 - F.cosine_similarity(ht, hc.expand_as(ht), dim=-1)
        dt = torch.as_tensor((s.T[test] - cal_end) / 60.0, dtype=torch.float32, device=DEV)
        fused = m.fuse(yct, ycal, free, dt, dist if getattr(args, "gate_dist", False) else torch.zeros_like(dist))[0] if m.time_gate is not None else ycal
        if has_strip:
            # the strip module's own estimate, gated by the same elapsed-time gate, and its average with the graph's
            s_cal = torch.cat(SC)[cal.size:] + yct
            s_free = torch.cat(SA)[cal.size:] + mu_t
            s_fused = m.fuse(yct, s_cal, s_free, dt, torch.zeros_like(dist))[0] if m.time_gate is not None else s_cal
            rec["strip_fused"].append(s_fused.float().cpu().numpy())
            rec["late"].append((0.5 * (fused + s_fused)).float().cpu().numpy())
        X = window_features(s, idx)
        Xc, Xt = np.nanmedian(X[:cal.size], 0), X[cal.size:]
        rec["dt"].append(dt.cpu().numpy())
        rec["y"].append(np.stack([s.sbp[test], s.dbp[test]], 1))
        rec["last"].append(yct.cpu().numpy())
        rec["cal"].append(ycal.cpu().numpy())
        rec["free"].append(free.cpu().numpy())
        rec["offset"].append((free - free_c + yct).cpu().numpy())
        rec["half"].append((0.5 * ycal + 0.5 * free).cpu().numpy())
        rec["fused"].append(fused.float().cpu().numpy())
        rec["dist"].append(dist.cpu().numpy())
        rec["d_rr"].append(np.abs(np.log(np.clip(Xt[:, 0], 1, None) / max(Xc[0], 1))))
        rec["d_size"].append(np.abs(Xt[:, 3] - Xc[3]))
        rec["d_lat"].append(np.abs(Xt[:, 1] - Xc[1]))
        rec["qual"].append(Xt[:, -1])
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in rec.items()}


ESTIMATORS = ("last", "cal", "free", "offset", "half", "fused")


def protocol_summary(m, sensors, subjects, args, mu, deltas, cuff_sd=0.0, keep_windows=False, seed=0):
    """Subject-averaged MAE (SBP, DBP) per estimator for each schedule (None = single reading at the start)."""
    rng = np.random.default_rng(seed)
    out = {}
    for d in deltas:
        per = {k: [] for k in ESTIMATORS}
        wins = []
        for s in subjects:
            r = predict_groups(m, sensors, s, args, mu, anchor_schedule(s, d), cuff_sd, rng)
            if r["y"].shape[0] == 0:
                continue
            for k in ESTIMATORS:
                per[k].append(np.abs(r[k] - r["y"]).mean(0))
            if keep_windows:
                wins.append((s.sid, r))
        out[d] = {k: np.mean(v, 0).round(3).tolist() for k, v in per.items()}
        if keep_windows:
            out[d] = {"summary": out[d], "per_subject": {k: np.array(v).tolist() for k, v in per.items()}, "windows": wins}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_subjects", type=int, default=None)
    ap.add_argument("--val_subjects", type=int, default=None)
    ap.add_argument("--test_split", default=None, help="calfree, aami or unused; evaluates once at the end")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--pretrain_steps", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--subjects_per_step", type=int, default=16)
    ap.add_argument("--windows_per_subject", type=int, default=8)
    ap.add_argument("--cal_per_subject", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lam_pair", type=float, default=1.0)
    ap.add_argument("--w_abs", type=float, default=0.3)
    ap.add_argument("--beta_l0", type=float, default=0.01)
    ap.add_argument("--keep_target", type=float, default=None, help="selection budget: target expected keep rate of the gate")
    ap.add_argument("--beta_budget", type=float, default=10.0)
    for flag in ["fsq", "no_gate", "no_delays", "complete_graph", "ppg_only", "shuffle_delays", "no_desc", "mean_fusion", "abs_only"]:
        ap.add_argument("--" + flag, action="store_true")
    ap.add_argument("--random_keep", type=float, default=None, help="ablation: random gate with this keep rate")
    ap.add_argument("--protocol", default="anchor", choices=["anchor", "first20"],
                    help="anchor: readings at random times across the recording (main); first20: earlier pilots")
    ap.add_argument("--encoder", default="graph", choices=["graph", "resnet", "xresnet50", "xresnet101", "papagei"],
                    help="baselines: resnet (small raw-signal), xresnet50 (PulseDB benchmark), papagei (PPG foundation model)")
    ap.add_argument("--no_time_gate", action="store_true", help="ablation: no elapsed-time gate (calibrated branch only)")
    ap.add_argument("--gate_dist", action="store_true", help="gate also sees the distance to the calibration embedding")
    ap.add_argument("--gate_attach", action="store_true", help="let the fused loss train the branches as well")
    ap.add_argument("--cal_windows", type=int, default=6, help="calibration windows per reading in training")
    ap.add_argument("--select_delta", type=int, default=30, help="checkpoint metric: SBP MAE with a reading every N min")
    ap.add_argument("--cal_select", action="store_true", help="calibration-aware stage-1 selection (gate sees the beat minus the calibration state)")
    ap.add_argument("--strip", default="none", choices=["none", "node", "level"],
                    help="whole-strip PPG module: conditions every beat node (node) or adds a fusion level (level)")
    ap.add_argument("--w_strip", type=float, default=0.5, help="weight of the strip module's own losses")
    ap.add_argument("--stop_after", type=int, default=None, help="code check of the restart only")
    args = ap.parse_args()
    args.time_gate = args.protocol == "anchor" and not args.no_time_gate
    if args.protocol == "anchor" and args.test_split:
        raise SystemExit("test sets are evaluated only with code/arch/protocol_eval.py after the protocol is frozen")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    train = load_subjects(SPLIT_ROLE["train"], args.train_subjects, seed=args.seed)
    if args.protocol == "anchor":
        sel, _ = val_halves()
        val = [s for s in load_subjects(SPLIT_ROLE["val"], None, seed=100) if s.sid in sel][:args.val_subjects]
    else:
        val = load_subjects(SPLIT_ROLE["val"], args.val_subjects, seed=100 + args.seed)
    mu = torch.tensor([np.mean([s.sbp.mean() for s in train]), np.mean([s.dbp.mean() for s in train])], device=DEV)
    print(f"loaded train {len(train)} subjects / {sum(s.n() for s in train)} windows, val {len(val)} subjects in {time.time() - t0:.0f}s", flush=True)
    m, sensors = build(args)
    print("parameters", sum(p.numel() for p in m.parameters()), "sensors", sensors, "encoder", args.encoder, flush=True)
    if args.encoder == "papagei":
        args.ppg_only = True   # PPG foundation model: PPG input only
    resuming = args.protocol == "anchor" and os.path.exists(ckpt_path(args))
    if args.pretrain_steps and args.encoder == "graph" and not resuming:
        pretrain(m, sensors, train, args, rng)
    if args.protocol == "anchor":
        hist = supervised_anchor(m, sensors, train, val, args, rng, mu)
        res = {"args": {k: v for k, v in vars(args).items() if k != "stop_after"}, "history": hist, "mu": mu.tolist(),
               "val_select": {str(k): v for k, v in protocol_summary(m, sensors, val, args, mu, [None, 10, 30, 120]).items()}}
        torch.save(m.state_dict(), os.path.join(RUNS, args.name + ".pt"))
        with open(os.path.join(REP, args.name + ".json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        if os.path.exists(ckpt_path(args)):
            os.remove(ckpt_path(args))   # the run is complete; its outputs are the .pt and .json files
        print("val_select:", json.dumps(res["val_select"]), flush=True)
        print("RUN COMPLETE", flush=True)
        return
    hist = supervised(m, sensors, train, val, args, rng, mu)
    res = {"args": vars(args), "history": hist, "val": {k: v for k, v in evaluate(m, sensors, val, args, mu).items() if k != "per_subject"}}
    if args.test_split:
        test = load_subjects(SPLIT_ROLE[args.test_split])
        res["test_" + args.test_split] = evaluate(m, sensors, test, args, mu)
    torch.save(m.state_dict(), os.path.join(RUNS, args.name + ".pt"))
    with open(os.path.join(REP, args.name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("val:", json.dumps(res["val"]), flush=True)


if __name__ == "__main__":
    main()
