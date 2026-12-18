"""Published encoders used unchanged as baselines, with the same calibration heads and reading protocol as our model.

xresnet50 : XResNet1d50 as released with the PulseDB generalisation benchmark (Moulaeifard, Charlton and
            Strodthoff, 2025; code github.com/AI4HealthUOL/ppg-ood-generalization, GPL-3.0). Input: 10-s PPG at
            125 Hz (as published) or ECG + PPG; per-window z-score.
xresnet101: XResNet1d101 from the same release (the best calibration-based model of that benchmark); PPG input.
papagei   : PaPaGei-S PPG foundation model (Pillai et al., 2025; code github.com/Nokia-Bell-Labs/papagei-foundation-model,
            BSD-3-Clause; weights Zenodo record 13983110, papagei_s.pt), loaded from the released weights and fine-tuned.
            PPG preprocessed as in its release: Chebyshev II band-pass 0.5-12 Hz (order 4, 20 dB, zero-phase),
            50-ms moving average (zero-phase), per-segment z-score.
Third-party code and weights are not redistributed; THIRD_PARTY points to local copies of the two repositories.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import cheby2, filtfilt

from model import TimeGate

THIRD_PARTY = os.path.join(os.environ.get("BP_DATA", "data"), "pulsedb_v2", "third_party")
FS = 125
_B_CHEB, _A_CHEB = cheby2(4, 20, [0.5000001, 12], "bandpass", fs=FS)
_WIN = round(FS * 50 / 1000)
_B_MA = np.ones(_WIN) / _WIN


def papagei_preprocess(ppg):
    """ppg: (B, 1250) raw PPG at 125 Hz -> filtered, smoothed, z-scored (as in the PaPaGei release)."""
    x = filtfilt(_B_CHEB, _A_CHEB, ppg, axis=-1)
    x = filtfilt(_B_MA, 1, x, axis=-1)
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)


class ExternalBP(nn.Module):
    def __init__(self, kind, dim=64, time_gate=False, ppg_only=True):
        super().__init__()
        self.kind, self.ppg_only, self.dim = kind, ppg_only, dim
        if kind in ("xresnet50", "xresnet101"):
            sys.path.insert(0, os.path.join(THIRD_PARTY, "ppg-ood-generalization", "Processing", "required_codes_files"))
            from clinical_ts.xresnet1d import xresnet1d50, xresnet1d101
            ctor = xresnet1d50 if kind == "xresnet50" else xresnet1d101
            self.enc = ctor(input_channels=1 if ppg_only else 2, num_classes=dim)
            self.proj = nn.Identity()
        elif kind == "papagei":
            sys.path.insert(0, os.path.join(THIRD_PARTY, "papagei-foundation-model"))
            from models.resnet import ResNet1DMoE
            self.enc = ResNet1DMoE(in_channels=1, base_filters=32, kernel_size=3, stride=2, groups=1, n_block=18,
                                   n_classes=512, n_experts=3)
            sd = torch.load(os.path.join(THIRD_PARTY, "papagei-foundation-model", "weights", "papagei_s.pt"),
                            map_location="cpu", weights_only=True)
            sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
            self.enc.load_state_dict(sd, strict=True)
            self.proj = nn.Linear(512, dim)
        else:
            raise ValueError(kind)
        self.head_change = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 2))
        self.head_abs = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
        self.time_gate = TimeGate() if time_gate else None

    def forward(self, b, mask_nodes=None):
        out = self.enc(b["raw"])
        if isinstance(out, (tuple, list)):
            out = out[0]          # PaPaGei-S returns (embedding, expert outputs, gating weights)
        h = self.proj(out)
        B = h.shape[0]
        one = torch.ones(B, 1, device=h.device)
        return {"h": h, "l0": torch.zeros(B, device=h.device), "gate": one, "valid": one}

    def predict_change(self, h, h_cal):
        return self.head_change(torch.cat([h - h_cal, h_cal], -1)) * 10.0

    def predict_abs(self, h):
        return self.head_abs(h) * 10.0

    def fuse(self, y_last, y_cal, y_free, dt_min, dist):
        return self.time_gate(y_last, y_cal, y_free, dt_min, dist)
