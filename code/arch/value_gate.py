"""Secondary estimator (pre-specified): a value-aware fusion gate fitted after training on held-out persons.

Softmax weights over the three estimates (last reading carried forward, calibration-anchored, calibration-free),
separately for SBP and DBP, computed by a linear layer from: log elapsed time, the branch values relative to the
reading ((cal - last), (free - last), (cal - free), SBP and DBP) and the embedding distance to the reading.
Fitted on the validation selection half (all schedules; each person and schedule weighted equally), applied unchanged
to the other splits. Pure inference-time addition: no encoder retraining.
"""
import math

import numpy as np
import torch
import torch.nn as nn


def gate_inputs(d):
    z = [np.log1p(np.clip(d["dt"], 0, None)) / math.log1p(240.0)]
    for a, b in (("cal", "last"), ("free", "last"), ("cal", "free")):
        z += [(d[a][:, 0] - d[b][:, 0]) / 20.0, (d[a][:, 1] - d[b][:, 1]) / 20.0]
    z.append(d["dist"] * 5.0)
    return np.column_stack(z).astype(np.float32)


class ValueGate(nn.Module):
    def __init__(self, n_in=8):
        super().__init__()
        self.lin = nn.Linear(n_in, 6)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, z, cands):  # z (N, n_in), cands (N, 2, 3)
        w = torch.softmax(self.lin(z).view(-1, 2, 3), -1)
        return (w * cands).sum(-1)


def _cands(d):
    return np.stack([d["last"], d["cal"], d["free"]], -1).astype(np.float32)


def fit(d, steps=1500, seed=0, device="cpu"):
    """d: dict of arrays with dt, last, cal, free, dist, y, sid, sched (selection-half windows of all schedules)."""
    torch.manual_seed(seed)
    z = torch.as_tensor(gate_inputs(d), device=device)
    c = torch.as_tensor(_cands(d), device=device)
    y = torch.as_tensor(d["y"].astype(np.float32), device=device)
    key = np.char.add(d["sid"].astype(str), d["sched"].astype(str))
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    wt = torch.as_tensor((1.0 / cnt[inv]).astype(np.float32), device=device)
    wt = wt / wt.sum()
    g = ValueGate(z.shape[1]).to(device)
    opt = torch.optim.Adam(g.parameters(), lr=3e-3)
    for _ in range(steps):
        out = g(z, c)
        loss = (wt[:, None] * nn.functional.huber_loss(out / 10, y / 10, delta=1.0, reduction="none")).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return g.cpu().eval()


@torch.no_grad()
def apply(g, d):
    return g(torch.as_tensor(gate_inputs(d)), torch.as_tensor(_cands(d))).numpy()
