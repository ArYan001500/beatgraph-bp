"""Three-stage beat-packet graph model for cuffless blood pressure.

Stage 1  packet encoder per sensor, optional finite scalar quantization (FSQ), hard-concrete selection gate
Stage 2  node embedding = packet embedding + descriptors + time encoding + sensor-type embedding
Stage 3  delay-aware heterogeneous graph attention (typed projections, edge-type bias, radial-basis delay
         bias, continuous-filter messages scaled by the sender's gate), level read-outs, gated fusion,
         calibration-relative change head and absolute head; masked-node decoder for pretraining.

Batch format (dense; K beats per window, S sensors):
  packets[s]   (B, K, C_s, L)   z-scored beat packets
  desc[s]      (B, K, D)        per-packet descriptors
  latency[s]   (B, K)           event latency of the packet after the R-peak, in ms
  quality[s]   (B, K)           1 if the packet is usable
  beat_time    (B, K)           R-peak time from the window start, in ms
  rr_rel       (B, K)           log(RR / calibration RR)
  beat_mask    (B, K)           1 for real beats (windows are padded to K)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EDGE_NONE, EDGE_TEMPORAL, EDGE_CROSS_SAME, EDGE_CROSS_NEXT, EDGE_SELF = 0, 1, 2, 3, 4


# ----------------------------------------------------------------------------- stage 1
class ConvNeXtBlock1d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.dw = nn.Conv1d(ch, ch, 7, padding=3, groups=ch)
        self.norm = nn.GroupNorm(1, ch)
        self.pw1 = nn.Conv1d(ch, 2 * ch, 1)
        self.pw2 = nn.Conv1d(2 * ch, ch, 1)

    def forward(self, x):
        return x + self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class PacketEncoder(nn.Module):
    """Beat packet (C, L) -> 64-d embedding."""

    def __init__(self, c_in, dim=64, width=32):
        super().__init__()
        self.stem = nn.Conv1d(c_in, width, 7, padding=3)
        self.blocks = nn.Sequential(ConvNeXtBlock1d(width), nn.Conv1d(width, 2 * width, 4, stride=2, padding=1), ConvNeXtBlock1d(2 * width))
        self.out = nn.Linear(2 * width, dim)

    def forward(self, x):  # (N, C, L)
        h = self.blocks(self.stem(x))
        return self.out(h.mean(-1))


class FSQ(nn.Module):
    """Finite scalar quantization (Mentzer et al., 2024) used as a residual bottleneck."""

    def __init__(self, dim=64, levels=(8, 5, 5, 5)):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32))
        self.down = nn.Linear(dim, len(levels))
        self.up = nn.Linear(len(levels), dim)

    def bound(self, z):
        eps = 1e-3
        half = (self.levels - 1) * (1 - eps) / 2
        offset = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half)
        return torch.tanh(z + shift) * half - offset

    def forward(self, x):
        z = self.bound(self.down(x))
        q = z + (torch.round(z) - z).detach()  # straight-through estimator
        q = q / (self.levels // 2)
        return x + self.up(q), q


class HardConcreteGate(nn.Module):
    """L0 gate (Louizos et al., 2018): one gate per node."""

    def __init__(self, dim, beta=2 / 3, gamma=-0.1, zeta=1.1, init_keep=0.9):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.constant_(self.net[-1].bias, math.log(init_keep / (1 - init_keep)))
        self.beta, self.gamma, self.zeta = beta, gamma, zeta

    def forward(self, x):  # (B, N, d) -> gates (B, N), expected L0 (B, N)
        log_alpha = self.net(x).squeeze(-1)
        if self.training:
            u = torch.rand_like(log_alpha).clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + log_alpha) / self.beta)
        else:
            s = torch.sigmoid(log_alpha)
        gate = (s * (self.zeta - self.gamma) + self.gamma).clamp(0, 1)
        l0 = torch.sigmoid(log_alpha - self.beta * math.log(-self.gamma / self.zeta))
        return gate, l0


# ----------------------------------------------------------------------------- stage 2
class LearnableFourier(nn.Module):
    def __init__(self, n_freq=8, out_dim=16):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_freq) * 3.0)
        self.proj = nn.Linear(2 * n_freq, out_dim)

    def forward(self, t):  # (...,) seconds
        a = t[..., None] * self.w
        return self.proj(torch.cat([torch.sin(a), torch.cos(a)], -1))


class RBF(nn.Module):
    """Two radial-basis banks: fine (+-0.2 s, beat-to-beat delay changes) and coarse (+-1.5 s, RR scale)."""

    def __init__(self, n_fine=16, n_coarse=16):
        super().__init__()
        self.register_buffer("mu_f", torch.linspace(-0.2, 0.2, n_fine))
        self.register_buffer("mu_c", torch.linspace(-1.5, 1.5, n_coarse))
        self.g_f = (n_fine / 0.4) ** 2
        self.g_c = (n_coarse / 3.0) ** 2
        self.n = n_fine + n_coarse

    def forward(self, d):  # seconds
        x = d[..., None]
        return torch.cat([torch.exp(-self.g_f * (x - self.mu_f) ** 2), torch.exp(-self.g_c * (x - self.mu_c) ** 2)], -1)


# ----------------------------------------------------------------------------- stage 3
class DelayGraphLayer(nn.Module):
    """Typed multi-head attention on a dense event graph with delay-dependent bias and filters."""

    def __init__(self, n_types, dim=64, heads=4, n_rbf=32, n_edge_types=5):
        super().__init__()
        self.h, self.dk = heads, dim // heads
        self.q = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_types)])
        self.k = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_types)])
        self.v = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_types)])
        self.edge_bias = nn.Embedding(n_edge_types, heads)
        self.delay_bias = nn.Sequential(nn.Linear(n_rbf, 32), nn.GELU(), nn.Linear(32, heads))
        self.delay_filter = nn.Sequential(nn.Linear(n_rbf, 32), nn.GELU(), nn.Linear(32, dim))
        self.o = nn.Linear(dim, dim)
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    @staticmethod
    def typed(mods, x, k_per_type):
        # x (B, N, d); nodes are grouped in blocks of K per sensor type, block i uses projection i
        return torch.cat([mods[i](x[:, i * k_per_type:(i + 1) * k_per_type]) for i in range(len(mods))], 1)

    def forward(self, x, edge_type, rbf, allowed, gate, k_per_type):
        B, N, d = x.shape
        y = self.n1(x)
        q = self.typed(self.q, y, k_per_type).view(B, N, self.h, self.dk).transpose(1, 2)
        k = self.typed(self.k, y, k_per_type).view(B, N, self.h, self.dk).transpose(1, 2)
        v = self.typed(self.v, y, k_per_type).view(B, N, self.h, self.dk).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)  # (B, H, N, N)
        logits = logits + self.edge_bias(edge_type).permute(0, 3, 1, 2) + self.delay_bias(rbf).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~allowed[:, None], float("-inf"))
        att = torch.softmax(logits, -1) * gate[:, None, None, :]  # sender gate scales every message
        filt = torch.sigmoid(self.delay_filter(rbf)).view(B, N, N, self.h, self.dk).permute(0, 3, 1, 2, 4)
        msg = torch.einsum("bhij,bhjd,bhijd->bhid", att, v, filt).transpose(1, 2).reshape(B, N, d)
        x = x + self.o(msg)
        return x + self.ff(self.n2(x))


class AttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))

    def forward(self, x, mask):  # (B, M, d), (B, M) -> (B, d), any-valid (B,)
        s = self.score(x).squeeze(-1).masked_fill(~mask, float("-inf"))
        any_valid = mask.any(-1)
        w = torch.softmax(torch.where(any_valid[:, None], s, torch.zeros_like(s)), -1) * mask
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
        return (w[..., None] * x).sum(1), any_valid


class TimeGate(nn.Module):
    """Elapsed-time gate over three candidate estimates: the last reference reading carried forward, the
    calibration-anchored estimate and the calibration-free estimate. Weights are a softmax over candidates,
    separately for SBP and DBP, conditioned on the time since the reading (and optionally on the cosine distance
    between the current and the calibration embedding). Zero-initialised: equal weights at the start."""

    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, y_last, y_cal, y_free, dt_min, dist):
        z = torch.stack([torch.log1p(dt_min.clamp_min(0)) / math.log1p(240.0), dist], -1)
        w = torch.softmax(self.net(z).view(-1, 2, 3), -1)          # (B, 2 outputs, 3 candidates)
        cands = torch.stack([y_last, y_cal, y_free], -1)            # (B, 2, 3)
        return (w * cands).sum(-1), w


class ResBlock1d(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout)) if (stride != 1 or cin != cout) else nn.Identity()

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.skip(x))


class RawResNetBP(nn.Module):
    """Baseline: 1D ResNet on the raw 10-s ECG + PPG window (per-window z-scored), with the same heads as
    BeatGraphBP (calibration-anchored change head, calibration-free head, optional elapsed-time gate)."""

    def __init__(self, dim=64, time_gate=False, in_ch=2):
        super().__init__()
        self.dim = dim
        # widths chosen so that the parameter count is close to the graph model's (about 0.3 M)
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 24, 7, 2, 3, bias=False), nn.BatchNorm1d(24), nn.ReLU())
        self.blocks = nn.Sequential(ResBlock1d(24, 24, 1), ResBlock1d(24, 48, 2), ResBlock1d(48, 64, 2),
                                    ResBlock1d(64, 96, 2), ResBlock1d(96, 96, 2))
        self.proj = nn.Linear(96, dim)
        self.head_change = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 2))
        self.head_abs = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
        self.time_gate = TimeGate() if time_gate else None

    def forward(self, b, mask_nodes=None):
        x = self.blocks(self.stem(b["raw"]))
        h = self.proj(x.mean(-1))
        B = h.shape[0]
        one = torch.ones(B, 1, device=h.device)
        return {"h": h, "l0": torch.zeros(B, device=h.device), "gate": one, "valid": one}

    def predict_change(self, h, h_cal):
        return self.head_change(torch.cat([h - h_cal, h_cal], -1)) * 10.0

    def predict_abs(self, h):
        return self.head_abs(h) * 10.0

    def fuse(self, y_last, y_cal, y_free, dt_min, dist):
        return self.time_gate(y_last, y_cal, y_free, dt_min, dist)


class StripEncoder(nn.Module):
    """Small 1D CNN over the whole 10-s PPG strip (per-window z-scored), mean and SD pooling over time, so that the
    embedding also reflects how the pulse waveform varies across the strip. About 0.1 M parameters."""

    def __init__(self, dim=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 16, 7, 2, 3, bias=False), nn.BatchNorm1d(16), nn.ReLU())
        self.blocks = nn.Sequential(ResBlock1d(16, 24, 2), ResBlock1d(24, 32, 2), ResBlock1d(32, 48, 2), ResBlock1d(48, 64, 2))
        self.proj = nn.Linear(128, dim)

    def forward(self, x):  # (B, 1, L)
        z = self.blocks(self.stem(x))
        return self.proj(torch.cat([z.mean(-1), z.std(-1)], -1))


class BeatGraphBP(nn.Module):
    def __init__(self, sensors, channels, k_beats=16, packet_len=64, n_desc=8, dim=64, layers=3, heads=4,
                 use_fsq=False, use_gate=True, use_delays=True, complete_graph=False, random_keep=None,
                 mean_fusion=False, time_gate=False, cal_select=False, strip=None):
        super().__init__()
        # strip view: None, "node" (the strip module's embedding, its own change estimate and its own error estimate
        # condition every beat node before message passing) or "level" (the strip embedding is one more level in
        # the stage-3 level fusion). In both cases the strip module is trained by its own heads.
        self.strip = strip if strip in ("node", "level") else None
        if self.strip:
            self.strip_enc = StripEncoder(dim)
            self.strip_head_change = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 2))
            self.strip_head_abs = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
            self.strip_head_err = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 2))
            if self.strip == "node":
                self.strip_cond = nn.Sequential(nn.Linear(2 * dim + 4, dim), nn.GELU(), nn.Linear(dim, 2 * dim))
                nn.init.zeros_(self.strip_cond[-1].weight)
                nn.init.zeros_(self.strip_cond[-1].bias)
            else:
                self.strip_level = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.time_gate = TimeGate() if time_gate else None
        self.cal_select = bool(cal_select and use_gate and random_keep is None)
        self.last_codes = None
        self.mean_fusion = mean_fusion  # ablation: equal weights over the available levels
        self.sensors, self.K, self.dim = list(sensors), k_beats, dim
        S = len(self.sensors)
        self.use_fsq, self.use_gate, self.use_delays = use_fsq, use_gate, use_delays
        self.random_keep = random_keep  # ablation: random gate with a fixed keep rate instead of the learned gate
        self.enc = nn.ModuleDict({s: PacketEncoder(channels[s], dim) for s in self.sensors})
        self.fsq = nn.ModuleDict({s: FSQ(dim) for s in self.sensors}) if use_fsq else None
        self.desc_norm = nn.ModuleDict({s: nn.LayerNorm(n_desc + max(channels.values())) for s in self.sensors})
        self.t_lat = LearnableFourier(8, 16)
        self.beat_pos = nn.Embedding(k_beats, 16)
        self.type_emb = nn.Embedding(S, 16)
        self.node_mlp = nn.Sequential(nn.Linear(dim + n_desc + max(channels.values()) + 16 + 16 + 16 + 1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.mask_token = nn.Parameter(torch.zeros(dim))
        self.gate = HardConcreteGate((dim + n_desc + max(channels.values())) * (2 if self.cal_select else 1)) if use_gate else None
        self.rbf = RBF()
        self.layers = nn.ModuleList([DelayGraphLayer(S, dim, heads, n_rbf=self.rbf.n) for _ in range(layers)])
        self.pool = nn.ModuleList([AttnPool(dim) for _ in range(S)])
        self.cross_edge = nn.Sequential(nn.Linear(2 * dim + self.rbf.n, dim), nn.GELU(), nn.Linear(dim, dim))
        self.cross_pool = AttnPool(dim)
        n_levels = S + 1 + (1 if self.strip == "level" else 0)
        self.level_gate = nn.Sequential(nn.Linear(n_levels * dim, dim), nn.GELU(), nn.Linear(dim, n_levels))
        self.head_change = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 2))
        self.head_abs = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
        self.decoder = nn.ModuleDict({s: nn.Linear(dim, channels[s] * packet_len) for s in self.sensors})
        self.channels, self.packet_len, self.n_desc = channels, packet_len, n_desc
        self.register_buffer("edge_type", self.build_edges(S, k_beats, complete_graph), persistent=False)

    @staticmethod
    def build_edges(S, K, complete=False):
        idx = torch.arange(S * K)
        s, k = idx // K, idx % K
        same_s = s[:, None] == s[None, :]
        dk = (k[:, None] - k[None, :]).abs()
        et = torch.zeros(S * K, S * K, dtype=torch.long)
        if complete:
            et[:] = EDGE_TEMPORAL
        else:
            et[same_s & (dk == 1)] = EDGE_TEMPORAL
            et[~same_s & (dk == 0)] = EDGE_CROSS_SAME
            et[~same_s & (dk == 1)] = EDGE_CROSS_NEXT
        et[idx, idx] = EDGE_SELF
        return et

    def nodes(self, b, mask_nodes=None):
        """Builds node vectors, validity, event times and descriptors for every (sensor, beat)."""
        B, K = b["beat_mask"].shape
        xs, valid, times, raw_in, codes = [], [], [], [], []
        cmax = max(self.channels.values())
        for i, s in enumerate(self.sensors):
            p = b["packets"][s]  # (B, K, C, L)
            z = self.enc[s](p.reshape(B * K, p.shape[2], p.shape[3])).view(B, K, -1)
            if self.fsq is not None:
                z, q = self.fsq[s](z)
                codes.append(q)
            size = b["size"][s]
            size = F.pad(size, (0, cmax - size.shape[-1]))
            d = self.desc_norm[s](torch.cat([b["desc"][s], size], -1))
            lat = b["latency"][s] / 1000.0
            te = self.t_lat(lat)
            pos = self.beat_pos(torch.arange(K, device=p.device))[None].expand(B, K, -1)
            ty = self.type_emb(torch.full((B, K), i, device=p.device, dtype=torch.long))
            rr = b["rr_rel"][..., None]
            xs.append(self.node_mlp(torch.cat([z, d, te, pos, ty, rr], -1)))
            raw_in.append(torch.cat([z, d], -1))
            valid.append(b["beat_mask"].bool() & b["quality"][s].bool())
            times.append((b["beat_time"] + b["latency"][s]) / 1000.0)
        x = torch.cat(xs, 1)
        self.last_codes = torch.cat(codes, 1) if codes else None  # (B, S*K, 4) quantized stage-1 codes
        if mask_nodes is not None:
            x = torch.where(mask_nodes[..., None], self.mask_token.expand_as(x), x)
        return x, torch.cat(valid, 1), torch.cat(times, 1), torch.cat(raw_in, 1)

    def cal_context(self, b):
        """Per-sensor mean stage-1 input (packet code + descriptors) over the valid beats of the given windows."""
        _, valid, _, raw_in = self.nodes(b)
        B, N, D = raw_in.shape
        r = raw_in.view(B, len(self.sensors), self.K, D)
        v = valid.view(B, len(self.sensors), self.K, 1).float()
        return (r * v).sum(2) / v.sum(2).clamp_min(1)   # (B, S, D)

    def strip_embed(self, raw_ppg):
        return self.strip_enc(raw_ppg)

    def strip_outputs(self, b):
        """Strip module: embedding, its own change estimate (relative to the strip embedding of the reading),
        calibration-free estimate and estimated log(1 + |error|) of its change estimate."""
        z = self.strip_enc(b["raw_ppg"])
        zc = b.get("strip_cal")
        zc = z.detach() if zc is None else zc.to(z.dtype)
        zz = torch.cat([z - zc, zc], -1)
        return z, zc, self.strip_head_change(zz) * 10.0, self.strip_head_abs(z) * 10.0, self.strip_head_err(zz)

    def forward(self, b, mask_nodes=None):
        x, valid, t, raw_in = self.nodes(b, mask_nodes)
        B, N, _ = x.shape
        S, K = len(self.sensors), self.K
        strip_out = None
        if self.strip and "raw_ppg" in b:
            z, zc, s_chg, s_abs, s_err = self.strip_outputs(b)
            strip_out = {"strip_change": s_chg, "strip_abs": s_abs, "strip_err": s_err}
            if self.strip == "node":
                # the strip module sends its refined view with labels (its change estimate and its expected error)
                c = self.strip_cond(torch.cat([z, z - zc, s_chg.detach() / 10.0, s_err.detach()], -1))
                gamma, beta = c.chunk(2, -1)
                x = x * (1 + gamma[:, None, :]) + beta[:, None, :]
            else:
                strip_read = self.strip_level(torch.cat([z, z - zc], -1))
        et = self.edge_type[None].expand(B, -1, -1)
        allowed = (et > 0) & valid[:, :, None] & valid[:, None, :]
        allowed = allowed | torch.eye(N, dtype=torch.bool, device=x.device)[None]
        delay = (t[:, None, :] - t[:, :, None]) if self.use_delays else torch.zeros(B, N, N, device=x.device)
        rbf = self.rbf(delay)
        if self.random_keep is not None:
            if self.training:
                gate = (torch.rand(B, N, device=x.device) < self.random_keep).float() * valid
            else:
                gate = torch.full((B, N), float(self.random_keep), device=x.device) * valid
            l0 = torch.zeros(B, N, device=x.device)
        elif self.gate is not None:
            gin = raw_in
            if self.cal_select:
                # calibration-aware selection: the gate also sees how each beat differs from the calibration state
                ctx = b.get("cal_ctx")
                ctxn = raw_in if ctx is None else ctx[:, :, None, :].expand(-1, -1, K, -1).reshape(B, N, -1)
                gin = torch.cat([raw_in, raw_in - ctxn], -1)
            gate, l0 = self.gate(gin)
            gate = gate * valid
        else:
            gate, l0 = valid.float(), torch.zeros(B, N, device=x.device)
        for layer in self.layers:
            x = layer(x, et, rbf, allowed, gate, K)
            x = x * valid[..., None]
        reads, rmask = [], []
        for i in range(S):
            r, m = self.pool[i](x[:, i * K:(i + 1) * K], valid[:, i * K:(i + 1) * K])
            reads.append(r)
            rmask.append(m)
        # coupling read-out over cross-sensor same-beat edges (first sensor -> every other sensor)
        e_feats, e_mask = [], []
        for j in range(1, S):
            xi, xj = x[:, :K], x[:, j * K:(j + 1) * K]
            dij = (t[:, j * K:(j + 1) * K] - t[:, :K]) if self.use_delays else torch.zeros(B, K, device=x.device)
            e_feats.append(self.cross_edge(torch.cat([xi, xj, self.rbf(dij)], -1)))
            e_mask.append(valid[:, :K] & valid[:, j * K:(j + 1) * K])
        if e_feats:
            rc, mc = self.cross_pool(torch.cat(e_feats, 1), torch.cat(e_mask, 1))
        else:
            rc, mc = torch.zeros_like(reads[0]), torch.zeros_like(rmask[0])
        reads.append(rc)
        rmask.append(mc)
        if self.strip == "level":
            have = strip_out is not None
            reads.append(strip_read if have else torch.zeros_like(reads[0]))
            rmask.append(torch.full_like(rmask[0], have))
        R = torch.stack(reads, 1)  # (B, levels, d)
        M = torch.stack(rmask, 1)
        logits = self.level_gate(R.flatten(1))
        if self.mean_fusion:
            logits = torch.zeros_like(logits)
        # A window with no valid level (possible only with a single sensor: the window was kept for a valid beat on a
        # signal the model does not use) gets zero weights and h = 0 instead of a softmax over -inf (NaN). Rows with at
        # least one valid level are computed exactly as before.
        any_level = M.any(1, keepdim=True)
        logits = torch.where(any_level, logits.masked_fill(~M, float("-inf")), torch.zeros_like(logits))
        w = torch.softmax(logits, -1) * any_level
        h = (w[..., None] * R).sum(1)
        out = {"h": h, "level_weights": w, "nodes": x, "valid": valid, "gate": gate, "l0": (l0 * valid).sum(1) / valid.sum(1).clamp_min(1)}
        if strip_out is not None:
            out.update(strip_out)
        return out

    def predict_change(self, h, h_cal):
        return self.head_change(torch.cat([h - h_cal, h_cal], -1)) * 10.0

    def predict_abs(self, h):
        return self.head_abs(h) * 10.0

    def fuse(self, y_last, y_cal, y_free, dt_min, dist):
        return self.time_gate(y_last, y_cal, y_free, dt_min, dist)

    def reconstruct(self, nodes):
        """Masked-node decoder: returns per-sensor packet reconstructions (B, K, C, L)."""
        K = self.K
        out = {}
        for i, s in enumerate(self.sensors):
            out[s] = self.decoder[s](nodes[:, i * K:(i + 1) * K]).view(nodes.shape[0], K, self.channels[s], self.packet_len)
        return out
