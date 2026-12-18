"""Generates the C++ parameter header and the test-bench vector files of one model for the HLS kernels.

Inputs (read only): reports/fpga/export/<model>/ written by code/arch/fpga_export.py (int16 codes, fractional bits,
buffers, reference vectors); the model definition is loaded only for its layer structure.
Outputs: code/hls/gen/<model>/params.h and vec_<k>.bin (skipped if the folder exists).

params.h holds the flat int16 weight array W_ROM, one descriptor per layer (offsets into W_ROM and fractional bits;
see code/hls/common/fxp.h), the batch-norm statistics BN_F (float), constant buffers, the input layout of one window,
and the training mean MU of the outputs.

vec_<k>.bin, little endian: int32 n_cal, n_scored, win_size; float32 windows[(n_cal + n_scored) * win_size];
float32 cuff[2], dt_min[n_scored]; then the references, float32: fix16 h[n_win * 64], cal, free, fused
[n_scored * 2 each], and the same four arrays of the float32 model.
Usage: python -I code/hls/gen_hls_data.py --model f_graph_s0
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = os.path.join(os.path.dirname(HERE), "arch")
sys.path.insert(0, ARCH)
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
import fpga_fixedpoint_eval as E  # noqa: E402
import train as T  # noqa: E402

T.DEV = torch.device("cpu")
NONE = -1000          # fractional bits of a quantization point that does not exist (never used by the kernels)


def cname(name):
    return "M_" + name.replace(".", "_")


def graph_layout(K=16, L=64, NDESC=8):
    parts = [("PK", 2 * K * L), ("SIZE", 2 * K), ("DESC", 2 * K * NDESC), ("LAT", 2 * K), ("QUAL", 2 * K),
             ("BT", K), ("BM", K), ("RR", K)]
    off, lay = 0, {}
    for n, sz in parts:
        lay[n] = off
        off += sz
    return lay, off


def pack_graph_window(z, w, sensors=("ecg", "ppgf")):
    v = []
    v += [z[f"in/packets/{s}"][w, :, 0, :].ravel() for s in sensors]
    v += [z[f"in/size/{s}"][w, :, 0] for s in sensors]
    v += [z[f"in/desc/{s}"][w].ravel() for s in sensors]
    v += [z[f"in/latency/{s}"][w] for s in sensors]
    v += [z[f"in/quality/{s}"][w] for s in sensors]
    v += [z["in/beat_time"][w], z["in/beat_mask"][w], z["in/rr_rel"][w]]
    return np.concatenate(v).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args(ARGV)
    exp_dir = os.path.join(E.OUT, "export", a.model)
    out_dir = os.path.join(HERE, "gen", a.model)
    if os.path.exists(out_dir):
        print("exists, skipped:", out_dir)
        return
    tmp = out_dir + ".part"
    os.makedirs(tmp, exist_ok=True)
    man = json.load(open(os.path.join(exp_dir, "manifest.json")))
    fa, fp = man["activation_frac_bits"], man["parameter_frac_bits"]
    with np.load(os.path.join(exp_dir, "weights_int16.npz")) as wz:
        codes = {k: wz[k] for k in wz.files}
    with np.load(os.path.join(exp_dir, "buffers_float32.npz")) as bz:
        bufs = {k: bz[k] for k in bz.files}
    m, sensors, args, mu = E.load_model(a.model)
    is_graph = getattr(args, "encoder", "graph") == "graph"

    # flat weight array in the order of named_parameters (only exported = inference parameters)
    off, order, total = {}, [], 0
    for n, p in m.named_parameters():
        if n in codes:
            if tuple(codes[n].shape) != tuple(p.shape):
                raise SystemExit(f"shape mismatch {n}")
            off[n] = total
            order.append(n)
            total += codes[n].size
    if total != man["parameter_values"]:
        raise SystemExit("parameter count mismatch")
    bn_vals, bn_off = [], {}

    def bn_stats(name):
        mean, var = bufs[name + ".running_mean"], bufs[name + ".running_var"]
        bn_off[name] = (len(bn_vals), len(bn_vals) + mean.size)
        bn_vals.extend(mean.tolist())
        bn_vals.extend(var.tolist())
        return bn_off[name]

    def fact(key):
        return fa.get(key, NONE)

    # layer descriptors: tables of ints loaded into the kernel at start-up (mode 2), so that every layer type is
    # one hardware instance; I_<name> is the index of a layer in its table, M_<name> reads that entry
    fields = {"Lin": 8, "Cnv": 12, "Nrm": 9, "Emb": 5, "Par": 3}
    tabs = {k: [] for k in fields}
    lines = []

    def add(kind, name, vals):
        if len(vals) != fields[kind]:
            raise SystemExit(f"descriptor size {kind} {name}")
        idx = len(tabs[kind])
        tabs[kind].append([int(v) for v in vals])
        lines.append(f"#define I_{cname(name)[2:]} {idx}")
        lines.append(f"#define {cname(name)} (T_{kind}[{idx}])")

    for name, mod in m.named_modules():
        if name == "":
            continue
        w = name + ".weight"
        b = name + ".bias"
        if isinstance(mod, (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.BatchNorm1d)) and abs(mod.eps - 1e-5) > 0:
            raise SystemExit(f"eps of {name} is not 1e-5")
        if isinstance(mod, torch.nn.Linear):
            if w not in off:
                continue
            add("Lin", name, [off[w], fp[w], off.get(b, -1), fp.get(b, 0), fact(name + ":in"), fact(name + ":out"),
                              mod.in_features, mod.out_features])
        elif isinstance(mod, torch.nn.Conv1d):
            if w not in off:
                continue
            add("Cnv", name, [off[w], fp[w], off.get(b, -1), fp.get(b, 0), fact(name + ":in"), fact(name + ":out"),
                              mod.in_channels, mod.out_channels, mod.kernel_size[0], mod.stride[0], mod.padding[0],
                              mod.groups])
        elif isinstance(mod, (torch.nn.LayerNorm, torch.nn.GroupNorm)):
            n_feat = mod.normalized_shape[0] if isinstance(mod, torch.nn.LayerNorm) else mod.num_channels
            if isinstance(mod, torch.nn.GroupNorm) and mod.num_groups != 1:
                raise SystemExit("only GroupNorm(1, C) is implemented")
            add("Nrm", name, [off[w], fp[w], off[b], fp[b], fact(name + ":out"), n_feat, 0, 0, 0])
        elif isinstance(mod, torch.nn.BatchNorm1d):
            mo, vo = bn_stats(name)
            add("Nrm", name, [off[w], fp[w], off[b], fp[b], fact(name + ":out"), mod.num_features, 1, mo, vo])
        elif isinstance(mod, torch.nn.Embedding):
            add("Emb", name, [off[w], fp[w], fact(name + ":out"), mod.num_embeddings, mod.embedding_dim])
    for n in order:  # plain parameters that are not part of the modules above
        parent, _, leaf = n.rpartition(".")
        mod = m.get_submodule(parent) if parent else m
        if not isinstance(mod, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.LayerNorm, torch.nn.GroupNorm,
                                torch.nn.BatchNorm1d, torch.nn.Embedding)):
            add("Par", n, [off[n], fp[n], codes[n].size])
    desc_flat = [v for k in fields for row in tabs[k] for v in row]
    if len(desc_flat) > 4096:
        raise SystemExit("descriptor table larger than the kernel port depth (4096)")
    lines.insert(0, "\n".join([f"#define N_{k} {len(tabs[k])}" for k in fields] + [f"#define NDESC {len(desc_flat)}"] +
                              [f"static {k} T_{k}[N_{k} > 0 ? N_{k} : 1];" for k in fields] +
                              ["static const int DESC_INIT[NDESC] = {" + ",".join(map(str, desc_flat)) + "};"]))

    h = ["// Generated by code/hls/gen_hls_data.py from reports/fpga/export/" + a.model + "; do not edit.",
         "#ifndef PARAMS_H", "#define PARAMS_H", '#include "../../common/fxp.h"',
         f"#define NW {total}", f"#define NBN {max(len(bn_vals), 1)}",
         f"static const float MU[2] = {{{mu[0]:.9e}f, {mu[1]:.9e}f}};"]
    if is_graph:
        lay, win = graph_layout()
        h += [f"#define IN_{k} {v}" for k, v in lay.items()] + [f"#define WIN_SZ {win}"]
        et = bufs["edge_type"].astype(np.int64)
        h.append("static const unsigned char EDGE_TYPE[32][32] = {" + ",".join(
            "{" + ",".join(str(int(x)) for x in row) + "}" for row in et) + "};")
        h.append("static const float RBF_MU_F[16] = {" + ",".join(f"{x:.9e}f" for x in bufs["rbf.mu_f"]) + "};")
        h.append("static const float RBF_MU_C[16] = {" + ",".join(f"{x:.9e}f" for x in bufs["rbf.mu_c"]) + "};")
        h.append(f"static const float RBF_G_F = {np.float32(m.rbf.g_f):.9e}f;")
        h.append(f"static const float RBF_G_C = {np.float32(m.rbf.g_c):.9e}f;")
    else:
        h += ["#define WIN_SZ 1250"]
    if not is_graph:
        # residual blocks of the four stages (encoder children 4..7) in execution order
        rows = []
        for si in (4, 5, 6, 7):
            for bi, blk in enumerate(m.enc[si]):
                base = f"enc.{si}.{bi}"
                idp = list(blk.idpath)
                kinds = [type(x).__name__ for x in idp]
                ic = [i for i, x in enumerate(idp) if type(x).__name__ == "ConvLayer"]
                pool = "AvgPool1d" in kinds
                if pool and (kinds[0] != "AvgPool1d" or not idp[0].ceil_mode or idp[0].kernel_size[0] != 2):
                    raise SystemExit(f"unexpected identity path in {base}: {kinds}")
                if any(k not in ("AvgPool1d", "ConvLayer") for k in kinds):
                    raise SystemExit(f"unexpected identity path in {base}: {kinds}")
                cv = [f"{base}.convs.{j}" for j in range(3)]
                idc = f"{base}.idpath.{ic[0]}" if ic else cv[2]
                stride = blk.convs[1][0].stride[0]
                ix = lambda s: "I_" + cname(s)[2:]
                rows.append("{" + ", ".join([ix(cv[0] + ".0"), ix(cv[0] + ".1"), ix(cv[1] + ".0"),
                                             ix(cv[1] + ".1"), ix(cv[2] + ".0"), ix(cv[2] + ".1"),
                                             ix(idc + ".0"), ix(idc + ".1"), str(int(bool(ic))),
                                             str(int(pool)), str(stride)]) + "}")
        lines.append("// indices into T_Cnv (c*, ic) and T_Nrm (b*, ib)")
        lines.append("struct XBlock { int c0, b0, c1, b1, c2, b2, ic, ib, has_ic, pool, stride; };")
        lines.append(f"#define NBLK {len(rows)}")
        lines.append("static const XBlock XB[NBLK] = {\n" + ",\n".join(rows) + "};")
    h.append("static const float BN_F[NBN] = {" + (",".join(f"{x:.9e}f" for x in bn_vals) if bn_vals else "0.0f") + "};")
    h += lines
    allc = np.concatenate([codes[n].ravel().astype(np.int16) for n in order])
    body = ",\n".join(",".join(str(int(x)) for x in allc[i:i + 32]) for i in range(0, allc.size, 32))
    h.append("static const code_t W_ROM[NW] = {\n" + body + "\n};")
    h.append("#endif")
    with open(os.path.join(tmp, "params.h"), "w") as f:
        f.write("\n".join(h) + "\n")

    # test-bench vectors
    for k in range(len(man["vectors"])):
        z = np.load(os.path.join(exp_dir, f"vectors_{k}.npz"))
        nc, ns = int(z["n_cal"]), int(z["n_scored"])
        n_win = nc + ns
        if is_graph:
            wins = np.concatenate([pack_graph_window(z, w) for w in range(n_win)])
            win_sz = graph_layout()[1]
        else:
            wins = z["in/raw"][:, 0, :].astype(np.float32).ravel()
            win_sz = 1250
        if not np.all(np.isfinite(wins)):
            raise SystemExit(f"non-finite input in vector {k}")
        if wins.size != n_win * win_sz:
            raise SystemExit("window size mismatch")
        with open(os.path.join(tmp, f"vec_{k}.bin"), "wb") as f:
            f.write(struct.pack("<3i", nc, ns, win_sz))
            for arr in (wins, z["cuff_sbp_dbp"], z["elapsed_min"],
                        z["fix16/h"], z["fix16/cal"], z["fix16/free"], z["fix16/fused"],
                        z["fp32/h"], z["fp32/cal"], z["fp32/free"], z["fp32/fused"]):
                f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    os.replace(tmp, out_dir)
    print("written", out_dir, "weights", total, "layers", len(lines), "bn values", len(bn_vals))


if __name__ == "__main__":
    main()
