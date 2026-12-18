"""Export of the 16-bit fixed-point model and reference test vectors for the HLS implementation.

Boundary (identical for both models):
  programmable logic   the whole learned estimator for one reading: network forward of every calibration and scored
                       window, calibration context and mean calibration embedding, change head, absolute head and
                       elapsed-time gate. Linear and convolution layers use 16-bit fixed point as in
                       fpga_fixedpoint_eval.py (fix16); normalization and the non-linear functions stay in floating
                       point, as in that emulation.
  processor            beat detection, packet building and per-window z-scoring (input preparation), and the cuff
                       values of the reading.

Writes, per model, reports/fpga/export/<model>/ (skipped if it exists):
  weights_int16.npz     every parameter read by inference, as int16 codes (value = code * 2**-frac_bits)
  buffers_float32.npz   constant buffers read by inference (edge types, radial-basis centres, batch-norm statistics)
  vectors_<k>.npz       one reading per person: inputs of every window, cuff values, elapsed times, and the expected
                        embeddings and estimates of the fix16 model and of the float32 model
  intermediates_0.npz   quantized output of every hooked layer for reading 0 (layer-by-layer debugging)
  manifest.json         fractional bits of every parameter and activation, file hashes, and the checks below
Checks (the script stops if one fails):
  1  int16 codes times 2**-f equal the fix16 parameters exactly
  2  a model rebuilt from the exported codes reproduces the fix16 estimates exactly
  3  the exported estimates equal train.predict_groups on the same reading exactly
Vectors come from selection-half persons that were not used to set the activation ranges, on the CPU in float32.
Usage: python -I code/arch/fpga_export.py --model f_graph_s0
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
import fpga_fixedpoint_eval as E  # noqa: E402
import train as T  # noqa: E402

BITS = 16
N_READINGS = 4
MAX_SCORED = 10


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    if isinstance(x, dict):
        return {k: to_np(v) for k, v in x.items()}
    return x


def flat(prefix, x, out):
    """Flattens the nested input dict to npz keys such as 'packets/ecg'."""
    if isinstance(x, dict):
        for k, v in x.items():
            flat(f"{prefix}/{k}" if prefix else k, v, out)
    else:
        out[prefix] = x


def run_reading(m, sensors, args, mu, s, group, record_layers=False):
    """One reading through train.predict_groups, recording the inputs and outputs of every network forward."""
    calls, layers, hooks = [], {}, []
    hooks.append(m.register_forward_pre_hook(lambda mo, inp: calls.append({"in": to_np(inp[0])}) and None))
    hooks.append(m.register_forward_hook(lambda mo, inp, out: calls[-1].update(h=to_np(out["h"])) and None))
    if record_layers:
        for name, mod in m.named_modules():
            if isinstance(mod, E.ACT_TYPES + E.OUT_ONLY):
                hooks.append(mod.register_forward_hook(
                    lambda mo, inp, out, k=name: layers.setdefault(k, []).append(to_np(E.first_tensor(out))) and None))
    rng = np.random.default_rng(0)
    with torch.no_grad():
        r = T.predict_groups(m, sensors, s, args, mu, [group], 0.0, rng)
    for h in hooks:
        h.remove()
    return r, calls, layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args(ARGV)
    out_dir = os.path.join(E.OUT, "export", a.model)
    if os.path.exists(out_dir):
        print("exists, skipped:", out_dir)
        return
    tmp_dir = out_dir + ".part"
    os.makedirs(tmp_dir, exist_ok=True)
    T.DEV = torch.device("cpu")          # reference vectors on the CPU, float32, no autocast
    E.set_autocast(False)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)

    rpath = os.path.join(E.OUT, f"ranges_{a.model}.json")
    rj = json.load(open(rpath))
    ranges, cal_persons = rj["ranges"], set(rj["calibration_persons"])
    prof = json.load(open(os.path.join(E.OUT, f"profile_{a.model}.json")))
    not_read = set(prof["parameters_not_read"])

    # float32 reference model and fix16 model
    m32, sensors, args, mu = E.load_model(a.model)
    mfx, _, _, _ = E.load_model(a.model)
    q, n_mod = E.apply_fixed(mfx, ranges, BITS)

    # parameters: int16 codes and fractional bits (same rule as apply_fixed)
    codes, pfrac = {}, {}
    p32 = dict(m32.named_parameters())
    for name, p in mfx.named_parameters():
        f = E.frac_bits(float(p32[name].detach().abs().max()), BITS)
        c = torch.round(p32[name].detach().float() * (2.0 ** f)).clamp(-2 ** (BITS - 1), 2 ** (BITS - 1) - 1)
        back = (c / (2.0 ** f)).to(p.dtype)
        if not torch.equal(back, p.detach()):
            raise SystemExit(f"check 1 failed: {name}")
        if name in not_read:
            continue
        codes[name] = c.to(torch.int16).numpy()
        pfrac[name] = int(f)
    buffers = {n: b.detach().cpu().numpy() for n, b in m32.named_buffers()
               if n in prof["buffers_read"] or "running_" in n}
    np.savez_compressed(os.path.join(tmp_dir, "weights_int16.npz"), **codes)
    np.savez_compressed(os.path.join(tmp_dir, "buffers_float32.npz"), **buffers)

    # check 2: model rebuilt from the exported codes
    mrb, _, _, _ = E.load_model(a.model)
    E.apply_fixed(mrb, ranges, BITS)                 # registers the same activation hooks
    with torch.no_grad():
        with np.load(os.path.join(tmp_dir, "weights_int16.npz")) as w:    # closed before the folder is renamed
            for name, p in mrb.named_parameters():
                if name in codes:
                    p.copy_(torch.from_numpy(w[name].astype(np.float32)) / (2.0 ** pfrac[name]))

    persons = [s for s in E.load_split("val_select") if s.sid not in cal_persons][:N_READINGS]
    checks = {"check1_codes_equal_fix16_parameters": True}
    max_diff_rebuilt, max_diff_groups, vec_meta = 0.0, 0.0, []
    for k, s in enumerate(persons):
        cal, test, cal_end = T.anchor_schedule(s, None)[0]
        group = (cal, test[:MAX_SCORED], cal_end)
        r_fx, calls_fx, layers = run_reading(mfx, sensors, args, mu, s, group, record_layers=(k == 0))
        r_rb, _, _ = run_reading(mrb, sensors, args, mu, s, group)
        r_32, calls_32, _ = run_reading(m32, sensors, args, mu, s, group)
        r_ref = T.predict_groups(mfx, sensors, s, args, mu, [group], 0.0, np.random.default_rng(0))
        for key in ("cal", "free", "fused"):
            max_diff_rebuilt = max(max_diff_rebuilt, float(np.abs(r_rb[key] - r_fx[key]).max()))
            max_diff_groups = max(max_diff_groups, float(np.abs(r_ref[key] - r_fx[key]).max()))
        if len(calls_fx) != 1:
            raise SystemExit(f"expected one network call per reading, got {len(calls_fx)}")
        vec = {}
        flat("in", calls_fx[0]["in"], vec)
        vec.update({
            "n_cal": np.int32(cal.size), "n_scored": np.int32(group[1].size),
            "cuff_sbp_dbp": np.array([s.sbp[cal].mean(), s.dbp[cal].mean()], np.float32),
            "elapsed_min": r_fx["dt"].astype(np.float32), "mu": mu.astype(np.float32),
            "label_sbp_dbp": r_fx["y"].astype(np.float32),
            "fix16/h": calls_fx[0]["h"], "fix16/cal": r_fx["cal"], "fix16/free": r_fx["free"],
            "fix16/fused": r_fx["fused"],
            "fp32/h": calls_32[0]["h"], "fp32/cal": r_32["cal"], "fp32/free": r_32["free"],
            "fp32/fused": r_32["fused"],
        })
        np.savez_compressed(os.path.join(tmp_dir, f"vectors_{k}.npz"), **vec)
        vec_meta.append({"file": f"vectors_{k}.npz", "person": s.sid, "n_cal": int(cal.size),
                         "n_scored": int(group[1].size),
                         "fix16_minus_fp32_fused_max_abs": float(np.abs(r_fx["fused"] - r_32["fused"]).max())})
        if k == 0:
            np.savez_compressed(os.path.join(tmp_dir, "intermediates_0.npz"),
                                **{f"{n}#{i}": v for n, lst in layers.items() for i, v in enumerate(lst)})
    checks["check2_rebuilt_max_abs_diff"] = max_diff_rebuilt
    checks["check3_vs_predict_groups_max_abs_diff"] = max_diff_groups
    if max_diff_rebuilt != 0.0 or max_diff_groups != 0.0:
        raise SystemExit(f"check failed: {checks}")

    ckpt = os.path.join(T.RUNS, a.model + ".pt")
    man = {
        "model": a.model, "bits": BITS, "rounding": "round half to even (torch.round), saturation",
        "value_rule": "value = int16_code * 2**-frac_bits",
        "boundary": __doc__.split("Writes, per model")[0].strip(),
        "parameters_exported": len(codes), "parameter_values": int(sum(v.size for v in codes.values())),
        "parameters_not_exported_training_only": sorted(not_read),
        "parameter_frac_bits": pfrac,
        "activation_frac_bits": {kk: E.frac_bits(v, BITS) for kk, v in ranges.items()},
        "activation_quantization": "inputs and outputs of Linear/Conv1d, outputs of LayerNorm/BatchNorm1d/Embedding/GroupNorm",
        "hooked_linear_conv": n_mod, "vectors": vec_meta, "checks": checks,
        "sha256": {"checkpoint": sha256(ckpt), "ranges": sha256(rpath),
                   "export_script": sha256(os.path.abspath(__file__)),
                   "emulation_script": sha256(os.path.join(HERE, "fpga_fixedpoint_eval.py"))},
        "torch": torch.__version__, "numpy": np.__version__,
    }
    for fn in sorted(os.listdir(tmp_dir)):
        man["sha256"][fn] = sha256(os.path.join(tmp_dir, fn))
    with open(os.path.join(tmp_dir, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    os.replace(tmp_dir, out_dir)
    print(json.dumps({"parameters_exported": man["parameters_exported"], "parameter_values": man["parameter_values"],
                      "checks": checks, "vectors": vec_meta}, indent=1))


if __name__ == "__main__":
    main()
