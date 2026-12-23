#!/usr/bin/env python3
"""Bisect layer-0 GDN against authenticated llama.cpp CPU captures at positions 0,1.

Capture arrays are authentic llama callbacks. Projections, PP2-stage values,
recurrent states, and gated replays below are CPU-derived and labeled as such.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"

MANIFEST_SHA = "a903912836711a1b3566e3db5a357dac9f823601b4a28d5187b6e94b1bf80d4a"
EXTENDED_MANIFEST_SHA = "9b84e411334889a949f8d71150db58b5646349c165f8ae3d4345b3aa84b6ec23"
MODEL_SHA = "db17acbca53da5a7b0e861175b198cc6fd467865e99d1ad53d9dca584257a1a1"
TOKEN_IDS = [6205, 161421]
EPS = 1e-6
HIDDEN, CHANNELS, GROUPS, HEADS, WIDTH = 5120, 10240, 16, 48, 128
EXPECTED = {
    "attn_norm-0": ((5120, 2, 1, 1), 1),
    "attn_output-0": ((128, 48, 2, 1), 2),
    "attn_post_norm-0": ((5120, 2, 1, 1), 1),
    "attn_residual-0": ((5120, 2, 1, 1), 1),
    "beta_sigmoid-0": ((1, 48, 2, 1), 2),
    "conv_output_raw-0": ((10240, 2, 1, 1), 1),
    "conv_output_silu-0": ((10240, 2, 1, 1), 1),
    "final_output-0": ((6144, 2, 1, 1), 1),
    "gate-0": ((48, 2, 1, 1), 1),
    "k_conv_predelta-0": ((128, 16, 2, 1), 2),
    "linear_attn_out-0": ((5120, 2, 1, 1), 1),
    "linear_attn_qkv_mixed-0": ((10240, 2, 1, 1), 1),
    "q_conv_predelta-0": ((128, 16, 2, 1), 2),
    "v_conv_predelta-0": ((128, 48, 2, 1), 2),
}
EXTENDED_EXPECTED = {
    **EXPECTED,
    "z-0": ((6144, 2, 1, 1), 1),
    "ffn_out-0": ((5120, 2, 1, 1), 1),
    "l_out-0": ((5120, 2, 1, 1), 1),
}


class Blocked(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise Blocked(reason)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(value, np) -> str:
    return hashlib.sha256(np.ascontiguousarray(value, dtype="<f4").tobytes()).hexdigest()


def read_capture(path: Path, model_path: Path, np, *, allow_extended=False):
    path = Path(path)
    require(not path.is_symlink(), "capture manifest must not be a symlink")
    path = path.resolve(strict=True)
    actual_sha = sha256_file(path)
    require(actual_sha == MANIFEST_SHA or
            (allow_extended and actual_sha == EXTENDED_MANIFEST_SHA),
            "capture manifest SHA mismatch")
    expected = EXTENDED_EXPECTED if actual_sha == EXTENDED_MANIFEST_SHA else EXPECTED
    manifest = json.loads(path.read_text(encoding="utf-8"))
    require(manifest.get("schema") == "h27.reliability-layer0-downstream-cb.v1" and
            manifest.get("status") == "CAPTURED_NOT_INDEPENDENTLY_COMPARED" and
            manifest.get("backend") == "llama.cpp-cpu-only" and
            manifest.get("cpu_only_build") is True and
            manifest.get("gpu_backend_loaded") is False and
            manifest.get("n_gpu_layers") == 0,
            "capture CPU/backend provenance mismatch")
    require(manifest.get("prompt_ids") == TOKEN_IDS and
            manifest.get("absolute_positions") == [0, 1] and
            manifest.get("one_contiguous_decode_batch") is True and
            manifest.get("layer") == 0,
            "capture token/position/batch mismatch")
    require(manifest.get("tensor_data_format") == "little-endian-fp32-ne0-fastest",
            "unsupported capture tensor layout")
    require(manifest.get("model_sha256") == MODEL_SHA and
            manifest.get("model_bytes") == model_path.stat().st_size and
            Path(manifest.get("model_path", "")).resolve() == model_path.resolve(),
            "capture GGUF identity/path mismatch")
    tensors = manifest.get("tensors")
    require(isinstance(tensors, list) and len(tensors) == len(expected) and
            {r.get("name") for r in tensors} == set(expected) and
            set(manifest.get("requested_stages", [])) == set(expected) and
            manifest.get("callback_ready_count") == len(expected) and
            manifest.get("callback_ask_count") == len(expected),
            "capture callback set/count mismatch")

    captured, records = {}, {}
    folder = path.parent
    for record in tensors:
        name = record["name"]
        shape, token_axis = expected[name]
        source_strides = record.get("source_strides_bytes", ())
        require(tuple(record.get("shape", ())) == shape and
                record.get("token_axis") == token_axis and
                len(source_strides) == 4 and source_strides[0] == 4 and
                all(type(s) is int and s > 0 for s in source_strides) and
                record.get("source_type") == "f32" and record.get("buffer") == "CPU",
                f"{name}: shape/axis/stride/type/buffer mismatch")
        filename = record.get("file")
        require(filename == name + ".f32" and Path(filename).name == filename,
                f"{name}: unsafe callback filename")
        tensor_path = folder / filename
        require(tensor_path.is_file() and not tensor_path.is_symlink(),
                f"{name}: callback file missing or aliased")
        count = math.prod(shape)
        require(record.get("elements") == count and record.get("bytes") == count * 4 and
                tensor_path.stat().st_size == count * 4,
                f"{name}: callback byte/element count mismatch")
        digest = sha256_file(tensor_path)
        require(digest == record.get("sha256"), f"{name}: callback SHA mismatch")
        values = np.fromfile(tensor_path, dtype="<f4")
        require(values.size == count and bool(np.isfinite(values).all()),
                f"{name}: callback values malformed/nonfinite")
        # Verified contiguous ne0-fastest storage puts each token in one block.
        captured[name] = values.reshape((2, -1))
        records[name] = {"shape_ne0_fastest": list(shape), "token_axis": token_axis,
                         "source_strides_bytes": list(source_strides),
                         "sha256": digest, "bytes": count * 4}
    expected_files = {r["file"] for r in tensors} | {path.name}
    actual_files = {p.name for p in folder.iterdir() if p.is_file()}
    require(actual_files == expected_files, "capture folder has missing/extra files")
    return manifest, captured, records


def compare(reference, candidate, np):
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    require(a.shape == b.shape and a.size > 0 and bool(np.isfinite(a).all()) and
            bool(np.isfinite(b).all()), "invalid comparison arrays")
    d = a - b
    i = int(np.argmax(np.abs(d)))
    return {"shape": list(a.shape), "max_abs": float(np.max(np.abs(d))),
            "rmse": float(np.sqrt(np.mean(d * d))),
            "mean_abs": float(np.mean(np.abs(d))), "worst_flat_index": i,
            "reference_at_worst": float(a.reshape(-1)[i]),
            "candidate_at_worst": float(b.reshape(-1)[i])}


def by_position(reference, candidate, np):
    return {f"position_{i}": compare(reference[i], candidate[i], np) for i in (0, 1)}


def summary(value, np):
    a = np.asarray(value, dtype=np.float32)
    return {"shape": list(a.shape), "sha256_f32": sha256_array(a, np),
            "min": float(np.min(a)), "max": float(np.max(a)),
            "rms": float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))}


def pp2_step(q, k, v, beta, gamma, previous, np):
    """Float32 state / FP64 reductions mirroring kernels/src/gdn_step.cu CPU path."""
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    beta = np.asarray(beta, dtype=np.float32)
    gamma = np.asarray(gamma, dtype=np.float32)
    state = np.asarray(previous, dtype=np.float32).copy()
    decay = np.asarray(np.exp(gamma), dtype=np.float32)
    state = (state * decay[:, None, None]).astype(np.float32)
    k64, q64 = k.astype(np.float64), q.astype(np.float64)
    state64 = state.astype(np.float64)
    prediction = np.zeros(v.shape, dtype=np.float64)
    for i in range(k.shape[1]):
        prediction += state64[:, i, :] * k64[:, i, None]
    innovation = (v.astype(np.float64) - prediction) * beta.astype(np.float64)[:, None]
    update = (k64[:, :, None] * innovation[:, None, :]).astype(np.float32)
    state = (state + update).astype(np.float32)
    state64 = state.astype(np.float64)
    output = np.zeros(v.shape, dtype=np.float64)
    for i in range(q.shape[1]):
        output += state64[:, i, :] * q64[:, i, None]
    return output.astype(np.float32), state


def pp2_sequence(q, k, v, beta, gamma, np):
    state = np.zeros((HEADS, WIDTH, WIDTH), dtype=np.float32)
    outputs, states = [], []
    for t in (0, 1):
        output, state = pp2_step(q[t], k[t], v[t], beta[t], gamma[t], state, np)
        outputs.append(output)
        states.append(state.copy())
    return np.stack(outputs), np.stack(states)


def llama_equation_sequence(q, k, v, beta, gamma, equation_ref, np):
    state = np.zeros((HEADS, WIDTH, WIDTH), dtype=np.float64)
    outputs, states = [], []
    for t in (0, 1):
        output, state, _ = equation_ref.delta_step(
            q[t], k[t], v[t], beta[t], gamma[t], state, np)
        outputs.append(np.asarray(output, dtype=np.float32))
        states.append(state.copy())
    return np.stack(outputs), np.stack(states)


def run(manifest_path: Path, gguf_path: Path, source_root: Path,
        llama_root: Path, output_path: Path):
    import numpy as np

    source_root, llama_root = source_root.resolve(), llama_root.resolve()
    sys.path[:0] = [str(source_root), str(source_root / "tests"),
                    str(source_root / "experiments")]
    from scripts.block0_corrected_ref import GGUF, bf16_to_f32, rms
    import reliability_layer0_conv_q8_cpu as capture_ref
    import reliability_layer0_gdn_q8_cpu as pp2_ref
    import llama_gdn_layer0_independent_cpu_ref as equation_ref

    require(gguf_path.is_file() and gguf_path.stat().st_size > 0,
            "GGUF missing/empty")
    manifest, cap, capture_records = read_capture(manifest_path, gguf_path, np)
    llama_sources = equation_ref.verify_installed_llama(llama_root)
    pp2_sources = pp2_ref.inspect_source_contract(source_root, llama_root, np)

    x = cap["attn_norm-0"]
    conv = cap["conv_output_silu-0"]
    q_capture = cap["q_conv_predelta-0"].reshape(2, GROUPS, WIDTH)
    k_capture = cap["k_conv_predelta-0"].reshape(2, GROUPS, WIDTH)
    v_capture = cap["v_conv_predelta-0"].reshape(2, HEADS, WIDTH)
    beta_capture = cap["beta_sigmoid-0"].reshape(2, HEADS)
    gamma_capture = cap["gate-0"].reshape(2, HEADS)
    output_capture = cap["attn_output-0"].reshape(2, HEADS, WIDTH)
    final_capture = cap["final_output-0"]

    q8_inputs = {f"position_{t}": capture_ref.quant_q8_1_per32(x[t], np)
                 for t in (0, 1)}
    beta_derived, gamma_derived, z_derived = {}, {}, {}
    with gguf_path.open("rb") as fh:
        gguf = GGUF(fh, np)
        epsilon = equation_ref.gguf_rms_epsilon(gguf)

        beta_w = pp2_ref.guarded_matrix(
            gguf, "blk.0.ssm_beta.weight", "nvfp4", (HEADS, HIDDEN), np)
        beta_pre = pp2_ref.matvec_panel(beta_w, q8_inputs, np)
        del beta_w
        beta_derived = {key: pp2_ref.sigmoid(value, np)
                        for key, value in beta_pre.items()}

        alpha_w = pp2_ref.guarded_matrix(
            gguf, "blk.0.ssm_alpha.weight", "f32", (HEADS, HIDDEN), np)
        alpha = pp2_ref.matvec_panel(
            alpha_w, {f"position_{t}": x[t] for t in (0, 1)}, np)
        del alpha_w
        a_negative = pp2_ref.guarded_matrix(
            gguf, "blk.0.ssm_a", "f32", (HEADS,), np)
        dt_bias = pp2_ref.guarded_matrix(
            gguf, "blk.0.ssm_dt.bias", "f32", (HEADS,), np)
        require(bool((a_negative < 0).all()), "GGUF ssm_a is not negative")
        for t in (0, 1):
            key = f"position_{t}"
            biased = pp2_ref.f32(alpha[key] + dt_bias, np)
            softplus = pp2_ref.softplus_source(biased, np)
            gamma_derived[key] = pp2_ref.f32(a_negative * softplus, np)

        gate_w = pp2_ref.guarded_matrix(
            gguf, "blk.0.attn_gate.weight", "nvfp4", (HEADS * WIDTH, HIDDEN), np)
        z_derived = pp2_ref.matvec_panel(gate_w, q8_inputs, np)
        del gate_w
        norm_weights = pp2_ref.guarded_matrix(
            gguf, "blk.0.ssm_norm.weight", "f32", (WIDTH,), np)

        out_w = pp2_ref.guarded_matrix(
            gguf, "blk.0.ssm_out.weight", "nvfp4", (HIDDEN, HEADS * WIDTH), np)
        output_projection = [pp2_ref.matvec_panel(out_w, {
            "q8_1": capture_ref.quant_q8_1_per32(row, np),
            "bf16_rne": capture_ref.round_bf16_rne(row, np),
            "fp32": row,
        }, np) for row in final_capture]
        del out_w
        embedding = bf16_to_f32(gguf.tensor("token_embd.weight", "bf16")[TOKEN_IDS], np)
        post_norm = pp2_ref.guarded_matrix(
            gguf, "blk.0.post_attention_norm.weight", "f32", (HIDDEN,), np)

    q_derived_raw, k_derived, pp2_heads = [], [], []
    for t in (0, 1):
        parts = pp2_ref.split_and_qk_norm(conv[t], np)
        pp2_heads.append(parts)
        q16 = np.asarray(conv[t, :GROUPS * WIDTH], dtype=np.float32).reshape(GROUPS, WIDTH)
        k16 = np.asarray(conv[t, GROUPS * WIDTH:2 * GROUPS * WIDTH],
                          dtype=np.float32).reshape(GROUPS, WIDTH)
        qsum = np.sum(q16 * q16, axis=1, dtype=np.float32)
        ksum = np.sum(k16 * k16, axis=1, dtype=np.float32)
        iq = np.asarray(np.float32(1) / np.sqrt(qsum + np.float32(EPS)), dtype=np.float32)
        ik = np.asarray(np.float32(1) / np.sqrt(ksum + np.float32(EPS)), dtype=np.float32)
        q_derived_raw.append(pp2_ref.f32(q16 * iq[:, None], np))
        k_derived.append(pp2_ref.f32(k16 * ik[:, None], np))
    q_derived_raw, k_derived = np.stack(q_derived_raw), np.stack(k_derived)
    q_heads = np.stack([parts["q_norm"] for parts in pp2_heads])
    k_heads = np.stack([parts["k_norm"] for parts in pp2_heads])
    v_heads = np.stack([parts["v"] for parts in pp2_heads])

    head_index = np.arange(HEADS) % GROUPS
    q_capture_repeated = q_capture[:, head_index, :]
    k_capture_repeated = k_capture[:, head_index, :]
    q_capture_scaled = pp2_ref.f32(
        q_capture_repeated * np.float32(1.0 / math.sqrt(WIDTH)), np)

    llama_math, llama_math_states = llama_equation_sequence(
        q_capture_repeated, k_capture_repeated, v_capture,
        beta_capture.astype(np.float64), gamma_capture.astype(np.float64),
        equation_ref, np)
    pp2_shared, pp2_shared_states = pp2_sequence(
        q_capture_scaled, k_capture_repeated, v_capture,
        beta_capture, gamma_capture, np)
    pp2_postconv, pp2_postconv_states = pp2_sequence(
        q_heads, k_heads, v_heads, beta_capture, gamma_capture, np)
    beta_full = np.stack([beta_derived[f"position_{t}"] for t in (0, 1)])
    gamma_full = np.stack([gamma_derived[f"position_{t}"] for t in (0, 1)])
    pp2_full, pp2_full_states = pp2_sequence(
        q_heads, k_heads, v_heads, beta_full, gamma_full, np)

    gated_from_capture = np.stack([
        pp2_ref.gated_rms(output_capture[t],
                          z_derived[f"position_{t}"].reshape(HEADS, WIDTH),
                          norm_weights, np)
        for t in (0, 1)])
    gated_from_pp2 = np.stack([
        pp2_ref.gated_rms(pp2_full[t],
                          z_derived[f"position_{t}"].reshape(HEADS, WIDTH),
                          norm_weights, np)
        for t in (0, 1)])

    result = {
        "schema": "h27.llama-cpu-two-token-gdn-bisect.v1",
        "status": "CPU_ONLY_AUTHENTIC_TWO_TOKEN_CAPTURE_COMPARED",
        "provenance": {
            "manifest_sha256": MANIFEST_SHA,
            "model_sha256": MODEL_SHA,
            "model_bytes": manifest["model_bytes"],
            "prompt_ids": TOKEN_IDS,
            "absolute_positions": [0, 1],
            "layer": 0,
            "capture_backend": "llama.cpp CPU; n_gpu_layers=0",
            "capture_tensors_verified": capture_records,
            "llama_source_sha256": llama_sources,
            "pp2_source_sha256_and_contracts": pp2_sources,
            "gguf_rms_epsilon": epsilon,
            "thread_limits": {k: os.environ[k] for k in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        },
        "captured_stages": [
            "attn_norm-0", "linear_attn_qkv_mixed-0", "conv_output_raw-0",
            "conv_output_silu-0", "q_conv_predelta-0", "k_conv_predelta-0",
            "v_conv_predelta-0", "beta_sigmoid-0", "gate-0 (gamma exponent)",
            "attn_output-0", "final_output-0", "linear_attn_out-0",
            "attn_residual-0", "attn_post_norm-0"],
        "derived_stages": [
            "PP2 Q/K/V split, normalization, Q scale and head repeat from captured conv_output_silu",
            "PP2 beta projection/sigmoid from captured attn_norm plus GGUF NVFP4 weights/Q8_1 CPU activation",
            "PP2 alpha/softplus/gamma from captured attn_norm plus GGUF F32 weights",
            "two-step FP64 llama-source equation replay and FP32-state PP2 CPU formula replay",
            "z projection and gated RMS replay; raw z is not captured"],
        "postconv_qkv_pp2_formula_vs_authentic_capture": {
            "q_norm_unscaled": by_position(q_capture, q_derived_raw, np),
            "k_norm": by_position(k_capture, k_derived, np),
            "v_from_conv_vs_capture": by_position(
                v_capture, np.stack([parts["v"] for parts in pp2_heads]), np),
            "q_norm_scaled_expanded": by_position(q_capture_scaled, q_heads, np),
            "k_norm_expanded": by_position(k_capture_repeated, k_heads, np),
            "head_map": "value_head % 16; 48 value heads map to 16 captured Q/K groups"},
        "beta_gamma_pp2_projection_vs_authentic_capture": {
            "beta_sigmoid": by_position(
                beta_capture, beta_full, np),
            "gamma_exponent": by_position(
                gamma_capture, gamma_full, np),
            "authentic_beta_range": [float(beta_capture.min()), float(beta_capture.max())],
            "derived_beta_range": [float(beta_full.min()), float(beta_full.max())],
            "authentic_gamma_range": [float(gamma_capture.min()), float(gamma_capture.max())],
            "derived_gamma_range": [float(gamma_full.min()), float(gamma_full.max())],
            "alpha_input_policy": "unquantized captured attn_norm; GGUF F32 alpha matrix",
            "beta_input_policy": "Q8_1 quantization of captured attn_norm; GGUF NVFP4 beta matrix"},
        "recurrence_vs_authentic_attn_output": {
            "llama_source_FP64_equations_shared_authentic_qkv_beta_gamma":
                by_position(output_capture, llama_math, np),
            "PP2_FP32_state_mirror_shared_authentic_qkv_beta_gamma":
                by_position(output_capture, pp2_shared, np),
            "PP2_from_same_captured_conv_with_authentic_beta_gamma":
                by_position(output_capture, pp2_postconv, np),
            "PP2_from_same_captured_conv_and_derived_beta_gamma":
                by_position(output_capture, pp2_full, np),
            "PP2_vs_llama_source_equations_shared_inputs":
                by_position(llama_math, pp2_shared, np),
            "derived_state_PP2_vs_llama_equations": by_position(
                llama_math_states.astype(np.float32), pp2_shared_states, np),
            "state_capture_available": False,
            "pos0_gate_effect_is_zero_for_zero_state": True},
        "gated_output_reconstruction": {
            "authentic_final_output_vs_replay_from_authentic_attn_output":
                by_position(final_capture, gated_from_capture, np),
            "authentic_final_output_vs_full_PP2_replay":
                by_position(final_capture, gated_from_pp2, np),
            "z_raw_capture_available": False,
            "z_origin": "CPU projection from captured attn_norm using GGUF blk.0.attn_gate.weight and Q8_1 activation"},
        "post_gdn_projection_and_residual": {
            "projection_from_same_captured_gated_input": {
                mode: by_position(cap["linear_attn_out-0"],
                                  np.stack([row[mode] for row in output_projection]), np)
                for mode in output_projection[0]},
            "residual_from_captured_projection": by_position(
                cap["attn_residual-0"], embedding + cap["linear_attn_out-0"], np),
            "post_norm_from_captured_residual": by_position(
                cap["attn_post_norm-0"], rms(cap["attn_residual-0"], post_norm, np), np)},
        "derived_stage_summaries": {
            "pp2_q_norm_scaled_pos0": summary(q_heads[0], np),
            "pp2_k_norm_pos0": summary(k_heads[0], np),
            "pp2_v_pos0": summary(v_heads[0], np),
            "pp2_beta_pos0": summary(beta_full[0], np),
            "pp2_gamma_pos0": summary(gamma_full[0], np),
            "pp2_state_pos0": summary(pp2_full_states[0], np),
            "pp2_state_pos1": summary(pp2_full_states[1], np),
            "z_raw_pos0": summary(z_derived["position_0"], np),
            "z_raw_pos1": summary(z_derived["position_1"], np)},
        "limits": [
            "Captured beta, gamma, Q/K/V, attention output, and final gated output are authentic llama CPU callbacks.",
            "Raw z, recurrent state, alpha, beta pre-sigmoid, and PP2 intermediates are derived; recurrent states are never labeled captured.",
            "PP2 recurrence mirror uses FP32 state and FP64 reductions; llama-source equation replay uses FP64 mathematical arithmetic.",
            "CPU GGUF dequantization/projection and llama CPU kernels may round differently from PP2 CUDA; this run does not execute CUDA.",
            "Gated output replay cannot isolate z projection from gated RMS because raw z callback is absent.",
            "No full-model inference was run by this comparator."],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print("CAPTURE_AUTH_PASS", f"manifest={MANIFEST_SHA}", "callbacks=14", "positions=0,1")
    for section in ("postconv_qkv_pp2_formula_vs_authentic_capture",
                    "beta_gamma_pp2_projection_vs_authentic_capture",
                    "recurrence_vs_authentic_attn_output",
                    "gated_output_reconstruction", "post_gdn_projection_and_residual"):
        print(section, json.dumps(result[section], sort_keys=True))
    print("COMPARE_PASS_CPU_ONLY", output_path)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--llama-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.manifest, a.gguf, a.source_root, a.llama_root, a.out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Blocked, KeyError, ValueError, OSError, ImportError) as exc:
        print("BLOCKED_LLAMA_CPU_TWO_TOKEN_GDN:", str(exc), file=sys.stderr)
        sys.exit(2)
