#!/usr/bin/env python3
"""Fail-closed CPU differential for pinned PP2 and authentic llama layer-0 traces."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_llama_cpu_gdn_two_tokens as llama
import pp2_layer0_postffn_scratch_patch as postffn

PP2_SOURCE_SHA = "31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d"
PP2_TRACE_SOURCE_SHA = "b1c1ab79f7cc21a623d52cc1e85c172cd0768e0a7f7150aa6dca9adb05bf9268"
PP2_BINARY_SHA = "b5e48275503c555f0fb386aa77c4e48292b9106ee969a718543d6b264e0444dd"
GROUPS, HEADS, WIDTH = 16, 48, 128
SEMANTIC_ORDER = (
    ("attn_norm", "attn_norm-0", "direct", (5120,)),
    ("linear_attn_qkv_mixed", "linear_attn_qkv_mixed-0", "direct", (10240,)),
    ("conv_output_silu", "conv_output_silu-0", "direct", (10240,)),
    ("beta_sigmoid", "beta_sigmoid-0", "direct", (48,)),
    ("gate", "gate-0", "direct", (48,)),
    ("q_norm_scaled", "q_conv_predelta-0", "q_repeat_scale", (HEADS, WIDTH)),
    ("k_norm", "k_conv_predelta-0", "k_repeat", (HEADS, WIDTH)),
    ("attn_output", "attn_output-0", "head_major", (HEADS, WIDTH)),
    ("final_output", "final_output-0", "head_major", (HEADS, WIDTH)),
    ("linear_attn_out", "linear_attn_out-0", "direct", (5120,)),
    ("attn_residual", "attn_residual-0", "direct", (5120,)),
    ("attn_post_norm", "attn_post_norm-0", "direct", (5120,)),
)
UNAVAILABLE = (
    {"pp2_stage": "ffn_out", "llama_stage": "ffn_out-0",
     "reason": "missing_from_fixed_authentic_14_callback_manifest"},
    {"pp2_stage": "post_ffn", "llama_stage": "post_ffn-0",
     "reason": "missing_from_fixed_authentic_14_callback_manifest"},
)
FFN_ORDER = (
    ("ffn_out", "ffn_out-0", "direct", (5120,)),
    ("post_ffn", "l_out-0", "verified_residual_sum", (5120,)),
)
PP2_DIRECT_FIELDS = (
    ("attn_norm", "d_h", "HID"),
    ("linear_attn_qkv_mixed", "d_q1", "CC"),
    ("conv_output_silu", "d_cv", "CC"),
    ("beta_sigmoid", "d_be", "HV"),
    ("gate", "d_gl", "HV"),
    ("attn_output", "d_o", "VDD"),
    ("final_output", "d_g", "VDD"),
    ("linear_attn_out", "d_core", "HID"),
    ("attn_residual", "d_x", "HID"),
    ("attn_post_norm", "d_h", "HID"),
    ("ffn_out", "d_down", "HID"),
    ("post_ffn", "d_x", "HID"),
)


class Blocked(RuntimeError):
    pass


def require(ok: object, reason: str) -> None:
    if not ok:
        raise Blocked(reason)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_qk_source_contract(source_text: str, trace_text: str) -> None:
    source = re.sub(r"\s+", "", source_text)
    trace = re.sub(r"\s+", "", trace_text)
    split_start = source.find("__global__voidsplit_qkv_k(")
    norm_start = source.find("__global__voidqk_norm_scale_k(", split_start)
    norm_end = source.find("__global__voidgated_rms_k(", norm_start)
    require(min(split_start, norm_start, norm_end) >= 0,
            "PP2 Q/K source functions missing")
    split, norm = source[split_start:norm_start], source[norm_start:norm_end]
    for fragment, body in (
        ("KD=2048,VDD=6144,CC=10240,HV=48,KHD=128,VHD=128;", source),
        ("intg=hh%(KD/KHD);", split),
        ("q[idx]=cv[(size_t)t*CC+g*KHD+d];", split),
        ("k[idx]=cv[(size_t)t*CC+KD+g*KHD+d];", split),
        ("floatsc=1.f/sqrtf(128.f);", norm),
        ("q[((size_t)t*HV+hh)*KHD+tid]=qv*iq*sc;", norm),
        ("k[((size_t)t*HV+hh)*KHD+tid]=kv*ik;", norm),
    ):
        require(fragment in body, f"PP2 Q/K source contract missing: {fragment}")
    for stage, pointer, width in PP2_DIRECT_FIELDS:
        require(f'{{"{stage}",{pointer},{width}}}' in trace,
                f"PP2 trace stage pointer contract missing: {stage}")
    for stage, pointer in (("q_norm_scaled", "d_q"), ("k_norm", "d_k")):
        require(f'{{"{stage}",{pointer},VDD}}' in trace,
                f"PP2 Q/K trace pointer contract missing: {stage}")


def map_llama_qk(value, *, query: bool, np):
    groups = np.asarray(value, dtype=np.float32)
    require(groups.shape == (GROUPS, WIDTH) and bool(np.isfinite(groups).all()),
            "llama Q/K callback shape or finite-value mismatch")
    mapped = groups[np.arange(HEADS) % GROUPS]
    if query:
        mapped = mapped * np.float32(1.0 / math.sqrt(WIDTH))
    require(bool(np.isfinite(mapped).all()), "mapped llama Q/K contains nonfinite values")
    return np.asarray(mapped, dtype=np.float32)


def select_comparisons(llama_values, np):
    if "ffn_out-0" not in llama_values:
        return SEMANTIC_ORDER, UNAVAILABLE
    require(np.array_equal(llama_values["l_out-0"],
                           llama_values["attn_residual-0"] + llama_values["ffn_out-0"]),
            "llama l_out is not the captured FP32 FFN residual sum")
    return SEMANTIC_ORDER + FFN_ORDER, (
        {"pp2_stage": "z", "llama_stage": "z-0",
         "reason": "raw_gate_missing_from_pinned_pp2_tracer"},
    )


def read_stage(path: Path, count: int, np):
    raw = path.read_bytes()
    require(len(raw) == count * 4, f"{path.name}: unexpected FP32 byte count")
    values = np.frombuffer(raw, dtype="<f4")
    require(values.size == count and bool(np.isfinite(values).all()),
            f"{path.name}: malformed or nonfinite FP32 data")
    return values, hashlib.sha256(raw).hexdigest()


def compare_arrays(reference, candidate, np, *, max_abs_limit, rmse_limit):
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    require(reference.shape == candidate.shape and reference.size > 0 and
            bool(np.isfinite(reference).all()) and bool(np.isfinite(candidate).all()),
            "comparison inputs have mismatched shape or nonfinite values")
    delta = reference - candidate
    absolute = np.abs(delta)
    worst = int(np.argmax(absolute))
    differing = np.flatnonzero(delta.reshape(-1) != 0.0)
    first = None
    if differing.size:
        index = int(differing[0])
        first = {
            "flat_index": index,
            "coordinate": [int(axis) for axis in np.unravel_index(index, reference.shape)],
            "llama_value": float(reference.reshape(-1)[index]),
            "pp2_value": float(candidate.reshape(-1)[index]),
        }
    max_abs = float(absolute.reshape(-1)[worst])
    rmse = float(np.sqrt(np.mean(delta * delta)))
    return {
        "shape": [int(size) for size in reference.shape],
        "max_abs": max_abs,
        "rmse": rmse,
        "max_abs_flat_index": worst,
        "max_abs_coordinate": [int(axis) for axis in np.unravel_index(worst, reference.shape)],
        "first_nonzero_difference": first,
        "diagnostic_threshold_exceeded": {
            "max_abs": (None if max_abs_limit is None else max_abs > max_abs_limit),
            "rmse": (None if rmse_limit is None else rmse > rmse_limit),
        },
    }


def checked_input(path: Path, *, name: str | None = None) -> Path:
    require(not path.is_symlink() and path.is_file(), f"missing or aliased input: {path}")
    resolved = path.resolve(strict=True)
    if name is not None:
        require(resolved.name == name, f"unexpected input filename: {resolved.name}")
    return resolved


def validate_llama_inventory(manifest_path: Path, manifest: dict) -> None:
    folder = manifest_path.parent
    expected = {manifest_path.name} | {
        record["file"] for record in manifest["tensors"]
    }
    entries = list(folder.iterdir())
    require({item.name for item in entries} == expected and
            all(item.is_file() and not item.is_symlink() for item in entries),
            "llama capture inventory has missing, extra, aliased, or non-file entries")


def load_pp2_sidecars(pre_dir: Path, post_dir: Path, np):
    pre, later, fingerprints = {}, {}, {"pre": {}, "post": {}}
    for pos in (0, 1):
        for stage, count in postffn.PRE_STAGES.items():
            values, digest = read_stage(pre_dir / f"p{pos}_{stage}.f32", count, np)
            pre[(pos, stage)] = values
            fingerprints["pre"][f"p{pos}_{stage}.f32"] = digest
        for stage, count in postffn.POST_STAGES.items():
            values, digest = read_stage(post_dir / f"p{pos}_{stage}.f32", count, np)
            later[(pos, stage)] = values
            fingerprints["post"][f"p{pos}_{stage}.f32"] = digest
        for side, folder in (("pre", pre_dir), ("post", post_dir)):
            raw = (folder / f"p{pos}_context.txt").read_bytes()
            require(raw == postffn.context_bytes(pos),
                    f"{side} sidecar p{pos} token/position fingerprint mismatch")
            fingerprints[side][f"p{pos}_context.txt"] = hashlib.sha256(raw).hexdigest()
    return pre, later, fingerprints


def run(*, pp2_pre_dir: Path, pp2_post_dir: Path, llama_manifest: Path,
        gguf: Path, pp2_source: Path, pp2_trace_source: Path,
        pp2_binary: Path, max_abs_limit: float | None = None,
        rmse_limit: float | None = None) -> dict:
    import numpy as np

    source = checked_input(pp2_source, name="pp2_fwd.cu")
    trace_source = checked_input(pp2_trace_source, name="pp2_fwd.cu")
    binary = checked_input(pp2_binary, name="hermes_generate")
    model = checked_input(gguf)
    manifest_file = checked_input(llama_manifest, name="manifest.json")
    require(len({source, trace_source, binary, model, manifest_file}) == 5,
            "source, trace source, binary, model, and llama manifest must be distinct files")
    require(sha256_file(source) == PP2_SOURCE_SHA, "canonical PP2 source SHA mismatch")
    require(sha256_file(trace_source) == PP2_TRACE_SOURCE_SHA,
            "composite PP2 trace source SHA mismatch")
    require(binary.stat().st_size > 0 and sha256_file(binary) == PP2_BINARY_SHA,
            "prepared PP2 binary SHA/size mismatch")
    check_qk_source_contract(source.read_text(encoding="utf-8"),
                             trace_source.read_text(encoding="utf-8"))

    manifest, llama_values, llama_records = llama.read_capture(
        manifest_file, model, np, allow_extended=True)
    validate_llama_inventory(manifest_file, manifest)
    order_rows, unavailable = select_comparisons(llama_values, np)
    require(postffn.GGUF_SHA == llama.MODEL_SHA and
            postffn.GGUF_SIZE == 19_694_360_544,
            "GGUF pin mismatch between llama and PP2 validators")
    witness = postffn.validate_post_sidecars(pp2_pre_dir, pp2_post_dir, model=model)
    require(witness["schema"] == "h27.postffn-raw-sidecar-inspection.v1" and
            witness["status"] == "CPU_RAW_BYTES_CHECKED_NOT_INDEPENDENT_ORACLE" and
            witness["not_release_gate"] is True,
            "PP2 sidecar validator did not return its physical raw-byte scope")
    pp2_values, pp2_post_values, pp2_fingerprints = load_pp2_sidecars(
        pp2_pre_dir, pp2_post_dir, np)

    comparisons = []
    for order, (pp2_stage, llama_stage, mapping, shape) in enumerate(order_rows):
        for pos in (0, 1):
            if mapping == "q_repeat_scale":
                reference = map_llama_qk(
                    llama_values[llama_stage][pos].reshape(GROUPS, WIDTH),
                    query=True, np=np)
            elif mapping == "k_repeat":
                reference = map_llama_qk(
                    llama_values[llama_stage][pos].reshape(GROUPS, WIDTH),
                    query=False, np=np)
            else:
                reference = llama_values[llama_stage][pos].reshape(shape)
            if pp2_stage in postffn.POST_STAGES:
                candidate = pp2_post_values[(pos, pp2_stage)].reshape(shape)
            else:
                candidate = pp2_values[(pos, pp2_stage)].reshape(shape)
            metric = compare_arrays(reference, candidate, np,
                                    max_abs_limit=max_abs_limit,
                                    rmse_limit=rmse_limit)
            if pos == 0:
                comparisons.append({
                    "semantic_order": order,
                    "pp2_stage": pp2_stage,
                    "llama_stage": llama_stage,
                    "mapping": mapping,
                    "positions": {},
                })
            comparisons[-1]["positions"][str(pos)] = metric

    first_by_position, first_threshold_by_position = {}, {}
    for pos in (0, 1):
        first = next(({
            "semantic_order": row["semantic_order"],
            "pp2_stage": row["pp2_stage"],
            "llama_stage": row["llama_stage"],
            **row["positions"][str(pos)]["first_nonzero_difference"],
        } for row in comparisons
            if row["positions"][str(pos)]["first_nonzero_difference"] is not None), None)
        first_by_position[str(pos)] = first
        first_threshold_by_position[str(pos)] = next(({
            "semantic_order": row["semantic_order"],
            "pp2_stage": row["pp2_stage"],
            "llama_stage": row["llama_stage"],
            "max_abs": row["positions"][str(pos)]["max_abs"],
            "rmse": row["positions"][str(pos)]["rmse"],
        } for row in comparisons if any(
            row["positions"][str(pos)]["diagnostic_threshold_exceeded"].values())), None)

    inventory = {
        "pre": sorted(path.name for path in pp2_pre_dir.iterdir()),
        "post": sorted(path.name for path in pp2_post_dir.iterdir()),
        "llama": sorted(path.name for path in manifest_file.parent.iterdir()),
    }
    return {
        "schema": "h27.pp2-trace-llama-cpu-differential.v1",
        "status": "DIAGNOSTIC_NUMERICAL_STAGE_DIFFERENTIAL",
        "not_release_gate": True,
        "overall_parity_claim": False,
        "execution_scope": "CPU_FILE_VALIDATION_AND_NUMPY_COMPARISON_ONLY",
        "provenance": {
            "model_sha256": postffn.GGUF_SHA,
            "model_bytes": postffn.GGUF_SIZE,
            "llama_manifest_sha256": sha256_file(manifest_file),
            "llama_capture_status": manifest["status"],
            "llama_capture_backend": manifest["backend"],
            "llama_tensor_sha256": llama_records,
            "pp2_source_sha256": PP2_SOURCE_SHA,
            "pp2_trace_source_sha256": PP2_TRACE_SOURCE_SHA,
            "pp2_binary_sha256": PP2_BINARY_SHA,
            "qk_source_contract_verified": True,
            "pp2_raw_sidecar_status": witness["status"],
            "pp2_postffn_tensors": witness["postffn_tensors"],
            "pp2_sidecar_sha256": pp2_fingerprints,
            "inventory": inventory,
            "prompt_ids": [6205, 161421],
            "absolute_positions": [0, 1],
        },
        "qk_mapping_contract": {
            "llama_layout": "[128,16,2,1], ne0-fastest FP32, token axis 2",
            "hermes_layout": "[48,128] head-major, flattened in sidecar",
            "head_map": "HERMES head h reads llama group h % 16",
            "q_scale": "1/sqrt(128)",
            "k_scale": "1",
        },
        "semantic_order": [
            {"order": row["semantic_order"], "pp2_stage": row["pp2_stage"],
             "llama_stage": row["llama_stage"], "mapping": row["mapping"],
             "positions": row["positions"]}
            for row in comparisons
        ],
        "first_nonzero_difference_by_position": first_by_position,
        "first_diagnostic_threshold_exceeded_by_position": first_threshold_by_position,
        "unavailable_comparisons": list(unavailable),
        "diagnostic_thresholds_only": {
            "max_abs": max_abs_limit,
            "rmse": rmse_limit,
            "affect_status_or_exit_code": False,
        },
    }


def nonnegative_finite(value: str) -> float:
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a finite nonnegative number") from error
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative number")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pp2-pre-dir", type=Path, required=True)
    parser.add_argument("--pp2-post-dir", type=Path, required=True)
    parser.add_argument("--llama-manifest", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--pp2-source", type=Path, required=True)
    parser.add_argument("--pp2-trace-source", type=Path, required=True)
    parser.add_argument("--pp2-binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-abs", type=nonnegative_finite,
                        help="diagnostic threshold only; does not gate status")
    parser.add_argument("--max-rmse", type=nonnegative_finite,
                        help="diagnostic threshold only; does not gate status")
    args = parser.parse_args()
    require(not args.out.exists() and not args.out.is_symlink() and
            args.out.parent.is_dir() and not args.out.parent.is_symlink(),
            "output must be a new exclusive file in an existing nonsymlink directory")
    data = run(
        pp2_pre_dir=args.pp2_pre_dir, pp2_post_dir=args.pp2_post_dir,
        llama_manifest=args.llama_manifest, gguf=args.gguf,
        pp2_source=args.pp2_source, pp2_trace_source=args.pp2_trace_source,
        pp2_binary=args.pp2_binary,
        max_abs_limit=args.max_abs, rmse_limit=args.max_rmse)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"DIAGNOSTIC_STAGE_DIFFERENTIAL positions=2 stages={len(data['semantic_order'])} "
          f"release_gate=false output={args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (Blocked, llama.Blocked, postffn.Blocked, OSError, ValueError) as error:
        print("BLOCKED_PP2_LLAMA_CPU_DIFFERENTIAL:", error, file=sys.stderr)
        raise SystemExit(2) from error
