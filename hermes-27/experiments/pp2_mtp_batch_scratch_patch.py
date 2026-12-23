#!/usr/bin/env python3
"""Compose one PP2 batched-target verifier TU under a new /tmp scratch root."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys


EXPECTED_SOURCE_SHA256 = (
    "31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d"
)
MARKER = "PP2_MTP_BATCH_SCRATCH_PATCH_V1"

INCLUDE_ANCHOR = '#include "pp2_fwd.hpp"\n'
GEMV_ANCHOR = "static void gemv_batch("
GEMV_CACHE = """  static const int variant = [] {
    const char* value=std::getenv("HERMES_NVFP4_GEMV");
    if(value && std::strcmp(value,"packed4")==0) return 2;
    if(value && std::strcmp(value,"warp4")==0) return 1;
    return 0;
  }();
"""
NORM_ANCHOR = (
    "    rms_f32_k<<<output_T,512,(size_t)512*4>>>("
    "d_xn,output_x,(float*)itn->second.d,output_T,HID);\n"
)
NAMESPACE_CLOSE = "} // namespace pp2"
PREFILL_ANCHOR = (
    "                                      PrefillChunkScratchPool* pool1=nullptr){\n"
)
CAPTURE_COPY = (
    "    if(normalized_capture){\n"
    "      auto& captured=*normalized_capture;\n"
    "      captured.resize(HID);\n"
    "      cudaError_t capture_error=cudaMemcpy(\n"
    "          captured.data(),d_xn+(size_t)(output_T-1)*HID,HID*4,\n"
    "          cudaMemcpyDeviceToHost);\n"
    "      if(capture_error!=cudaSuccess){\n"
    "        err=\"MTP scratch normalized hidden copy: \"+\n"
    "            std::string(cudaGetErrorString(capture_error));\n"
    "        return {};\n"
    "      }\n"
    "    }\n"
)


class Blocked(ValueError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def transform_source(source: bytes, *, verify_source_sha: bool = True) -> bytes:
    if verify_source_sha and sha256(source) != EXPECTED_SOURCE_SHA256:
        raise Blocked("PP2 source SHA differs from pinned release-gate input")
    try:
        text = source.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError as exc:
        raise Blocked("PP2 source is not UTF-8") from exc
    if MARKER in text:
        raise Blocked("source already contains the scratch MTP patch")
    for anchor, count in (
        (INCLUDE_ANCHOR, 1),
        (GEMV_ANCHOR, 1),
        (GEMV_CACHE, 1),
        (PREFILL_ANCHOR, 1),
        (NORM_ANCHOR, 1),
        (NAMESPACE_CLOSE, 1),
    ):
        if text.count(anchor) != count:
            raise Blocked(
                f"PP2 source layout changed: expected {count} anchor, "
                f"found {text.count(anchor)}: {anchor[:90]!r}"
            )

    text = text.replace(
        INCLUDE_ANCHOR,
        INCLUDE_ANCHOR + '#include "experiments/pp2_mtp_batch_scratch.hpp"\n',
        1,
    )
    text = text.replace(GEMV_CACHE,
                        "  const int variant=mtp_scratch_gemv_variant();\n", 1)
    text = text.replace(
        GEMV_ANCHOR,
        "static int mtp_scratch_gemv_variant(){\n" + GEMV_CACHE +
        "  return variant;\n}\n\n" + GEMV_ANCHOR,
        1,
    )
    text = text.replace(
        PREFILL_ANCHOR,
        "                                      PrefillChunkScratchPool* pool1=nullptr,\n"
        "                                      std::vector<float>* normalized_capture=nullptr){"
        " // " + MARKER + "\n",
        1,
    )
    text = text.replace(NORM_ANCHOR, NORM_ANCHOR + CAPTURE_COPY, 1)
    text = text.replace(
        NAMESPACE_CLOSE,
        '#include "experiments/pp2_mtp_batch_scratch.inc"\n\n' + NAMESPACE_CLOSE,
        1,
    )
    if (text.count(MARKER) != 1 or
            text.count("experiments/pp2_mtp_batch_scratch.inc") != 1):
        raise Blocked("scratch MTP insertion incomplete")
    return text.encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="read-only pinned distributed/pp2_fwd.cu")
    parser.add_argument("--output", type=Path, required=True,
                        help="new /tmp/h27-mtp-batch-scratch-*/pp2_fwd.cu")
    args = parser.parse_args()
    source_path = args.source.resolve(strict=True)
    output_path = args.output
    if source_path.name != "pp2_fwd.cu" or output_path.name != "pp2_fwd.cu":
        raise Blocked("source and output must be named pp2_fwd.cu")
    if output_path.exists() or output_path.is_symlink():
        raise Blocked("scratch output already exists")
    if not output_path.parent.is_dir() or output_path.parent.is_symlink():
        raise Blocked("scratch root must be a real existing directory")
    scratch_root = output_path.parent.resolve(strict=True)
    if (scratch_root.parent != Path("/tmp") or
            not scratch_root.name.startswith("h27-mtp-batch-scratch-") or
            scratch_root != output_path.parent):
        raise Blocked("output must be in a unique top-level /tmp scratch root")
    helper_dir = Path(__file__).resolve().parent
    header = helper_dir / "pp2_mtp_batch_scratch.hpp"
    implementation = helper_dir / "pp2_mtp_batch_scratch.inc"
    if not header.is_file() or not implementation.is_file():
        raise Blocked("scratch verifier header or implementation is missing")

    before = source_path.read_bytes()
    result = transform_source(before)
    with output_path.open("xb") as output:
        output.write(result)
    if sha256(source_path.read_bytes()) != EXPECTED_SOURCE_SHA256:
        output_path.unlink(missing_ok=True)
        raise Blocked("pinned PP2 source changed during scratch composition")
    print(
        "PASS scratch PP2 MTP TU"
        f" source_sha={sha256(before)}"
        f" scratch_sha={sha256(result)}"
        f" header_sha={sha256(header.read_bytes())}"
        f" impl_sha={sha256(implementation.read_bytes())}"
        f" output={output_path}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (Blocked, OSError) as exc:
        print(f"BLOCKED_PP2_MTP_BATCH_SCRATCH: {exc}", file=sys.stderr)
        raise SystemExit(2)
