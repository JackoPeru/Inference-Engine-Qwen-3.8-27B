#!/usr/bin/env python3
"""Versioned CPU-only source-composition compatibility witness, NOT an oracle.

Pins the NEW worker14 last-logits PP2 source and header separately from the
immutable original HERMES layer0 v2/postFFN patchers. Never lifts the old
post.compose() SHA guard. Only the derived scratch *source bytes* can PASS;
no CUDA compile, binary hash, physical capture, or numeric model parity.
"""
from __future__ import annotations

import hashlib
import importlib.util
import difflib
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
FWD = ROOT / "distributed" / "pp2_fwd.cu"
HPP = ROOT / "distributed" / "pp2_fwd.hpp"
BASE = ROOT / "experiments" / "pp2_layer0_trace_scratch_patch.py"
POST = ROOT / "experiments" / "pp2_layer0_postffn_scratch_patch.py"
OLD_ADMISSION_TEST = ROOT / "experiments" / "tests" / "test_postffn_downstream_provenance_gate_cpu.py"
SERVER = ROOT / "serving" / "server.cpp"
BATCH_CU = ROOT / "distributed" / "pp2_batch.cu"
BATCH_HPP = ROOT / "distributed" / "pp2_batch.hpp"

# Whole-source and generated tracer pins for each admitted forward version.
FWD_VERSIONS = {
    "31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d": (
        138_635,
        145_707, "71cf9b54fb2bd4aa0a3dd872271e735e4e420464c0f3d6c4e441fc35e6b5b61a",
        153_081, "b1c1ab79f7cc21a623d52cc1e85c172cd0768e0a7f7150aa6dca9adb05bf9268",
    ),
    "405c15c5c125b0784b3bb7b59b23e3838c4207863d15b4283c791996b84020f0": (
        139_430,
        146_502, "23b192f93051dca6faa46e83f7f1cd0e5dcb210331f31ac6f71eff54197afb52",
        153_876, "969448115c45d5dfbb0c9a87c52b87986a8f3781f5f3c31192404ee979221ebb",
    ),
    "da1d95bf84ebffd7e3370b036c748342661ae20f59638aa0a44664f516810638": (
        141_048,
        148_120, "d00debae630495bae9bed63f6d1874ba8f66a0c7a54b9201f3bffc106a7dd26b",
        155_494, "ea49620660e2044cfceb9166051289880d866da027709e274264e5aba25476f3",
    ),
}
HPP_SHAS = {
    "31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d":
        "e9d534baca01031a8469db453b13db8f922356a6ad341c46b5d46f7dea4bf0cd",
    "405c15c5c125b0784b3bb7b59b23e3838c4207863d15b4283c791996b84020f0":
        "e9d534baca01031a8469db453b13db8f922356a6ad341c46b5d46f7dea4bf0cd",
    "da1d95bf84ebffd7e3370b036c748342661ae20f59638aa0a44664f516810638":
        "edff1a1d9ba80c76846b589ee8c9b36f613a7f6df862b307e1acc2a82c07bdaf",
}
HPP_BYTES_BY_FWD = {
    "31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d": 9_088,
    "405c15c5c125b0784b3bb7b59b23e3838c4207863d15b4283c791996b84020f0": 9_088,
    "da1d95bf84ebffd7e3370b036c748342661ae20f59638aa0a44664f516810638": 9_207,
}
SYNC_ERROR_GUARD_SHA = "da1d95bf84ebffd7e3370b036c748342661ae20f59638aa0a44664f516810638"
BASE_SHA = "80c0be0c1e29faf5db837da306af59ee729d4207c9bc21022163cfdef049c886"
POST_SHA = "4fa1bb4ead989d8297624881d04002c07e2ed4387d3e8642e8feb960628c18ff"
OLD_FWD_SHA = "6faccbda1aaf568deb7767393a53c5ea89a025a97fbc9746a0fc97a61e29469e"
OLD_COMPOSITE_SHA = "4bcf20061bc01e3d69e5b1aff0d54e6396de94cb2943cca3437a2ed3f052cc03"
# Concurrent PP2 batch adapter source is independently owned by worker9.
# Reconfirm these physical pins with the prime AFTER worker9's final freeze.
# This source-only witness now includes the target sampler at the seeded token
# commit point. The CUDA forward and historical numerical pins above stay fixed.
BATCH_CU_SHA = "258ac81dcb03db9f64fe6215896a8dafd9a112ab130f4d0a01148880dc103f2f"
BATCH_HPP_SHA = "5bbf2b3aed7e90af94b7e17e9191a8cc49575724235ddba9d12dfc6e180cdaf9"
SAMPLING_SHA = "00dcdc2c4fae4e093ede7b97436b0a90077037aaf24beeffab746b92781ff95b"
TOKENS = (6205, 161421)


class Blocked(ValueError):
    pass


def need(ok: object, reason: str) -> None:
    if not ok:
        raise Blocked(reason)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


FWD_SHA = sha_bytes(FWD.read_bytes())
need(FWD_SHA in FWD_VERSIONS, "NEW_SOURCE_VERSION_SHA_MISMATCH")
FWD_BYTES, BASE_NEW_BYTES, BASE_NEW_SHA, COMPOSITE_NEW_BYTES, COMPOSITE_NEW_SHA = FWD_VERSIONS[FWD_SHA]
HPP_SHA = HPP_SHAS[FWD_SHA]
HPP_BYTES = HPP_BYTES_BY_FWD[FWD_SHA]


def load_frozen(path: Path, expected: str, module_id: str):
    need(path.is_file() and not path.is_symlink() and
         sha_bytes(path.read_bytes()) == expected,
         f"FROZEN_PATCHER_SHA_MISMATCH:{path.name}")
    spec = importlib.util.spec_from_file_location(module_id, path)
    need(spec is not None and spec.loader is not None,
         "FROZEN_PATCHER_IMPORT_UNAVAILABLE")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_id] = module
    spec.loader.exec_module(module)
    return module


base = load_frozen(BASE, BASE_SHA, "h27_pinned_3marker_lastlogits_v2")
post = load_frozen(POST, POST_SHA, "h27_pinned_postffn_lastlogits_additive")

LEGACY_FFN_SYNC = "  if(stream==0 && !decode_skip_layer_sync()) cudaDeviceSynchronize();\n"
SYNC_DECODE_POINT = (
    "  ds.synchronous_decode_poisoned=true; // GDN/CS/KV mutations cannot be rolled back\n"
    "  ds.ever_advanced=true;\n"
    "  cudaError_t device_err=cudaSetDevice(0);"
)
SYNC_FFN_SYNC = (
    "  if(stream==0 && !decode_skip_layer_sync()){\n"
    "    cudaError_t layer_sync_error=cudaDeviceSynchronize();\n"
    "    if(layer_sync_error!=cudaSuccess){\n"
    '      err="GDN decode sync "+P+": "+cudaGetErrorString(layer_sync_error);\n'
    "      return false;\n"
    "    }\n"
    "  }\n"
)
SYNC_FFN_ANCHOR = post.FFN_ANCHOR.replace(LEGACY_FFN_SYNC, SYNC_FFN_SYNC, 1)


def is_sync_error_source() -> bool:
    return FWD_SHA == SYNC_ERROR_GUARD_SHA


def expected_decode_point() -> str:
    return SYNC_DECODE_POINT if is_sync_error_source() else base.DECODE_POINT


def expected_ffn_anchor() -> str:
    return SYNC_FFN_ANCHOR if is_sync_error_source() else post.FFN_ANCHOR


def replace_gdn_once(source: str, old: str, new: str) -> str:
    begin, end = source.index(GDN), source.index(FULL)
    region = source[begin:end]
    need(region.count(old) == 1, "SYNC_GUARD_TRACER_ANCHOR_NOT_UNIQUE")
    return source[:begin] + region.replace(old, new, 1) + source[end:]


def normalize_for_frozen_patchers(source: str) -> str:
    """Normalize only the exact sync guards that frozen patchers anchor on."""
    need(sha_bytes(source.encode("utf-8")) == FWD_SHA,
         "NEW_SOURCE_VERSION_SHA_MISMATCH")
    if not is_sync_error_source():
        return source
    need(source.count(SYNC_DECODE_POINT) == 1,
         "SYNC_DECODE_POINT_NOT_UNIQUE_FOR_FROZEN_PATCHER")
    normalized = source.replace(SYNC_DECODE_POINT, base.DECODE_POINT, 1)
    return replace_gdn_once(normalized, SYNC_FFN_ANCHOR, post.FFN_ANCHOR)


def restore_v2_guards(source: str) -> str:
    if not is_sync_error_source():
        return source
    restored = replace_gdn_once(source, post.FFN_ANCHOR, SYNC_FFN_ANCHOR)
    need(restored.count(base.DECODE_POINT) == 1,
         "NORMALIZED_DECODE_POINT_NOT_UNIQUE_IN_V2")
    return restored.replace(base.DECODE_POINT, SYNC_DECODE_POINT, 1)


def normalize_v2_for_frozen_post(source: str) -> str:
    """Create patcher-only view from already rehydrated, pinned v2 output."""
    if not is_sync_error_source():
        return source
    need(source.count(SYNC_DECODE_POINT) == 1,
         "SYNC_DECODE_POINT_NOT_UNIQUE_BEFORE_POST_PATCH")
    normalized = source.replace(SYNC_DECODE_POINT, base.DECODE_POINT, 1)
    return replace_gdn_once(normalized, SYNC_FFN_ANCHOR, post.FFN_ANCHOR)


def restore_composite_guards(source: str) -> str:
    if not is_sync_error_source():
        return source
    hooked_legacy = post.FFN_ANCHOR.replace(
        LEGACY_FFN_SYNC, post.POST_HOOK + LEGACY_FFN_SYNC, 1)
    hooked_sync = SYNC_FFN_ANCHOR.replace(
        SYNC_FFN_SYNC, post.POST_HOOK + SYNC_FFN_SYNC, 1)
    restored = replace_gdn_once(source, hooked_legacy, hooked_sync)
    need(restored.count(base.DECODE_POINT) == 1,
         "NORMALIZED_DECODE_POINT_NOT_UNIQUE_IN_COMPOSITE")
    return restored.replace(base.DECODE_POINT, SYNC_DECODE_POINT, 1)


def source_contract(raw: bytes, header: bytes) -> None:
    need(sha_bytes(raw) == FWD_SHA, "NEW_SOURCE_VERSION_SHA_MISMATCH")
    need(sha_bytes(header) == HPP_SHA, "NEW_HEADER_VERSION_SHA_MISMATCH")
    need(sha_bytes(BASE.read_bytes()) == BASE_SHA and
         sha_bytes(POST.read_bytes()) == POST_SHA,
         "FROZEN_PATCHER_CHANGED_AFTER_IMPORT")
    text = raw.decode("utf-8")
    htext = header.decode("utf-8")
    need(post.SOURCE_SHA == OLD_FWD_SHA and
         post.BASE_PATCHER_SHA == BASE_SHA and
         OLD_FWD_SHA != FWD_SHA,
         "OLD_VERSIONED_SOURCE_CONTRACT_WAS_RELAXED")
    decode_point = expected_decode_point()
    need(all(text.count(needle) == 1 for needle in (
        base.INCLUDE, base.BEGIN, base.POINT, base.ASYNC_POINT, decode_point,
    )) and base.TAG not in text and post.POST_TAG not in text,
         "SOURCE_ANCHOR_OR_EXISTING_SCRATCH_MARKER_INVALID")
    if is_sync_error_source():
        decode = text[text.index(SERIAL):]
        need(base.DECODE_POINT not in decode and
             "bool synchronous_decode_poisoned = false;" in htext and
             decode.count("ds.synchronous_decode_poisoned=false;") == 1 and
             decode.count("ds.synchronous_decode_poisoned=true;") == 1 and
             "if(ds.synchronous_decode_poisoned){" in decode and
             "if(device_err!=cudaSuccess){" in decode and
             "if(token_copy_err!=cudaSuccess){" in decode and
             "if(embed_sync_err!=cudaSuccess){" in decode and
             "if(boundary_err!=cudaSuccess){" in decode,
             "SYNC_DECODE_ERROR_GUARD_OR_LIFECYCLE_CHANGED")
    need(base.TAG == post.BASE_TAG and
         post.HELPER_ANCHOR and post.CONTEXT_ANCHOR,
         "FROZEN_V2_COMPOSITION_ANCHOR_DRIFT")
    verify_lastlogits_api_source(text, htext, decode_point)
    verify_unchanged_gdn_source(text)


API_DECL = "std::vector<float> prefill_into_decode_state_last_logits("
API_OLD = "std::vector<float> prefill_into_decode_state("
API_IMPL = "static std::vector<float> prefill_into_decode_state_impl("
CHUNKED = "std::vector<float> prefill_chunks_into_decode_state("
SERIAL = "std::vector<float> decode_step(int tok, DecodeState& ds, long pos, std::string& err){"
GDN = "static bool run_gdn_decode_layer(int li, float* d_x, DecodeState& ds, std::string& err,"
FULL = "static bool run_full_decode_layer(int li, float* d_x, DecodeState& ds, long pos, std::string& err,"


def verify_lastlogits_api_source(text: str, header: str,
                                 decode_point: str | None = None) -> None:
    """The new API is only a wrapper around seeded prefill, not serial trace."""
    need(text.count(API_DECL) == 1 and header.count(API_DECL) == 1 and
         text.count(API_OLD) == 1 and header.count(API_OLD) == 1 and
         text.count(API_IMPL) == 1 and
         text.count(CHUNKED) == 1 and
         text.count(SERIAL) == 1 and
         header.count("std::vector<float> decode_step(") == 1,
         "NEW_API_DECLARATION_OR_CALL_CONTRACT_CHANGED")
    impl = text[text.index(API_IMPL):text.index(API_OLD)]
    old_wrapper = text[text.index(API_OLD):text.index(API_DECL)]
    last_wrapper = text[text.index(API_DECL):text.index(CHUNKED)]
    need("bool last_only" in impl and
         "if(last_only && bf16){" in impl and
         'seeded last-logits prefill rejects BF16 full-logit quality mode' in impl and
         "prefill_impl(ids,st,err,h_last_out,&ds,true," in impl and
         "0,last_only);" in impl and
         "const size_t output_rows=last_only?1:T;" in impl,
         "LAST_ONLY_IMPLEMENTATION_OR_BF16_FENCE_CHANGED")
    need("return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,false);" in old_wrapper and
         "return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,true);" in last_wrapper and
         last_wrapper.count("return prefill_into_decode_state_impl(") == 1 and
         "decode_step(" not in last_wrapper and
         "run_gdn_decode_layer(" not in last_wrapper,
         "NEW_LAST_LOGITS_IS_NOT_EXPLICIT_SEEDED_PREFILL_WRAPPER")
    prefill = text[text.index("static std::vector<float> prefill_impl("):
                   text.index("static bool run_gdn_decode_layer(")]
    need("const int output_T=last_only?1:T;" in prefill and
         "const float* output_x=last_only?(d_x1+(size_t)(T-1)*HID):d_x1;" in prefill and
         "run_gdn_layer(" in prefill and
         "run_gdn_decode_layer(" not in prefill and
         "L0TraceScope" not in impl and
         "L0TraceScope" not in prefill,
         "LAST_LOGITS_PREFILL_UNEXPECTEDLY_REUSES_SERIAL_TRACE")
    decode = text[text.index(SERIAL):]
    if decode_point is None:
        decode_point = expected_decode_point()
    need("last_only" not in decode and API_DECL not in decode and
         "if(ds.async_ctx) return decode_step_async(tok,ds,pos,err);" in decode and
         decode_point in decode and
         decode.index(base.ASYNC_POINT) < decode.index(decode_point),
         "SERIAL_DECODE_DISPATCH_CHANGED_BY_OPTIMIZATION")


def verify_unchanged_gdn_source(source: str) -> None:
    """Exact GDN-stage physical pointer and causal-order evidence, no GPU."""
    need(source.count(GDN) == 1 and source.count(FULL) == 1 and
         source.index(GDN) < source.index(FULL) < source.index(SERIAL),
         "GDN_SERIAL_DECODE_SOURCE_BOUNDARY_CHANGED")
    gdn = source[source.index(GDN):source.index(FULL)]
    anchors = (
        "float*    d_h    = (float*)(ws+0);",
        "float*    d_down = (float*)(ws+490240);",
        "rms_f32_k<<<T,512,(size_t)512*4,stream>>>(d_h,d_x,(float*)wPost->d,T,HID);",
        expected_ffn_anchor(),
    )
    need(all(gdn.count(anchor) == 1 for anchor in anchors) and
         all(gdn.index(left) < gdn.index(right)
             for left, right in zip(anchors, anchors[1:])) and
         (not is_sync_error_source() or
          "return false;" in gdn[gdn.index(SYNC_FFN_SYNC):gdn.index(SYNC_FFN_SYNC) + len(SYNC_FFN_SYNC)]) and
         (is_sync_error_source() or gdn.count(post.FFN_ANCHOR) == 1),
         "LAYER0_GDN_POSTNORM_FFN_ACTIVATION_POINTER_ORDER_CHANGED")
    need(gdn.count("const int T=1; size_t nH=(size_t)T*HID;") == 1 and
         'wPost=find_w(P+"post_attention_norm.weight")' in gdn and
         'wFd=find_w(P+"ffn_down.weight")' in gdn,
         "GDN_GEOMETRY_OR_OPERATOR_SOURCE_CHANGED")


def verify_tracer_only_inserts(original: bytes, candidate: bytes) -> None:
    """Removing inserted lines must recover every original byte in order."""
    old_lines = original.decode("utf-8").splitlines(keepends=True)
    new_lines = candidate.decode("utf-8").splitlines(keepends=True)
    edits = difflib.SequenceMatcher(None, old_lines, new_lines).get_opcodes()
    need(all(tag in ("equal", "insert") for tag, *_ in edits),
         "TRACER_REWROTE_OR_REMOVED_VERSIONED_SOURCE")
    restored = "".join(line for tag, _, _, j1, j2 in edits if tag == "equal"
                       for line in new_lines[j1:j2]).encode("utf-8")
    need(restored == original, "TRACER_REMOVAL_DID_NOT_RESTORE_EXACT_SOURCE")


def verify_source_versioned_composite(candidate: bytes) -> None:
    """Hard pin complete generated bytes, not just two marker occurrence sets."""
    need(len(candidate) == COMPOSITE_NEW_BYTES and
         sha_bytes(candidate) == COMPOSITE_NEW_SHA,
         "NEW_3_PLUS_3_COMPOSITE_BYTE_SHA_MISMATCH")
    value = candidate.decode("utf-8")
    need(value.count(base.TAG) == 3 and
         value.count(post.POST_TAG) == 3 and
         value.count("L0TraceScope actual_decode_token(tok,pos,&ds);") == 1 and
         value.count("l0_postffn_copy(") == 2,
         "ORIGINAL_3_MARKERS_OR_ADDITIVE_3_MARKERS_INVALID")
    gdn = value[value.index(GDN):value.index(FULL)]
    decode = value[value.index(SERIAL):]
    need(gdn.count('if (li == 0 && std::getenv("HERMES_SCRATCH_LAYER0_TRACE_DIR"))') == 1 and
         gdn.count('if(li==0 && std::getenv("HERMES_SCRATCH_LAYER0_POSTFFN_DIR"))') == 1,
         "TRACE_AND_POSTFFN_NOT_GATED_TO_LAYER0")
    layer_sync = SYNC_FFN_SYNC if is_sync_error_source() else LEGACY_FFN_SYNC
    need(gdn.index('add_k<<<(int)((nH+255)/256),256,0,stream>>>(d_x,d_core,(int)nH);') <
         gdn.index('if (li == 0 && std::getenv("HERMES_SCRATCH_LAYER0_TRACE_DIR"))') <
         gdn.index('rms_f32_k<<<T,512,(size_t)512*4,stream>>>(d_h,d_x,(float*)wPost->d,T,HID);') <
         gdn.index('gemv_batch(d_hidb,(uint8_t*)wFd->d,d_down,FFN,HID,T,stream);') <
         gdn.index('add_k<<<(int)((nH+255)/256),256,0,stream>>>(d_x,d_down,(int)nH);') <
         gdn.index('if(li==0 && std::getenv("HERMES_SCRATCH_LAYER0_POSTFFN_DIR"))') <
         gdn.index(layer_sync),
         "PRE_FFN_TO_POST_FFN_RUNTIME_HOOK_ORDER_CHANGED")
    trace_commit = ("L0TraceScope actual_decode_token(tok,pos,&ds);\n" +
                    SYNC_DECODE_POINT if is_sync_error_source() else
                    "L0TraceScope actual_decode_token(tok,pos,&ds);\n  ds.ever_advanced=true;")
    need(trace_commit in decode and
         decode.index("scratch layer0 trace refuses asynchronous/sliding dispatch") <
         decode.index(base.ASYNC_POINT) <
         decode.index("L0TraceScope actual_decode_token(tok,pos,&ds);") and
         (not is_sync_error_source() or
          ("if(ds.synchronous_decode_poisoned){" in decode and
           "if(device_err!=cudaSuccess){" in decode and
           "if(token_copy_err!=cudaSuccess){" in decode and
           "if(embed_sync_err!=cudaSuccess){" in decode and
           "if(boundary_err!=cudaSuccess){" in decode)),
         "SERIAL_TRACE_NOT_BOUND_TO_REAL_TOKEN_POSITION_OR_REQUEST")
    need("const int expected_tokens[] = {6205, 161421};" in value and
         "invocation.position != (long)sequence" in value and
         "invocation.token != expected_tokens[sequence]" in value and
         "g_l0_trace_state.compare_exchange_strong(empty, invocation.state)" in value and
         "g_l0_trace_state.load() != invocation.state" in value and
         "g_l0_trace_sequence.fetch_add(1, std::memory_order_relaxed)" in value and
         "g_l0_trace_sequence.load() != seq + 1" in value and
         "invocation.token != expected_tokens[seq]" in value and
         "invocation.position != (long)seq" in value and
         "invocation.state != g_l0_trace_state.load()" in value,
         "TWO_TOKEN_SAME_DECODE_STATE_FENCE_MISSING")
    need('"%s/p%u_context.txt"' in value and
         'std::memcmp(ctx_buffer,ctx_expected,(size_t)ne)!=0' in value and
         'std::fopen(filename,"wbx")' in value and
         'std::fopen(sidecar,"wbx")' in value and
         "cudaStreamSynchronize(stream)!=cudaSuccess" in value and
         'ds.async_ctx || ds.sliding_kv_enabled' in value,
         "EXCLUSIVE_SIDECAR_OR_GPU0_SERIAL_CAPTURE_FENCE_MISSING")
    for stage, pointer in (("attn_post_norm", "d_h"),
                           ("ffn_out", "d_down"),
                           ("post_ffn", "d_x")):
        need(f'{{"{stage}",{pointer},HID}}' in gdn,
             "POSTFFN_ACTIVATION_DEVICE_POINTER_CHANGED")
    need("std::array<float,5120> host{};" in value and
         "field.floats!=5120" in value,
         "POSTFFN_FLOAT32_VECTOR_BOUNDS_CHANGED")


def compose_strict_new_version(raw: bytes, hpp: bytes) -> tuple[bytes, bytes]:
    """Versioned source compatibility proof, not old physical admission."""
    source_contract(raw, hpp)
    normalized = normalize_for_frozen_patchers(raw.decode("utf-8"))
    old_v2_normalized = base.patched_source(normalized)
    old_v2 = restore_v2_guards(old_v2_normalized).encode("utf-8")
    need(len(old_v2) == BASE_NEW_BYTES and sha_bytes(old_v2) == BASE_NEW_SHA and
         old_v2.count(base.TAG.encode()) == 3,
         "ORIGINAL_V2_REBASE_OUTPUT_CHANGED")
    composite_normalized = post.extend_v2_source(
        normalize_v2_for_frozen_post(old_v2.decode("utf-8")))
    composite = restore_composite_guards(composite_normalized).encode("utf-8")
    verify_source_versioned_composite(composite)
    verify_tracer_only_inserts(raw, composite)
    need(COMPOSITE_NEW_SHA != OLD_COMPOSITE_SHA,
         "SOURCE_VERSION_WAS_NOT_DIFFERENTIATED")
    return old_v2, composite


def verify_strict_explicit_optin_wiring(server: str, batch_cu: str,
                                       batch_hpp: str) -> None:
    """Explicit, default-OFF callsite proof for worker9's final authorized API.

    No broad allowlist: exactly ONE direct call, inside real PP2StepBackend
    and under an independent CLI + scheduler + state + logits gate.
    Byte/source checks do not imply physical runtime or numeric accuracy.
    """
    name = "prefill_into_decode_state_last_logits"
    call = "pp2::prefill_into_decode_state_last_logits(prompt, ds, stats, error);"
    need(name not in server and name not in batch_hpp and
         batch_cu.count(name) == 1 and batch_cu.count(call) == 1,
         "LAST_ONLY_UNAPPROVED_ADDITIONAL_CALLSITE")
    guard_start = batch_cu.rfind("#ifndef HERMES_ADMISSION_CPU_ONLY",
                                 0, batch_cu.index(call))
    guard_end = batch_cu.find("#endif // HERMES_ADMISSION_CPU_ONLY",
                              batch_cu.index(call))
    adapter_start = batch_cu.index("PrefillResult PP2StepBackend::prefill(")
    adapter_end = batch_cu.index("void PP2StepBackend::close(", adapter_start)
    need(0 <= guard_start < adapter_start < batch_cu.index(call) <
         adapter_end < guard_end, "LAST_ONLY_NOT_IN_REAL_PP2_BACKEND_ONLY")
    adapter = batch_cu[adapter_start:adapter_end]
    need(adapter.count(call) == 1 and
         adapter.count("pp2::decode_step(") == 0 and
         "last_logits.clear();" in adapter and
         "if (prompt.empty() || prompt.size() > 64)" in adapter and
         "return PrefillResult::unsupported; // untouched; caller may step normally" in adapter and
         "if (!state)" in adapter and
         "if (!ds.inited || ds.ever_advanced || prompt.size() > static_cast<size_t>(ds.capacity))" in adapter and
         "constexpr size_t VOC = 248320u;" in adapter and
         "if (final.size() != VOC)" in adapter and
         "return PrefillResult::failed;" in adapter and
         "last_logits = std::move(final);" in adapter and
         "return PrefillResult::seeded;" in adapter and
         adapter.index("if (prompt.empty() || prompt.size() > 64)") <
         adapter.index("if (!ds.inited || ds.ever_advanced") <
         adapter.index(call) <
         adapter.index("if (final.size() != VOC)") <
         adapter.index("last_logits = std::move(final)"),
         "LAST_ONLY_CAPACITY_FRESH_STATE_OR_VOC_GATE_MISSING")

    need("bool enable_batched_prefill = false;" in batch_hpp and
         "bool enable_parallel_steps = false;" in batch_hpp,
         "CONTINUOUS_SCHEDULER_OPTIN_DEFAULT_CHANGED")
    prefix = batch_cu[batch_cu.index("void ContinuousScheduler::promote("):
                      batch_cu.index("std::size_t ContinuousScheduler::tick(")]
    branch_open = "if (config_.enable_batched_prefill && job->request.prompt.size() <= 64) {"
    branch_end = "      // 'unsupported' guarantees no state mutation:"
    need(prefix.count(branch_open) == 1 and prefix.count("backend_.prefill(") == 1 and
         branch_end in prefix and prefix.index(branch_open) <
         prefix.index("backend_.prefill(") < prefix.index(branch_end),
         "CONTINUOUS_ADMISSION_PREFILL_NOT_EXPLICIT_OPTIN")
    branch = prefix[prefix.index(branch_open):prefix.index(branch_end)]
    need("if (result == PrefillResult::failed) {" in branch and
         "finish(job, JobStatus::failed," in branch and
         "if (result == PrefillResult::seeded) {" in branch and
         "if (last_logits.size() != static_cast<size_t>(config_.vocab_size))" in branch and
         "if (!pp2sampling::select(last_logits, job->request.sampling," in branch and
         "job->sampling_state, best_id, prefill_error))" in branch and
         '"PP2 seeded prefill invalid logits: " + prefill_error' in branch and
         "if (!cancelled) job->generated.push_back(best_id);" in branch and
         "emit_event(job, EventKind::token, best_id);" in branch and
         "emit_event(job, EventKind::admitted);" in branch and
         branch.count("job->prompt_consumed = job->request.prompt.size();") == 1 and
         branch.count("job->generated.push_back(best_id);") == 1 and
         branch.count("emit_event(job, EventKind::token, best_id);") == 1 and
         "++job->prompt_consumed" not in branch and
         branch.index("job->prompt_consumed = job->request.prompt.size();") <
         branch.index("emit_event(job, EventKind::admitted);") <
         branch.index("job->generated.push_back(best_id);") <
         branch.index("emit_event(job, EventKind::token, best_id);") <
         branch.rfind("        continue;"),
         "CONTINUOUS_PREFILL_FINITE_VOC_OR_ONE_TOKEN_COMMIT_FENCE_MISSING")
    # Continue after a seeded result MUST prevent normal prompt replay.
    seeded = branch[branch.index("if (result == PrefillResult::seeded) {"):]
    need("        continue;\n      }" in seeded and
         "backend_.step(" not in seeded and
         "++job->prompt_consumed" not in seeded and
         "emit_event(job, EventKind::admitted);" in prefix[prefix.index(branch_end):],
         "SEEDED_STATE_COULD_REENTER_NORMAL_PROMPT_STEP")

    need("bool batched_prefill = false;" in server and
         "bool continuous_scheduler = false;" in server and
         'if (arg == "--batched-prefill") { cfg.batched_prefill = true; continue; }' in server and
         'if (arg == "--continuous-scheduler") { cfg.continuous_scheduler = true; continue; }' in server and
         "if (cfg.continuous_scheduler) {" in server and
         "options.enable_batched_prefill = cfg.batched_prefill;" in server,
         "SERVING_CLI_TO_SCHEDULER_OPTIN_FENCE_CHANGED")
    need("if (cfg.parallel_steps) {" in server and
         "if (!cfg.continuous_scheduler || cfg.batched_prefill ||" in server and
         "return 2;" in server[server.index("if (cfg.parallel_steps) {"):
                                  server.index("if (cfg.chunked_prefill) {",
                                               server.index("if (cfg.parallel_steps) {"))] and
         "if (cfg.chunked_prefill) {" in server and
         "if (cfg.continuous_scheduler || cfg.active != 1 ||" in server and
         'if (cfg.batched_prefill) {' in server and
         'HERMES_PP2_PREFILL_BF16=1 is not supported by serving' in server,
         "SERVING_PARALLEL_CHUNKED_BF16_INCOMPATIBILITY_CHANGED")


class FrozenWorker14SourceCompatibilityCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = FWD.read_bytes()
        cls.header = HPP.read_bytes()
        cls.v2, cls.composite = compose_strict_new_version(cls.raw, cls.header)

    def test_exact_new_forward_and_final_header_shas(self):
        self.assertEqual(FWD_SHA, sha_bytes(self.raw))
        self.assertEqual(HPP_SHA, sha_bytes(self.header))
        self.assertEqual(FWD_BYTES, len(self.raw))
        self.assertEqual(HPP_BYTES, len(self.header))
        self.assertNotEqual(OLD_FWD_SHA, FWD_SHA)

    def test_existing_old_patchers_physically_frozen(self):
        self.assertEqual(BASE_SHA, sha_bytes(BASE.read_bytes()))
        self.assertEqual(POST_SHA, sha_bytes(POST.read_bytes()))
        self.assertEqual(OLD_FWD_SHA, post.SOURCE_SHA)
        self.assertEqual(BASE_SHA, post.BASE_PATCHER_SHA)
        self.assertEqual(
            (138_635, 145_707,
             "71cf9b54fb2bd4aa0a3dd872271e735e4e420464c0f3d6c4e441fc35e6b5b61a",
             153_081,
             "b1c1ab79f7cc21a623d52cc1e85c172cd0768e0a7f7150aa6dca9adb05bf9268"),
            FWD_VERSIONS["31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d"])
        self.assertEqual(
            (139_430, 146_502,
             "23b192f93051dca6faa46e83f7f1cd0e5dcb210331f31ac6f71eff54197afb52",
             153_876,
             "969448115c45d5dfbb0c9a87c52b87986a8f3781f5f3c31192404ee979221ebb"),
            FWD_VERSIONS["405c15c5c125b0784b3bb7b59b23e3838c4207863d15b4283c791996b84020f0"])

    def test_original_three_marker_patcher_rebases_byte_exact(self):
        self.assertEqual(BASE_NEW_BYTES, len(self.v2))
        self.assertEqual(BASE_NEW_SHA, sha_bytes(self.v2))
        self.assertEqual(3, self.v2.count(base.TAG.encode()))
        self.assertNotIn(post.POST_TAG.encode(), self.v2)
        if is_sync_error_source():
            with self.assertRaises(base.Blocked):
                base.patched_source(self.raw.decode())
            normalized = normalize_for_frozen_patchers(self.raw.decode())
            self.assertEqual(self.v2.decode(),
                             restore_v2_guards(base.patched_source(normalized)))
        else:
            self.assertEqual(self.v2, base.patched_source(self.raw.decode()).encode())

    def test_additive_postffn_composite_byte_exact_3_plus_3(self):
        self.assertEqual(COMPOSITE_NEW_BYTES, len(self.composite))
        self.assertEqual(COMPOSITE_NEW_SHA, sha_bytes(self.composite))
        self.assertEqual(3, self.composite.count(base.TAG.encode()))
        self.assertEqual(3, self.composite.count(post.POST_TAG.encode()))
        self.assertEqual(6, self.composite.count(base.TAG.encode()) +
                         self.composite.count(post.POST_TAG.encode()))
        verify_source_versioned_composite(self.composite)

    def test_sync_guard_blocks_survive_six_marker_composition(self):
        if not is_sync_error_source():
            self.skipTest("current pinned source predates sync-error guard")
        value = self.composite.decode()
        self.assertIn(SYNC_DECODE_POINT, value)
        self.assertIn(SYNC_FFN_SYNC, value)
        self.assertIn("if(ds.synchronous_decode_poisoned){", value)
        self.assertIn("if(boundary_err!=cudaSuccess){", value)
        verify_tracer_only_inserts(self.raw, self.composite)

    def test_sync_error_guard_mutants_rejected_before_and_after_composition(self):
        if not is_sync_error_source():
            self.skipTest("current pinned source predates sync-error guard")
        for old, new in (
            (SYNC_DECODE_POINT, SYNC_DECODE_POINT.replace(
                "synchronous_decode_poisoned=true", "synchronous_decode_poisoned=false", 1)),
            (SYNC_FFN_SYNC, SYNC_FFN_SYNC.replace("return false;", "return true;", 1)),
        ):
            with self.subTest(anchor=old[:36]):
                mutated = self.raw.replace(old.encode(), new.encode(), 1)
                self.assertNotEqual(mutated, self.raw)
                with self.assertRaisesRegex(Blocked, "NEW_SOURCE_VERSION_SHA_MISMATCH"):
                    compose_strict_new_version(mutated, self.header)
        changed_composite = self.composite.replace(
            SYNC_FFN_SYNC.encode(),
            SYNC_FFN_SYNC.replace("return false;", "return true;", 1).encode(), 1)
        with self.assertRaisesRegex(Blocked, "NEW_3_PLUS_3_COMPOSITE_BYTE_SHA_MISMATCH"):
            verify_source_versioned_composite(changed_composite)

    def test_both_callbacks_reside_in_serial_layer0_gdn_only(self):
        text = self.composite.decode()
        gdn = text[text.index(GDN):text.index(FULL)]
        self.assertIn('{"attn_residual", d_x, HID}', gdn)
        self.assertIn('{"attn_post_norm",d_h,HID}', gdn)
        self.assertIn('{"ffn_out",d_down,HID}', gdn)
        self.assertIn('{"post_ffn",d_x,HID}', gdn)
        self.assertEqual(1, gdn.count("l0_postffn_copy("))
        self.assertNotIn("l0_postffn_copy(", text[text.index(FULL):])

    def test_token_pos_same_request_refusal_source_still_present(self):
        value = self.composite.decode()
        self.assertIn("const int expected_tokens[] = {6205, 161421};", value)
        self.assertIn("invocation.state != g_l0_trace_state.load()", value)
        self.assertIn("invocation.position != (long)sequence", value)
        self.assertIn("invocation.position != (long)seq", value)
        self.assertIn("scratch layer0 trace limited to exactly two decode tokens", value)
        self.assertIn("L0TraceScope actual_decode_token(tok,pos,&ds);", value)
        self.assertIn("cudaStreamSynchronize(stream)!=cudaSuccess", value)

    def test_last_logits_only_explicit_seeded_prefill(self):
        verify_lastlogits_api_source(self.raw.decode(), self.header.decode())
        self.assertEqual(1, self.raw.decode().count(API_DECL))
        self.assertEqual(1, self.header.decode().count(API_DECL))
        self.assertIn("return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,true);",
                      self.raw.decode())

    def test_last_logits_exclusive_default_off_gated_batch_adapter(self):
        self.assertEqual(BATCH_CU_SHA, sha_bytes(BATCH_CU.read_bytes()))
        self.assertEqual(BATCH_HPP_SHA, sha_bytes(BATCH_HPP.read_bytes()))
        self.assertEqual(SAMPLING_SHA, sha_bytes(BATCH_HPP.with_name("sampling.hpp").read_bytes()))
        verify_strict_explicit_optin_wiring(
            SERVER.read_text(encoding="utf-8"),
            BATCH_CU.read_text(encoding="utf-8"),
            BATCH_HPP.read_text(encoding="utf-8"))

    def test_old_postffn_compose_preserves_strict_old_source_blocker(self):
        with self.assertRaisesRegex(post.Blocked, "published frozen source"):
            post.compose(self.raw, BASE)
        self.assertNotEqual(post.SOURCE_SHA, FWD_SHA)
        self.assertNotEqual(OLD_COMPOSITE_SHA, sha_bytes(self.composite))

    def test_old_admission_test_still_pins_previous_version(self):
        content = OLD_ADMISSION_TEST.read_text(encoding="utf-8")
        self.assertIn(OLD_FWD_SHA, content)
        self.assertIn(OLD_COMPOSITE_SHA, content)
        self.assertNotIn(FWD_SHA, content)
        self.assertIn("NEW_SOURCE_VERSION_SHA_MISMATCH", source_contract.__code__.co_consts)

    def test_recomposition_deterministic_and_fwd_remains_unchanged(self):
        self.assertEqual((self.v2, self.composite),
                         compose_strict_new_version(self.raw, self.header))
        self.assertEqual(self.raw, FWD.read_bytes())
        self.assertEqual(self.header, HPP.read_bytes())


class NegativeSourceAndGeneratedMutantsCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = FWD.read_bytes()
        cls.header = HPP.read_bytes()
        cls.v2, cls.composite = compose_strict_new_version(cls.raw, cls.header)

    def test_tiny_production_source_whitespace_mutant_rejected(self):
        mutated = self.raw.replace(b"const int T=1; size_t nH", b"const int T = 1; size_t nH", 1)
        self.assertNotEqual(mutated, self.raw)
        with self.assertRaisesRegex(Blocked, "NEW_SOURCE_VERSION_SHA_MISMATCH"):
            compose_strict_new_version(mutated, self.header)

    def test_header_api_declaration_or_comment_mutation_rejected(self):
        for mutate in (
            self.header.replace(b"prefill_into_decode_state_last_logits(",
                                b"prefill_into_decode_state_last_logitx(", 1),
            self.header.replace(b"No serving or scheduler dispatch",
                                b"Serving or scheduler dispatch", 1),
        ):
            with self.subTest(digest=sha_bytes(mutate)):
                self.assertNotEqual(mutate, self.header)
                with self.assertRaisesRegex(Blocked, "NEW_HEADER_VERSION_SHA_MISMATCH"):
                    compose_strict_new_version(self.raw, mutate)

    def test_api_wrapper_true_false_and_bf16_guard_mutants_rejected(self):
        for old, new in (
            (b"return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,true);",
             b"return prefill_into_decode_state_impl(ids,ds,st,err,h_last_out,false);"),
            (b"if(last_only && bf16){", b"if(false && bf16){"),
            (b"const int output_T=last_only?1:T;", b"const int output_T=T;"),
        ):
            with self.subTest(mutant=old[:45]):
                mutated = self.raw.replace(old, new, 1)
                self.assertNotEqual(mutated, self.raw)
                with self.assertRaisesRegex(Blocked, "NEW_SOURCE_VERSION_SHA_MISMATCH"):
                    compose_strict_new_version(mutated, self.header)
                with self.assertRaisesRegex(Blocked, "LAST_"):
                    verify_lastlogits_api_source(mutated.decode(), self.header.decode())

    def test_base_original_anchor_mutant_rejected_independently(self):
        source = normalize_for_frozen_patchers(self.raw.decode())
        for anchor in (base.INCLUDE, base.BEGIN, base.POINT,
                       base.ASYNC_POINT, base.DECODE_POINT):
            with self.subTest(anchor=anchor[:25]):
                mutant = source.replace(anchor, "REMOVED_EXACT_ANCHOR", 1)
                self.assertNotEqual(source, mutant)
                with self.assertRaises(base.Blocked):
                    base.patched_source(mutant)

    def test_duplicate_original_marker_and_repatch_rejected(self):
        with self.assertRaises(base.Blocked):
            base.patched_source(self.raw.decode() + base.TAG)
        with self.assertRaises(post.Blocked):
            post.extend_v2_source(self.composite.decode())

    def test_gdn_postffn_activation_mutants_rejected_independently(self):
        old = post.FFN_ANCHOR
        frozen_v2 = normalize_v2_for_frozen_post(self.v2.decode())
        self.assertEqual(1, frozen_v2[
            frozen_v2.index(GDN):frozen_v2.index(FULL)].count(old))
        for mutated_anchor in (
            old.replace("d_down,FFN,HID,T,stream", "d_core,FFN,HID,T,stream"),
            old.replace(">(d_x,d_down,(int)nH)", ">(d_x,d_core,(int)nH)"),
            old.replace("cudaDeviceSynchronize()", "cudaStreamSynchronize(stream)"),
        ):
            with self.subTest(mutated_sha=sha_bytes(mutated_anchor.encode())):
                v2_mutated = frozen_v2.replace(old, mutated_anchor, 1)
                with self.assertRaisesRegex(post.Blocked, "postFFN hook"):
                    post.extend_v2_source(v2_mutated)

    def test_source_gdn_output_pointer_mutants_rejected_before_patch(self):
        source = self.raw.decode()
        for old, new in (
            ("float*    d_down = (float*)(ws+490240);", "float*    d_down = (float*)(ws+490244);"),
            ("rms_f32_k<<<T,512,(size_t)512*4,stream>>>(d_h,d_x,(float*)wPost->d,T,HID);",
             "rms_f32_k<<<T,512,(size_t)512*4,stream>>>(d_h,d_core,(float*)wPost->d,T,HID);"),
            ("gemv_batch(d_hidb,(uint8_t*)wFd->d,d_down,FFN,HID,T,stream);",
             "gemv_batch(d_hidb,(uint8_t*)wFd->d,d_core,FFN,HID,T,stream);"),
        ):
            with self.subTest(anchor=old[:32]):
                replacement = source.replace(old, new, 1)
                with self.assertRaisesRegex(Blocked, "LAYER0_GDN"):
                    verify_unchanged_gdn_source(replacement)
                with self.assertRaisesRegex(Blocked, "NEW_SOURCE_VERSION_SHA_MISMATCH"):
                    compose_strict_new_version(replacement.encode(), self.header)

    def test_decode_actual_token_position_mutant_rejected_by_base_parser(self):
        source = normalize_for_frozen_patchers(self.raw.decode()).replace(
            base.DECODE_POINT,
            "  ds.ever_advanced=true;\n  cudaPeekAtLastError();", 1)
        with self.assertRaises(base.Blocked):
            base.patched_source(source)

    def test_composite_mutant_in_original_token_id_or_position_rejected(self):
        plain = self.composite.decode()
        for old, new in (
            ("const int expected_tokens[] = {6205, 161421};",
             "const int expected_tokens[] = {6205, 6205};"),
            ("invocation.position != (long)seq",
             "invocation.position == (long)seq"),
            ("invocation.state != g_l0_trace_state.load()",
             "invocation.state == g_l0_trace_state.load()"),
            ("L0TraceScope actual_decode_token(tok,pos,&ds);",
             "L0TraceScope actual_decode_token(tok,0,&ds);"),
            ("g_l0_trace_state.compare_exchange_strong(empty, invocation.state)",
             "g_l0_trace_state.store(invocation.state)"),
        ):
            with self.subTest(anchor=old[:55]):
                mutant = plain.replace(old, new, 1).encode("utf-8")
                self.assertNotEqual(mutant, self.composite)
                with self.assertRaisesRegex(Blocked, "COMPOSITE_BYTE_SHA_MISMATCH"):
                    verify_source_versioned_composite(mutant)

    def test_generated_postffn_pointer_or_callback_order_mutant_rejected(self):
        plain = self.composite.decode()
        for old, new in (
            ('{"ffn_out",d_down,HID}', '{"ffn_out",d_core,HID}'),
            ('{"post_ffn",d_x,HID}', '{"post_ffn",d_down,HID}'),
            ('if(li==0 && std::getenv("HERMES_SCRATCH_LAYER0_POSTFFN_DIR"))',
             'if(li==1 && std::getenv("HERMES_SCRATCH_LAYER0_POSTFFN_DIR"))'),
            ('g_l0_trace_sequence.load() != seq + 1',
             'g_l0_trace_sequence.load() != seq + 2'),
        ):
            with self.subTest(anchor=old[:48]):
                candidate = plain.replace(old, new, 1).encode()
                with self.assertRaisesRegex(Blocked, "COMPOSITE_BYTE_SHA_MISMATCH"):
                    verify_source_versioned_composite(candidate)

    def test_generated_marker_mutants_and_faked_sha_only_block(self):
        for old, new in (
            (base.TAG.encode(), b"UNTRUSTED_TRACE_MARKER"),
            (post.POST_TAG.encode(), b"UNTRUSTED_POSTFFN_MARKER"),
        ):
            self.assertIn(old, self.composite)
            mutant = self.composite.replace(old, new, 1)
            with self.assertRaisesRegex(Blocked, "COMPOSITE_BYTE_SHA_MISMATCH"):
                verify_source_versioned_composite(mutant)

    def test_new_optin_extra_legacy_or_implicit_callsite_blocked(self):
        server = SERVER.read_text(encoding="utf-8")
        batch = BATCH_CU.read_text(encoding="utf-8")
        header = BATCH_HPP.read_text(encoding="utf-8")
        call = "pp2::prefill_into_decode_state_last_logits(prompt, ds, stats, error);"
        for where, changed in (
            ("serving-legacy", (server + "\n" + call, batch, header)),
            ("batch-duplicate", (server, batch + "\n" + call, header)),
            ("header-implicit", (server, batch, header + "\n" + call)),
        ):
            with self.subTest(where=where):
                with self.assertRaisesRegex(Blocked, "UNAPPROVED_ADDITIONAL_CALLSITE"):
                    verify_strict_explicit_optin_wiring(*changed)

    def test_batched_prefill_default_off_mutants_rejected(self):
        server = SERVER.read_text(encoding="utf-8")
        batch = BATCH_CU.read_text(encoding="utf-8")
        header = BATCH_HPP.read_text(encoding="utf-8")
        cases = (
            ("server", server.replace("bool batched_prefill = false;",
                                       "bool batched_prefill = true;", 1),
             batch, header),
            ("batch", server, batch,
             header.replace("bool enable_batched_prefill = false;",
                            "bool enable_batched_prefill = true;", 1)),
        )
        for name, s, b, h in cases:
            with self.subTest(file=name):
                with self.assertRaisesRegex(Blocked, "(DEFAULT_CHANGED|OPTIN_FENCE_CHANGED)"):
                    verify_strict_explicit_optin_wiring(s, b, h)

    def test_missing_scheduler_optin_or_prompt_size_gate_rejected(self):
        server = SERVER.read_text(encoding="utf-8")
        batch = BATCH_CU.read_text(encoding="utf-8")
        header = BATCH_HPP.read_text(encoding="utf-8")
        for old, new in (
            ("if (config_.enable_batched_prefill && job->request.prompt.size() <= 64) {",
             "if (true && job->request.prompt.size() <= 64) {"),
            ("if (config_.enable_batched_prefill && job->request.prompt.size() <= 64) {",
             "if (config_.enable_batched_prefill) {"),
            ("if (last_logits.size() != static_cast<size_t>(config_.vocab_size))",
             "if (last_logits.empty())"),
            ("if (!pp2sampling::select(last_logits, job->request.sampling,",
             "if (pp2sampling::select(last_logits, job->request.sampling,"),
            ("if (result == PrefillResult::failed) {",
             "if (false) {"),
        ):
            with self.subTest(mutated=old[:48]):
                altered = batch.replace(old, new, 1)
                self.assertNotEqual(batch, altered)
                with self.assertRaises(Blocked):
                    verify_strict_explicit_optin_wiring(server, altered, header)

    def test_missing_adapter_capacity_state_voc_gate_rejected(self):
        server = SERVER.read_text(encoding="utf-8")
        batch = BATCH_CU.read_text(encoding="utf-8")
        header = BATCH_HPP.read_text(encoding="utf-8")
        for old, new in (
            ("if (prompt.empty() || prompt.size() > 64)", "if (prompt.empty())"),
            ("if (!ds.inited || ds.ever_advanced || prompt.size() > static_cast<size_t>(ds.capacity))",
             "if (!ds.inited)"),
            ("if (final.size() != VOC)", "if (final.empty())"),
            ("constexpr size_t VOC = 248320u;", "constexpr size_t VOC = 248321u;"),
            ("return PrefillResult::seeded;", "return PrefillResult::unsupported;"),
        ):
            with self.subTest(mutated=old[:55]):
                altered = batch.replace(old, new, 1)
                self.assertNotEqual(batch, altered)
                with self.assertRaises(Blocked):
                    verify_strict_explicit_optin_wiring(server, altered, header)

    def test_duplicate_prompt_or_generated_token_consumption_rejected(self):
        server = SERVER.read_text(encoding="utf-8")
        batch = BATCH_CU.read_text(encoding="utf-8")
        header = BATCH_HPP.read_text(encoding="utf-8")
        for old, new in (
            ("job->prompt_consumed = job->request.prompt.size();",
             "job->prompt_consumed = job->request.prompt.size();\n"
             "          ++job->prompt_consumed;"),
            ("if (!cancelled) job->generated.push_back(best_id);",
             "if (!cancelled) job->generated.push_back(best_id);\n"
             "          job->generated.push_back(best_id);"),
            ("emit_event(job, EventKind::token, best_id);",
             "emit_event(job, EventKind::token, best_id);\n"
             "        emit_event(job, EventKind::token, best_id);"),
            ("        continue;\n      }\n      // 'unsupported' guarantees no state mutation:",
             "        /* fall through and replay prompt */\n      }\n"
             "      // 'unsupported' guarantees no state mutation:"),
        ):
            with self.subTest(mutated=old[:55]):
                mutated = batch.replace(old, new, 1)
                self.assertNotEqual(batch, mutated)
                with self.assertRaises(Blocked):
                    verify_strict_explicit_optin_wiring(server, mutated, header)

    def test_server_cli_parallel_and_legacy_leak_mutants_rejected(self):
        server = SERVER.read_text(encoding="utf-8")
        batch = BATCH_CU.read_text(encoding="utf-8")
        header = BATCH_HPP.read_text(encoding="utf-8")
        for old, new in (
            ('if (arg == "--batched-prefill") { cfg.batched_prefill = true; continue; }',
             'if (arg == "--batched-prefill") { continue; }'),
            ('options.enable_batched_prefill = cfg.batched_prefill;',
             'options.enable_batched_prefill = true;'),
            ('if (!cfg.continuous_scheduler || cfg.batched_prefill ||',
             'if (!cfg.continuous_scheduler || false ||'),
            ('if (cfg.continuous_scheduler || cfg.active != 1 ||',
             'if (false || cfg.active != 1 ||'),
            ('HERMES_PP2_PREFILL_BF16=1 is not supported by serving',
             'HERMES_PP2_PREFILL_BF16=1 is supported by serving'),
        ):
            with self.subTest(mutated=old[:45]):
                mutated = server.replace(old, new, 1)
                self.assertNotEqual(server, mutated)
                with self.assertRaises(Blocked):
                    verify_strict_explicit_optin_wiring(mutated, batch, header)


if __name__ == "__main__":
    unittest.main()
