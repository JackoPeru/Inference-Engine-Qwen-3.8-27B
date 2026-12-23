#!/usr/bin/env python3
"""Offline fail-closed preflight for a *claimed* real layer0 postFFN/llama pair.

This is deliberately a test-only admission contract, NOT a production oracle.
The independent existing parsers do the actual physical verification. In the
published source combination, genuine numeric admission is still BLOCKED:
HERMES does not export z, Q/K semantics are unresolved, and compiled-source
attestation is absent. Synthetic fixtures NEVER enter the physical path.
No CUDA, GGUF inference, model imports, services, network, or Git.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import importlib.util
import math
from pathlib import Path
import struct
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "distributed" / "pp2_fwd.cu"
V2_PATCHER = ROOT / "experiments" / "pp2_layer0_trace_scratch_patch.py"
POST_PATCHER = ROOT / "experiments" / "pp2_layer0_postffn_scratch_patch.py"
HERMES_VERIFIER = ROOT / "experiments" / "verify_hermes_layer0_trace.py"
LLAMA_GUARD = ROOT / "experiments" / "llama_layer0_downstream_capture_guard.py"
LLAMA_VERIFIER = ROOT / "tests" / "reliability_layer0_downstream_callback_verify.py"
LLAMA_TRACER_SOURCE = ROOT / "tests" / "reliability_layer0_downstream_callback_trace.cpp"
LLAMA_TRACER_HELPER = ROOT / "tests" / "reliability_layer0_downstream_callback_sha256.hpp"
COMPARATOR = ROOT / "tests" / "reliability_layer0_compare_authentic.py"

# Rehash all public parsers before using them: no silent worker-side drift.
FROZEN_SHAS = {
    SOURCE: "6faccbda1aaf568deb7767393a53c5ea89a025a97fbc9746a0fc97a61e29469e",
    V2_PATCHER: "80c0be0c1e29faf5db837da306af59ee729d4207c9bc21022163cfdef049c886",
    POST_PATCHER: "4fa1bb4ead989d8297624881d04002c07e2ed4387d3e8642e8feb960628c18ff",
    HERMES_VERIFIER: "d06c4762bc79bca8bb79ef840d7fbdaa94b5297ce2d3909b2a585bbb6fdfb333",
    LLAMA_GUARD: "96797bc499858502077d5ebf42992521e19d469b44a0e34fe5ff65c8183cb2fa",
    LLAMA_VERIFIER: "2d9cc3da5fcb454672efcd63444f55e3da38ad57094f0a5f1bf3112e5087ae10",
    LLAMA_TRACER_SOURCE: "ecaebd72739a2cc443147139b899e58717b532d9bea80da65cb8d11204e46429",
    LLAMA_TRACER_HELPER: "eebe48b6c3518f84c8928b9613e13cb9f92bdb9fb7ceaae06a890c38bf2c37df",
    COMPARATOR: "ee17c4371124e7107d5610305a86fba6eb1a27a56f6c1d22ba09514186246c0e",
}
COMPOSITE_SHA = "4bcf20061bc01e3d69e5b1aff0d54e6396de94cb2943cca3437a2ed3f052cc03"
FULL_GGUF_SHA = "db17acbca53da5a7b0e861175b198cc6fd467865e99d1ad53d9dca584257a1a1"
FULL_GGUF_BYTES = 19_694_360_544
HEX = set("0123456789abcdef")


class Blocked(RuntimeError):
    """No numerical oracle status is ever raised/returned by this module."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise Blocked(reason)


def digest_file(path: Path) -> str:
    state = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            state.update(chunk)
    return state.hexdigest()


def module_from(path: Path, name: str):
    require(path.is_file() and not path.is_symlink() and
            digest_file(path) == FROZEN_SHAS[path],
            f"FROZEN_PARSER_DRIFT: {path.name}")
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "cannot load frozen parser")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


post = module_from(POST_PATCHER, "h27_frozen_post_gate")
hermes = module_from(HERMES_VERIFIER, "h27_frozen_hermes_gate")
llama_guard = module_from(LLAMA_GUARD, "h27_frozen_llama_guard_gate")
llama_verify = module_from(LLAMA_VERIFIER, "h27_frozen_llama_physical_gate")
compare = module_from(COMPARATOR, "h27_frozen_crossengine_gate")

LLAMA_KNOWN = dict(llama_guard.CAPTURE_STAGES)
LLAMA_KNOWN.update(llama_guard.UNPROVEN_ORACLE_STAGES)
REQUIRED_LLAMA = set(LLAMA_KNOWN) | {"z-0"}
REQUIRED_HERMES = {
    "beta_sigmoid", "gate", "q_norm_scaled", "k_norm",
    "attn_output", "attn_post_norm", "ffn_out", "post_ffn", "z",
}


def physical_pin(path: Path, pinned_sha: str, *, size: int | None = None) -> None:
    require(isinstance(pinned_sha, str) and len(pinned_sha) == 64 and
            set(pinned_sha) <= HEX, "INDEPENDENT_SHA256_PIN_REQUIRED")
    require(path.is_file() and not path.is_symlink(), "PHYSICAL_FILE_MISSING_OR_ALIASED")
    if size is not None:
        require(path.stat().st_size == size, "PHYSICAL_SIZE_MISMATCH")
    require(digest_file(path) == pinned_sha, "PHYSICAL_SHA256_MISMATCH")


def source_chain() -> bytes:
    """Check actual published files; compose only in memory."""
    for path, sha in FROZEN_SHAS.items():
        physical_pin(path, sha)
    composed = post.compose(SOURCE.read_bytes(), V2_PATCHER)
    require(hashlib.sha256(composed).hexdigest() == COMPOSITE_SHA,
            "COMPOSED_SOURCE_CHANGED")
    require(composed.count(post.BASE_TAG.encode()) == 3 and
            composed.count(post.POST_TAG.encode()) == 3,
            "LAYER0_V2_OR_POSTFFN_MARKER_DRIFT")
    require(hermes.STAGES == post.PRE_STAGES and
            post.POST_STAGES == {
                "attn_post_norm": 5120, "ffn_out": 5120, "post_ffn": 5120,
            }, "HERMES_STAGE_GEOMETRY_DRIFT")
    return composed


def stage_set(manifest: dict) -> set[str]:
    records = manifest.get("tensors")
    require(isinstance(records, list), "LLAMA_TENSOR_RECORDS_MISSING")
    names = [r.get("name") for r in records if isinstance(r, dict)]
    require(len(names) == len(records) and
            all(isinstance(x, str) for x in names) and
            len(set(names)) == len(names),
            "DUPLICATE_OR_MALFORMED_LLAMA_CALLBACK")
    return set(names)


def unique_real_file_digests(folder: Path, widths: dict[str, int],
                             *, sidecars: frozenset[str] = frozenset()) -> dict[str, str]:
    """Anti-replay: distinguish stage file contents by physical hash.

    Duplicate contents are conservatively rejected, even if they might be
    numerically legitimate; this is a *provenance admission* policy only.
    """
    require(isinstance(sidecars, frozenset) and
            all(isinstance(name, str) and name.endswith((".txt", ".json"))
                for name in sidecars), "INVALID_SIDE_CAR_SET")
    post.checked_inventory(folder, set(widths) | set(sidecars))
    digests: dict[str, str] = {}
    seen: set[str] = set()
    for name, count in widths.items():
        raw = (folder / name).read_bytes()
        require(len(raw) == count * 4, "WRONG_STAGE_FLOAT32_LENGTH")
        require(all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", raw)),
                "NONFINITE_STAGE_TENSOR")
        sha = hashlib.sha256(raw).hexdigest()
        require(sha not in seen, "REPEATED_TENSOR_SHA256_REPLAY")
        seen.add(sha)
        digests[name] = sha
    return digests


def strict_llama_known_geometry(manifest: dict) -> None:
    """Use public strict schema/head/axis parser, never invent z's dimensions."""
    llama_guard.ensure_stage_layout(manifest, stages=LLAMA_KNOWN,
                                    strict_source_contract=True)
    require(stage_set(manifest) == set(LLAMA_KNOWN),
            "LLAMA_KNOWN_STAGE_SET_CHANGED")


def inspect_extended_llama_geometry_no_z_attestation(manifest: dict) -> dict:
    """Strict public-parser geometry on 15 known stages, NOT on unknown z.

    Only call this after the independent physical verifier has authenticated
    the ORIGINAL full manifest, its complete ready counts, and all raw files.
    A local projection for shape checks never changes physical evidence and
    can never supply z's missing source-derived geometry.
    """
    require(stage_set(manifest) == REQUIRED_LLAMA,
            "LLAMA_ALL_16_CALLBACK_STAGES_NOT_PRESENT")
    projected = copy.deepcopy(manifest)
    projected["tensors"] = [
        record for record in projected["tensors"] if record["name"] in LLAMA_KNOWN
    ]
    projected["requested_stages"] = sorted(LLAMA_KNOWN)
    projected["callback_ready_count"] = len(LLAMA_KNOWN)
    projected["callback_ask_count"] = len(LLAMA_KNOWN)
    strict_llama_known_geometry(projected)
    return {
        "schema": "h27.llama-known15-geometry-inspection-not-oracle.v1",
        "known_stages_checked": tuple(sorted(LLAMA_KNOWN)),
        "z_geometry_verified": False,
        "numeric_oracle_admitted": False,
    }


def explicit_semantic_blockers() -> tuple[str, ...]:
    """Recompute grounded unresolved source coverage, no oracle boolean."""
    source_chain()
    have_hermes = set(hermes.STAGES) | set(post.POST_STAGES)
    have_llama = set(LLAMA_KNOWN)
    missing_h = REQUIRED_HERMES - have_hermes
    missing_l = REQUIRED_LLAMA - have_llama
    blockers = []
    if missing_h:
        blockers.append("MISSING_HERMES_Z_STAGE:" + ",".join(sorted(missing_h)))
    if missing_l:
        blockers.append("LLAMA_Z_GEOMETRY_UNVERIFIED:" + ",".join(sorted(missing_l)))
    if ({"q_norm_scaled", "k_norm"} & have_hermes and
            {"q_conv_predelta-0", "k_conv_predelta-0"} <= have_llama):
        blockers.append("QK_REPEAT_SCALE_MAPPING_UNPROVEN")
    if "ffn_out-0" in have_llama:
        blockers.append("LLAMA_FFN_DUPLICATE_CALLBACK_UNPROVEN")
    blockers.append("SOURCE_TO_RUNNING_BINARY_LINKAGE_UNATTESTED")
    blockers.append("INDEPENDENT_CROSSENGINE_SAME_REQUEST_UNATTESTED")
    require(bool(blockers), "UNSAFE_NUMERICAL_ORACLE_PROMOTION")
    return tuple(blockers)


@dataclass(frozen=True)
class FuturePhysicalClaim:
    """All paths are future real artifacts; tests only supply missing/fake."""

    model: Path
    original_pp2: Path
    patched_pp2: Path
    hermes_binary: Path
    hermes_binary_trusted_sha: str
    hermes_v2_dir: Path
    hermes_post_dir: Path
    llama_installed_source: Path
    llama_manifest: Path
    llama_runtime_lock: Path
    llama_binary: Path
    llama_binary_trusted_sha: str


def preflight_future_physical_claim(claim: FuturePhysicalClaim) -> dict:
    """CPU-only *physical* preflight; returns a blocked receipt, never oracle.

    No external commands, no model load and no test_fixture switch. A passing
    file/hash receipt cannot prove that the real binaries executed the exact
    sources, nor establish unsupported Q/K or z operator equivalence.
    """
    composed = source_chain()
    require(claim.original_pp2 == SOURCE and
            claim.original_pp2.name == "pp2_fwd.cu" and
            claim.patched_pp2.name == "pp2_fwd.cu" and
            claim.original_pp2.resolve() != claim.patched_pp2.resolve(),
            "UNTRUSTED_PP2_SOURCE_LOCATION")
    physical_pin(claim.patched_pp2, COMPOSITE_SHA, size=len(composed))
    require(claim.patched_pp2.read_bytes() == composed,
            "COMPOSED_SOURCE_BYTES_NOT_EXACT")
    physical_pin(claim.hermes_binary, claim.hermes_binary_trusted_sha)
    physical_pin(claim.llama_binary, claim.llama_binary_trusted_sha)
    for relative, sha in llama_guard.SOURCE_SHA.items():
        physical_pin(claim.llama_installed_source / relative, sha)
    require(claim.model.is_file(), "MISSING_PHYSICAL_GGUF")
    physical_pin(claim.model, FULL_GGUF_SHA, size=FULL_GGUF_BYTES)
    require(claim.hermes_v2_dir.is_dir() and claim.hermes_post_dir.is_dir() and
            claim.llama_manifest.is_file() and claim.llama_runtime_lock.is_file(),
            "MISSING_REAL_TWO_TOKEN_CAPTURE")

    # The published HERMES verifier ONLY accepts the OLD 3-marker scratch
    # source. Do not falsely pass the additive postFFN source to that verifier
    # or pretend that a base-only binary ran the same request. Reuse the real
    # postFFN raw parser, which explicitly labels its outcome NOT_ORACLE.
    checked_h = post.validate_post_sidecars(
        claim.hermes_v2_dir, claim.hermes_post_dir, model=claim.model)
    require(checked_h["status"] == "CPU_RAW_BYTES_CHECKED_NOT_INDEPENDENT_ORACLE" and
            checked_h["independent_llama_numeric_oracle_verified"] is False,
            "HERMES_RAW_PARSER_UNSAFE_PROMOTION")
    contexts = frozenset({"p0_context.txt", "p1_context.txt"})
    hermes_raw_widths = {
        f"p{pos}_{stage}.f32": size
        for pos in (0, 1) for stage, size in post.PRE_STAGES.items()
    }
    post_raw_widths = {
        f"p{pos}_{stage}.f32": size
        for pos in (0, 1) for stage, size in post.POST_STAGES.items()
    }
    unique_real_file_digests(
        claim.hermes_v2_dir, hermes_raw_widths, sidecars=contexts)
    post_hashes = unique_real_file_digests(
        claim.hermes_post_dir, post_raw_widths, sidecars=contexts)
    require({r["sha256"] for r in checked_h["postffn_tensors"]} ==
            set(post_hashes.values()),
            "POSTFFN_DIGEST_DIFFERS_FROM_PUBLIC_PARSER")

    # Independent llama parser rehashes the complete GGUF + installed runtime
    # set + executable + all requested FP32 files. Check the exporter against
    # a separately supplied pin; a manifest's self-reported SHA is NOT trust.
    doc = compare.read_json(claim.llama_manifest)
    require(doc.get("exporter_sha256") == claim.llama_binary_trusted_sha,
            "LLAMA_EXPORTER_EXTERNAL_SHA_MISMATCH")
    verified_llama = llama_verify.verify_capture(
        claim.llama_manifest, claim.llama_runtime_lock,
        FULL_GGUF_SHA, llama_guard.LIB_SHA["libllama.so.0.5.0"],
        claim.llama_binary)
    require(verified_llama.get("backend") == "llama.cpp" and
            verified_llama.get("one_contiguous_decode_batch") is True,
            "LLAMA_PUBLIC_PHYSICAL_VERIFIER_DID_NOT_AUTHENTICATE_BATCH")
    llama_widths = {
        rec["file"]: rec["elements"] for rec in verified_llama["tensors"]
    }
    actual_llama_digests = unique_real_file_digests(
        claim.llama_manifest.parent, llama_widths,
        sidecars=frozenset({"manifest.json"}))
    require({rec["sha256"] for rec in verified_llama["tensors"]} ==
            set(actual_llama_digests.values()),
            "LLAMA_DIGEST_DIFFERS_FROM_PUBLIC_VERIFIER")
    require(doc.get("greedy_argmax", [None])[0] == 161421,
            "LLAMA_FIRST_ARGMAX_NOT_PRIOR_ANCHOR")
    require(stage_set(doc) == REQUIRED_LLAMA,
            "LLAMA_BETA_Z_GATE_QK_GDN_POSTFFN_COVERAGE_INCOMPLETE")
    checked_geometry = inspect_extended_llama_geometry_no_z_attestation(doc)
    require(checked_geometry["numeric_oracle_admitted"] is False and
            checked_geometry["z_geometry_verified"] is False,
            "UNSAFE_Z_GEOMETRY_OR_ORACLE_PROMOTION")
    blockers = explicit_semantic_blockers()
    return {
        "status": "BLOCKED_NOT_NUMERICAL_ORACLE",
        "physical_bytes_read": True,
        "model_sha256": FULL_GGUF_SHA,
        "source_sha256": FROZEN_SHAS[SOURCE],
        "source_composite_sha256": COMPOSITE_SHA,
        "hermes_binary_sha256": claim.hermes_binary_trusted_sha,
        "llama_binary_sha256": claim.llama_binary_trusted_sha,
        "source_to_binary_execution_proven": False,
        "cross_engine_numeric_oracle_admitted": False,
        "blockers": blockers,
    }


class FrozenSourceAdmissionContractCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.composed = source_chain()

    def test_frozen_public_parser_chain_and_markers(self):
        self.assertEqual(COMPOSITE_SHA, hashlib.sha256(self.composed).hexdigest())
        self.assertEqual(3, self.composed.count(post.BASE_TAG.encode()))
        self.assertEqual(3, self.composed.count(post.POST_TAG.encode()))
        self.assertEqual(FROZEN_SHAS[COMPARATOR], digest_file(COMPARATOR))
        self.assertEqual(FROZEN_SHAS[LLAMA_VERIFIER], digest_file(LLAMA_VERIFIER))

    def test_llama_tracer_and_installed_model_source_pins_required(self):
        self.assertEqual(llama_guard.TRACER_SOURCE_SHA,
                         FROZEN_SHAS[LLAMA_TRACER_SOURCE])
        self.assertEqual(llama_guard.TRACER_HELPER_SHA,
                         FROZEN_SHAS[LLAMA_TRACER_HELPER])
        self.assertEqual(3, len(llama_guard.SOURCE_SHA))
        with tempfile.TemporaryDirectory(prefix="h27-no-llama-source-") as d:
            for relative, sha in llama_guard.SOURCE_SHA.items():
                with self.subTest(relative=relative):
                    with self.assertRaisesRegex(Blocked, "PHYSICAL_FILE_MISSING_OR_ALIASED"):
                        physical_pin(Path(d) / relative, sha)

    def test_historical_v2_checker_cannot_attest_additive_source(self):
        original = SOURCE.read_bytes()
        classic = hermes.reconstructed_patch(original)
        self.assertNotEqual(classic, self.composed)
        self.assertEqual(3, classic.count(post.BASE_TAG.encode()))
        self.assertEqual(0, classic.count(post.POST_TAG.encode()))

    def test_beta_gate_qk_gdn_postnorm_ffn_have_source_metadata_but_z_is_missing(self):
        missing_h = REQUIRED_HERMES - (set(hermes.STAGES) | set(post.POST_STAGES))
        missing_l = REQUIRED_LLAMA - set(LLAMA_KNOWN)
        self.assertEqual({"z"}, missing_h)
        self.assertEqual({"z-0"}, missing_l)
        self.assertIn("z", compare.ALL_KNOWN)
        self.assertIn("z", compare.LLAMA_EXTRA)
        self.assertIsNone(compare._llama_shape("z", True))
        blockers = explicit_semantic_blockers()
        for required in ("MISSING_HERMES_Z_STAGE:z",
                         "LLAMA_Z_GEOMETRY_UNVERIFIED:z-0",
                         "QK_REPEAT_SCALE_MAPPING_UNPROVEN",
                         "SOURCE_TO_RUNNING_BINARY_LINKAGE_UNATTESTED"):
            self.assertIn(required, blockers)

    def test_untrusted_independent_bin_sha_fails_even_for_existing_mock(self):
        with tempfile.TemporaryDirectory(prefix="h27-no-oracle-bin-") as d:
            binary = Path(d) / "tracer"
            binary.write_bytes(b"not a physical compiled exporter")
            with self.assertRaisesRegex(Blocked, "INDEPENDENT_SHA256_PIN_REQUIRED"):
                physical_pin(binary, "")
            with self.assertRaisesRegex(Blocked, "PHYSICAL_SHA256_MISMATCH"):
                physical_pin(binary, "0" * 64)

    def test_fake_gguf_size_never_matches_pinned_model(self):
        with tempfile.TemporaryDirectory(prefix="h27-no-oracle-model-") as d:
            fake = Path(d) / "fake.gguf"
            fake.write_bytes(b"GGUF synthetic NOT real")
            with self.assertRaisesRegex(Blocked, "PHYSICAL_SIZE_MISMATCH"):
                physical_pin(fake, FULL_GGUF_SHA, size=FULL_GGUF_BYTES)

    def test_current_claim_without_physical_trace_is_blocked(self):
        with tempfile.TemporaryDirectory(prefix="h27-no-oracle-current-") as d:
            missing = Path(d)
            candidate = FuturePhysicalClaim(
                model=missing / "missing.gguf", original_pp2=SOURCE,
                patched_pp2=missing / "pp2_fwd.cu",
                hermes_binary=missing / "hermes-compiler-output",
                hermes_binary_trusted_sha="0" * 64,
                hermes_v2_dir=missing / "h27-future",
                hermes_post_dir=missing / "h27-future-postffn",
                llama_installed_source=missing / "llama-src",
                llama_manifest=missing / "manifest.json",
                llama_runtime_lock=missing / "runtime.lock",
                llama_binary=missing / "llama-tracer",
                llama_binary_trusted_sha="0" * 64,
            )
            with self.assertRaisesRegex(Blocked, "PHYSICAL_FILE_MISSING_OR_ALIASED"):
                preflight_future_physical_claim(candidate)

    def test_mutated_published_source_sha_must_fail_before_any_capture(self):
        with tempfile.TemporaryDirectory(prefix="h27-source-mutation-") as d:
            fake = Path(d) / "pp2_fwd.cu"
            fake.write_bytes(SOURCE.read_bytes().replace(b"HID=5120", b"HID=5121", 1))
            with self.assertRaisesRegex(Blocked, "PHYSICAL_SHA256_MISMATCH"):
                physical_pin(fake, FROZEN_SHAS[SOURCE])

    def test_llama_independent_verifier_rejects_missing_real_capture(self):
        with tempfile.TemporaryDirectory(prefix="h27-no-llama-manifest-") as d:
            folder = Path(d)
            with self.assertRaises((ValueError, OSError)):
                llama_verify.verify_capture(
                    folder / "manifest.json", folder / "runtime.lock",
                    FULL_GGUF_SHA, llama_guard.LIB_SHA["libllama.so.0.5.0"],
                    folder / "nonexistent-exporter")

    def test_duplicate_json_manifest_key_rejected_by_public_reader(self):
        with tempfile.TemporaryDirectory(prefix="h27-no-oracle-json-") as d:
            manifest = Path(d) / "manifest.json"
            manifest.write_text('{"schema":"genuine","schema":"synthetic"}',
                                encoding="utf-8")
            with self.assertRaises(compare.Blocked):
                compare.read_json(manifest)

    def test_comparator_never_supports_qk_z_as_direct_same_stage(self):
        self.assertNotIn("q_norm_scaled", compare.COMPARABLE)
        self.assertNotIn("k_norm", compare.COMPARABLE)
        self.assertNotIn("z", compare.COMPARABLE)
        self.assertNotIn("ffn_out", compare.COMPARABLE)
        self.assertNotIn("attn_post_norm", compare.COMPARABLE)
        self.assertEqual(compare._llama_shape("attn_post_norm", True), (5120, 2, 1, 1))
        self.assertEqual(compare._llama_shape("ffn_out", True), (5120, 2, 1, 1))


def fake_known_metadata():
    """Pure metadata fixture ONLY, not a generated llama trace."""
    tensors = []
    for name, (spec, axis) in LLAMA_KNOWN.items():
        dims = [v[0] if isinstance(v, tuple) else v for v in spec]
        n = math.prod(dims)
        nb = [4]
        for dim in dims[:3]:
            nb.append(nb[-1] * dim)
        tensors.append({
            "name": name, "shape": dims, "token_axis": axis,
            "elements": n, "bytes": n * 4, "file": name + ".f32",
            "source_type": "f32", "source_strides_bytes": nb,
            "buffer": "SYNTHETIC_CPU_METADATA_ONLY",
            "sha256": "f" * 64,
        })
    return {
        "schema": llama_verify.SCHEMA,
        "backend": "llama.cpp",
        "status": "CAPTURED_NOT_INDEPENDENTLY_COMPARED",
        "layer": 0, "n_gpu_layers": 80,
        "tensor_data_format": "little-endian-fp32-ne0-fastest",
        "prompt_ids": [6205, 161421], "absolute_positions": [0, 1],
        "one_contiguous_decode_batch": True,
        "greedy_argmax": [161421, 15],
        "requested_stages": sorted(LLAMA_KNOWN),
        "callback_ask_count": len(tensors),
        "callback_ready_count": len(tensors),
        "tensors": tensors,
        "_fixture": "SYNTHETIC_ONLY_NEVER_ORACLE",
    }


class SourceDerivedGeometryNegativeCPU(unittest.TestCase):
    def setUp(self):
        self.doc = fake_known_metadata()

    def test_synthetic_metadata_known_15_stages_is_not_an_oracle(self):
        strict_llama_known_geometry(self.doc)
        self.assertEqual("SYNTHETIC_ONLY_NEVER_ORACLE", self.doc["_fixture"])
        self.assertNotIn("z-0", stage_set(self.doc))
        self.assertEqual(15, len(self.doc["tensors"]))

    def test_cannot_promote_extra_z_with_no_source_derived_axis(self):
        item = dict(self.doc["tensors"][0])
        item.update(name="z-0", file="z-0.f32",
                    shape=[13, 2, 1, 1], elements=26, bytes=104)
        self.doc["tensors"].append(item)
        self.doc["requested_stages"] = sorted(
            self.doc["requested_stages"] + ["z-0"])
        self.doc["callback_ask_count"] += 1
        self.doc["callback_ready_count"] += 1
        with self.assertRaises(llama_guard.Blocked):
            strict_llama_known_geometry(self.doc)
        # The comparator's low-level parser not knowing z dimensions cannot
        # be used as proof of a head-axis contract for that named callback.
        self.assertIsNone(compare._llama_shape("z", True))
        projection = inspect_extended_llama_geometry_no_z_attestation(self.doc)
        self.assertFalse(projection["z_geometry_verified"])
        self.assertFalse(projection["numeric_oracle_admitted"])

    def test_mutated_beta_gdn_qk_postnorm_shape_or_axis_fails(self):
        cases = (
            ("beta_sigmoid-0", "shape", [48, 2, 1, 1]),
            ("attn_output-0", "shape", [6144, 2, 1, 1]),
            ("q_conv_predelta-0", "shape", [128, 24, 2, 1]),
            ("k_conv_predelta-0", "token_axis", 1),
            ("gate-0", "token_axis", 2),
            ("attn_post_norm-0", "shape", [5120, 1, 2, 1]),
            ("ffn_out-0", "token_axis", 2),
            ("post_ffn-0", "shape", [10240, 1, 1, 1]),
        )
        for stage, key, value in cases:
            with self.subTest(stage=stage, key=key):
                candidate = fake_known_metadata()
                rec = next(x for x in candidate["tensors"] if x["name"] == stage)
                rec[key] = value
                with self.assertRaises(llama_guard.Blocked):
                    strict_llama_known_geometry(candidate)

    def test_replay_different_token_position_or_two_batches_rejected(self):
        cases = (
            ("prompt_ids", [6205, 6205]),
            ("absolute_positions", [0, 0]),
            ("absolute_positions", [1, 2]),
            ("one_contiguous_decode_batch", False),
            ("greedy_argmax", [15, 161421]),
            ("callback_ready_count", 0),
        )
        for key, val in cases:
            with self.subTest(field=key):
                candidate = fake_known_metadata()
                candidate[key] = val
                with self.assertRaises(llama_guard.Blocked):
                    strict_llama_known_geometry(candidate)

    def test_duplicate_or_missing_required_stage_rejected(self):
        candidate = fake_known_metadata()
        candidate["tensors"].append(dict(candidate["tensors"][0]))
        candidate["callback_ready_count"] += 1
        candidate["callback_ask_count"] += 1
        with self.assertRaisesRegex(Blocked, "DUPLICATE_OR_MALFORMED"):
            stage_set(candidate)
        candidate = fake_known_metadata()
        candidate["tensors"].pop()
        with self.assertRaises(llama_guard.Blocked):
            strict_llama_known_geometry(candidate)

    def test_wrong_source_strides_scalar_type_and_backend_rejected(self):
        cases = (
            ("source_strides_bytes", [2, 10, 100, 1000]),
            ("source_type", "q4"),
            ("buffer", ""),
        )
        for key, val in cases:
            with self.subTest(field=key):
                candidate = fake_known_metadata()
                candidate["tensors"][0][key] = val
                with self.assertRaises(llama_guard.Blocked):
                    strict_llama_known_geometry(candidate)

    def test_repeated_digest_cannot_be_admitted_even_with_correct_length(self):
        with tempfile.TemporaryDirectory(prefix="h27-digest-fixture-") as root:
            folder = Path(root)
            a, b = "p0_fake_a.f32", "p0_fake_b.f32"
            # Synthetic values are physically distinct for the positive
            # *bytes-only* helper; no caller can get numeric-oracle status.
            (folder / a).write_bytes(struct.pack("<4f", 1, 2, 3, 4))
            (folder / b).write_bytes(struct.pack("<4f", 5, 6, 7, 8))
            receipt = unique_real_file_digests(folder, {a: 4, b: 4})
            self.assertEqual(2, len(set(receipt.values())))
            (folder / b).write_bytes((folder / a).read_bytes())
            with self.assertRaisesRegex(Blocked, "REPEATED_TENSOR_SHA256_REPLAY"):
                unique_real_file_digests(folder, {a: 4, b: 4})

    def test_truncation_nonfinite_and_extra_file_rejected(self):
        with tempfile.TemporaryDirectory(prefix="h27-badbytes-fixture-") as root:
            folder = Path(root)
            f = folder / "stage.f32"
            original = struct.pack("<2f", 1, 2)
            for bad, reason in (
                (original[:-4], "WRONG_STAGE_FLOAT32_LENGTH"),
                (struct.pack("<f", float("nan")) + original[4:],
                 "NONFINITE_STAGE_TENSOR"),
                (struct.pack("<f", float("inf")) + original[4:],
                 "NONFINITE_STAGE_TENSOR"),
            ):
                with self.subTest(reason=reason):
                    f.write_bytes(bad)
                    with self.assertRaisesRegex(Blocked, reason):
                        unique_real_file_digests(folder, {"stage.f32": 2})
            f.write_bytes(original)
            (folder / ".partial").write_bytes(b"stale")
            with self.assertRaises(post.Blocked):
                unique_real_file_digests(folder, {"stage.f32": 2})

    def test_context_sidecar_is_allowed_but_unaccounted_file_rejected(self):
        with tempfile.TemporaryDirectory(prefix="h27-digest-context-fixture-") as root:
            folder = Path(root)
            (folder / "p0_context.txt").write_bytes(b"synthetic, not real context")
            (folder / "p0_ffn_out.f32").write_bytes(struct.pack("<f", 2.25) * 5120)
            hashes = unique_real_file_digests(
                folder, {"p0_ffn_out.f32": 5120},
                sidecars=frozenset({"p0_context.txt"}))
            self.assertEqual(1, len(hashes))
            (folder / "unexpected").mkdir()
            with self.assertRaises(post.Blocked):
                unique_real_file_digests(
                    folder, {"p0_ffn_out.f32": 5120},
                    sidecars=frozenset({"p0_context.txt"}))

    def test_paired_v2_postffn_public_parser_rejects_token_replay(self):
        with tempfile.TemporaryDirectory(prefix="h27-paired-fixture-") as root:
            d = Path(root)
            base = d / "h27-future-test-only"
            later = d / "h27-future-test-only-postffn"
            base.mkdir()
            later.mkdir()
            for pos in (0, 1):
                side = post.context_bytes(pos)
                (base / f"p{pos}_context.txt").write_bytes(side)
                (later / f"p{pos}_context.txt").write_bytes(side)
                for stage, width in post.PRE_STAGES.items():
                    (base / f"p{pos}_{stage}.f32").write_bytes(
                        struct.pack("<f", 0.10 + 0.01 * pos) * width)
                for stage, width in post.POST_STAGES.items():
                    (later / f"p{pos}_{stage}.f32").write_bytes(
                        struct.pack("<f", 0.21 + 0.01 * pos) * width)
            parsed = post.validate_post_sidecars(
                base, later, synthetic_test=True)
            self.assertEqual("SYNTHETIC_CPU_FIXTURE_NOT_RUNTIME",
                             parsed["status"])
            self.assertFalse(parsed["independent_llama_numeric_oracle_verified"])
            (later / "p1_context.txt").write_bytes(post.context_bytes(0))
            with self.assertRaises(post.Blocked):
                post.validate_post_sidecars(base, later, synthetic_test=True)


if __name__ == "__main__":
    unittest.main()
