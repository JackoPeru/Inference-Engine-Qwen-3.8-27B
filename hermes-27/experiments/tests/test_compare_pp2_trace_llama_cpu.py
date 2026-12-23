from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments" / "compare_pp2_trace_llama_cpu.py"
spec = importlib.util.spec_from_file_location("h27_pp2_llama_cpu_compare", SCRIPT)
compare = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(compare)
post = compare.postffn
import pp2_layer0_trace_scratch_patch as trace_patch


class QKSemanticContract(unittest.TestCase):
    def test_extended_ffn_mapping_requires_the_captured_residual_sum(self):
        residual = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        ffn = np.array([[0.5, -0.5], [1.0, -1.0]], dtype=np.float32)
        captures = {"attn_residual-0": residual, "ffn_out-0": ffn,
                    "l_out-0": residual + ffn}
        stages, unavailable = compare.select_comparisons(captures, np)
        self.assertEqual([row[:2] for row in stages[-2:]],
                         [("ffn_out", "ffn_out-0"), ("post_ffn", "l_out-0")])
        self.assertEqual(unavailable[0]["pp2_stage"], "z")
        captures["l_out-0"][1, 0] += 1
        with self.assertRaisesRegex(compare.Blocked, "residual sum"):
            compare.select_comparisons(captures, np)

    def test_head_modulo_and_query_scale(self):
        groups = np.arange(16 * 128, dtype=np.float32).reshape(16, 128) + 1
        q = compare.map_llama_qk(groups, query=True, np=np)
        k = compare.map_llama_qk(groups, query=False, np=np)
        head_map = np.arange(48) % 16
        np.testing.assert_array_equal(q, groups[head_map] * np.float32(1 / np.sqrt(128)))
        np.testing.assert_array_equal(k, groups[head_map])

        wrong_head = groups[(head_map + 1) % 16] * np.float32(1 / np.sqrt(128))
        wrong_scale = groups[head_map]
        for mutant in (wrong_head, wrong_scale):
            metric = compare.compare_arrays(q, mutant, np,
                                            max_abs_limit=None, rmse_limit=None)
            self.assertGreater(metric["max_abs"], 0)
            self.assertIsNotNone(metric["first_nonzero_difference"])
            json.dumps(metric, allow_nan=False)

    def test_pinned_source_contract_proves_mapping_and_stage_pointers(self):
        source_path = ROOT / "distributed" / "pp2_fwd.cu"
        source = source_path.read_text(encoding="utf-8")
        trace = post.extend_v2_source(trace_patch.patched_source(source))
        compare.check_qk_source_contract(source, trace)
        self.assertEqual(((128, 16, 2, 1), 2),
                         compare.llama.EXPECTED["q_conv_predelta-0"])

        with self.assertRaisesRegex(compare.Blocked, "source contract missing"):
            compare.check_qk_source_contract(
                source.replace("hh%(KD/KHD)", "(hh+1)%(KD/KHD)", 1),
                trace)
        with self.assertRaisesRegex(compare.Blocked, "source contract missing"):
            compare.check_qk_source_contract(
                source.replace("1.f/sqrtf(128.f)", "1.f/sqrtf(127.f)", 1), trace)

    def test_nonfinite_comparison_input_rejected(self):
        with self.assertRaisesRegex(compare.Blocked, "nonfinite"):
            compare.compare_arrays(
                np.array([np.nan], dtype=np.float32),
                np.array([0], dtype=np.float32), np,
                max_abs_limit=None, rmse_limit=None)

    def test_thresholds_are_diagnostic_observations(self):
        metric = compare.compare_arrays(
            np.array([1], dtype=np.float32), np.array([0], dtype=np.float32), np,
            max_abs_limit=0.5, rmse_limit=2.0)
        self.assertEqual({"max_abs": True, "rmse": False},
                         metric["diagnostic_threshold_exceeded"])
        json.dumps(metric, allow_nan=False)


class SidecarContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="h27-pp2-llama-cpu-")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.pre = root / "h27-unit"
        self.post_dir = root / "h27-unit-postffn"
        self.pre.mkdir()
        self.post_dir.mkdir()
        for pos in (0, 1):
            for folder in (self.pre, self.post_dir):
                (folder / f"p{pos}_context.txt").write_bytes(
                    post.context_bytes(pos))
            for stage, count in post.PRE_STAGES.items():
                (self.pre / f"p{pos}_{stage}.f32").write_bytes(
                    struct.pack("<f", 0.25) * count)
            for stage, count in post.POST_STAGES.items():
                (self.post_dir / f"p{pos}_{stage}.f32").write_bytes(
                    struct.pack("<f", 0.125) * count)

    def validate(self):
        return post.validate_post_sidecars(self.pre, self.post_dir,
                                           synthetic_test=True)

    def test_exact_pair_inventory_context_and_fingerprints(self):
        witness = self.validate()
        self.assertEqual("SYNTHETIC_CPU_FIXTURE_NOT_RUNTIME", witness["status"])
        _, _, fingerprints = compare.load_pp2_sidecars(self.pre, self.post_dir, np)
        self.assertIn("p0_context.txt", fingerprints["pre"])
        self.assertIn("p1_context.txt", fingerprints["post"])

    def test_missing_and_altered_context_sidecars_rejected(self):
        victim = self.post_dir / "p1_context.txt"
        original = victim.read_bytes()
        victim.unlink()
        with self.assertRaisesRegex(post.Blocked, "missing/extra"):
            self.validate()
        victim.write_bytes(original)
        victim.write_bytes(original.replace(b"161421", b"6205"))
        with self.assertRaisesRegex(post.Blocked, "token/absolute-position"):
            self.validate()

    def test_nonfinite_sidecar_rejected(self):
        victim = self.pre / "p0_q_norm_scaled.f32"
        victim.write_bytes(struct.pack("<f", float("nan")) +
                           victim.read_bytes()[4:])
        with self.assertRaisesRegex(post.Blocked, "raw tensor length or finite"):
            self.validate()
        with self.assertRaisesRegex(compare.Blocked, "nonfinite"):
            compare.load_pp2_sidecars(self.pre, self.post_dir, np)


if __name__ == "__main__":
    unittest.main()
