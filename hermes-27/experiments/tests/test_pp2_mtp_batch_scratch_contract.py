from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
PATCHER = ROOT / "experiments" / "pp2_mtp_batch_scratch_patch.py"
SOURCE = ROOT / "distributed" / "pp2_fwd.cu"

spec = importlib.util.spec_from_file_location("pp2_mtp_batch_scratch_patch", PATCHER)
assert spec and spec.loader
patcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patcher)


class ScratchCompositionTests(unittest.TestCase):
    def test_pinned_translation_unit_composes(self) -> None:
        source = SOURCE.read_bytes()
        self.assertEqual(patcher.sha256(source), patcher.EXPECTED_SOURCE_SHA256)
        result = patcher.transform_source(source)
        self.assertNotEqual(result, source)
        self.assertEqual(result.count(b"PP2_MTP_BATCH_SCRATCH_PATCH_V1"), 1)

    def test_missing_norm_anchor_fails_closed(self) -> None:
        source = SOURCE.read_bytes()
        broken = source.replace(
            b"rms_f32_k<<<output_T,512,(size_t)512*4>>>(d_xn,output_x,(float*)itn->second.d,output_T,HID);",
            b"rms_f32_k<<<output_T,512,(size_t)512*4>>>(d_xn,output_x,(float*)itn->second.d,output_T,HID); // incomplete mutant",
            1,
        )
        self.assertNotEqual(broken, source)
        with self.assertRaises(patcher.Blocked):
            patcher.transform_source(broken, verify_source_sha=False)


if __name__ == "__main__":
    unittest.main()
