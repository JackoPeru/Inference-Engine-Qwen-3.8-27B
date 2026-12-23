#!/usr/bin/env python3
"""Source-only guard: every production target-token selector uses one helper."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class SamplingWiringCPU(unittest.TestCase):
    def test_shared_sampler_is_used_by_cli_legacy_and_continuous_paths(self):
        header = ROOT / "distributed" / "sampling.hpp"
        self.assertTrue(header.is_file(), "shared target sampler header is missing")

        cli = (ROOT / "tools" / "hermes_generate.cpp").read_text(encoding="utf-8")
        server = (ROOT / "serving" / "server.cpp").read_text(encoding="utf-8")
        continuous = (ROOT / "distributed" / "pp2_batch.cu").read_text(encoding="utf-8")

        self.assertEqual(cli.count("pp2sampling::select("), 1)
        self.assertEqual(server.count("pp2sampling::select("), 2)
        self.assertEqual(continuous.count("pp2sampling::select("), 4)

    def test_http_exposes_sampling_fields_and_cli_flags(self):
        server = (ROOT / "serving" / "server.cpp").read_text(encoding="utf-8")
        cli = (ROOT / "tools" / "hermes_generate.cpp").read_text(encoding="utf-8")
        for field in ('"temperature"', '"top_p"', '"top_k"', '"seed"'):
            self.assertTrue(field in server, f"HTTP field missing: {field}")
        for option in ("--temperature", "--top-k", "--top-p", "--seed"):
            self.assertTrue(option in cli, f"CLI option missing: {option}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
