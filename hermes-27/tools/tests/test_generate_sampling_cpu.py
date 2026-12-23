#!/usr/bin/env python3
"""CPU-only CLI target sampling checks using a fake PP2 implementation."""

import json
import os
import subprocess
import sys
import unittest


class GenerateSamplingCPU(unittest.TestCase):
    binary = ""

    def invoke(self, *options, env=None):
        environment = os.environ.copy()
        if env:
            environment.update(env)
        return subprocess.run(
            [self.binary, "--model", "fake.gguf", "--prompt-ids", "1",
             "--max-new-tokens", "1", *options],
            check=False, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=environment, timeout=8,
        )

    def token(self, *options, env=None):
        result = self.invoke(*options, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.splitlines()[-1])["generated_token_ids"][0]

    def test_greedy_default_and_zero_temperature_keep_first_tie(self):
        tied = {"HERMES_TEST_TIED_LOGITS": "1"}
        self.assertEqual(self.token(env=tied), 100)
        self.assertEqual(self.token("--temperature", "0", env=tied), 100)

    def test_seeded_sampling_repeats_on_stepwise_and_batched_prefill(self):
        options = ("--temperature", "1", "--top-k", "2", "--top-p", "1",
                   "--seed", "42")
        for mode in ((), ("--batched-prefill",)):
            first = self.token(*options, *mode)
            self.assertEqual(first, 101)
            self.assertEqual(self.token(*options, *mode), first)

    def test_top_k_and_top_p_filter_before_draw(self):
        self.assertEqual(self.token("--temperature", "1", "--top-k", "1",
                                    "--seed", "42"), 100)
        self.assertEqual(self.token("--temperature", "1", "--top-k", "2",
                                    "--top-p", "0.7", "--seed", "42"), 100)
        self.assertEqual(self.token("--temperature", "1", "--top-p", "0.5",
                                    "--seed", "42"), 100)

    def test_nonfinite_logits_rejected_even_when_greedy(self):
        result = self.invoke("--temperature", "0", "--top-k", "1",
                             env={"HERMES_TEST_NONFINITE": "1"})
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("non-finite logit", result.stderr)

    def test_invalid_sampling_arguments_rejected_before_upload(self):
        for options, detail in (
            (("--temperature", "2.01"), "temperature must be finite"),
            (("--top-k", "248321"), "top-k must be in"),
            (("--top-p", "0"), "top-p must be finite"),
            (("--seed", "-1"), "seed must be a non-negative"),
        ):
            with self.subTest(options=options):
                result = self.invoke(*options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(detail, result.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_generate_sampling_cpu.py /path/to/fake_cli")
    GenerateSamplingCPU.binary = sys.argv[1]
    sys.argv = [sys.argv[0]]
    unittest.main(verbosity=2)
