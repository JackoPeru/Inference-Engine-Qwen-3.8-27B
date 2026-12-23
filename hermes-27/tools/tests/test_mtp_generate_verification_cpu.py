#!/usr/bin/env python3
"""Run the real K=1 CLI with CPU mocks for PP2, MTP and the hidden copy."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CUDA_HEADER = r'''
#pragma once
#include <cstring>
using cudaError_t = int;
constexpr int cudaSuccess = 0;
constexpr int cudaMemcpyDeviceToHost = 0;
inline int cudaSetDevice(int) { return cudaSuccess; }
inline int cudaMemcpy(void* out, const void* in, size_t bytes, int) {
    std::memcpy(out, in, bytes);
    return cudaSuccess;
}
inline const char* cudaGetErrorString(int) { return "CPU mock"; }
'''
BACKEND = r'''
#include "mtp_gpu.hpp"
#include "pp2_fwd.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

namespace {
constexpr int HID = mtp_gpu::HID;
float raw_hidden[HID];
float xnbuf_hidden[HID];
float expected_hidden[HID];
float output_norm_weight[HID];
bool weights_ready = false;

const char* test_env(const char* name) { return std::getenv(name); }
void init_weights() {
    if (weights_ready) return;
    for (int i = 0; i < HID; ++i)
        output_norm_weight[i] = 0.75f + static_cast<float>(i % 7) * 0.125f;
    weights_ready = true;
}
float raw_value(int token, long pos, int i) {
    return 0.25f + static_cast<float>(i % 13) * 0.01f
        + static_cast<float>(token) * 0.03f + static_cast<float>(pos) * 0.02f;
}
void fill_raw(std::vector<float>& hidden, int token, long pos) {
    hidden.resize(HID);
    for (int i = 0; i < HID; ++i) hidden[i] = raw_value(token, pos, i);
}
void fill_target_hidden(int token, long pos) {
    init_weights();
    double squares = 0.0;
    for (int i = 0; i < HID; ++i) {
        raw_hidden[i] = raw_value(token, pos, i);
        squares += static_cast<double>(raw_hidden[i]) * raw_hidden[i];
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(squares / HID) + 1e-6f);
    for (int i = 0; i < HID; ++i)
        expected_hidden[i] = xnbuf_hidden[i] = raw_hidden[i] * inv_rms * output_norm_weight[i];
    if (const char* bad = test_env("HERMES_TEST_MTP_XNBUF")) {
        if (std::string(bad) == "wrong") xnbuf_hidden[0] += 1.0f;
        if (std::string(bad) == "nan") xnbuf_hidden[HID - 1] = std::numeric_limits<float>::quiet_NaN();
    }
}
std::vector<float> logits() {
    std::vector<float> output(mtp_gpu::VOC, 0.0f);
    output[7] = 1.0f;
    return output;
}
}

namespace pp2 {
bool upload(Stats&, std::string&, const std::string&) { return true; }
void free_all() {}
int eos_token_id() { return 8; }
bool decode_init(DecodeState& state, std::string&, int) {
    state.inited = true;
    state.x1buf = raw_hidden;
    state.xnbuf = test_env("HERMES_TEST_MTP_XNBUF") &&
                  std::string(test_env("HERMES_TEST_MTP_XNBUF")) == "null"
        ? nullptr : xnbuf_hidden;
    return true;
}
void decode_free(DecodeState&) {}
std::vector<float> decode_step(int token, DecodeState&, long pos, std::string&) {
    fill_target_hidden(token, pos);
    return logits();
}
std::vector<float> prefill(const std::vector<int>& inputs, Stats&, std::string&,
                           std::vector<float>* ref_hidden) {
    fill_raw(*ref_hidden, inputs.back(), static_cast<long>(inputs.size() - 1));
    if (const char* bad = std::getenv("HERMES_TEST_MTP_REFERENCE")) {
        if (*bad == 's') ref_hidden->pop_back();
        else ref_hidden->back() = *bad == 'n' ? std::numeric_limits<float>::quiet_NaN()
                                              : std::numeric_limits<float>::infinity();
    }
    const auto row = logits();
    std::vector<float> all;
    for (size_t i = 0; i < inputs.size(); ++i) all.insert(all.end(), row.begin(), row.end());
    return all;
}
bool get_weight_ptr(const std::string& name, void*& ptr, int* ne0,
                    int* ne1, int* gtype, int* dev) {
    std::fprintf(stderr, "MOCK_OUTPUT_NORM_LOOKUP\n");
    if (name != "output_norm.weight") return false;
    init_weights();
    if (const char* bad = test_env("HERMES_TEST_MTP_OUTPUT_NORM")) {
        if (std::string(bad) == "missing") return false;
        if (std::string(bad) == "nonfinite")
            output_norm_weight[0] = std::numeric_limits<float>::infinity();
    }
    ptr = output_norm_weight;
    if (ne0) *ne0 = 5120;
    if (ne1) *ne1 = 1;
    if (gtype) *gtype = 0;
    if (dev) *dev = 1;
    if (const char* bad = test_env("HERMES_TEST_MTP_OUTPUT_NORM")) {
        if (std::string(bad) == "ne0" && ne0) *ne0 = 5119;
        if (std::string(bad) == "ne1" && ne1) *ne1 = 2;
        if (std::string(bad) == "gtype" && gtype) *gtype = 30;
        if (std::string(bad) == "dev" && dev) *dev = 0;
    }
    return true;
}
}

namespace mtp_gpu {
bool init(MtpState& state, std::string&, int capacity) {
    state.inited = true;
    state.capacity = capacity;
    return true;
}
void free_state(MtpState&) {}
bool rewind(MtpState& state, int len, std::string&) {
    return detail::rewind_metadata(state, len);
}
std::vector<float> draft_step(const float* hidden, int token, MtpState& state, long pos, std::string& err) {
    bool normalized = hidden != nullptr;
    for (int i = 0; normalized && i < HID; ++i)
        normalized = std::isfinite(hidden[i]) && hidden[i] == expected_hidden[i];
    std::fprintf(stderr, "MOCK_DRAFT_INPUT pos=%ld token=%d status=%s\n",
                 pos, token, normalized ? "PASS" : "FAIL");
    if (!detail::commit_append(state, pos)) {
        err = "mock draft position rejected";
        return {};
    }
    return logits();
}
}
'''


class MtpVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = tempfile.TemporaryDirectory(prefix="h27-mtp-cli-cpu-")
        cls.addClassCleanup(fixture.cleanup)
        work = Path(fixture.name)
        (work / "cuda_runtime.h").write_text(CUDA_HEADER)
        (work / "backend.cpp").write_text(BACKEND)
        compiler = os.environ.get("CXX", "g++")
        if os.name == "nt" and Path(compiler).name.lower() in {"cl", "cl.exe"}:
            cls.cli = work / "hermes_mtp_generate_cpu.exe"
            vs_install = Path(os.environ.get("VSINSTALLDIR", ""))
            vcvars = Path(os.environ.get("VCVARS64", str(vs_install / "VC/Auxiliary/Build/vcvars64.bat")))
            if not vcvars.is_file():
                raise RuntimeError("set VSINSTALLDIR or VCVARS64 to use MSVC for this CPU mock")
            build = work / "build.cmd"
            build.write_text(
                f'@echo off\ncall "{vcvars}" >nul\n'
                'if errorlevel 1 exit /b %errorlevel%\n'
                f'"{compiler}" /nologo /std:c++20 /O2 /EHsc '
                f'/I"{work}" /I"{ROOT / "distributed"}" '
                f'"{ROOT / "tools/hermes_mtp_generate.cpp"}" '
                f'"{work / "backend.cpp"}" /Fe:"{cls.cli}"\n'
            )
            subprocess.run(["cmd.exe", "/d", "/c", "build.cmd"],
                           cwd=work, check=True, timeout=90)
        else:
            cls.cli = work / "hermes_mtp_generate_cpu"
            subprocess.run([
                compiler, "-std=c++20", "-O2", "-pthread",
                "-I", str(work), "-I", str(ROOT / "distributed"),
                str(ROOT / "tools/hermes_mtp_generate.cpp"), str(work / "backend.cpp"),
                "-o", str(cls.cli),
            ], check=True, timeout=90)

    def run_cli(self, prompt, count, *flags, bad_hidden=None, bad_norm=None, bad_xnbuf=None):
        env = os.environ.copy()
        env.pop("HERMES_TEST_MTP_REFERENCE", None)
        env.pop("HERMES_TEST_MTP_OUTPUT_NORM", None)
        env.pop("HERMES_TEST_MTP_XNBUF", None)
        if bad_hidden:
            env["HERMES_TEST_MTP_REFERENCE"] = bad_hidden
        if bad_norm:
            env["HERMES_TEST_MTP_OUTPUT_NORM"] = bad_norm
        if bad_xnbuf:
            env["HERMES_TEST_MTP_XNBUF"] = bad_xnbuf
        return subprocess.run([
            str(self.cli), "--model", "cpu-mock.gguf", "--prompt-ids", prompt,
            "--max-new-tokens", str(count), *flags,
        ], capture_output=True, text=True, env=env, timeout=10)

    def assert_draft_inputs(self, run, expected):
        actual = re.findall(r"MOCK_DRAFT_INPUT pos=(\d+) token=(\d+) status=(PASS|FAIL)", run.stderr)
        self.assertEqual([(int(pos), int(token)) for pos, token, _ in actual], expected, run.stderr)
        self.assertTrue(all(status == "PASS" for _, _, status in actual), run.stderr)

    def test_seed_can_verify_rollback_before_eos_or_length(self):
        for flags, reason in [((), "length"), (("--eos-token", "7"), "eos")]:
            with self.subTest(reason=reason):
                run = self.run_cli("1,2", 1, "--verify-rollback", *flags)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(json.loads(run.stdout)["stop_reason"], reason)
                self.assertEqual(run.stderr.count("REWIND pos=1"), 1, run.stderr)

    def test_missing_draft_fails_only_when_replay_is_required(self):
        for count, flags in [(1, ()), (3, ("--eos-token", "7"))]:
            with self.subTest(count=count):
                run = self.run_cli("1", count, "--verify-rollback", *flags)
                self.assertNotEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stdout, "")
                self.assertIn("no draft", run.stderr)
                ordinary = self.run_cli("1", count, *flags)
                self.assertEqual(ordinary.returncode, 0, ordinary.stderr)
                self.assertEqual(json.loads(ordinary.stdout)["generated_token_ids"], [7])

    def test_replay_only_once_for_both_seed_and_generation(self):
        for prompt in ("1", "1,2,3"):
            with self.subTest(prompt=prompt):
                run = self.run_cli(prompt, 3, "--verify-rollback", "--compare-target-only")
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stderr.count("REWIND pos="), 1, run.stderr)
                self.assertTrue(json.loads(run.stdout)["target_only_matched"])
                self.assert_draft_inputs(run,
                    [(1, 7), (1, 7), (2, 7)] if prompt == "1" else
                    [(1, 2), (1, 2), (2, 3), (3, 7), (4, 7)])
                self.assertNotIn("MOCK_OUTPUT_NORM_LOOKUP", run.stderr)

    def test_prefill_reference_is_independently_normalized_against_xnbuf(self):
        run = self.run_cli("1", 1, "--verify-prefill-hidden")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stderr.count("MOCK_OUTPUT_NORM_LOOKUP"), 1, run.stderr)

    def test_malformed_reference_resident_norm_and_xnbuf_fail_closed(self):
        cases = [
            ("reference size", {"bad_hidden": "s"}, "full prefill/hidden size mismatch"),
            ("resident norm missing", {"bad_norm": "missing"}, "output_norm.weight unavailable"),
            ("resident norm dims", {"bad_norm": "ne0"}, "output_norm.weight metadata mismatch"),
            ("resident norm rank", {"bad_norm": "ne1"}, "output_norm.weight metadata mismatch"),
            ("resident norm dtype", {"bad_norm": "gtype"}, "output_norm.weight metadata mismatch"),
            ("resident norm device", {"bad_norm": "dev"}, "output_norm.weight metadata mismatch"),
            ("resident norm values", {"bad_norm": "nonfinite"}, "output_norm.weight non-finite"),
            ("xnbuf missing", {"bad_xnbuf": "null"}, "no public PP2 xnbuf hidden"),
            ("xnbuf mismatch", {"bad_xnbuf": "wrong"}, "PP2 xnbuf hidden differs from output_norm reference"),
            ("xnbuf non-finite", {"bad_xnbuf": "nan"}, "PP2 xnbuf hidden non-finite"),
        ]
        for label, kwargs, message in cases:
            with self.subTest(label=label):
                run = self.run_cli("1", 1, "--verify-prefill-hidden", **kwargs)
                self.assertNotEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stdout, "")
                self.assertIn(message, run.stderr)

    def test_nonfinite_reference_hidden_fails_without_a_result(self):
        for bad_hidden in ("nan", "inf"):
            with self.subTest(bad_hidden=bad_hidden):
                run = self.run_cli("1,2", 1, "--verify-prefill-hidden", bad_hidden=bad_hidden)
                self.assertNotEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stdout, "")
                self.assertIn("reference hidden non-finite", run.stderr)
        finite = self.run_cli("1,2", 1, "--verify-prefill-hidden")
        self.assertEqual(finite.returncode, 0, finite.stderr)


if __name__ == "__main__":
    unittest.main()
