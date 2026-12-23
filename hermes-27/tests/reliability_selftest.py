#!/usr/bin/env python3
"""Pure-CPU end-to-end tests of the release QA harness; no real HERMES or GPU."""
from __future__ import annotations

import hashlib
import http.server
import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from array import array
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
from reliability_core import (GateFailure, RunReport, metric_values, request, require,
                              sse_request, validate_chat, validate_sse)
import verify_release_online as release_online
from verify_release_online import OnlineGate
import verify_release_logits as logits
import verify_release_independent as independent
import verify_release_prefill as prefill
import verify_release_summary as release_summary


class MockHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def emit(self, code, obj, content_type="application/json"):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, code, reason):
        self.emit(code, {"error": {"code": reason, "message": reason, "type": "invalid_request_error"}})

    def authenticate(self):
        if self.headers.get("Authorization") == "Bearer test-secret":
            return True
        self.error(401, "invalid_api_key")
        return False

    def do_GET(self):
        if not self.authenticate():
            return
        if self.path == "/health":
            return self.emit(200, {"ready": True, "status": "ok"})
        if self.path == "/v1/models":
            return self.emit(200, {"data": [{"id": "hermes-27"}]})
        if self.path == "/metrics":
            body = ("hermes_server_ready 1\nhermes_requests_active 0\n"
                    "hermes_requests_queued 0\nhermes_inference_errors_total 0\n"
                    "hermes_requests_cancelled_total " +
                    ("1" if self.server.cancelled.is_set() else "0") + "\n"
                    'hermes_vram_used_mib{gpu="0"} 1000\n'
                    'hermes_vram_used_mib{gpu="1"} 1100\n')
            raw = body.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(raw)
            return
        self.error(404, "not_found")

    def do_POST(self):
        if not self.authenticate():
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw)
        except ValueError:
            return self.error(400, "invalid_json")
        if self.path == "/v1/cancel":
            if (isinstance(obj, dict) and obj.get("id") == "fake-id" and
                    self.server.stream_waiting):
                self.server.cancelled.set()
                return self.emit(202, {"id": "fake-id", "cancelled": True})
            return self.error(404, "not_found")
        if self.path != "/v1/chat/completions":
            return self.error(404, "not_found")
        if not isinstance(obj, dict):
            return self.error(400, "invalid_type")
        supported = {"model", "messages", "max_tokens", "max_completion_tokens",
                     "reasoning", "stream", "temperature", "top_p"}
        if set(obj) - supported:
            return self.error(400, "unsupported_parameter")
        if obj.get("model") != "hermes-27":
            return self.error(404, "model_not_found")
        if obj.get("temperature", 0) != 0 or obj.get("top_p", 1) != 1:
            return self.error(400, "unsupported_value")
        if ("max_completion_tokens" in obj and "max_tokens" in obj):
            return self.error(400, "invalid_value")
        n = obj.get("max_tokens", 3)
        if type(n) is not int or n < 1 or n > 8192:
            return self.error(400, "invalid_value")
        messages = obj.get("messages")
        if not isinstance(messages, list) or not messages:
            return self.error(400, "invalid_value")
        if any(m.get("role") not in ("system", "user", "assistant") or
               not isinstance(m.get("content"), str) for m in messages):
            return self.error(400, "unsupported_value")
        prompt = messages[0]["content"]
        text = "QA:" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12] + " 🚀 中文"
        first = prompt.startswith("fixture:")
        prompt_len = int(prompt.split(":")[-1]) if first else 11
        if obj.get("stream"):
            if prompt.startswith("Write a very long"):
                initial = {"id": "fake-id", "model": "hermes-27",
                           "object": "chat.completion.chunk",
                           "choices": [{"delta": {"role": "assistant"},
                                        "finish_reason": None}]}
                terminal = {"id": "fake-id", "model": "hermes-27",
                            "object": "chat.completion.chunk",
                            "choices": [{"delta": {}, "finish_reason": "cancelled"}]}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.server.stream_waiting = True
                self.wfile.write(("data: " + json.dumps(initial) + "\n\n").encode())
                self.wfile.flush()
                self.server.cancelled.wait(timeout=6)
                self.wfile.write(("data: " + json.dumps(terminal) +
                                  "\n\ndata: [DONE]\n\n").encode())
                self.wfile.flush()
                self.server.stream_waiting = False
                self.close_connection = True
                return
            chunks = ["QA:", text[3:10], text[10:16], text[16:]]
            stream = []
            def chunk(delta, finish=None):
                return {"id": "fake-id", "model": "hermes-27",
                        "object": "chat.completion.chunk",
                        "choices": [{"delta": delta, "finish_reason": finish}]}
            stream.append(chunk({"role": "assistant"}))
            for value in chunks:
                stream.append(chunk({"content": value}))
            stream.append(chunk({}, "length"))
            payload = "".join("data: " + json.dumps(row, ensure_ascii=False) +
                              "\n\n" for row in stream) + "data: [DONE]\n\n"
            binary = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(binary)))
            self.end_headers()
            self.wfile.write(binary)
            return
        self.emit(200, {"object": "chat.completion", "id": "fake-id",
                        "model": "hermes-27",
                        "choices": [{"message": {"role": "assistant", "content": text},
                                     "finish_reason": "length"}],
                        "usage": {"prompt_tokens": prompt_len, "completion_tokens": n,
                                  "total_tokens": prompt_len + n}})


class TestReliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        cls.server.daemon_threads = True
        cls.server.cancelled = threading.Event()
        cls.server.stream_waiting = False
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.args = SimpleNamespace(base_url=cls.base, api_key="test-secret",
                                   model="hermes-27", timeout=8, concurrency=[1, 2, 4, 8])
        cls.gate = OnlineGate(cls.args)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def test_http_validation_and_auth(self):
        self.assertTrue(self.gate.health())
        self.assertEqual(self.gate.errors()["cases"], 13)
        self.assertEqual(self.gate.auth()["unauthenticated_health_and_chat"], 401)

    def test_backpressure_mock_cannot_claim_pass(self):
        # A fast fake service with no queue capacity bound must NOT satisfy
        # the live 429/Retry-After release requirement.
        with self.assertRaises(GateFailure):
            self.gate.backpressure()

    def test_active_stream_cancel_and_metrics(self):
        self.server.cancelled.clear()
        self.assertEqual(self.gate.cancellation()["finish_reason"], "cancelled")

    def test_unicode_sse_and_concurrency(self):
        result = self.gate.unicode()
        self.assertEqual(len(result["unicode_cases"]), 8)
        for n in (1, 2, 4, 8):
            with self.subTest(n=n):
                self.assertEqual(self.gate.concurrency(n, 2)["requests"], n * 2)

    @staticmethod
    def _metrics_sample(gpus):
        return {'hermes_vram_used_mib{gpu="0"}': gpus[0],
                'hermes_vram_used_mib{gpu="1"}': gpus[1]}

    def _memory_run(self, metrics_samples, smi_samples, *, cycles=2, tolerance=128):
        gate = OnlineGate(self.args)
        gate.query = lambda *args, **kwargs: None
        gate.assert_drained = lambda: None
        metrics = iter(metrics_samples)
        gate.metrics = lambda: next(metrics)
        gate.concurrency = lambda n, repeats: {"N": n, "repeats": repeats}
        with patch("verify_release_online.nvidia_vram", side_effect=smi_samples):
            return gate.memory(cycles, tolerance)

    def test_memory_rejects_baseline_over_hard_cap_without_growth(self):
        over_cap = [15361, 1000]
        with self.assertRaises(GateFailure):
            self._memory_run([self._metrics_sample(over_cap)] * 3,
                             [(1000, 1000)] * 3)

    def test_memory_rejects_post_cycle_over_hard_cap(self):
        with self.assertRaises(GateFailure):
            self._memory_run([self._metrics_sample([15359, 1000]),
                              self._metrics_sample([15361, 1000]),
                              self._metrics_sample([15361, 1000])],
                             [(1000, 1000)] * 3)

    def test_memory_rejects_nonfinite_negative_boolean_and_malformed_reads(self):
        bad_values = (math.nan, math.inf, -math.inf, -1, True, "1000")
        for sample_index in (0, 1):
            for source in ("metrics", "smi"):
                for gpu in (0, 1):
                    for bad in bad_values:
                        with self.subTest(sample=sample_index, source=source,
                                          gpu=gpu, bad=bad):
                            metrics = [self._metrics_sample([1000, 1000]) for _ in range(3)]
                            smi = [(1000, 1000) for _ in range(3)]
                            if source == "metrics":
                                keys = list(metrics[sample_index])
                                metrics[sample_index] = dict(metrics[sample_index])
                                metrics[sample_index][keys[gpu]] = bad
                            else:
                                values = list(smi[sample_index])
                                values[gpu] = bad
                                smi[sample_index] = tuple(values)
                            with self.assertRaises(GateFailure):
                                self._memory_run(metrics, smi)

    def test_memory_checks_growth_for_each_gpu_and_source(self):
        for source in ("metrics", "smi"):
            for gpu in (0, 1):
                with self.subTest(source=source, gpu=gpu):
                    before = [1000, 1000]
                    after = [1000, 1000]
                    after[gpu] += 129
                    metrics = [self._metrics_sample(before),
                               self._metrics_sample(after),
                               self._metrics_sample(after)]
                    smi = [(1000, 1000)] * 3
                    if source == "smi":
                        metrics = [self._metrics_sample(before)] * 3
                        smi = [tuple(before), tuple(after), tuple(after)]
                    with self.assertRaises(GateFailure):
                        self._memory_run(metrics, smi)

    def test_memory_passes_exact_hard_cap_and_growth_limit(self):
        baseline = [15232, 15232]
        at_cap = [15360, 15360]
        result = self._memory_run(
            [self._metrics_sample(baseline), self._metrics_sample(at_cap),
             self._metrics_sample(at_cap)],
            [tuple(baseline), tuple(at_cap), tuple(at_cap)])
        self.assertEqual(len(result["checkpoints"]), 2)
        self.assertEqual(result["checkpoints"][-1]["metrics_mib"], tuple(at_cap))

    def test_memory_requires_two_cycles_and_caps_user_tolerance(self):
        metrics = [self._metrics_sample([1000, 1000])] * 3
        smi = [(1000, 1000)] * 3
        for kwargs in ({"cycles": 1, "tolerance": 128},
                       {"cycles": 2, "tolerance": 129}):
            with self.subTest(kwargs=kwargs), self.assertRaises(GateFailure):
                self._memory_run(metrics, smi, **kwargs)

    def test_concurrency_requires_two_repeats_and_reports_completed_work(self):
        with self.assertRaises(GateFailure):
            self.gate.concurrency(1, 1)
        result = self.gate.concurrency(2, 2)
        self.assertEqual(result["requests"], 4)
        self.assertEqual(result["repeats"], 2)
        self.assertIs(result["deterministic_text_isolation"], True)

    def test_memory_accounting_and_exact_context(self):
        with patch("verify_release_online.nvidia_vram", return_value=(1000, 1200)):
            result = self.gate.memory(2, 0)
        self.assertEqual(len(result["checkpoints"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            path.write_text(json.dumps({"schema": "h27.context-fixtures.v1",
                "cases": [{"tokens": n, "messages": [{"role": "user",
                 "content": f"fixture:{n}"}], "thinking": False}
                          for n in (129, 1024, 8192)]}), encoding="utf-8")
            self.assertEqual(self.gate.contexts(path)["validated_contexts"], [129, 1024, 8192])

    def test_malformed_sse_is_fatal(self):
        with self.assertRaises(GateFailure):
            validate_sse([{"error": {"message": "oops"}}, "[DONE]"], "hermes-27")
        with self.assertRaises(GateFailure):
            validate_sse([{"object": "chat.completion.chunk",
                           "model": "hermes-27", "id": "x",
                           "choices": [{"delta": {"content": "ok"},
                                        "finish_reason": "length"}]},
                          "[DONE]", "[DONE]"], "hermes-27")

    def test_release_outcome_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            r = RunReport("cpu-test")
            r.record("positive", lambda: {"fine": True})
            r.skip("missing-gpu", "no permission")
            self.assertEqual(r.save(Path(d) / "report.json")[0], 2)
            r.record("broken", lambda: require(False, "mismatch"))
            self.assertEqual(r.save(Path(d) / "report.json")[0], 1)
            report = json.loads((Path(d) / "report.json").read_text())
            self.assertEqual(report["status"], "NO_GO")

    def _make_logits_capture(self, root):
        model = root / "actual.gguf"
        model.write_bytes(b"GGUF" * 1024)
        records = [{"prompt_index": i, "prompt_ids": [1, 2, 3, i + 4],
                    "generated_token_ids": [42] * 3, "stop_reason": "length"}
                   for i in range(4)]
        jsonl = root / "tokens.jsonl"
        jsonl.write_text("".join(json.dumps(record) + "\n" for record in records))
        values = array("f", [0.0]) * logits.VOCAB
        values[42] = 2.0
        values[43] = 2.0  # Tied maximum verifies the first winning ID is recorded.
        manifests = {}
        for backend in ("hermes-27", "llama.cpp"):
            folder = root / backend
            folder.mkdir()
            for i in range(len(records)):
                for j in range(len(records[i]["generated_token_ids"])):
                    (folder / f"prompt_{i}_step_{j}.f32").write_bytes(values.tobytes())
            binary = root / f"{backend}-exporter.bin"
            binary.write_bytes((backend + " independent exporter").encode())
            args = SimpleNamespace(backend=backend, run_id="qarelease-123456789",
                                   exporter_version="selftest (mock)", gguf=model,
                                   exporter_binary=binary, jsonl=jsonl, dump_dir=folder,
                                   max_age_seconds=3600)
            result = logits.make_manifest(args)
            path = root / (backend + ".json")
            path.write_text(json.dumps(result))
            manifests[backend] = path
        compare_args = SimpleNamespace(hermes_manifest=manifests["hermes-27"],
                                       llama_manifest=manifests["llama.cpp"],
                                       max_age_seconds=3600, max_abs=.002,
                                       max_rmse=.0005)
        independent_args = SimpleNamespace(gguf=model,
                                           llama_manifest=manifests["llama.cpp"],
                                           hermes_manifest=manifests["hermes-27"],
                                           max_age_seconds=3600)
        return manifests, compare_args, independent_args

    def _assert_both_logits_gates_reject(self, compare_args, independent_args):
        root = Path(compare_args.hermes_manifest).parent
        full_report, greedy_report = root / "full-cli.json", root / "greedy-cli.json"
        with patch("sys.argv", ["verify_release_logits.py", "compare",
                                 "--hermes-manifest", str(compare_args.hermes_manifest),
                                 "--llama-manifest", str(compare_args.llama_manifest),
                                 "--max-age-seconds", "3600", "--max-abs", ".002",
                                 "--max-rmse", ".0005", "--out", str(full_report)]), \
                patch("sys.stdout", StringIO()), patch("sys.stderr", StringIO()):
            full_exit = logits.main()
        with patch("sys.argv", ["verify_release_independent.py", "--gguf",
                                 str(independent_args.gguf), "--llama-manifest",
                                 str(independent_args.llama_manifest), "--hermes-manifest",
                                 str(independent_args.hermes_manifest), "--max-age-seconds",
                                 "3600", "--out", str(greedy_report)]), \
                patch("sys.stdout", StringIO()), patch("sys.stderr", StringIO()):
            greedy_exit = independent.main()
        self.assertEqual((full_exit, greedy_exit), (1, 1))
        self.assertEqual(json.loads(full_report.read_text())["status"], "FAIL")
        greedy_check = json.loads(greedy_report.read_text())["checks"][0]
        self.assertEqual(greedy_check["status"], "FAIL")

    def test_logits_manifest_distinct_captures_pass_and_checksums_are_bound(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, compare_args, independent_args = self._make_logits_capture(root)
            result = logits.compare(compare_args)
            self.assertEqual(result["matched_steps"], 12)
            self.assertEqual(result["steps_per_prompt"], [3, 3, 3, 3])
            self.assertEqual(result["distinct_prompt_count"], 4)
            self.assertEqual(independent.offline_manifest_comparison(independent_args)[
                "matched_greedy_steps"], 12)
            # Identical vectors in separate, independently exported captures are valid.
            with (root / "llama.cpp/prompt_1_step_0.f32").open("r+b") as f:
                f.seek(100)
                f.write(b"XXXX")
            self._assert_both_logits_gates_reject(compare_args, independent_args)

    def test_logits_manifest_rejects_identical_exporters_in_both_gates(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifests, compare_args, independent_args = self._make_logits_capture(root)
            hermes = json.loads(manifests["hermes-27"].read_text())
            llama = json.loads(manifests["llama.cpp"].read_text())
            Path(llama["exporter_binary"]).write_bytes(Path(hermes["exporter_binary"]).read_bytes())
            llama["exporter_binary_sha256"] = hashlib.sha256(
                Path(llama["exporter_binary"]).read_bytes()).hexdigest()
            manifests["llama.cpp"].write_text(json.dumps(llama))
            self._assert_both_logits_gates_reject(compare_args, independent_args)

    def test_logits_manifest_rejects_tampered_argmax_ids_in_both_gates(self):
        with tempfile.TemporaryDirectory() as d:
            manifests, compare_args, independent_args = self._make_logits_capture(Path(d))
            for path in manifests.values():
                manifest = json.loads(path.read_text())
                for entry in manifest["entries"]:
                    entry["generated_token_ids"] = [43] * 3
                path.write_text(json.dumps(manifest))
            self._assert_both_logits_gates_reject(compare_args, independent_args)

    def test_logits_manifest_rejects_shared_trace_directory_in_both_gates(self):
        with tempfile.TemporaryDirectory() as d:
            manifests, compare_args, independent_args = self._make_logits_capture(Path(d))
            hermes = json.loads(manifests["hermes-27"].read_text())
            llama = json.loads(manifests["llama.cpp"].read_text())
            llama["dump_dir"] = hermes["dump_dir"]
            manifests["llama.cpp"].write_text(json.dumps(llama))
            self._assert_both_logits_gates_reject(compare_args, independent_args)

    def test_logits_manifest_rejects_malformed_provenance_in_both_gates(self):
        with tempfile.TemporaryDirectory() as d:
            manifests, compare_args, independent_args = self._make_logits_capture(Path(d))
            manifest = json.loads(manifests["hermes-27"].read_text())
            manifest["entries"][0]["prompt_index"] = True
            manifests["hermes-27"].write_text(json.dumps(manifest))
            self._assert_both_logits_gates_reject(compare_args, independent_args)

    def test_logits_manifest_rejects_unlisted_trace_in_both_gates(self):
        with tempfile.TemporaryDirectory() as d:
            manifests, compare_args, independent_args = self._make_logits_capture(Path(d))
            extra = Path(json.loads(manifests["hermes-27"].read_text())["dump_dir"])
            (extra / "prompt_4_step_0.f32").write_bytes(
                (array("f", [0.0]) * logits.VOCAB).tobytes())
            self._assert_both_logits_gates_reject(compare_args, independent_args)


class TestReleasePrefillContinuation(unittest.TestCase):
    def _files(self, root):
        engine, gguf, state_test = (root / name for name in
                                    ("hermes_generate", "model.gguf", "state-test"))
        engine.write_bytes(b"mock engine")
        gguf.write_bytes(b"mock gguf")
        state_test.write_bytes(b"mock state test")
        return engine, gguf, state_test

    def _cli_result(self):
        stderr = "".join(
            f"VERIFY prompt={i} full_prefill max_abs=0 mean_abs=0 argmax=42/42 PASS\n"
            for i in range(len(prefill.PROMPTS)))
        stdout = "".join(json.dumps({"prompt_index": i, "prompt_ids": list(prompt),
                                      "generated_token_ids": [42]}) + "\n"
                          for i, prompt in enumerate(prefill.PROMPTS))
        return SimpleNamespace(returncode=0, stdout=stdout, stderr=stderr)

    def _run_main(self, root, *, exclusive=True, state_test=True, fake_run):
        engine, gguf, state_binary = self._files(root)
        out = root / "prefill.json"
        argv = ["verify_release_prefill.py", "--gguf", str(gguf), "--engine", str(engine),
                "--timeout", "17", "--out", str(out)]
        if state_test:
            argv += ["--state-test", str(state_binary)]
        if exclusive:
            argv.append("--gpu-exclusive")
        with patch("sys.argv", argv), patch.object(prefill.subprocess, "run", side_effect=fake_run):
            code = prefill.main()
        return code, json.loads(out.read_text(encoding="utf-8")), engine, gguf, state_binary

    def test_no_gpu_authorization_skips_both_without_spawning(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(prefill.subprocess, "run") as run:
                code, report, *_ = self._run_main(Path(d), exclusive=False,
                                                    fake_run=run)
            self.assertEqual(code, 2)
            self.assertEqual([check["status"] for check in report["checks"]],
                             ["NOT_RUN", "NOT_RUN"])
            self.assertEqual([check["name"] for check in report["checks"]], [
                "prefill-vs-decode-four-prompts", "seeded-prefill-state-and-continuation"])
            run.assert_not_called()

    def test_state_test_runs_raw_for_each_required_length(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []
            cli = self._cli_result()

            def fake_run(argv, **kwargs):
                calls.append((list(argv), kwargs))
                if argv[0].endswith("hermes_generate"):
                    return cli
                length = argv[1]
                return SimpleNamespace(returncode=0,
                    stdout=f"PREFILL_INTEGRATION T={length} BF16=0 PASS \n", stderr="")

            with patch.dict(os.environ, {"HERMES_PP2_PREFILL_BF16": "1"}):
                code, report, engine, gguf, state_binary = self._run_main(
                    Path(d), fake_run=fake_run)
                self.assertEqual(os.environ["HERMES_PP2_PREFILL_BF16"], "1")

            self.assertEqual(code, 0)
            prompt_check, state_check = report["checks"]
            self.assertEqual(prompt_check["name"], "prefill-vs-decode-four-prompts")
            self.assertEqual(len(prompt_check["detail"]["verified_cases"]), 4)
            self.assertEqual(state_check["name"], "seeded-prefill-state-and-continuation")
            self.assertEqual(state_check["status"], "PASS")
            self.assertEqual(state_check["detail"]["covered_lengths"], [2, 11, 64])
            self.assertEqual(state_check["detail"]["executable"]["path"],
                             str(state_binary.resolve()))
            self.assertRegex(state_check["detail"]["executable"]["sha256"], r"^[0-9a-f]{64}$")
            state_calls = [(argv, kwargs) for argv, kwargs in calls if argv[0] == str(state_binary)]
            self.assertEqual([argv for argv, _ in state_calls], [
                [str(state_binary), str(length), str(gguf)] for length in (2, 11, 64)])
            self.assertTrue(all(kwargs["timeout"] == 17 for _, kwargs in state_calls))
            self.assertTrue(all("HERMES_PP2_PREFILL_BF16" not in kwargs["env"]
                                for _, kwargs in state_calls))
            self.assertEqual([argv for argv, _ in calls if argv[0] == str(engine)], [
                [str(engine), "--model", str(gguf), "--verify-prefill", "--max-new-tokens", "1",
                 *sum((["--prompt-ids", ",".join(map(str, prompt))]
                       for prompt in prefill.PROMPTS), [])]])

    def test_missing_state_binary_blocks_release_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            cli = self._cli_result()
            calls = []

            def fake_run(argv, **kwargs):
                calls.append(list(argv))
                return cli

            code, report, *_ = self._run_main(Path(d), state_test=False, fake_run=fake_run)
            self.assertEqual(code, 2)
            self.assertEqual(report["checks"][0]["status"], "PASS")
            self.assertEqual(report["checks"][1]["name"],
                             "seeded-prefill-state-and-continuation")
            self.assertEqual(report["checks"][1]["status"], "BLOCKED")
            self.assertEqual(len(calls), 1)

    def test_state_test_timeout_is_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            cli = self._cli_result()

            def fake_run(argv, **kwargs):
                if argv[0].endswith("hermes_generate"):
                    return cli
                raise prefill.subprocess.TimeoutExpired(argv, kwargs["timeout"])

            code, report, *_ = self._run_main(Path(d), fake_run=fake_run)
            self.assertEqual(code, 2)
            self.assertEqual(report["checks"][1]["status"], "BLOCKED")

    def test_failed_missing_wrong_or_duplicate_state_marker_fails(self):
        responses = (
            (1, "PREFILL_INTEGRATION T=2 BF16=0 FAIL parity mismatch\n"),
            (0, ""),
            (0, "PREFILL_INTEGRATION T=11 BF16=0 PASS\n"),
            (0, "PREFILL_INTEGRATION T=2 BF16=0 PASS\n"
                "PREFILL_INTEGRATION T=2 BF16=0 PASS\n"),
        )
        for returncode, stdout in responses:
            with self.subTest(returncode=returncode, stdout=stdout), \
                    tempfile.TemporaryDirectory() as d:
                cli = self._cli_result()
                def fake_run(argv, **kwargs):
                    if argv[0].endswith("hermes_generate"):
                        return cli
                    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")
                code, report, *_ = self._run_main(Path(d), fake_run=fake_run)
                self.assertEqual(code, 1)
                self.assertEqual(report["checks"][1]["status"], "FAIL")


class TestReleaseOnlineArguments(unittest.TestCase):
    def test_live_gate_rejects_weak_counts_before_constructing_online_gate(self):
        invalid = (("--repeats", "1", "--skip-memory"),
                   ("--repeats", "2", "--memory-cycles", "1"),
                   ("--repeats", "2", "--memory-tolerance-mib", "129"))
        for options in invalid:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as d:
                argv = ["verify_release_online.py", "--gpu-exclusive", "--out",
                        str(Path(d) / "online.json"), *options]
                with patch("sys.argv", argv), \
                        patch.object(release_online, "OnlineGate") as gate, \
                        patch("sys.stderr", StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        release_online.main()
                self.assertEqual(raised.exception.code, 2)
                gate.assert_not_called()

    def test_queue_only_and_skipped_memory_remain_diagnostic_modes(self):
        class QueueGate:
            def __init__(self, args):
                pass

            def backpressure(self):
                return {"statuses": [200, 429], "retry_after_verified": True}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "queue.json"
            argv = ["verify_release_online.py", "--gpu-exclusive", "--backpressure-only",
                    "--repeats", "1", "--memory-cycles", "1",
                    "--memory-tolerance-mib", "129", "--out", str(out)]
            with patch("sys.argv", argv), patch.object(release_online, "OnlineGate", QueueGate), \
                    patch("sys.stdout", StringIO()):
                self.assertEqual(release_online.main(), 0)
            queue = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual([check["name"] for check in queue["checks"]],
                             ["queue-backpressure"])

        class SkipMemoryGate:
            def __init__(self, args):
                pass

            def health(self): return {}
            def errors(self): return {}
            def auth(self): return {}
            def unicode(self): return {}
            def cancellation(self): return {}
            def concurrency(self, n, repeats):
                return {"N": n, "repeats": repeats, "requests": n * repeats,
                        "p50_latency_seconds": 0.1, "p95_latency_seconds": 0.2,
                        "deterministic_text_isolation": True}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "skip-memory.json"
            argv = ["verify_release_online.py", "--gpu-exclusive", "--skip-memory",
                    "--repeats", "2", "--memory-cycles", "1", "--out", str(out)]
            with patch("sys.argv", argv), patch.object(release_online, "OnlineGate", SkipMemoryGate), \
                    patch("sys.stdout", StringIO()):
                self.assertEqual(release_online.main(), 2)
            checks = json.loads(out.read_text(encoding="utf-8"))["checks"]
            by_name = {check["name"]: check for check in checks}
            self.assertEqual(by_name["steady-vram"]["status"], "NOT_RUN")
            self.assertEqual(by_name["concurrency-N8"]["detail"]["repeats"], 2)


class TestReleaseSummaryPrefillRequirements(unittest.TestCase):
    @staticmethod
    def _online_detail(name):
        if name.startswith("concurrency-N"):
            n = int(name.rsplit("N", 1)[1])
            return {"N": n, "repeats": 2, "requests": n * 2,
                    "p50_latency_seconds": 0.1, "p95_latency_seconds": 0.2,
                    "deterministic_text_isolation": True}
        if name != "steady-vram":
            return {}
        return {"warm_baseline_metrics_mib": [15232, 15232],
                "warm_baseline_smi_mib": [15232, 15232],
                "checkpoints": [
                    {"cycle": cycle, "metrics_mib": [15360, 15360],
                     "smi_mib": [15360, 15360]} for cycle in (1, 2)],
                "growth_tolerance_mib": 128,
                "note": "idle/steady-state after each cycle"}

    def _write_summary_inputs(self, root, *, include_state, online_details=None):
        gguf = root / "model.gguf"
        gguf.write_bytes(b"mock gguf")
        digest = hashlib.sha256(gguf.read_bytes()).hexdigest()
        report_paths = {}
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for gate, expected in release_summary.EXPECTED.items():
            checks = [{"name": name, "status": "PASS", "mandatory": True,
                       "detail": ({"model_sha256": digest} if gate == "llama_tokens" else
                                  (online_details or {}).get(name, self._online_detail(name))
                                  if gate == "online" else {})}
                      for name in expected["checks"]
                      if include_state or name != "seeded-prefill-state-and-continuation"]
            path = root / f"{gate}.json"
            path.write_text(json.dumps({"schema": "h27.reliability.v1",
                "label": expected["label"], "created_utc": now,
                "status": "PASS_SCOPED_GATES_ONLY", "exit_code": 0,
                "metadata": ({"gpu_exclusive_approved": True,
                              "concurrency": [1, 2, 4, 8], "repeats": 2}
                             if gate == "online" else {}),
                "checks": checks}),
                encoding="utf-8")
            report_paths[gate] = path
        fp32 = root / "llama-fp32.json"
        fp32.write_text(json.dumps({"schema": "h27.independent-fp32-gate.v1",
            "passed": True, "reference": "llama.cpp", "candidate": "hermes-27",
            "created_unix": time.time(), "sha256_gguf": digest, "matched_steps": 12,
            "max_abs_gate": .2, "max_rmse_gate": .02, "steps_per_prompt": [3, 3, 3, 3],
            "distinct_prompt_count": 4}), encoding="utf-8")
        return gguf, report_paths, fp32

    def _run(self, root, *, include_state, online_details=None, online_seal=None):
        gguf, reports, fp32 = self._write_summary_inputs(
            root, include_state=include_state, online_details=online_details)
        if online_seal:
            online = json.loads(reports["online"].read_text(encoding="utf-8"))
            if "exit_code" in online_seal:
                online["exit_code"] = online_seal["exit_code"]
            if "metadata" in online_seal:
                online["metadata"] = online_seal["metadata"]
            if "mandatory" in online_seal:
                for check in online["checks"]:
                    check["mandatory"] = online_seal["mandatory"]
            reports["online"].write_text(json.dumps(online), encoding="utf-8")
        out = root / "summary.json"
        argv = ["verify_release_summary.py", "--gguf", str(gguf)]
        for gate in release_summary.EXPECTED:
            argv += ["--" + gate.replace("_", "-"), str(reports[gate])]
        argv += ["--llama-fp32", str(fp32), "--out", str(out)]
        with patch("sys.argv", argv), patch("sys.stdout", StringIO()):
            code = release_summary.main()
        return code, json.loads(out.read_text(encoding="utf-8"))

    def test_summary_blocks_legacy_seed_only_and_passes_full_prefill_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            code, summary = self._run(root, include_state=False)
            self.assertEqual(code, 2)
            self.assertEqual(summary["status"], "NO_GO_EVIDENCE_INCOMPLETE")
            prefill_criterion = next(item for item in summary["criteria"]
                                     if item["gate"] == "prefill")
            self.assertEqual(prefill_criterion["status"], "BLOCKED")
            self.assertIn("seeded-prefill-state-and-continuation",
                          prefill_criterion["detail"])

        with tempfile.TemporaryDirectory() as d:
            code, summary = self._run(Path(d), include_state=True)
            self.assertEqual(code, 0)
            self.assertEqual(summary["status"], "GO_FOR_CONTROLLED_CANARY_ONLY")
            prefill_criterion = next(item for item in summary["criteria"]
                                     if item["gate"] == "prefill")
            self.assertEqual(prefill_criterion["status"], "PASS")

    def test_summary_reproduces_and_blocks_legacy_online_false_go(self):
        legacy = {name: {} for name in release_summary.EXPECTED["online"]["checks"]}
        with tempfile.TemporaryDirectory() as d:
            code, summary = self._run(Path(d), include_state=True,
                                      online_details=legacy)
        self.assertEqual(code, 2)
        self.assertEqual(summary["status"], "NO_GO_EVIDENCE_INCOMPLETE")
        online = next(item for item in summary["criteria"] if item["gate"] == "online")
        self.assertEqual(online["status"], "BLOCKED")

    def test_summary_blocks_weak_repetition_and_cycle_evidence(self):
        cases = (
            ({"concurrency-N1": {**self._online_detail("concurrency-N1"),
                                  "repeats": 1}}, "BLOCKED"),
            ({"concurrency-N1": {**self._online_detail("concurrency-N1"),
                                  "requests": 1}}, "BLOCKED"),
            ({"steady-vram": {**self._online_detail("steady-vram"),
                               "checkpoints": [self._online_detail("steady-vram")[
                                   "checkpoints"][0]]}}, "BLOCKED"),
        )
        for details, expected_state in cases:
            with self.subTest(details=details), tempfile.TemporaryDirectory() as d:
                code, summary = self._run(Path(d), include_state=True,
                                          online_details=details)
                online = next(item for item in summary["criteria"]
                              if item["gate"] == "online")
                self.assertEqual((code, online["status"]), (2, expected_state))
                self.assertNotEqual(summary["status"], "GO_FOR_CONTROLLED_CANARY_ONLY")

    def test_summary_fails_noncontiguous_memory_cycles(self):
        detail = self._online_detail("steady-vram")
        detail["checkpoints"][1]["cycle"] = 3
        with tempfile.TemporaryDirectory() as d:
            code, summary = self._run(Path(d), include_state=True,
                                      online_details={"steady-vram": detail})
        online = next(item for item in summary["criteria"] if item["gate"] == "online")
        self.assertEqual((code, online["status"]), (1, "FAIL"))

    def test_summary_fails_oversized_or_malformed_vram_evidence(self):
        base = self._online_detail("steady-vram")
        cases = []
        for source in ("metrics_mib", "smi_mib"):
            for sample, index, bad in (("warm_baseline", 0, 15361),
                                       ("checkpoint", 1, 15361),
                                       ("warm_baseline", 0, math.nan),
                                       ("checkpoint", 1, math.inf),
                                       ("checkpoint", 0, -1),
                                       ("checkpoint", 0, True),
                                       ("checkpoint", 0, "15360")):
                detail = json.loads(json.dumps(base, allow_nan=True))
                if sample == "warm_baseline":
                    detail[f"warm_baseline_{'metrics' if source == 'metrics_mib' else 'smi'}_mib"][index] = bad
                else:
                    detail["checkpoints"][0][source][index] = bad
                cases.append((detail, source, sample, bad))
        for detail, source, sample, bad in cases:
            with self.subTest(source=source, sample=sample, bad=bad), \
                    tempfile.TemporaryDirectory() as d:
                code, summary = self._run(Path(d), include_state=True,
                                          online_details={"steady-vram": detail})
                online = next(item for item in summary["criteria"]
                              if item["gate"] == "online")
                self.assertEqual((code, online["status"]), (1, "FAIL"))
                self.assertEqual(summary["status"], "NO_GO")

    def test_summary_fails_growth_and_relaxed_tolerance(self):
        base = self._online_detail("steady-vram")
        cases = []
        for source in ("metrics_mib", "smi_mib"):
            detail = json.loads(json.dumps(base))
            detail[f"warm_baseline_{'metrics' if source == 'metrics_mib' else 'smi'}_mib"][0] = 15000
            detail["checkpoints"][0][source][0] = 15129
            cases.append(detail)
        relaxed = json.loads(json.dumps(base))
        relaxed["growth_tolerance_mib"] = 129
        cases.append(relaxed)
        for detail in cases:
            with self.subTest(detail=detail), tempfile.TemporaryDirectory() as d:
                code, summary = self._run(Path(d), include_state=True,
                                          online_details={"steady-vram": detail})
                online = next(item for item in summary["criteria"]
                              if item["gate"] == "online")
                self.assertEqual((code, online["status"]), (1, "FAIL"))

    def test_summary_fails_malformed_or_nondeterministic_concurrency_details(self):
        valid = self._online_detail("concurrency-N1")
        cases = (
            {**valid, "N": True},
            {**valid, "repeats": 2.0},
            {**valid, "p50_latency_seconds": math.nan},
            {**valid, "p95_latency_seconds": math.inf},
            {**valid, "p50_latency_seconds": "0.1"},
            {**valid, "deterministic_text_isolation": False},
        )
        for detail in cases:
            with self.subTest(detail=detail), tempfile.TemporaryDirectory() as d:
                code, summary = self._run(Path(d), include_state=True,
                                          online_details={"concurrency-N1": detail})
                online = next(item for item in summary["criteria"]
                              if item["gate"] == "online")
                self.assertEqual((code, online["status"]), (1, "FAIL"))

    def test_summary_rejects_insufficient_formal_online_seals(self):
        for seal in ({"exit_code": False}, {"mandatory": False},
                     {"metadata": {}},
                     {"metadata": {"gpu_exclusive_approved": False,
                                   "concurrency": [1, 2, 4, 8], "repeats": 2}},
                     {"metadata": {"gpu_exclusive_approved": True,
                                   "concurrency": [1, 2, 4, 8], "repeats": 3}}):
            with self.subTest(seal=seal), tempfile.TemporaryDirectory() as d:
                code, summary = self._run(Path(d), include_state=True, online_seal=seal)
                online = next(item for item in summary["criteria"]
                              if item["gate"] == "online")
                self.assertNotEqual((code, online["status"]), (0, "PASS"))
                self.assertNotEqual(summary["status"], "GO_FOR_CONTROLLED_CANARY_ONLY")


class TestFullFP32ReleaseSummary(unittest.TestCase):
    def check_report(self, report):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fp32.json"
            path.write_text(json.dumps(report, allow_nan=True), encoding="utf-8")
            return release_summary.full_fp32(path, "g" * 64, 3600)

    def valid_report(self):
        return {"schema": "h27.independent-fp32-gate.v1", "passed": True,
                "reference": "llama.cpp", "candidate": "hermes-27",
                "created_unix": time.time(), "sha256_gguf": "g" * 64,
                "matched_steps": 12, "max_abs_gate": .2, "max_rmse_gate": .02,
                "steps_per_prompt": [3, 3, 3, 3], "distinct_prompt_count": 4}

    def test_four_prompts_three_steps_pass(self):
        state, _ = self.check_report(self.valid_report())
        self.assertEqual(state, "PASS")

    def test_one_prompt_twelve_steps_blocked(self):
        report = self.valid_report()
        report.update(steps_per_prompt=[12], distinct_prompt_count=1)
        state, _ = self.check_report(report)
        self.assertEqual(state, "BLOCKED")

    def test_each_prompt_needs_three_steps(self):
        report = self.valid_report()
        report.update(steps_per_prompt=[2, 2, 4, 4])
        state, _ = self.check_report(report)
        self.assertEqual(state, "BLOCKED")

    def test_duplicate_prompt_inputs_blocked(self):
        report = self.valid_report()
        report["distinct_prompt_count"] = 3
        state, _ = self.check_report(report)
        self.assertEqual(state, "BLOCKED")

    def test_legacy_success_without_prompt_coverage_blocked(self):
        report = self.valid_report()
        report.pop("steps_per_prompt")
        report.pop("distinct_prompt_count")
        state, _ = self.check_report(report)
        self.assertEqual(state, "BLOCKED")

    def test_partial_prompt_coverage_fails(self):
        report = self.valid_report()
        report.pop("distinct_prompt_count")
        self.assertEqual(self.check_report(report)[0], "FAIL")

    def test_malformed_coverage_fails(self):
        for changes in ({"steps_per_prompt": [3, 3, 3, 3.5]},
                        {"steps_per_prompt": [3, 3, 3, True]},
                        {"steps_per_prompt": [3, 3, 3]},
                        {"distinct_prompt_count": True},
                        {"distinct_prompt_count": 5}):
            with self.subTest(changes=changes):
                report = self.valid_report()
                report.update(changes)
                state, _ = self.check_report(report)
                self.assertEqual(state, "FAIL")

    def test_fractional_matched_steps_fails(self):
        report = self.valid_report()
        report["matched_steps"] = 12.5
        state, _ = self.check_report(report)
        self.assertEqual(state, "FAIL")

    def test_boolean_or_nonpositive_matched_steps_fail(self):
        for count in (True, 0, -1):
            with self.subTest(count=count):
                report = self.valid_report()
                report["matched_steps"] = count
                self.assertEqual(self.check_report(report)[0], "FAIL")

    def test_nonfinite_timestamp_and_thresholds_fail(self):
        for field in ("created_unix", "max_abs_gate", "max_rmse_gate"):
            with self.subTest(field=field):
                report = self.valid_report()
                report[field] = math.nan
                state, _ = self.check_report(report)
                self.assertEqual(state, "FAIL")

    def test_extreme_integer_timestamp_and_threshold_are_classified(self):
        report = self.valid_report()
        report["created_unix"] = 10 ** 400
        self.assertEqual(self.check_report(report)[0], "BLOCKED")
        report = self.valid_report()
        report["max_abs_gate"] = 10 ** 400
        self.assertEqual(self.check_report(report)[0], "FAIL")

    def test_boolean_timestamp_and_thresholds_fail(self):
        for field in ("created_unix", "max_abs_gate", "max_rmse_gate"):
            with self.subTest(field=field):
                report = self.valid_report()
                report[field] = True
                state, _ = self.check_report(report)
                self.assertEqual(state, "FAIL")

    def test_negative_or_relaxed_thresholds_fail(self):
        for field, value in (("max_abs_gate", -.001), ("max_abs_gate", .2001),
                             ("max_rmse_gate", -.001), ("max_rmse_gate", .0201)):
            with self.subTest(field=field, value=value):
                report = self.valid_report()
                report[field] = value
                self.assertEqual(self.check_report(report)[0], "FAIL")

    def test_non_object_and_failed_status_are_handled(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fp32.json"
            path.write_text("[]", encoding="utf-8")
            self.assertEqual(release_summary.full_fp32(path, "g" * 64, 3600)[0], "FAIL")
        report = self.valid_report()
        report.update(passed=False, status="BLOCKED")
        self.assertEqual(self.check_report(report)[0], "BLOCKED")
        report["status"] = "FAIL"
        self.assertEqual(self.check_report(report)[0], "FAIL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
