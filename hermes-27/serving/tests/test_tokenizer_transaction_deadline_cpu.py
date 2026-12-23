#!/usr/bin/env python3
"""Independent source-mutant gate and opt-in Linux CPU/mock runtime witness.

Default invocation is Windows-compatible and does not start processes, make
network requests or require a CUDA build. The optional --server argument is
for prime's separately authorized Linux loopback CPU-only build.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request


# The existing isolated CPU gate copies server.cpp to its scratch root,
# whereas the published repository retains serving/server.cpp.
SOURCE_CANDIDATES = (
    Path(__file__).resolve().parents[1] / "server.cpp",
    Path(__file__).resolve().parents[2] / "server.cpp",
)
SOURCE = next((path for path in SOURCE_CANDIDATES if path.is_file()),
              SOURCE_CANDIDATES[0])
LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
CPU_TIMEOUT_MS = "250"
CHILD_STUB = '''#!/usr/bin/env python3
import json
import os
import sys
import time

mode = os.environ["HERMES_TEST_TOKENIZER_MODE"]
if mode == "startup-stall":
    while True:
        time.sleep(3600)
print(json.dumps({"ready": True, "incremental": mode in ("sse-unicode", "sse-finalize-error")}), flush=True)
with open(os.environ["HERMES_TEST_TOKENIZER_CHILD_LOG"], "a", encoding="utf-8") as log:
    log.write("ready\\n")
if mode == "blocked-write":
    while True:
        time.sleep(3600)
if mode == "slow-response":
    for line in sys.stdin:
        sys.stdout.write('{"ids":')
        sys.stdout.flush()
        while True:
            time.sleep(3600)
if mode == "malformed-success":
    for line in sys.stdin:
        print('{"ids":"invalid-array-type"}', flush=True)
if mode == "template-error":
    for line in sys.stdin:
        print('{"error":"invalid template arguments"}', flush=True)
if mode in ("sse-unicode", "sse-finalize-error"):
    streams = {}
    for line in sys.stdin:
        req = json.loads(line)
        op = req.get("op")
        with open(os.environ["HERMES_TEST_TOKENIZER_CHILD_LOG"], "a", encoding="utf-8") as log:
            log.write("op:" + str(op) + ";")
        if op == "encode":
            out = {"ids": [100]}
        elif op == "decode":
            out = {"text": "🍎" * len(req["ids"])}
        elif op == "stream_start":
            streams[req["id"]] = 0
            out = {"started": True}
        elif op == "stream_push":
            streams[req["id"]] += 1
            out = {"delta": "🍎"}
        elif op == "stream_finish":
            if mode == "sse-finalize-error":
                out = {"error": "injected tokenizer finalization failure"}
            else:
                streams.pop(req["id"])
                out = {"tail": ""}
        elif op == "stream_abort":
            streams.pop(req["id"], None)
            out = {"aborted": True}
        else:
            out = {"error": "invalid fake op"}
        print(json.dumps(out, ensure_ascii=False), flush=True)
    sys.exit(0)
raise RuntimeError("unknown test mode")
'''


def section(source: str, start: str, end: str) -> str:
    left = source.find(start)
    if left < 0:
        return ""
    right = source.find(end, left + len(start))
    return source[left:right] if right >= 0 else ""


def transaction_contract(source: str) -> bool:
    """Source-anchored, deliberately narrow invariants; not a CUDA proof."""
    bridge = section(source, "class TokenizerBridge {", "struct Metrics {")
    call = section(bridge, "json call(const json& request)", "Config cfg_;")
    launch = section(bridge, "void launch_child(Deadline deadline)", "static int transaction_deadline_ms()")
    writer = section(bridge, "static bool write_all(", "std::string read_line(")
    reader = section(bridge, "std::string read_line(Deadline deadline)", "json call(")
    stopper = section(bridge, "bool stop_child(Deadline deadline)", "void launch_child(")
    timeout = section(bridge, "static int transaction_deadline_ms()", "static bool write_all(")
    final_shutdown_guard = (
        'if (g_shutdown.load(std::memory_order_relaxed))\n'
        '      throw TokenizerShutdownFailure("tokenizer shutting down");\n'
        '    if (Clock::now() >= deadline)\n'
        '      throw TokenizerTransportFailure("tokenizer operation deadline exceeded");'
    )
    checks = (
        "std::atomic<bool> g_shutdown{false};" in source,
        "static_assert(std::atomic<bool>::is_always_lock_free);" in source,
        "std::timed_mutex mutex_;" in bridge,
        "std::unique_lock<std::timed_mutex> lock(mutex_, std::defer_lock)" in call,
        call.find("const Deadline deadline") < call.find("std::unique_lock<std::timed_mutex>")
            < call.find('const std::string line = request.dump() + "\\n";'),
        "lock.try_lock_for(std::min(std::chrono::milliseconds(50), remaining))" in call,
        "const Deadline deadline = Clock::now() +" in call,
        call.count("const Deadline deadline") == 1,
        "Clock::now() >= deadline" in call,
        "g_shutdown.load(std::memory_order_relaxed)" in call,
        "Deadline attempt_deadline = retry" in call,
        'const bool retry = op == "encode" || op == "decode";' in call,
        "attempt_deadline = deadline;" in call,
        "write_all(input_, line.data(), line.size(), attempt_deadline)" in call,
        "json::parse(read_line(attempt_deadline))" in call,
        'throw std::runtime_error("tokenizer bridge malformed IDs response")' in call,
        'throw std::runtime_error("tokenizer bridge malformed operation response")' in call,
        'if (reply.contains("error"))' in call,
        final_shutdown_guard in call,
        'dynamic_cast<const TokenizerShutdownFailure*>(&e) != nullptr' in call,
        "stop_child(deadline)" in call,
        "launch_child(deadline)" in call,
        "void launch_child(Deadline deadline)" in bridge,
        "json ready = json::parse(read_line(deadline))" in launch,
        "if (pid_ > 0 && !stop_child(deadline))" in launch,
        "bool stop_child(Deadline deadline)" in bridge,
        "waitpid(child, &status, WNOHANG)" in stopper,
        "waitpid(child, &status, 0)" not in stopper,
        "(void)kill(child, SIGKILL)" in stopper,
        "std::min(deadline, Clock::now() +" in stopper,
        "static bool write_all(int fd, const char* data, std::size_t size," in writer,
        "Deadline deadline)" in writer,
        "std::chrono::milliseconds(transaction_deadline_ms())" not in writer,
        "O_NONBLOCK" in launch,
        "poll(&watch, 1, static_cast<int>(std::min<std::int64_t>(remaining, 50)))" in writer,
        "g_shutdown.load(std::memory_order_relaxed)" in writer,
        "errno == EINTR || errno == EAGAIN" in writer,
        "std::string read_line(Deadline deadline)" in bridge,
        "std::chrono::seconds(15)" not in reader,
        "poll(&watch, 1, static_cast<int>(std::min<std::int64_t>(remaining, 50)))" in reader,
        "g_shutdown.load(std::memory_order_relaxed)" in reader,
        "if (ready == 0) continue;" in reader,
        "#ifdef HERMES_ADMISSION_CPU_ONLY" in timeout,
        "#endif" in timeout,
        'std::getenv("HERMES_TEST_TOKENIZER_WRITE_TIMEOUT_MS")' in timeout,
        "return 15000;" in timeout.split("#endif")[-1],
        "std::signal(SIGPIPE, SIG_IGN)" in source,
        "catch (const TokenizerTransportFailure&)" in source,
        'set_error(res, 503, "tokenizer bridge unavailable; retry later"' in source,
    )
    return all(checks)


def shutdown_sse_contract(source: str) -> bool:
    """Narrow shutdown-only cancellation, not general tokenizer fault masking."""
    complete = section(source, "void complete_impl(", "bool admit(")
    legacy = section(source, "bool legacy_token(", "bool seed_legacy_prompt(")
    continuous = section(source, "void continuous_event(", "void run_continuous(")
    cancel = section(source, "bool cancel_stream_for_shutdown(",
                     "// The scheduler invokes")
    bridge = section(source, "json call(const json& request)", "Config cfg_;")
    return all((
        "class TokenizerShutdownFailure : public TokenizerTransportFailure" in source,
        "dynamic_cast<const TokenizerShutdownFailure*>(&e) != nullptr" in bridge,
        'throw TokenizerShutdownFailure("tokenizer shutting down")' in bridge,
        "if (!job->stream || !g_shutdown.load(std::memory_order_relaxed)) return false;" in cancel,
        "job->cancel.compare_exchange_strong(expected, true)" in cancel,
        "if (status != 200 || !was_admitted || !job->stream ||" in complete,
        "std::lock_guard<std::mutex> lock(job->mutex);\n      was_admitted = job->admitted;" in complete,
        "!g_shutdown.load(std::memory_order_relaxed)) return false;" in complete,
        "bool was_cancelled = job->cancel.load();" in complete,
        "if (!was_cancelled) {\n        bool expected = false;" in complete,
        "job->cancel.compare_exchange_strong(expected, true)" in complete,
        "was_cancelled = true;" in complete,
        "error.clear();\n      return true;" in complete,
        "if (was_incremental) {\n      if (!shutdown_sse_cancel()) {" in complete,
        "if (status == 200 && !shutdown_sse_cancel()) {" in complete,
        complete.find("if (!shutdown_sse_cancel())") < complete.find("tokenizer_.stream_finish(job->id)"),
        complete.find("if (status == 200 && !shutdown_sse_cancel())") < complete.find("tokenizer_.decode(job->output)"),
        complete.count("catch (const TokenizerShutdownFailure& e)") == 2,
        complete.count("catch (const std::exception& e)") >= 2,
        complete.count("if (!shutdown_sse_cancel()) {") >= 3,
        'const char* reason = was_cancelled ? "cancelled"' in complete,
        'terminal_sse += "data: [DONE]\\n\\n";' in complete,
        "job->stream_chunks.push_back(std::move(terminal_sse))" in complete,
        "if (cancel_stream_for_shutdown(job)) complete(job, 200, {}, \"cancelled\")" in legacy,
        "if (cancel_stream_for_shutdown(job)) {\n      complete(job, 200, {}, \"cancelled\");" in legacy,
        legacy.find("job->output.push_back(token)") <
            legacy.find("if (cancel_stream_for_shutdown(job))") <
            legacy.find("if (job->stream_started)"),
        legacy.count("catch (const TokenizerShutdownFailure& e)") == 2,
        'catch (const TokenizerShutdownFailure& e) {' in continuous,
        'if (!cancel_stream_for_shutdown(job))' in continuous,
        'continuous_->cancel(job->id)' in continuous,
        continuous.find("job->output.push_back(event.token_id)") <
            continuous.find("if (cancel_stream_for_shutdown(job))") <
            continuous.find("tokenizer_.stream_push(job->id, event.token_id)"),
    ))


def mutate_section(source: str, start: str, end: str, old: str, new: str) -> str:
    left = source.index(start)
    right = source.index(end, left + len(start))
    fragment = source[left:right]
    if old not in fragment:
        raise AssertionError(f"mutation anchor missing: {start}: {old}")
    return source[:left] + fragment.replace(old, new, 1) + source[right:]


class TransactionSourceMutants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = SOURCE.read_text(encoding="utf-8")

    def test_actual_production_source_contract(self) -> None:
        self.assertTrue(transaction_contract(self.source),
                        "whole-transaction deadline, shutdown or cleanup invariant missing")

    def test_negative_source_mutants_all_detected(self) -> None:
        mutants = {
            "blocking shared mutex": ("std::timed_mutex mutex_;", "std::mutex mutex_;"),
            "no mutex timeout": ("lock.try_lock_for(std::min(std::chrono::milliseconds(50), remaining))",
                                 "lock.lock()"),
            "writer resets its timer": ("write_all(input_, line.data(), line.size(), attempt_deadline)",
                                        "write_all(input_, line.data(), line.size())"),
            "reader resets its timer": ("json::parse(read_line(attempt_deadline))",
                                        "json::parse(read_line())"),
            "restart resets total budget": ("launch_child(deadline); }",
                                            "launch_child(Clock::now() + std::chrono::seconds(15)); }"),
            "reaper blocks indefinitely": ("waitpid(child, &status, WNOHANG)",
                                           "waitpid(child, &status, 0)"),
            "child no longer nonblocking": ("flags | O_NONBLOCK", "flags"),
            "no SIGPIPE protection": ("std::signal(SIGPIPE, SIG_IGN);",
                                     "// intentionally deleted SIGPIPE ignore"),
            "retry stateful operations": ('op == "encode" || op == "decode"',
                                          'op == "encode" || op == "decode" || op == "stream_push"'),
            "writer ignores shutdown": (
                "while (size) {\n      if (g_shutdown.load(std::memory_order_relaxed)) return false;",
                "while (size) {"),
            "reader ignores shutdown": (
                "for (;;) {\n      if (g_shutdown.load(std::memory_order_relaxed))",
                "for (;;) {\n      if (false)"),
            "success accepted after shutdown": (
                'if (g_shutdown.load(std::memory_order_relaxed))\n      throw TokenizerShutdownFailure("tokenizer shutting down");\n    if (Clock::now() >= deadline)\n      throw TokenizerTransportFailure("tokenizer operation deadline exceeded");',
                'if (false)\n      throw TokenizerShutdownFailure("tokenizer shutting down");\n    if (Clock::now() >= deadline)\n      throw TokenizerTransportFailure("tokenizer operation deadline exceeded");'),
        }
        for label, (before, after) in mutants.items():
            with self.subTest(mutant=label):
                self.assertIn(before, self.source, "mutant anchor drifted")
                mutant = self.source.replace(before, after, 1)
                self.assertFalse(transaction_contract(mutant),
                                 f"{label} escaped source-negative gate")
        # A valid source reorder that restores 64-worker concurrent JSON
        # serialization must fail even though all deadline calls remain.
        dump_line = 'const std::string line = request.dump() + "\\n";'
        lock_line = 'std::unique_lock<std::timed_mutex> lock(mutex_, std::defer_lock);'
        self.assertIn(dump_line, self.source)
        self.assertIn(lock_line, self.source)
        moved = self.source.replace(dump_line, "", 1).replace(
            lock_line, dump_line + "\n    " + lock_line, 1)
        self.assertFalse(transaction_contract(moved),
                         "concurrent JSON serialization escaped negative gate")


class ShutdownSseSourceMutants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = SOURCE.read_text(encoding="utf-8")

    def test_graceful_sigterm_sse_source_contract(self) -> None:
        self.assertTrue(shutdown_sse_contract(self.source))

    def test_negative_shutdown_sse_mutants_are_detected(self) -> None:
        cases = (
            ("complete", "if (status != 200 || !was_admitted || !job->stream ||",
             "if (false || !was_admitted || !job->stream ||"),
            ("complete", "if (status != 200 || !was_admitted || !job->stream ||",
             "if (status != 200 || !was_admitted || false ||"),
            ("complete", "if (status != 200 || !was_admitted || !job->stream ||",
             "if (status != 200 || false || !job->stream ||"),
            ("complete", "!g_shutdown.load(std::memory_order_relaxed)) return false;",
             "false) return false;"),
            ("complete", "was_cancelled = true;",
             "was_cancelled = false;"),
            ("complete", "if (was_incremental) {\n      if (!shutdown_sse_cancel()) {",
             "if (was_incremental) {\n      if (true) {"),
            ("complete", "if (status == 200 && !shutdown_sse_cancel()) {",
             "if (status == 200) {"),
            ("complete", "catch (const TokenizerShutdownFailure& e)",
             "catch (const TokenizerTransportFailure& e)"),
            ("complete", 'const char* reason = was_cancelled ? "cancelled"',
             'const char* reason = was_cancelled ? "length"'),
            ("complete", 'terminal_sse += "data: [DONE]\\n\\n";',
             '// dropped DONE'),
            ("legacy", "catch (const TokenizerShutdownFailure& e)",
             "catch (const TokenizerTransportFailure& e)"),
            ("legacy", 'if (cancel_stream_for_shutdown(job)) {\n      complete(job, 200, {}, "cancelled");',
             'if (false) {\n      complete(job, 200, {}, "cancelled");'),
            ("legacy", 'if (cancel_stream_for_shutdown(job)) {\n      complete(job, 200, {}, "cancelled");',
             'if (true) {\n      complete(job, 200, {}, "cancelled");'),
            ("continuous", "catch (const TokenizerShutdownFailure& e)",
             "catch (const TokenizerTransportFailure& e)"),
            ("cancel", "if (!job->stream || !g_shutdown.load(std::memory_order_relaxed)) return false;",
             "if (!job->stream) return false;"),
        )
        bounds = {
            "complete": ("void complete_impl(", "bool admit("),
            "legacy": ("bool legacy_token(", "bool seed_legacy_prompt("),
            "continuous": ("void continuous_event(", "void run_continuous("),
            "cancel": ("bool cancel_stream_for_shutdown(", "// The scheduler invokes"),
        }
        for i, (scope, before, after) in enumerate(cases):
            with self.subTest(mutant=i, scope=scope):
                mutant = mutate_section(self.source, *bounds[scope], before, after)
                self.assertFalse(shutdown_sse_contract(mutant),
                                 f"shutdown mutant {i} escaped")


class ShutdownSseFakeTokenizerCPU(unittest.TestCase):
    """Run only the fake tokenizer protocol, without any HTTP or CUDA server."""

    def test_offline_unicode_helper_protocol(self) -> None:
        ast.parse(CHILD_STUB)
        requests = [
            {"op": "encode", "messages": []},
            {"op": "stream_start", "id": "fixture"},
            {"op": "stream_push", "id": "fixture", "token": 100},
            {"op": "stream_finish", "id": "fixture"},
            {"op": "decode", "ids": [100]},
        ]
        with tempfile.TemporaryDirectory(prefix="hermes-sse-stub-cpu-") as directory:
            log = Path(directory) / "stub.log"
            env = os.environ.copy()
            env.update({
                "HERMES_TEST_TOKENIZER_MODE": "sse-unicode",
                "HERMES_TEST_TOKENIZER_CHILD_LOG": str(log),
                "PYTHONIOENCODING": "utf-8",
            })
            result = subprocess.run(
                [sys.executable, "-u", "-c", CHILD_STUB],
                input="".join(json.dumps(r) + "\n" for r in requests),
                capture_output=True, text=True, encoding="utf-8",
                timeout=5, check=False, env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            replies = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(replies, [
                {"ready": True, "incremental": True},
                {"ids": [100]}, {"started": True}, {"delta": "🍎"},
                {"tail": ""}, {"text": "🍎"},
            ])
            self.assertIn("op:stream_finish;", log.read_text(encoding="utf-8"))


def assert_cpu_mock(binary: Path) -> None:
    data = binary.read_bytes()
    if not data.startswith(b"\x7fELF"):
        raise AssertionError("refuse to launch non-ELF CPU mock")
    for marker in (b"FAKE_TRACE_FILE", b"FAKE_IDS", b"FAKE_INIT_FAIL",
                   b"HERMES_TEST_TOKENIZER_WRITE_TIMEOUT_MS"):
        if marker not in data:
            raise AssertionError(f"refuse to launch real/nonpatched server: {marker!r}")


class LocalMockServer:
    def __init__(self, binary: Path, mode: str) -> None:
        self.binary = binary
        self.mode = mode
        self.tmp = tempfile.TemporaryDirectory(prefix="h27-transaction-cpu-")
        self.root = Path(self.tmp.name)
        self.log = self.root / "ready.log"
        self.stderr = self.root / "stderr.log"
        self.stub = self.root / "fake-python"
        self.stub.write_text(CHILD_STUB, encoding="utf-8")
        self.stub.chmod(0o700)
        for item in ("mock.gguf", "mock-tokenizer.json", "mock-gguf-dump"):
            (self.root / item).touch()
        self.proc: subprocess.Popen[bytes] | None = None
        self.url = ""

    def start(self) -> "LocalMockServer":
        env = os.environ.copy()
        env.update({
            "HERMES_TEST_TOKENIZER_MODE": self.mode,
            "HERMES_TEST_TOKENIZER_CHILD_LOG": str(self.log),
            "HERMES_TEST_TOKENIZER_WRITE_TIMEOUT_MS": CPU_TIMEOUT_MS,
            "FAKE_IDS": "100",
        })
        if self.mode.startswith("sse-"):
            env["FAKE_STEP_MS"] = "12"  # Keep 200-token SSE active after first content.
        args = [
            str(self.binary), "--model", str(self.root / "mock.gguf"),
            "--tokenizer", str(self.root / "mock-tokenizer.json"),
            "--gguf-dump", str(self.root / "mock-gguf-dump"),
            "--python", str(self.stub),
            "--host", "127.0.0.1", "--port", "0", "--context", "256",
        ]
        with self.stderr.open("wb") as output:
            self.proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL, stderr=output,
                                         start_new_session=True)
        until = time.monotonic() + 6
        while time.monotonic() < until:
            logs = self.stderr.read_text(encoding="utf-8", errors="replace")
            for line in logs.splitlines():
                if line.startswith("LISTEN "):
                    self.url = line.split()[1]
                    if urllib.parse.urlsplit(self.url).hostname != "127.0.0.1":
                        raise AssertionError("non-loopback CPU fixture")
                    return self
            if self.proc.poll() is not None:
                raise AssertionError(f"mock startup failed: {logs}")
            time.sleep(0.02)
        raise AssertionError("mock server did not become ready")

    def stop(self) -> None:
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=3)
        self.tmp.cleanup()


@contextmanager
def mock_server(binary: Path, mode: str):
    instance = LocalMockServer(binary, mode)
    try:
        yield instance.start()
    finally:
        instance.stop()


def post(url: str, bytes_count: int) -> tuple[int, bytes]:
    body = json.dumps({
        "model": "hermes-27",
        "messages": [{"role": "user", "content": "x" * bytes_count}],
        "max_tokens": 1, "temperature": 0, "stream": False,
    }, separators=(",", ":")).encode()
    assert 0 < len(body) < 1024 * 1024
    req = urllib.request.Request(url + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"}, method="POST")
    try:
        with LOCAL_HTTP.open(req, timeout=6) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def await_two_http_handlers(url: str, timeout: float = 2) -> None:
    """Count handler entries, not merely TCP connections awaiting admission."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with LOCAL_HTTP.open(url + "/metrics", timeout=0.5) as response:
                metrics = response.read().decode("utf-8")
            for line in metrics.splitlines():
                if line.startswith("hermes_requests_total ") and int(line.rsplit(" ", 1)[1]) >= 2:
                    return
        except (OSError, ValueError, TimeoutError):
            pass
        time.sleep(0.02)
    raise AssertionError("two HTTP handlers did not enter before shutdown")


def sse_request(url: str, max_tokens: int):
    body = json.dumps({
        "model": "hermes-27", "messages": [{"role": "user", "content": "x"}],
        "max_tokens": max_tokens, "temperature": 0, "stream": True,
    }).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"}, method="POST")
    return LOCAL_HTTP.open(req, timeout=8)


def parse_sse_events(wire: bytes) -> tuple[list[dict], int]:
    text = wire.decode("utf-8", errors="strict")
    events = []
    done = 0
    for fragment in text.split("\n\n"):
        if not fragment:
            continue
        if not fragment.startswith("data: "):
            raise AssertionError(f"invalid SSE fragment: {fragment!r}")
        data = fragment[6:]
        if data == "[DONE]":
            done += 1
        else:
            events.append(json.loads(data))
    return events, done


class LinuxTransactionRuntime(unittest.TestCase):
    binary: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if cls.binary is None:
            raise unittest.SkipTest("no Linux --server CPU mock supplied (source-only mode)")
        if not sys.platform.startswith("linux"):
            raise unittest.SkipTest("Linux-only CPU mock, never Windows or CUDA")
        assert_cpu_mock(cls.binary)

    def test_blocked_writer_transport_is_503_under_one_budget(self) -> None:
        assert self.binary is not None
        with mock_server(self.binary, "blocked-write") as server:
            started = time.monotonic()
            code, payload = post(server.url, 360_000)
            self.assertEqual(code, 503, payload[:200])
            self.assertLess(time.monotonic() - started, 2)
            self.assertEqual(json.loads(payload)["error"]["code"], "tokenizer_unavailable")
            self.assertLessEqual(server.log.read_text().count("ready"), 2)

    def test_trickled_incomplete_response_does_not_reset_deadline(self) -> None:
        assert self.binary is not None
        with mock_server(self.binary, "slow-response") as server:
            started = time.monotonic()
            code, payload = post(server.url, 128)
            self.assertEqual(code, 503, payload[:200])
            self.assertLess(time.monotonic() - started, 2)
            self.assertEqual(json.loads(payload)["error"]["type"], "server_error")

    def test_malformed_helper_success_is_infrastructure_503(self) -> None:
        assert self.binary is not None
        with mock_server(self.binary, "malformed-success") as server:
            code, payload = post(server.url, 128)
            self.assertEqual(code, 503, payload[:200])
            self.assertEqual(json.loads(payload)["error"]["code"], "tokenizer_unavailable")

    def test_explicit_template_error_stays_http_400(self) -> None:
        assert self.binary is not None
        with mock_server(self.binary, "template-error") as server:
            code, payload = post(server.url, 128)
            self.assertEqual(code, 400, payload[:200])
            self.assertEqual(json.loads(payload)["error"]["type"], "invalid_request_error")

    def test_startup_helper_has_a_bounded_ready_deadline(self) -> None:
        assert self.binary is not None
        instance = LocalMockServer(self.binary, "startup-stall")
        try:
            started = time.monotonic()
            with self.assertRaisesRegex(AssertionError, "mock startup failed"):
                instance.start()
            self.assertLess(time.monotonic() - started, 2)
            assert instance.proc is not None
            self.assertEqual(instance.proc.returncode, 1)
        finally:
            instance.stop()

    def test_two_waiters_and_sigterm_drain_without_mutex_deadlock(self) -> None:
        assert self.binary is not None
        with mock_server(self.binary, "blocked-write") as server:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(post, server.url, 360_000) for _ in range(2)]
                await_two_http_handlers(server.url)
                assert server.proc is not None
                server.proc.send_signal(signal.SIGTERM)
                self.assertEqual(server.proc.wait(timeout=4), 0)
                for future in futures:
                    try:
                        status, _ = future.result(timeout=5)
                        self.assertNotEqual(status, 200)
                    except (OSError, TimeoutError, urllib.error.URLError):
                        pass

    def test_sigterm_after_emitted_unicode_yields_single_cancelled_sse(self) -> None:
        assert self.binary is not None
        with mock_server(self.binary, "sse-unicode") as server:
            assert server.proc is not None
            with sse_request(server.url, max_tokens=200) as response:
                self.assertEqual(response.status, 200)
                collected = bytearray()
                for _ in range(100):
                    line = response.readline()
                    self.assertTrue(line, "SSE closed before any stable Unicode content")
                    collected.extend(line)
                    if line.startswith(b"data: ") and b"[DONE]" not in line:
                        event = json.loads(line[6:])
                        if any(c.get("delta", {}).get("content") for c in event.get("choices", [])):
                            break
                else:
                    self.fail("CPU backend did not emit any stable Unicode SSE content")
                server.proc.send_signal(signal.SIGTERM)
                wire = bytes(collected) + response.read()
                events, done = parse_sse_events(wire)
                self.assertEqual(done, 1)
                self.assertTrue(all("choices" in event for event in events), events)
                reasons = [c["finish_reason"] for event in events for c in event["choices"]
                           if c["finish_reason"] is not None]
                self.assertEqual(reasons, ["cancelled"])
                content = "".join(c["delta"].get("content", "") for event in events
                                  for c in event["choices"])
                self.assertTrue(content.startswith("🍎"), content)
                self.assertTrue(all(char == "🍎" for char in content), content)
            self.assertEqual(server.proc.wait(timeout=7), 0)
            operation_log = server.log.read_text(encoding="utf-8")
            self.assertNotIn("op:stream_finish;", operation_log,
                             "shutdown unexpectedly started stream finalization")
            self.assertNotIn("op:stream_abort;", operation_log,
                             "shutdown unexpectedly started stream abort")
            self.assertNotIn("op:decode;", operation_log,
                             "shutdown unexpectedly started reference decode")

    def test_normal_unicode_stream_still_reference_verifies(self) -> None:
        assert self.binary is not None
        with mock_server(self.binary, "sse-unicode") as server:
            with sse_request(server.url, max_tokens=3) as response:
                self.assertEqual(response.status, 200)
                events, done = parse_sse_events(response.read())
                self.assertEqual(done, 1)
                self.assertTrue(all("choices" in event for event in events))
                reasons = [c["finish_reason"] for event in events for c in event["choices"]
                           if c["finish_reason"] is not None]
                text = "".join(c["delta"].get("content", "") for event in events
                               for c in event["choices"])
                self.assertEqual(reasons, ["length"])
                self.assertEqual(text, "🍎" * 3)
            operation_log = server.log.read_text(encoding="utf-8")
            self.assertIn("op:stream_finish;", operation_log)
            self.assertIn("op:decode;", operation_log)

    def test_real_finalizer_error_without_shutdown_remains_error_sse(self) -> None:
        assert self.binary is not None
        with mock_server(self.binary, "sse-finalize-error") as server:
            with sse_request(server.url, max_tokens=3) as response:
                self.assertEqual(response.status, 200)  # SSE headers already sent.
                events, done = parse_sse_events(response.read())
                self.assertEqual(done, 1)
                self.assertTrue(any("error" in event for event in events), events)
                self.assertFalse(any(c.get("finish_reason") is not None
                                     for event in events for c in event.get("choices", [])))
            operation_log = server.log.read_text(encoding="utf-8")
            self.assertIn("op:stream_finish;", operation_log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path,
                        help="EXPLICIT Linux CPU fake PP2 server binary for opt-in runtime")
    args = parser.parse_args()
    LinuxTransactionRuntime.binary = args.server.resolve() if args.server else None
    unittest.main(argv=[sys.argv[0]], verbosity=2)
