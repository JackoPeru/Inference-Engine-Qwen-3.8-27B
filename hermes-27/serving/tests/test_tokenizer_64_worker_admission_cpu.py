#!/usr/bin/env python3
"""CPU/OFFLINE fail-closed admission witness: N=64 stuck tokenizer writers.

Default invocation runs *source/fixture-only* negative tests on Windows or
Linux, without subprocesses, sockets, CUDA or network access. Runtime is
explicitly opt-in via `--server` pointing to an isolated Linux CPU-mock ELF
compiled from real server.cpp with HERMES_ADMISSION_CPU_ONLY and the fake PP2
backend. Runtime traffic uses only the server's private 127.0.0.1 listener.

    python3 -B serving/tests/test_tokenizer_64_worker_admission_cpu.py
    python3 -B serving/tests/test_tokenizer_64_worker_admission_cpu.py \
      --server /tmp/h27-isolated-cpu/build/hermes_server

No GPU throughput, physical server latency or CUDA integration is measured.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import unittest
import urllib.error

from test_tokenizer_transaction_deadline_cpu import (
    LOCAL_HTTP,
    LocalMockServer,
    assert_cpu_mock,
    post,
)


N_WORKERS = 64
PROMPT_BYTES = 360_000
HTTP_WORKER_TIMEOUT_SECONDS = 9
METRICS_DRAIN_TIMEOUT_SECONDS = 4
SERVER_SHUTDOWN_TIMEOUT_SECONDS = 6

RECOVERY_STUB = '''#!/usr/bin/env python3
"""Private tokenizer child: blocked writer until parent test enables reads."""
import json
import os
from pathlib import Path
import sys
import time

logfile = Path(os.environ["HERMES_TEST_TOKENIZER_CHILD_LOG"])
recovery = logfile.with_name("ALLOW_HEALTHY")
print(json.dumps({"ready": True, "incremental": False}), flush=True)
with logfile.open("a", encoding="utf-8") as stream:
    stream.write("ready\\n")
while not recovery.is_file():
    # During the N64 wave, never read stdin. A sufficiently large encode
    # exceeds the kernel pipe capacity and must fail via bounded writer.
    time.sleep(0.01)
for line in sys.stdin:
    try:
        request = json.loads(line)
        op = request.get("op")
        if op == "encode":
            # If a failed large write left a complete stale frame in the
            # current helper pipe, discard it. Never send a delayed success
            # for an already failed admission after recovery is enabled.
            if any(len(str(m.get("content", ""))) > 10_000
                   for m in request.get("messages", [])):
                continue
            result = {"ids": [100]}
        elif op == "decode":
            result = {"text": "recovered"}
        else:
            result = {"error": "unknown synthetic tokenizer operation"}
    except Exception:
        result = {"error": "malformed test tokenizer request"}
    print(json.dumps(result), flush=True)
'''


def fail_closed_receipts(receipts: list[tuple[int, bytes]]) -> None:
    """Fail if EVEN ONE of the 64 admissions succeeds or masks a transport fault."""
    if len(receipts) != N_WORKERS:
        raise AssertionError(f"expected {N_WORKERS} HTTP receipts, received {len(receipts)}")
    for i, (status, data) in enumerate(receipts):
        if status != 503:
            raise AssertionError(f"request {i}: expected 503, received HTTP {status}")
        try:
            frame = json.loads(data)
        except (ValueError, TypeError) as exc:
            raise AssertionError(f"request {i}: non-JSON failure body") from exc
        if not isinstance(frame, dict):
            raise AssertionError(f"request {i}: non-object failure body")
        if "choices" in frame:
            raise AssertionError(f"request {i}: false successful completion in 503 response")
        error = frame.get("error")
        if not isinstance(error, dict) or (
            error.get("code") != "tokenizer_unavailable"
            or error.get("type") != "server_error"
        ):
            raise AssertionError(f"request {i}: wrong tokenizer infrastructure failure")


def _metric_snapshot(url: str) -> dict[str, int]:
    with LOCAL_HTTP.open(url + "/metrics", timeout=1.5) as response:
        if response.status != 200:
            raise AssertionError("mock metrics unavailable")
        raw = response.read().decode("ascii")
    result: dict[str, int] = {}
    for line in raw.splitlines():
        if line.startswith("hermes_requests_") and "{" not in line:
            name, value = line.split(" ", 1)
            try:
                result[name] = int(value)
            except ValueError:
                continue
    return result


def _health_ok(url: str) -> None:
    with LOCAL_HTTP.open(url + "/health", timeout=1.5) as response:
        status, data = response.status, json.loads(response.read())
    if status != 200 or data.get("status") != "ok" or data.get("ready") is not True:
        raise AssertionError(f"mock health failed: {status} {data}")


def _wait_counters_drained(url: str, *, requests: int, rejected: int,
                           accepted: int, completed: int) -> dict[str, int]:
    deadline = time.monotonic() + METRICS_DRAIN_TIMEOUT_SECONDS
    last: dict[str, int] = {}
    while time.monotonic() < deadline:
        last = _metric_snapshot(url)
        if all((
            last.get("hermes_requests_total") == requests,
            last.get("hermes_requests_rejected_total") == rejected,
            last.get("hermes_requests_accepted_total") == accepted,
            last.get("hermes_requests_completed_total") == completed,
            last.get("hermes_requests_active") == 0,
            last.get("hermes_requests_queued") == 0,
        )):
            return last
        time.sleep(0.025)
    raise AssertionError(f"mock admission counters/queue did not drain: {last}")


def _live_group_members(group_id: int) -> list[int]:
    """Linux /proc source-of-truth; do not signal or inspect unrelated groups."""
    members = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry / "stat").read_text(encoding="ascii").rsplit(") ", 1)[1].split()
            if int(fields[2]) == group_id and fields[0] not in ("Z", "X"):
                members.append(int(entry.name))
        except (OSError, IndexError, ValueError):
            continue
    return members


def _assert_no_live_group(group_id: int) -> None:
    deadline = time.monotonic() + 2
    last = []
    while time.monotonic() < deadline:
        last = _live_group_members(group_id)
        if not last:
            return
        time.sleep(.025)
    raise AssertionError(f"stray live CPU mock/tokenizer process-group members: {last}")


@contextmanager
def owned_mock_server(binary: Path, *, recovery: bool):
    """Reuse LocalMockServer; edit only its disposable local tokenizer fixture."""
    fixture = LocalMockServer(binary, "blocked-write")
    if recovery:
        fixture.stub.write_text(RECOVERY_STUB, encoding="utf-8")
        fixture.stub.chmod(0o700)
    try:
        yield fixture.start()
    finally:
        # The base test fixture already has group-scoped TERM with bounded
        # escalation. This helper never touches a production process group.
        fixture.stop()


def _run_n64(url: str) -> tuple[list[tuple[int, bytes]], float]:
    """64 actual simultaneous POST clients, not 64 sequential loop iterations."""
    barrier = threading.Barrier(N_WORKERS)

    def request_one(_: int) -> tuple[int, bytes]:
        barrier.wait(timeout=6)
        return post(url, PROMPT_BYTES)

    with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = [pool.submit(request_one, i) for i in range(N_WORKERS)]
        started = time.monotonic()
        receipts = [future.result(timeout=HTTP_WORKER_TIMEOUT_SECONDS)
                    for future in futures]
        elapsed = time.monotonic() - started
    fail_closed_receipts(receipts)
    return receipts, elapsed


def _shutdown_and_check_children(test: unittest.TestCase, fixture: LocalMockServer) -> None:
    test.assertIsNotNone(fixture.proc)
    assert fixture.proc is not None
    test.assertIsNone(fixture.proc.poll(), "CPU mock died before graceful shutdown")
    group = fixture.proc.pid  # start_new_session=True in LocalMockServer
    fixture.proc.send_signal(signal.SIGTERM)
    code = fixture.proc.wait(timeout=SERVER_SHUTDOWN_TIMEOUT_SECONDS)
    test.assertEqual(code, 0, "CPU mock did not shut down cleanly")
    _assert_no_live_group(group)


class N64AdmissionContractSourceOnly(unittest.TestCase):
    """Always available, Windows-compatible gates; no service is launched."""

    def test_helper_is_opt_in_cpu_mock_and_bounded_body(self):
        self.assertEqual(N_WORKERS, 64)
        self.assertEqual(PROMPT_BYTES, 360_000)
        body = json.dumps({
            "model": "hermes-27",
            "messages": [{"role": "user", "content": "x" * PROMPT_BYTES}],
            "max_tokens": 1, "temperature": 0, "stream": False,
        }, separators=(",", ":")).encode("utf-8")
        self.assertGreater(len(body), 360_000)
        self.assertLess(len(body), 1024 * 1024)
        self.assertEqual(inspect.signature(LocalMockServer).parameters["mode"].name, "mode")
        self.assertIn("HERMES_TEST_TOKENIZER_WRITE_TIMEOUT_MS",
                      inspect.getsource(LocalMockServer.start))
        self.assertIn("FAKE_INIT_FAIL", inspect.getsource(assert_cpu_mock))
        self.assertIn("127.0.0.1", inspect.getsource(LocalMockServer.start))
        self.assertIn("timeout=6", inspect.getsource(post))

    def test_negative_wrong_count_cannot_pass(self):
        good = (503, b'{"error":{"code":"tokenizer_unavailable","type":"server_error"}}')
        fail_closed_receipts([good] * N_WORKERS)
        for size in (0, N_WORKERS - 1, N_WORKERS + 1):
            with self.subTest(size=size), self.assertRaises(AssertionError):
                fail_closed_receipts([good] * size)

    def test_negative_false_success_and_wrong_errors_cannot_pass(self):
        good = (503, b'{"error":{"code":"tokenizer_unavailable","type":"server_error"}}')
        bad = (
            (200, b'{"choices":[{"message":{"content":"fake"}}]}'),
            (429, b'{"error":{"code":"overloaded","type":"server_error"}}'),
            (503, b'{"choices":[],"error":{"code":"tokenizer_unavailable","type":"server_error"}}'),
            (503, b'{"error":{"code":"overloaded","type":"server_error"}}'),
            (503, b'{"error":{"code":"tokenizer_unavailable","type":"invalid_request_error"}}'),
            (503, b'not json'),
            (503, b'[]'),
        )
        for i, poison in enumerate(bad):
            with self.subTest(mutant=i), self.assertRaises(AssertionError):
                fail_closed_receipts([good] * (N_WORKERS - 1) + [poison])

    def test_runtime_stays_opt_in_and_explicit_cpu_only(self):
        self.assertIn(r"\x7fELF", inspect.getsource(assert_cpu_mock))
        self.assertIn("FAKE_TRACE_FILE", inspect.getsource(assert_cpu_mock))
        self.assertIn("if not sys.platform.startswith(\"linux\")", inspect.getsource(N64AdmissionRuntime.setUpClass))
        self.assertIn("ProxyHandler({})", Path(__file__).resolve().with_name(
            "test_tokenizer_transaction_deadline_cpu.py").read_text(encoding="utf-8"))


class N64AdmissionRuntime(unittest.TestCase):
    binary: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if cls.binary is None:
            raise unittest.SkipTest("source-only: supply explicit --server CPU mock ELF on Linux")
        if not sys.platform.startswith("linux") or not Path("/proc").is_dir():
            raise unittest.SkipTest("runtime requires isolated Linux CPU-only build with /proc")
        assert_cpu_mock(cls.binary)

    def test_64_simultaneous_blocked_writes_are_all_503_and_shutdown_drains(self):
        assert self.binary is not None
        with owned_mock_server(self.binary, recovery=False) as fixture:
            _health_ok(fixture.url)
            start = _metric_snapshot(fixture.url)
            receipts, elapsed = _run_n64(fixture.url)
            self.assertEqual(len(receipts), N_WORKERS)
            self.assertLess(elapsed, 10, "HTTP wave exceeded CPU-only upper test bound")
            _wait_counters_drained(
                fixture.url,
                requests=start["hermes_requests_total"] + N_WORKERS,
                rejected=start["hermes_requests_rejected_total"] + N_WORKERS,
                accepted=start["hermes_requests_accepted_total"],
                completed=start["hermes_requests_completed_total"],
            )
            _health_ok(fixture.url)
            self.assertTrue(fixture.log.is_file(), "tokenizer fixture never started")
            _shutdown_and_check_children(self, fixture)

    def test_after_blocked_wave_helper_recovers_to_healthy_request(self):
        assert self.binary is not None
        with owned_mock_server(self.binary, recovery=True) as fixture:
            _health_ok(fixture.url)
            start = _metric_snapshot(fixture.url)
            _, elapsed = _run_n64(fixture.url)
            self.assertLess(elapsed, 10)
            _wait_counters_drained(
                fixture.url,
                requests=start["hermes_requests_total"] + N_WORKERS,
                rejected=start["hermes_requests_rejected_total"] + N_WORKERS,
                accepted=start["hermes_requests_accepted_total"],
                completed=start["hermes_requests_completed_total"],
            )
            # The child uses the same startup JSON and encode/decode protocol.
            # Only the private test fixture changes its read behavior.
            fixture.log.with_name("ALLOW_HEALTHY").write_text("recover\n", encoding="ascii")
            status, raw = post(fixture.url, 1)
            self.assertEqual(status, 200, (status, raw[:500]))
            result = json.loads(raw)
            self.assertIn("choices", result)
            self.assertEqual(result["choices"][0]["finish_reason"], "length")
            _health_ok(fixture.url)
            _wait_counters_drained(
                fixture.url,
                requests=start["hermes_requests_total"] + N_WORKERS + 1,
                rejected=start["hermes_requests_rejected_total"] + N_WORKERS,
                accepted=start["hermes_requests_accepted_total"] + 1,
                completed=start["hermes_requests_completed_total"] + 1,
            )
            _shutdown_and_check_children(self, fixture)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path,
                        help="opt-in actual Linux HERMES_ADMISSION_CPU_ONLY CPU-mock ELF")
    args = parser.parse_args()
    N64AdmissionRuntime.binary = args.server.resolve() if args.server else None
    unittest.main(argv=[sys.argv[0]], verbosity=2)
