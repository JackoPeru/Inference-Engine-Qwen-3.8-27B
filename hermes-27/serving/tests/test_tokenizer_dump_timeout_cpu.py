#!/usr/bin/env python3
"""Standalone Linux/CPU tests for tokenizer_bridge.py's gguf_dump startup.

No GGUF, GPU, network, SSH, model upload or long-lived service required.
All spawned processes are disposable children of this test process. Synthetic
dump executables accept the identical `model --chat-template` CLI arguments.

Run from any working directory:
  python3 -B serving/tests/test_tokenizer_dump_timeout_cpu.py
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


BRIDGE = Path(__file__).resolve().parents[1] / "tokenizer_bridge.py"
spec = importlib.util.spec_from_file_location("h27_tokenizer_dump_under_test", BRIDGE)
bridge = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(bridge)

# A synthetic dump is its own session/group, just like production. It can
# optionally spawn a grandchild that inherits the stdout/stderr file handles.
DUMP_PROGRAM = '''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

mode = os.environ["H27_DUMP_MODE"]
log = Path(os.environ["H27_DUMP_LOG"])
log.write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
if mode == "ok":
    sys.stdout.write("Hello \u263a {{ messages }}")
elif mode == "error":
    sys.stderr.write("synthetic gguf metadata parse error\\n")
    sys.exit(7)
elif mode == "stderr_overflow":
    sys.stderr.write("E" * 200000)
elif mode == "stdout_overflow":
    sys.stdout.write("T" * 2000000)
elif mode in ("stuck", "child", "child_ignores_term", "orphan_pipe"):
    if mode != "stuck":
        code = (
            "import os,signal,time;"
            "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
            "time.sleep(30)"
            if mode == "child_ignores_term" else "import time; time.sleep(30)"
        )
        child = subprocess.Popen([sys.executable, "-c", code],
                                 stdin=subprocess.DEVNULL)
        Path(os.environ["H27_DUMP_CHILD_PID"]).write_text(str(child.pid))
    if mode == "orphan_pipe":
        # The leader is gone, but its descendant inherited the write ends;
        # subprocess.check_output would still wait indefinitely for pipe EOF.
        sys.exit(0)
    time.sleep(30)
else:
    raise ValueError("unknown test fixture mode")
'''

# Isolate the real startup JSON protocol without installing tokenizers/Jinja
# or reading an actual GGUF. Only synthetic API surrogates are on PYTHONPATH.
FAKE_TOKENIZERS = '''from types import SimpleNamespace
class Tokenizer:
    @classmethod
    def from_file(cls, name):
        return cls()
    def encode(self, content, add_special_tokens=False):
        return SimpleNamespace(ids=[101, 102])
    def decode(self, ids, skip_special_tokens=False):
        return "decoded " + ",".join(map(str, ids))
'''
FAKE_JINJA = '''class ImmutableSandboxedEnvironment:
    def __init__(self, trim_blocks, lstrip_blocks):
        self.globals = {}
    def from_string(self, template_text):
        class Template:
            def render(self, **kwargs):
                return template_text + str(len(kwargs["messages"]))
        return Template()
'''


def pid_is_live(pid: int) -> bool:
    """Zombies are no longer running or retaining descriptors; init reaps."""
    proc = Path(f"/proc/{pid}/stat")
    try:
        tail = proc.read_text(encoding="ascii").rsplit(") ", 1)[1].split()
        return tail[0] not in ("Z", "X")
    except (OSError, IndexError):
        return False


class TokenizerDumpTimeoutCPU(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="h27-gguf-dump-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dump = self.root / "synthetic-dump"
        self.dump.write_text(DUMP_PROGRAM, encoding="utf-8")
        self.dump.chmod(0o700)
        self.model = self.root / "model with spaces ; literal [x].gguf"
        self.model.touch()
        self.child_pid = self.root / "child.pid"
        self.log = self.root / "dump-argv.json"
        self.env = mock.patch.dict(os.environ, {
            "H27_DUMP_MODE": "ok",
            "H27_DUMP_LOG": str(self.log),
            "H27_DUMP_CHILD_PID": str(self.child_pid),
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def invoke(self, mode, limit=2.0):
        os.environ["H27_DUMP_MODE"] = mode
        started = time.monotonic()
        with mock.patch.object(bridge, "GGUF_DUMP_TIMEOUT_SECONDS", limit):
            try:
                result = bridge.load_gguf_chat_template(str(self.dump), str(self.model))
            except BaseException:
                self.assertLess(time.monotonic() - started, limit + 1.5,
                                "startup failure/cleanup overran CPU test bound")
                raise
        self.assertLess(time.monotonic() - started, limit + 1.5)
        return result

    def assert_child_reaped(self):
        self.assertTrue(self.child_pid.exists(), "fixture failed to spawn child")
        pid = int(self.child_pid.read_text())
        until = time.monotonic() + 1
        while time.monotonic() < until and pid_is_live(pid):
            time.sleep(.02)
        self.assertFalse(pid_is_live(pid), f"owned dump descendant {pid} survived")

    def test_success_keeps_template_and_exact_argv_without_shell(self):
        self.assertEqual(self.invoke("ok"), "Hello ☺ {{ messages }}")
        self.assertEqual(json.loads(self.log.read_text()),
                         [str(self.model), "--chat-template"])

    def test_failing_dump_reports_exit_code_and_bounded_stderr(self):
        with self.assertRaisesRegex(RuntimeError, "exit 7.*synthetic gguf"):
            self.invoke("error")

    def test_hanging_dump_has_total_startup_deadline(self):
        with self.assertRaisesRegex(TimeoutError, "gguf_dump.*timed out"):
            self.invoke("stuck")

    def test_descendant_inherited_pipe_is_terminated_with_own_group(self):
        with self.assertRaisesRegex(TimeoutError, "gguf_dump.*timed out"):
            self.invoke("child")
        self.assert_child_reaped()

    def test_exited_leader_with_inherited_pipe_still_times_out(self):
        with self.assertRaisesRegex(TimeoutError, "gguf_dump.*timed out"):
            self.invoke("orphan_pipe")
        self.assert_child_reaped()

    def test_SIGTERM_resistant_descendant_uses_last_resort_only(self):
        # Allow the descendant to install its signal handler before timeout;
        # include cold-start Python overhead on a loaded CPU-only runner.
        with self.assertRaisesRegex(TimeoutError, "gguf_dump.*timed out"):
            self.invoke("child_ignores_term")
        self.assert_child_reaped()

    def test_stdout_and_stderr_are_independently_bounded(self):
        for mode, channel in (("stdout_overflow", "stdout"),
                              ("stderr_overflow", "stderr")):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, f"{channel} exceeded size limit"):
                    self.invoke(mode)

    def test_full_helper_startup_and_JSON_protocol_without_real_GGUF(self):
        fake_modules = self.root / "site"
        fake_modules.mkdir()
        (fake_modules / "tokenizers.py").write_text(FAKE_TOKENIZERS)
        jinja = fake_modules / "jinja2"
        jinja.mkdir()
        (jinja / "__init__.py").write_text("")
        (jinja / "sandbox.py").write_text(FAKE_JINJA)
        tokenizer = self.root / "tokenizer.json"
        tokenizer.write_text('{"decoder":{"type":"Other"}}')
        env = os.environ.copy()
        env["PYTHONPATH"] = str(fake_modules)
        env["H27_DUMP_MODE"] = "ok"
        calls = (
            '{"op":"encode","messages":[{"role":"user","content":"Hi"}],"thinking":true}\n'
            '{"op":"decode","ids":[101,102]}\n'
        )
        run = subprocess.run(
            [sys.executable, "-B", str(BRIDGE), "--tokenizer", str(tokenizer),
             "--model", str(self.model), "--gguf-dump", str(self.dump)],
            input=calls, capture_output=True, text=True, env=env, timeout=4,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        frames = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(frames, [
            {"ready": True, "incremental": False},
            {"ids": [101, 102]},
            {"text": "decoded 101,102"},
        ])
        self.assertEqual(json.loads(self.log.read_text()),
                         [str(self.model), "--chat-template"])

    def test_full_helper_failure_is_one_error_not_a_false_ready(self):
        # Avoid optional third-party dependencies using the same fake modules
        # as the previous test, but force a dump with a nonzero exit code.
        fake_modules = self.root / "site"
        fake_modules.mkdir()
        (fake_modules / "tokenizers.py").write_text(FAKE_TOKENIZERS)
        jinja = fake_modules / "jinja2"
        jinja.mkdir()
        (jinja / "__init__.py").write_text("")
        (jinja / "sandbox.py").write_text(FAKE_JINJA)
        tokenizer = self.root / "tokenizer.json"
        tokenizer.write_text('{"decoder":{"type":"Other"}}')
        env = os.environ.copy()
        env["PYTHONPATH"] = str(fake_modules)
        env["H27_DUMP_MODE"] = "error"
        run = subprocess.run(
            [sys.executable, "-B", str(BRIDGE), "--tokenizer", str(tokenizer),
             "--model", str(self.model), "--gguf-dump", str(self.dump)],
            input="", capture_output=True, text=True, env=env, timeout=4,
            check=False,
        )
        self.assertEqual(run.returncode, 1, run.stderr)
        frames = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(len(frames), 1)
        self.assertIn("gguf_dump failed (exit 7)", frames[0].get("error", ""))
        self.assertFalse(frames[0].get("ready", False))


if __name__ == "__main__":
    if not sys.platform.startswith("linux") or not Path("/proc").is_dir():
        raise SystemExit("CPU gguf_dump cleanup witness requires Linux /proc")
    unittest.main(verbosity=2)
