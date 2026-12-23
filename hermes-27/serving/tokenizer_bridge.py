#!/usr/bin/env python3
"""Persistent tokenizer/template control plane for the native Hermes server."""
import argparse
import codecs
import json
import os
import selectors
import signal
import subprocess
import sys
import time


# gguf_dump is a startup-only helper, not a long-lived service. Keep its
# subprocess, output and descendants bounded even if its pipe never reaches
# EOF. The server's tokenizer startup response has its own 15-second timeout.
GGUF_DUMP_TIMEOUT_SECONDS = 10.0
GGUF_DUMP_MAX_STDOUT_BYTES = 1024 * 1024
GGUF_DUMP_MAX_STDERR_BYTES = 64 * 1024
GGUF_DUMP_TERMINATE_GRACE_SECONDS = 0.4


def _live_dump_group_members(pgid):
    """Best-effort Linux check excluding zombies (which cannot run/write)."""
    live = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdecimal():
            continue
        try:
            with open(f"/proc/{entry.name}/stat", encoding="ascii") as status:
                # 'comm' is parenthesized and may contain spaces/parentheses.
                fields = status.read().rsplit(") ", 1)[1].split()
            if int(fields[2]) == pgid and fields[0] not in ("Z", "X"):
                live.append(int(entry.name))
        except (FileNotFoundError, PermissionError, ValueError, IndexError):
            continue  # A proc entry can disappear between list and read.
    return live


def _stop_owned_dump_group(process):
    """On failure, terminate only the child process group we created.

    Keep the group leader unreaped until after signalling, preventing PID
    reuse while the group is addressed. SIGKILL is a last resort *only* for
    remaining live members after the SIGTERM grace period.
    """
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + GGUF_DUMP_TERMINATE_GRACE_SECONDS
    while time.monotonic() < deadline:
        if not _live_dump_group_members(process.pid):
            break
        time.sleep(0.02)
    if _live_dump_group_members(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    # The immediate child is always reaped even if the exception originated
    # from the output reader rather than from an ordinary timeout.
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        # If /proc is unavailable or a process ignores TERM, fence the *same*
        # group as the final emergency path, then reap its leader.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            # A task stuck in uninterruptible kernel sleep cannot be forcibly
            # reaped in userspace; never make this cleanup wait unbounded.
            pass


def load_gguf_chat_template(gguf_dump, model):
    """Read the real gguf_dump template with one deadline and bounded pipes.

    No shell, no inherited stdin, and one independently owned process group;
    no arbitrary system process can be signalled. Descendants inheriting the
    stdout/stderr descriptors cannot keep this startup transaction pending.
    """
    command = [gguf_dump, model, "--chat-template"]
    started = time.monotonic()
    deadline = started + GGUF_DUMP_TIMEOUT_SECONDS
    process = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, close_fds=True, start_new_session=True,
    )
    output = {"stdout": bytearray(), "stderr": bytearray()}
    limits = {"stdout": GGUF_DUMP_MAX_STDOUT_BYTES,
              "stderr": GGUF_DUMP_MAX_STDERR_BYTES}
    leader_reaped = False
    try:
        with selectors.DefaultSelector() as events:
            for name in ("stdout", "stderr"):
                pipe = getattr(process, name)
                os.set_blocking(pipe.fileno(), False)
                events.register(pipe, selectors.EVENT_READ, name)
            while events.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("gguf_dump chat template timed out")
                ready = events.select(remaining)
                if not ready:
                    raise TimeoutError("gguf_dump chat template timed out")
                for key, _ in ready:
                    name = key.data
                    # One extra byte is enough to detect over-limit output.
                    length = min(65536, limits[name] - len(output[name]) + 1)
                    try:
                        data = os.read(key.fileobj.fileno(), length)
                    except BlockingIOError:
                        continue
                    if not data:
                        events.unregister(key.fileobj)
                    else:
                        output[name].extend(data)
                        if len(output[name]) > limits[name]:
                            raise ValueError(f"gguf_dump {name} exceeded size limit")
        # Wait until the group leader has actually exited WITHOUT reaping it:
        # this fences a race where a still-running leader forks a descendant
        # after an earlier group scan. WNOWAIT keeps its PID/PGID reserved.
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("gguf_dump chat template timed out")
            child_exit = os.waitid(os.P_PID, process.pid,
                                   os.WEXITED | os.WNOHANG | os.WNOWAIT)
            if child_exit is not None:
                break
            time.sleep(min(0.01, remaining))
        if any(pid != process.pid for pid in _live_dump_group_members(process.pid)):
            raise RuntimeError("gguf_dump left an active process-group descendant")
        returncode = process.wait(timeout=max(0.001, deadline - time.monotonic()))
        leader_reaped = True
        if returncode != 0:
            stderr = output["stderr"].decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"gguf_dump failed (exit {returncode}): {stderr}")
        return output["stdout"].decode("utf-8")
    except BaseException:
        # After wait() reaps the leader its PID can be reused. Never signal
        # that numeric group ID again; any live descendants were explicitly
        # excluded before the wait and would have triggered earlier cleanup.
        if not leader_reaped:
            _stop_owned_dump_group(process)
        raise
    finally:
        process.stdout.close()
        process.stderr.close()


def bytelevel_alphabet():
    """Inverse of the GPT-2/Rust tokenizers ByteLevel byte-to-Unicode map."""
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapped = visible.copy()
    extra = 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            mapped.append(256 + extra)
            extra += 1
    return {chr(codepoint): byte for byte, codepoint in zip(visible, mapped)}


def prepare_incremental(tokenizer, tokenizer_path):
    """Enable only for a verified, strictly byte-level decoder.

    Other decoder pipelines can rewrite earlier decoded text. They retain the
    reference tokenizer.decode() path, performed once after generation.
    """
    with open(tokenizer_path, encoding="utf-8") as stream:
        config = json.load(stream)
    if (config.get("decoder") or {}).get("type") != "ByteLevel":
        return None
    alphabet = bytelevel_alphabet()
    special_ids = frozenset(
        item["id"] for item in config.get("added_tokens", []) if item.get("special")
    )
    # Check every token, once on startup. A mixed/raw Unicode vocab must use
    # the reference decoder; guessing how the decoder handles it is unsafe.
    vocabulary = tokenizer.get_vocab(with_added_tokens=True)
    if any(
        token_id not in special_ids and any(char not in alphabet for char in piece)
        for piece, token_id in vocabulary.items()
    ):
        return None
    return alphabet, special_ids


class IncrementalByteLevel:
    """Decode a token stream with stable UTF-8 output and bounded pending bytes."""

    def __init__(self, tokenizer, alphabet, special_ids):
        self.tokenizer = tokenizer
        self.alphabet = alphabet
        self.special_ids = special_ids
        self.utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id):
        token_id = int(token_id)
        if token_id in self.special_ids:
            return ""
        piece = self.tokenizer.id_to_token(token_id)
        if piece is None:
            return ""  # Reference tokenizers.decode skips IDs absent from vocab.
        return self.utf8.decode(bytes(self.alphabet[char] for char in piece), final=False)

    def finish(self):
        return self.utf8.decode(b"", final=True)


def send(value):
    sys.stdout.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gguf-dump", required=True)
    args = parser.parse_args()

    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(args.tokenizer)
        streaming_config = prepare_incremental(tokenizer, args.tokenizer)
        template_text = load_gguf_chat_template(args.gguf_dump, args.model)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

        def raise_exception(message):
            raise ValueError(message)

        env.globals["raise_exception"] = raise_exception
        template = env.from_string(template_text)
    except Exception as exc:
        send({"error": str(exc)})
        return 1

    streams = {}
    send({"ready": True, "incremental": streaming_config is not None})
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if req.get("op") == "encode":
                render_args = {
                    "messages": req["messages"],
                    "add_generation_prompt": True,
                    "enable_thinking": req.get("thinking", True),
                }
                if req.get("tools"):
                    render_args["tools"] = req["tools"]
                prompt = template.render(**render_args)
                result = {"ids": tokenizer.encode(prompt, add_special_tokens=False).ids}
            elif req.get("op") == "decode":
                result = {"text": tokenizer.decode(req["ids"], skip_special_tokens=True)}
            elif req.get("op") == "stream_start":
                if streaming_config is None:
                    raise ValueError("incremental decoding unavailable for this tokenizer")
                stream_id = req["id"]
                if stream_id in streams:
                    raise ValueError("stream already exists")
                streams[stream_id] = IncrementalByteLevel(
                    tokenizer, streaming_config[0], streaming_config[1]
                )
                result = {"started": True}
            elif req.get("op") == "stream_push":
                result = {"delta": streams[req["id"]].push(req["token"])}
            elif req.get("op") == "stream_finish":
                result = {"tail": streams.pop(req["id"]).finish()}
            elif req.get("op") == "stream_abort":
                streams.pop(req["id"], None)
                result = {"aborted": True}
            else:
                raise ValueError("unknown tokenizer operation")
            send(result)
        except Exception as exc:
            send({"error": str(exc)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
