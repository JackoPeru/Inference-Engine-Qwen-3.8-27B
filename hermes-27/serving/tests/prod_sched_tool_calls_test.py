#!/usr/bin/env python3
"""CPU-only HTTP contract for Qwen's GGUF tool-call template.

The real server is linked to the deterministic CPU PP2 mock. Its scripted
tokens exercise HTTP encoding/decoding; this is not model inference.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from contextlib import contextmanager

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


PARSER = argparse.ArgumentParser()
for name in ("server", "model", "gguf-dump", "tokenizer", "python"):
    PARSER.add_argument("--" + name, required=True)
ARGS, REMAINING = PARSER.parse_known_args()

BRIDGE_PATH = Path(__file__).resolve().parents[1] / "tokenizer_bridge.py"
SPEC = importlib.util.spec_from_file_location("hermes_tokenizer_bridge", BRIDGE_PATH)
BRIDGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BRIDGE)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for one location.",
        "parameters": {
            "type": "object",
            "properties": {
                "days": {"type": ["string", "integer"]},
                "location": {"type": ["string", "null"]},
            },
            "required": ["location"],
        },
    },
}]
EOS = 248046


@contextmanager
def server(fake_ids, delay_ms=0, capture_messages=None, context=512):
    env = os.environ.copy()
    env["FAKE_IDS"] = ",".join(map(str, fake_ids))
    env["FAKE_STEP_MS"] = str(delay_ms)
    scratch = None
    server_bin = ARGS.server
    if capture_messages is not None:
        scratch = tempfile.TemporaryDirectory(prefix="h27-tool-result-order-")
        root = Path(scratch.name)
        (root / "build").mkdir()
        (root / "serving").mkdir()
        server_bin = root / "build" / "hermes_server"
        shutil.copy2(ARGS.server, server_bin)
        (root / "serving" / "tokenizer_bridge.py").write_text(
            "import importlib.util, json, os, sys\n"
            "spec = importlib.util.spec_from_file_location(\n"
            "    'hermes_tokenizer_bridge', os.environ['HERMES_TEST_REAL_BRIDGE'])\n"
            "bridge = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(bridge)\n"
            "class RecordingStdin:\n"
            "    def __init__(self, source): self.source = source\n"
            "    def __iter__(self): return self\n"
            "    def __next__(self):\n"
            "        line = next(self.source)\n"
            "        request = json.loads(line)\n"
            "        if request.get('op') == 'encode':\n"
            "            with open(os.environ['HERMES_TEST_CAPTURE_MESSAGES'], 'a', encoding='utf-8') as out:\n"
            "                out.write(json.dumps(request['messages'], ensure_ascii=False) + '\\n')\n"
            "        return line\n"
            "sys.stdin = RecordingStdin(sys.stdin)\n"
            "raise SystemExit(bridge.main())\n",
            encoding="utf-8",
        )
        env["HERMES_TEST_REAL_BRIDGE"] = str(BRIDGE_PATH)
        env["HERMES_TEST_CAPTURE_MESSAGES"] = str(capture_messages)
    proc = subprocess.Popen(
        [str(server_bin), "--model", ARGS.model, "--gguf-dump", ARGS.gguf_dump,
         "--tokenizer", ARGS.tokenizer, "--python", ARGS.python,
         "--port", "0", "--context", str(context)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        env=env, text=True, bufsize=1,
    )
    try:
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            line = proc.stderr.readline()
            if line.startswith("LISTEN "):
                yield line.split()[1]
                return
            if proc.poll() is not None:
                raise AssertionError(f"server startup failed: {line}")
        raise AssertionError("server startup timed out")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=7)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=4)
        proc.stderr.close()
        if scratch is not None:
            scratch.cleanup()


def request(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def request_stream_first(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    waiting = time.monotonic()
    with urllib.request.urlopen(req, timeout=30) as response:
        headers = dict(response.headers)
        role_line = response.readline()
        role_separator = response.readline()
        first_delta_line = response.readline()
        first_delta_seconds = time.monotonic() - waiting
        body = role_line + role_separator + first_delta_line + response.read()
        return response.status, headers, body, first_delta_seconds


def base_payload(messages=None, **kwargs):
    return {
        "model": "hermes-27",
        "messages": messages or [{"role": "user", "content": "What is weather in Rome?"}],
        "max_tokens": 96,
        "temperature": 0,
        **kwargs,
    }


class ToolCallsContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer.from_file(ARGS.tokenizer)
        template_text = BRIDGE.load_gguf_chat_template(ARGS.gguf_dump, ARGS.model)
        cls.assert_template = template_text
        for marker in ("<tool_call>", "<function=", "<parameter=", "</tool_call>", "<tool_response>"):
            if marker not in template_text:
                raise AssertionError(f"real GGUF template lacks {marker!r}")
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(message))
        cls.template = env.from_string(template_text)

    def scripted_ids(self, messages, tools, completion):
        rendered = self.template.render(
            messages=messages, tools=tools, add_generation_prompt=True,
            enable_thinking=True,
        )
        prompt_ids = self.tokenizer.encode(rendered, add_special_tokens=False).ids
        output_ids = self.tokenizer.encode(completion, add_special_tokens=False).ids
        decoded = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        self.assertEqual(decoded, completion)
        self.assertTrue(prompt_ids)
        start = len(prompt_ids) - 1
        ids = [1] * (start + len(output_ids) + 1)
        ids[start:start + len(output_ids)] = output_ids
        ids[start + len(output_ids)] = EOS
        return ids, len(prompt_ids), len(output_ids)

    def encoded_messages(self, messages, expected):
        fake_ids, _, _ = self.scripted_ids(expected, TOOLS, "Weather gathered.")
        with tempfile.TemporaryDirectory(prefix="h27-tool-result-capture-") as directory:
            capture = Path(directory) / "encoded-messages.jsonl"
            with server(fake_ids, capture_messages=capture, context=2048) as url:
                status, _, body = request(url, base_payload(messages, max_tokens=1, tools=TOOLS))
            self.assertEqual(status, 200, body)
            encoded = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(encoded), 1)
            return encoded[0]

    def assert_error(self, url, payload, code, param=None):
        status, _, body = request(url, payload)
        self.assertEqual(status, 400, body)
        error = json.loads(body)["error"]
        self.assertEqual(error["code"], code, body)
        if param is not None:
            self.assertEqual(error["param"], param, body)

    def test_json_tool_call_and_text_prefix(self):
        messages = [{"role": "user", "content": "What is weather in Rome?"}]
        payload = base_payload(messages, tools=TOOLS)
        generated = (
            "Checking the weather.\n\n"
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=days>\n3\n</parameter>\n"
            "<parameter=location>\nRome\n</parameter>\n"
            "</function>\n</tool_call>\n"
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=location>\nParis\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        fake_ids, _, _ = self.scripted_ids(messages, TOOLS, generated)
        with server(fake_ids) as url:
            status, _, body = request(url, payload)
        self.assertEqual(status, 200, body)
        response = json.loads(body)
        choice = response["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls", body)
        self.assertEqual(choice["message"]["content"], "Checking the weather.")
        call, second = choice["message"]["tool_calls"]
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "get_weather")
        self.assertEqual(json.loads(call["function"]["arguments"]),
                         {"days": 3, "location": "Rome"})
        self.assertNotEqual(call["id"], second["id"])
        self.assertEqual(json.loads(second["function"]["arguments"]), {"location": "Paris"})
        self.assertNotIn("<tool_call>", body.decode())

        no_prefix = (
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=location>\nRome\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        fake_ids, _, _ = self.scripted_ids(messages, TOOLS, no_prefix)
        with server(fake_ids) as url:
            status, _, body = request(url, payload)
        self.assertEqual(status, 200, body)
        no_prefix_choice = json.loads(body)["choices"][0]
        self.assertIsNone(no_prefix_choice["message"]["content"])
        self.assertEqual(no_prefix_choice["finish_reason"], "tool_calls")

    def test_union_string_fallback_and_typed_alternatives(self):
        messages = [{"role": "user", "content": "Weather in Zürich?"}]
        tools = [{"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {
                "days": {"type": ["string", "integer"]},
                "location": {"type": ["string", "null"]},
                "timezone": {"type": ["string", "null"]},
                "unit": {"type": ["string", "integer"]},
                "json_location": {"type": ["string", "null"]},
                "legacy": {"type": "string"},
                "freeform": {},
            }},
        }}]
        generated = (
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=location>\nZürich 🏙️\n</parameter>\n"
            "<parameter=days>\n7\n</parameter>\n"
            "<parameter=timezone>\nnull\n</parameter>\n"
            "<parameter=unit>\ntrue\n</parameter>\n"
            "<parameter=json_location>\n\"Rome\"\n</parameter>\n"
            "<parameter=legacy>\n123\n</parameter>\n"
            "<parameter=freeform>\ntrue\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        fake_ids, _, _ = self.scripted_ids(messages, tools, generated)
        with server(fake_ids, context=1024) as url:
            status, _, body = request(
                url, base_payload(messages, tools=tools, max_tokens=128))
        self.assertEqual(status, 200, body)
        choice = json.loads(body)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        args = json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {
            "location": "Zürich 🏙️", "days": 7, "timezone": None,
            "unit": "true", "json_location": "Rome", "legacy": "123",
            "freeform": True,
        })

    def test_union_without_string_rejects_raw_text(self):
        tools = [{"type": "function", "function": {
            "name": "strict_count",
            "parameters": {"type": "object", "properties": {
                "count": {"type": ["integer", "null"]},
            }},
        }}]
        messages = [{"role": "user", "content": "Count."}]
        generated = (
            "<tool_call>\n<function=strict_count>\n"
            "<parameter=count>\nseveral\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        fake_ids, _, _ = self.scripted_ids(messages, tools, generated)
        with server(fake_ids) as url:
            status, _, body = request(url, base_payload(messages, tools=tools))
        self.assertEqual(status, 500, body)
        self.assertEqual(json.loads(body)["error"]["code"], "inference_error")

    def test_assistant_tool_call_and_tool_result_history_round_trip(self):
        call = {
            "id": "call_previous",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"location":"Rome"}'},
        }
        messages = [
            {"role": "user", "content": "What is weather in Rome?"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_previous", "content": "21 C and sunny"},
        ]
        rendered_messages = [
            messages[0],
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_previous", "type": "function",
                "function": {"name": "get_weather", "arguments": {"location": "Rome"}},
            }]},
            {"role": "tool", "content": "21 C and sunny"},
        ]
        generated = "It is 21 C and sunny in Rome."
        payload = base_payload(messages, tools=TOOLS)
        fake_ids, _, _ = self.scripted_ids(rendered_messages, TOOLS, generated)
        with server(fake_ids) as url:
            status, _, body = request(url, payload)
        self.assertEqual(status, 200, body)
        choice = json.loads(body)["choices"][0]
        self.assertEqual(choice["message"]["content"], generated)
        self.assertEqual(choice["finish_reason"], "stop")

    def test_tool_results_follow_assistant_declaration_order(self):
        calls = [
            {"id": "call_rome", "type": "function", "function": {
                "name": "get_weather", "arguments": '{"location":"Rome"}',
            }},
            {"id": "call_oslo", "type": "function", "function": {
                "name": "get_weather", "arguments": '{"location":"Oslo"}',
            }},
        ]
        assistant = {"role": "assistant", "content": None, "tool_calls": calls}
        expected = [
            {"role": "user", "content": "Weather in Rome and Oslo?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": call["id"], "type": "function", "function": {
                    "name": "get_weather", "arguments": json.loads(call["function"]["arguments"]),
                }} for call in calls
            ]},
            {"role": "tool", "content": "Rome payload unchanged"},
            {"role": "tool", "content": "Oslo payload unchanged"},
        ]
        result_rome = {"role": "tool", "tool_call_id": "call_rome",
                       "content": "Rome payload unchanged"}
        result_oslo = {"role": "tool", "tool_call_id": "call_oslo",
                       "content": "Oslo payload unchanged"}
        self.assertEqual(self.encoded_messages(
            [expected[0], assistant, result_oslo, result_rome], expected), expected)
        self.assertEqual(self.encoded_messages(
            [expected[0], assistant, result_rome, result_oslo], expected), expected)

    def test_tool_result_order_is_per_turn_and_partial_calls_remain_valid(self):
        def call(call_id, location):
            return {"id": call_id, "type": "function", "function": {
                "name": "get_weather", "arguments": json.dumps({"location": location}),
            }}

        first_calls = [call("call_paris", "Paris"), call("call_tokyo", "Tokyo")]
        second_calls = [call("call_rome", "Rome"), call("call_london", "London")]

        def normalized_assistant(calls):
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": item["id"], "type": "function", "function": {
                    "name": "get_weather", "arguments": json.loads(item["function"]["arguments"]),
                }} for item in calls
            ]}

        first_user = {"role": "user", "content": "Weather in Paris and Tokyo?"}
        second_user = {"role": "user", "content": "What about Rome?"}
        third_user = {"role": "user", "content": "One more forecast."}
        expected = [
            first_user,
            normalized_assistant(first_calls),
            {"role": "tool", "content": "Paris payload"},
            {"role": "tool", "content": "Tokyo payload"},
            second_user,
            normalized_assistant(second_calls),
            {"role": "tool", "content": "Rome partial payload"},
            third_user,
            normalized_assistant([call("call_oslo", "Oslo")]),
        ]
        messages = [
            first_user,
            {"role": "assistant", "content": None, "tool_calls": first_calls},
            {"role": "tool", "tool_call_id": "call_tokyo", "content": "Tokyo payload"},
            {"role": "tool", "tool_call_id": "call_paris", "content": "Paris payload"},
            second_user,
            {"role": "assistant", "content": None, "tool_calls": second_calls},
            {"role": "tool", "tool_call_id": "call_rome", "content": "Rome partial payload"},
            third_user,
            {"role": "assistant", "content": None, "tool_calls": [call("call_oslo", "Oslo")]},
        ]
        self.assertEqual(self.encoded_messages(messages, expected), expected)

    def test_stream_buffers_tool_syntax_and_emits_openai_tool_delta(self):
        messages = [{"role": "user", "content": "What is weather in Rome?"}]
        payload = base_payload(messages, tools=TOOLS, stream=True,
                               stream_options={"include_usage": True})
        generated = (
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=location>\nRome\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        fake_ids, prompt_tokens, output_tokens = self.scripted_ids(messages, TOOLS, generated)
        step_delay_ms = 30
        with server(fake_ids, delay_ms=step_delay_ms) as url:
            status, headers, body, first_delta_seconds = request_stream_first(url, payload)
        self.assertEqual(status, 200, body)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))
        minimum_buffered_seconds = (
            (prompt_tokens + output_tokens - 1) * step_delay_ms / 1000.0 - 0.25
        )
        self.assertGreaterEqual(
            first_delta_seconds, minimum_buffered_seconds,
            f"tool-aware SSE data arrived before the scripted completion was buffered: "
            f"first_delta={first_delta_seconds:.3f}s expected>={minimum_buffered_seconds:.3f}s "
            f"prompt={prompt_tokens} output={output_tokens} body={body!r}",
        )
        self.assertNotIn(b"<tool_call>", body)
        events = []
        done = 0
        for block in body.decode().split("\n\n"):
            if not block:
                continue
            self.assertTrue(block.startswith("data: "), block)
            value = block[6:]
            if value == "[DONE]":
                done += 1
            else:
                events.append(json.loads(value))
        chunks = [event for event in events if event.get("choices")]
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant"})
        role_deltas = [choice["delta"] for event in chunks for choice in event["choices"]
                       if choice["delta"] == {"role": "assistant"}]
        self.assertEqual(len(role_deltas), 1, body.decode())
        tool_deltas = [choice["delta"]["tool_calls"]
                       for event in chunks for choice in event["choices"]
                       if "tool_calls" in choice["delta"]]
        self.assertEqual(len(tool_deltas), 1, body.decode())
        tool_delta = tool_deltas[0]
        self.assertEqual(tool_delta[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tool_delta[0]["function"]["arguments"]),
                         {"location": "Rome"})
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(events[-1]["usage"]["completion_tokens"], len(
            self.tokenizer.encode(generated, add_special_tokens=False).ids
        ) + 1)
        self.assertEqual(done, 1)

    def test_tools_allow_normal_text_and_legacy_requests_remain_text(self):
        messages = [{"role": "user", "content": "Say hello."}]
        generated = "Hello."
        fake_ids, _, _ = self.scripted_ids(messages, TOOLS, generated)
        with server(fake_ids) as url:
            status, _, body = request(url, base_payload(messages, tools=TOOLS))
        self.assertEqual(status, 200, body)
        choice = json.loads(body)["choices"][0]
        self.assertEqual(choice["message"]["content"], generated)
        self.assertEqual(choice["finish_reason"], "stop")

        fake_ids, _, _ = self.scripted_ids(messages, [], generated)
        with server(fake_ids) as url:
            status, _, body = request(url, base_payload(messages))
        self.assertEqual(status, 200, body)
        response = json.loads(body)
        self.assertEqual(response["choices"][0]["message"], {"role": "assistant", "content": generated})
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", response["choices"][0]["message"])

    def test_unsupported_tool_options_and_invalid_tool_history(self):
        with server([EOS]) as url:
            self.assert_error(url, base_payload(tools="not-an-array"), "invalid_type", "tools")
            self.assert_error(url, base_payload(tools=[{
                "type": "function", "function": {"name": "get_weather", "strict": True},
            }]), "unsupported_parameter", "tools[0].function.strict")
            self.assert_error(url, base_payload(tool_choice="auto"), "unsupported_parameter", "tool_choice")
            self.assert_error(url, base_payload(response_format={"type": "json_object"}),
                              "unsupported_parameter", "response_format")
            bad_call = {"id": "call_bad", "type": "function", "function": {
                "name": "get_weather", "arguments": "not-json",
            }}
            self.assert_error(url, base_payload(messages=[{
                "role": "assistant", "content": None, "tool_calls": [bad_call],
            }], tools=TOOLS), "invalid_value", "messages.tool_calls")
            self.assert_error(url, base_payload(messages=[
                {"role": "user", "content": "weather"},
                {"role": "tool", "tool_call_id": "call_missing", "content": "21 C"},
            ], tools=TOOLS), "invalid_value", "messages.tool_call_id")
            calls = [
                {"id": "call_a", "type": "function", "function": {
                    "name": "get_weather", "arguments": '{"location":"Rome"}',
                }},
                {"id": "call_b", "type": "function", "function": {
                    "name": "get_weather", "arguments": '{"location":"Oslo"}',
                }},
            ]
            assistant = {"role": "assistant", "content": None, "tool_calls": calls}
            self.assert_error(url, base_payload(messages=[
                assistant,
                {"role": "tool", "tool_call_id": "call_a", "content": "first"},
                {"role": "user", "content": "intervening turn"},
                {"role": "tool", "tool_call_id": "call_b", "content": "stale"},
            ], tools=TOOLS), "invalid_value", "messages.tool_call_id")
            self.assert_error(url, base_payload(messages=[
                assistant,
                {"role": "tool", "tool_call_id": "call_a", "content": "first"},
                {"role": "tool", "tool_call_id": "call_a", "content": "duplicate"},
            ], tools=TOOLS), "invalid_value", "messages.tool_call_id")

    def test_model_cannot_return_undeclared_function_as_tool_call(self):
        messages = [{"role": "user", "content": "What is weather in Rome?"}]
        generated = (
            "<tool_call>\n<function=run_shell>\n"
            "<parameter=command>\nwhoami\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        fake_ids, _, _ = self.scripted_ids(messages, TOOLS, generated)
        with server(fake_ids) as url:
            status, _, body = request(url, base_payload(messages, tools=TOOLS))
        self.assertEqual(status, 500, body)
        self.assertEqual(json.loads(body)["error"]["code"], "inference_error")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *REMAINING], verbosity=2)
