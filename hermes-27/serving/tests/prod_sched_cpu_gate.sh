#!/usr/bin/env bash
# Offline CPU-only serving regression. It copies sources to an isolated /tmp
# build, links the actual ContinuousScheduler, and never touches CUDA/GPUs.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$HERE/../.." && pwd)"
SCRATCH="${HERMES_CPU_SCRATCH:-/tmp/hermes27-prod-sched-cpu}"
VENDOR="${HERMES_CPP_HTTPLIB_ROOT:-/opt/hermes/src/llama-cpp-turboquant/vendor/cpp-httplib}"
TOKENIZER="${HERMES_TEST_TOKENIZER:-/opt/hermes/models/Qwen3.8-27B-Uncensored-EXL3-3.07bpw/tokenizer.json}"
PYTHON="${HERMES_TEST_PYTHON:-/opt/hermes/runtimes/exllamav3-venv/bin/python}"
TOOL_MODEL="${HERMES_TEST_TOOL_MODEL:-/home/matteo/hermes-27/models/Qwen3.8-27B-Uncensored-NVFP4-MTP.gguf}"

mkdir -p "$SCRATCH/build" "$SCRATCH/serving/tests"
cp "$ROOT/serving/server.cpp" "$SCRATCH/server.cpp"
cp "$ROOT/serving/tokenizer_bridge.py" "$SCRATCH/serving/tokenizer_bridge.py"
cp "$ROOT/serving/tool_calls.hpp" "$SCRATCH/tool_calls.hpp"
cp "$ROOT/distributed/pp2_fwd.hpp" "$ROOT/distributed/pp2_batch.hpp" \
   "$ROOT/distributed/sampling.hpp" "$SCRATCH/"
cp "$ROOT/distributed/pp2_batch.cu" "$SCRATCH/pp2_batch.cu"
cp "$HERE/prod_sched_mock_pp2.cpp" "$SCRATCH/serving/tests/"
cp "$HERE/prod_sched_launcher.py" "$HERE/prod_sched_state_test.py" \
   "$HERE/prod_sched_prefill_test.py" "$HERE/prod_sched_parallel_test.py" \
   "$HERE/prod_sched_chunked_test.py" "$HERE/prod_sched_ready_test.py" \
   "$HERE/prod_sched_ready_callback_test.py" \
   "$HERE/test_scheduler_poison_readiness_cpu.py" \
   "$HERE/test_tokenizer_write_deadline_cpu.py" \
   "$HERE/prod_sched_sliding_test.py" \
   "$HERE/prod_sched_tool_calls_test.py" \
   "$HERE/test_production_http.py" "$HERE/test_stream_mock_http.py" \
   "$HERE/test_bytelevel_stream.py" "$SCRATCH/serving/tests/"
cp "$HERE/mock_gguf_dump.py" "$SCRATCH/gguf_dump_fake.py"
chmod 700 "$SCRATCH/gguf_dump_fake.py" "$SCRATCH/serving/tests/prod_sched_launcher.py"
touch "$SCRATCH/fake.gguf"

echo "Building real server.cpp + real pp2_batch.cu against fake CPU PP2"
g++ -std=c++20 -O0 -pthread -DHERMES_ADMISSION_CPU_ONLY -x c++ \
    -I"$SCRATCH" -I"$VENDOR" -I"$(dirname "$VENDOR")" \
    "$SCRATCH/server.cpp" "$SCRATCH/serving/tests/prod_sched_mock_pp2.cpp" \
    "$SCRATCH/pp2_batch.cu" "$VENDOR/httplib.cpp" \
    -o "$SCRATCH/build/hermes_server"

echo "Building CPU-only gguf_dump for real GGUF template contract"
g++ -std=c++20 -O2 -I"$ROOT/model/include" \
    "$ROOT/tools/gguf_dump.cpp" "$ROOT/model/src/gguf.cpp" \
    -o "$SCRATCH/build/gguf_dump"

COMMON=(--model "$SCRATCH/fake.gguf" --gguf-dump "$SCRATCH/gguf_dump_fake.py"
        --tokenizer "$TOKENIZER" --python "$PYTHON")

echo "Legacy default HTTP contract (expected 20/20)"
"$PYTHON" "$SCRATCH/serving/tests/test_production_http.py" \
    --server "$SCRATCH/build/hermes_server" "${COMMON[@]}" --slow-reader

echo "Continuous opt-in HTTP contract (expected 20/20)"
HERMES_TEST_SERVER_BIN="$SCRATCH/build/hermes_server" \
    "$PYTHON" "$SCRATCH/serving/tests/test_production_http.py" \
    --server "$SCRATCH/serving/tests/prod_sched_launcher.py" "${COMMON[@]}" --slow-reader

echo "Continuous PP2 state ownership and cancellation (expected 7/7)"
"$PYTHON" "$SCRATCH/serving/tests/prod_sched_state_test.py" \
    --server "$SCRATCH/build/hermes_server" "${COMMON[@]}"

echo "Raw seeded opt-in prefill: legacy + continuous, T1/11/64/65 (expected 11/11)"
"$PYTHON" "$SCRATCH/serving/tests/prod_sched_prefill_test.py" \
    --server "$SCRATCH/build/hermes_server" "${COMMON[@]}"

echo "Experimental legacy chunked seed: T64/65/129/8192, SSE, fallback + fail-closed (expected 7/7)"
"$PYTHON" "$SCRATCH/serving/tests/prod_sched_chunked_test.py" \
    --server "$SCRATCH/build/hermes_server" "${COMMON[@]}"

echo "Strict parallel-step admission + HTTP ownership (expected 2/2)"
"$PYTHON" "$SCRATCH/serving/tests/prod_sched_parallel_test.py" \
    --server "$SCRATCH/build/hermes_server" "${COMMON[@]}"

echo "Strict ready-completion startup, SSE/nonstream, and terminal fault recovery (expected 6/6)"
"$PYTHON" "$SCRATCH/serving/tests/prod_sched_ready_test.py" \
    --server "$SCRATCH/build/hermes_server" "${COMMON[@]}"

echo "Strict ready callback delivery CPU HTTP, Unicode SSE, stop/cancel and fault isolation (expected 7/7)"
"$PYTHON" "$SCRATCH/serving/tests/prod_sched_ready_callback_test.py" \
    --server "$SCRATCH/build/hermes_server" "${COMMON[@]}"

echo "Fatal ready-pump poisoned /health, metrics and 503 admission (expected 1/1)"
"$PYTHON" "$SCRATCH/serving/tests/test_scheduler_poison_readiness_cpu.py" \
    --server "$SCRATCH/build/hermes_server" "${COMMON[@]}"

echo "Strict sliding-KV HTTP wrap, ownership, and startup guard (expected 5/5)"
"$PYTHON" "$SCRATCH/serving/tests/prod_sched_sliding_test.py" \
    --server "$SCRATCH/build/hermes_server" "${COMMON[@]}"

echo "Continuous SSE Unicode parity (expected 9/9 scenarios)"
HERMES_TEST_SERVER_BIN="$SCRATCH/build/hermes_server" \
    "$PYTHON" "$SCRATCH/serving/tests/test_stream_mock_http.py" \
    --server "$SCRATCH/serving/tests/prod_sched_launcher.py" "${COMMON[@]}"

echo "Real tokenizer parity (expected 5/5)"
HERMES_TEST_TOKENIZER="$TOKENIZER" \
    "$PYTHON" "$SCRATCH/serving/tests/test_bytelevel_stream.py" -v

echo "Tokenizer nonblocking write timeout and bounded shutdown (2 mandatory PASS, 1 optional baseline SKIP)"
"$PYTHON" "$SCRATCH/serving/tests/test_tokenizer_write_deadline_cpu.py" \
    --server "$SCRATCH/build/hermes_server"

echo "Real GGUF tool calls, history, SSE, validation and legacy text (CPU mock; no inference)"
"$PYTHON" "$SCRATCH/serving/tests/prod_sched_tool_calls_test.py" \
    --server "$SCRATCH/build/hermes_server" --model "$TOOL_MODEL" \
    --gguf-dump "$SCRATCH/build/gguf_dump" --tokenizer "$TOKENIZER" --python "$PYTHON"

echo "All CPU-only gates passed. No GPUs or live services used."
