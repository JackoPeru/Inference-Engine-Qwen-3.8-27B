# HERMES-27 — N=64 concurrent tokenizer-stall admission CPU regression

**2026-11-14. Test-only ownership.** Status: **NEW reusable test authored; Windows source-only negative tests 4/4 PASS; Linux opt-in CPU mock runtime NOT executed by this worker.** GPU correctness, throughput, latency and production deployment remain **NO-GO**. No production files, existing tests, CMake, Git, GPU, SSH, network services or pre-existing processes were changed.

## Reported independent integration datum (not this worker's proof)

Prime reported an earlier **one-off** run against an isolated Linux `HERMES_ADMISSION_CPU_ONLY` executable linked from the actual P1-A/P1-B `serving/server.cpp` and fake PP2 backend: **64 simultaneous POSTs, each with a 360,000-byte user message, all HTTP 503 in approximately 0.505 s, no false 200**. The prime-provided log locator is `/tmp/h27-integration-d680-tokenizer-20261114/reports/test-results/tokenizer-n64-adversarial.log`. This worker did **not** open/validate that log: no SSH/network was authorized. Its runtime numbers must not be silently applied to a subsequently rebuilt source or interpreted as physical GPU latency/performance.

## New exclusively owned regression

`serving/tests/test_tokenizer_64_worker_admission_cpu.py` SHA256 **`6eaf31c0e32ab49b14f07615745ada856cf31baa3339eeaccf9f0b34e46af7dd`**. Requires Python 3.11+ stdlib. Reuses unchanged public test helpers `LocalMockServer`, `assert_cpu_mock`, `post` and `LOCAL_HTTP` imported from `serving/tests/test_tokenizer_transaction_deadline_cpu.py`; does not duplicate the C++ fake server build or change the shared fixture. The latter helper was concurrently being edited by another worker, so no helper SHA is represented as a stable published freeze for this task.

**Default invocation performs only source-only tests.** `--server` must be explicitly supplied to activate the Linux runtime tests; `setUpClass` rejects Windows or missing `/proc`, and the existing `assert_cpu_mock` checks the ELF magic, fake backend evidence (`FAKE_TRACE_FILE`, `FAKE_IDS`, `FAKE_INIT_FAIL`) and CPU-only tokenizer timeout symbol before the binary is executed. Requests use `LOCAL_HTTP` with proxies disabled and `LocalMockServer` forces `127.0.0.1`, ephemeral port `0`, new disposable process session and fake tokenizer. **The runtime option must never receive a real CUDA binary.**

### Mandatory runtime scenario — 64 fail-closed admissions

1. Start the isolated CPU mock with the existing `blocked-write` synthetic tokenizer. Check `/health` is HTTP 200 `ready:true` and obtain baseline `/metrics` counters. `LocalMockServer` supplies the CPU-test-only 250 ms tokenizer transaction deadline; production timeout remains unchanged.
2. Start **64 actual Python worker threads** with a common `threading.Barrier(64)`, each calling the existing `post(url, 360_000)`. This produces JSON bodies slightly above 360 kB and below the server's 1 MiB limit, sufficient to saturate ordinary Linux helper stdin pipes. Requests have the existing **6-second** HTTP timeout, plus a **9-second** per-future gate. The **10-second** total upper bound is a CPU-test *safety bound*, **not** a latency/performance acceptance threshold.
3. Require exactly 64 well-formed HTTP responses; **every** response must be **503** with `error.type=server_error` and `error.code=tokenizer_unavailable`. A single HTTP 200/429, success `choices` payload, missing response, malformed JSON, incorrect error or transport hang is a **FAIL**. Count and response parsing are asserted separately; exceptions are not hidden or converted to 503.
4. Poll `/metrics` until `hermes_requests_total` and `hermes_requests_rejected_total` increase by 64; neither `accepted` nor `completed` increases. Require both `hermes_requests_active` and `hermes_requests_queued` to settle to zero within 4 s. `/health` must remain healthy because tokenizer failure alone does not poison the inference backend.
5. Send **SIGTERM** to only the private server process. Require exit code 0 within 6 s, then scan Linux `/proc/*/stat` for **live** (non-zombie) members of the private process group; require zero. The existing fixture cleanup has bounded group-only SIGTERM/SIGKILL escalation if abnormal. This does not inspect or signal any production process.

### Second runtime scenario — recovery and subsequent healthy completion

Uses **the same `LocalMockServer`** but replaces only its *temporary test stub* (not a production/owned source) with a tokenizer implementing the original `ready`/`encode`/`decode` JSON protocol. The stub prints `ready` and waits **without consuming stdin** until the test creates a marker in its own temporary directory. The first 64 admissions must return identical 503 receipts and drained counters. The test then enables reading and posts a **second healthy request** (1-byte user content), requiring HTTP 200, a normal `choices[0].finish_reason=length`, `/health` ready, exactly one accepted/completed count increment, no extra rejection and clean SIGTERM/reaped process group. If the independently rebuilt CPU mock does not support recovery after a failed tokenization transaction, report that **actual incompatibility/failure**, not an invented PASS; only prime may reconcile production behavior.

### Source-only negative tests

Four tests check the exact `N_WORKERS=64` and `PROMPT_BYTES=360_000`, body bound, CPU-only ELF/host/timeout fixtures and loopback/proxy constraints. The fail-closed validator rejects mutated examples with **0/63/65** responses, one injected **HTTP 200**, **429**, 503 carrying `choices`, wrong error code, wrong error type, invalid JSON or non-object body. This proves the acceptance logic detects those negative fixtures; it **does not** prove the C++ engine's real scheduling behavior.

## Actual Windows execution result and source identity

Executed on the shared Windows workspace using **Python 3.11.15**:

```text
test_helper_is_opt_in_cpu_mock_and_bounded_body ... ok
test_negative_false_success_and_wrong_errors_cannot_pass ... ok
test_negative_wrong_count_cannot_pass ... ok
test_runtime_stays_opt_in_and_explicit_cpu_only ... ok
setUpClass (N64AdmissionRuntime) ... skipped 'source-only: supply explicit --server CPU mock ELF on Linux'
Ran 4 tests in 0.010s
OK (skipped=1)
```

The existing helper and prime-owned `server.cpp` changed independently during this test-only work; no source hashes for those paths are promoted to pinned runtime provenance here. They must be frozen and checked by prime together with the Linux CPU executable when running the test. The new test file is the only created source artifact, plus this report.

Run **source-only** (Windows/Linux, no server):

```bash
python3 -B serving/tests/test_tokenizer_64_worker_admission_cpu.py
```

Run **runtime explicitly on Linux CPU-only sandbox** with current prime-produced fake PP2 binary:

```bash
python3 -B serving/tests/test_tokenizer_64_worker_admission_cpu.py \
  --server /tmp/h27-isolated-cpu/build/hermes_server
```

Expected: four source-only **PASS**, two runtime **PASS** and no skipped runtime class when `--server` is provided. Neither runtime case has been executed by this worker. Prime must additionally rerun the C++ host SIGTERM-SSE regression and CUDA 12.8 integration; those gates remain independent of this CPU fixture.
