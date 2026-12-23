# HERMES-27 — integrated P1/P2 CPU + CUDA12.8 acceptance, 2026-11-14

**Release verdict: NO-GO.** This report describes a candidate from the
published clean Git baseline `d680efc44ff45822fe18b45176ab447328b248c4`.
The integration is **CPU/offline + genuine CUDA compilation/device-link only**.
No GPU model upload, GPU inference, physical throughput benchmark, live-service
change, Tailscale/ingress mutation or deployment cutover was performed.

## Scope and independent provenance

The source candidate was overlaid on an independent `git archive` at
`/tmp/h27-integrated-p1p2-d680-20261114/hermes-27`, not on the running
`/home/matteo/hermes-27` installation. The clean checkout remained
`/home/matteo/hermes-27-gh`. All changed files are text/source/tests/reports;
the model, GGUF, activation captures, GPU build artifacts and secrets are not
publication inputs.

| Source / test | SHA256 |
|---|---|
| `distributed/pp2_fwd.cu` | `31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d` |
| `distributed/pp2_fwd.hpp` | `e9d534baca01031a8469db453b13db8f922356a6ad341c46b5d46f7dea4bf0cd` |
| `distributed/pp2_batch.cu` | `65e1bf7fd7703d02e56b0f1c3204a13901ad5d8da853dbd5ebfba42146c0b993` |
| `distributed/pp2_batch.hpp` | `d6824c57ee20d0dd9c439247771d69c1734531a393a68f9b3bd1ebff788e40dc` |
| `serving/server.cpp` | `7da8107d148f8b5aecd1fce1826bef0da4bbe3fd3761736da2254f44b21e04fb` |
| `serving/tokenizer_bridge.py` | `ec880747272ec6f7f9bc4178f1aeaecfa35c7cbb0e69e25b521f42c55870ab7a` |
| `serving/tests/test_production_http.py` | `3118edf58825dfa14aa2b0b8764abdd50b57db48523347c199aed8cc2f07f7ae` |
| `CMakeLists.txt` | `271b63c6c5e68721005cc7c80b4ad84bfa7675839658a662d71920046fba6de4` |

The final CMake source gate distinguishes **exact, separately pinned**
`d680efc` PP2 forward bytes from the new last-logits forward bytes. It
registers the original post-FFN source test only for the old version, the new
3+3-marker source compatibility plus adapter/source tests only for the new
version, and rejects an unknown forward SHA at configure time. Python is
required for the host-source checks. The original source-to-binary numerical
oracle admission rules were **not modified**.

## Implemented, bounded changes

1. Tokenizer C++ has one monotonic 15-second whole-operation budget including
   mutex acquisition, nonblocking writer, reader, restart/retry and bounded
   direct-child cleanup. The CPU-only short deadline is compile-fenced.
   Shutdown-driven SSE cancellation emits the existing `cancelled` terminal
   frame and a single `[DONE]` without starting a fresh tokenizer operation;
   ordinary transport/decoder faults remain errors.
2. Python tokenizer GGUF template discovery uses a 10-second total deadline,
   bounded stdout/stderr, a private child session/group and SIGTERM-first
   cleanup, with SIGKILL only as final escalation. It cannot contain descendants
   that deliberately escape to another process group.
3. Ready-callback scheduler retains a closed request-ID fence until terminal
   event post and callback acknowledgments both finish. It prevents a stale
   terminal event from being delivered as the next generation of the same ID.
   Shutdown uses a fixed 48-entry shared-pointer snapshot, not a potentially
   throwing dynamic vector in destructor cleanup.
4. New explicit PP2 seeded prefill API creates only the final token's
   `248320` FP32 logits while retaining the entire T-token recurrent/KV
   state. The existing continuous `--batched-prefill` opt-in uses it for
   T=1..64, never as an implicit multiuser GPU batch. The old full-T public API
   is unchanged. Experimental BF16 quality mode remains rejected for last-only.
   For T64, the output-head buffer size decreases from 63,569,920 to 993,280
   bytes **by source geometry only**; this is not measured speedup.
5. The HTTP CPU slow-reader test now checks that both backpressure cancellation
   and active-request drain become observable within the existing bounded poll.
   The previous check incorrectly assumed two independently updated counters
   were atomic in a single `/metrics` snapshot. The guard is stricter about
   eventual cleanup and still fails if the request remains active.

## Verifications actually executed

| Isolated CPU or compile-only gate | Observed result |
|---|---|
| `test_tokenizer_dump_timeout_cpu.py` | **9/9 PASS**; real Python module with synthetic child/descendant fixtures |
| `test_tokenizer_transaction_deadline_cpu.py --server <CPU mock ELF>` | **14/14 PASS**; real C++ serving source linked against fake PP2, shutdown SSE included |
| `test_tokenizer_64_worker_admission_cpu.py --server <CPU mock ELF>` | **6/6 PASS**; 64 blocked concurrent clients all fail 503, recovery and drain |
| `test_prefill_last_logits_source_cpu.py` | **PASS**, source=78, T1/T3/T64 geometry and 25 mutants |
| `test_prefill_last_logits_adapter_cpu.py` | **5/5 PASS**, actual PP2 adapter compiled/extracted against fake PP2 and scheduler mock |
| Callback retire/shutdown GCC UBSan fixture | **101 assertions PASS** |
| Callback retire/shutdown GCC ASan+UBSan, leak detection enabled | **101 assertions PASS**, no sanitizer finding |
| Complete real-serving-source CPU mock built with GCC ASan+UBSan, tokenizer deadline/SSE regression | **14/14 PASS**, no sanitizer finding |
| Original `host_postffn_scratch_source_cpu`, untouched d680 source in separate archive | **1/1 PASS** |
| Versioned new `host_postffn_lastlogits_versioned_source_cpu` | **1/1 PASS**, strict new 3+3 marker source-only proof |
| Scoped host/CLI `ctest` with full integrated source | **18/18 PASS** |
| Complete `serving/tests/prod_sched_cpu_gate.sh` | **PASS**: legacy/continuous HTTP, UTF-8 SSE, cancellation, callback, seed/chunked/long-context mock and tokenizer; one expected legacy RED-binary test SKIP |
| Unknown CUDA forward source SHA, isolated CMake negative mutant | **REJECTED** at configuration, as required |
| CUDA 12.8.93, sm_120a, genuine `hermes_server` + `hermes_generate` full device-link | **PASS**, no GPU kernel launch |

CUDA binary SHA256 from the isolated build:

- `hermes_server`: `33d191ec3a19b9a847e8910d4ddbdcc9f99c48d5858c3890fdcdf74432be19ee`
- `hermes_generate`: `0d8ebe5adbb281a27270ced85ab25d72d0793611559ba0c22434cc24b4b5ff89`

The prior full HTTP run had an intermittent **1/19** failure in the legacy
slow-reader test: `hermes_stream_backpressure_total=1` and
`hermes_requests_cancelled_total=1`, while `hermes_requests_active=1`
in the same immediate snapshot. Eight isolated repeat executions of the old
test passed. After the bounded-poll test fix, the final **full integrated HTTP
suite passed**. This is a test-ordering correction, not a production-code
performance or resource-lifetime change.

Evidence is under the private isolated scratch `receipts/` logs. The CPU
serving binary is an intentionally fake-backend test artifact, not a deployable
model server and not a GPU benchmark. The CUDA binaries were not executed.

## Remain blocked — release NO-GO

- No independent full-model **12/12** comparison across all **248320** logits
  against the original GGUF/llama authentic two-token source-linked oracle.
  Missing real downstream captures, verified `z` stages, Q/K mapping and
  source→binary launch provenance. The old post-FFN numerical gate correctly
  rejects the new CUDA forward SHA; the new source-only proof cannot replace it.
- No physical aggregate throughput/TTFT/TPOT/p95/fairness N1/N2/N4/N8;
  no GPU inference, mixed-load OOM/cancel/recovery measurement or full-model
  performance improvement claim.
- No authentic CUDA T8192+ continuation parity using an identical windowed
  reference; CPU sliding-KV tests are not GPU certification.
- MTP K>1 remains **OFF**: no target-token verification batch, EOS/accept
  prefix handling, or atomic rollback of GPU0/GPU1 recurrent, convolution and
  overwritten KV ring states, nor SSE output rewind.
- No privileged issuer/durable antirollback store, physical all-ingress drain
  and authoritative two-GPU owner lease. Synthetic staging success remains
  `production_admissible=False`.
- No live deployment, routing or service changes. Cutover and GPU benchmarks
  require a separate independent physical owner grant and all release gates.

**Publication status** is tracked by the subsequent Git commit/push receipt;
this report is not itself evidence that any candidate was published.
