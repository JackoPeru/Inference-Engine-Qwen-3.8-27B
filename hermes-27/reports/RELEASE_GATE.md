# HERMES-27 — Independent Reliability Release Gate

**Scope:** target Qwen3.8-27B-Uncensored-NVFP4-MTP GGUF, HERMES PP2, two
RTX 5060 Ti 16 GiB, greedy token generation. **Test date:** 2026-11-13.
**Decision as implemented today: NO-GO for production.** Some checks are
demonstrably failing and other GPU/soak checks are not yet certified. A
successful selftest or HERMES-vs-HERMES trace comparison is **not** model
validation.

## Measured today, independently

| Gate | Status | Evidence |
|---|---|---|
| GGUF schema/model semantics | **PASS (CPU)** | Real GGUF metadata: 866 tensors, 448 NVFP4, vocab 248320, EOS 248046; GGUF `ssm_a` negative, Q/K `hh%16`; `gate_math_gguf.py` |
| llama.cpp C-API metadata import | **PASS (CPU; weights not loaded)** | Actual model, `--check-gguf-only`; verified arch qwen35, vocab and EOS, no kernels |
| Corrected block0 oracle | **PASS (CPU generation only)** | Independent GGUF NumPy calculation, no old E1 fixture; CUDA P1 hardware not implied |
| Exact context fixture construction | **PASS (CPU)** | Production template/tokenizer found token sequences of length **129, 1024, 8192**; no inference at those lengths yet |
| Standalone QA harness | **PASS (mock CPU)** | Six Python unittest cases cover HTTP/SSE, Unicode, N1/N2/N4/N8, metrics, full FP32 tampering and fail-closed reports |
| Server artifact parity | **FAIL — deployment regression** | Current source-built `gguf_dump --chat-template`: valid 8945-byte Jinja. Installed `/home/matteo/hermes-27/build/gguf_dump` emits 5546-byte metadata dump; tokenizer bridge rejects it as invalid template. Deploy gate returns NO_GO |
| Same-checkpoint independent llama.cpp full-logit comparison | **FAIL — numerical** | Real independent llama.cpp C API and real HERMES CLI each generated three 248320-element FP32 traces for the same 11 token IDs. All three greedy IDs matched, **all three FP32 traces exceeded threshold**: worst max_abs **0.56496239** (limit 0.20), worst RMSE **0.05635403** (limit 0.02). See detailed trace below |
| Same-checkpoint independent llama.cpp greedy tokens | **PASS (real hardware)** | **4 prompts × 3 greedy steps = 12/12 exact tokens**, including an EOS transition. Captures bound to real GGUF SHA256 `db17acbca53da5a7b0e861175b198cc6fd467865e99d1ad53d9dca584257a1a1` and exporter binaries via fresh per-file SHA256 manifests. This does not supersede FP32 FAIL |
| Batched prefill vs token-by-token decode (4 prompts) | **NOT RUN** | New `verify_release_prefill.py` calls the production `--verify-prefill` path and checks full 248320 logits with max abs ≤0.002; requires new GPU-exclusive approval |
| Real N1/N2/N4/N8 server workload in this QA suite | **NOT RUN** | Requires a fresh isolated server on the current binary; do not treat older performance tests as a substitute |
| Actual server Unicode/SSE/cancel/retry/auth | **NOT RUN** | Mock passed only. Live deploy cannot be certified with stale tokenizer helper |
| Memory-leak soak/long context | **NOT RUN** | Requires exclusive GPU and 8192-token request; expensive |
| EOS forced to first greedy ID | **NOT RUN** | Two independent HERMES CLI launches planned; no evidence yet |

### Real independent full-FP32 result (11-token Italian case)

Both programs used the **same actual GGUF** with path
`/home/matteo/hermes-27/models/Qwen3.8-27B-Uncensored-NVFP4-MTP.gguf`
and exact numeric input IDs:

```
6205,161421,303,220,17,1374,9911,1147,27053,6059,13
```

llama.cpp independent native C API: 64 decoder layers, GPU split across
GPU0/GPU1, `n_gpu_layers=80`, token-by-token input, FP32 output logits.
HERMES: `hermes_generate --dump-logits-dir`, also token-by-token input.
**The processes ran sequentially** (never two complete copies of the
checkpoint in VRAM together); both exited successfully with no service
disruption. Both produced greedy IDs `[271, 248068, 198]`.

| step | worst abs | RMSE | top-10 overlap | KL(llama ∥ HERMES) |
|---|---:|---:|---:|---:|
| 0 | 0.56496239 | 0.05351347 | 10/10 | 5.99e-5 |
| 1 | 0.23819351 | 0.04426458 | 9/10 | 1.19e-7 |
| 2 | 0.29322016 | 0.05635403 | 10/10 | 1.81e-4 |

CPU scalar HERMES and the current CLI matched exactly. Warp4 and packed head
variants exhibited similar deviation versus independent llama.cpp:

- llama vs HERMES scalar: worst abs 0.56496, worst RMSE 0.05635
- llama vs HERMES Warp4: worst abs 0.49401, worst RMSE 0.05623
- llama vs HERMES packed FP64-head: worst abs 0.55357, worst RMSE 0.05602

These numbers do **not** establish an optimization-induced precision
regression. They also do **not** establish acceptable accuracy. The strict
full-logit gate stays **FAIL** pending mathematical investigation, a
documented correction, or an explicit and independent numerical error budget
justified by the model's real-world quality.

Raw scratch evidence from this run:
`/tmp/h27-release-worker1-X3ZZUN/llama-live/` and
`/tmp/h27-release-worker1-X3ZZUN/hermes-live/`, with corresponding
`llama-live.jsonl` and `hermes-live.jsonl`. The data is **not**
stored as a permanent blessed golden and expires under the QA scripts.

### Expanded four-prompt independent result

One additional llama.cpp C-API run and one additional HERMES run produced
another nine raw FP32 outputs (English 13 IDs, Qwen chat-template 21 IDs,
short 4-ID prefix). Their twelve complete traces are available in
`/tmp/h27-release-worker1-X3ZZUN/{llama-all,hermes-all}/` with
corresponding `*-all.jsonl`, `llama-manifest.json` and
`hermes-manifest.json`. The provenance checker verified the **same SHA256
GGUF**, correct exporter binaries, exact prompt IDs, greedy continuation and
12 complete finite logits arrays. The independent full-logit comparison
completed with exit code **1** and wrote
`independent-fp32-result.json` with `passed: false`.

| prompt class | 3 greedy token IDs (llama = HERMES) | worst max abs | worst RMSE |
|---|---|---:|---:|
| Italian, 11 tokens | 271, 248068, 198 | 0.56496 | 0.05635 |
| English, 13 tokens | 271, 760, 8323 | 0.20275 | 0.04241 |
| Chat-template, 21 tokens | 66, 21817, **248046 (EOS)** | 0.32821 | 0.04277 |
| Short prefix, 4 tokens | 20, 173429, 58902 | 0.26328 | 0.05112 |

The independent greedy-only audit
`scripts/verify_release_independent.py --llama-manifest ... --hermes-manifest ...`
returned **PASS** with 12/12 matched, model SHA256 validated and actual
exporter binaries still present. All 12 numerical comparisons independently
returned **FAIL** (RMSE >0.02). They are **separate gates**, intentionally
not merged into a misleading overall PASS.

## 2026-11-16 CPU validation of context requests

In the frozen workspace snapshot `/tmp/h27-codex-audit.6lmRjt/src`, the
checkpoint's chat template and serving tokenizer bridge produced full token ID sequences
of lengths 128, 129, 1024, 8191 and 8192 with reasoning enabled and disabled.
The recorded UTF-8 inputs and ID vectors are in
`/tmp/h27-context-vocab-ready-Yh8dAv/ready-manifest.json` on the inference host.
The same directory contains `release-thinking.json` and
`release-no-thinking.json` for `verify_release_online.py --context-fixtures`.

The independent llama.cpp CPU C API loaded the vocabulary from the GGUF and
matched all 10 bridge vectors, totaling 35328 token IDs. The comparison used
`vocab_only=true`, `n_gpu_layers=0`, `add_special=false` and `parse_special=true`.
With `parse_special=false`, the 129-token reasoning input became 153 tokens
and its first ID changed.
The per-case hashes are in
`/tmp/h27-context-http-ready-df9mekx3/native-comparison.json`.

The production HTTP handler, current `gguf_dump` and real tokenizer bridge ran
on a loopback server linked to the CPU PP2 mock. The online context check passed
all six 129/1024/8192 requests with exact `usage.prompt_tokens` and one token in
each response. With sliding KV disabled, 8191 prompt tokens plus two generated
tokens returned HTTP 200 in both reasoning modes. At 8192 prompt tokens, two
requested tokens returned HTTP 400 `context_length_exceeded` before state
allocation. The mock recorded capacities `[129, 1024, 8192, 129, 1024, 8192,
8192, 8192]` and 35074 decode steps. See
`/tmp/h27-context-http-ready-df9mekx3/evidence.json` on the inference host.
The physical PP2 context and VRAM gates remain pending.

The frozen workspace snapshot differs byte for byte from the published
`d680efc44ff45822fe18b45176ab447328b248c4` in the server, tokenizer bridge,
PP2 forward code, scheduler and CMake configuration. The five files match
the Windows workspace by SHA-256. The context request and staged toolchain
evidence above applies to that frozen workspace snapshot. The manual PP2
tests explicitly marked as built from `d680efc` use the published source.

### Independent CPU inference at 129 tokens

The same 129-token reasoning-disabled fixture ran against the full GGUF on
llama.cpp CPU in two fresh contexts. Both runs used a context allocated at 256
tokens, the same four-thread CPU build, and mmap. The first submitted all 129
tokens in one batch. The second submitted 128 tokens, then the final token as
a decode step. Both generated greedy IDs `[40, 1044]`. The two top-10 sets
matched at each step, with differences across the complete vocabulary:

| Output step | Max absolute difference | RMSE |
|---|---:|---:|
| 0 | 0.22560263 | 0.03202515 |
| 1 | 0.16231728 | 0.03183446 |

The CPU reference is sensitive to how this prompt is batched. For the numerical
gate, both exporters must match the declared input and evaluation schedule.
This run did not execute PP2. Raw logits, exporter and comparison are in
`/tmp/h27-context129-cpu-rq9tnsf8/` on the inference host.

The server's experimental `--chunked-prefill` uses `64 + 64 + 1` for this
fixture. On llama.cpp CPU, a single `llama_decode` call with `n_ubatch=64` or
`n_ubatch=128` reproduced the two logit vectors from the explicit `128 + 1`
run byte for byte. Each of those vectors contains 248320 FP32 logits. Both
microbatch settings retained greedy IDs `[40, 1044]`. This reproduces the
earlier difference through internal batching alone, with the number of API
calls held fixed. Use `n_ubatch=64` for the independent reference when testing
that PP2 prefill schedule. The comparison and raw hashes are recorded in
`/tmp/h27-context129-microbatch-cpu-2iug2xlx/comparison.json`.

`tests/reliability_llama_logits.cpp` accepts `--prefill-chunk-tokens 64` to
submit consecutive chunks explicitly and logs each successful offset and
length on stderr. The option defaults to one token per prompt evaluation.
Generated continuations always use one token per decode step.
The CPU build processed the real fixture at offsets `0`, `64` and `128` with
sizes `64`, `64` and `1`. The two complete vocabulary vectors were byte
identical to the CPU reference with `n_ubatch=64`. Seven parser/metadata
checks passed. The legacy default produced byte-identical JSONL and logits
before and after the change on a separate two-token CPU prompt. Evidence is in
`/tmp/h27-export-chunk-parent-Tr084X9e/parent-evidence.json`. The same source
linked against the independent CUDA llama.cpp build as `after-cuda` in that
directory, SHA-256 `57fc9d2af6d5b0687c4caacf97100251bd252b48b379f2c522b25ef54252df85`.
The CUDA reference is built and pending execution.

The same CPU exporter evaluated the real 1024-token fixture as sixteen
64-token chunks. Its one output vector contained 248320 finite logits, with
greedy ID `40`. The prompt hash, chunk offsets and logit hash are in
`/tmp/h27-vocab-context1024-cpu-07y4pnyr/evidence.json`. The existing FP32
comparator passed both matched 129-token CPU vectors and rejected both
single-batch controls despite identical greedy IDs. That two-vector diagnostic
does not satisfy the 12-vector release gate.

The first 8192-token CPU attempt stopped during model load, before context
creation or the first prompt chunk. The host's full memory-pressure average
reached 13.8% and the harness terminated its own CPU process. No FP32 file was
emitted. The resource log and exit status are in
`/tmp/h27-vocab-context8192-cpu-cg9ye2xd/`. In the reference loader, eager mmap
prefetch enables `MAP_POPULATE` and `POSIX_MADV_WILLNEED`. A scratch-only CPU
build disabled that prefetch and passed the metadata check. It reached context
creation on a controlled 129-token fixture. The memory-pressure guard stopped
the first short attempt at 7.78%. A second 129-token attempt, started with
18.3 GiB available, completed in 60 seconds and reproduced both baseline
logit vectors byte for byte. It used the same `64 + 64 + 1` schedule. See
`/tmp/h27-noprefetch-129-recheck-7gwma4g2/evidence.json`. The 8192-token CPU
retry used this pinned build and allocated the full 8192-token context. It
completed 77 of 128 chunks (4928 tokens) before four successive samples over
3% full memory pressure stopped the CPU process. The peak full pressure was
4.47%. No final logit vector was written. Run status, chunk progress and
resource samples are in `/tmp/h27-noprefetch-context8192-xtp1xuw0/`.

A scratch-only CPU exporter saved the native llama.cpp session after 128 of
129 tokens. A fresh process loaded the state, validated the exact 128-token
prefix and evaluated only the final token. Both resulting vocabulary vectors
and the greedy JSONL matched the uninterrupted CPU run byte for byte.
The 165286974-byte session and proof are at
`/tmp/h27-cpu-resume-parent-proof-j_1gdb6g/evidence.json`. The 8192-token
segmented retry used the verified exporter in
`/tmp/h27-resumable-context8192-marwzpwp/`. It processed 192 tokens before
the host's full memory pressure reached 10.21%. The process stopped before
the first checkpoint, so there is no saved 8192-token session to resume.

A subsequent CPU run saved the first 64 tokens of that exact 8192-token
fixture in a native session with context capacity 8192. The state file's
token prefix and SHA-256 were verified. The guard refused to launch the
64-to-256 resume attempt when available RAM fell below its 16 GiB initial
floor. The checkpoint and the two status reports are in
`/tmp/h27-context8192-prefix64-jhfhYtsv/` and
`/tmp/h27-context8192-prefix256-ZecDKgvY/` on the inference host. No final
8192-token output vector exists yet.

The single-chunk 64-to-128 resume was attempted with a 12 GiB initial
RAM floor and an 8 GiB running floor. The initial 1% full-PSI guard stopped
it after 9.12 seconds at 1.05%. Using the earlier 3% pressure budget,
with one-second sampling, stopped a second attempt after 21.15 seconds
at 3.67%. Both processes terminated during native state loading, before
evaluating a new chunk or saving a new state. The original 64-token state
hash is unchanged. Status and resource logs are in
`/tmp/h27-context8192-prefix128-jmsnS3Hx/` and
`/tmp/h27-context8192-prefix128-budget3-NWQTSYjs/`.

PP2 from published commit `d680efc44ff45822fe18b45176ab447328b248c4` was
compiled with CUDA 12.8 for `sm_120a`
in `/tmp/h27-pp2-chunk-hardware-ready-j09XREQg/`. Both manual test executables
(`test_prefill_chunk_real` and `test_prefill_integration_real`) linked, and
the registered `prefill_chunk_cpu` test passed. `pins.sha256` records the
executables and sources. The manual tests remain separate from the llama.cpp
reference: they compare PP2's own prefill, recurrent state, KV and continuation
against its token-by-token decode. Physical execution is pending.

The manual chunk test also has a capture mode for independent comparisons.
Pass `--n=129 --chunk=64 --oracle=0 --prompt-ids=CSV
--dump-logits-dir=PRIVATE_EMPTY_DIR` and the explicit GGUF path. The mode writes
the complete final-prefill vector and, if capacity and EOS allow, the next
continuation vector. Stdout is a single JSONL record compatible with
`verify_release_logits.py manifest`. Capture exits `3` with `UNVERIFIED`.
For the paired llama.cpp capture, use the identical CSV, a chunk size of 64
and two generated tokens for the 129-token fixture. Compare fresh manifests
only after both processes exit. A different greedy path invalidates subsequent
steps for a same-history comparison.

The capture-mode build passed 19 independent host-mock checks covering input
rejection before upload, machine-readable stdout, EOS at either output,
continuation at the correct position, full context and non-finite logits.
The CUDA-linked capture executable is
`/tmp/h27-pp2-capture-parent-regjwsot/after-cuda` on the inference host,
SHA-256 `eae0741acb71d9fea7c36c85f9f8bebdf0e849cab884e20337911dd057dbc099`.
All PP2 results for these fixtures still require physical execution.

The physical pair plan for 129, 1024 and 8192 tokens is
`/tmp/h27-chunk-pair-plan-8pyz_4il/manual-pair-plan.json`. It pins the
checkpoint, exact bound input IDs, raw exporter binaries and llama CUDA
library. The CPU dry run paired a fresh PP2 mock capture with the previously
verified llama.cpp CPU trace. Both manifests validated the full checkpoint
hash, exact 129-token history and two complete vectors. The independent
comparator rejected the mock values despite identical greedy IDs. See
`/tmp/h27-chunk-pair-plan-8pyz_4il/dry-run-evidence.json`.

## 2026-11-16 CPU validation of the staged toolchain

The same source snapshot passed `production_deploy.check_build_contract` in
the release directory layout using the real `hermes_server` build, the
source-built `gguf_dump` and the sibling `tokenizer_bridge.py`.
`verify_release_deploy.py` independently passed all four checks, including
byte equality of the raw Jinja template and a Unicode tokenizer round trip.
Replacing only the staged dumper and its pinned digest with the legacy
artifact from `/home/matteo/hermes-27/build/gguf_dump` failed at the raw Jinja
check. Restoring the staged candidate passed again. The candidate and its
verified digests are in `/tmp/h27-deploy-contract-ready-s89s876o/` on the
inference host. The isolated check ran with CUDA hidden and zero service
operations. Production installation and cutover remain pending.

## 2026-11-17 staged `sm_120a` build from the workspace snapshot

The frozen workspace snapshot, identified by `source-pins.sha256`, compiled
with CUDA 12.8 for `sm_120a` in `/tmp/h27-server-sm120a-ready-bA0Qr2J0/`.
The native server and `gguf_dump` passed the staged build contract, including
the exact model template and Unicode tokenizer round trip. The server binary
SHA-256 is `55291b07746fc59fd564f3c5c436bedecb2be368905845cc0d8e1280292b7439`.

The chunk capture was relinked against the PP2 libraries from this same build.
Its SHA-256 is `d1e4dec4e0b4d84e70655ba92fe209c29519469327d0a97f4fdd9f6cc09d4d5f`.
`manual-pair-plan-current.json` pins both binaries and the reference artifacts
for the 129/1024/8192-token diagnostic on the inference host. Physical
execution remains pending.

The same workspace build now includes the standard `hermes_generate` binary
and the real prefill/continuation test. The CLI passed the three static
checks covering source invariants, actual GGUF semantics and all ten invalid
argument cases before upload. `manual-release-plan-current.json` pairs that
standard binary with the independent llama.cpp executable for the mandatory
four-prompt, twelve-vector comparison. It also records the matching
prefill-test binary for 2, 11 and 64 tokens. The Q8 experiment remains a
separate diagnostic since it uses a different build.

## 2026-11-17 Qwen tool-result history validation

The serving candidate normalizes each contiguous tool-result block to its
assistant's call declaration order before applying Qwen's chat template.
That template serializes result content without the call ID. The independent
loopback CPU check confirmed identical native token IDs for ordered and
reversed results, preserved the payloads across two assistant blocks, and
rejected duplicate or stale results before tokenization. Evidence is in
`/tmp/h27-tool-order-parent-Ub8vXQCt/order-evidence.json`.
The eight native-template mock tests and all 20 production HTTP mock tests
passed, including the separately invoked slow SSE reader test.
The updated `sm_120a` server passed the metadata and tokenizer build
contract, with plan and hashes at
`/tmp/h27-tool-order-native-yHwDcEmq/manual-release-plan-serving-current.json`.

## 2026-11-17 queued SSE disconnect validation

The server checks the client connection while a streaming request waits for
admission. On disconnect, the scheduler cancels and retires the job. If it
is still queued, cancellation frees its slot without opening PP2 state.
The CPU mock regression reproduced the retained queue slot in both legacy
and continuous modes, then passed with the fix. An independent loopback
probe measured queue reclamation at 109 ms and 93 ms respectively, checked
that the disconnected request never opened PP2 state, and received a
complete SSE response from a replacement request. All 21 HTTP contract
tests and all seven ready-callback tests passed with the CPU backend.
Logs are under `/tmp/h27-sse-admission-mock-P4HK75Bf/` on the inference host.

The updated `sm_120a` server built and passed the CPU toolchain contract.
The candidate and hashes are pinned in
`/tmp/h27-sse-admission-native-qLGj3N6d/manual-release-plan-serving-current.json`.
Physical inference and deployment remain pending.

## Release policy (fail-closed)

| Gate | Acceptance criteria | Impact |
|---|---|---|
| Identity | Source GGUF SHA256 identical across HERMES/llama exports; independent exporter binary hash and run ID recorded; trace IDs/history match | **Mandatory** |
| Model semantics | Independent llama.cpp C API 4 prompts × at least 3 generated steps; full logits all finite, argmax identical, max abs ≤0.20, RMSE ≤0.02 on every 248320-element output | **Mandatory** |
| Prefill/decode | `hermes_generate --verify-prefill` for <=64-token prompts and independent continuation at GDN+attention transitions; never use stale E1/E2 | **Mandatory** |
| Concurrency | Serial greedy baseline identical to N=1,2,4,8 simultaneous; repeat 2 times; responses, token counts and EOS/finish reason identical; no swapped states | **Mandatory** |
| API correctness | Eight UTF-8/Unicode/RTL/emoji inputs; SSE/non-SSE text byte-for-byte; exactly one SSE terminal event; cancellation, schema errors, 404, 400, 401, 429 and retry-after | **Mandatory** |
| EOS | Valid metadata EOS and forced first-token early-stop: exactly one output token and `stop_reason=eos` | **Mandatory** |
| Context | Genuine **129, 1024 and 8192** prompt tokens generated with exact same chat template/tokenizer; each yields one token and correct usage; server `--context 8192` | **Mandatory** |
| Memory | Idle/steady VRAM after each of >=2 cycles; growth ≤128 MiB/GPU both internal `/metrics` and `nvidia-smi`; hard cap 15360 MiB/GPU, no OOM | **Mandatory** |
| Deploy | Compile GGUF parser from **current source** in scratch, Jinja render/Unicode bridge succeeds, deployed `gguf_dump --chat-template` byte-identical to current source | **Mandatory** |
| Operations | 24h production-like soak, forced process crash/restart, OOM recovery, observability, rollback and external auth validation | **Mandatory for broad production**, not implied by controlled canary gate |

**Interpretation:** Any `FAIL` is **NO-GO**; any mandatory `BLOCKED` or
`NOT_RUN` is **NO-GO (evidence incomplete)**; only all mandatory PASS is
**GO FOR CONTROLLED CANARY**, *not* unrestricted production. The standalone
summary CLI enforces this. No thresholds may be relaxed silently.

The FP32 comparison verifies the raw trace layout and records steps per prompt
and the number of distinct token sequences. The summary requires at least four
distinct prompts with at least three steps each and rejects inconsistent counts,
malformed timestamps and invalid thresholds. Legacy success
reports that omit prompt coverage require a fresh comparison report. The CPU
suite passed 22 tests on Windows and on the inference host. The staged plan
with the updated validators is
`/tmp/h27-release-validator-mP3zKfPG/manual-release-plan-coverage.json`.

Both offline independent gates now require different exporter digests and
different resolved capture directories. Each manifest must cover exactly
its declared FP32 steps, and each raw vector's argmax must match the
recorded token. The CPU suite passed 27 tests on Windows and Linux.
The archival four-prompt pair passed the exporter, trace layout, checksum
and argmax checks. Its 12 numerical comparisons still exceeded the release
tolerances. This was a replay of saved vectors, without fresh inference.
The current candidate and revised validators are pinned in
`/tmp/h27-independent-validation-aPpNS97a/manual-release-plan-current.json`.

The prefill report now requires two checks. `hermes_generate --verify-prefill`
compares final prompt logits on four inputs. `test_prefill_integration_real`
then compares seeded and sequential GDN, convolution and KV state, plus the
first decode step after prefill, at lengths 2, 11 and 64 in RAW mode.
The summary blocks reports from the older seed-only check.
The updated GPU run plan is pinned at
`/tmp/h27-prefill-gate-eOCguGkT/manual-release-plan-current.json`.
CPU tests verified invocation and failure handling. Real-GGUF execution
of these checks on the current PP2 build remains pending.

The generation CLI now validates both final logit rows before computing
the prefill comparison. A CPU run with checked vector indexing reproduced
`SIGABRT` on a short final decode row before the fix. The same input now
exits 1 with a size error and no JSONL. Six shape tests and four registered
CPU CLI targets passed. The updated `sm_120a` CLI passed the static GGUF
and argument checks and is pinned in
`/tmp/h27-generate-shape-native-HTjuKMVE/manual-release-plan-current.json`.

The GGUF parser checks the element count, row byte size and full tensor byte
size before multiplication can overflow, and checks string lengths against
remaining header bytes. The synthetic CPU suite passed. The updated dumper
rejected all three overflowing descriptors and produced byte-identical
strict metadata and raw Jinja for the real checkpoint. The rebuilt server,
generation CLI and seeded-state test are pinned at
`/tmp/h27-gguf-checked-native-W2NjCbTk/manual-release-plan-current.json`.
The staged server passed the CPU tokenizer contract and the CLI passed
static preflight. GPU execution remains pending.

The PP2 uploader now rolls back device and pinned-host allocations on
failure. Weight pointers become owned before transfers, and pinned
allocation and checksum-copy errors prevent the ready flag. Exact-source
CPU mocks verified cleanup and successful retry after allocation, H2D,
pinned, D2H and VRAM-budget errors. The permanent mock also exercises a
GGUF view exception. Six registered CPU checks passed, including the
prefill adapter and versioned layer-zero tracer. Source pins admit the
new forward revision and preserve the historical tracer identities.
The server, CLI and seeded-state test built for `sm_120a`. CPU toolchain
and static CLI checks passed. The latest candidate is pinned in
`/tmp/h27-upload-native-NiNk34LX/manual-release-plan-current.json`.
Physical CUDA failure recovery and numerical inference remain pending.

The staged tree was subsequently aligned with all 289 local code and
configuration files tracked by `integrated-source-pins.sha256`. All 41
registered CPU CTest checks passed after building their required native
host targets. Enabling the chunk-test build added `prefill_chunk_cpu`,
which also passed. The current chunk capture, MTP generator and MTP test
compiled for `sm_120a`. Their executables were not used for model inference.
The release plan and `manual-pair-plan-current.json` in the same stage now
pin this coherent source tree, the current validators and the newly built
capture. Physical model tests remain pending. The CPU reference resume
also remains pending while available RAM is below the runner's start floor.

The native serving candidate adds optional global request-rate and per-user
in-flight limits, both disabled by default. Its CPU mock passed all 31 HTTP
contract tests, including refill, independent users, tokenizer/context errors,
queue rejection and complete JSON error responses. An extracted-limiter test
with sanitizers verified refill, a 16-thread single-user cap and response
lease lifetime. Loopback probes verified both schedulers, including reuse
after a queued client's disconnect. The prefill adapter and tracer source
checks passed. Evidence is in `/tmp/h27-serving-limits-mock-hLW9uxgE/`.
The `sm_120a` server passed the CPU toolchain contract and is pinned in
`/tmp/h27-serving-limits-native-CEJIjdGr/manual-release-plan-current.json`.
The per-user key uses the client-supplied `user` value or the peer IP.
Physical model validation and deployment remain pending.

## 2026-11-17 staged build with JSON disconnect handling

The current `serving/server.cpp` was compiled on the host and relinked against
the staged `sm_120a` backend. The staged toolchain passed the CPU-only checks
for binary hashes, the checkpoint Jinja template and tokenizer startup/encode.
The serving candidate and evidence are in
`/tmp/h27-json-disconnect-native-jgDp2hye/`. The updated
`manual-release-plan-current.json` and `manual-pair-plan-current.json` pin the
candidate and retain the existing full-logit and long-context test inputs.
All binary and validator pins in both plans were rechecked. The release harness
passed all 33 CPU self-tests. The independent deploy gate matched the staged
template byte for byte and passed the Unicode round trip. The legacy extractor
at `/home/matteo/hermes-27/build/gguf_dump` still emits metadata in place of
Jinja. The two results are in `deploy-gate-staged.json` and
`deploy-gate-legacy.json` in the same scratch directory. Device inference and
deployment remain pending.

The slow SSE reader test now verifies that the mock emits 128-byte content
deltas through the real tokenizer. It leaves the client socket unread while
asserting a single backpressure cancellation, release of the active slot and
a successful replacement request. With `--slow-reader`, all 34 HTTP tests
passed in each scheduler mode. The individual slow-reader case passed three
consecutive runs per mode, with logs in
`/tmp/hermes27-sse-backpressure-20261117-p01/` on the inference host.

The exact 129/1024/8192-token fixtures were regenerated with the staged
extractor, production tokenizer bridge and checkpoint template. In both
schedulers the current HTTP CPU mock reported one completion token at every
length and opened one state at the exact requested prompt length. The trace
shows every decode position followed by one close. At length 8192 a request
for two completion tokens returned `context_length_exceeded` before state
allocation. The fixture, pins and trace are in
`/tmp/h27-context-release-current-SvQEdYzW/` on the inference host.

The online gate now checks the warm baseline and every post-workload sample
against 15360 MiB per GPU using both the server and NVIDIA readings. It also
checks growth against a maximum allowance of 128 MiB. The summary requires
at least two complete idle VRAM cycles and two successful repetitions for each
of N=1,2,4,8 with exact serial/concurrent agreement. Reports missing these
details cannot clear the canary gate. All 49 CPU self-tests passed. The revised
scripts and checksum list are in `/tmp/h27-vram-gate-check-mx3PXCpD/` on the
inference host. Live VRAM and transient peaks remain unmeasured by this work.

## 2026-11-17 Qwen tool parameters with multiple allowed types

The Qwen template renders strings as raw text in tool parameter tags. The
previous parser produced HTTP 500 for raw Unicode under `type: ["string", "null"]`.
The parser now uses the raw string if JSON parsing or type matching fails and
the type array includes `string`. Matching typed JSON retains priority.
The template renders the string `"null"` and the null value identically.

An independent HTTP probe used the real tokenizer and GGUF template with a
CPU mock for both schedulers. JSON and SSE agreed on raw Unicode, numeric
text and a null value. All 10 tool-call HTTP tests passed with the CPU mock.
The native serving object was rebuilt and relinked
against the staged `sm_120a` backend. The staging toolchain passed the CPU
checks for raw Jinja, tokenizer startup and artifact hashes. The new binary,
probe evidence and plans are in `/tmp/h27-nullable-tools-native-rvH7qIys/`.
The release plan pins the revised online and summary gates and exact context
fixtures. Model inference and deployment remain pending.

## 2026-11-17 MTP draft nonfinite logits

The regular draft API previously advanced its KV position on NaN or infinite
logits because only the overload that exported the hidden vector validated
them. Both overloads now validate the copied logits before committing the
position. Failure leaves the committed range and caller output intact,
releases scratch buffers and invalidates the draft state until reinitialized.
The optional hidden-vector check still runs before commit.

A CPU harness compiled the actual copy, validation, commit and cleanup tail
with mocked device transfers. It reproduced the invalid commit before the
patch and passed all 52 checks after it. The existing rollback contract and
six MTP CLI mock tests also passed. The SM120a `hermes_mtp_generate` and
`test_mtp_gpu` binaries compiled and device-linked in
`/tmp/h27-mtp-finite-native-2J8rr36F/`. Its release plan pins the two new MTP
artifacts. Physical MTP inference and speed measurements remain pending.

## 2026-11-18 synchronous PP2 decode failures

The synchronous path checks CUDA status for embedding, the two-device
transfer and existing layer synchronization. If the step fails after entering
the CUDA path, or if copied logits are non-finite, it returns no logits and
requires `decode_free` followed by `decode_init`. Invalid token IDs are
rejected before device work. The asynchronous path retains its own guard and
stream behavior.

An extracted host harness reproduced 20 failed assertions in the previous
code and passed all 26 checks after the fix. It exercised both sides of the
transfer, lock release, rejection of retries after state mutation, and
non-finite output. The CPU lifecycle probe verified free and reinitialization.
All 11 selected CTest targets passed. The versioned tracer test keeps the
historical pins, verifies all six markers and recovers the new guarded source
byte for byte by removing the tracer additions.

The new source snapshot built and device-linked the SM120a server, generation,
MTP and prefill targets. The staged server passed the Jinja and tokenizer
contract. The CLI passed the GGUF metadata and invalid-argument gates. The
source pins, test logs and refreshed release plans are in
`/tmp/h27-pp2-sync-fail-native-BXCBkb6i/`. GPU execution and independent
numerical parity remain pending.

## CPU-only commands now safe

Run from the current project checkout; all scripts produce structured JSON
with 0=pass, 1=fail, 2=blocked. None of these starts a server or loads weights
to CUDA.

```bash
python3 tests/reliability_selftest.py

python3 scripts/verify_release_static.py \
  --gguf /path/to/checkpoint.gguf --engine /path/to/hermes_generate \
  --out /tmp/h27-static.json

python3 scripts/verify_release_deploy.py \
  --gguf /path/to/checkpoint.gguf \
  --tokenizer-json /path/to/tokenizer.json \
  --python-bin /path/to/python-with-tokenizers-and-jinja2 \
  --deployed-gguf-dump /path/to/deployed/gguf_dump \
  --out /tmp/h27-deploy.json

python3 scripts/verify_release_contexts.py \
  --gguf /path/to/checkpoint.gguf \
  --tokenizer-json /path/to/tokenizer.json \
  --python /path/to/python-with-tokenizers-and-jinja2 \
  --gguf-dump /path/to/current/gguf_dump \
  --out /tmp/h27-contexts.json
```

The deployment check deliberately compiles the GGUF parser itself with
`g++` in a temporary directory. It fails against a stale deployed binary
even if the source is correct. Do not use the stale `gguf_dump` to generate
context fixtures or run the server.

## Offline independent llama.cpp exporter

Compile the isolated C API probe with a **separate llama.cpp installation**:

```bash
LLAMA=/opt/hermes/runtimes/llama-mainline
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic \
  -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  tests/reliability_llama_logits.cpp \
  "$LLAMA/build-cuda/bin/libllama.so" -o /tmp/reliability_llama_logits
LD_LIBRARY_PATH="$LLAMA/build-cuda/bin" CUDA_VISIBLE_DEVICES=-1 \
  /tmp/reliability_llama_logits --model /path/to/checkpoint.gguf --check-gguf-only
```

`--check-gguf-only` is a strict CPU metadata/import gate; it does not
materialize weights or run an inference. Actual independent full logits:

```bash
# Run ONLY after GPU-exclusive approval, with empty output directories.
# llama.cpp and HERMES must NOT load the checkpoint simultaneously.
LD_LIBRARY_PATH="$LLAMA/build-cuda/bin" \
  /tmp/reliability_llama_logits --model /path/to/checkpoint.gguf \
  --out-dir /tmp/h27-llama --prompt-ids 6205,161421,303,220,17,1374,9911,1147,27053,6059,13 \
  --max-new-tokens 3 --threads 4 --n-gpu-layers 80 --gpu-exclusive > /tmp/h27-llama.jsonl

hermes_generate --model /path/to/checkpoint.gguf \
  --prompt-ids 6205,161421,303,220,17,1374,9911,1147,27053,6059,13 \
  --max-new-tokens 3 --dump-logits-dir /tmp/h27-hermes > /tmp/h27-hermes.jsonl
```

Never run both engines concurrently on the two 16GiB GPUs; the checkpoint
is ~19.69 GB. CPU llama mode (`--n-gpu-layers 0`) is available but may be
slow and consume >20GB host memory. No services must be stopped as a side
effect of testing.

Use `scripts/verify_release_logits.py manifest` **once per backend** with
`--backend`, `--exporter-binary`, `--exporter-version`, `--run-id`,
`--gguf`, `--jsonl`, `--dump-dir`, `--out`. Then compare with:

```bash
python3 scripts/verify_release_logits.py compare \
  --hermes-manifest /tmp/h27-hermes-manifest.json \
  --llama-manifest /tmp/h27-llama-manifest.json \
  --max-abs 0.20 --max-rmse 0.02 --out /tmp/h27-independent-fp32.json
```

The independent gate hashes the entire GGUF and every trace, compares all
floats via `tools/compare_fp32_logits.py`, checks exact IDs/step sets,
verifies both exporters' binary hashes, rejects stale files and different
backends. **Greedy token equality alone cannot make this pass.**

## Live HTTP suite — GPU-exclusive only

```bash
# Start a TEST INSTANCE of the rebuilt hermes_server with --context 8192,
# --active >=8 and --api-key; use a non-production port.
python3 scripts/verify_release_online.py \
  --base-url http://127.0.0.1:8089 --model hermes-27 --api-key TESTKEY \
  --gpu-exclusive --run-long-contexts --context-fixtures /tmp/h27-contexts.json \
  --repeats 2 --memory-cycles 2 --timeout 7200 --out /tmp/h27-online.json

# Separately restart a TEST INSTANCE with --active 1 --queue 1
# so 429 and Retry-After can actually be exercised.
python3 scripts/verify_release_online.py \
  --base-url http://127.0.0.1:8089 --model hermes-27 --api-key TESTKEY \
  --gpu-exclusive --backpressure-only --out /tmp/h27-queue.json

python3 scripts/verify_release_eos.py \
  --gguf /path/to/checkpoint.gguf --engine /path/to/hermes_generate \
  --gpu-exclusive --out /tmp/h27-eos.json

python3 scripts/verify_release_prefill.py \
  --gguf /path/to/checkpoint.gguf --engine /path/to/hermes_generate \
  --state-test /path/to/test_prefill_integration_real \
  --gpu-exclusive --out /tmp/h27-prefill.json
```

For independent greedy reference via existing llama-server
`/props` and `/completion`, run `verify_release_independent.py`
with `--gguf --engine --llama-url --gpu-exclusive --out`. llama-server
must expose the exact same absolute GGUF path (`os.path.samefile`).
If unavailable, mark the test BLOCKED; do not replace it with older golden.

Finally aggregate all reports using
`scripts/verify_release_summary.py --gguf --static --deploy --online --queue
--llama-tokens --eos --prefill --llama-fp32 --out` (each option needs its evidence
path). This rejects missing, stale, failed or incomplete mandatory reports.

## Resource scope and outstanding risks

Real 8192-token sequential decode currently costs thousands of complete
layer evaluations, not the 64-token batched prefill path. It is **deliberately
opt-in**, should be run only in a separate GPU-exclusive period, and must not
be conflated with cheap `decode_init(capacity=8192)` allocation. Set the HTTP
client timeout to fit the measured step rate and approved test window. The
default 240 seconds cannot cover 8192 steps at the measured short-prompt rates.
The memory check measures **quiescent usage and growth**. Before broad
production exposure, measure transient VRAM peaks and CPU/RSS growth and test
crash recovery and restart.

**Prioritize fixing the stale deployed gguf_dump and investigating the actual
llama.cpp-vs-HERMES numerical deviation.** Neither is solved by a mock test,
an extra throughput benchmark or a relaxed threshold.
