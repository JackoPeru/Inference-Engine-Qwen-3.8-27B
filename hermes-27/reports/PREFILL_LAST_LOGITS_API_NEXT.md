# HERMES-27 — bounded seeded prefill last-logits API

**Date:** 2026-11-14  
**Disposition:** Explicit PP2 source API implemented; offline CPU source/shape/negative contract **PASS**. CUDA12.8 compile/link, genuine GGUF numerical comparison, independent downstream provenance and N4/N8 A/B **NOT RUN / NO-GO**. No serving or batch adapter integration by this worker. **MTP K>1 remains OFF.**

## Owned changes and frozen source identity

| File | SHA256 | Scope |
| --- | --- | --- |
| Baseline `distributed/pp2_fwd.cu` | `6faccbda1aaf568deb7767393a53c5ea89a025a97fbc9746a0fc97a61e29469e` | published input |
| **Final** `distributed/pp2_fwd.cu` | `31fac23561ee1d3f05a46253692cce99e4b9b6409c285d2863366bf756e250d` | edited |
| Baseline `distributed/pp2_fwd.hpp` | `97649e4027ca8db47bed7f0323101edffbe3ddf68ea547f2534e9501d7696b2a` | published input |
| **Final** `distributed/pp2_fwd.hpp` | `e9d534baca01031a8469db453b13db8f922356a6ad341c46b5d46f7dea4bf0cd` | edited |
| **New** `distributed/tests/test_prefill_last_logits_source_cpu.py` | `e6db32171098db18804d98dcf54bd3d2448a7924133a336c6df6cca382b80546` | new CPU-only source/geometry check |

User-provided published main reference: `d680efc44ff45822fe18b45176ab447328b248c4`. Source SHA was verified on the shared workspace; there was no Git checkout inspection or commit action. No changes to `distributed/pp2_batch.cu/.hpp`, `serving/server.cpp`, production configuration, CMake or other worker files. No SSH, network, GPU/model execution or service operation.

## Minimal implementation and invariants

### New public API

```cpp
std::vector<float> prefill_into_decode_state_last_logits(
    const std::vector<int>& ids, DecodeState& ds, Stats& st,
    std::string& err, std::vector<float>* h_last_out = nullptr);
```

This entrypoint is **explicit**; existing callers do not switch automatically. It is defined in `pp2_fwd.cu` and declared in `pp2_fwd.hpp`. The original function `prefill_into_decode_state(...)` is kept with the same C++ signature and full `T*VOC` output semantics. Both wrappers call a **single static** `prefill_into_decode_state_impl(..., bool last_only)`; the original forwards `false`, the new function `true`. There is no second state initializer, owner, CUDA stream, cache writer, or copied cleanup implementation.

The shared implementation preserves: initialized and untouched state checks, request `step_mutex` try-lock, same `ctx->poisoned` policy, `1 <= T <= 64` with capacity check, token and GDN S/CS/K/V checks, HERMES_L26 rejection, two-GPU 512-MiB headroom preflight, identical failure `decode_free(ds)`, and successful `ds.ever_advanced=true` only **after** finite-output validation.

It calls the same `prefill_impl(ids, st, err, h_last_out, &ds, true, 0, last_only)`. Only the existing `last_only` head output path changes between callers. `prefill_impl` continues to run all 64 transformer layers on the full T tokens, including every GDN recurrent update, convolution tail, full-attention K/V append, RoPE and FFN final residual. All 16 full-layer `seed->klen[li]` mirrors still commit `pos0+T` after the layer's CUDA synchronization. GPU0 owns layers 0–31, GPU1 owns 32–63 and the head. The existing chunked prefill path remains independent and unchanged. As before, busy/uninitialized state preflight exits without freeing another owner's state; errors processed by the acquired-state `fail()` path poison/free it.

The head already implements the correct final token selection:

```cpp
const int output_T=last_only?1:T;
const float* output_x=last_only?(d_x1+(size_t)(T-1)*HID):d_x1;
```

The head norm launch, GPU1 `d_xn` allocation, head GEMV/kernel, GPU1 `d_log` allocation, FP32 host vector and D2H transfer all use `output_T`. The optional hidden-vector output `h_last_out` also retains its existing `T-1` token source. The new API verifies `logits.size()==VOC` and checks each of those logits is finite; the legacy full API still verifies `T*VOC` and all T rows. Forward/validation errors owned by the acquired request clear the optional hidden vector and invalidate the partial state, never reverting to token replay.

### Experimental BF16 exclusion

An exact `HERMES_PP2_PREFILL_BF16=1` with the **new** last-only API is rejected through the original `fail()` cleanup before either reference or candidate forward begins. The existing full-output BF16 prototype still performs its original RAW reference pass, BF16 candidate pass, full `T*VOC` elementwise/argmax quality gate, and `max_abs <= 1e-3` criterion. It cannot safely certify BF16 by comparing only the final logits row. No new runtime environment switch was added.

### Head geometry (not throughput measurements)

With `VOC=248320` and FP32 logits, the old full head requests `T*248320*4` bytes each on GPU1 and the host. The explicit last-only head requests `248320*4=993280` bytes at all supported T; no full `T*VOC` vector is constructed in this new path.

| Seed T | Existing full logits bytes | Explicit last-only bytes | Head output rows |
| ---: | ---: | ---: | --- |
| 1 | 993,280 | 993,280 | 1 |
| 3 | 2,979,840 | 993,280 | 1 |
| 64 | 63,569,920 | 993,280 | 1 |

At T64, the *requested size* difference is 62,576,640 bytes per full-sized GPU1 output allocation and host logits vector/transfer. This is source geometry, **not** a measured VRAM peak, allocation bandwidth or throughput gain. All earlier layer work and intermediate host diagnostic copies remain.

## Deterministic offline verification

Executed on Windows Python 3.13, without GGUF, GPU, CUDA execution, network or another worker's files:

```text
python -B distributed/tests/test_prefill_last_logits_source_cpu.py
PREFILL_LAST_LOGITS_SOURCE_CPU_PASS source=78 geometry=T1/T3/T64(3) mutants=25 NUMERIC_ORACLE=NOT_TESTED CUDA=NOT_TESTED
```

The new test reads the **actual** source/header, verifies both public ABI declarations and pure wrappers, shared fail/lock/preflight ownership, fail-closed BF16 guard, head output selection and copy size, all 64-layer GDN/K/V/FFN source producers, original chunk call, expected physical constants and output geometry. In-memory source/header mutations must be rejected; the 25 negative cases include wrong wrapper selection, ignored BF16 guard/fail, wrong output length, wrong T-1 pointer, extra device/head buffer rows, failed rollback/lock/state poisoning, incomplete GDN/KV/FFN and changed chunk route. Geometry checks use T1/T3/T64; no synthetic logits are promoted to an oracle.

Independent existing CPU suites also returned exit 0:

| Test | Observed |
| --- | --- |
| `distributed/tests/test_prefill_chunk_workspace_reuse_cpu.py` | PASS T65/T129/T1024/N4; 10 negatives, 8 mutants, 5 cleanup |
| `distributed/tests/test_prefill_chunk_stream_barrier_cpu.py` | PASS source=52, stream model=21, mutants=11 |
| `distributed/test_prefill_chunk_cpu.py` | PASS conv=91, attention/RoPE=64, KV=42, static=20 |
| `distributed/test_prefill_integration_contract.py` | PASS 102 CPU cases |
| `kernels/tests/test_prefill_exact_state_invariants_cpu.py` | PASS state=37, tiled=18, source=18 |

No Windows `g++` executable was found; native CPU C++ compilation was not performed. CUDA12.8 compile/link **was deliberately not performed** under this task's no SSH/GPU/network restriction. The prime must run independent compile/link from the exact frozen source snapshot after ownership conflicts resolve.

## NO-GO blockers before adapter wiring or production

1. **Independent physical provenance / source pin:** worker-10's `experiments/tests/test_postffn_downstream_provenance_gate_cpu.py` pins the original `pp2_fwd.cu` SHA `6faccbda...` and the composed downstream 3+3 scratch tracer identity. The new `31fac235...` PP2 SHA intentionally invalidates that frozen identity. **Do not relax its test or count its prior result as valid.** The prime must re-derive exact source/binary/physical-GGUF provenance before any admission claim. This was reported by prime; the test was not edited or run in this task.
2. **No compilation/runtime proof:** independent CUDA12.8 SM120a compile **and link**, actual model logits and post-FFN/rotary/GDN/KV/conv state comparison remain pending. CPU source/geometry checks cannot establish numeric parity.
3. **No scheduling integration yet:** worker-9 owns `pp2_batch.cu/.hpp`. Prime may separately wire this opt-in only after worker-9 freezes and after checking ABI, cancellation, initialized-state exclusivity and coherent EOS/streaming/usage accounting. The original backend prefill continues to obtain full `T*VOC` logits today.
4. **Existing backend cautions:** the new entrypoint does not change the legacy packed4 GEMV process-abort behavior, existing diagnostic D2H copy checks, broader prefill numerical gates or race assumptions for external user-led `DecodeState` destruction. Callers must own the request state for the full forward, and production must retain the independent numeric/VRAM/admission gates. No throughput claim is made without physical N1/N2/N4/N8 A/B.

**Recommendation:** retain this explicit new API as a source-only candidate. Do not wire/publish it as a numerically or physically approved optimization until the independent provenance, CUDA compilation/link and physical GGUF validation gates pass.
