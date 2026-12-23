# HERMES-27 — Ready callback retire-ID fence and no-alloc shutdown

**Date:** 2026-11-14. **Scope:** production source safety, CPU/offline only.
All changes exclusively in `distributed/pp2_batch.cu`,
`distributed/pp2_batch.hpp`, NEW
`distributed/tests/test_callback_retire_shutdown_cpu.cpp`, and this report.
No serving, tokenizer bridge, PP2 forward, kernels, tools, CMake, Git,
SSH/network, GPU, model, or service operations.

## Source baseline and limitations

The initial shared Windows source hashes **matched** the requested published
ready-callback delivery freeze:

| Source | Baseline SHA-256 |
| --- | --- |
| `distributed/pp2_batch.cu` | `859ABE1A9181DBD5C3B84A10A1402812B566221428E3F53E56F3613BFEFE1192` |
| `distributed/pp2_batch.hpp` | `913BF42656B4F35BBF67B5C12AC764A027A0B16EFC1F081378B6E97660E7D706` |

Git main `d680efc` is **prime-supplied provenance**, not independently
verified with Git by this worker. All validation uses the real published
`ContinuousScheduler` and an injected fake CPU `StepBackend`, never CUDA.
The default synchronous callback path is unchanged.

### Final frozen code/test SHA-256

| Owned path | Frozen SHA-256 |
| --- | --- |
| `distributed/pp2_batch.cu` | `CDE4E8C6C5CD4AA82C155931E4F708190E25B1DA7CAE7E68E5B7B5391FC75056` |
| `distributed/pp2_batch.hpp` | `D6824C57EE20D0DD9C439247771D69C1734531A393A68F9B3BD1EBFF788E40DC` |
| `distributed/tests/test_callback_retire_shutdown_cpu.cpp` | `E9F109773C6B95F80B2E9AEEA6F03BD96B8FC30B5637C29D828F03D367A251B1` |

This report's own final SHA-256 is recorded in the prime handoff; it cannot
embed its own hash without changing that value.

## P1-A: terminal delivery and ID incarnation

### Original concrete failure

Old `retire(id)` (`pp2_batch.cu:739–746` in the baseline) erased any
closed job immediately. Separately, `trim_finished_locked()` and
`forget_unretained()` could erase a closed job with a terminal event still
queued or running in the bounded async callback pool. `enqueue()` rejects
duplicates **only through `jobs_`**, so an immediately reused ID could be
accepted even while the old event still carried that same ID. A downstream
ID-indexed HTTP consumer could then associate the old terminal with the
new incarnation.

### Minimal opt-in-only fix

The following `Job` flags are protected **only by scheduler `mutex_`**:

- `terminal_id_fenced`: set during a closed-state transition **before**
  retaining history or detaching/freeing the backend state;
- `terminal_emit_finished`: set only after `emit_event(terminal)` returns
  from the producer (not merely after setting the terminal status);
- `retire_after_terminal_ack`: a deferred explicit retire or retention
  eviction/unretained cleanup request.

The async callback's preexisting atomic `callback_unconsumed` accounts
for every mailbox-enqueued or in-flight host event, including a final
terminal; poison decrements it for discarded pending events. The newly
added no-throw `acknowledge_terminal_if_drained(job)` may release the ID
fence only when **both** the producer has completed the final event post
attempt **and** the outstanding count is zero. It then erases the **exact
same `shared_ptr<Job>`** if a deferred retirement was requested.

An explicit `retire(id)` called during a pending terminal returns true
(the retire request is accepted) and removes history bookkeeping, but
keeps the existing `jobs_` key as a tombstone until callback acknowledgment.
Consequently, concurrent `enqueue(id)` remains `SubmitCode::duplicate`
until the prior client is safe to forget. This includes callbacks that
call `retire()` and `enqueue()` reentrantly.

`trim_finished_locked()` now defers eviction of a pending async terminal,
including `max_retained=0`. A failed history append follows the same
deferred path via `forget_unretained()`; neither allocates a new tombstone
or silently reuses the old ID. Synchronous mode preserves immediate
post-retire reuse.

**Exact source anchors in the final source:**

- `Job` fields around lines 233–246;
- retention eviction `trim_finished_locked()` around lines 441–456;
- unretained cleanup `forget_unretained()` around lines 480–491;
- callback release and no-lock-inversion terminal acknowledgment around
  lines 629–681;
- queued cancellation producer `cancel()` around lines 754–789;
- deferred `retire()` around lines 802–819;
- `finish()` terminal fence/producer completion around lines 931–969.

The callback worker never holds `callback_mutex_` while calling the
acknowledgment helper, which takes `mutex_` only. Producer paths set the
terminal marker under `mutex_`, release it, then check the atomic
outstanding count. No path requires `mutex_` while waiting on a callback
worker or another request's SSE consumer. The original pump remains the
only backend state owner; backend worker joins precede state close.

### Deterministic CPU witness

The NEW test holds the original terminal callback `X` on a CV, requests
`retire("X")`, and tries `enqueue("X")` before unblocking the callback.
The premature enqueue must return `duplicate`. After the original
callback acknowledges, the same ID can be accepted as a **new** request.
Both cancellations receive their own terminal event. Variants verify
automatic trim at `max_retained=0`, injected `bad_alloc` from history
retention, and a terminal callback that throws (the borrowed-ID emergency
notifier is invoked exactly once). The test also covers a genuine active
backend state, reentrant `retire/enqueue` directly inside the callback,
and the unchanged synchronous default.

## P1-B: shutdown destructor allocation

### Original concrete failure

The baseline `shutdown()` built a heap-backed
`std::vector<std::shared_ptr<Job>>` and executed two throwing `insert()`
operations **inside the implicitly noexcept scheduler destructor**. A
`bad_alloc` at that boundary could cause `std::terminate`, skipping
backend cleanup and the managed callback worker join.

### Fixed bounded snapshot

`shutdown()` now uses exactly
`std::array<std::shared_ptr<Job>, 16 + 32> jobs{}` plus a stack counter.
The constructor already validates `max_active <= 16` and
`max_queued <= 32`. The pump lock excludes concurrent state promotion,
and the metadata lock snapshots only these two bounded queues.
Copying a `shared_ptr` into the fixed array does not allocate. The
loop subsequently calls the existing fail-closed `finish()` for every
captured job, **outside** the metadata lock.

The existing queued cancellation producer fence remains in place before
`stop_callback_workers()` drains the callback mailbox and joins all
managed host threads. The new CPU-only
`SchedulerConfig::shutdown_before_cleanup` hook deliberately throws
`std::bad_alloc` immediately before this fixed snapshot; shutdown catches
the injection and continues. The hook and its `std::function` member are
excluded from production/CUDA by `HERMES_ADMISSION_CPU_ONLY`.

**Exact source anchor:** `distributed/pp2_batch.cu:1884–1932` in the
final source (fixed-size snapshot around 1906–1917).

The new test builds exactly **16 active + 32 queued** jobs, injects
`bad_alloc` before the snapshot **and at every one of 48 terminal history
append attempts**, calls shutdown twice, then verifies 48 cancelled /
0 completed, no surviving active/queued jobs, 16 backend opens and closes
exactly once, no close during step, and 48 normal terminal or fail-closed
emergency notifications. A second idempotent shutdown is also permitted.

This fix removes the specific heap allocation from the shutdown snapshot;
it does **not** claim the entire process or all user-supplied callbacks
can operate under arbitrary global persistent out-of-memory conditions.
A non-cooperative user callback that never returns can still delay its
required joined teardown; detaching it would be unsafe.

## RED/GREEN and negative mutants

The new suite is a deterministic **green acceptance** for the current
patched source. It also performs two **in-memory source-negative mutants**
without changing production files:

1. Replacing the exact `std::array<shared_ptr<Job>,16+32>` snapshot with a
   `std::vector<shared_ptr<Job>>` must fail the source admission predicate.
2. Deleting the deferred-retirement assignment in `retire()` must fail
   the separate generation-fence source predicate.

These source-negative checks are deliberately static guards; they do not
purport to exercise the actual mutated binaries. The runtime CPU fault
injections and CV barriers separately exercise the real compiled scheduler.

## Executed Windows CPU validation

MSVC 2022 x64 `cl.exe`:

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cl.exe /nologo /std:c++17 /EHsc /utf-8 /W4 /WX /TP ^
  /DHERMES_ADMISSION_CPU_ONLY /Idistributed /fsanitize=address /Zi /Od ^
  distributed\pp2_batch.cu ^
  distributed\tests\test_callback_retire_shutdown_cpu.cpp ^
  /Fe:test_callback_retire_shutdown_asan.exe
test_callback_retire_shutdown_asan.exe
```

| Actual compiled suite against modified source | Result |
| --- | --- |
| **NEW** retire/shutdown, fault injection, source-negative mutants | **101/101 PASS**, **20 consecutive MSVC ASAN runs PASS** |
| Existing async callback HOL/poison/shutdown | **265/265 PASS**, **12 consecutive ASAN runs PASS** |
| Existing ready-completion | **151/151 PASS** |
| Existing ready fault-hardening | **21/21 PASS** |
| Existing anonymous observability | **28/28 PASS** |
| Existing terminal exception/OOM | **21/21 PASS** |
| Existing N2/N4/N8 fairness/backpressure | **253/253 PASS** |
| Existing scheduler mock + admission | **267 assertions + 11 admission PASS** |
| Existing synchronous wave/callback witnesses | **4/4 PASS** |

The new acceptance suite requires execution from the repository root for
its two explicit source-mutant checks (reads
`distributed/pp2_batch.cu`). It does not use real CUDA streams, GPU
memory, model weights, inference throughput, HTTP transport, SSH/network,
Git or services. Linux GCC ASAN/UBSAN was not run (the local Windows
environment has no usable Linux compiler). The prime owns the independent
Ubuntu GCC/CUDA12.8 compile-only integration and any later GPU acceptance.

**Production posture:** async host callback opt-in remains OFF unless
separately enabled by the configured serving layer. This patch makes no
multiuser throughput or CUDA numerical correctness claim; MTP K>1 stays OFF.
