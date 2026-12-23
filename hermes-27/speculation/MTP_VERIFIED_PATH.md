# HERMES-27 MTP: strictly verified iterative greedy path

Status (2026-11-13): **real-checkpoint GPU K=1 iterative correctness PASS on two prompts, independent target-only A/B PASS, GPU rewind/replay PASS. No speedup: the guarded K=1 CLI is slower than target-only in its measured run.** This implementation is a correctness gate for MTP/NextN `blk.64`, not a batched speculative target verifier.

## Findings from the original code

1. `test_mtp_gpu.cu`'s previous `k3` and `sweep` used one frozen `h_last` for K=3/4 draft positions, even though MTP's input contract combines the **target** hidden of the previous token with the currently processed token embedding. This is not a validated autoregressive draft stream.
2. The old sweep verified with `pp2::prefill(P + candidates)` (recomputes the complete prefix) and never updated/rolled back the target's persistent GDN/conv/KV state. Counting `(accepted + 1) / (draft_ms + full-prefill_ms)` as an effective tokens/s result is misleading: it does not represent an executable stateful decoding pipeline.
3. `MtpState::len` tracked cache entries but not their absolute RoPE positions; a caller could skip a position or reuse the wrong cached context. Cache capacity and shared score array were fixed to 128, despite PP2 now supporting 8192 target positions. GPU failures after KV append could leave a changed KV payload; only the host `len` could be considered authoritative.
4. `pp2::decode_step` returns logits. After the step, GPU1 `pp2::DecodeState::xnbuf` holds the normalized target hidden consumed by the draft. `pp2::prefill(..., &h_last)` exports the raw reference hidden. The verifier applies the checkpoint's `output_norm.weight` to that reference on the host and compares it to `xnbuf` for the same prompt.
5. Weights `blk.64.nextn.{enorm,hnorm,eh_proj,shared_head_norm}`, full-attention and FFN `blk.64.*`, `output.weight` and `token_embd.weight` are now strictly checked for expected GGUF dtype (F32=0/BF16=30), dimensions and resident GPU (GPU0 embeddings; GPU1 remaining weights). Missing or incompatible weights fail closed.

## Executable greedy verification policy

For every **committed** input token at absolute position `pos>=1`:

1. Use the **target** hidden captured after `decode_step(previous_token, ...)`, together with the committed `token[pos]`, to advance the MTP draft cache with `draft_step(hidden_previous, token[pos], mtp_state, pos)`.
2. Run authoritative `pp2::decode_step(token[pos], target_state, pos)` and compare `argmax(draft_logits)` to `argmax(target_logits)` for the token at position `pos+1`.
3. Use **only** the target token, whether the MTP proposal matches or not. This preserves bit-for-bit target greedy token *choices* (subject to the target backend determinism). Continue from the target-committed state, not from an unverified candidate. Rejected proposals are measured as rejections, never emitted.
4. Warm the draft KV history by processing prompt positions `1..P-1` with each preceding target hidden. There is no synthetic hidden for position `-1`; the first MTP cache position is `1`. This is explicitly checked as a draft modeling assumption on real prompts.
5. `MtpState` enforces sequential absolute positions and supports logical `rewind(keep_len)` after speculative draft writes. The standalone test rewinds the most recent GPU entry, recomputes it from the same target hidden and verifies all logits plus greedy argmax. Rejected tokens never advance the **target** state and thus do not need a target rollback in this K=1 verification path.

**Acceptance:** for greedy generation, a proposal is accepted if and only if its token ID **equals** the argmax of the target logits for the same position. Top-5 overlap, confidence scores and heuristic thresholds are diagnostic only and must not become acceptance criteria. All returned logits are checked for finiteness. No sampling (`temperature`, `top-k`, `top-p`) is implemented; using greedy acceptance for sampling would bias the target distribution.

## Why K>1 and speedup are blocked

The current PP2 public API supports only `decode_step(tok, state, pos)` (mutates target state for one token) or `prefill(ids)` (recomputes a whole prefix from scratch). There is no API to batch-verify K candidates starting from a committed incremental GDN/conv/KV prefix and then **commit exactly the accepted prefix**, nor any API to clone/rollback all target recurrent state safely. Replaying each accepted token with `decode_step()` is correct but still performs a full target decoding step per token; rescanning `P + K` with `prefill()` does not fix that cost. With the single NextN layer, advancing proposals past the first step also lacks a fresh target hidden for unverified future tokens; using one frozen hidden must be treated as experimental and cannot authorize acceleration claims.

The guarded CLI `tools/hermes_mtp_generate.cpp` implements **K=1 per-step verified proposals**. It can replay an independent target-only sequence and reports accepted and rejected counts and measured times separately. Its measured times include MTP overhead.

### Scratch PP2 verifier, 2026-11-16

The SHA-pinned patcher `experiments/pp2_mtp_batch_scratch_patch.py` builds an isolated verifier for **1–4 greedy proposals** on a warm synchronous PP2 state. It runs one batched target prefill at the current absolute offset, snapshots GDN and convolution state (74.8125 MiB per GPU), and writes K/V only beyond the committed prefix. On partial acceptance it restores the snapshot and K/V lengths, then replays the accepted prefix. On full rejection it restores the prefix without replay. The correction, bonus or EOS stays pending, and the result returns the last committed output-normalized hidden.

Two composition checks and 14 CPU policy assertions passed. Five additional decisions passed using previously captured full-vocabulary logits. CUDA 12.8 compiled and linked the six-case serial comparison for SM120a with GPUs hidden. It remains pending on the RTX pair. The experimental verifier has no CLI or server dispatch.

On the isolated host, during the next authorized GPU window:

```sh
env -u CUDA_VISIBLE_DEVICES -u HERMES_PP2_ASYNC_STREAMS -u HERMES_PP2_SLIDING_KV \
    -u HERMES_PP2_PREFILL_BF16 -u HERMES_NVFP4_GEMV -u HERMES_HEAD_BF16 \
    -u HERMES_L26 timeout 360 /tmp/h27-mtp-batch-scratch-wzWzTk/batch-gpu-check \
    /home/matteo/hermes-27/models/Qwen3.8-27B-Uncensored-NVFP4-MTP.gguf
```

The binary SHA-256 is `ddff931add1b02c34bda4fc644ce58344a1d2c86b340999de89e123bcce1112c`. The comparison source is `experiments/tests/pp2_mtp_batch_scratch_gpu.cpp`. Cases cover full acceptance at K=2, 3 and 4, partial acceptance, first-token rejection and forced EOS. Each compares committed K/V lengths and subsequent decode logits with an independent serial state.

## Validation and commands

Source paths in exclusive worker ownership:

- `distributed/mtp_gpu.cu` and `.hpp`: guarded draft state, weight validation, dynamic score array, KV rewind.
- `distributed/test_mtp_gpu.cu`: strict prompt warmup, target hidden comparison, independent target-only incremental decoding over 5 new tokens, draft acceptance, real GPU rewind/replay. Legacy `k3/sweep` removed.
- `tools/hermes_mtp_generate.cpp`: token-ID greedy CLI, optional independent target-only replay, rollback verification and prefill-hidden check.

The new CLI/test are intentionally **not** added to the production `CMakeLists.txt` by this worker. In an isolated scratch CMake build, link them against `hermes_mtp`, `hermes_pp2`, `hermes_kernels` and `hermes_gguf` (CUDA device linking is required). Example commands *only after GPU exclusive access is granted*:

```bash
timeout 180 ./test_mtp_gpu_scratch verified
timeout 180 ./test_mtp_gpu_scratch verified-b
timeout 180 ./hermes_mtp_generate_scratch \
  --model /home/matteo/hermes-27/models/Qwen3.8-27B-Uncensored-NVFP4-MTP.gguf \
  --prompt-ids 6205,161421,303,220,17,1374,9911,1147,27053,6059,13 \
  --max-new-tokens 5 --compare-target-only --verify-rollback --verify-prefill-hidden
```

Exit code 0 requires successful checks. A draft-token disagreement is an ordinary measured **rejection**, not a test failure; a target-stream disagreement, non-finite logits, missing weights, wrong cache positions or failed rollback verification terminates nonzero. Long-context mode uses a variable KV allocation (`capacity` 1..8192; 8 KiB per cached draft token) and dynamic attention score shared memory. It has **not** been validated at long context with real weights.

As of 2026-11-16, `--verify-rollback` requires one successful replay per prompt. It tests the first draft step, which can occur during prompt warmup, so a prompt with two or more tokens can still verify rollback when generation ends after one token. If EOS or the length limit prevents every draft step, the CLI exits with an error for that prompt. `--verify-prefill-hidden` also rejects non-finite reference hidden values before calculating the maximum difference. The real CLI exercised these cases through mocked backends in `mtp_generate_verification_cpu`. The MTP generator and GPU test binaries linked with CUDA 12.8. This update still needs execution with the real checkpoint on the RTX pair.

The MTP draft now exposes an overload of `draft_step` that returns its 5,120 FP32 hidden values after `shared_head_norm`, the stage llama.cpp exposes as `h_nextn` for subsequent Qwen draft steps. The caller can pass the same vector as input and output, and the overload replaces its contents after a successful CUDA step and KV append. A failed call preserves the caller's prior vector. The existing K=1 CLI uses its original overload.

The updated `test_mtp_gpu` exercises aliasing, rejects a duplicate position, and consumes the exported vector on one tentative draft continuation before rewinding that continuation. The original target-only verification still checks the resulting greedy tokens. The binaries compile and device-link with CUDA 12.8. The new draft export and rewind checks await execution on the RTX pair, and target batch verification remains unavailable.

### CPU reference for the first draft input

For token `6205` at position 0 on the real checkpoint, llama.cpp `4da6337767f973e2b4d0797e5b323d77d8565e4a` exported `h_nextn` bit-for-bit equal to `RMSNorm(l_out-63, output_norm.weight)`. The two captured hidden vectors differed by RMSE `4.17217`. Applying NextN's own `hnorm` to each vector still left RMSE `0.13626`, because the target's `output_norm.weight` varies across dimensions. A CPU replay of `eh_proj` for token `161421` at position 1, with identical embedding and real BF16 weights, differed by RMSE `0.11829` when the concatenated inputs were rounded to BF16. See `nextn-first-projection-replay.json` in `/tmp/h27-mtp-cpu-reference.20261116.PtxlKl`.

The earlier HERMES K=1 implementation took `x1buf` before `output_norm`. The current CLI takes `xnbuf` for prompt warmup, generation and rewind/replay. The target verifier chooses the emitted token. Draft numerical parity and proposal acceptance still need a run on the RTX pair.

The same scratch program loaded the checkpoint once with `load_mtp=true`, sharing that one model across the target and independent MTP contexts on CPU. The target evaluated `6205@0` and the first draft evaluated `161421@1`. The program exported complete finite FP32 logits for every step.

| MTP comparison on CPU | Inputs at compared position | Maximum absolute error | RMSE | Greedy token IDs |
|---|---|---:|---:|---|
| Raw target hidden vs post-`output_norm` target hidden | Same token `161421` at position 1; fresh equivalent KV states | `6.15620` | `1.16422` | `303 / 303` |
| Replay with the same normalized input | Same token `161421` at position 1; fresh equivalent KV states | `0` | `0` | `303 / 303` |
| Previous draft post-`shared_head_norm` hidden vs frozen normalized target hidden | Same token `303` at position 2; same first draft input and history | `12.85612` | `2.09076` | `28211 / 279` |

`run.exit` was `0`. The 17 array hashes in `vectors.sha256` were verified, and the first and third rows were recomputed from their 248,320-element arrays outside the exporter. Scratch path is `/tmp/h27-mtp-cpu-reference.20261116.PtxlKl`, CPU exporter SHA256 `d744eb6f72452bca448c770de388fda66c76b903b76d057ff61703480cdd4c76`, vector manifest SHA256 `df5a920cd1d689ec5f1880613fe8319b5367d6eb924d7e5f9a2ab161cf8e1cd8`. This isolates input semantics in the independent CPU model for a fixed history. It does not yet measure HERMES CUDA draft parity or acceptance gains.

The independent target capture for `[6205,161421]` chose token `3687` at position 1. That token ranked fourth with raw draft input and second with normalized draft input. Both drafts proposed `303`, so both would be rejected at this position. The pos2 feedback comparison is a tentative draft-chain test, without a verified acceptance at pos1.

On the captured 5,120-element `l_out-63`, a host RMS reduction in double precision and a CPU replay of PP2's 512-lane FP32 reduction both reproduce the exported `h_nextn` exactly. The check uses the real `output_norm.weight` and epsilon `1e-6`. This supports the host normalization used for CLI verification on this captured vector. See `norm-check-rounding.json` in the scratch directory above.

## Results of real GPU verification (2026-11-13)

SM120 GPU pair: 2× RTX 5060 Ti 16GB, real `Qwen3.8-27B-Uncensored-NVFP4-MTP.gguf`. Isolated scratch folder `/tmp/hermes_w5_mtp_20261113/build`, current project PP2 source copied and linked there. Commands above completed with `timeout 120`, exit 0. No live services restarted or production sources modified by the experiment.

| Test | Prompt length | Verified new target tokens | MTP accepted proposals | Rejected | Full target logits | Draft GPU rewind | Hidden vs prefill |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `test_mtp_gpu_scratch verified` | 11 | 5/5 target-only identical | 3/4 | 1 | max abs 0 | max abs 0 | max abs 0 |
| `test_mtp_gpu_scratch verified-b` | 13 | 5/5 target-only identical | 2/4 | 2 | max abs 0 | max abs 0 | max abs 0 |

The test also compared target full-prefill logits against incremental target logits over the entire vocabulary: max abs 0 on both prompts. MTP prompt-history warmup matched teacher argmax on 6/10 (A11) and 8/12 (B13), respectively. Rejections are visible and the next target-only state remains identical on every following step. The five emitted A11 greedy tokens were `[271,248068,198,760,1156]`.

The standalone `hermes_mtp_generate_scratch --compare-target-only --verify-rollback --verify-prefill-hidden` also exited 0 with `target_only_matched=true`, outputting exactly the A11 IDs above. Timings from that run: model upload 4.36s; prompt seed 5255.048 ms; **verified MTP generation 1957.605 ms vs target-only generation 1787.733 ms** for five emitted tokens. The MTP path took approximately **9.5% longer** in this comparison; no speedup or speculative throughput is asserted. MTP draft time, including prompt warming, was 470.663 ms. Generation timings and seed timings are separate; `MTP_SUMMARY` prints them separately.

Resident model weights: GPU0 8.770 GiB and GPU1 9.561 GiB. With two simultaneous target decode states initialized for the strict test, GPU0 used ~9948 MiB and GPU1 ~11563 MiB. GPU usage returned to normal idle allocations (486 MiB/1289 MiB) after the tests, and GPU exclusivity was released.

Build verification: `nvcc -std=c++20 -O2 -c distributed/mtp_gpu.cu`, `nvcc -std=c++20 -O2 -c distributed/test_mtp_gpu.cu`, and `g++ -std=c++20 -Wall -Wextra -Wconversion -c tools/hermes_mtp_generate.cpp` all passed offline. A complete scratch CMake build including CUDA device linking built both runnable binaries successfully. System prebuilt `libhermes_pp2.a` was initially stale and lacked newer public overloads; the scratch binary used an up-to-date PP2 **source copy**, with no writes to production build/services.

## Release gate

Before any default enablement or speed claim: validate `xnbuf` versus the normalized prefill hidden, finite draft logits, positional KV replay, and exact generated token IDs vs independent target-only on multiple real prompts including forced draft rejections. Then implement a proper batched target verification + accepted-prefix state commit/rollback interface in PP2 and measure accepted tokens per target call and end-to-end tokens/sec on the actual checkpoint. Preserve the current target-only path as rollback.
