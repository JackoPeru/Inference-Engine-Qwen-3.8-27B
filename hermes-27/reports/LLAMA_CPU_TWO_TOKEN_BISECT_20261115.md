# llama.cpp CPU Two-Token GDN Bisect — 2026-11-15

## Status

**COMPLETE — no PP2 formula change justified by this evidence.** Authenticated CPU captures and PP2’s independent CPU formula agree through Q/K/V normalization, beta/gamma, both recurrent positions, and gated output within FP32 rounding. First non-bit-exact post-convolution stage is Q/K normalization; its error is at most `1.79e-7`, with no mathematical mismatch demonstrated.

## Changes

- Added [compare_llama_cpu_gdn_two_tokens.py](../experiments/compare_llama_cpu_gdn_two_tokens.py). It verifies the pinned manifest and all 14 callback files before reading them, then compares captured stages with CPU-derived PP2/source-equation replays.
- Added this report. No PP2 kernel, source pin, existing verifier, or prior test changed. No push performed.

Comparator SHA256 at the first replay: `b9741f172e43427b03252bb98cb3cd9859882c247cea12a73e69037fd52d69bf`. The current reader also exposes explicit opt-in support for the extended manifest below.

## Provenance and validation

- Target: `matteo@hermes`; Python `3.12.3`, NumPy `2.5.3`; all BLAS/OMP thread caps set to 2, process run at low CPU/I/O priority.
- Prompt IDs `[6205, 161421]`, positions `[0, 1]`, layer 0, one contiguous CPU decode batch, `n_gpu_layers=0`.
- Capture manifest SHA256: `a903912836711a1b3566e3db5a357dac9f823601b4a28d5187b6e94b1bf80d4a`.
- GGUF SHA256: `db17acbca53da5a7b0e861175b198cc6fd467865e99d1ad53d9dca584257a1a1`; size `19,694,360,544` bytes.
- Independent CPU verifier exited `0`: `VERIFIED_FULL_GGUF_LIBS_AND_TENSORS stages=14 positions=0,1, not downstream quality parity`.
- Comparator exited `0`: `CAPTURE_AUTH_PASS ... callbacks=14 positions=0,1` and `COMPARE_PASS_CPU_ONLY`.
- All capture file hashes, byte counts, finite values, declared dimensions, token axes, CPU buffers, and source strides passed. The exporter gathers strided source views into compact ne0-fastest files; in particular, `v_conv_predelta` has a source token stride spanning the original 10,240-channel tensor. Comparator validates that metadata without mistaking it for the compact file layout.
- First comparator attempt stopped on an overstrict contiguous-source-stride assumption for `v_conv_predelta`. Inspection of the capture exporter confirmed row-wise gathering of strided views into compact output; comparator now validates source stride metadata separately. The rerun passed all hashes and comparisons.
- Source guards passed. Key SHA256s: PP2 `distributed/pp2_fwd.cu` `31fac23561ee1d3f05a46253692c6ce99e4b9b6409c285d2863366bf756e250d`; `kernels/src/gdn_step.cu` `a432d5ce57467320e232ec48ab19ca659c387394ad7e8a8ad70f5bd207b8d183`; llama `qwen35.cpp` `ef973e9c789eb52ef27a77e0b1f36c6f41a378733a994d41b5924e3be012f671`; `delta-net-base.cpp` `5e3b318953f854b3825dd7cfe4b483ca7935cd5f6680438a3ece4be9b4d5428f`.
- Reused existing `llama_gdn_layer0_independent_cpu_ref.py` and `reliability_layer0_gdn_q8_cpu.py`; their SHA256s matched the execution checkout: `937cf37200e3709c6175eef47769510f0a19740b762d44b5da038ae7841cd4b1` and `f314df6cf4c0eccf97c0402b01f91faa125963f10f55acdcdbf1af5e56ff1d37`.

## Numeric comparison

`max_abs` and RMSE compare the listed candidate against the authentic llama CPU callback, except the “PP2 vs source equations” row, which compares two CPU-derived replays on the same authentic inputs. Captured Q/K are pre-delta, unscaled, 16-group tensors. PP2’s Q is scaled by `1/sqrt(128)` and Q/K are repeated by `value_head % 16` before recurrence.

| Stage / candidate | Position 0 max_abs / RMSE | Position 1 max_abs / RMSE |
|---|---:|---:|
| Q normalized, unscaled, PP2 formula vs llama capture | `5.96e-8 / 4.61e-9` | `5.96e-8 / 5.65e-9` |
| K normalized, PP2 formula vs llama capture | `1.79e-7 / 8.13e-9` | `8.94e-8 / 6.10e-9` |
| V split from same captured convolution vs llama capture | `0 / 0` | `0 / 0` |
| Captured beta vs PP2 CPU projection + sigmoid | `1.19e-7 / 2.73e-8` | `1.19e-7 / 3.16e-8` |
| Captured gamma exponent vs PP2 CPU alpha/softplus path | `2.38e-7 / 3.94e-8` | `1.19e-7 / 2.76e-8` |
| Captured GDN output vs llama-source FP64 equation replay | `2.98e-8 / 8.38e-10` | `8.94e-8 / 2.04e-9` |
| Captured GDN output vs PP2 FP32-state replay, same captured Q/K/V/beta/gamma | `2.98e-8 / 6.13e-10` | `1.19e-7 / 2.03e-9` |
| PP2 replay vs llama-source equation replay, shared authentic inputs | `2.98e-8 / 5.87e-10` | `5.96e-8 / 1.64e-9` |
| Captured GDN output vs PP2 from same captured conv and captured beta/gamma | `8.94e-8 / 1.87e-9` | `1.49e-7 / 3.23e-9` |
| Captured final gated output vs full PP2-derived replay | `2.68e-7 / 6.94e-9` | `2.38e-7 / 6.46e-9` |

The alpha/gamma reconstruction used unquantized captured `attn_norm` with GGUF F32 alpha weights and the source `softplus` equation. Beta reconstruction used Q8_1-quantized captured `attn_norm` with GGUF NVFP4 beta weights. Their ranges matched the captures: beta `[0.14687279, 0.99534875]`; gamma `[-5.9234395, -2.73675e-7]`. Position 0 gamma has no effect with zero prior state; position 1 exercised decay.

For gated output, raw `z` was not captured. Comparator derived `z` from `blk.0.attn_gate.weight` and Q8_1 input, then replayed gated RMS from authentic `attn_output`; that replay matched authentic `final_output` within `2.39e-7` max absolute error. This validates the composite stage numerically but cannot isolate raw-z projection error from gated RMS rounding.

### Output projection, residual and post-attention norm

The comparator feeds the same authentic `final_output-0` into the actual `blk.0.ssm_out.weight` matrix under three activation representations. The reference is `linear_attn_out-0`.

| Activation | Position 0 max_abs / RMSE | Position 1 max_abs / RMSE |
|---|---:|---:|
| Q8_1 | `9.54e-7 / 1.49e-8` | `9.54e-7 / 1.50e-8` |
| BF16-RNE | `0.02341 / 7.18e-4` | `0.02883 / 8.83e-4` |
| FP32 | `0.00642 / 6.43e-4` | `0.02566 / 8.63e-4` |

The actual BF16 embedding plus captured projection exactly reproduces `attn_residual-0`. Applying the GGUF F32 post-attention norm to that captured residual exactly reproduces `attn_post_norm-0`. The Q8_1 agreement isolates an activation precision difference at this projection. The existing PP2 CUDA decode feeds BF16 to this projection. Its physical error across these stages and the effect on full-vocabulary logits remain to be measured.

## Commands and evidence

Full-GGUF/capture verification:

```sh
ssh matteo@hermes "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1; nice -n 19 ionice -c 3 /opt/hermes/runtimes/exllamav3-venv/bin/python /tmp/h27-codex-llama-cpu-20261114/source/tests/reliability_layer0_downstream_callback_verify_cpu.py --verify /tmp/h27-codex-llama-cpu-20261114/artifacts/capture/manifest.json --runtime-lock /tmp/h27-codex-llama-cpu-20261114/artifacts/runtime.lock --expected-model-sha db17acbca53da5a7b0e861175b198cc6fd467865e99d1ad53d9dca584257a1a1 --expected-libllama-sha 1808cdacc648557fe4b62247020e9cc2b7902e75c6138312b71920848fdaf5cb --tracer-exe /tmp/h27-codex-llama-cpu-20261114/artifacts/downstream_callback_trace_cpu"
```

Two-token comparator (script ran from `/tmp`; its implementation is this report’s linked experiment):

```sh
ssh matteo@hermes "nice -n 19 ionice -c 3 /opt/hermes/runtimes/exllamav3-venv/bin/python /tmp/h27-codex-llama-cpu-20261114/compare_llama_cpu_gdn_two_tokens_nov15.py --manifest /tmp/h27-codex-llama-cpu-20261114/artifacts/capture/manifest.json --gguf /home/matteo/hermes-27/models/Qwen3.8-27B-Uncensored-NVFP4-MTP.gguf --source-root /tmp/h27-codex-audit.6lmRjt/src --llama-root /tmp/h27-codex-llama-cpu-20261114/source/llama-mainline --out /tmp/h27-codex-llama-cpu-20261114/llama_cpu_gdn_two_token_with_projection.json"
```

## Judgment and gaps

- No PP2 formula modification is supported: Q/K/V, beta/gamma, both recurrence positions, and gated replay agree at roughly `1e-7` maximum absolute error. Observed differences fit FP32 rounding/reduction-order differences between llama CPU, the NumPy CPU model, and PP2’s formula.
- First measurable post-convolution difference is Q/K normalization. V is bit-exact. This narrows the first arithmetic residual to normalization/reduction rounding; it does not establish a faulty formula.
- Recurrent state and alpha are derived. The last authenticated downstream tensor is `attn_post_norm-0`; FFN and full logits remain unverified by this bisect.
- This was CPU-only, bounded to two tokens and layer 0. No PP2 CUDA, GPU, full-model inference, or serving process was run. CPU parity does not prove CUDA backend parity.

## Extended llama CPU capture through FFN

A separate two-token llama.cpp run captured 17 layer-0 callbacks. The original 14 callback hashes and both greedy IDs are unchanged. The three additional callbacks are `z-0`, `ffn_out-0`, and `l_out-0`. The tracer initially reported `post_ffn-0` absent. In this graph, the control-vector pass returns the same tensor when no control vector is applied, and `cb(..., "l_out", ...)` renames the residual node. `l_out-0` equals the sum of captured `attn_residual-0` and `ffn_out-0` element for element at both positions.

| Layer-0 operation | Input representation | Maximum absolute error at positions 0 / 1 |
|---|---|---:|
| Raw gate projection `z` from captured `attn_norm` | Q8_1 | `1.91e-6 / 1.91e-6` |
| Raw gate projection `z` from captured `attn_norm` | BF16 | `0.02494 / 0.02485` |
| FFN from captured `attn_post_norm` | Q8_1 | `2.38e-7 / 5.96e-8` |
| FFN from captured `attn_post_norm` | BF16 | `0.003989 / 0.005113` |

The FFN replay reads the checkpoint's actual gate, up and down weights in row panels. Both paths apply SiLU to the gate, multiply by the up projection, and use the selected activation representation for the down projection. The result isolates activation precision at layer 0. Scope is two tokens, with no PP2 CUDA execution or full-vocabulary comparison.

- Hermes scratch: `/tmp/h27-codex-cpu-full-layer0.0CrTQX`. The tracer source differs from the earlier CPU tracer only by allowing `l_out`. Source SHA256 `4b52b96ae285c6ec5d9e1097f3bb0343939bdd1b1d4caa636e7e5181ee762158`, binary SHA256 `d2ccf1e8cd975c71ea8467bd626235ff0d2e65051638587da5c3f6c50150e87e`.
- Capture: `full/manifest.json`, SHA256 `9b84e411334889a949f8d71150db58b5646349c165f8ae3d4345b3aa84b6ec23`. The independent CPU verifier checked the complete GGUF, loaded libraries, exporter and all 17 tensors. See `full-verified.log`.
- CPU replay: `raw_z_precision_replay.py` and `ffn_precision_replay.py`, with results `raw-z-from-authentic.json` (SHA256 `14e7b0cede342e4576f937a0065bd7989db40c7a93692771518d5f845fd35170`) and `ffn-from-authentic.json` (SHA256 `7e19c0448ddcebc1221a923f7e59a431a8a8bd3678f7c111e6bae6b52d68e465`).

## Prepared PP2 capture

The matching two-position tracer was compiled and linked against the current GGUF loader on Hermes. Binary `/tmp/h27-codex-audit.6lmRjt/trace-nov15.gbQwc4/hermes_generate`, SHA256 `b5e48275503c555f0fb386aa77c4e48292b9106ee969a718543d6b264e0444dd`. Instrumented `pp2_fwd.cu` SHA256 `b1c1ab79f7cc21a623d52cc1e85c172cd0768e0a7f7150aa6dca9adb05bf9268`.

When both GPUs are available for the test, use plain serial decoding on `--prompt-ids 6205,161421 --max-new-tokens 1`. Set `HERMES_SCRATCH_LAYER0_TRACE_DIR` to a fresh canonical `/tmp/h27-*` directory and `HERMES_SCRATCH_LAYER0_POSTFFN_DIR` to a separate directory with the same path followed by `-postffn`. Compare the physical layer-0 tensors with the two-token llama captures before changing the CUDA arithmetic. Both GPU validation and the independent 12-output full-vocabulary gate remain pending.

After the PP2 process exits, use the CPU comparator in the staged source tree. Set `pre` to the actual capture path and `out` to a new JSON file outside both capture directories.

```sh
audit=/tmp/h27-codex-audit.6lmRjt
tracer="$audit/trace-nov15.gbQwc4"
model=/home/matteo/hermes-27/models/Qwen3.8-27B-Uncensored-NVFP4-MTP.gguf
/opt/hermes/runtimes/exllamav3-venv/bin/python -B \
  "$audit/src/experiments/compare_pp2_trace_llama_cpu.py" \
  --pp2-pre-dir "$pre" --pp2-post-dir "$pre-postffn" \
  --llama-manifest /tmp/h27-codex-cpu-full-layer0.0CrTQX/full/manifest.json \
  --gguf "$model" --pp2-source "$audit/src/distributed/pp2_fwd.cu" \
  --pp2-trace-source "$tracer/pp2_fwd.cu" --pp2-binary "$tracer/hermes_generate" \
  --max-abs 1e-5 --max-rmse 1e-6 --out "$out"
```

The command reports 14 mapped stages per position through the FFN residual, with separate fields for the first nonzero difference and the first threshold exceeded. The Q/K mapping expands the 16 llama heads to 48 with `h % 16` and scales Q by `1/sqrt(128)`. The pinned PP2 tracer omits raw `z`. The thresholds shown are for diagnosis. Both reference manifests were accepted up to the PP2 inventory check, which rejected the missing sidecars without writing a result.

## Full-vocabulary check of the CPU reference

The real GGUF exporter evaluated the frozen short prompt `[6205,161421,303,220]` and three greedy steps, one token at a time. The CPU-only llama.cpp build and both historical CUDA traces generated `[20,173429,58902]`. That aligns the comparison history at all three steps. All rows cover 248,320 FP32 logits.

| Step | llama CPU vs llama CUDA max abs / RMSE | llama CPU vs historical HERMES CUDA max abs / RMSE |
|---|---:|---:|
| 0 | `0.20424 / 0.04244` | `0.19463 / 0.03810` |
| 1 | `0.15385 / 0.03053` | `0.13683 / 0.02690` |
| 2 | `0.12861 / 0.02426` | `0.12583 / 0.02522` |

The llama CPU/CUDA RMSE exceeded `0.02` on all three steps, despite identical top-10 membership. Subtracting the mean logit difference still leaves RMSE `0.03531`, `0.02953`, and `0.02426`. This is a comparison against historical CUDA artifacts, so the relative contributions of backend kernels and build configuration remain unresolved. For the strict full-vocabulary gate, collect a fresh llama.cpp CUDA reference and a fresh PP2 trace in the same release session, with the two model runs executed sequentially. Keep the CPU callbacks for locating layer-0 differences.

CPU output and provenance are in `/tmp/h27-cpu-vocab.0soPyi`. The process used a single low-priority CPU thread, zero GPU layers, a 3 GiB cgroup memory limit and zero swap. Its manifest (`cpu-manifest.json`, SHA256 `c953cf565f2c7d8c14dac66423be3a8b9201c2877a4e167773fe645caa20909a`) hashes the exact checkpoint, actual exporter, and the three complete arrays. `diagnostic.json` (SHA256 `1fe6bf3b87e1db56059f61f2652f81b298ddf0d3df53ebe9823f9158c224de6e`) records comparisons to the historical manifests with original binary and trace hashes verified. Both GPU validation and the independent 12-output gate remain open.

## Same-hidden BF16 output-head check, 2026-11-16

The authenticated llama.cpp CPU capture supplies the 5,120-element post-`output_norm` hidden for `6205@0` and all 248,320 output logits from the same evaluation. The head-only replay mapped BF16 `output.weight` from the checkpoint in 256-row panels. Using the pinned CPU library's own `ggml_cpu_fp32_to_bf16` and `ggml_vec_dot_bf16` reproduced **all 248,320 logits bit-for-bit**, including greedy token `161421`.

Independent FP64 accumulation over the full vocabulary differs from the captured CPU logits by max abs `0.01783460` and RMSE `0.00317252` with the original FP32 input. Using BF16-rounded input reduces those values to `1.91e-6` and `2.60e-7`. Both reproduce the greedy token. This measures the CPU head's input conversion on the captured hidden. The inspected CUDA MMVF path accepts FP32 input for BF16 weights under its single-column dispatch conditions. A physical capture is still required to identify the executed CUDA dispatch and measure the head-only contribution to the release comparison.

A CPU replay of the PP2 warp4 head reproduces its four FP32 fused accumulators per lane and shuffle reduction. It differs from the PP2 scalar FP64 replay by max abs `2.15e-6` and RMSE `3.03e-7` across all rows with the same unrounded input. This bounds the PP2 accumulation-order effect for this hidden vector. Both results choose `161421`.

Scratch evidence on Hermes is in `/tmp/h27-codex-head-native-sample-jcNW0i`. The full GGUF and all 17 captured vectors passed their prior SHA256 pins. `native-full.json` SHA256 `f0352b79f0a687670f3cc93c85757a638abb761d7958c0867d91e9225e1274a3`. `fp64-full.json` SHA256 `3a22713c7598930c256c27484bde935f3f0f84835b3dafafaf3f5689113dd8a2`. `warp-compare.txt` SHA256 `05875873de9631a5c338832031b22cf79b120e915c62608d6641313a34d8e5c3`. The independently compiled warp4 replay source is `/tmp/h27-e5-head-only.20261116.Er9OGW/head_e5.cpp`, SHA256 `cb83e0c562c2c190920adb5fc5357129408ecde26490aea552273c14e8a47797`.

## Layer 3 full attention, 2026-11-16

Independent llama.cpp CPU evaluated `[6205,161421]` in one contiguous batch at positions `[0,1]`. The callback capture recorded ten layer-3 tensors and the runtime reported 256 cache cells with FP16 K and V. The first attempt stopped at a duplicate `Vcur` callback. A fresh capture filtered K/V to the post-RoPE/reshaped `[256,4,2,1]` views.

The pinned GGML CPU library reproduced `attn_pregate-3` **bit for bit at both positions** when fed the captured Q, K and V, 24 query heads and four KV heads, the causal mask, attention scaling `1/16`, and the default FP16 cache. Keeping those inputs fixed, cache alternatives produced the following errors against the captured pre-gate tensor.

| K / V cache | Position 0 max abs / RMSE | Position 1 max abs / RMSE |
|---|---:|---:|
| FP16 / FP16 | `0 / 0` | `0 / 0` |
| FP16 / FP32 | `4.79e-4 / 1.08e-4` | `1.71e-3 / 1.91e-4` |
| FP32 / FP16 | `0 / 0` | `1.92e-3 / 1.63e-4` |
| FP32 / FP32 | `4.79e-4 / 1.08e-4` | `1.54e-3 / 2.11e-4` |

In this CPU kernel, changing K precision also changes the query dot-product representation. Changing V precision changes storage and the online value accumulator. Position 0 has a single visible value, so K precision changes no output there. These are same-input GGML CPU measurements. The effective CUDA dispatch and resulting PP2 full-vocabulary difference remain to be measured.

The independent PP2-equation replay rotates the first 64 Q/K dimensions in split-half order. It matches llama's rotated Q and K exactly at position 0 and within max abs `2.38e-7` at position 1. The PP2 attention replay applies `query_head // 6`, the causal prefix and a 256-element FP32 reduction before softmax. It matches the native GGML FP32-cache result with RMSE `0` and `1.12e-7`. Removing RoPE gives RMSE `0.05050` at position 1. Using `query_head % 4` gives RMSE `0.66737` and `0.89707`. Exposing token 1 to query 0 gives RMSE `0.64756`. Gate replay on the authentic pre-gate tensor matches within max abs `1.19e-7`.

For the GGUF `blk.3.attn_output.weight` projection, a CPU Q8_1 replay on the authentic gated input reproduces the projected tensor with RMSE `7.60e-9` and `3.17e-8`. Applying BF16 activation rounding to the same input changes the projection by RMSE `2.85e-4` and `7.55e-4`. Switching the cache from FP16 to FP32 while holding the BF16 projection path fixed changes that projection by RMSE `1.44e-5` and `2.37e-5`. These values isolate two differences on the sampled block and positions. They do not measure accumulation across all 64 layers.

- Capture manifest on Hermes is `/tmp/h27-codex-cpu-full-layer0.0CrTQX/layer3-authcpu-20261116-yV5211/manifest.json`, SHA256 `3040d4f87d04e7bdc4150a646d2f4922ccb9f5b08a0ddfe81402ed54609d5dc7`.
- Independent native replay is in `/tmp/h27-codex-block3-ggml-replay-RiCYeW`. `native-comparison.json` SHA256 `e0c4e6b4871ef9f68ebf225c5cbe09a15fdd00902f89527e16d394d3d22505c3`. `split-cache.json` SHA256 `a402537c4df5e9a7d1672bc1a0b11a805c3838c77a924eb6783bee9911e5adc7`. `pp2-math.json` SHA256 `1cbe22c1d17b8df226d39fa4b0010a59c6bdc81e289826db8b83f41cf7b904f8`. `projection.json` SHA256 `8bfeaffb9ae97443d5fc27731a711e13ca2bd1c02b0e4bbdd01055b92fd1ad21`.
- The layer-3 exporter reused the earlier scratch source path `trace_with_l_out.cpp`. The earlier source was recovered byte-for-byte as `/tmp/h27-codex-block3-ggml-replay-RiCYeW/original-layer0-trace.cpp` at the original SHA256 `4b52b96ae285c6ec5d9e1097f3bb0343939bdd1b1d4caa636e7e5181ee762158`.

## Native CPU NVFP4 activation type

The CPU library linked by both captures reports `GGML_TYPE_Q8_0` as its NVFP4 dot operand via `ggml_get_type_traits_cpu(GGML_TYPE_NVFP4)`. A replay called that compiled library's quantizer and dot function on the captured activations and the raw GGUF weight rows. It reproduced all four captured projections **exactly** at positions 0 and 1: `blk.0.attn_qkv.weight`, `blk.0.attn_gate.weight`, `blk.0.ssm_out.weight`, and `blk.3.attn_output.weight`.

The Q8_1-based mathematical replays above reproduce these CPU captures to FP32 rounding at the tested inputs. The actual CPU operand is Q8_0. This distinction matters when comparing the CPU results with llama.cpp CUDA, whose NVFP4 MMVQ implementation has a Q8_1 path. CUDA backend dispatch must be established on the physical comparison run. The checkpoint index lists 448 NVFP4 matrices in the 64 base layers and contains no auxiliary `input_scale` or `weight_scale` tensors.

Native replay on Hermes is in `/tmp/h27-codex-q8-native-3u6a1o`. Source SHA256 `f604dff38b67614e06693b2a801b03f00e44dab832635f04762e3314b7afc07e`. Result SHA256 `bfe46d722752d37cd332590ef9e8476354b98f3643f6f1907ffe72c7919f57e8`.

A source-derived CPU replay of CUDA's Q8_1 quantizer (`amax/127`, ties away from zero, FP16 scale storage) produced the same 45,056 int8 codes and 1,408 FP16 scales as the native CPU Q8_0 quantizer on eight authentic activation rows from layers 0 and 3. The NVFP4 MMVQ dot uses only the Q8_1 scale and codes. It does not use the extra sum field. This comparison rules out a Q8 format-code difference on the sampled inputs. It does not run CUDA or prove behavior on activations from other layers. See `q8_variants.json` in the same scratch directory, SHA256 `53d504b856c2695da2f939c5b811edfb873e649dff415008638d97819ac0f0fd`.

## Full-model CPU cache and Flash Attention comparison

The exporter opened the same authenticated GGUF once and evaluated the four historical release prompts in fresh serial contexts. The three configurations were FP16 cache with Flash Attention enabled by auto dispatch, FP16 cache with Flash Attention disabled, and FP32 cache with Flash Attention disabled. The effective modes, cache types and all 12 successful context runs were verified in the runtime log. The exported histories use the same historical tokens at each step. The checker validated 36 complete vectors of 248,320 logits, recomputed their argmax and confirmed the file hashes. All 36 argmaxes match the historical tokens. The three short-prompt baseline vectors match the earlier independent CPU run bit for bit.

| Change | Median RMSE | Worst RMSE | Worst max abs |
|---|---:|---:|---:|
| Disable Flash Attention with FP16 cache | 0.03802 | 0.20941 | 1.03428 |
| Upgrade cache to FP32 with Flash Attention disabled | 0.03909 | 0.16707 | 1.00448 |
| Apply both changes | 0.03845 | 0.08708 | 0.35045 |
| CPU FP16 with Flash Attention vs historical llama.cpp CUDA | 0.04399 | 0.07665 | 0.68565 |
| CPU FP32 without Flash Attention vs historical llama.cpp CUDA | 0.04044 | 0.07124 | 0.78047 |

All 12 rows in each comparison exceed RMSE 0.02. Both single-change peaks occur at the first output of the four-token prompt. The differences measured at layer 3 can be amplified by full-model inference. These runs establish why CPU cache or Flash Attention variants cannot substitute for the independent CUDA numerical gate. They do not establish which change would improve PP2 relative to the effective CUDA backend.

The exporter and raw capture are in `/tmp/h27-kv-cpu-factorial-20261116-9k4r0V` on Hermes. Exit 0, 36 files. The independent history/hash contract and analysis are in `/tmp/h27-codex-kv-analysis-5USZu9`. `contract.json` SHA256 `2e4bf03e0faabb957c3d96e17cc96e36c15af3ded19e46344e23da563c1570d8`. `results.json` SHA256 `c9e1ec7ab05a6e1fbeebe9b4e2ad0238f4c9dc13cd88fd9bab44fccf96581b8e`.

## BF16 activation and FP32 accumulation control

An isolated CPU replay of PP2's scalar NVFP4 projection uses the actual `blk.3.attn_output.weight` bytes, the authenticated two gated input rows, BF16 input rounding, and the same 256-lane grouping and FP32 tree reduction as the CUDA source. It agrees with FP64 accumulation on the same BF16 operands to RMSE `1.53e-9` and `8.60e-9`. Against the authentic Q8_0 projection, RMSE is `2.85e-4` and `7.55e-4`. The operand representation dominates the accumulation-order effect for these two inputs. This replay does not execute a CUDA kernel.

The source and report are in `/tmp/h27-codex-bf16-analysis-ux5E9L` on Hermes. `replay.cpp` SHA256 `0beca4069ddb9889e6f3c665e230c69f5345a0aaef14ff8163e6adc7ad3ab263`. `replay.json` SHA256 `52eba14025f6f0ad49c63ad906874f5b1aa19172a5141547e9cff7159a723c1d`.

An independent relink replaced only the CPU GGML object that owns the type traits. The resulting library reports `GGML_TYPE_BF16` for the NVFP4 dot and sets `nrows=1`. Its native dot consumed BF16 in all four authenticated projection replays. On the two layer-3 output rows it agrees with the independent BF16-input FP64 oracle to RMSE `4.91e-9` and `2.07e-7`. Compared with the authentic Q8_0 projections, the layer-0 QKV shift is RMSE `0.00597` and `0.00630`. The independently relinked library SHA256 is `7a004b66447407cd67d244342345149966cb65031efa67ad11a4ecb91dd822b5` and the four-projection result `native-candidate.json` SHA256 is `04e330cb73c4a18784f63a1faf2d75e67946e5d3751d522cd5c1a1727658fbed`.

A GGML `mul_mat` graph with the authentic layer-3 weights and both F32 activation rows exercised planning and packing with both libraries. The base graph reproduced the captured Q8_0 projection bit for bit. The graph with the replacement CPU library selected BF16 and reproduced the independent direct BF16 dot bit for bit. Graph source SHA256 `74c914aecf2717b729665ff34ed40f968cf0a6ced9b1dde8b3466900a20c64f5`. The result establishes dispatch for this isolated graph. Full-model dispatch and propagation require the model-level A/B.

### Full-model scalar A/B on the four-token prompt

The same exporter and llama.cpp graph used the same checkpoint, FP16 cache, automatic Flash Attention (resolved enabled), and frozen token history. The Q8_0 control reproduced three earlier CPU logit vectors bit for bit. The candidate swaps exactly one compiled GGML object to feed BF16 instead of Q8_0 to the NVFP4 dot path. The runtime log and actual linked-library path verify the replacement. All three argmax token IDs are `[20,173429,58902]`.

| Generated position | CPU Q8_0 vs historical PP2 CUDA RMSE | CPU BF16 vs historical PP2 CUDA RMSE | CPU BF16 vs historical llama.cpp CUDA RMSE |
|---:|---:|---:|---:|
| 0 | 0.038102 | 0.018313 | 0.060210 |
| 1 | 0.026896 | 0.006430 | 0.025947 |
| 2 | 0.025221 | 0.006108 | 0.026268 |

The scalar BF16/Q8_0 change itself has worst RMSE `0.044589` and worst max abs `0.215930`. BF16 materially shifts the CPU graph toward PP2 on this frozen short history. It does not establish that a different PP2 kernel will match llama.cpp CUDA. The scalar run was deliberately stopped after this successful first prompt to avoid spending about 10 minutes per short context. Its raw files were preserved and hashed before switching to the vectorized CPU version. `scalar-short-results.json` SHA256 `76a2a57fca850b7a2506d7915722af60ffd03492f490e9728a9b8a116cf2d25a` in the same scratch directory.

### Full-model vectorized BF16 A/B on all four prompts

The CPU NVFP4 decoder uses a 256-by-16 lookup to unpack each possible UE4M3/E2M1 value into BF16. All entries are represented exactly, verified at table generation. GGML's native BF16 dot then uses FP32 accumulation. On the two real layer-3 gated inputs, the vectorized projection matches the BF16-input FP64 oracle to RMSE `1.51e-9` and `8.89e-9`. The short-prompt full model distinguishes the accumulation orders: scalar vs vectorized BF16 RMSE is `0.018505`, `0.009163`, and `0.007217`, so their logits are reported separately.

The vectorized candidate completed all four teacher-forced prompts with three 248,320-logit vectors each, exit 0. It linked the same llama and GGML base libraries as the Q8_0 control, using the independently relinked CPU library for the NVFP4 BF16 dot. All 12 greedy tokens match.

| Comparison, across 12 outputs | Median RMSE | Worst RMSE | Worst max abs |
|---|---:|---:|---:|
| CPU Q8_0 vs historical PP2 CUDA | 0.037834 | 0.067108 | 0.433460 |
| CPU vectorized BF16 vs historical PP2 CUDA | 0.010379 | 0.019529 | 0.152255 |
| CPU vectorized BF16 vs CPU Q8_0 | 0.036284 | 0.070408 | 0.418422 |
| CPU vectorized BF16 vs historical llama.cpp CUDA | 0.045647 | 0.056493 | 0.528924 |

The BF16 CPU variant is closer to historical PP2 at all 12 positions than the Q8_0 CPU baseline. All 12 comparisons to historical llama.cpp CUDA still exceed release RMSE 0.02. This experiment identifies NVFP4 dot arithmetic as a major contributor to the observed backend difference on these prompts. The PP2/llama.cpp CUDA acceptance run still needs a fresh independent reference on the physical GPUs.

The build and outputs are in `/tmp/h27-codex-bf16-analysis-ux5E9L`. Vectorized CPU library SHA256 `a5b7a2e08c0dae0d6cf9941c64933ca06aa1b2bd9d3072de84d9d6f11a7524a5`. The independent comparator verified every raw hash and teacher history. `vectorized-results.json` SHA256 `eea090f9eaee3e7094d9504704a5ad099d80b1abb75567041ef242127a2c5957`.

### Earlier first-token discrepancy on the chat prompt

The archived PP2 run generated `[2,220,109266,248046]` on the 21-token chat prompt. The later archived A/B run in `/tmp/hermes-advisor.hPxwCF/ab.84TlQI` used identical IDs and produced `[66,21817,248046]` with zero prefill/decode discrepancy. Its source uses stored `ssm_a` directly and maps Q/K via `h % 16`. Both changes appear in PP2 and E2 in commit `8b76b20`. The A/B changed both semantics, so it does not isolate either one as the sole cause.

For the same 21 prompt IDs, the archived older E2 logits choose token `2`. The corrected historical PP2 CUDA, independent llama.cpp CUDA and current llama.cpp CPU traces all choose `66`, with the same top three `[66,34,171786]`. Against those three, the older E2 vector has RMSE `2.843`, `2.838` and `2.885` respectively. The earlier first-token failure and the remaining full-vocabulary gate have different evidence and error scales. The older E2 archive predates the correction, so it cannot serve as a current correctness reference.

Archived paths on Hermes: `/tmp/hermes-advisor.hPxwCF/chat.log` SHA256 `0475b18c79adc0c5cd3503e088035c5cd54f25cdcefb69a7e137099a7408ac12`. The corrected A/B `out.jsonl` SHA256 is `2eab99558a032d7fca931ea37fba31831ada93d2c2c38b1001609bc9afd519dd`. The E2 `/tmp/e2_chat_logits.bin` SHA256 is `6ec267c597c271982f88cbd326170ac001ed88be791e548e1700b6d64f639dbc`.

## Fresh independent CUDA comparison preparation

The current C API exporter compiled and linked from the workspace source against installed llama.cpp `4da6337767f973e2b4d0797e5b323d77d8565e4a` in `/tmp/h27-codex-ready-vocab-jYdMP7/reference` on Hermes. The CUDA-linked executable SHA256 is `e8f58d8e185c273e391e920639dfacdc4e457b395e5cf07bee57ed96d162a731`. Its `libggml-cuda.so.0` SHA256 is `9830b1f316aceec2c8c3b980201f58d28703d6fa67fbac336ef1bb401b2cc235`. The separately CPU-linked exporter read tokenizer metadata successfully with vocabulary 248,320 and EOS 248046. The CUDA-linked exporter has been built and its ELF dependencies resolved. Device execution is pending.

`frozen-inputs.json` records the four exact prompts and three generation steps from the authenticated historical manifest. `reference/dispatch-inventory.json` pins the expected names and matrix dimensions of all 448 NVFP4 projections and the BF16 output head from the actual GGUF. The current source's 40 host CTest targets passed. Its release comparator also reproduced the historical negative control at the unchanged thresholds, failing 12/12 while preserving matching argmaxes. The historical comparison used a longer evidence-age limit solely to admit the archived files. It does not qualify as a fresh gate.

`teacher-prefixes.json` provides a fixed-history diagnostic if either engine chooses a different greedy token. Each of the 12 entries appends only the historical tokens preceding that step and requests one output. This allows complete logit vectors to be compared at identical histories even after a free-running divergence. The independent release gate still evaluates the four free-running prompts.

The scratch PP2 A/B executable is `/tmp/h27-q8-e2e-build-20261116-codex/hermes_generate`, SHA256 `d0ac40b7bfbc2f23c593a3f5ea1406a94afa313b8ba3590bccebc6cfa63b4f60`. It compiled and linked with CUDA 12.8 for SM120a. Its source starts from the pinned current PP2 and supplies the original FP32 activations to each of the 14 T=1 GEMV call sites. Run with the default scalar BF16 path or set `HERMES_PP2_Q8_DP4A_EXPERIMENTAL=1` and `HERMES_PP2_Q8_DP4A_EXPERIMENTAL_SCOPE=all` for Q8_1. The Q8_1 path records 448 successful host projection launches per completed decode. The offline verifier was checked with a complete 57-step fixture and rejects missing, partial or out-of-order records.

The optional host interposer is `/tmp/h27-llama-dispatch-20261116-bb021ddb/libh27_nvfp4_dispatch.so`, SHA256 `4d4e3c330802152fe4417c670408e3692439847b277c047e91e00714d30f4bfd`. CPU mock tests verified ELF preemption, argument preservation, and MMVQ/MMQ quantizer classification. Installed ELF relocations expose the five expected hooks. Unobserved weights or quantizers may use fused or unhooked paths.

The optional device activity witness is `/tmp/h27-cupti-ready-20261116-pAASSh/libh27_cupti_witness.so`, compiled and linked against the installed CUDA 13 CUPTI runtime. The CPU mock exercised buffer parsing and dropped-record accounting. The offline classifier groups recorded launch names by device and rejects empty, incomplete or mixed-process traces. Actual kernel records and runtime compatibility are pending.

`/tmp/h27-codex-ready-vocab-jYdMP7/manual-run-plan.json` pins the executables and arguments for three full captures and one instrumented short reference. The captures are sequential in a fresh scratch directory. The instrumented short output is checked against the uninstrumented short output before assigning its dispatch evidence to the comparison. No execution has been scheduled.
- Local wrapper and remote source candidate contain no Git metadata, so Git status/diff was unavailable. Workspace changes were limited to the new comparator and this report; remote run script/output stayed under `/tmp`.
