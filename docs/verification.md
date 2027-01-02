# fovea-kv verification

## v2.4.0 Stage 1 & Prior Probe Reference Metrics

### 32K Auto Flash Attention Speedup (A100 `sm_80` Flagship Benchmark)

From the frozen A100 flagship benchmark report (`32,768` context, `32,704` actual prompt tokens, taps OFF vs taps ON):

| Model | Prefill OFF / ON (tok/s) | Prefill Speedup | Decode OFF / ON (tok/s) | Decode Speedup | Peak VRAM (MiB) | Argmax Match | Max Abs Logit Err |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Qwen3-32B | 1,231.00 / 529.96 | **2.3228×** (`2.323×`) | 32.11 / 18.05 | **1.7789×** (`1.779×`) | 33,720 | yes | 0.209467 |
| Qwen3-14B | 2,350.66 / 1,273.22 | **1.8462×** (`1.846×`) | 55.78 / 38.65 | **1.4432×** (`1.443×`) | 20,750 | yes | 2.080556 |

Across all six A100 benchmark rows (`4K`, `16K`, `32K` on both models), strict cross-mode parity (`<= 0.001` max abs logit error) exceeded tolerance across flash vs non-flash quantized kernels (3/3 `32B` argmax matches; 2/3 `14B` argmax matches, mismatch at `16K` with max error `2.906292`). Fused-node counts were not recorded (`-1`) in that run.

### Fovea Compass Specs & Prototype Baseline (RTX 4050 `sm_89`)

- **Field budget (`N = 1,024`, `proj_dim = 256`, `hidden_dim = 2,560`):** `W_PK` `[256, 2560]` FP16 (`1.2500 MiB`) + centering bias `[256]` FP32 (`1 KiB`) + landmarks `[1024, 256]` FP16 (`0.5000 MiB`) + IDs/kinds (`0.0049 MiB`) + EMA `[256]` FP32 (`1 KiB`) + CSLS `hub_bias` `[1024]` FP32 (`4 KiB`) = **`1.7607 MiB`** (`7.3%` of `24.0 MiB` L2 cache).
- **Prototype EMA+CSLS benchmark (`OCC-4B-Q6_K`, `8×256` tokens):** `Arm D ASYNC` (`EMA α=0.15, CSLS λ=1.0`) ran at `47.4898 tok/s` vs `Arm 0` `47.6237 tok/s` (`-0.2812%`), `cb=45.520 µs/tok` (`13.76×` faster than `626.433 µs/tok` CPU PCIe tap), isolated `two_kernel` p50 `39.936 µs` (`+0.128 µs` for both EMA + CSLS), `0/6` register spills on `sm_89`.
- **v2.4.0 production hardening:** (1) CSLS `hub_bias` restricted strictly to `FOVEA_KV_LM_TOPIC` in both GPU scan kernels and CPU scan, plus automatic clearing on slot creation/kind transitions; (2) fail-closed strict-dense `cb_eval` validation (`0x0F` bitmask + aligned 3D multi-stream QSA `l_last-` reduction) with per-chunk `compass_rc` and `compass_seen` checks; (3) post-launch `stream_dirty` tracking, ordered mirror publication via `ev_mirror_ready`, cleared borrowed hit pointers with separate enqueue-eligibility tracking, immediate per-kernel launch error checks, and `hidden_dim <= 8192` (`32,800 B` max dynamic smem; `37,808 B` max total fused smem).

### Stage-2 Live GPU Verification (RTX 4050 `sm_89`)

Executed live on `NVIDIA GeForce RTX 4050 Laptop GPU` (`sm_89`, `5,822 MiB` CUDA-reported / `6,141 MiB` total VRAM, `20` SMs, `0.00 CU`) via [compass_gpu_stage2_test.cu](../tests/compass_gpu_stage2_test.cu) against the shipped `libfovea_kv.so` (`0` RPATH/RUNPATH, `75` strictly `fovea_kv_*`-prefixed exports, `0` `assert`/`abort`/`setrlimit` imports, `4/4` kernels with `0` register spills: `stage2_scan_topk` 71 reg / 272 B stack / 5,040 B static smem, `fused_single_launch` 40 reg / 192 B stack / 5,008 B static smem, `stage1_wpk` 37 reg / 0 B stack, `mean_pool_rows` 40 reg / 0 B stack).

- **Check A — GPU vs CPU Compass parity (`D = 2,560`, `P = 256`, `N = 1,024`, `96` queries × `1,024` slots, poisoned non-`TOPIC` `hub_bias`):**
  - `raw_two_f16`: `cos_err = 5.840e-13`, `score_err = 2.384e-07`, `96/96` Top-1, `96/96` Top-8, `96/96` channels.
  - `raw_two_f32`: `cos_err = 4.569e-13`, `score_err = 1.937e-07`, `96/96` Top-1, `96/96` Top-8, `96/96` channels.
  - `raw_fused_f16`: `cos_err = 5.840e-13`, `score_err = 2.384e-07`, `96/96` Top-1, `96/96` Top-8, `96/96` channels.
  - `ema_csls_two_f16` (`α = 0.15, λ = 1.0`): `cos_err = 3.268e-13`, `score_err = 1.937e-07`, `96/96` Top-1, `96/96` Top-8, `96/96` channels.
  - `ema_csls_two_f32` (`α = 0.15, λ = 1.0`): `cos_err = 3.104e-13`, `score_err = 1.788e-07`, `96/96` Top-1, `96/96` Top-8, `96/96` channels.
  - `ema_csls_fus_f16` (`α = 0.15, λ = 1.0`): `cos_err = 3.268e-13`, `score_err = 1.937e-07`, `96/96` Top-1, `96/96` Top-8, `96/96` channels.
  - `TOPIC -> ACTION -> TOPIC` slot kind-transition `hub_bias` clearing on GPU: passed (`action_id=10` unaffected by poison, `topic_id` flips `21 -> 20` at `1.0000` after clearing).
  - Post-GPU `eval_host` EMA pull parity passed on all EMA arms.
- **Check B — Unwaited 2-stream cross-stream ordering stress (`D = 2,560`, `P = 256`, `N = 1,024`):**
  - `raw_2stream`: `32/32` pairs (`max_cos = 5.145e-13`), 64-step unwaited burst (`burst_cos = 3.597e-13`), mid-flight slot update visible on next cross-stream eval (`PASS`).
  - `ema_csls_2stream`: `32/32` pairs (`max_cos = 2.632e-13`), 64-step unwaited burst (`burst_cos = 6.195e-14`), mid-flight slot update visible on next cross-stream eval (`PASS`).
- **Check C — Live Auto Flash Attention & greedy logit parity (`ngl = 99`, `enable_taps = false`, `N = 1,024`, `α = 0.15, λ = 1.0`, `ASYNC_NONBLOCKING`):**
  - `Qwen3-0.6B-Q8_0.gguf` (`l_out-14`, `open_nvidia_fds = 21`, `1,620.9 MiB` used): `FLASH_ATTN_EXT = 28 (gpu = 28)`, `SOFT_MAX = 0` (clean and Compass-attached); `2×32` greedy parity **`0.000000` max abs logit error**, **`64/64` token match**.
  - `OCC-4B-Q6_K.gguf` (`l_out-10`, `open_nvidia_fds = 21`, `4,982.9–4,988.9 MiB` used): `FLASH_ATTN_EXT = 8 (gpu = 8)`, `SOFT_MAX = 0` (clean and Compass-attached); `8×64` greedy parity **`0.000000` max abs logit error**, **`512/512` token match**.
- **Check D — Live `OCC-4B-Q6_K.gguf` `N = 1,024` ABBA throughput benchmark (`l_out-10`, `enable_taps = false`, `4×128` ABBA, `1,016` tokens/arm):**
  - Run 1 (full suite): clean `47.1775 tok/s` (`21,535.70 ms`) vs Compass `46.4711 tok/s` (`21,863.06 ms`), **`-1.4973%`** delta (`peak 71.25 °C`, `4,989 MiB` VRAM).
  - Run 2 (clock-logged standalone): clean `47.4295 tok/s` (`21,421.25 ms`) vs Compass `46.7356 tok/s` (`21,739.32 ms`), **`-1.4631%`** delta (`peak 70.45 °C`, `avg 2,577 MHz` / `peak 2,655 MHz`, `peak 73.7 W`, `4,987 MiB` VRAM).
  - Diagnostic breakdown: isolated `two_kernel` `eval_device_ptr` `ASYNC_NONBLOCKING` (`ext_stream=0`) measured `p50 = 16.33 µs` / `p95 = 17.16 µs` (`SYNC_IMMEDIATE`: `p50 = 59.47 µs`); `noop_ask_l10` (`ggml-cuda` graph-split barrier at `l_out-10` alone, zero Compass call) accounted for `-0.543%` (`47.1795 -> 46.9231 tok/s`, `+115.8 µs/tok`), with the remaining `~-0.9%` coming from the `d_snap` `ev_read_done` sync plus concurrent `1.76 MiB` scan contention against layers `11–31` on the 20-SM RTX 4050 (so end-to-end shipped overhead measures `~1.46%–1.50%`, above the `< 1.0%` target seen in the standalone prototype run).
- **Stage-1 baseline:** CPU-only verification (`CUDA_VISIBLE_DEVICES=""`, `open_nvidia_fds = 0`) remains required alongside Stage 2 for both CUDA-ON and `-DFOVEA_KV_ENABLE_CUDA=OFF` builds.

## Flash Attention in v2.3.2

The four GGUFs below each ran on a Ryzen 7 8845HS CPU and a 6 GiB RTX 4050 Laptop GPU with stock llama.cpp. AUTO completed the indicated number of `GGML_OP_FLASH_ATTN_EXT` nodes during one appended probe token. The CUDA run checked that every fused result resided on the GPU. With taps enabled, the executed graph instead had zero fused attention nodes and the same number of softmax nodes. The probe used an extra token after the parity measurements because observing an intermediate can change backend fusion.

| GGUF | BOKEH gap | Fused nodes CPU / CUDA | CPU prefill AUTO / OFF | CPU decode AUTO / OFF | CUDA prefill AUTO / OFF | CUDA decode AUTO / OFF | CUDA process MiB AUTO / OFF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B Q8_0 | 256 | 28 / 28 | 295.98 / 264.28 | 61.63 / 57.45 | 6102.78 / 5616.70 | 191.44 / 176.94 | 832 / 852 |
| Qwen3-4B-Instruct-2507 Q6_K | 1024 | 36 / 36 | 125.52 / 106.42 | 12.92 / 12.82 | 2537.17 / 2372.88 | 49.01 / 46.50 | 3392 / 3414 |
| Qwen3.5-4B Q6_K | 2048 | 8 / 8 | 104.39 / 101.56 | 12.02 / 12.05 | 2010.11 / 1976.36 | 44.48 / 44.12 | 4096 / 4116 |
| Gemma-2-2B-it Q6_K | 2048 | 26 / 26 | 212.52 / 187.67 | 19.75 / 18.43 | 2882.97 / 2771.54 | 66.71 / 65.34 | 2322 / 2342 |

Each pair gives AUTO (taps off) followed by DISABLED (taps on). Rates are end-to-end tokens/s measured serially after the other verification jobs completed. The Python benchmark prefills 128 tokens and forces 16 decode tokens, with 4 CPU threads, a 512-token context, microbatch 128, FP16 KV and per-token gaze/signature collection disabled. It synchronizes the final logits and reports the median of three iterations after one warmup. NVML sampled peak process memory every 50 ms. CPU-only probes opened zero NVIDIA file descriptors. Host load and desktop GPU activity varied during testing.

For all 16 model/device/mode combinations, SHARP and the listed BOKEH gap had **0.000000** maximum absolute error over the full vocabulary against a separate stock context in the same attention mode. For pure attention and Gemma, the following token also matched exactly. Qwen3.5 compared against a single-sequence reference with only the page's recurrent contribution discarded. Its five consecutive reset/clear/identical-sink/page/query cycles stayed at zero drift in both modes and on both devices. Warm mounting preserved the post-sink recurrent state byte for byte. In the older tapped CPU handle an identical sink was redundantly re-prefilled, changing the physical order of sink and page KV cells on alternating cycles. The resulting attention-reduction differences grew to 0.261491 in the output logits. Reusing the resident base-model sink prefix keeps the row order stable. On Gemma-2 the same nonempty-sink sequence previously alternated by 2.429419 in the released non-flash CPU build and by 1.670281 with AUTO before the fix. The old sink/page activations were identical across cycles. In both SWA and global caches the sink and query exchanged physical rows 0 and 1 around the page in row 2. The first query attention output differed by 2.38e-7 at layer 0, growing through subsequent quantized layers. Holding the sink fixed alone removed the oscillation but left a 1.200945 difference against the AUTO stock reference because re-encoding a duplicate sink left the query in a hole before the page. Sharing the resident base-model sink rows during the isolated page prefill removes that duplicate. The resulting conditioned SHARP and +2048 logits, including the following token, match stock on CPU and CUDA. The 4096-position SWA overflow guard still rejects invalid spans before mutation.

With taps enabled, a forced token in each calibrated BOKEH configuration returned a nonzero residual signature. The largest gaze conservation error across the four models and both devices was 1.571e-7, below the 1e-6 threshold.

AUTO also exercised the grouped path on a four-layer Qwen4Exp fixture (one fused node, four additional softmax nodes on each device). QSA is therefore model- and backend-dependent. A test-only capability override made the CUDA backend decline the fused operation on Qwen3-0.6B. Stock AUTO selected the ordinary graph (zero fused nodes, 28 softmax nodes) and both SHARP and BOKEH still matched the stock reference. The driver leaves capability detection to llama.cpp.

The startup probe matters for warm files. When CUDA declined the fused kernel, stock AUTO selected softmax but retained an untransposed V-cache allocation. Stock rejected a genuine older snapshot with an incompatible V transposition. Two AUTO handles with different executed kernels could also accept each other’s native layout yet produce different warm logits (Qwen3-0.6B maximum error 0.409214 in one direction, 0.350755 in the other). The driver observes the completed fused operation on a single token before publishing the handle, clears fused probe state or recreates the fallback context with explicit DISABLED, and binds the saved file to the resolved kernel.

Matching-kernel warm restores reproduce cold logits and continuation exactly. Cross-kernel attempts reject before native restore. Tests check unchanged statistics, the current logits and the next token. The explicit non-flash fallback loads the original non-flash layouts. Untapped readers accept signature-bearing pages, while tapped readers require a signature. The standalone isolated encoder still writes non-flash full-attention snapshots.

```sh
export LD_LIBRARY_PATH="$PWD/build"
export PYTHONPATH="$PWD/python"
export FOVEA_KV_LIB_PATH="$PWD/build/libfovea_kv.so"
# MODEL is a local GGUF. Supply its calibrated gap and optional profile.
build/flash_test "$MODEL" 99 "$GAP" 0
build/flash_test "$MODEL" 99 "$GAP" 1
# On Qwen3-0.6B, exercise AUTO with the fused GPU kernel unavailable.
LD_PRELOAD="$PWD/build/libflash_capability.so" FOVEA_TEST_FLASH_FALLBACK=gpu \
  build/flash_test "$MODEL_06B" 99 256 0 --deny-flash-kernel
python tests/flash_bench.py "$MODEL" --ngl 99
python tests/flash_bench.py "$MODEL" --ngl 99 --taps
```

## Warm snapshots in v2.2.0

Cold and restored hybrid pages produced identical full-vocabulary logits, page signatures, gaze masses and continuation logits on CPU and the RTX 4050 Laptop GPU. Dory used four loops, last-loop KV, six global layers and gaze L26. Qwen3.5 used eight global layers and gaze L19. Both matched at SHARP delta zero and with two pages mounted. Qwen3.5 also matched with a BOKEH page followed by a SHARP page relocated across a +2048 gap. The maximum absolute logit error was **0.000000**. The post-mount recurrent state matched the post-sink snapshot byte for byte on both devices, for **0.000000** observed bleed.

## Warm read latency and file size

The timing covers a single page following an established sink. Cold time measures `pool_encode_page`. Warm time measures `pool_load_ckvp` plus the SHARP mount. Each row uses 20 observations after one discarded warm-up, a warm filesystem cache, 4096 context positions, 128-token microbatches, two pool slots, taps enabled and `ngl=99`. The handle and model were already open. The percentile is the nearest-rank p95. The model input is repeated text with the indicated measured token count. Snapshot writes and evictions occurred outside the timed intervals. [Timing and parity harness](../tests/warm_test.py)

| GGUF | Tokens | File bytes | MiB | KiB/token | Cold median / p95 (ms) | Warm median / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dory 2.0 4B Q6_K | 257 | 6,334,200 | 6.0408 | 24.0690 | 360.195 / 367.083 | 61.842 / 104.614 |
| Dory 2.0 4B Q6_K | 481 | 11,842,808 | 11.2942 | 24.0442 | 584.224 / 589.176 | 67.752 / 76.002 |
| Qwen3.5-4B Q6_K | 257 | 8,439,860 | 8.0489 | 32.0702 | 115.044 / 116.144 | 19.288 / 44.572 |
| Qwen3.5-4B Q6_K | 481 | 15,786,164 | 15.0549 | 32.0503 | 182.583 / 186.024 | 23.557 / 27.868 |
| Qwen3-4B Q6_K, CKVP0001 | 257 | 37,910,548 | 36.1543 | 144.0546 | — | — |
| Qwen3-4B Q6_K, CKVP0001 | 481 | 70,943,380 | 67.6569 | 144.0346 | — | — |

Independent fresh-context checks at both measured page lengths reproduced the signature, gaze, generated logits and continuation logits exactly for both models on the RTX 4050. The full-sequence payloads at 257 and 481 tokens measured 6,320,648 and 11,828,360 bytes on Dory, and 8,428,356 and 15,773,764 bytes on Qwen3.5. The copy guard also intercepted model processing and verified zero forward calls while loading a canonical page and mounting it on a fresh stream. Relocation on Qwen3.5 re-encodes from the saved IDs. Changes to an already active layout can replay its HUD and stream through the existing remount transaction.

## Snapshot contract

The writer serializes the page after its recurrent tail has been removed. `LLAMA_STATE_SEQ_FLAGS_NONE` includes the global cache and the empty recurrent section. `PARTIAL_ONLY` selects the recurrent state on these hybrids and omits the global KV. Save and restore require exact byte counts from the public sequence API. The reader compares the staging sequence's partial state before and after restore. A whole-sequence alias verifies the first and last attention positions and the backend's serialized row stride. The alias uses its own sequence ID so trimming it preserves the staged page.

The fixed CKVP0002 header is 204 bytes. Integers and floats in the envelope are little endian.

| Offset | Field |
| ---: | --- |
| 0 | Eight-byte magic `CKVP0002` |
| 8, 12 | Format version 2 and fixed-header size, both u32 |
| 16, 48, 80 | SHA-256 of the GGUF, the ordered Band-0 token IDs, and the original page text, 32 bytes each |
| 112 | Sixteen u32 values in this order — hybrid, NoPE, shift support, SWA presence, SWA window, global layer count, total layers, embedding width, K type, V type, Dory last-loop mode, loop start, loop size, loop count, native sequence format version, taps enabled |
| 176, 180, 184 | Sink token count, canonical base position and page token count, all u32 |
| 188, 192, 196 | Signature layer (i32), signature width (u32), opaque payload length (u64) |
| 204 onwards | Page token IDs (i32), signature (FP32), opaque sequence bytes, then a 32-byte SHA-256 over every preceding byte |

The sink digest covers its complete ordered sequence of little-endian i32 token IDs. For a split GGUF, the model identifier is SHA-256 over the ordered concatenation of the full-file SHA-256 digests of all shards. An independent reader checked the single-file and two-shard identifiers. Changing only the second shard caused rejection. A two-shard Qwen3.5 also passed the cold-versus-warm parity test.

Use opaque backend images from a trusted writer. An unkeyed checksum detects accidental corruption. Authenticating a writer requires a trusted external digest or signature and immutable verified bytes during restore. The engine manages no keys. An ordinary load requires a regular file and opens it with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`. The exact Linux descriptor form duplicates a decimal FD with `F_DUPFD_CLOEXEC`, checks the file type and reads with `pread` from offset zero. The read cap is 512 MiB.

## Backends and negative controls

- Qwen and Gemma used upstream llama-cpp 1.1.1 with shared library SHA-256 `5326fcd31b0fbe74b52b69da2cdf25e788965b31d96b80dde92fefbcd890ad59`. The installed upstream backend rejected the Dory architecture. The Dory GPU proof used the same fovea shared library with the vendor backend at `c7a200958`, vendor library SHA-256 `7cfe345b657bdd9cef907579ad6bf6b40bb747c117d0d25e59f17d96c6adfaac`. No llama.cpp source changes were applied. Colab usage was 0.00 CU. [Dory backend revision](https://github.com/shan18/llama.cpp/commit/c7a2009584dce855eb7dece379010e89f1ceb521)
- The CPU negative suites reported `open_nvidia_fds=0`. They exercised wrong model, architecture and sink, both cross-format directions, incorrect checksum, truncation, trailing data, a sparse oversized file, invalid token IDs, forged token counts, nonfinite signatures, symlinks and FIFOs. The symlink and FIFO checks completed within 500 ms. A checksummed short native payload reached the backend restore and failed in staging.
- Release tests preserved continuation logits after rejection. The fault tests also compared complete serialized live, sink and pool sequences before and after rejection, including an injected allocation failure after remount. The full images matched. The hybrid copy interposer observed zero partial copies across Dory, Qwen3.5 and a Qwen4Exp fixture. On CPU the fresh-context parity harness observed 106 whole copies on Qwen3.5, 74 on Dory and 106 on Qwen4Exp. [Native rollback controls](../tests/hybrid_test.cpp) · [Copy and forward guard](../tests/hybrid_copy_guard.cpp)
- A four-layer random Qwen4Exp fixture exercised the stock upstream indexed hybrid backend on CPU and the RTX 4050. It retained three recurrent layers, one QSA layer and PLE. We set the selection budget to eight, used the converter’s full-attention layer label and resized the PLE embeddings and projections to the fixture’s 16-channel hidden width. This exercised selection masking, multi-stream gaze, intermediate and final-layer signatures, two-page placement, +2048 relocation and zero recurrent bleed. Cold and warm continuations matched exactly. Final-layer mean pooling requires an output row for each page token. The release requests those rows when collecting this signature. The full Qwen4-35B-A3B weights were unavailable locally. [Pinned random-weight fixture](https://huggingface.co/qikp/tiny-random-Qwen4-Exp_Qwen3.8-Flash-Next/tree/d49cb5156b0dad4016f33b55e142a390da88e9fa)
- ASan, UBSan and LSan passed the pure-model rollback suite (12/12) and the Dory, Qwen3.5 and Qwen4Exp hybrid negative suites. The initial CUDA-linked vendor backend leaked 183 bytes in four allocations while initializing CUDA with hidden devices. Rebuilding the same vendor commit with CUDA disabled produced a CPU-only backend and a clean Dory sanitizer run with leak detection enabled and no suppressions.

## Release and consumer checks

Three Release builds, including a separate source copy and external build directory, produced identical bytes for all eight artifacts. Compiled against public upstream headers with GCC 16.2.1, CMake 4.5.2 and Ninja. The library retained all 35 C exports. C11 probes matched v2.1.0 for the size, alignment and every field offset of all ten exported structs. ELF checks found zero exported C++ symbols, RPATH/RUNPATH entries, production fault hooks, runtime assertion/abort references, or embedded workstation paths.

| Artifact | SHA-256 |
| --- | --- |
| `libfovea_kv.so` | `9abcad0f5c7c784d0521152f09dfc048d8f1bb8e38f64c451f12bddc5cd1c262` |
| `libfovea_fault_core.a` | `5cc68ccc36d30603ba65b7612ebbcb2e0ecb88daeed506baaf49aecc91bac51c` |
| `fovea-kv-daemon` | `011ec24d9db49317329cbd2de2688a79feda3e2f226a02d43c4fffdb94aad65b` |
| `fovea-calibrate` | `1cc85fbb583da6de41aa8d7089f4148331eff9812786359b2aff95ae20200700` |
| `fovea_kv_selftest` | `4a61058f85168ea6d5f2697ec091a1a83c71017efbe3dfb65177df0fd600058f` |
| `fovea_kv_rollback_test` | `21920e5690bfc1a3616cc69b19bb485275f4e5a486099f4c2625232f36b4131a` |
| `hybrid_test` | `f7c6a99dbcb5c7221cb65eade149294030eb011018085c2880a24fd1bba6d080` |
| `fovea_profile_test` | `48a3207f7d618c78f0c33ce216d153edffeda2dbc3e45038c5268f871e7feb71` |

The CPU regressions passed the native selftest (12/12), rollback (12/12), hybrid tests, Gemma-2 SWA round trip, CTest, Python unit tests (5/5), direct/daemon binding smokes, Rust (3/3) and the external Rust consumer.

Unchanged anamnesis-v2 `929c1be` passed 91/91 offline tests. A separate execution of its restart-and-warm-recall integration test with Qwen3.5 restored a page through `TierPolicy::bounded_warm` and verified a Tier-1 hit. Unchanged fovea-os `825ab21` passed 29/29 offline tests. Rust runs used `RUSTFLAGS="-D warnings"`.

# Archived v2.1.0 verification

Gemma-2-2B-it Q6_K reached **24/24 first-value recall with SHARP** from **3/24 closed-book**. The full 26-layer KV payload is 106,496 bytes per token. The 13 global layers (odd indices 1 through 25) supply the gaze candidates. Local RTX 4050 greedy decoding used a strictly hash-checked profile. Colab usage was 0.00 CU.

## Gemma calibration and recall

The public GGUF has 2,151,393,120 bytes. Its local SHA-256 matched the publisher's LFS object ID. The CPU calibration profile selects gaze L1, signature L18 and BOKEH +2048 in a 4096-position window. SHA-256 of the JSON below is `f55079fb4366062f9155cee11c8e2371c6b1a4ae237f51a54341e7a48fb28326`. [GGUF](https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/blob/6b1e985736fb1ae6903e4837445a1db19a4a8f62/gemma-2-2b-it-Q6_K.gguf) · [Calibration profile](gemma-2-2b-it-Q6_K.fovea.json)

| Measurement | Result |
| --- | ---: |
| SHARP maximum absolute logit error against independent context | 0.000000 |
| +16 first post-gap token error | 0.000000 |
| +16 following token error after the cache update | 0.000000 |
| Maximum calibration attention conservation error | 1.645e-7 |
| Maximum live trial attention conservation error | 2.276e-7 |
| Greedy two-orientation conflict gate, SHARP → +2048 | 1/2 → 2/2 |
| Factual retrieval, closed-book → SHARP | 3/24 → 24/24 |
| Counterbalanced conflict recall, both SHARP → older page at +2048 | 21/32 → 32/32 |
| Gold values present in Band-2 queries | 0/56 |

The paired trials used the original plain-text queries, a BOS-prefixed sink, and separately tokenized pages. Each page attended to the base-model sinks during encoding. The mounted pool retained only its page rows. Generation allowed 24 tokens after measuring the longest gold answer at one token. The grader scored the first word of the first nonempty line and excluded the foil from the first six words. The benchmark input SHA-256 was `a7645e8730a8278250f73517822843c03b2ae3822256476a7b0aafb8d7d95eae`. [Reproduction harness](../tests/swa_recall.py)

The continuation test exposed a 1.2582686 logit error in the initial SWA bridge even though the first token matched. Upstream reused the shift input tensor address across the global and sliding cache updates. The driver now records the bridge cell and handles the shift input separately for each cache. Both logits match after the fix. A failed optical gate produces a SHARP-only profile. The CPU integration test also covers a cache round trip, null metadata output, rejected mount, prompt, append and generation overflows, atomic rollback, continued decoding and SHARP-only fallback. [SWA integration test](../tests/swa_test.py)

## CPU calibration controls

All five profiles passed with zero NVIDIA descriptors, zero SHARP error and conservation within 1e-6. The four previous models reproduced their v2.0.0 calibration JSON. Dory's zero +16 result measures NoPE gap invariance. The same release library was used with both llama backends.

| Model | GGUF SHA-256 | Global layers | Gaze / signature | Gap | Conservation error |
| --- | --- | ---: | --- | --- | ---: |
| Qwen3-0.6B Q8_0 | `e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c` | 28/28 | L26 / L23 | 256 | 1.824e-7 |
| Qwen3-4B Instruct 2507 Q6_K | `cd7b21b38b3e71400587c184b6a9b04d3beb4d13fdae6464d4075dee4f1bc5ad` | 36/36 | L24 / L30 | 1024 | 1.851e-7 |
| Qwen3.5-4B Q6_K | `fdedd781c9ce676ab66b018ca247ff78e8a33c98098a822c1e2d5075e7718f66` | 8/32 | L19 / L26 | 2048 | 1.658e-7 |
| Dory 2.0 4B Q6_K | `7abb2594ae1c919ce3d77db61412efee3bc1c7b6a87214c077bdc410a6de4356` | 6/52 | L26 / L43 | SHARP only | 1.493e-7 |
| Gemma-2-2B-it Q6_K | `f82c5c2230a8b452221706461eb93203443373625d96a05912d4f96c845c2775` | 13/26 | L1 / L18 | 2048 | 1.645e-7 |

Qwen and Gemma used the installed upstream `libllama.so.1` (build 12977, revision `1579b02545`, SHA-256 `5326fcd31b0fbe74b52b69da2cdf25e788965b31d96b80dde92fefbcd890ad59`). Upstream has not merged the `dory2` architecture. The stock loader rejected the Dory GGUF as an unknown architecture. The Dory regression selected the unpatched Dory public-ABI library from revision `c7a200958` through the dynamic loader (SHA-256 `7cfe345b657bdd9cef907579ad6bf6b40bb747c117d0d25e59f17d96c6adfaac`). Both installations have byte-identical public llama.h headers. The driver uses public llama and ggml/GGUF C interfaces. [Upstream architecture registry](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-arch.cpp)

## Flagship graph audit

The upstream source revision was `237d04487aef89b40e1b564bda5843308ac71b48`. The non-flash shared attention graph names probability tensors `kq_soft_max-<layer>` and value-weighted outputs `kqv_out-<layer>`. Gaze requires the probabilities. The common integer position input is `inp_pos`. These findings cover the graph contract. Live calibration and relocation on the two flagship GGUFs remain for the B200 run. [Shared graph](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-graph.cpp)

| Family | Attention and signature taps | Position and layout |
| --- | --- | --- |
| Pure GQA | Dense softmax and `l_out-<layer>` | Qwen3 controls have RoPE, no SWA and no recurrent layers. |
| GDP with NoPE | Full-attention softmax, last-loop `l_out` | Dory uses the existing recurrent hybrid path and SHARP pagination. |
| Interleaved SWA/global | Global softmax, `l_out` on either layer type | Gemma defaults to alternating layers and a 4096 window. Muse Glimmer 1.5 uses three SWA layers for each global layer, 52 layers and a 2048 window. Both report false for recurrent-hybrid detection. Muse reports model-level NORM RoPE but restricts rotation to SWA layers. Global NoPE disables BOKEH. |
| DeltaNet with full attention or QSA | Qwen3.5 uses the existing full-attention softmax and `l_out`. Qwen4 uses the non-flash QSA selection mask, softmax and `l_last-<layer>`. | Qwen4-35B-A3B maps to `qwen4exp`, reports hybrid and IMRoPE, and has 30 DeltaNet and 10 attention layers. The signature reader averages the residual streams at each token before pooling tokens. |

On Qwen4, the non-flash mask covers physical cache columns, including zeros in the probability row for unselected cells. The 2048-token indexer budget limits which cells receive attention. The grouped flash path can gather selected rows and omits the ordinary softmax tap. Tapped handles disable flash attention to collect gaze. The QSA top-k scores and value-weighted outputs are unsuitable substitutes for gaze. Interleaved SWA also has two physical index tensors with the same name. The destination key-cache layer identifies which one supplied a row. [Qwen4 graph](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/models/qwen4exp.cpp) · [Qwen4 configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [Muse graph](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/models/muse-glimmer.cpp) · [Muse configuration](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json) · [Gemma graph](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/models/gemma2.cpp)

## Hybrid sequence copies

Upstream Qwen4 uses indexed hybrid memory. Its public sequence-copy implementation requires a whole-sequence range. The CPU regression guard stopped the previous release on its first partial Qwen3.5 copy, range `[0, 5)`, with exit status 71. The revised driver pins sink-only sequences across revision changes and keeps each relocated page in its own scratch sequence through commit or rollback. The multi-stream signature reader also validates the token dimension and contiguous float stride before fetching a row. [Upstream indexed memory](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-memory-hybrid-idx.cpp#L206)

A test-only interposer observed the public copy calls in each CPU calibration and integration process. It exits on any arguments other than `(-1, -1)` or if it intercepts zero calls. With a hybrid model supplied in `FOVEA_KV_TEST_HYBRID` at configuration time, the optional fault-test build runs both programs under this guard through CTest. [Test runner](../tests/hybrid_copy_test.sh) · [Copy guard](../tests/hybrid_copy_guard.cpp)

| CPU model | Calibration copies | Integration copies | Partial copies |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 270 | 50 | 0 |
| Dory 2.0 4B | 208 | 52 | 0 |
| Total | 478 | 102 | 0 |

Both integration tests reproduced the continuation logits exactly after rollback. All five CPU calibration profiles reproduced their pre-fix JSON byte-for-byte. These checks exercise the Qwen4 copy contract on two smaller hybrid models. The Gemma recall trials above were measured before this CPU-only correction.

## Release checks

Two separate CMake Release binary trees used Ninja, GCC 16.2.1, CMake 4.5.2 and the optional fault tests. All eight binary artifacts matched byte for byte. The default build produced the same release library. ELF checks found zero RPATH/RUNPATH entries and zero exported C++ symbols. All 34 baseline C functions remain. The sole added export is `fovea_kv_swa_info`, bringing the total to **35**. Compiled C11 probes matched every field offset, size and alignment for the nine original structs and the v2.0 architecture-info struct. The ABI version remains 1. Source and binary checks found no runtime assertions or abort calls in the driver, no setrlimit references and no embedded workstation paths.

| Artifact | SHA-256 |
| --- | --- |
| `libfovea_kv.so` | `c567e235b14dca098b1dddafa7f69c79fe93ae50a540a1ee444a9a94b88ee7b4` |
| `libfovea_fault_core.a` | `f598dcff5d19e485933d90c86e61fdabcdc32df894cd190ee9c521271289a61d` |
| `fovea-kv-daemon` | `011ec24d9db49317329cbd2de2688a79feda3e2f226a02d43c4fffdb94aad65b` |
| `fovea-calibrate` | `1cc85fbb583da6de41aa8d7089f4148331eff9812786359b2aff95ae20200700` |
| `fovea_kv_selftest` | `4a61058f85168ea6d5f2697ec091a1a83c71017efbe3dfb65177df0fd600058f` |
| `fovea_kv_rollback_test` | `1d50900230a3caaaa96fc15061a72155ec575738d43fcb28f5abcbdd4382d19f` |
| `hybrid_test` | `4c44870a0f17ed48cec92527c2898cfde980ae6cbdf4939282b4781954de92f8` |
| `fovea_profile_test` | `48a3207f7d618c78f0c33ce216d153edffeda2dbc3e45038c5268f871e7feb71` |

| Suite | Result |
| --- | --- |
| C++ self-test and injected rollback | 12/12 and 12/12 |
| ASan + UBSan rollback, leak detection enabled | 12/12 |
| Architecture integration | Qwen3.5, Dory and Gemma passed |
| CTest with hybrid model configured | 2/2 (guarded hybrid and profile) |
| Python | Direct and daemon smoke passed, 5/5 unittest cases passed |
| Rust | 3/3 offline with warnings denied, external Gemma consumer passed |
| Unchanged anamnesis-v2 v1.5.0 | 86/86, including Dory against its public-ABI backend and the precomputed score replay |
| Unchanged fovea-os v1.0.1 | 29/29 |

CPU runs used a process namespace without NVIDIA devices. Downstream tests used exported copies of the pinned source trees. Optional dense, MaxSim, legacy JEPA, profile and replay fixtures were enabled. No release artifacts were pushed.
