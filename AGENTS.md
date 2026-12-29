# Working on fovea-kv

This library mounts verified text pages alongside a live llama.cpp stream. Band 0 holds sinks, Band 1 holds independently encoded pages, and Band 2 holds the working stream.

## Boundaries

- `include/fovea_kv.h` defines the C11 ABI, version 1. Keep exported symbols behind `extern "C"`, keep C++ symbols private, and preserve existing layouts. The shared object ships with zero RPATH. Production code must avoid `setrlimit` and `<assert.h>`.
- `src/` implements the driver, daemon and calibration tools. Build against stock public `llama.h`. Keep private llama.cpp headers and backend forks out of the implementation.
- `rust/fovea-kv/` and `python/` expose the native interface. Update binding layouts alongside additive ABI changes. Native rollback, profile and architecture checks live in `tests/`.
- Open untrusted files with `O_NOFOLLOW`. Verify strict hashes against the complete model or referenced payload. Preserve atomic rollback across Band-1 pool operations and stream failures, including injected allocation failures. Errors must leave the prior state usable.

## Callback backend ABI

Keep the v1 table layout and capability assignments stable. Match each new callback in Rust and Python. Keep model-specific loading in the example adapter and verify context ownership, optical routing and error rollback with the offline backend test. [Backend contract](docs/backends.md)

## Model behavior

Tier 1 covers pure GQA, SWA-inclusive attention and the validated looped global NoPE layout. Tier 2 global-only recurrent hybrids can be sensitive to framing on short snippets. On hybrid recurrent memory backends, copy complete sequences with `llama_memory_seq_cp(mem, src, dst, -1, -1)`, as the hybrid branch of `ensure_band0_in_seq` does for resident sinks. Partial sequence copies can invalidate recurrent state.

BOKEH requires `rope_delta` in `[1, 2048]`. A calibrated `bokeh_delta == 0` or `nope_paginate` places superseded pages offstage. Keep current evidence SHARP at delta zero. Simultaneously mounting near-duplicate distractors at equal SHARP positions crowds attention. On SWA, validate the entire logical span, including gaps and the next decode position, against `n_swa`. Reserve the allocator's next position. Reject oversized layouts before mutation.

Never call `fork()` after CUDA initialization. Run model-backed CPU checks with `--ngl 0` where supported and an isolated CPU backend/device namespace. Check the reported NVIDIA descriptor count is zero.

## Warm snapshots

Keep the live callback installed in both modes for the position bridge. With taps off, request stock `LLAMA_FLASH_ATTN_TYPE_AUTO`. With taps on, force `DISABLED` for exact probability rows and residual signatures. Preserve identical resident base-model sinks on hybrid and SWA handles. For a conditioned SWA page, share the resident sink rows with the isolated page sequence and detach just the prefix after encoding. Duplicating a prefix can reorder the live sink, page and query rows and change CPU attention reductions. The five-cycle regression also compares to a stock single-sequence reference on Gemma-2.

On the four tested CPU/CUDA models, the completed fused-node counts per probe token were 28, 36, 8 and 26 with AUTO and zero with taps on. All same-mode SHARP and calibrated BOKEH comparisons had zero max logit error. The RTX 4050 Qwen3-4B run used 3,392 MiB at 2,537/49.0 tok/s prefill/decode with AUTO and 3,414 MiB at 2,373/46.5 with taps on. [Full measurement conditions](docs/verification.md#flash-attention-in-v232)

Pool encoding and saving bind snapshots to the resolved attention kernel. Before exposing a taps-disabled native handle, the driver runs one isolated token. If the fused operation executes, the driver clears all KV and recurrent probe state and keeps AUTO. Otherwise it frees that context and opens a fresh one with explicit DISABLED to obtain stock's legacy V-cache layout. A fused handle rejects non-flash files and a fallback handle rejects fused files. The non-flash fallback accepts both legacy signature-bearing and untapped files. A tapped reader still requires a signature. The standalone isolated encoder produces a non-flash `CKVP0001` with `W_sig`. On a mismatch, cold-encode the original text with `fovea_kv_pool_encode_page` and save with `fovea_kv_pool_save_ckvp`.

Keep hybrid `CKVP0002` envelopes stateless. Bind the full model digest, architecture, base-model sink tokens, signature layer and canonical position. Verify lengths, checksum, signature finiteness and token IDs before staging. Restore the full attention-only page image with `LLAMA_STATE_SEQ_FLAGS_NONE`. Compare the partial recurrent state with the empty state on the same destination sequence. Commit through the pool transaction only after validating the restored span. Keep isolated hybrid encode fail-closed.

Use the release ABI with `tests/warm_test.py MODEL --profile PROFILE` for cold-versus-warm parity. Use `--ngl 99 --trials 20` for GPU timing. Run `hybrid_test` with the copy guard for no-forward restore, whole-sequence copies, recurrent isolation and rollback. Record the llama backend separately for each model.

## Build and verify

From the repository root, supply stock shared llama.cpp and ggml libraries, OpenSSL, Jansson, CMake and Ninja. Set `SMALL_GGUF` and `LARGE_GGUF` to the test Qwen3 models.
CTest registers model-dependent tests at configure time. For the hybrid, QSA and sliding-window cases, also set `FOVEA_KV_TEST_HYBRID`, `FOVEA_KV_TEST_QSA` and `FOVEA_KV_TEST_SWA` to their local GGUFs before running CMake.

```sh
export FOVEA_KV_TEST_MODEL="$SMALL_GGUF"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFOVEA_KV_BUILD_FAULT_TEST=ON
cmake --build build -j2
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FOVEA_KV_LIB_DIR="$PWD/build"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/python"
ctest --test-dir build --output-on-failure
build/fovea_kv_selftest --model-4b "$LARGE_GGUF" --model-06b "$SMALL_GGUF" --scratch-dir "${TMPDIR:-/tmp}" --out selftest.json
build/fovea-calibrate "$SMALL_GGUF" --ngl 0 --out profile.json
RUSTFLAGS="-D warnings" cargo test --offline --manifest-path rust/fovea-kv/Cargo.toml
python -m unittest discover -s python
python python/test_fovea_kv_bindings.py
```

Run the injected rollback suite in a separate sanitizer build. On Linux, ASan includes leak detection.

```sh
cmake -S . -B build-san -G Ninja -DFOVEA_KV_BUILD_FAULT_TEST=ON \
    -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
    -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
cmake --build build-san --target fovea_kv_rollback_test -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
    build-san/fovea_kv_rollback_test --model "$SMALL_GGUF" --out rollback.json
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
    build-san/fovea_kv_rollback_test --model "$SMALL_GGUF" --no-taps --out rollback-no-taps.json
```
