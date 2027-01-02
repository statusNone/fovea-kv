<p align="center">
  <img src="docs/social-preview.png" alt="fovea-kv — Optical Band-1 KV-Cache Splicing for Stock llama.cpp" width="100%">
</p>

<p align="center">
  <a href="https://github.com/statusNone/fovea-kv/blob/main/CMakeLists.txt"><img src="https://img.shields.io/badge/release-v2.4.0-38BDF8?style=flat-square&labelColor=0F172A" alt="Release v2.4.0"></a>
  <img src="https://img.shields.io/badge/ABI-C%2B%2B20%20%2F%20C11%20v1-818CF8?style=flat-square&labelColor=0F172A" alt="C++20 / C11 ABI v1">
  <img src="https://img.shields.io/badge/bindings-C11%20%C2%B7%20Rust%20%C2%B7%20Python-A78BFA?style=flat-square&labelColor=0F172A" alt="C11, Rust, Python Bindings">
  <img src="https://img.shields.io/badge/backend-stock%20llama.cpp-34D399?style=flat-square&labelColor=0F172A" alt="Stock llama.cpp">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748B?style=flat-square&labelColor=0F172A" alt="MIT License"></a>
  <a href="https://github.com/statusNone/anamnesis"><img src="https://img.shields.io/badge/companion-anamnesis-F59E0B?style=flat-square&labelColor=0F172A" alt="Companion: anamnesis"></a>
</p>

# fovea-kv v2.4.0

[Run the two-minute CPU demo with Anamnesis v2](https://github.com/statusNone/anamnesis#two-minute-cpu-demo) to see a model recall a deployment code from a mounted page.

Mount text pages in a running model without putting page text in the query. Stock llama.cpp remains the default. Version 2.3 adds the C11 `fovea_kv_backend_v1_t` callback table for external engines, including NoPE page dimming, layer readouts and adjustable loop depth. Version 2.4 adds **Fovea Compass** (`include/fovea_kv_compass.h` with CPU reference and optional `sm_89` CUDA kernels), additive **looped-model clock control & loop-gaze telemetry** (`include/fovea_kv_backend.h`), and zero-dependency **`<pack>.cal.toml` per-pack calibration** (`[pack_calibration]`). All additions preserve ABI v1 and v2.3.x `fovea_kv_backend_v1_t` binary compatibility. [Backend ABI and Dory CPU example](docs/backends.md)

**SHARP** places pages next to the query. **BOKEH** opens a gap in rotary positions without adding filler tokens. On NoPE models use SHARP and paginate by changing which pages are mounted. The driver rejects nonzero deltas and BOKEH on NoPE.

See the [contributor guide](AGENTS.md) for ABI invariants and verification commands. For content-addressed pointer indexing, Okapi BM25/IDF with dynamic viewports, and multi-pack catalogs built on top of `fovea-kv`, see [`anamnesis`](https://github.com/statusNone/anamnesis).

## One context, three bands

<p align="center">
  <img src="docs/bands.svg" alt="One running llama.cpp context split into Band-0 Sinks, Band-1 SHARP/BOKEH Pool, and Band-2 Working Ring" width="100%">
</p>

- **Band 0** pins a prefix across page changes and ring eviction.
- **Band 1** encodes pages on separate sequences. A mount shares their KV cells with the live sequence. A gap consumes position range but adds no KV cells. Slot and token budgets bound the pool.
- **Band 2** holds the live stream. Evicting old tokens leaves both the prefix and mounted pages intact.

The gaze tap sums attention by page. The `W_sig` tap reads residual vectors at a separate layer. Both can run during decode. The pool supports optional LRU eviction. Pure GQA continues to read and write `CKVP0001`. On the first relocation of a position-zero page, the driver retains its original KV image in host memory until eviction. This costs one serialized page per relocated page and preserves exact snapshot logits across lossy FP16 rotary shifts. On hybrid models the same pool calls read and write `CKVP0002`.

Pool encoding and saving bind snapshots to the resolved attention kernel. Before exposing a taps-disabled native handle, the driver runs one isolated token. If the fused operation executes, the driver clears all KV and recurrent probe state and keeps AUTO. Otherwise it frees that context and opens a fresh one with explicit DISABLED to obtain stock's legacy V-cache layout. A fused handle rejects non-flash files and a fallback handle rejects fused files. The non-flash fallback accepts both legacy signature-bearing and untapped files. A tapped reader still requires a signature. The standalone isolated encoder produces a non-flash `CKVP0001` with `W_sig`. On a mismatch, cold-encode the original text with `fovea_kv_pool_encode_page` and save with `fovea_kv_pool_save_ckvp`.

In v2.3.2, disabling taps also disables residual signature capture. A native encoded page then has a zero-filled `W_sig`, and `fovea_kv_query_wsig` returns `ERR_UNSUPPORTED`. Tapped handles still collect residual signatures and the materialized softmax rows needed for gaze.

On a laptop RTX 4050, Qwen3-4B Q6_K ran at **2,537 / 49.0 tokens/s** for prefill / decode with AUTO and **2,373 / 46.5** with taps enabled. Peak process VRAM was **3,392 / 3,414 MiB** respectively. Across all four tested GGUFs, SHARP and calibrated BOKEH matched independent, same-mode stock logits exactly on CPU and CUDA. [Four-model measurements and reproduction](docs/verification.md#flash-attention-in-v232)

This release also fixes alternating CPU logits on Qwen3.5 and Gemma-2 handles. Resetting the stream, clearing the pool and setting the same base-model sinks used to re-encode them into alternating cache rows. The driver reuses the resident prefix. Gemma’s isolated page encoder also shares the original sink rows during prefill. On CPU and CUDA, five consecutive BOKEH +2048 queries with a nonempty sink now match the stock reference exactly in both tap modes.

Set the same Band-0 sink text on the destination handle, load the page with `fovea_kv_pool_load_ckvp`, and mount it SHARP. At its canonical position immediately after the sinks, the page reuses its global KV image with zero page forward passes. Retained token IDs support re-encoding at another position. Saving a relocated page canonicalizes it in a scratch sequence. After changing sinks, encode the page again before saving. Hybrid snapshots require base-model sinks. Isolated encode remains a full-attention operation.

The embedded SHA-256 detects file corruption. Use snapshots from a trusted writer or verify an externally authenticated digest and keep the verified bytes immutable through load. Callers on Linux can pass an open regular file as `/proc/self/fd/<n>`. The loader duplicates the descriptor and preserves its offset. Ordinary snapshot paths reject final-component symlinks and special files.

On an RTX 4050 Laptop GPU, 481-token Dory pages took 584.2 ms median to encode and 67.8 ms to load and mount from a warm filesystem cache. Qwen3.5 took 182.6 ms and 23.6 ms respectively. Both used Q6_K weights and FP16 KV. The receipt includes p95 latency, serialized sizes, CPU and GPU parity checks, and backend versions. [Warm snapshot verification](docs/verification.md)

## Recurrent hybrids

The driver uses stock public `llama.h` and requires no fork or patches. Each hybrid page is encoded with the pinned sinks on a separate sequence. The pool keeps its global K/V cells and token IDs. A mount restores the post-sink recurrent state with a reusable host `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` snapshot. The live query can attend to the pages without inheriting their DeltaNet, GDP or Mamba state.

- **Qwen3.5** uses multi-position RoPE. Stock memory cannot shift these cells. Forward batch positions provide the gap directly. The driver reuses KV at unchanged positions and re-encodes moved pages on scratch space. Changing sinks also invalidates cached prefixes.
- **Dory 2.0** requires a backend that recognizes `dory2`. The Dory measurements use the unmodified `shan18/llama.cpp` vendor backend at `c7a200958` with the same public-ABI driver binary as the upstream Qwen and Gemma tests. The public KV override selects `last_loop` while preserving the GGUF loop count. The final loop supplies the repeated layers’ gaze and signature measurements.
- **Capacity** must cover the pinned pages and live stream, plus scratch cells for relocated pages and a shadow stream during remount. Recurrent storage scales with the configured sequence count. Set `band1_max_slots` to the number of pages needed. Hybrid ring eviction replays retained tokens.
- **Inspection** uses `fovea_kv_arch_info` in C, `arch_info()` in Rust and Python, and `global_attn_layers()` on the Rust result. Automatic gaze chooses a nearby global layer. An explicit inactive gaze layer is rejected. The ABI version remains 1.

## Verified architecture matrix

Fourteen models across six families (Qwen, Llama, Mistral, Gemma, Muse and Dory) ran through the stock public `llama.h` interface. The backend must recognize the GGUF architecture. Calibration compares logits with an independent reference context. KV sizes below count the logical FP16 attention payload per token, excluding weights, recurrent state and scratch space.

### Tier 1 — full Band-1 visibility, recommended for production recall

Pure GQA and interleaved sliding-window attention (SWA) retain KV from every attention layer. Dory retains the six global attention layers from the last loop. Its placement here reflects measured recall with that layout.

| Architecture | Verified models | Calibration and decode evidence |
| --- | --- | --- |
| Pure GQA | Qwen3-0.6B, Qwen3-4B Instruct 2507, Qwen3-8B, Qwen3-14B, Qwen3-32B, Llama-3.1-8B Instruct, Mistral-Nemo-12B, Mistral-Small-24B | All eight had 0.0 maximum logit error for SHARP and +16. Closed-book → SHARP needle recall was **0/32 → 32/32**. Applying calibrated BOKEH to the stale page improved recency conflict resolution from **48/64 → 63/64**, reaching **56/56** on models ≥4B. |
| Pure GQA | Llama-3.3-70B-Instruct | 80 layers, 320 KiB/token, gaze at L35. SHARP and +16 error 0.0, maximum attention conservation error 1.82e-7. |
| SWA-inclusive | Gemma-2-2B-it | SWA-4096, SHARP and +16 error 0.0. First-value recall rose from **3/24 → 24/24** with SHARP. Conflict recall rose from **21/32 → 32/32** with BOKEH +2048. |
| SWA-inclusive | Muse-Glimmer-1.5-30B | 52 layers with SWA-2048 and 13 global NoPE layers. 52 KiB/token, gaze at L43, SHARP error 0.0, conservation error 2.10e-7. Uses SHARP pagination. |
| Looped global NoPE | Dory 2.0 4B | `last_loop` retains 6/52 layers, 24 KiB/token (one sixth of Qwen3-4B). SHARP error and +16 gap-invariance error were 0.0. Closed-book → SHARP recall was **1/24 → 24/24**. |

The eight-model causal suite used greedy decoding with the answer absent from Band 2. Each recency pair ran in both orientations. The +16 check tests splicing accuracy. The recall trials use the gap selected for each model.

### Tier 2 — global-only recurrent hybrids

| Model | Layers and KV payload | Calibration and decode evidence |
| --- | --- | --- |
| Qwen3.5-4B | 24 DeltaNet + 8 partial-RoPE attention layers. 32 KiB/token, one quarter of the equivalent dense layout. | SHARP and +16 error 0.0. Synthetic recall **1/24 → 24/24**. Conflict recall **15/32 → 29/32** with BOKEH +2048. |
| Qwen4-35B-A3B | 30 DeltaNet + 10 global QSA layers in an MoE model. 20 KiB/token, one sixteenth of Llama-3.3-70B. | Gaze at L31. SHARP error, +16 error and recurrent-state bleed were all 0.0. |

Three quarters of each hybrid’s layers are recurrent and cannot attend directly to mounted KV. On the B200 rotation test, Qwen4 read the short mounted snippet correctly on **10/24** trials, compared with **23/24** for Llama and **24/24** for Muse. Reframing the mounted history record from a user-prefixed statement to an explicit latest-version record moved Qwen4 from **0/16 to 7/16** in a separate framing probe. Readout varies with framing, model and task even when calibration is exact.

**Fail-closed control.** Gate 1 rejected Granite-4.0-H-Micro (Mamba2) and emitted no partial profile.

### Optical isolation and temporal supersession

- **Optical isolation.** An application-level authority gate framed flagged pages as data and applied BOKEH +1024. Live injection successes fell from **10/48 to 2/48** on Qwen3-4B and **3/48 to 0/48** on Qwen3.5-4B. Both retained **56/56** benign answers. Permanent-admission decisions were dry runs. The gate also quarantined 31/32 and 32/32 legitimate imperatives, respectively.
- **Temporal supersession.** On 24 revision chains, promoting the current revision to SHARP improved latest-value answers over a flat SHARP mount from **18/24 to 24/24** on Qwen3-4B, **12/24 to 23/24** on Qwen3.5-4B and **10/24 to 24/24** on Dory. Older pages moved to BOKEH where supported or offstage on NoPE.

The zero-fork integration compiles against public `llama.h`. Its `cb_eval` callback depends on internal ggml tensor names and execution order, including `inp_pos`, `cache_k_l*` and `kq_soft_max-*`. The default tapped context uses non-flash attention to expose probabilities. Setting `enable_taps=false` requests stock llama.cpp AUTO Flash Attention. Kernel selection depends on the backend and model. Mounted page tokens occupy KV cells within `n_ctx` and consume attention FLOPs at decode. Mounting avoids re-stuffing the page into the Band-2 query.

## Sliding-window and global attention

For Gemma 2 and Muse Glimmer, Band 1 keeps the keys and values from every attention layer. Changing the sink text invalidates the SWA page pool. SWA `CKVP0001` save and load require empty sinks. The standalone isolated encoder supports full-attention models only. Page encoding uses the current sink prefix and retains only the page rows. The global-layer mask identifies eligible gaze layers. Signature calibration can use residuals from either layer type. Pure recurrent models, sliding-only layouts and unknown window patterns fail closed.

Call `fovea_kv_swa_info(h, &window)` in C or `swa_info()` in Python and Rust to read the model window. A zero value means ordinary context limits apply. On SWA, the driver conservatively keeps the entire logical layout, including sinks, pages, gaps, HUD and stream, **strictly below the window**. This reserves the next position used by the upstream allocator when deciding whether to reuse a cell. Mount, append and generation reject oversized requests with `FOVEA_KV_ERR_INVALID_ARG`. Generation checks the requested token budget before decoding.

SWA handles default to SHARP pagination. Loading an SWA profile checks its full GGUF digest and records the calibrated gap in the process, keyed by digest and selected layers. Opening a matching handle snapshots that policy. A positive gap requires exact +16 reference logits on both the first post-gap token and its continuation, conserved attention, and correct greedy conflict recall in both orientations with an improvement over SHARP. Global NoPE and failed optical gates use `nope_paginate`. Each mount checks the requested delta and window again.

The release checks cover Gemma calibration, window overflow, rollback and continuation after cache relocation. [Release verification](docs/verification.md)

## Fovea Compass, Clock Control & Per-Pack Calibration (v2.4.0)

- **Fovea Compass (`include/fovea_kv_compass.h`):** Self-contained C11 API (`sizeof(fovea_kv_compass_hit_t) == 120` B) over a centered `W_PK` concept field (`hidden_dim <= 8192`, `proj_dim <= 512`, `top_k == 8`) with `1 KiB` FP32 EMA temporal smoothing and `4 KiB` neutral-prose CSLS hubness centering (`-lambda_hub * hub_bias[i]` enforced strictly on `FOVEA_KV_LM_TOPIC` slots and cleared automatically on kind transitions). Provides both a pure-CPU host path (`fovea_kv_compass_eval_host`, zero CUDA calls on fresh/CPU-only contexts; pulls device EMA state if called after a prior GPU evaluation) and optional in-place `sm_89` CUDA kernels (`fovea_kv_compass_eval_device_ptr`, race-free last-retiring-CTA EMA writeback, ordered mirror publication via `ev_mirror_ready`, cross-stream `cudaStreamWaitEvent`, and post-launch `stream_dirty` tracking). Attaching via `fovea_kv_attach_compass` observes only `l_out-<tap_layer>` (`l_last-<tap_layer>` on multi-stream QSA CPU handles) so stock Flash Attention `AUTO` stays active, and fails closed on wrong hidden width, unsupported dtype, non-dense stride, or unexpected host residency in GPU mode.
- **Looped-model clock control (`include/fovea_kv_backend.h`):** Additive capability bits `FOVEA_KV_CAP_CLAMPED_CLOCK` (bit 9) and `FOVEA_KV_CAP_EARLY_LANDING` (bit 10) plus trailing `fovea_kv_backend_v1_t` callbacks `set_clock_policy` (`NATIVE`, `CLAMPED` e.g. `clamped_d6`/`clamped_d8`, `EARLY_LAND` e.g. `spoof_r2_c44`) and `read_loop_gaze` (`band1_mass`, `delta_3_1_lag2`, `delta_3_2`, `p1_top_prob`). Legacy v2.3.x vtables continue to open cleanly via `FOVEA_KV_BACKEND_V1_V23_SIZE`.
- **Per-pack calibration TOML:** Zero-dependency `fovea_kv_load_pack_cal_toml` / `fovea_kv_save_pack_cal_toml` (`[pack_calibration]` with `pack_id`, `model_sha256`, `tau_gaze`, `tau_delta_3_2`, `tau_wpk_mounted`, `tau_void`, `ema_alpha`, `hub_lambda`). Rejects symlinks (`O_NOFOLLOW`), FIFOs, non-finite values, leading-zero numbers, invalid UTF-8 (including comments), duplicate/unknown/missing keys, and leaves outputs untouched on failure; accepts representable IEEE-754 subnormals. Reflects cross-corpus evidence that `tau_gaze` is per-pack rather than universal across packs.
- **Rust & Python bindings:** Zero-dep `rust/fovea-kv` (`2.4.0`) exposes owning `FoveaKv::attach_compass` / `detach_compass` / `last_compass_hit`, `FoveaCompass` (checked casts), `ClockPolicy`, `LoopGaze`, and `PackCalibration`. `python/fovea_kv.py` (`2.4.0`) exposes matching lifetime-coordinated `ctypes` wrappers with read-only dimensions.

> Stage 1 verifies CPU-only behavior (`CUDA_VISIBLE_DEVICES=""`) and `nvcc -arch=sm_89` compilation (`0` spills). Live RTX 4050 GPU verification for v2.4.0 is scheduled for Stage 2 before tagging.

## Build and calibrate

On Linux, install a C11/C++20 toolchain, CMake 3.20+, pkg-config, OpenSSL libcrypto, Jansson 2.10+ and the shared `llama.cpp` and ggml libraries with headers. For a nonstandard installation, pass `-DFOVEA_LLAMA_DIR=/path/to/llama.cpp` when configuring.

```sh
export CUDA_VISIBLE_DEVICES=""
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ctest --test-dir build --output-on-failure
```

For CPU-only deployments, use a CPU-only build of `llama.cpp` or expose only CPU plugins to ggml. Setting `ngl=0` disables layer offload, but a mixed backend installation can still load CUDA libraries during discovery.

Run `fovea-calibrate <model.gguf>` to write `<gguf_sha256>.fovea.json` in the working directory. To use a fixed filename for the examples below, run these commands from the repository root with your GGUF at `model.gguf`.

```sh
./build/fovea-calibrate model.gguf --threads 8 --out model.fovea.json
./build/fovea-calibrate model.gguf --load model.fovea.json --strict-hash
```

1. **Compatibility** checks SHARP, +16 RoPE parity or NoPE gap invariance, attention conservation and recurrent isolation where applicable.
2. **Gaze** evaluates only global attention layers. It rotates the target through three slots over six trials and selects the strongest positive mean margin over the best distractor.
3. **Signature** searches 40–85% of model depth for the largest cosine margin between paraphrases and unrelated pages.
4. **Bokeh** skips the sweep for NoPE and returns a zero delta. On rotary models it maximizes log attention contrast over eligible gaps of 0, 256, 512, 1024 and 2048 while retaining at least 80% of the baseline first-answer-token probability.
5. **Primacy** measures how three identical pages divide attention by slot.

Both v1 and v2 profiles load before opening the engine. Symlinks are rejected. Strict mode checks the GGUF digest. The loader sets both tap layers and returns Δ* separately for per-page use. A zero recommendation means SHARP. Without a profile, automatic gaze and signature layers target 58.3% and 63.9% of depth.

For the model-backed hybrid rollback tests, configure with `-DFOVEA_KV_BUILD_FAULT_TEST=ON` and run `./build/hybrid_test MODEL.gguf` with CUDA hidden. The fault hooks are compiled only into test binaries. Run `PYTHONPATH=python python -m unittest python.test_architecture python.test_profile` to exercise negative architecture and profile tests. Set `FOVEA_KV_TEST_MODEL` to a Qwen3-0.6B GGUF to include the live Python calibration test.

## Mount a page

### C11

Save as `example.c` and compile with `cc -std=c11 example.c -Iinclude -Lbuild -lfovea_kv -o example`. The [public header](include/fovea_kv.h) defines the full ABI and result ownership.

```c
#include <fovea_kv.h>
#include <stdio.h>

int main(void) {
    fovea_kv_config_t cfg;
    fovea_kv_config_default(&cfg);
    cfg.model_path = "model.gguf";
    cfg.ngl = 0;
    int32_t delta = 0;
    if (fovea_kv_load_profile("model.fovea.json", true, &cfg, &delta) != FOVEA_KV_OK)
        return 1;

    fovea_kv_t *kv = NULL;
    char err[512] = {0};
    if (fovea_kv_open(&cfg, &kv, err, sizeof err) != FOVEA_KV_OK) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    fovea_kv_page_meta_t page;
    uint32_t active;
    int ok = fovea_kv_pool_encode_page(kv, "note", "Box B is blue.\n", &page) == FOVEA_KV_OK
          && fovea_kv_pool_set_state(kv, "note", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK
          && fovea_kv_stream_begin(kv, "Color of box B:", &active) == FOVEA_KV_OK;
    fovea_kv_gen_cfg_t gen;
    fovea_kv_gen_cfg_default(&gen);
    gen.max_tokens = 16;
    gen.capture_gaze = true;
    fovea_kv_gen_result_t out = {0};
    if (ok) ok = fovea_kv_stream_generate(kv, &gen, &out) == FOVEA_KV_OK;
    if (ok) {
        puts(out.text);
        fovea_kv_gen_result_free(&out);
    }
    fovea_kv_close(kv);
    return ok ? 0 : 1;
}
```

### Rust

Add [the local crate](rust/fovea-kv/Cargo.toml) with `cargo add --path /path/to/fovea-kv/rust/fovea-kv` in your application. Set `FOVEA_KV_LIB_DIR` to the absolute native build directory if it differs from the default `build/`. Run from the directory containing the GGUF and profile.

```rust
use fovea_kv::{Config, FoveaKv, GenConfig, PageMode};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = Config::new("model.gguf");
    cfg.ngl = 0;
    let delta = cfg.load_profile("model.fovea.json", true)?;
    let mut kv = FoveaKv::open(&cfg)?;
    kv.pool_encode_page("archive", "Box B used to be red.\n")?;
    let mode = if delta > 0 { PageMode::Bokeh } else { PageMode::Sharp };
    kv.pool_set_state("archive", mode, delta)?;
    kv.pool_encode_page("note", "Box B is now blue.\n")?;
    kv.pool_set_state("note", PageMode::Sharp, 0)?;
    kv.stream_begin("Current color of box B:")?;
    let gen_cfg = GenConfig { max_tokens: 16, capture_gaze: true, ..Default::default() };
    let out = kv.stream_generate(&gen_cfg)?;
    println!("{} {:?}", out.text, out.page_gaze);
    Ok(())
}
```

### Python

Run `export PYTHONPATH="$PWD/python"` from the repository root. The [Python module](python/fovea_kv.py) uses `ctypes` in-process and also provides `FoveaKVDaemon` for the JSON-RPC stdio server.

```python
from fovea_kv import FoveaKVDirect, PageMode

with FoveaKVDirect("model.gguf", ngl=0, profile="model.fovea.json", strict_hash=True) as kv:
    kv.pool_encode_page("archive", "Box B used to be red.\n")
    mode = PageMode.BOKEH if kv.bokeh_delta else PageMode.SHARP
    kv.pool_set_state("archive", mode, kv.bokeh_delta)
    kv.pool_encode_page("note", "Box B is now blue.\n")
    kv.pool_set_state("note", PageMode.SHARP, 0)
    kv.stream_begin("Current color of box B:")
    out = kv.stream_generate(max_tokens=16, capture_gaze=True, capture_wsig=True)
    print(out["text"], out["page_gaze"])
```

## License

[MIT](LICENSE)
