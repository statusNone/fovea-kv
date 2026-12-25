# fovea-kv v2.1.0

Mount text pages in a running `llama.cpp` context without putting page text in the query. The C++20 driver exposes a C11 ABI with Rust and Python bindings. Version 2.1 adds interleaved sliding-window and global attention. All 34 v2.0 functions and their struct layouts remain available at ABI version 1.

**SHARP** places pages next to the query. **BOKEH** opens a gap in rotary positions without adding filler tokens. On NoPE models use SHARP and paginate by changing which pages are mounted. The driver rejects nonzero deltas and BOKEH on NoPE.

## One context, three bands

```text
+---------------+---------------------------+---------------------+
| Band-0 Sinks  | Band-1 SHARP/BOKEH Pool   | Band-2 Working Ring |
| pinned prefix | mounted pages + RoPE gaps | prompt and decode   |
+---------------+---------------------------+---------------------+
                     ^                  ^
               isolated page      isolated page
                  SHARP              BOKEH
```

- **Band 0** pins a prefix across page changes and ring eviction.
- **Band 1** encodes pages on separate sequences. A mount shares their KV cells with the live sequence. A gap consumes position range but adds no KV cells. Slot and token budgets bound the pool.
- **Band 2** holds the live stream. Evicting old tokens leaves both the prefix and mounted pages intact.

The gaze tap sums attention by page. The `W_sig` tap reads residual vectors at a separate layer. Both can run during decode. The pool supports optional LRU eviction. Pure GQA supports model-bound `CKVP0001` snapshots. Hybrid save, load and isolated encode return `FOVEA_KV_ERR_INVALID_ARG` because this format lacks the tokens needed to relocate a page.

## Recurrent hybrids

The driver uses stock public `llama.h` and requires no fork or patches. Each hybrid page is encoded with the pinned sinks on a separate sequence. The pool keeps its global K/V cells and token IDs. A mount restores the post-sink recurrent state with a reusable host `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` snapshot. The live query can attend to the pages without inheriting their DeltaNet, GDP or Mamba state.

- **Qwen3.5** uses multi-position RoPE. Stock memory cannot shift these cells. Forward batch positions provide the gap directly. The driver reuses KV at unchanged positions and re-encodes moved pages on scratch space. Changing sinks also invalidates cached prefixes.
- **Dory 2.0** requires a stock build that recognizes `dory2`. The public KV override selects `last_loop` while preserving the GGUF loop count. The final loop supplies the repeated layers' gaze and signature measurements. A scratch sequence advances the recurrent timestamp without shifting sink keys.
- **Capacity** must cover the pinned pages and live stream, plus scratch cells for relocated pages and a shadow stream during remount. Recurrent storage scales with the configured sequence count. Set `band1_max_slots` to the number of pages needed. Hybrid ring eviction replays retained tokens.
- **Inspection** uses `fovea_kv_arch_info` in C, `arch_info()` in Rust and Python, and `global_attn_layers()` on the Rust result. Automatic gaze chooses a nearby global layer. An explicit inactive gaze layer is rejected. The ABI version remains 1.

### Local v2 measurements

CPU calibration on Q6_K hybrids used separate reference contexts. Both had zero maximum logit error for SHARP and the +16 test, and byte-identical recurrent snapshots after normalizing sequence identity and timestamp. The +16 test measures gap invariance for NoPE. The causal probes used greedy decoding with the strict-hash profile on a laptop RTX 4050.

| Model | Global layers | F16 bytes/token | Gaze | `W_sig` | Calibration | Conservation | Closed → SHARP |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Qwen3.5-4B | 3, 7, 11, 15, 19, 23, 27, 31 | 32,768 | L19 | L26 | +2048 | 1.66e-7 | 1/24 → 24/24 |
| Dory 2.0 4B, four loops | 5, 12, 19, 26, 33, 42 | 24,576 | L26 | L43 | `nope_paginate` | 1.49e-7 | 1/24 → 24/24 |

The Qwen3.5 payload is 4× smaller than a 32-layer dense equivalent (131,072 bytes/token). Dory is 6× smaller than Qwen3-4B (147,456 bytes/token), or 2.5× smaller than Dory's default four-loop `per_loop` cache (61,440 bytes/token). These ratios count logical attention payload only. They exclude model weights, recurrent state and temporary allocations.

In 16 counterbalanced Qwen3.5 conflict pairs the nearer answer won 15/32 with both pages SHARP, 28/32 at a fixed +1024 gap and 29/32 at the calibrated +2048 gap. The +2048 test used a 4096-position context to leave room for the pages and query. These are short retrieval probes. Other hybrid GGUF variants, including Granite and Qwen4, need their own calibration.

### Pure GQA reference results

The local v2 CPU reruns of Qwen3-0.6B and Qwen3-4B Instruct 2507 matched every common v1.1.0 calibration field except the schema identifier. Each improved from 0/4 to 4/4 mounted codes. Recency results matched the first two rows below.

Eight pure grouped-query attention (GQA) models from Alibaba, Meta and Mistral AI span 28–64 layers and RoPE bases from 500K to 100M. The CPU runs used `fovea-kv` v1.1.0 and `llama.cpp` revision `1579b0254527`. A second run of the same 0.6B GGUF on another CPU is excluded from the counts.

Every row measured **0.000000** maximum absolute logit error for both **SHARP** and **BOKEH +16** against independent `llama.cpp` contexts. Maximum attention conservation error was **2.10e-7** (limit `1e-6`). The fixed +16 parity probe is separate from the calibrated gap Δ* used in the recency trials.

| Model | Layers | RoPE base | Gaze | `W_sig` | Δ* | Gaze lift | Conservation error | Recency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 28 | 1M | L26 | L23 | +256 | 2.36× | 1.82e-7 | 6/8 → 7/8 |
| Qwen3-4B Instruct 2507 | 36 | 5M | L24 | L30 | +1024 | 1.41× | 1.85e-7 | 4/8 → 8/8 |
| Qwen3-8B | 36 | 1M | L24 | L30 | +1024 | 1.23× | 1.80e-7 | 4/8 → 8/8 |
| Qwen3-14B | 40 | 1M | L27 | L28 | +2048 | 11.94× | 1.89e-7 | 7/8 → 8/8 |
| Qwen3-32B | 64 | 1M | L52 | L26 | +2048 | 3.61× | 2.10e-7 | 7/8 → 8/8 |
| Llama-3.1-8B Instruct | 32 | 500K | L20 | L22 | +256 | 2.35× | 1.80e-7 | 6/8 → 8/8 |
| Mistral-Nemo-12B Instruct 2407 | 40 | 1M | L18 | L24 | +512 | 2.90× | 1.65e-7 | 7/8 → 8/8 |
| Mistral-Small-24B Instruct 2501 | 40 | 100M | L23 | L28 | +256 | 1.00× | 1.88e-7 | 7/8 → 8/8 |

Quantization was Q8_0 for 0.6B, Q6_K for 4B and Q4_K_M otherwise. Gaze lift divides the calibrated target-minus-distractor attention margin by the margin at the 58.3% depth heuristic (`round(0.583 × layers)`).

### What changed at decode time

With strict GGUF hash checks and greedy decoding, the counterfactual needle test went from **0/32** closed-book to **32/32** with the answer mounted in Band 1 as SHARP. There were **zero Band-2 leaks**.

The recency test used four conflicting memory pairs per model, each in both orientations, with no textual recency hints. The control mounted both memories SHARP. The intervention applied BOKEH to the stale memory.

| Models | Both SHARP | Calibrated BOKEH | Improved / regressed | Exact two-sided McNemar p |
| --- | ---: | ---: | ---: | ---: |
| All eight | 48/64 | 63/64 | 15 / 0 | 6.10e-5 |
| Seven ≥4B | 42/56 | 56/56 | 14 / 0 | 1.22e-4 |

These are trial-level comparisons paired by model, memory pair and orientation. Trials share models and tasks. The results describe these short probes and do not establish long-context accuracy.

### What the sweeps show

- The two 36-layer Qwen3 models agree on L24, L30 and +1024 despite widths of 2,560 and 4,096. RoPE base and quantization also differ, so this comparison cannot isolate width.
- Qwen3-14B gained the most gaze contrast. L27 delivered **11.94×** the margin at the heuristic L23.
- On Qwen3-32B the order reverses relative to the 36-layer models. `W_sig` peaks early at L26 (40.6% of 64 layers) and gaze peaks deep at L52 (81.2%).
- Δ* varies non-monotonically with RoPE base. Mistral-Small-24B at 100M peaked at +256, the same gap as Llama-3.1-8B at 500K.

## Sliding-window and global attention

For Gemma 2 and Muse Glimmer, Band 1 keeps the keys and values from every attention layer. Page encoding uses the current sink prefix and retains only the page rows. The global-layer mask identifies eligible gaze layers. Signature calibration can use residuals from either layer type. Pure recurrent models, sliding-only layouts and unknown window patterns fail closed.

Call `fovea_kv_swa_info(h, &window)` in C or `swa_info()` in Python and Rust to read the model window. A zero value means ordinary context limits apply. On SWA, the driver conservatively keeps the entire logical layout, including sinks, pages, gaps, HUD and stream, **strictly below the window**. This reserves the next position used by the upstream allocator when deciding whether to reuse a cell. Mount, append and generation reject oversized requests with `FOVEA_KV_ERR_INVALID_ARG`. Generation checks the requested token budget before decoding.

SWA handles default to SHARP pagination. Loading an SWA profile checks its full GGUF digest and records the calibrated gap in the process, keyed by digest and selected layers. Opening a matching handle snapshots that policy. A positive gap requires exact +16 reference logits on both the first post-gap token and its continuation, conserved attention, and correct greedy conflict recall in both orientations with an improvement over SHARP. Global NoPE and failed optical gates use `nope_paginate`. Each mount checks the requested delta and window again.

On Gemma-2-2B-it Q6_K, full-layer Band 1 improved first-value retrieval from **3/24 closed-book to 24/24 SHARP**. The calibrated +2048 gap improved conflict recall from **21/32 to 32/32**. The flagship Muse Glimmer and Qwen4 tap results are source audits pending live validation. [Release verification](build/verification.md)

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

Add [the local crate](rust/fovea-kv) with `cargo add --path /path/to/fovea-kv/rust/fovea-kv` in your application. Set `FOVEA_KV_LIB_DIR` to the absolute native build directory if it differs from the default `build/`. Run from the directory containing the GGUF and profile.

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
