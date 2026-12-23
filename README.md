# `fovea-kv`

A standalone, model-agnostic **C++20 + pure C11 ABI** 3-band KV-cache feed driver built over `llama.cpp`, with zero-dependency bindings for **C11**, **Rust**, **Python (`ctypes`)**, and a thin line-delimited **JSON-RPC stdio daemon**.

The runtime accepts arbitrary text and uses no application-specific prompt template. It exposes a fixed-budget unified KV-cache engine with microsecond hot-page mounting, exact hollow-gap RoPE Bokeh separation, read-only zero-drift attention-gaze and semantic-signature (`W_sig`) taps, portable `CKVP0001` KV page serialization, and an optional swappable LoRA slot bay.

---

## Architecture

### 3-Band Unified KV-Cache Layout

A single unified KV context (`n_ctx`) is allocated once at `fovea_kv_open` and partitioned into three managed bands plus an isolated staging sequence:

| Band | Sequence(s) | Purpose |
| --- | --- | --- |
| **Band 0 — Pinned Sinks** | `seq 0` prefix `[0 .. band0_tokens)` | Persistent attention sinks / static anchor prefix, kept resident across Band-1 remounts and Band-2 ring evictions. |
| **Band 1 — Hot KV Pool** | `seq 2 .. (2 + band1_max_slots - 1)` | Pre-encoded KV pages held in hot slots with hard token/slot budgets (`band1_pool_cap`, `band1_max_slots`), optional LRU auto-eviction, and atomic all-or-nothing staging (`staging_seq`). Pages mount into `seq 0` in microseconds via `llama_memory_seq_add` + `llama_memory_seq_cp` in either `SHARP` (`Δ = 0`) or `BOKEH` (`Δ ∈ [1, 2048]`) mode. |
| **Page 0 — Generic HUD** | `seq 0` after Band 1 | Optional labeled UTF-8 byte-span or token-span header block decoded into `seq 0` with per-span read-only gaze aggregation. |
| **Band 2 — Warm Live Stream** | `seq 0` suffix | Unbroken live stream (`stream_begin` / `stream_append` / `stream_generate`) with enforced `band2_ring_cap`, arbitrary stop sequences, and physical ring eviction (`stream_evict_ring`) that preserves Band 0 and Band 1 untouched. |

### Key Mechanisms

- **Hollow-Gap RoPE Bokeh (`Δ ∈ [1, 2048]`):** Mounted `BOKEH` pages remain at their true KV positions without inserting dummy tokens. Token 0 after a gap decodes directly on `seq 0` while overriding `inp_pos -> start_pos` before layer-0 RoPE so `Q` and `K_new` rotate to exact `start_pos` (preserving exact relative RoPE separation `start_pos - pos_k` on Token 0), then advances the cell's logical position with a one-shot `-gap` cancellation on `build_graph_shift` so every subsequent token stays exact.
- **Model-Agnostic Auto-Depth Taps:** Setting `gaze_layer = -1` and `wsig_layer = -1` automatically resolves tap depths from `n_layer`:
  - `resolved_gaze_layer = round(0.583 * n_layer)` (e.g., `L21` on 36-layer models, `L16` on 28-layer models)
  - `resolved_wsig_layer = round(0.639 * n_layer)` (e.g., `L23` on 36-layer models, `L18` on 28-layer models)
  - Explicit layer indices can also be passed in `fovea_kv_config_t`.
  - Read-only `ggml` `cb_eval` taps introduce `0.000000` logit drift across the full vocabulary.
- **`Store-As-Base-KV` & Swappable LoRA Slot Bay:** LoRA adapters are optional (default OFF) and validated against a caller-specified `min_layer` floor. During `fovea_kv_pool_encode_page`, any active LoRA is suspended (`scale = 0.0`) so pooled Band-1 pages and their `W_sig` vectors always store pure base-model KV, then restored immediately afterward.
- **Portable `CKVP0001` Serialization:** `fovea_kv_pool_save_ckvp`, `fovea_kv_pool_load_ckvp`, and `fovea_kv_encode_ckvp_isolated` serialize Band-1 KV pages with SHA-256 payload integrity, 64-bit length overflow guards, and a content-bound model identity fingerprint computed from a full-file streaming SHA-256 of the GGUF plus architecture/RoPE/metadata/tokenizer identity.
- **All-or-Nothing Transactional Pool Commits:** Multi-victim LRU admission and page replacement plan all victims, capture a complete `seq 0` rollback snapshot, and pre-allocate the destination map node before mutating any victim mode or `seq 0`. Any `std::bad_alloc` or remount failure rolls back every victim's mode, position, and live `seq 0` KV cleanly with zero leaked cells or partial evictions.

---

## Building & Installing

### Prerequisites

- C++20 compiler (`g++` or `clang++`) and C11 compiler
- CMake `>= 3.20` and `pkg-config`
- `llama.cpp` shared libraries and headers (`libllama`, `libggml`, `libggml-base`, `llama.h`, `ggml.h`)
- OpenSSL `libcrypto` and Jansson `>= 2.10` (including development headers and `jansson.pc`)

### Build

If `llama.cpp` is installed in standard system paths (`/usr/include`, `/usr/lib`):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

To point at a custom `llama.cpp` install prefix or source/build directory, pass `-DFOVEA_LLAMA_DIR=<path>` (or export `FOVEA_LLAMA_DIR` / `LLAMA_CPP_DIR`):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFOVEA_LLAMA_DIR=/path/to/llama.cpp
cmake --build build -j
```

For build-tree binaries, set `export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`. All targets omit RPATH. The build produces these files.

- `build/libfovea_kv.so` — shared library exporting all 31 original C11 ABI v1 symbols and two calibration functions
- `build/fovea-kv-daemon` — line-delimited JSON-RPC stdio daemon built solely on `include/fovea_kv.h`
- `build/fovea-calibrate` — CPU-only five-gate GGUF calibration
- `build/fovea_kv_selftest` — standalone 12-part self-test binary

### Install & `pkg-config`

```sh
cmake --install build --prefix /usr/local
pkg-config --cflags --libs fovea-kv
```

Installs:
- `<prefix>/include/fovea_kv.h`
- `<prefix>/lib/libfovea_kv.so`
- `<prefix>/bin/fovea-kv-daemon`
- `<prefix>/bin/fovea-calibrate`
- `<prefix>/lib/pkgconfig/fovea-kv.pc` (relocatable `${pcfiledir}/../..` prefix)

When linking an external C or Rust binary against a non-system `--prefix` install on Linux, pass `-Wl,-rpath,<prefix>/lib` at link time or set `LD_LIBRARY_PATH=<prefix>/lib` at runtime so the dynamic linker locates `libfovea_kv.so`.

### Optional Multi-Victim Fault-Injection Rollback Test

The shipped `libfovea_kv.so` compiles with zero fault-injection hooks. To build the isolated multi-victim OOM and late-remount rollback verification binary:

```sh
cmake -S . -B build-fault -DCMAKE_BUILD_TYPE=Release -DFOVEA_KV_BUILD_FAULT_TEST=ON
cmake --build build-fault --target fovea_kv_rollback_test -j
./build-fault/fovea_kv_rollback_test --model /path/to/model.gguf
```

---

## Zero-training calibration (v1.1.0)

The calibrator reads one GGUF on CPU and writes a profile in the working directory. It never trains, samples a completion, or changes model weights. Use the same backend and thread count to reproduce a run.

```sh
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES=""
profile=$(./build/fovea-calibrate model.gguf --ngl 0 --threads 6)
./build/fovea-calibrate model.gguf --load "$profile" --strict-hash
```

The default filename is `<gguf_sha256>.fovea.json` using the full file digest. Use `--out PATH` for an explicit filename and `--json` to print the profile in addition to saving it. Only `--ngl 0` is accepted. A failed gate prints a JSON diagnostic with `compatible: false` and a reason, exits nonzero, and leaves any existing profile untouched.

### Reading the five measurements

1. Architecture checks exclude sliding-window, hybrid, recurrent and non-shiftable models. Two single-token probes compare SHARP and a 16-position BOKEH gap against independent llama.cpp contexts. The reference advances cached position metadata while keeping the key at zero. Maximum absolute logit error must be below 0.01. Across all probes and layers the per-head mass error, mean mass error and padding mass must stay within `1e-6`.
2. `per_layer_gaze` is a signed attention margin. Two paraphrased questions ask for the color assigned to box B. The target and two unrelated pages rotate through all three slots. Each query starts with a fresh stream. At the final prompt token, subtract the stronger distractor’s attention mass from the target’s mass, then average over the six trials. A negative score favors a distractor. A layer scores zero if total Band-1 mass falls below 10% in any trial. The first positive maximum gives `peak_gaze_layer`. Calibration fails if no layer has a positive score. Divide the selected index by `n_layer` for `peak_gaze_depth`.
3. `per_layer_wsig_margin` contains the mean difference between cosine similarity to a paraphrase and to unrelated pages. The probe uses eight pairs and standardizes each coordinate of the token-mean signatures across the 16 pages. Candidates span 40–85% depth inclusive, rounded inward. The last layer is excluded because it may lack full token rows. The lower bound is clamped to the upper bound for small models, so a four-layer model uses L2 alone. Other indices are JSON null. The first positive maximum gives `peak_wsig_layer`.
4. `bokeh_sweep` records foreground and background mass, log mass ratio, and the probability of the first correct answer token for gaps 0, 256, 512, 1024 and 2048. The probe respects the training context, a 4096-position budget, and a conservative gap ceiling of the RoPE base (default 10000 if unspecified). The recommendation maximizes log contrast while retaining at least 80% of baseline probability. Zero means keep the page SHARP. This short recall check cannot establish long-context quality.
5. `slot_primacy_bias` averages the normalized shares of three identical neutral slots across question and instruction prompts. Subtract it from **slot-normalized** attention in the same order. The two raw mass arrays are also available.

The six-thread CPU runs below illustrate how the peaks vary by model. Both signature peaks fall at the upper edge of the current search window. The gaze margins compare layers on the same six retrieval trials.

| Model | Layers | L13 margin | Peak gaze | Peak margin | Peak signature | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B Q8_0 | 28 | 0.01882 | L26 | 0.04772 | L23 | 256 |
| Qwen3-4B-Instruct-2507 Q6_K | 36 | 0.00820 | L24 | 0.08383 | L30 | 1024 |

### Applying a profile

Regenerate any earlier raw-attention profiles. The loader requires `gaze_metric` to be `rotated_target_minus_max` and checks the widened signature window. The filename still depends only on the GGUF digest. Automatic layer defaults remain unchanged when no profile is loaded.

Use a regular file for the profile. The loader rejects a symbolic link in the final path component (`O_NOFOLLOW`). This restriction applies to the profile path only, so GGUF paths can still use symlinks.

`fovea_kv_calibrate(model_path, threads, report, FOVEA_KV_PROFILE_CAP)` produces the JSON in a caller-owned buffer. The loader validates schema, finite values, layer and context bounds, gate results, curves and chosen maxima before changing either layer. Strict mode rereads the entire GGUF and compares its SHA-256. Without strict mode the caller is responsible for matching the model. The file digest identifies the model and does not authenticate the profile.

ABI v1 stores the gap per page. The loader returns it separately so all existing structures keep their layout. Allow room for the gap in the runtime context.

```c
fovea_kv_config_t cfg;
fovea_kv_config_default(&cfg);
cfg.model_path = "model.gguf";
int32_t delta = 0;
if (fovea_kv_load_profile("model.fovea.json", true, &cfg, &delta) != FOVEA_KV_OK)
    return 1;
/* Open with cfg. After encoding a background page, use
   fovea_kv_pool_set_state(h, "bg", delta ? FOVEA_KV_PAGE_BOKEH : FOVEA_KV_PAGE_SHARP, delta). */
```

Rust's `let delta = cfg.load_profile(path, true)?;` applies both layers before `FoveaKv::open`. Python's `load_profile(path, model_path=model, strict_hash=True)` returns a `Calibration` with all three values. Alternatively, open `FoveaKVDirect(model, profile=path, strict_hash=True)` and use `kv.bokeh_delta`.

Run `ctest --test-dir build --output-on-failure` for native loader tests. Run `FOVEA_KV_TEST_MODEL=/path/to/model.gguf python3 python/test_profile.py` to check the Python binding, repeatability and live profile application. The test independently reconstructs the peak gaze margin with the single-layer API.

---

## Quickstart Examples

### 1. C11 (`include/fovea_kv.h`)

```c
#include <fovea_kv.h>
#include <stdio.h>

int main(void) {
    fovea_kv_config_t cfg;
    fovea_kv_config_default(&cfg);
    cfg.model_path = "/path/to/model.gguf";
    cfg.n_ctx = 2048;
    cfg.band1_pool_cap = 512;
    cfg.ngl = 0; /* CPU-only; set >0 for GPU offload */
    cfg.threads = 8;

    fovea_kv_t *kv = NULL;
    char err[512] = {0};
    if (fovea_kv_open(&cfg, &kv, err, sizeof(err)) != FOVEA_KV_OK) {
        fprintf(stderr, "open failed: %s\n", err);
        return 1;
    }

    fovea_kv_page_meta_t meta;
    fovea_kv_pool_encode_page(kv, "doc_a", "Active record: code=ZETA9.\n", &meta);
    fovea_kv_pool_set_state(kv, "doc_a", FOVEA_KV_PAGE_SHARP, 0);

    uint32_t kv_active = 0;
    fovea_kv_stream_begin(kv, "What is the active record code? ", &kv_active);

    fovea_kv_gen_cfg_t gcfg;
    fovea_kv_gen_cfg_default(&gcfg);
    gcfg.max_tokens = 32;
    gcfg.temperature = 0.0f;
    gcfg.capture_gaze = true;

    fovea_kv_gen_result_t res = {0};
    if (fovea_kv_stream_generate(kv, &gcfg, &res) == FOVEA_KV_OK) {
        printf("output: %s (kv_active=%u)\n", res.text, res.kv_active);
        fovea_kv_gen_result_free(&res);
    }

    fovea_kv_close(kv);
    return 0;
}
```

Compile with strict C11:

```sh
cc -std=c11 -pedantic-errors -Wall -Wextra -Werror example.c \
   -Iinclude -Lbuild -Wl,-rpath,"$PWD/build" -lfovea_kv -o example
```

### 2. Rust (`rust/fovea-kv/`)

Point `FOVEA_KV_LIB_DIR` at the directory containing `libfovea_kv.so` (defaults to `../../build`):

```sh
FOVEA_KV_LIB_DIR="$PWD/build" FOVEA_KV_TEST_MODEL=/path/to/model.gguf \
    cargo test --manifest-path rust/fovea-kv/Cargo.toml
```

```rust
use fovea_kv::{Config, FoveaKv, GenConfig, PageMode};

let mut cfg = Config::new("/path/to/model.gguf");
cfg.n_ctx = 2048;
cfg.band1_pool_cap = 512;
cfg.ngl = 0;

let mut kv = FoveaKv::open(&cfg)?;
kv.pool_encode_page("doc_a", "Active record: code=ZETA9.\n")?;
kv.pool_set_state("doc_a", PageMode::Sharp, 0)?;
kv.stream_begin("What is the active record code? ")?;

let mut gcfg = GenConfig::default();
gcfg.max_tokens = 32;
let res = kv.stream_generate(&gcfg)?;
println!("{} (page_gaze={:?})", res.text, res.page_gaze);
```

### 3. Python (`python/fovea_kv.py` — `ctypes` or JSON-RPC Daemon)

Both `FoveaKVDirect` (in-process `ctypes`) and `FoveaKVDaemon` (subprocess JSON-RPC) expose the same API. Optional `FOVEA_KV_LIB_PATH` and `FOVEA_KV_DAEMON_PATH` environment variables override default binary paths.

```python
from fovea_kv import FoveaKVDirect, PageMode

with FoveaKVDirect("/path/to/model.gguf", n_ctx=2048, band1_pool_cap=512, ngl=0) as kv:
    kv.pool_encode_page("doc_bg", "Archive background record.\n")
    kv.pool_encode_page("doc_fg", "Active foreground record: code=ZETA9.\n")
    kv.pool_set_state("doc_bg", PageMode.BOKEH, 512)
    kv.pool_set_state("doc_fg", PageMode.SHARP, 0)

    kv.stream_begin("Summarize the active foreground record.\n")
    res = kv.stream_generate(max_tokens=32, temperature=0.0, capture_gaze=True, capture_wsig=True)
    print(res["text"], res["page_gaze"])
```

### 4. JSON-RPC Stdio Daemon (`fovea-kv-daemon`)

Start the daemon with one JSON object per line on `stdin` and one JSON response per line on `stdout`:

```sh
./build/fovea-kv-daemon --model /path/to/model.gguf --n-ctx 2048 --band1-cap 512 --ngl 0 <<'EOF'
{"cmd":"model_info"}
{"cmd":"pool_encode_page","page_id":"p0","text":"Active record: code=ZETA9.\n"}
{"cmd":"pool_set_state","page_id":"p0","mode":"SHARP","rope_delta":0}
{"cmd":"stream_begin","prompt":"Active record code: "}
{"cmd":"stream_generate","max_tokens":16,"temperature":0.0,"capture_gaze":true}
{"cmd":"shutdown"}
EOF
```

---

## C11 ABI v1 Reference (`33` Exported Symbols)

All exported functions contain C++ exceptions at the ABI boundary and return `fovea_kv_status_t` error codes (never unwinding into C, Rust, or Python callers).

| Category | Exported Symbols |
| --- | --- |
| **Lifecycle & Metadata (8)** | `fovea_kv_abi_version`, `fovea_kv_status_str`, `fovea_kv_config_default`, `fovea_kv_gen_cfg_default`, `fovea_kv_open`, `fovea_kv_close`, `fovea_kv_last_error`, `fovea_kv_model_info` |
| **Calibration (2)** | `fovea_kv_calibrate`, `fovea_kv_load_profile` |
| **Band 0 & Page 0 HUD (2)** | `fovea_kv_set_sinks_text`, `fovea_kv_set_hud` |
| **Band 1 Hot Pool & `CKVP0001` (10)** | `fovea_kv_pool_encode_page`, `fovea_kv_pool_get_wsig`, `fovea_kv_pool_get_page_meta`, `fovea_kv_pool_set_state`, `fovea_kv_pool_save_ckvp`, `fovea_kv_pool_load_ckvp`, `fovea_kv_encode_ckvp_isolated`, `fovea_kv_pool_evict`, `fovea_kv_pool_clear`, `fovea_kv_pool_stats` |
| **Band 2 Live Stream (6)** | `fovea_kv_stream_begin`, `fovea_kv_stream_append`, `fovea_kv_stream_generate`, `fovea_kv_gen_result_free`, `fovea_kv_stream_evict_ring`, `fovea_kv_stream_reset` |
| **Optional LoRA Bay (2)** | `fovea_kv_lora_register`, `fovea_kv_lora_set_active` |
| **Tokenizer & Logits (3)** | `fovea_kv_tokenize`, `fovea_kv_detokenize`, `fovea_kv_get_logits` |

---

## Verified Invariants

- **Clean Pure-C11 ABI:** `include/fovea_kv.h` compiles cleanly with `cc -std=c11 -pedantic-errors -Wall -Wextra -Werror`; `libfovea_kv.so` exports 33 `fovea_kv_*` symbols including all 31 original functions with zero leaked C++ symbols, zero build-tree RPATH, and zero process-global `setrlimit` mutations.
- **Exact Numerical Parity:** `0.000000` max absolute logit drift across all `151,936` logits for read-only taps ON vs OFF, `Δ = 0` hot-pool remounts, `Store-As-Base-KV` encoding under active LoRA, `CKVP0001` save/reload and isolated encoding, and exact `0.000000` gap-17 Hollow-Gap RoPE Bokeh parity on the 28-layer self-test model against an independent native `rope_freq_scale = 17` reference.
- **Transactional Rollback & Memory Safety:** Verified under injected multi-victim Phase-2 OOM, late `remount_seq0` failure, active-stream replace+victim failure, and mid-construction `gen_result` OOM with `0.000000` pre-vs-post live KV logit drift, `evictions_total == 0`, and zero leaks or UB under AddressSanitizer + LeakSanitizer + UBSan.
- **Deterministic Reproducible Builds:** `libfovea_kv.so`, `fovea-calibrate`, `fovea-kv-daemon`, and `fovea_kv_selftest` build byte-identically across independent out-of-tree Release directories.
- **Cross-Language Parity:** Identical generation text, gaze telemetry, and KV accounting across `FoveaKVDirect` (`ctypes`), `FoveaKVDaemon` (JSON-RPC), and the safe Rust `fovea-kv` crate, with consistent interior-NUL (`\x00` / `\u0000`) rejection across all bindings.

---

## License

MIT — see [LICENSE](LICENSE).
