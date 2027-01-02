# Callback backends

Use `fovea_kv_open` for stock llama.cpp. For an already initialized engine, fill
a `fovea_kv_backend_v1_t` and call `fovea_kv_create_with_backend`. Both constructors
return the same opaque handle type. Supply an idle context with an empty page table and grant the handle exclusive use until close. The callback path never opens a llama.cpp model.
The distribution still links the stock llama.cpp shared libraries.

Set `struct_size = sizeof(table)`, `abi_version = FOVEA_KV_BACKEND_ABI_V1` and
publish the supported capability bits. Describe the model, vocabulary and layer
dimensions in `describe`. The library copies the table and name. Keep the code
implementing the callbacks loaded until the handle closes. A successful open
transfers context teardown to `destroy`, when supplied. With a null destructor
the caller owns the context. Creation failures leave ownership with the caller.
Read creation diagnostics using `fovea_kv_last_error(NULL)` on the same thread.

Band-1 page IDs are strings. Encode allocates an unmounted page and accepts a
tokenized prefix for context. Release drops one owned page reference. Clear
detaches every mounted page. Reset clears the working stream while retaining
mounts. Each page operation must be atomic. A backend can report a decoder
failure requiring reset. The driver retains the committed batches and their
mount settings so it can replay the prior stream. Evicted encoded pages retain
a token recipe for replay. Loaded warm images retain their native payload
until their last stream reference expires.

Use `fovea_kv_backend_caps` before selecting focus. SHARP uses offset and beta
zero. A rotary backend can mount a calibrated BOKEH offset. A NoPE dimmer backend
can mount or update a page using `fovea_kv_pool_set_beta`. Its attention bias is
minus the supplied finite, nonnegative beta. Dory accepts beta through 1.5.
An unsupported optical operation returns `FOVEA_KV_ERR_UNSUPPORTED`.

The callback stream supports greedy sampling. Generation results include the requested page gaze and final token signature when the backend advertises the corresponding capabilities. A forward with a non-null hidden output captures the last token at the requested layer. Its sampler can return token -1
to indicate end-of-generation. Read attention with `fovea_kv_page_gaze` after
a forward. Use `fovea_kv_read_wsig` for a single-layer signature with optional
early exit and loop count. For retrieval, `fovea_kv_query_wsig` reads the first greedy continuation with the configured sinks and an empty Band 1. On end-of-generation it returns the final prompt signature. The active stream and its page mounts are preserved. Use `fovea_kv_forward_tokens` for raw Band-2 input
and reset before changing its loop count. Query payload sizes using
`fovea_kv_pool_page_bytes`. CKVP save and load are paired optional callbacks.
Snapshot implementations must validate the model identity and payload before
admitting an unmounted page.

The [public header](../include/fovea_kv.h) gives each buffer's C type. Sizing
calls to the tokenizer and detokenizer use a null output and zero capacity.
Detokenizer lengths exclude the trailing NUL. Calls receiving a text buffer
must reserve room for that terminator. All callbacks run synchronously.
Each handle has one calling thread at a time.

## CPU example

The [Dory adapter](../examples/dory_backend_adapter.c) loads the CPU engine at
runtime. The constructor requires a non-null context. Build with CMake testing enabled. Set `FOVEA_DORY_LIB` to the shared
library and `FOVEA_DORY_GGUF` to the Q6_K model. The standalone C test also
accepts `DORY_BAREMETAL_LIB` and `DORY_MODEL_GGUF`. Run the two backend tests together.

```sh
CUDA_VISIBLE_DEVICES="" ctest --test-dir build -V -R '^(backend|dory_backend)$'
```

The [live test](../tests/dory_backend_test.c) keeps the sink, question and
page order fixed across conflict arms, checks both tap layers and measures how
many query tokens enter Band 2. The model runs once per process.

On a CPU run with the Dory 2.0 4B Q6_K model, the closed-book answer was
`Unknown`. Mounting the first page SHARP produced `Wave`. Mounting both pages
at beta pairs (0, 1) and (1, 0) produced `Wave` and `Steel`, respectively.
The first page received L26 gaze masses of 0.0967 and 0.0332 in the conflict
arms. The process reported zero NVIDIA descriptors and zero Band-2 excerpt tokens.

Set callback readout layers and loop depth on a fresh handle with
`fovea_kv_set_backend_layers` and `fovea_kv_set_backend_loops`. The Dory
example targets the fixed Dory 2.0 4B layout because the bare-metal ABI has no
model metadata query. For depth 2–4, pass the same depth to
`dory_adapter_open_loops` and the handle. Page encoding caches a sink-conditioned
signature. Reading that signature only copies the stored vector. A warm-save
callback must serialize its immutable page while preserving the live stream.

## Additive v2.4.0 clock control & loop-gaze telemetry

`fovea_kv_backend_v1_t` retains `FOVEA_KV_BACKEND_ABI_V1` and accepts legacy
v2.3.x vtables (`struct_size == FOVEA_KV_BACKEND_V1_V23_SIZE`) unmodified.
Two optional trailing callbacks in [include/fovea_kv.h](../include/fovea_kv.h)
(using types from [include/fovea_kv_backend.h](../include/fovea_kv_backend.h))
extend looped models:

- `int32_t (*set_clock_policy)(void *ctx, const fovea_kv_clock_policy_t *policy);`
  paired with `FOVEA_KV_CAP_CLAMPED_CLOCK` (bit 9, replaying in-distribution
  conditioning past factory max `k`, e.g., `clamped_d6`/`clamped_d8`) and
  `FOVEA_KV_CAP_EARLY_LANDING` (bit 10, on-demand `cond(k, k)` early landing,
  e.g., `spoof_r2_c44`). Exposed via `fovea_kv_set_clock_policy`.
- `int32_t (*read_loop_gaze)(void *ctx, int32_t loop_idx, fovea_kv_loop_gaze_t *out);`
  reporting per-loop Band-1 gaze mass, `delta_3_1_lag2`, `delta_3_2`, and
  `p1_top_prob` for pre-Token-0 cousin-mount gating. Exposed via
  `fovea_kv_read_loop_gaze`, which zeroes `*out` on every error path (when
  `out != NULL`), verifies `out->loop_idx == loop_idx`, and checks finiteness
  and `[0, 1]` bounds on `band1_mass` and `p1_top_prob`.

Legacy v2.3.x backends return `FOVEA_KV_ERR_UNSUPPORTED` for both calls.
Backends advertising either clock capability bit without supplying
`set_clock_policy` are rejected during `fovea_kv_create_with_backend`.
