/* SPDX-License-Identifier: MIT */
/* fovea_kv.h — Standalone Model-Agnostic C99/C11 ABI for the FoveaOS 3-Band KV-Cache Feed Driver.
 *
 * Pure C header (zero C++ headers leaked, ABI version 1).
 * Provides:
 *   1. Fixed-VRAM-budget lifecycle with model-agnostic auto-depth gaze/wsig layer resolution.
 *   2. Band 0 (Pinned Sinks) & Page 0 (Generic HUD with labeled byte/token spans).
 *   3. Band 1 (VRAM Hot KV Pool seq 2..N, Store-As-Base-KV, RoPE Bokeh Δ ∈ [0..2048],
 *      hard admission control & optional LRU auto-eviction, atomic staging on encode/load,
 *      CKVP0001 portable serialization with content-bound model identity fingerprint,
 *      and strictly off-GPU isolated CKVP encoding).
 *   4. Band 2 (Unbroken warm live stream with enforced band2_ring_cap across begin/append/generate,
 *      arbitrary stop sequences, physical ring eviction, read-only zero-drift gaze attention mass,
 *      query W_sig, and optional EPLH telemetry).
 *   5. Optional swappable MLP-only LoRA slot bay (default OFF, sub-microsecond switch).
 *   6. Native tokenizer/detokenizer and read-only logit/metadata inspection helpers.
 *
 * Embedding notes:
 *   - All exported entry points contain C++ exceptions at the C ABI boundary and return explicit
 *     fovea_kv_status_t error codes (never unwinding into C/Rust/Python callers).
 *   - fovea_kv_open / fovea_kv_encode_ckvp_isolated do NOT alter process rlimits.
 *   - llama_log_set is configured to suppress non-error backend logs during open; embedders
 *     requiring a custom global llama.cpp log hook may reinstall it after fovea_kv_open.
 */

#ifndef FOVEA_KV_H
#define FOVEA_KV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "fovea_kv_backend.h"
#include "fovea_kv_compass.h"

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef FOVEA_KV_BUILD_SHARED
#    define FOVEA_KV_API __declspec(dllexport)
#  else
#    define FOVEA_KV_API __declspec(dllimport)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FOVEA_KV_API __attribute__((visibility("default")))
#  else
#    define FOVEA_KV_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FOVEA_KV_VERSION_STRING   "2.4.0"
#define FOVEA_KV_ABI_VERSION      1u
#define FOVEA_KV_MAX_BOKEH_DELTA  2048
#define FOVEA_KV_SHA256_HEX_LEN   65u

typedef struct fovea_kv_handle fovea_kv_t;

typedef enum fovea_kv_status {
    FOVEA_KV_OK                   = 0,
    FOVEA_KV_ERR_INVALID_ARG      = 1,
    FOVEA_KV_ERR_NOT_INITIALIZED  = 2,
    FOVEA_KV_ERR_NOT_FOUND        = 3,
    FOVEA_KV_ERR_POOL_FULL        = 4,
    FOVEA_KV_ERR_CTX_FULL         = 5,
    FOVEA_KV_ERR_IO               = 6,
    FOVEA_KV_ERR_CORRUPT          = 7,
    FOVEA_KV_ERR_NONFINITE        = 8,
    FOVEA_KV_ERR_LORA_REJECTED    = 9,
    FOVEA_KV_ERR_BUFFER_TOO_SMALL = 10,
    FOVEA_KV_ERR_INTERNAL         = 11,
    FOVEA_KV_ERR_OOM              = 12,
    FOVEA_KV_ERR_RING_FULL        = 13
} fovea_kv_status_t;
/* Extension code keeps exhaustive switches over the original enum valid. */
#define FOVEA_KV_ERR_UNSUPPORTED ((fovea_kv_status_t)14)

typedef enum fovea_kv_page_mode {
    FOVEA_KV_PAGE_INACTIVE = 0,
    FOVEA_KV_PAGE_SHARP    = 1,
    FOVEA_KV_PAGE_BOKEH    = 2
} fovea_kv_page_mode_t;

typedef enum fovea_kv_stop_reason {
    FOVEA_KV_STOP_MAX_TOKENS = 0,
    FOVEA_KV_STOP_EOG        = 1,
    FOVEA_KV_STOP_SEQ        = 2,
    FOVEA_KV_STOP_RING_LIMIT = 3
} fovea_kv_stop_reason_t;

typedef struct fovea_kv_config {
    const char *model_path;       /* Required: path to GGUF model */
    const char *eplh_path;        /* Optional: path to EPLH0001 binary (NULL or "" = off) */
    uint32_t    n_ctx;            /* Fixed unified KV context budget allocated once at open */
    uint32_t    band0_sink_cap;   /* Hard cap for Band 0 sink tokens (0 = unbounded up to n_ctx) */
    uint32_t    band1_pool_cap;   /* Hard cap for total Band 1 pinned hot-pool tokens */
    uint32_t    band1_max_slots;  /* Hard cap for Band 1 slots (default 14 -> seq 2..15) */
    uint32_t    band2_ring_cap;   /* Hard cap for Band 2 stream tokens (0 = unbounded up to n_ctx) */
    uint32_t    n_ubatch;         /* Micro-batch size (default 256) */
    int32_t     ngl;              /* GPU offload layers (default 0 = strictly CPU-only) */
    int32_t     threads;          /* CPU threads (default 8) */
    int32_t     gaze_layer;       /* -1 = global layer nearest round(0.583 * n_layer) */
    int32_t     wsig_layer;       /* -1 = auto round(0.639 * n_layer) -> L23/36L, L18/28L */
    bool        auto_evict_lru;   /* Auto-evict coldest inactive/LRU Band 1 page on pressure */
    bool        enable_taps;      /* Default true: non-flash telemetry. False: stock AUTO Flash Attention. */
} fovea_kv_config_t;

typedef struct fovea_kv_model_info {
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t vocab_size;
    uint32_t resolved_gaze_layer;
    uint32_t resolved_wsig_layer;
    uint32_t model_load_count;
    bool     memory_can_shift;
    int32_t  open_nvidia_fds;
} fovea_kv_model_info_t;

/* Additive v2 query. Bit (i % 64) of word (i / 64) marks global layer i.
 * Byte count covers F16 attention keys and values only. Unsupported models
 * fail during open and never produce a live handle. */
typedef enum fovea_kv_arch_kind {
    FOVEA_KV_PURE_GQA = 0,
    FOVEA_KV_HYBRID_RECURRENT_ROPE = 1,
    FOVEA_KV_HYBRID_RECURRENT_NOPE = 2,
    FOVEA_KV_UNSUPPORTED_SWA = 3,
    FOVEA_KV_UNSUPPORTED_RECURRENT = 4,
    FOVEA_KV_SWA_GLOBAL = 5
} fovea_kv_arch_kind_t;

typedef struct fovea_kv_arch_info {
    fovea_kv_arch_kind_t arch_kind;
    uint32_t n_layer;
    uint32_t n_global_attn_layers;
    bool is_hybrid;
    bool is_nope;
    bool rope_bokeh_supported;
    uint64_t kv_bytes_per_token;
    uint64_t global_attn_mask[64];
} fovea_kv_arch_info_t;

FOVEA_KV_API fovea_kv_status_t fovea_kv_arch_info(fovea_kv_t *h, fovea_kv_arch_info_t *out);

/* Zero for models without sliding attention. Logical positions are capped at this
 * window on interleaved SWA models, including hollow positional gaps. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_swa_info(fovea_kv_t *h, uint32_t *window);

typedef struct fovea_kv_span {
    const char *label;            /* Non-empty generic span identifier */
    uint32_t    start;            /* Inclusive start offset (UTF-8 byte or token index) */
    uint32_t    end;              /* Exclusive end offset (UTF-8 byte or token index) */
    bool        is_token_span;    /* false = UTF-8 byte offsets, true = token indices */
} fovea_kv_span_t;

typedef struct fovea_kv_page_meta {
    uint32_t             n_tokens;
    int32_t              seq_id;
    fovea_kv_page_mode_t mode;
    int32_t              rope_delta;
    int32_t              pos_min;  /* Current mounted pos_min in seq 0, or -1 if unmounted */
    int32_t              pos_max;  /* Current mounted pos_max in seq 0, or -1 if unmounted */
    uint32_t             wsig_dim; /* Dimension of stored FP32 W_sig vector (= n_embd) */
    char                 content_sha256[FOVEA_KV_SHA256_HEX_LEN];
} fovea_kv_page_meta_t;

typedef struct fovea_kv_stats {
    uint32_t kv_active;
    uint32_t logical_pos;
    uint32_t band0_tokens;
    uint32_t band1_mounted_tokens;
    uint32_t band1_pinned_tokens;
    uint32_t band1_pool_cap;
    uint32_t hud_tokens;
    uint32_t band2_tokens;
    uint32_t slots_used;
    uint32_t slots_max;
    uint64_t evictions_total;
    double   last_mount_us;
} fovea_kv_stats_t;

typedef struct fovea_kv_gen_cfg {
    uint32_t            max_tokens;
    float               temperature;  /* <= 1e-6 -> deterministic greedy argmax */
    float               top_p;        /* (0, 1], default 1.0 */
    uint64_t            seed;
    const char * const *stop_seqs;    /* Optional array of stop sequences */
    size_t              n_stop_seqs;
    bool                capture_gaze; /* Capture read-only gaze mass at resolved_gaze_layer */
    bool                capture_wsig; /* Capture query W_sig at resolved_wsig_layer */
    bool                capture_eplh; /* Evaluate optional EPLH0001 head if loaded */
    const char         *force_text;   /* Optional deterministic token-forced text (NULL = sample) */
} fovea_kv_gen_cfg_t;

typedef struct fovea_kv_gaze_entry {
    char    *label;
    double   raw_mass;
    double   norm_mass;
    uint32_t n_tokens;
} fovea_kv_gaze_entry_t;

typedef struct fovea_kv_eplh {
    bool   valid;
    double p_gap;
    double p_lock;
    double p_epi;
    double p_skill;
    double p_none;
    double full_vocab_entropy;
    double top1_prob;
    double top2_margin;
} fovea_kv_eplh_t;

typedef struct fovea_kv_gen_result {
    char                   *text;
    size_t                  text_len;
    int32_t                *token_ids;
    size_t                  n_tokens;
    fovea_kv_stop_reason_t  stop_reason;
    char                   *matched_stop;
    uint32_t                kv_active;
    uint32_t                logical_pos;
    fovea_kv_gaze_entry_t  *hud_gaze;
    size_t                  n_hud_gaze;
    fovea_kv_gaze_entry_t  *page_gaze;
    size_t                  n_page_gaze;
    double                  gaze_mass_sum;
    double                  gaze_max_head_err;
    double                  gaze_pad_mass;
    float                  *query_wsig;
    size_t                  query_wsig_dim;
    fovea_kv_eplh_t         eplh;
    double                  elapsed_ms;
} fovea_kv_gen_result_t;


#define FOVEA_KV_BACKEND_ABI_V1 1u
#define FOVEA_KV_CAP_PAGE_TABLE (UINT64_C(1) << 0)
#define FOVEA_KV_CAP_ROPE_BOKEH (UINT64_C(1) << 1)
#define FOVEA_KV_CAP_NOPE_DIMMER (UINT64_C(1) << 2)
#define FOVEA_KV_CAP_GAZE (UINT64_C(1) << 3)
#define FOVEA_KV_CAP_WSIG_TAP (UINT64_C(1) << 4)
#define FOVEA_KV_CAP_EARLY_ABORT (UINT64_C(1) << 5)
#define FOVEA_KV_CAP_ELASTIC_LOOPS (UINT64_C(1) << 6)
#define FOVEA_KV_CAP_RECURRENT_ISOLATED (UINT64_C(1) << 7)
#define FOVEA_KV_CAP_CKVP_WARM (UINT64_C(1) << 8)

typedef fovea_kv_t fovea_kv_handle_t;

/* One caller per handle. All borrowed buffers expire on callback return.
 * On successful creation destroy(ctx) transfers to the handle. A null
 * destroy borrows ctx until close. Callbacks must never unwind across C.
 * encode returns an owned, initially unmounted page. Prefix tokens provide
 * context and are excluded from the retained page. Page mutations must
 * preserve the previous state on failure. Reset must recover a failed forward. Length queries use NULL/0. */
typedef struct fovea_kv_backend_v1 {
    size_t struct_size;
    uint32_t abi_version;
    uint64_t capabilities;
    const char *name;
    void (*destroy)(void *ctx);
    const char *(*last_error)(void *ctx);
    fovea_kv_status_t (*describe)(void *ctx, fovea_kv_model_info_t *model, fovea_kv_arch_info_t *arch);
    fovea_kv_status_t (*tokenize)(void *ctx, const char *text, bool special, int32_t *ids, size_t cap, size_t *count);
    fovea_kv_status_t (*detokenize)(void *ctx, const int32_t *ids, size_t n, char *text, size_t cap, size_t *length);
    fovea_kv_status_t (*encode)(void *ctx, const int32_t *ids, size_t n, size_t prefix, void **page);
    void (*release_page)(void *ctx, void *page);
    size_t (*page_bytes)(void *ctx, const void *page);
    fovea_kv_status_t (*mount)(void *ctx, void *page, int32_t pos_offset, float beta);
    fovea_kv_status_t (*unmount)(void *ctx, void *page);
    fovea_kv_status_t (*clear)(void *ctx);
    fovea_kv_status_t (*reset)(void *ctx);
    fovea_kv_status_t (*forward)(void *ctx, const int32_t *ids, size_t n, uint32_t k,
                                 float *logits, size_t vocab_size, int32_t tap_layer,
                                 float *last_hidden, size_t hidden_width);
    /* Return token -1 with OK to stop at end-of-generation. */
    fovea_kv_status_t (*sample)(void *ctx, const float *logits, size_t vocab_size, int32_t *token);
    fovea_kv_status_t (*gaze)(void *ctx, const void *page, uint32_t layer, float *mass);
    /* Isolated readout, preserving live stream and mounts. */
    fovea_kv_status_t (*wsig)(void *ctx, const int32_t *ids, size_t n, uint32_t layer,
                              bool early_abort, uint32_t k, float *out, size_t width);
    /* Serialize the supplied immutable page without changing mounts, logits or stream state. */
    fovea_kv_status_t (*save_ckvp)(void *ctx, const void *page, const char *path);
    fovea_kv_status_t (*load_ckvp)(void *ctx, const char *path, void **page, fovea_kv_page_meta_t *meta);
    /* Additive v2.4.0 tail callbacks (guarded by struct_size so v2.3.x tables stay valid). */
    int32_t (*set_clock_policy)(void *ctx, const fovea_kv_clock_policy_t *policy);
    int32_t (*read_loop_gaze)(void *ctx, int32_t loop_idx, fovea_kv_loop_gaze_t *out);
} fovea_kv_backend_v1_t;

#define FOVEA_KV_BACKEND_V1_V23_SIZE offsetof(fovea_kv_backend_v1_t, set_clock_policy)
#define FOVEA_KV_BACKEND_V1_HAS_FIELD(v, field) \
    ((v)->struct_size >= offsetof(fovea_kv_backend_v1_t, field) + sizeof((v)->field))

FOVEA_KV_API fovea_kv_status_t fovea_kv_create_with_backend(const fovea_kv_backend_v1_t *vtable,
    void *ctx, const fovea_kv_config_t *cfg, fovea_kv_t **out);
/* Apply profile layers on a fresh callback handle. A negative one retains its default. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_set_backend_layers(fovea_kv_t *h, int32_t gaze, int32_t wsig);
/* Select the prompt and signature depth before creating pages or starting a stream.
 * Configure the adapter page encoder with the same depth. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_set_backend_loops(fovea_kv_t *h, uint32_t k);
FOVEA_KV_API const char *fovea_kv_backend_name(const fovea_kv_t *h);
FOVEA_KV_API uint64_t fovea_kv_backend_caps(const fovea_kv_t *h);
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_set_beta(fovea_kv_t *h, const char *page_id, float beta);
FOVEA_KV_API fovea_kv_status_t fovea_kv_page_gaze(fovea_kv_t *h, const char *page_id, uint32_t layer, float *mass);
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_page_bytes(fovea_kv_t *h, const char *id, size_t *out);
FOVEA_KV_API fovea_kv_status_t fovea_kv_forward_tokens(fovea_kv_t *h, const int32_t *ids, size_t n, uint32_t k);
/* Isolated first greedy continuation residual at the configured signature layer.
 * Includes Band 0, excludes mounted pages, and preserves active stream state. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_query_wsig(fovea_kv_t *h, const int32_t *ids,
                                                    size_t n, float *out, size_t width);
FOVEA_KV_API fovea_kv_status_t fovea_kv_read_wsig(fovea_kv_t *h, const int32_t *ids, size_t n,
    uint32_t layer, bool early_abort, uint32_t k, float *out, size_t width);

/* Additive v2.4.0: looped-model clock control, loop-gaze wave telemetry,
 * per-pack TOML calibration, and optional Fovea Compass attachment. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_set_clock_policy(fovea_kv_t *h,
                                                         const fovea_kv_clock_policy_t *policy);
FOVEA_KV_API fovea_kv_status_t fovea_kv_read_loop_gaze(fovea_kv_t *h,
                                                       int32_t loop_idx,
                                                       fovea_kv_loop_gaze_t *out);
FOVEA_KV_API fovea_kv_status_t fovea_kv_load_pack_cal_toml(const char *path,
                                                           fovea_kv_pack_cal_t *out);
FOVEA_KV_API fovea_kv_status_t fovea_kv_save_pack_cal_toml(const char *path,
                                                           const fovea_kv_pack_cal_t *cal);
FOVEA_KV_API fovea_kv_status_t fovea_kv_attach_compass(fovea_kv_t *h,
                                                       fovea_kv_compass_t *compass,
                                                       int32_t tap_layer,
                                                       int32_t pool_mode,
                                                       int32_t sync_mode);
FOVEA_KV_API fovea_kv_status_t fovea_kv_detach_compass(fovea_kv_t *h);
FOVEA_KV_API fovea_kv_status_t fovea_kv_last_compass_hit(fovea_kv_t *h,
                                                         fovea_kv_compass_hit_t *out_hit);

/* 1. Lifecycle & Metadata */
FOVEA_KV_API uint32_t          fovea_kv_abi_version(void);
FOVEA_KV_API const char       *fovea_kv_status_str(fovea_kv_status_t st);
FOVEA_KV_API void              fovea_kv_config_default(fovea_kv_config_t *out);
FOVEA_KV_API void              fovea_kv_gen_cfg_default(fovea_kv_gen_cfg_t *out);
FOVEA_KV_API fovea_kv_status_t fovea_kv_open(const fovea_kv_config_t *cfg,
                                             fovea_kv_t **out,
                                             char *err_buf,
                                             size_t err_cap);
FOVEA_KV_API void              fovea_kv_close(fovea_kv_t *h);
FOVEA_KV_API const char       *fovea_kv_last_error(fovea_kv_t *h);
FOVEA_KV_API fovea_kv_status_t fovea_kv_model_info(fovea_kv_t *h, fovea_kv_model_info_t *out);

/* CPU-only calibration. On gate failure, returns an error and a diagnostic JSON
 * object if space permits. Supply FOVEA_KV_PROFILE_CAP bytes for the report. */
#define FOVEA_KV_PROFILE_CAP 1048576u
FOVEA_KV_API fovea_kv_status_t fovea_kv_calibrate(const char *model_path, int32_t threads,
                                                  char *report, size_t capacity);
/* Updates only gaze_layer and wsig_layer. Delta is a per-page setting in ABI v1.
 * strict_hash reads cfg->model_path in full. Outputs are unchanged on failure. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_load_profile(const char *path, bool strict_hash,
                                                    fovea_kv_config_t *cfg, int32_t *bokeh_delta);

/* 2. Band 0 (Pinned Sinks) & Page 0 (Generic HUD w/ Labeled Spans) */
FOVEA_KV_API fovea_kv_status_t fovea_kv_set_sinks_text(fovea_kv_t *h,
                                                       const char *utf8_text,
                                                       uint32_t *out_n_tokens);
FOVEA_KV_API fovea_kv_status_t fovea_kv_set_hud(fovea_kv_t *h,
                                                const char *utf8_text,
                                                const fovea_kv_span_t *spans,
                                                size_t n_spans,
                                                uint32_t *out_n_tokens);

/* 3. Band 1 (Hot KV Pool, Store-As-Base-KV, RoPE Bokeh, CKVP0001, Admission Control) */
/* Pool encode + save binds the resolved kernel. Untapped AUTO keeps fused
 * attention when available, otherwise uses the legacy DISABLED layout.
 * A kernel mismatch on load leaves the existing pool and stream intact. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_encode_page(fovea_kv_t *h,
                                                         const char *page_id,
                                                         const char *utf8_text,
                                                         fovea_kv_page_meta_t *out_meta);
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_get_wsig(fovea_kv_t *h,
                                                      const char *page_id,
                                                      float *out_vec,
                                                      size_t cap,
                                                      size_t *out_dim);
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_get_page_meta(fovea_kv_t *h,
                                                           const char *page_id,
                                                           fovea_kv_page_meta_t *out_meta);
/* NoPE models require SHARP or INACTIVE with delta zero. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_set_state(fovea_kv_t *h,
                                                       const char *page_id,
                                                       fovea_kv_page_mode_t mode,
                                                       int32_t rope_delta);
/* Hybrid pool snapshots use CKVP0002 and require the same base-model sink
 * prefix. Authenticate files from other writers before loading. Isolated
 * encode requires a full-attention model. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_save_ckvp(fovea_kv_t *h,
                                                       const char *page_id,
                                                       const char *path);
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_load_ckvp(fovea_kv_t *h,
                                                       const char *page_id,
                                                       const char *path,
                                                       fovea_kv_page_meta_t *out_meta);
/* Produces a non-flash CKVP0001 with W_sig for tapped and non-flash fallback
 * handles. For a fused handle, cold-encode with fovea_kv_pool_encode_page. */
FOVEA_KV_API fovea_kv_status_t fovea_kv_encode_ckvp_isolated(const char *model_path,
                                                             const char *utf8_text,
                                                             const char *out_path,
                                                             int32_t wsig_layer,
                                                             int32_t threads,
                                                             fovea_kv_page_meta_t *out_meta,
                                                             char *err_buf,
                                                             size_t err_cap);
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_evict(fovea_kv_t *h, const char *page_id);
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_clear(fovea_kv_t *h);
FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_stats(fovea_kv_t *h, fovea_kv_stats_t *out);

/* 4. Band 2 (Unbroken Warm Live Stream, Stop Sequences, Ring Cap & Ring Eviction) */
FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_begin(fovea_kv_t *h,
                                                     const char *prompt_utf8,
                                                     uint32_t *out_kv_active);
FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_append(fovea_kv_t *h,
                                                      const char *utf8_text,
                                                      uint32_t *out_n_tokens,
                                                      uint32_t *out_kv_active);
FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_generate(fovea_kv_t *h,
                                                        const fovea_kv_gen_cfg_t *cfg,
                                                        fovea_kv_gen_result_t *out);
FOVEA_KV_API void              fovea_kv_gen_result_free(fovea_kv_gen_result_t *res);
FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_evict_ring(fovea_kv_t *h,
                                                          uint32_t drop_n_tokens,
                                                          uint32_t *out_dropped,
                                                          uint32_t *out_kv_active);
FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_reset(fovea_kv_t *h);

/* 5. Optional Swappable LoRA Slot Bay (Default OFF) */
FOVEA_KV_API fovea_kv_status_t fovea_kv_lora_register(fovea_kv_t *h,
                                                      int32_t slot_id,
                                                      const char *gguf_path,
                                                      uint32_t min_layer);
FOVEA_KV_API fovea_kv_status_t fovea_kv_lora_set_active(fovea_kv_t *h,
                                                        int32_t slot_id,
                                                        float scale);

/* 6. Tokenizer & Read-Only Logits Helpers */
FOVEA_KV_API fovea_kv_status_t fovea_kv_tokenize(fovea_kv_t *h,
                                                 const char *utf8_text,
                                                 bool add_special,
                                                 int32_t *out_ids,
                                                 size_t cap,
                                                 size_t *out_n);
FOVEA_KV_API fovea_kv_status_t fovea_kv_detokenize(fovea_kv_t *h,
                                                   const int32_t *ids,
                                                   size_t n,
                                                   char *out_utf8,
                                                   size_t cap,
                                                   size_t *out_len);
FOVEA_KV_API fovea_kv_status_t fovea_kv_get_logits(fovea_kv_t *h,
                                                   float *out_logits,
                                                   size_t cap,
                                                   size_t *out_n);

#ifdef __cplusplus
}
#endif

#endif /* FOVEA_KV_H */
