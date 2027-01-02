/* SPDX-License-Identifier: MIT */
/* fovea_kv_compass.h — Self-contained C11 ABI for the Fovea W_PK Compass (v2.4.0).
 *
 * Provides a centered 256-D (configurable even proj_dim <= 512) W_PK concept field
 * evaluated either:
 *   - In-place on a CUDA device pointer inside ggml cb_eval (zero full-vector D2H,
 *     120-byte pinned hit packet, race-free last-retiring-CTA FP32 EMA writeback,
 *     cross-stream cudaStreamWaitEvent + post-launch stream_dirty tracking), OR
 *   - Purely on CPU host buffers (runs strictly on CPU with zero CUDA calls on
 *     fresh/CPU-only contexts; synchronizes and pulls device EMA state if called
 *     on a context previously evaluated on GPU).
 *
 * Pure C11: zero CUDA headers required, zero <assert.h> or abort().
 *
 * Safety invariants:
 *   - CSLS hubness-centering bias (-lambda_hub * hub_bias[i]) is applied STRICTLY
 *     when slot kind == FOVEA_KV_LM_TOPIC across both GPU and CPU scan paths.
 *   - Updating a slot clears hub_bias[slot] = 0.0f whenever the slot is newly
 *     activated, its kind changes, or its kind is non-TOPIC.
 *   - Upload zeroes unused tail [count..max_landmarks) and masks FOVEA_KV_LM_EMPTY
 *     and FOVEA_KV_COMPASS_INVALID_ID from ranking on both CPU and GPU.
 *   - Dimensions: hidden_dim even in [2, 8192] (requires at most 32,800 B dynamic
 *     shared memory — (8192 + 8) * 4 B — and <= 37,808 B total with fused static
 *     storage, inside the universal 48 KiB block limit with zero opt-in), proj_dim
 *     even in [2, 512], max_landmarks in [1, 65536], top_k == 8.
 *   - Thread safety: single-owner context (serialize concurrent calls externally).
 */
#ifndef FOVEA_KV_COMPASS_H
#define FOVEA_KV_COMPASS_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef FOVEA_KV_BUILD_SHARED
#    define FOVEA_KV_COMPASS_API __declspec(dllexport)
#  else
#    define FOVEA_KV_COMPASS_API __declspec(dllimport)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FOVEA_KV_COMPASS_API __attribute__((visibility("default")))
#  else
#    define FOVEA_KV_COMPASS_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FOVEA_KV_COMPASS_ABI_VERSION  0x00020400u /* v2.4.0 */
#define FOVEA_KV_COMPASS_TOP_K        8u
#define FOVEA_KV_COMPASS_INVALID_ID   0xFFFFFFFFu

/* Status / error codes */
enum {
    FOVEA_KV_COMPASS_OK              =  0,
    FOVEA_KV_COMPASS_ERR_ARG         = -1,
    FOVEA_KV_COMPASS_ERR_OOM         = -2,
    FOVEA_KV_COMPASS_ERR_CUDA        = -3,
    FOVEA_KV_COMPASS_ERR_STATE       = -4,
    FOVEA_KV_COMPASS_ERR_UNSUPPORTED = -5
};

/* Landmark semantic kinds stored in the shared concept field */
enum {
    FOVEA_KV_LM_EMPTY      = 0u,
    FOVEA_KV_LM_ACTION     = 1u,
    FOVEA_KV_LM_MOUNTED    = 2u,
    FOVEA_KV_LM_TOPIC      = 3u,
    FOVEA_KV_LM_DISTRACTOR = 4u
};

/* Synchronization modes for device evaluation and attachment */
enum {
    FOVEA_KV_COMPASS_ASYNC_NONBLOCKING = 0,
    FOVEA_KV_COMPASS_SYNC_IMMEDIATE    = 1
};

/* Pooling modes over rows of a tensor [hidden_dim, n_rows] */
enum {
    FOVEA_KV_COMPASS_POOL_LAST_ROW = 0,
    FOVEA_KV_COMPASS_POOL_MEAN_ALL = 1
};

/* CUDA kernel selection modes */
enum {
    FOVEA_KV_COMPASS_KERNEL_AUTO         = 0,
    FOVEA_KV_COMPASS_KERNEL_TWO_KERNEL   = 1,
    FOVEA_KV_COMPASS_KERNEL_FUSED_SINGLE = 2
};

/* Exactly 120 bytes (fits inside one 128-byte cache line / PCIe readback packet). */
typedef struct fovea_kv_compass_hit_s {
    uint64_t seq;
    uint32_t top_ids[FOVEA_KV_COMPASS_TOP_K];
    float    top_scores[FOVEA_KV_COMPASS_TOP_K];
    uint8_t  top_kinds[FOVEA_KV_COMPASS_TOP_K];
    uint32_t action_id;
    float    action_score;
    uint32_t mounted_id;
    float    mounted_score;
    uint32_t topic_id;
    float    topic_score;
    float    topic_second_score;
    uint32_t n_active;
    uint32_t status;
    uint32_t reserved;
} fovea_kv_compass_hit_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(fovea_kv_compass_hit_t) == 120u, "fovea_kv_compass_hit_t must be 120 B");
_Static_assert(sizeof(fovea_kv_compass_hit_t) <= 128u, "fovea_kv_compass_hit_t must fit in 128 B");
#elif defined(__cplusplus)
static_assert(sizeof(fovea_kv_compass_hit_t) == 120u, "fovea_kv_compass_hit_t must be 120 B");
static_assert(sizeof(fovea_kv_compass_hit_t) <= 128u, "fovea_kv_compass_hit_t must fit in 128 B");
#endif

typedef struct fovea_kv_compass_bench_s {
    float    p50_us;
    float    p95_us;
    float    mean_us;
    float    min_us;
    float    max_us;
    uint32_t iters;
    uint32_t active_landmarks;
} fovea_kv_compass_bench_t;

typedef struct fovea_kv_compass_s fovea_kv_compass_t;

/* Lifecycle (zero CUDA runtime calls during create; host-only until device eval). */
FOVEA_KV_COMPASS_API fovea_kv_compass_t *fovea_kv_compass_create(
    int32_t hidden_dim,
    int32_t proj_dim,
    int32_t max_landmarks,
    int32_t top_k);

FOVEA_KV_COMPASS_API void fovea_kv_compass_destroy(fovea_kv_compass_t *ctx);

/* Load row-major [proj_dim x hidden_dim] FP16 W_PK matrix and optional [proj_dim]
 * FP32 centering bias -(W_pk @ mu). Passing bias_f32_opt == NULL clears bias to zero.
 * Rejects non-finite weights or bias entries without modifying prior state. */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_load_wpk_f16(
    fovea_kv_compass_t *ctx,
    const uint16_t     *W_pk_f16_rowmajor,
    const float        *bias_f32_opt);

/* Upload active landmark field: [count x proj_dim] unit-norm FP16 vectors + IDs + kinds.
 * Zeroes unused tail [count..max_landmarks) and clears hub_bias to zero across all slots. */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_upload_landmarks_f16(
    fovea_kv_compass_t *ctx,
    int32_t             count,
    const uint16_t     *L_unit_f16,
    const uint32_t     *ids,
    const uint8_t      *kinds);

/* Update a single contiguous landmark slot (0 <= slot <= n_active < max_landmarks).
 * Automatically clears hub_bias[slot] = 0.0f on new slot, kind change, or non-TOPIC kind. */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_update_slot_f16(
    fovea_kv_compass_t *ctx,
    int32_t             slot,
    uint32_t            id,
    uint8_t             kind,
    const uint16_t     *vec_unit_f16);

/* Temporal FP32 EMA filter over normalized projections z_t[proj_dim].
 * - alpha == 1.0f disables EMA (raw mode).
 * - 0.0f < alpha < 1.0f updates ema_z = ema_init ? (1-alpha)*ema_z + alpha*z_t : z_t
 *   and scans with z_scan = unit(ema_z). Rejects NaN, Inf, alpha <= 0, alpha > 1. */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_set_ema(
    fovea_kv_compass_t *ctx,
    float               alpha);

/* Reset EMA state on host (and device if CUDA context has been initialized, ordered
 * after prior work on cuda_stream_opt; NULL uses the context-owned stream). */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_reset_ema(
    fovea_kv_compass_t *ctx,
    void               *cuda_stream_opt);

/* Upload neutral-prose CSLS hubness-centering bias hub_bias[count] and lambda_hub.
 * Defensively zeroes unused tail and every non-TOPIC slot. Scan paths additionally
 * enforce (kind == FOVEA_KV_LM_TOPIC). Rejects non-finite lambda_hub or entries. */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_upload_hub_bias_f32(
    fovea_kv_compass_t *ctx,
    int32_t             count,
    const float        *hub_bias,
    float               lambda_hub);

/* Update scalar lambda_hub multiplier without re-uploading hub_bias. */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_set_hub_lambda(
    fovea_kv_compass_t *ctx,
    float               lambda_hub);

/* In-place CUDA device pointer evaluation (returns ERR_UNSUPPORTED on CPU-only builds). */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_eval_device_ptr(
    fovea_kv_compass_t     *ctx,
    const void             *d_hidden,
    int32_t                 is_f16,
    int32_t                 n_rows,
    int32_t                 pool_mode,
    void                   *cuda_stream,
    int32_t                 sync_mode,
    fovea_kv_compass_hit_t *h_out_pinned);

/* Extended device pointer evaluation supporting aligned row strides
 * (>= hidden_dim * elem_size, multiple of elem_size). */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_eval_device_ptr_strided(
    fovea_kv_compass_t     *ctx,
    const void             *d_hidden,
    int32_t                 is_f16,
    int32_t                 n_rows,
    size_t                  row_stride_bytes,
    int32_t                 pool_mode,
    void                   *cuda_stream,
    int32_t                 sync_mode,
    fovea_kv_compass_hit_t *h_out_pinned);

/* Synchronize pending async evaluation (or dirty stream) and optionally copy hit. */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_wait(
    fovea_kv_compass_t     *ctx,
    fovea_kv_compass_hit_t *h_out_pinned);

/* Pure-CPU host evaluation. Runs with zero CUDA calls on fresh/CPU-only contexts;
 * synchronizes and pulls device EMA state if called after a prior GPU evaluation. */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_eval_host(
    fovea_kv_compass_t     *ctx,
    const float            *h_hidden_f32,
    int32_t                 n_rows,
    int32_t                 pool_mode,
    fovea_kv_compass_hit_t *out_hit);

/* Extended pure-CPU host evaluation supporting FP16/FP32 and aligned row strides
 * (>= hidden_dim * elem_size, multiple of elem_size). */
FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_eval_host_strided(
    fovea_kv_compass_t     *ctx,
    const void             *h_hidden,
    int32_t                 is_f16,
    int32_t                 n_rows,
    size_t                  row_stride_bytes,
    int32_t                 pool_mode,
    fovea_kv_compass_hit_t *out_hit);

/* Diagnostics & pinned-hit helpers */
FOVEA_KV_COMPASS_API int32_t     fovea_kv_compass_alloc_pinned_hit(fovea_kv_compass_hit_t **out_ptr);
FOVEA_KV_COMPASS_API void        fovea_kv_compass_free_pinned_hit(fovea_kv_compass_hit_t *ptr);
FOVEA_KV_COMPASS_API int32_t     fovea_kv_compass_set_kernel_mode(fovea_kv_compass_t *ctx, int32_t mode);
FOVEA_KV_COMPASS_API int32_t     fovea_kv_compass_copy_last_z_f32(fovea_kv_compass_t *ctx, float *h_z_out);
FOVEA_KV_COMPASS_API size_t      fovea_kv_compass_vram_bytes(const fovea_kv_compass_t *ctx);
FOVEA_KV_COMPASS_API uint32_t    fovea_kv_compass_abi_version(void);
FOVEA_KV_COMPASS_API int32_t     fovea_kv_compass_cuda_compiled(void);
FOVEA_KV_COMPASS_API const char *fovea_kv_compass_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* FOVEA_KV_COMPASS_H */
