/* SPDX-License-Identifier: MIT */
/* Private internal interface shared across fovea_compass_cpu.cpp, fovea_compass.cu,
 * and fovea_kv_core.cpp. Never installed or exported. */
#ifndef FOVEA_COMPASS_INTERNAL_H
#define FOVEA_COMPASS_INTERNAL_H

#include "fovea_kv_compass.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dtype tags matching GGML_TYPE_F32 (0) / GGML_TYPE_F16 (1); any other value is rejected. */
enum {
    FOVEA_COMPASS_DTYPE_F32 = 0,
    FOVEA_COMPASS_DTYPE_F16 = 1
};

/* Pure tensor-view validation shared by fovea_eval_cb and CPU unit tests (Astra Fix #2).
 * Returns FOVEA_KV_COMPASS_OK if valid, or negative FOVEA_KV_COMPASS_ERR_* code. */
static inline int32_t fovea_compass_validate_tensor_view(
    int32_t expected_hidden_dim,
    int64_t ne0,
    int64_t ne1,
    int32_t dtype_tag,
    size_t  nb0,
    size_t  nb1,
    int32_t on_host,
    int32_t expect_device) {
    if (expected_hidden_dim <= 0 || ne0 != (int64_t)expected_hidden_dim || ne1 <= 0) {
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (dtype_tag != FOVEA_COMPASS_DTYPE_F32 && dtype_tag != FOVEA_COMPASS_DTYPE_F16) {
        return FOVEA_KV_COMPASS_ERR_UNSUPPORTED;
    }
    const size_t elem_b = (dtype_tag == FOVEA_COMPASS_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    const size_t min_row_b = (size_t)ne0 * elem_b;
    if (nb0 != elem_b || nb1 < min_row_b) {
        return FOVEA_KV_COMPASS_ERR_UNSUPPORTED;
    }
    if (expect_device && on_host) {
        return FOVEA_KV_COMPASS_ERR_UNSUPPORTED;
    }
    return FOVEA_KV_COMPASS_OK;
}

/* Internal context struct shared by CPU host path and optional CUDA backend. */
struct fovea_compass_cuda_state;

struct fovea_kv_compass_s {
    int32_t  hidden_dim    = 0;
    int32_t  proj_dim      = 0;
    int32_t  max_landmarks = 0;
    int32_t  top_k         = 0;
    int32_t  n_active      = 0;
    int32_t  wpk_loaded    = 0;
    int32_t  kernel_mode   = 0;
    uint64_t seq           = 0;

    float    ema_alpha     = 1.0f;
    float    lambda_hub    = 0.0f;
    int32_t  h_ema_init    = 0;
    int32_t  ema_on_device = 0;

    /* Authoritative host mirrors (always populated; zero CUDA calls on host eval). */
    uint16_t *h_wpk       = nullptr;
    float    *h_bias      = nullptr;
    uint16_t *h_landmarks = nullptr;
    uint32_t *h_ids       = nullptr;
    uint8_t  *h_kinds     = nullptr;
    float    *h_hub_bias  = nullptr;
    float    *h_ema_z     = nullptr;
    float    *h_z_norm    = nullptr;
    float    *h_pool_buf  = nullptr;
    float    *h_z_raw_buf = nullptr;
    float    *h_ez_buf    = nullptr;
    int32_t   cuda_dirty_wpk  = 1;
    int32_t   cuda_dirty_lm   = 1;
    int32_t   cuda_dirty_hub  = 1;
    int32_t   cuda_dirty_ema  = 1;
    fovea_kv_compass_hit_t last_hit{};

    /* Lazily allocated ONLY on first CUDA device call (never touched in CPU mode). */
    struct fovea_compass_cuda_state *cuda = nullptr;
};

/* Helpers exported internally from fovea_compass_cpu.cpp for fovea_compass.cu. */
void  fovea_compass_internal_set_err(const char *msg);
float fovea_compass_internal_f16_to_f32(uint16_t h);
int32_t fovea_compass_internal_hidden_dim(const fovea_kv_compass_t *ctx);

#ifdef FOVEA_KV_WITH_CUDA
void    fovea_compass_cuda_destroy(fovea_kv_compass_t *ctx);
size_t  fovea_compass_cuda_vram_bytes(const fovea_kv_compass_t *ctx);
int32_t fovea_compass_cuda_wait(fovea_kv_compass_t *ctx, fovea_kv_compass_hit_t *h_out_pinned);
int32_t fovea_compass_cuda_reset_ema(fovea_kv_compass_t *ctx, void *cuda_stream_opt);
int32_t fovea_compass_cuda_sync_slot(fovea_kv_compass_t *ctx, int32_t slot);
int32_t fovea_compass_cuda_sync_scalars(fovea_kv_compass_t *ctx);
int32_t fovea_compass_cuda_eval_device_ptr(
    fovea_kv_compass_t     *ctx,
    const void             *d_hidden,
    int32_t                 is_f16,
    int32_t                 n_rows,
    size_t                  row_stride_bytes,
    int32_t                 pool_mode,
    void                   *cuda_stream,
    int32_t                 sync_mode,
    fovea_kv_compass_hit_t *h_out_pinned);
int32_t fovea_compass_cuda_pull_z(fovea_kv_compass_t *ctx, float *h_z_out);
int32_t fovea_compass_cuda_pull_ema(fovea_kv_compass_t *ctx);
int32_t fovea_compass_cuda_alloc_pinned_hit(fovea_kv_compass_hit_t **out_ptr);
void    fovea_compass_cuda_free_pinned_hit(fovea_kv_compass_hit_t *ptr);
#endif

#ifdef __cplusplus
}
#endif

#endif /* FOVEA_COMPASS_INTERNAL_H */
