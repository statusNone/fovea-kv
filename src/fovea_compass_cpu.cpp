/* SPDX-License-Identifier: MIT
 * Pure-CPU reference implementation and authoritative host-mirror lifecycle for
 * the Fovea W_PK Compass (v2.4.0). Always compiled (even on CPU-only builds) and
 * makes ZERO CUDA runtime calls unless a device evaluation has actually run.
 *
 * Strictly zero <assert.h>, abort(), or fork().
 */
#include "fovea_compass_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>

namespace {

constexpr int32_t kMaxHiddenDim = 8192; /* 32,800 B max dynamic smem ((8192 + 8) * 4), fits default 48 KiB limit */
constexpr int32_t kMaxProjDim   = 512;
constexpr int32_t kMaxLandmarks = 65536;
constexpr int32_t kTopK         = static_cast<int32_t>(FOVEA_KV_COMPASS_TOP_K);

thread_local std::string g_compass_err;

void set_err(const char *msg) {
    g_compass_err = msg ? msg : "unknown compass error";
}

inline bool is_f16_finite(uint16_t h) noexcept {
    return (h & 0x7C00u) != 0x7C00u;
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

struct CpuPartialTop {
    float    top_scores[FOVEA_KV_COMPASS_TOP_K];
    uint32_t top_ids[FOVEA_KV_COMPASS_TOP_K];
    uint8_t  top_kinds[FOVEA_KV_COMPASS_TOP_K];
    float    action_score;
    uint32_t action_id;
    float    mounted_score;
    uint32_t mounted_id;
    float    topic_score;
    float    topic_second_score;
    uint32_t topic_id;
};

inline bool better_score(float sa, uint32_t ida, float sb, uint32_t idb) noexcept {
    if (sa > sb) return true;
    if (sa < sb) return false;
    return ida < idb;
}

void init_partial(CpuPartialTop &p) noexcept {
    for (int i = 0; i < kTopK; ++i) {
        p.top_scores[i] = -3.402823466e+38f;
        p.top_ids[i]    = FOVEA_KV_COMPASS_INVALID_ID;
        p.top_kinds[i]  = FOVEA_KV_LM_EMPTY;
    }
    p.action_score       = -3.402823466e+38f;
    p.action_id          = FOVEA_KV_COMPASS_INVALID_ID;
    p.mounted_score      = -3.402823466e+38f;
    p.mounted_id         = FOVEA_KV_COMPASS_INVALID_ID;
    p.topic_score        = -3.402823466e+38f;
    p.topic_second_score = -3.402823466e+38f;
    p.topic_id           = FOVEA_KV_COMPASS_INVALID_ID;
}

void insert_topk(CpuPartialTop &p, float score, uint32_t id, uint8_t kind) noexcept {
    if (id == FOVEA_KV_COMPASS_INVALID_ID || kind == FOVEA_KV_LM_EMPTY) return;
    if (better_score(score, id, p.top_scores[kTopK - 1], p.top_ids[kTopK - 1])) {
        int pos = kTopK - 1;
        while (pos > 0 && better_score(score, id, p.top_scores[pos - 1], p.top_ids[pos - 1])) {
            p.top_scores[pos] = p.top_scores[pos - 1];
            p.top_ids[pos]    = p.top_ids[pos - 1];
            p.top_kinds[pos]  = p.top_kinds[pos - 1];
            --pos;
        }
        p.top_scores[pos] = score;
        p.top_ids[pos]    = id;
        p.top_kinds[pos]  = kind;
    }
    if (kind == FOVEA_KV_LM_ACTION) {
        if (better_score(score, id, p.action_score, p.action_id)) {
            p.action_score = score;
            p.action_id    = id;
        }
    } else if (kind == FOVEA_KV_LM_MOUNTED) {
        if (better_score(score, id, p.mounted_score, p.mounted_id)) {
            p.mounted_score = score;
            p.mounted_id    = id;
        }
    } else if (kind == FOVEA_KV_LM_TOPIC) {
        if (better_score(score, id, p.topic_score, p.topic_id)) {
            p.topic_second_score = p.topic_score;
            p.topic_score        = score;
            p.topic_id           = id;
        } else if (score > p.topic_second_score) {
            p.topic_second_score = score;
        }
    }
}

void write_hit(fovea_kv_compass_hit_t *out, const CpuPartialTop &p, uint64_t seq, uint32_t n_active) noexcept {
    out->seq = seq;
    for (int i = 0; i < kTopK; ++i) {
        out->top_ids[i]    = p.top_ids[i];
        out->top_scores[i] = (p.top_ids[i] == FOVEA_KV_COMPASS_INVALID_ID) ? 0.0f : p.top_scores[i];
        out->top_kinds[i]  = p.top_kinds[i];
    }
    out->action_id          = p.action_id;
    out->action_score       = (p.action_id  == FOVEA_KV_COMPASS_INVALID_ID) ? 0.0f : p.action_score;
    out->mounted_id         = p.mounted_id;
    out->mounted_score      = (p.mounted_id == FOVEA_KV_COMPASS_INVALID_ID) ? 0.0f : p.mounted_score;
    out->topic_id           = p.topic_id;
    out->topic_score        = (p.topic_id   == FOVEA_KV_COMPASS_INVALID_ID) ? 0.0f : p.topic_score;
    out->topic_second_score = (p.topic_second_score < -1.0e30f) ? 0.0f : p.topic_second_score;
    out->n_active           = n_active;
    out->status             = static_cast<uint32_t>(FOVEA_KV_COMPASS_OK);
    out->reserved           = 0u;
}

template <typename T>
T *alloc_zeroed(size_t count) noexcept {
    if (count == 0u) return nullptr;
    T *p = new (std::nothrow) T[count]();
    return p;
}

int32_t wait_if_cuda(fovea_kv_compass_t *ctx) {
#ifdef FOVEA_KV_WITH_CUDA
    if (ctx && ctx->cuda) {
        return fovea_compass_cuda_wait(ctx, nullptr);
    }
#else
    (void)ctx;
#endif
    return FOVEA_KV_COMPASS_OK;
}

} /* namespace */

extern "C" {

void fovea_compass_internal_set_err(const char *msg) {
    set_err(msg);
}

float fovea_compass_internal_f16_to_f32(uint16_t h) {
    return f16_to_f32(h);
}

int32_t fovea_compass_internal_hidden_dim(const fovea_kv_compass_t *ctx) {
    return ctx ? ctx->hidden_dim : 0;
}

FOVEA_KV_COMPASS_API uint32_t fovea_kv_compass_abi_version(void) {
    return FOVEA_KV_COMPASS_ABI_VERSION;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_cuda_compiled(void) {
#ifdef FOVEA_KV_WITH_CUDA
    return 1;
#else
    return 0;
#endif
}

FOVEA_KV_COMPASS_API const char *fovea_kv_compass_last_error(void) {
    return g_compass_err.c_str();
}

FOVEA_KV_COMPASS_API size_t fovea_kv_compass_vram_bytes(const fovea_kv_compass_t *ctx) {
    if (!ctx) return 0u;
#ifdef FOVEA_KV_WITH_CUDA
    return fovea_compass_cuda_vram_bytes(ctx);
#else
    return 0u;
#endif
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_set_kernel_mode(fovea_kv_compass_t *ctx, int32_t mode) {
    if (!ctx || mode < 0 || mode > 2) {
        set_err("invalid kernel_mode (expected 0, 1, or 2)");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    ctx->kernel_mode = mode;
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API fovea_kv_compass_t *fovea_kv_compass_create(
    int32_t hidden_dim, int32_t proj_dim, int32_t max_landmarks, int32_t top_k) {
    if (hidden_dim <= 0 || hidden_dim > kMaxHiddenDim || (hidden_dim & 1) != 0 ||
        proj_dim <= 0 || proj_dim > kMaxProjDim || (proj_dim & 1) != 0 ||
        max_landmarks <= 0 || max_landmarks > kMaxLandmarks ||
        top_k != kTopK) {
        set_err("invalid compass dimensions (hidden_dim even 2..8192, proj_dim even 2..512, max_landmarks 1..65536, top_k == 8)");
        return nullptr;
    }
    fovea_kv_compass_t *c = new (std::nothrow) fovea_kv_compass_t();
    if (!c) {
        set_err("compass host OOM");
        return nullptr;
    }
    c->hidden_dim    = hidden_dim;
    c->proj_dim      = proj_dim;
    c->max_landmarks = max_landmarks;
    c->top_k         = top_k;
    c->ema_alpha     = 1.0f;
    c->lambda_hub    = 0.0f;

    const size_t wpk_n = static_cast<size_t>(proj_dim) * static_cast<size_t>(hidden_dim);
    const size_t lm_n  = static_cast<size_t>(max_landmarks) * static_cast<size_t>(proj_dim);
    const size_t pd_n  = static_cast<size_t>(proj_dim);
    const size_t ml_n  = static_cast<size_t>(max_landmarks);
    const size_t hd_n  = static_cast<size_t>(hidden_dim);

    c->h_wpk       = alloc_zeroed<uint16_t>(wpk_n);
    c->h_bias      = alloc_zeroed<float>(pd_n);
    c->h_landmarks = alloc_zeroed<uint16_t>(lm_n);
    c->h_ids       = alloc_zeroed<uint32_t>(ml_n);
    c->h_kinds     = alloc_zeroed<uint8_t>(ml_n);
    c->h_hub_bias  = alloc_zeroed<float>(ml_n);
    c->h_ema_z     = alloc_zeroed<float>(pd_n);
    c->h_z_norm    = alloc_zeroed<float>(pd_n);
    c->h_pool_buf  = alloc_zeroed<float>(hd_n);
    c->h_z_raw_buf = alloc_zeroed<float>(pd_n);
    c->h_ez_buf    = alloc_zeroed<float>(pd_n);

    if (!c->h_wpk || !c->h_bias || !c->h_landmarks || !c->h_ids || !c->h_kinds ||
        !c->h_hub_bias || !c->h_ema_z || !c->h_z_norm || !c->h_pool_buf ||
        !c->h_z_raw_buf || !c->h_ez_buf) {
        set_err("compass host buffer OOM");
        fovea_kv_compass_destroy(c);
        return nullptr;
    }
    std::memset(c->h_ids, 0xFF, ml_n * sizeof(uint32_t));
    return c;
}

FOVEA_KV_COMPASS_API void fovea_kv_compass_destroy(fovea_kv_compass_t *ctx) {
    if (!ctx) return;
#ifdef FOVEA_KV_WITH_CUDA
    fovea_compass_cuda_destroy(ctx);
#endif
    delete[] ctx->h_ez_buf;
    delete[] ctx->h_z_raw_buf;
    delete[] ctx->h_pool_buf;
    delete[] ctx->h_z_norm;
    delete[] ctx->h_ema_z;
    delete[] ctx->h_hub_bias;
    delete[] ctx->h_kinds;
    delete[] ctx->h_ids;
    delete[] ctx->h_landmarks;
    delete[] ctx->h_bias;
    delete[] ctx->h_wpk;
    delete ctx;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_load_wpk_f16(
    fovea_kv_compass_t *ctx, const uint16_t *W_pk_f16_rowmajor, const float *bias_f32_opt) {
    if (!ctx || !W_pk_f16_rowmajor) {
        set_err("null arg in load_wpk_f16");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    const size_t wpk_n = static_cast<size_t>(ctx->proj_dim) * static_cast<size_t>(ctx->hidden_dim);
    for (size_t i = 0; i < wpk_n; ++i) {
        if (!is_f16_finite(W_pk_f16_rowmajor[i])) {
            set_err("non-finite FP16 weight in W_PK rejected");
            return FOVEA_KV_COMPASS_ERR_ARG;
        }
    }
    if (bias_f32_opt) {
        for (int32_t k = 0; k < ctx->proj_dim; ++k) {
            if (!std::isfinite(bias_f32_opt[k])) {
                set_err("non-finite centering bias rejected");
                return FOVEA_KV_COMPASS_ERR_ARG;
            }
        }
    }
    const int32_t rc = wait_if_cuda(ctx);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;

    std::memcpy(ctx->h_wpk, W_pk_f16_rowmajor, wpk_n * sizeof(uint16_t));
    if (bias_f32_opt) {
        std::memcpy(ctx->h_bias, bias_f32_opt, static_cast<size_t>(ctx->proj_dim) * sizeof(float));
    } else {
        std::memset(ctx->h_bias, 0, static_cast<size_t>(ctx->proj_dim) * sizeof(float));
    }
    ctx->wpk_loaded     = 1;
    ctx->cuda_dirty_wpk = 1;
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_upload_landmarks_f16(
    fovea_kv_compass_t *ctx, int32_t count, const uint16_t *L_unit_f16,
    const uint32_t *ids, const uint8_t *kinds) {
    if (!ctx || count < 0 || count > ctx->max_landmarks) {
        set_err("invalid landmark count");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (count > 0 && (!L_unit_f16 || !ids || !kinds)) {
        set_err("null landmark array");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    const size_t lm_n = static_cast<size_t>(count) * static_cast<size_t>(ctx->proj_dim);
    for (int32_t i = 0; i < count; ++i) {
        if (kinds[i] > FOVEA_KV_LM_DISTRACTOR) {
            set_err("invalid landmark kind");
            return FOVEA_KV_COMPASS_ERR_ARG;
        }
    }
    for (size_t i = 0; i < lm_n; ++i) {
        if (!is_f16_finite(L_unit_f16[i])) {
            set_err("non-finite FP16 landmark element rejected");
            return FOVEA_KV_COMPASS_ERR_ARG;
        }
    }
    const int32_t rc = wait_if_cuda(ctx);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;

    if (count > 0) {
        std::memcpy(ctx->h_landmarks, L_unit_f16, lm_n * sizeof(uint16_t));
        std::memcpy(ctx->h_ids, ids, static_cast<size_t>(count) * sizeof(uint32_t));
        std::memcpy(ctx->h_kinds, kinds, static_cast<size_t>(count) * sizeof(uint8_t));
    }
    const int32_t rem = ctx->max_landmarks - count;
    if (rem > 0) {
        const size_t tail_vec_off = static_cast<size_t>(count) * static_cast<size_t>(ctx->proj_dim);
        std::memset(ctx->h_landmarks + tail_vec_off, 0,
                    static_cast<size_t>(rem) * static_cast<size_t>(ctx->proj_dim) * sizeof(uint16_t));
        std::memset(ctx->h_ids + count, 0xFF, static_cast<size_t>(rem) * sizeof(uint32_t));
        std::memset(ctx->h_kinds + count, 0, static_cast<size_t>(rem) * sizeof(uint8_t));
    }
    std::memset(ctx->h_hub_bias, 0, static_cast<size_t>(ctx->max_landmarks) * sizeof(float));
    ctx->n_active       = count;
    ctx->cuda_dirty_lm  = 1;
    ctx->cuda_dirty_hub = 1;
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_update_slot_f16(
    fovea_kv_compass_t *ctx, int32_t slot, uint32_t id, uint8_t kind,
    const uint16_t *vec_unit_f16) {
    if (!ctx || !vec_unit_f16 || slot < 0 || slot >= ctx->max_landmarks || slot > ctx->n_active) {
        set_err("invalid update_slot args (sparse holes rejected: require 0 <= slot <= n_active < max_landmarks)");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (kind > FOVEA_KV_LM_DISTRACTOR) {
        set_err("invalid landmark kind");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    for (int32_t j = 0; j < ctx->proj_dim; ++j) {
        if (!is_f16_finite(vec_unit_f16[j])) {
            set_err("non-finite FP16 slot vector rejected");
            return FOVEA_KV_COMPASS_ERR_ARG;
        }
    }
    const int32_t rc = wait_if_cuda(ctx);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;

    const bool is_new = (slot == ctx->n_active);
    const uint8_t prev_kind = is_new ? static_cast<uint8_t>(FOVEA_KV_LM_EMPTY) : ctx->h_kinds[slot];

    uint16_t *dst_vec = ctx->h_landmarks + static_cast<size_t>(slot) * static_cast<size_t>(ctx->proj_dim);
    std::memcpy(dst_vec, vec_unit_f16, static_cast<size_t>(ctx->proj_dim) * sizeof(uint16_t));
    ctx->h_ids[slot]   = id;
    ctx->h_kinds[slot] = kind;
    /* Astra Production Fix #1: clear hub_bias[slot] on new slot, kind transition, or non-TOPIC kind. */
    if (is_new || prev_kind != kind || kind != FOVEA_KV_LM_TOPIC) {
        ctx->h_hub_bias[slot] = 0.0f;
    }
    if (is_new) {
        ctx->n_active = slot + 1;
    }
#ifdef FOVEA_KV_WITH_CUDA
    if (ctx->cuda && !ctx->cuda_dirty_lm && !ctx->cuda_dirty_hub) {
        const int32_t src_rc = fovea_compass_cuda_sync_slot(ctx, slot);
        if (src_rc != FOVEA_KV_COMPASS_OK) {
            ctx->cuda_dirty_lm  = 1;
            ctx->cuda_dirty_hub = 1;
        }
        return src_rc;
    }
#endif
    ctx->cuda_dirty_lm  = 1;
    ctx->cuda_dirty_hub = 1;
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_set_ema(fovea_kv_compass_t *ctx, float alpha) {
    if (!ctx || !std::isfinite(alpha) || alpha <= 0.0f || alpha > 1.0f) {
        set_err("invalid ema_alpha (must be finite and in (0.0, 1.0])");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    const int32_t rc = wait_if_cuda(ctx);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;
    ctx->ema_alpha = alpha;
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_reset_ema(fovea_kv_compass_t *ctx, void *cuda_stream_opt) {
    if (!ctx) {
        set_err("null ctx in reset_ema");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    std::memset(ctx->h_ema_z, 0, static_cast<size_t>(ctx->proj_dim) * sizeof(float));
    ctx->h_ema_init     = 0;
    ctx->ema_on_device  = 0;
    ctx->cuda_dirty_ema = 1;
#ifdef FOVEA_KV_WITH_CUDA
    if (ctx->cuda) {
        const int32_t rc = fovea_compass_cuda_reset_ema(ctx, cuda_stream_opt);
        if (rc == FOVEA_KV_COMPASS_OK) {
            ctx->cuda_dirty_ema = 0;
        }
        return rc;
    }
#else
    (void)cuda_stream_opt;
#endif
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_upload_hub_bias_f32(
    fovea_kv_compass_t *ctx, int32_t count, const float *hub_bias, float lambda_hub) {
    if (!ctx || count < 0 || count > ctx->max_landmarks || !std::isfinite(lambda_hub)) {
        set_err("invalid hub_bias args");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (count > 0 && !hub_bias) {
        set_err("null hub_bias array");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (!std::isfinite(hub_bias[i])) {
            set_err("non-finite hub_bias entry rejected");
            return FOVEA_KV_COMPASS_ERR_ARG;
        }
    }
    const int32_t rc = wait_if_cuda(ctx);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;

    /* Defensively zero every non-TOPIC slot and the unused tail (Astra Fix #1). */
    for (int32_t i = 0; i < count; ++i) {
        ctx->h_hub_bias[i] = (i < ctx->n_active && ctx->h_kinds[i] == FOVEA_KV_LM_TOPIC)
            ? hub_bias[i]
            : 0.0f;
    }
    if (count < ctx->max_landmarks) {
        std::memset(ctx->h_hub_bias + count, 0,
                    static_cast<size_t>(ctx->max_landmarks - count) * sizeof(float));
    }
    ctx->lambda_hub     = lambda_hub;
    ctx->cuda_dirty_hub = 1;
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_set_hub_lambda(fovea_kv_compass_t *ctx, float lambda_hub) {
    if (!ctx || !std::isfinite(lambda_hub)) {
        set_err("invalid lambda_hub (must be finite)");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    const int32_t rc = wait_if_cuda(ctx);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;
    ctx->lambda_hub = lambda_hub;
#ifdef FOVEA_KV_WITH_CUDA
    if (ctx->cuda) {
        return fovea_compass_cuda_sync_scalars(ctx);
    }
#endif
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_eval_host_strided(
    fovea_kv_compass_t *ctx, const void *h_hidden, int32_t is_f16,
    int32_t n_rows, size_t row_stride_bytes, int32_t pool_mode,
    fovea_kv_compass_hit_t *out_hit) {
    if (!ctx || !h_hidden || !out_hit || n_rows <= 0) {
        set_err("invalid eval_host args");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (is_f16 != 0 && is_f16 != 1) {
        set_err("invalid is_f16 flag");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (pool_mode != FOVEA_KV_COMPASS_POOL_LAST_ROW && pool_mode != FOVEA_KV_COMPASS_POOL_MEAN_ALL) {
        set_err("invalid pool_mode");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (!ctx->wpk_loaded) {
        set_err("W_PK not loaded");
        return FOVEA_KV_COMPASS_ERR_STATE;
    }
    const size_t elem_b = is_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t vec_b  = static_cast<size_t>(ctx->hidden_dim) * elem_b;
    if (row_stride_bytes != 0u && (row_stride_bytes < vec_b || (row_stride_bytes % elem_b) != 0u)) {
        set_err("row_stride_bytes must be >= dense row width and element-aligned");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    const size_t stride = (row_stride_bytes > 0u) ? row_stride_bytes : vec_b;

#ifdef FOVEA_KV_WITH_CUDA
    if (ctx->cuda && ctx->ema_on_device) {
        const int32_t prc = fovea_compass_cuda_pull_ema(ctx);
        if (prc != FOVEA_KV_COMPASS_OK) return prc;
        ctx->ema_on_device = 0;
    }
#endif

    const int32_t D = ctx->hidden_dim;
    const int32_t P = ctx->proj_dim;
    const uint8_t *base = static_cast<const uint8_t *>(h_hidden);
    float *hvec = ctx->h_pool_buf;

    if (pool_mode == FOVEA_KV_COMPASS_POOL_MEAN_ALL && n_rows > 1) {
        const double inv_rows = 1.0 / static_cast<double>(n_rows);
        for (int32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            if (is_f16) {
                for (int32_t r = 0; r < n_rows; ++r) {
                    const uint16_t *row = reinterpret_cast<const uint16_t *>(base + static_cast<size_t>(r) * stride);
                    acc += static_cast<double>(f16_to_f32(row[d]));
                }
            } else {
                for (int32_t r = 0; r < n_rows; ++r) {
                    const float *row = reinterpret_cast<const float *>(base + static_cast<size_t>(r) * stride);
                    acc += static_cast<double>(row[d]);
                }
            }
            const float v = static_cast<float>(acc * inv_rows);
            if (!std::isfinite(v)) {
                set_err("non-finite hidden vector element in eval_host");
                return FOVEA_KV_COMPASS_ERR_ARG;
            }
            hvec[d] = v;
        }
    } else {
        const uint8_t *row_ptr = base + static_cast<size_t>(n_rows - 1) * stride;
        if (is_f16) {
            const uint16_t *row = reinterpret_cast<const uint16_t *>(row_ptr);
            for (int32_t d = 0; d < D; ++d) {
                const float v = f16_to_f32(row[d]);
                if (!std::isfinite(v)) {
                    set_err("non-finite hidden vector element in eval_host");
                    return FOVEA_KV_COMPASS_ERR_ARG;
                }
                hvec[d] = v;
            }
        } else {
            const float *row = reinterpret_cast<const float *>(row_ptr);
            for (int32_t d = 0; d < D; ++d) {
                const float v = row[d];
                if (!std::isfinite(v)) {
                    set_err("non-finite hidden vector element in eval_host");
                    return FOVEA_KV_COMPASS_ERR_ARG;
                }
                hvec[d] = v;
            }
        }
    }

    /* 1. Input L2 normalization */
    float h_n2 = 0.0f;
    for (int32_t d = 0; d < D; ++d) h_n2 += hvec[d] * hvec[d];
    const float h_norm = std::sqrt(std::max(h_n2, 0.0f));
    const float h_inv  = (h_norm > 1.0e-20f) ? (1.0f / h_norm) : 0.0f;

    /* 2. z_raw = W_pk @ (h / ||h||) + bias */
    float z_n2 = 0.0f;
    for (int32_t k = 0; k < P; ++k) {
        const uint16_t *wrow = ctx->h_wpk + static_cast<size_t>(k) * static_cast<size_t>(D);
        float acc = 0.0f;
        for (int32_t d = 0; d < D; ++d) {
            acc = std::fma(f16_to_f32(wrow[d]), hvec[d], acc);
        }
        const float zr = acc * h_inv + ctx->h_bias[k];
        ctx->h_z_raw_buf[k] = zr;
        z_n2 = std::fma(zr, zr, z_n2);
    }

    /* 3. z_t = z_raw / ||z_raw|| */
    const float z_norm = std::sqrt(std::max(z_n2, 0.0f));
    const float z_inv  = (z_norm > 1.0e-20f) ? (1.0f / z_norm) : 0.0f;
    for (int32_t k = 0; k < P; ++k) {
        ctx->h_z_norm[k] = ctx->h_z_raw_buf[k] * z_inv;
    }

    /* 4. Optional FP32 EMA temporal filter */
    if (ctx->ema_alpha < 1.0f) {
        const float a = ctx->ema_alpha;
        const float one_m_a = 1.0f - a;
        float e_n2 = 0.0f;
        for (int32_t k = 0; k < P; ++k) {
            const float zt = ctx->h_z_norm[k];
            const float ez = ctx->h_ema_init ? std::fma(one_m_a, ctx->h_ema_z[k], a * zt) : zt;
            ctx->h_ez_buf[k] = ez;
            e_n2 = std::fma(ez, ez, e_n2);
        }
        const float e_norm = std::sqrt(std::max(e_n2, 0.0f));
        const float e_inv  = (e_norm > 1.0e-20f) ? (1.0f / e_norm) : 0.0f;
        for (int32_t k = 0; k < P; ++k) {
            ctx->h_ema_z[k]  = ctx->h_ez_buf[k];
            ctx->h_z_norm[k] = ctx->h_ez_buf[k] * e_inv;
        }
        ctx->h_ema_init     = 1;
        ctx->cuda_dirty_ema = 1;
    }

    /* 5. Scan active landmarks (CSLS hub_bias strictly restricted to FOVEA_KV_LM_TOPIC). */
    CpuPartialTop top;
    init_partial(top);
    const float lam = ctx->lambda_hub;
    for (int32_t i = 0; i < ctx->n_active; ++i) {
        const uint32_t id   = ctx->h_ids[i];
        const uint8_t  kind = ctx->h_kinds[i];
        if (id == FOVEA_KV_COMPASS_INVALID_ID || kind == FOVEA_KV_LM_EMPTY) continue;
        const uint16_t *lrow = ctx->h_landmarks + static_cast<size_t>(i) * static_cast<size_t>(P);
        float dot = 0.0f;
        for (int32_t j = 0; j < P; ++j) {
            dot = std::fma(f16_to_f32(lrow[j]), ctx->h_z_norm[j], dot);
        }
        if (lam != 0.0f && kind == FOVEA_KV_LM_TOPIC) {
            dot = std::fma(-lam, ctx->h_hub_bias[i], dot);
        }
        insert_topk(top, dot, id, kind);
    }

    const uint64_t next_seq = ++ctx->seq;
    write_hit(&ctx->last_hit, top, next_seq, static_cast<uint32_t>(ctx->n_active));
    ctx->last_hit_valid = 1;
    std::memcpy(out_hit, &ctx->last_hit, sizeof(fovea_kv_compass_hit_t));
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_eval_host(
    fovea_kv_compass_t *ctx, const float *h_hidden_f32, int32_t n_rows,
    int32_t pool_mode, fovea_kv_compass_hit_t *out_hit) {
    return fovea_kv_compass_eval_host_strided(ctx, h_hidden_f32, 0, n_rows, 0u, pool_mode, out_hit);
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_eval_device_ptr_strided(
    fovea_kv_compass_t *ctx, const void *d_hidden, int32_t is_f16,
    int32_t n_rows, size_t row_stride_bytes, int32_t pool_mode,
    void *cuda_stream, int32_t sync_mode, fovea_kv_compass_hit_t *h_out_pinned) {
#ifdef FOVEA_KV_WITH_CUDA
    return fovea_compass_cuda_eval_device_ptr(
        ctx, d_hidden, is_f16, n_rows, row_stride_bytes, pool_mode,
        cuda_stream, sync_mode, h_out_pinned);
#else
    (void)ctx; (void)d_hidden; (void)is_f16; (void)n_rows;
    (void)row_stride_bytes; (void)pool_mode; (void)cuda_stream;
    (void)sync_mode; (void)h_out_pinned;
    set_err("CUDA Fovea Compass kernels not compiled in this CPU-only build");
    return FOVEA_KV_COMPASS_ERR_UNSUPPORTED;
#endif
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_eval_device_ptr(
    fovea_kv_compass_t *ctx, const void *d_hidden, int32_t is_f16,
    int32_t n_rows, int32_t pool_mode, void *cuda_stream,
    int32_t sync_mode, fovea_kv_compass_hit_t *h_out_pinned) {
    return fovea_kv_compass_eval_device_ptr_strided(
        ctx, d_hidden, is_f16, n_rows, 0u, pool_mode, cuda_stream, sync_mode, h_out_pinned);
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_wait(
    fovea_kv_compass_t *ctx, fovea_kv_compass_hit_t *h_out_pinned) {
    if (!ctx) {
        set_err("null ctx in wait");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
#ifdef FOVEA_KV_WITH_CUDA
    if (ctx->cuda) {
        return fovea_compass_cuda_wait(ctx, h_out_pinned);
    }
#endif
    if (h_out_pinned) {
        if (!ctx->last_hit_valid) {
            set_err("no completed compass hit available");
            return FOVEA_KV_COMPASS_ERR_STATE;
        }
        std::memcpy(h_out_pinned, &ctx->last_hit, sizeof(fovea_kv_compass_hit_t));
    }
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_copy_last_z_f32(
    fovea_kv_compass_t *ctx, float *h_z_out) {
    if (!ctx || !h_z_out) {
        set_err("null arg in copy_last_z_f32");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
#ifdef FOVEA_KV_WITH_CUDA
    if (ctx->cuda && ctx->ema_on_device) {
        return fovea_compass_cuda_pull_z(ctx, h_z_out);
    }
#endif
    std::memcpy(h_z_out, ctx->h_z_norm, static_cast<size_t>(ctx->proj_dim) * sizeof(float));
    return FOVEA_KV_COMPASS_OK;
}

FOVEA_KV_COMPASS_API int32_t fovea_kv_compass_alloc_pinned_hit(fovea_kv_compass_hit_t **out_ptr) {
#ifdef FOVEA_KV_WITH_CUDA
    return fovea_compass_cuda_alloc_pinned_hit(out_ptr);
#else
    if (!out_ptr) {
        set_err("null out_ptr in alloc_pinned_hit");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    fovea_kv_compass_hit_t *p = new (std::nothrow) fovea_kv_compass_hit_t();
    if (!p) {
        set_err("host OOM in alloc_pinned_hit");
        return FOVEA_KV_COMPASS_ERR_OOM;
    }
    *out_ptr = p;
    return FOVEA_KV_COMPASS_OK;
#endif
}

FOVEA_KV_COMPASS_API void fovea_kv_compass_free_pinned_hit(fovea_kv_compass_hit_t *ptr) {
#ifdef FOVEA_KV_WITH_CUDA
    fovea_compass_cuda_free_pinned_hit(ptr);
#else
    delete ptr;
#endif
}

} /* extern "C" */
