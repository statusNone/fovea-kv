/* SPDX-License-Identifier: MIT
 * GPU-native L2-resident Fovea W_PK Compass CUDA backend (sm_89, fovea-kv v2.4.0).
 *
 * Carried over from audited Item #387 prototype with ALL Astra #381/#387 fixes:
 *   1. Race-free last-retiring-CTA 1 KiB FP32 EMA writeback (all CTAs read d_ema_z
 *      read-only during scan; only the winning last CTA writes back).
 *   2. 4 KiB CSLS hubness-centering bias applied STRICTLY when kind == FOVEA_KV_LM_TOPIC
 *      in BOTH stage2_scan_topk_kernel AND fused_single_launch_kernel (Astra #387 fix).
 *   3. Post-launch stream_dirty tracking (stream_dirty=1 and ev_done invalidated BEFORE
 *      checking post-launch CUDA status; closes Astra #381 Audit #2 finding).
 *   4. Cross-stream cudaStreamWaitEvent ordering before scratch reuse.
 *   5. Lazy CUDA state allocation: CPU-only tests never call any CUDA runtime API even
 *      when linked against a CUDA-enabled libfovea_kv.so!
 *   6. Strictly zero <assert.h>, abort(), or fork().
 */
#include "fovea_compass_internal.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

namespace {

constexpr int32_t kMaxProjDim    = 512;
constexpr int32_t kMaxStage2Grid = 20;
constexpr int32_t kTopK          = static_cast<int32_t>(FOVEA_KV_COMPASS_TOP_K);

void set_cuda_err(const char *where, cudaError_t err) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: %s (%d)", where, cudaGetErrorString(err), static_cast<int>(err));
    fovea_compass_internal_set_err(buf);
}

struct __align__(16) PartialTop {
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

__device__ __forceinline__ bool better_score(float sa, uint32_t ida, float sb, uint32_t idb) {
    if (sa > sb) return true;
    if (sa < sb) return false;
    return ida < idb;
}

__device__ __forceinline__ void init_partial(PartialTop &p) {
    #pragma unroll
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

__device__ __forceinline__ void insert_topk(PartialTop &p, float score, uint32_t id, uint8_t kind) {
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

__device__ __forceinline__ void merge_partial(PartialTop &dst, const PartialTop &src) {
    #pragma unroll
    for (int i = 0; i < kTopK; ++i) {
        const uint32_t sid = src.top_ids[i];
        const uint8_t skind = src.top_kinds[i];
        if (sid != FOVEA_KV_COMPASS_INVALID_ID && skind != FOVEA_KV_LM_EMPTY) {
            const float sc = src.top_scores[i];
            if (better_score(sc, sid, dst.top_scores[kTopK - 1], dst.top_ids[kTopK - 1])) {
                int pos = kTopK - 1;
                while (pos > 0 && better_score(sc, sid, dst.top_scores[pos - 1], dst.top_ids[pos - 1])) {
                    dst.top_scores[pos] = dst.top_scores[pos - 1];
                    dst.top_ids[pos]    = dst.top_ids[pos - 1];
                    dst.top_kinds[pos]  = dst.top_kinds[pos - 1];
                    --pos;
                }
                dst.top_scores[pos] = sc;
                dst.top_ids[pos]    = sid;
                dst.top_kinds[pos]  = skind;
            }
        }
    }
    if (src.action_id != FOVEA_KV_COMPASS_INVALID_ID &&
        better_score(src.action_score, src.action_id, dst.action_score, dst.action_id)) {
        dst.action_score = src.action_score;
        dst.action_id    = src.action_id;
    }
    if (src.mounted_id != FOVEA_KV_COMPASS_INVALID_ID &&
        better_score(src.mounted_score, src.mounted_id, dst.mounted_score, dst.mounted_id)) {
        dst.mounted_score = src.mounted_score;
        dst.mounted_id    = src.mounted_id;
    }
    if (src.topic_id != FOVEA_KV_COMPASS_INVALID_ID) {
        if (better_score(src.topic_score, src.topic_id, dst.topic_score, dst.topic_id)) {
            float cand = dst.topic_score;
            if (src.topic_second_score > cand) cand = src.topic_second_score;
            dst.topic_second_score = cand;
            dst.topic_score        = src.topic_score;
            dst.topic_id           = src.topic_id;
        } else {
            if (src.topic_score > dst.topic_second_score) dst.topic_second_score = src.topic_score;
        }
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void write_hit(
    fovea_kv_compass_hit_t *out, const PartialTop &p, uint64_t seq, uint32_t n_active) {
    out->seq = seq;
    #pragma unroll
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

__global__ void mean_pool_rows_kernel(
    const void * __restrict__ d_src,
    int32_t is_f16,
    int32_t hidden_dim,
    int32_t n_rows,
    size_t row_stride_bytes,
    float * __restrict__ d_dst) {
    const int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_dim) return;
    double acc = 0.0;
    const uint8_t *base = static_cast<const uint8_t *>(d_src);
    if (is_f16) {
        for (int32_t r = 0; r < n_rows; ++r) {
            const __half *row = reinterpret_cast<const __half *>(base + static_cast<size_t>(r) * row_stride_bytes);
            acc += static_cast<double>(__half2float(row[d]));
        }
    } else {
        for (int32_t r = 0; r < n_rows; ++r) {
            const float *row = reinterpret_cast<const float *>(base + static_cast<size_t>(r) * row_stride_bytes);
            acc += static_cast<double>(row[d]);
        }
    }
    d_dst[d] = static_cast<float>(acc / static_cast<double>(n_rows > 0 ? n_rows : 1));
}

__device__ __forceinline__ float load_h_and_norm(
    const void * __restrict__ d_hidden,
    int32_t is_f16,
    int32_t hidden_dim,
    float *smem_h,
    float *smem_red) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float local_n2 = 0.0f;
    if (is_f16) {
        const __half *src = static_cast<const __half *>(d_hidden);
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            const float v = __half2float(__ldg(&src[d]));
            smem_h[d] = v;
            local_n2 += v * v;
        }
    } else {
        const float *src = static_cast<const float *>(d_hidden);
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            const float v = __ldg(&src[d]);
            smem_h[d] = v;
            local_n2 += v * v;
        }
    }
    local_n2 = warp_sum(local_n2);
    if (lane == 0) smem_red[warp] = local_n2;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        tot = (lane < nwarps) ? smem_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) {
            const float n = sqrtf(fmaxf(tot, 0.0f));
            smem_red[0] = (n > 1.0e-20f) ? (1.0f / n) : 0.0f;
        }
    }
    __syncthreads();
    return smem_red[0];
}

__global__ void stage1_wpk_kernel(
    const void * __restrict__ d_hidden,
    int32_t is_f16,
    const __half * __restrict__ d_wpk,
    const float * __restrict__ d_bias,
    int32_t hidden_dim,
    int32_t proj_dim,
    float * __restrict__ d_z_raw) {
    extern __shared__ float smem[];
    float *smem_h   = smem;
    float *smem_red = smem + hidden_dim;

    const float inv_norm = load_h_and_norm(d_hidden, is_f16, hidden_dim, smem_h, smem_red);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.x * 8 + warp;
    if (k >= proj_dim) return;

    float acc = 0.0f;
    const int hd2 = hidden_dim >> 1;
    const __half2 *w2 = reinterpret_cast<const __half2 *>(
        d_wpk + static_cast<size_t>(k) * static_cast<size_t>(hidden_dim));
    const float2 *h2  = reinterpret_cast<const float2 *>(smem_h);
    for (int i = lane; i < hd2; i += 32) {
        const float2 wf = __half22float2(__ldg(&w2[i]));
        const float2 hf = h2[i];
        acc = fmaf(wf.x, hf.x, acc);
        acc = fmaf(wf.y, hf.y, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        d_z_raw[k] = acc * inv_norm + __ldg(&d_bias[k]);
    }
}

template <bool WriteAllScores>
__global__ void stage2_scan_topk_kernel(
    const float * __restrict__ d_z_raw,
    const __half * __restrict__ d_landmarks,
    const uint32_t * __restrict__ d_ids,
    const uint8_t * __restrict__ d_kinds,
    const float * __restrict__ d_hub_bias,
    float lambda_hub,
    float ema_alpha,
    float * __restrict__ d_ema_z,
    int32_t * __restrict__ d_ema_init,
    int32_t proj_dim,
    int32_t n_active,
    uint64_t seq,
    PartialTop * __restrict__ d_partials,
    uint32_t * __restrict__ d_retire_cnt,
    float * __restrict__ d_z_norm_out,
    float * __restrict__ d_all_scores_out,
    fovea_kv_compass_hit_t * __restrict__ d_out_hit) {
    __shared__ float smem_z[kMaxProjDim];
    __shared__ float smem_ez[kMaxProjDim];
    __shared__ float smem_red[8];
    __shared__ PartialTop smem_wp[8];
    __shared__ int s_is_last;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float n2 = 0.0f;
    for (int k = tid; k < proj_dim; k += blockDim.x) {
        const float v = __ldcg(&d_z_raw[k]);
        smem_z[k] = v;
        n2 = fmaf(v, v, n2);
    }
    n2 = warp_sum(n2);
    if (lane == 0) smem_red[warp] = n2;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) {
            const float norm = sqrtf(fmaxf(tot, 0.0f));
            smem_red[0] = (norm > 1.0e-20f) ? (1.0f / norm) : 0.0f;
        }
    }
    __syncthreads();
    const float z_inv = smem_red[0];
    for (int k = tid; k < proj_dim; k += blockDim.x) {
        smem_z[k] *= z_inv;
    }
    __syncthreads();

    if (ema_alpha < 1.0f) {
        /* Read-only across all CTAs during scan; written strictly by winning last CTA below. */
        const int32_t is_init = __ldcg(d_ema_init);
        const float one_m_a = 1.0f - ema_alpha;
        float en2 = 0.0f;
        for (int k = tid; k < proj_dim; k += blockDim.x) {
            const float zt = smem_z[k];
            const float ez = is_init ? fmaf(one_m_a, __ldcg(&d_ema_z[k]), ema_alpha * zt) : zt;
            smem_ez[k] = ez;
            en2 = fmaf(ez, ez, en2);
        }
        en2 = warp_sum(en2);
        if (lane == 0) smem_red[warp] = en2;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) {
                const float norm = sqrtf(fmaxf(tot, 0.0f));
                smem_red[0] = (norm > 1.0e-20f) ? (1.0f / norm) : 0.0f;
            }
        }
        __syncthreads();
        const float ez_inv = smem_red[0];
        for (int k = tid; k < proj_dim; k += blockDim.x) {
            const float zs = smem_ez[k] * ez_inv;
            smem_z[k] = zs;
            if (blockIdx.x == 0 && d_z_norm_out) d_z_norm_out[k] = zs;
        }
        __syncthreads();
    } else if (blockIdx.x == 0 && d_z_norm_out) {
        for (int k = tid; k < proj_dim; k += blockDim.x) {
            d_z_norm_out[k] = smem_z[k];
        }
    }

    PartialTop wp;
    init_partial(wp);

    const int pd2 = proj_dim >> 1;
    const float2 *z2 = reinterpret_cast<const float2 *>(smem_z);
    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;

    for (int idx = global_warp; idx < n_active; idx += total_warps) {
        const __half2 *l2 = reinterpret_cast<const __half2 *>(
            d_landmarks + static_cast<size_t>(idx) * static_cast<size_t>(proj_dim));
        float dot = 0.0f;
        for (int j = lane; j < pd2; j += 32) {
            const float2 lf = __half22float2(__ldg(&l2[j]));
            const float2 zf = z2[j];
            dot = fmaf(lf.x, zf.x, dot);
            dot = fmaf(lf.y, zf.y, dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            const uint32_t lm_id   = __ldg(&d_ids[idx]);
            const uint8_t  lm_kind = __ldg(&d_kinds[idx]);
            /* Astra Production Fix #1: apply CSLS hub_bias strictly to TOPIC slots. */
            if (lambda_hub != 0.0f && lm_kind == FOVEA_KV_LM_TOPIC) {
                dot = fmaf(-lambda_hub, __ldg(&d_hub_bias[idx]), dot);
            }
            if constexpr (WriteAllScores) {
                d_all_scores_out[idx] = dot;
            }
            insert_topk(wp, dot, lm_id, lm_kind);
        }
    }

    if (lane == 0) {
        smem_wp[warp] = wp;
    }
    __syncthreads();

    if (tid == 0) {
        PartialTop blk = smem_wp[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            merge_partial(blk, smem_wp[w]);
        }
        s_is_last = 0;
        if (gridDim.x == 1) {
            write_hit(d_out_hit, blk, seq, static_cast<uint32_t>(n_active));
            s_is_last = 1;
        } else {
            d_partials[blockIdx.x] = blk;
            __threadfence();
            const uint32_t ticket = atomicAdd(d_retire_cnt, 1u);
            if (ticket == static_cast<uint32_t>(gridDim.x - 1)) {
                *d_retire_cnt = 0u;
                __threadfence();
                PartialTop agg;
                init_partial(agg);
                for (int b = 0; b < gridDim.x; ++b) {
                    PartialTop cur;
                    const uint32_t *src_u = reinterpret_cast<const uint32_t *>(&d_partials[b]);
                    uint32_t *dst_u = reinterpret_cast<uint32_t *>(&cur);
                    constexpr int kWords = static_cast<int>(sizeof(PartialTop) / sizeof(uint32_t));
                    #pragma unroll
                    for (int w = 0; w < kWords; ++w) dst_u[w] = __ldcg(&src_u[w]);
                    merge_partial(agg, cur);
                }
                write_hit(d_out_hit, agg, seq, static_cast<uint32_t>(n_active));
                s_is_last = 1;
            }
        }
    }
    __syncthreads();
    if (s_is_last && ema_alpha < 1.0f) {
        for (int k = tid; k < proj_dim; k += blockDim.x) {
            d_ema_z[k] = smem_ez[k];
        }
        if (tid == 0) {
            *d_ema_init = 1;
        }
    }
}

template <bool WriteAllScores>
__global__ void fused_single_launch_kernel(
    const void * __restrict__ d_hidden,
    int32_t is_f16,
    const __half * __restrict__ d_wpk,
    const float * __restrict__ d_bias,
    const __half * __restrict__ d_landmarks,
    const uint32_t * __restrict__ d_ids,
    const uint8_t * __restrict__ d_kinds,
    const float * __restrict__ d_hub_bias,
    float lambda_hub,
    float ema_alpha,
    float * __restrict__ d_ema_z,
    int32_t * __restrict__ d_ema_init,
    int32_t hidden_dim,
    int32_t proj_dim,
    int32_t n_active,
    uint64_t seq,
    float * __restrict__ d_z_raw,
    float * __restrict__ d_z_norm_out,
    float * __restrict__ d_all_scores_out,
    uint32_t * __restrict__ d_retire_cnt,
    fovea_kv_compass_hit_t * __restrict__ d_out_hit) {
    extern __shared__ float smem[];
    float *smem_h   = smem;
    float *smem_red = smem + hidden_dim;
    __shared__ float smem_z[kMaxProjDim];
    __shared__ float smem_ez[kMaxProjDim];
    __shared__ PartialTop smem_wp[8];
    __shared__ int s_is_last;

    const float inv_norm = load_h_and_norm(d_hidden, is_f16, hidden_dim, smem_h, smem_red);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hd2  = hidden_dim >> 1;
    const float2 *h2 = reinterpret_cast<const float2 *>(smem_h);
    const int total_warps = gridDim.x * 8;
    const int global_warp = blockIdx.x * 8 + warp;

    for (int k = global_warp; k < proj_dim; k += total_warps) {
        const __half2 *w2 = reinterpret_cast<const __half2 *>(
            d_wpk + static_cast<size_t>(k) * static_cast<size_t>(hidden_dim));
        float acc = 0.0f;
        for (int i = lane; i < hd2; i += 32) {
            const float2 wf = __half22float2(__ldg(&w2[i]));
            const float2 hf = h2[i];
            acc = fmaf(wf.x, hf.x, acc);
            acc = fmaf(wf.y, hf.y, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            d_z_raw[k] = acc * inv_norm + __ldg(&d_bias[k]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t ticket = atomicAdd(d_retire_cnt, 1u);
        s_is_last = (ticket == static_cast<uint32_t>(gridDim.x - 1)) ? 1 : 0;
        if (s_is_last) {
            *d_retire_cnt = 0u;
            __threadfence();
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    float n2 = 0.0f;
    for (int k = tid; k < proj_dim; k += blockDim.x) {
        const float v = __ldcg(&d_z_raw[k]);
        smem_z[k] = v;
        n2 = fmaf(v, v, n2);
    }
    n2 = warp_sum(n2);
    if (lane == 0) smem_red[warp] = n2;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) {
            const float norm = sqrtf(fmaxf(tot, 0.0f));
            smem_red[0] = (norm > 1.0e-20f) ? (1.0f / norm) : 0.0f;
        }
    }
    __syncthreads();
    const float z_inv = smem_red[0];
    for (int k = tid; k < proj_dim; k += blockDim.x) {
        smem_z[k] *= z_inv;
    }
    __syncthreads();

    if (ema_alpha < 1.0f) {
        const int32_t is_init = __ldcg(d_ema_init);
        const float one_m_a = 1.0f - ema_alpha;
        float en2 = 0.0f;
        for (int k = tid; k < proj_dim; k += blockDim.x) {
            const float zt = smem_z[k];
            const float ez = is_init ? fmaf(one_m_a, __ldcg(&d_ema_z[k]), ema_alpha * zt) : zt;
            smem_ez[k] = ez;
            d_ema_z[k] = ez;
            en2 = fmaf(ez, ez, en2);
        }
        en2 = warp_sum(en2);
        if (lane == 0) smem_red[warp] = en2;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) {
                const float norm = sqrtf(fmaxf(tot, 0.0f));
                smem_red[0] = (norm > 1.0e-20f) ? (1.0f / norm) : 0.0f;
                *d_ema_init = 1;
            }
        }
        __syncthreads();
        const float ez_inv = smem_red[0];
        for (int k = tid; k < proj_dim; k += blockDim.x) {
            const float zs = smem_ez[k] * ez_inv;
            smem_z[k] = zs;
            if (d_z_norm_out) d_z_norm_out[k] = zs;
        }
        __syncthreads();
    } else if (d_z_norm_out) {
        for (int k = tid; k < proj_dim; k += blockDim.x) {
            d_z_norm_out[k] = smem_z[k];
        }
    }

    PartialTop wp;
    init_partial(wp);
    const int pd2 = proj_dim >> 1;
    const float2 *z2 = reinterpret_cast<const float2 *>(smem_z);
    for (int idx = warp; idx < n_active; idx += 8) {
        const __half2 *l2 = reinterpret_cast<const __half2 *>(
            d_landmarks + static_cast<size_t>(idx) * static_cast<size_t>(proj_dim));
        float dot = 0.0f;
        for (int j = lane; j < pd2; j += 32) {
            const float2 lf = __half22float2(__ldg(&l2[j]));
            const float2 zf = z2[j];
            dot = fmaf(lf.x, zf.x, dot);
            dot = fmaf(lf.y, zf.y, dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            const uint32_t lm_id   = __ldg(&d_ids[idx]);
            const uint8_t  lm_kind = __ldg(&d_kinds[idx]);
            /* Astra Production Fix #1: apply CSLS hub_bias strictly to TOPIC slots. */
            if (lambda_hub != 0.0f && lm_kind == FOVEA_KV_LM_TOPIC) {
                dot = fmaf(-lambda_hub, __ldg(&d_hub_bias[idx]), dot);
            }
            if constexpr (WriteAllScores) {
                d_all_scores_out[idx] = dot;
            }
            insert_topk(wp, dot, lm_id, lm_kind);
        }
    }
    if (lane == 0) smem_wp[warp] = wp;
    __syncthreads();
    if (tid == 0) {
        PartialTop agg = smem_wp[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) merge_partial(agg, smem_wp[w]);
        write_hit(d_out_hit, agg, seq, static_cast<uint32_t>(n_active));
    }
}

cudaError_t launch_compass(
    const void *d_hidden, int32_t is_f16,
    const __half *d_wpk, const float *d_bias,
    const __half *d_landmarks, const uint32_t *d_ids, const uint8_t *d_kinds,
    const float *d_hub_bias, float lambda_hub,
    float ema_alpha, float *d_ema_z, int32_t *d_ema_init,
    int32_t hidden_dim, int32_t proj_dim, int32_t n_active,
    uint64_t seq, int32_t kernel_mode,
    float *d_z_raw, float *d_z_norm, PartialTop *d_partials,
    uint32_t *d_retire_cnt, fovea_kv_compass_hit_t *d_out_hit,
    cudaStream_t stream) {
    /* hidden_dim <= 8192 guarantees smem_s1 <= 32,800 B; even with fused static smem
     * (5,008 B) total stays <= 37,808 B, inside the universal 48 KiB default limit. */
    const size_t smem_s1 = static_cast<size_t>(hidden_dim + 8) * sizeof(float);
    const int eff_mode = (kernel_mode == 0) ? 1 : kernel_mode;
    if (eff_mode == 2) {
        const int g = std::min(std::max((proj_dim + 7) / 8, 1), 32);
        fused_single_launch_kernel<false><<<g, 256, smem_s1, stream>>>(
            d_hidden, is_f16, d_wpk, d_bias, d_landmarks, d_ids, d_kinds,
            d_hub_bias, lambda_hub, ema_alpha, d_ema_z, d_ema_init,
            hidden_dim, proj_dim, n_active, seq,
            d_z_raw, d_z_norm, nullptr, d_retire_cnt, d_out_hit);
        return cudaGetLastError();
    }
    const int g1 = (proj_dim + 7) / 8;
    stage1_wpk_kernel<<<g1, 256, smem_s1, stream>>>(
        d_hidden, is_f16, d_wpk, d_bias, hidden_dim, proj_dim, d_z_raw);
    const cudaError_t err1 = cudaGetLastError();
    if (err1 != cudaSuccess) return err1;
    const int g2 = std::min(std::max((n_active + 63) / 64, 1), kMaxStage2Grid);
    stage2_scan_topk_kernel<false><<<g2, 256, 0, stream>>>(
        d_z_raw, d_landmarks, d_ids, d_kinds,
        d_hub_bias, lambda_hub, ema_alpha, d_ema_z, d_ema_init,
        proj_dim, n_active, seq,
        d_partials, d_retire_cnt, d_z_norm, nullptr, d_out_hit);
    return cudaGetLastError();
}

} /* namespace */

struct fovea_compass_cuda_state {
    __half     *d_wpk        = nullptr;
    float      *d_bias       = nullptr;
    __half     *d_landmarks  = nullptr;
    uint32_t   *d_ids        = nullptr;
    uint8_t    *d_kinds      = nullptr;
    float      *d_hub_bias   = nullptr;
    float      *d_ema_z      = nullptr;
    int32_t    *d_ema_init   = nullptr;
    float      *d_z_raw      = nullptr;
    float      *d_z_norm     = nullptr;
    float      *d_h_scratch  = nullptr;
    uint16_t   *d_h_snap_f16 = nullptr;
    PartialTop *d_partials   = nullptr;
    uint32_t   *d_retire_cnt = nullptr;
    fovea_kv_compass_hit_t *d_hit            = nullptr;
    fovea_kv_compass_hit_t *h_pinned         = nullptr;
    fovea_kv_compass_hit_t *pending_dst_host = nullptr; /* Valid ONLY when pending_hit_enqueued == true */
    bool         pending_hit_enqueued = false;          /* True ONLY after D2H copy + ev_done record succeed */

    cudaStream_t own_stream       = nullptr;
    cudaStream_t last_eval_stream = nullptr;
    cudaEvent_t  ev_read_done     = nullptr;
    cudaEvent_t  ev_done          = nullptr;
    cudaEvent_t  ev_mirror_ready  = nullptr;
    int32_t      cuda_dirty_init  = 1;
    int32_t      pending_async    = 0;
    int32_t      has_ev_done      = 0;
    int32_t      stream_dirty     = 0; /* Set BEFORE post-launch CUDA checks */
    size_t       vram_bytes       = 0;
};

namespace {

int32_t ensure_cuda_init(fovea_kv_compass_t *ctx) {
    if (ctx->cuda) return FOVEA_KV_COMPASS_OK;
    auto *cs = new (std::nothrow) fovea_compass_cuda_state();
    if (!cs) {
        fovea_compass_internal_set_err("CUDA state host OOM");
        return FOVEA_KV_COMPASS_ERR_OOM;
    }
    ctx->cuda = cs;

    const size_t wpk_b   = static_cast<size_t>(ctx->proj_dim) * static_cast<size_t>(ctx->hidden_dim) * sizeof(__half);
    const size_t bias_b  = static_cast<size_t>(ctx->proj_dim) * sizeof(float);
    const size_t lm_b    = static_cast<size_t>(ctx->max_landmarks) * static_cast<size_t>(ctx->proj_dim) * sizeof(__half);
    const size_t ids_b   = static_cast<size_t>(ctx->max_landmarks) * sizeof(uint32_t);
    const size_t kinds_b = static_cast<size_t>(ctx->max_landmarks) * sizeof(uint8_t);
    const size_t hub_b   = static_cast<size_t>(ctx->max_landmarks) * sizeof(float);
    const size_t ema_b   = static_cast<size_t>(ctx->proj_dim) * sizeof(float);
    const size_t z_b     = static_cast<size_t>(ctx->proj_dim) * sizeof(float);
    const size_t h_b     = static_cast<size_t>(ctx->hidden_dim) * sizeof(float);
    const size_t hf_b    = static_cast<size_t>(ctx->hidden_dim) * sizeof(uint16_t);
    const size_t part_b  = static_cast<size_t>(kMaxStage2Grid) * sizeof(PartialTop);

    auto fail = [&](const char *where, cudaError_t e) -> int32_t {
        set_cuda_err(where, e);
        fovea_compass_cuda_destroy(ctx);
        return FOVEA_KV_COMPASS_ERR_CUDA;
    };

    cudaError_t err;
    if ((err = cudaMalloc(&cs->d_wpk, wpk_b)) != cudaSuccess) return fail("cudaMalloc d_wpk", err);
    if ((err = cudaMalloc(&cs->d_bias, bias_b)) != cudaSuccess) return fail("cudaMalloc d_bias", err);
    if ((err = cudaMalloc(&cs->d_landmarks, lm_b)) != cudaSuccess) return fail("cudaMalloc d_landmarks", err);
    if ((err = cudaMalloc(&cs->d_ids, ids_b)) != cudaSuccess) return fail("cudaMalloc d_ids", err);
    if ((err = cudaMalloc(&cs->d_kinds, kinds_b)) != cudaSuccess) return fail("cudaMalloc d_kinds", err);
    if ((err = cudaMalloc(&cs->d_hub_bias, hub_b)) != cudaSuccess) return fail("cudaMalloc d_hub_bias", err);
    if ((err = cudaMalloc(&cs->d_ema_z, ema_b)) != cudaSuccess) return fail("cudaMalloc d_ema_z", err);
    if ((err = cudaMalloc(&cs->d_ema_init, sizeof(int32_t))) != cudaSuccess) return fail("cudaMalloc d_ema_init", err);
    if ((err = cudaMalloc(&cs->d_z_raw, z_b)) != cudaSuccess) return fail("cudaMalloc d_z_raw", err);
    if ((err = cudaMalloc(&cs->d_z_norm, z_b)) != cudaSuccess) return fail("cudaMalloc d_z_norm", err);
    if ((err = cudaMalloc(&cs->d_h_scratch, h_b)) != cudaSuccess) return fail("cudaMalloc d_h_scratch", err);
    if ((err = cudaMalloc(&cs->d_h_snap_f16, hf_b)) != cudaSuccess) return fail("cudaMalloc d_h_snap_f16", err);
    if ((err = cudaMalloc(&cs->d_partials, part_b)) != cudaSuccess) return fail("cudaMalloc d_partials", err);
    if ((err = cudaMalloc(&cs->d_retire_cnt, sizeof(uint32_t))) != cudaSuccess) return fail("cudaMalloc d_retire_cnt", err);
    if ((err = cudaMalloc(&cs->d_hit, sizeof(fovea_kv_compass_hit_t))) != cudaSuccess) return fail("cudaMalloc d_hit", err);
    if ((err = cudaHostAlloc(&cs->h_pinned, sizeof(fovea_kv_compass_hit_t), cudaHostAllocDefault)) != cudaSuccess) {
        return fail("cudaHostAlloc h_pinned", err);
    }

    if ((err = cudaStreamCreateWithFlags(&cs->own_stream, cudaStreamNonBlocking)) != cudaSuccess) {
        return fail("cudaStreamCreateWithFlags", err);
    }
    if ((err = cudaEventCreateWithFlags(&cs->ev_read_done, cudaEventDisableTiming)) != cudaSuccess) {
        return fail("cudaEventCreateWithFlags ev_read_done", err);
    }
    if ((err = cudaEventCreateWithFlags(&cs->ev_done, cudaEventDisableTiming)) != cudaSuccess) {
        return fail("cudaEventCreateWithFlags ev_done", err);
    }
    if ((err = cudaEventCreateWithFlags(&cs->ev_mirror_ready, cudaEventDisableTiming)) != cudaSuccess) {
        return fail("cudaEventCreateWithFlags ev_mirror_ready", err);
    }
    std::memset(cs->h_pinned, 0, sizeof(fovea_kv_compass_hit_t));
    cs->last_eval_stream = cs->own_stream;
    cs->vram_bytes = wpk_b + bias_b + lm_b + ids_b + kinds_b + hub_b + ema_b + sizeof(int32_t) +
                     2u * z_b + h_b + hf_b + part_b + sizeof(uint32_t) + sizeof(fovea_kv_compass_hit_t);
    cs->cuda_dirty_init = 1;
    ctx->cuda_dirty_wpk = 1;
    ctx->cuda_dirty_lm  = 1;
    ctx->cuda_dirty_hub = 1;
    ctx->cuda_dirty_ema = 1;
    return FOVEA_KV_COMPASS_OK;
}

int32_t order_after_prior(fovea_kv_compass_t *ctx, cudaStream_t target_stream) {
    auto *cs = ctx->cuda;
    if (cs->stream_dirty && cs->last_eval_stream) {
        const cudaError_t err = cudaStreamSynchronize(cs->last_eval_stream);
        if (err != cudaSuccess) {
            set_cuda_err("order_after_prior dirty stream sync", err);
            return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        cs->stream_dirty  = 0;
        cs->pending_async = 0;
        return FOVEA_KV_COMPASS_OK;
    }
    if (cs->pending_async && cs->has_ev_done && cs->last_eval_stream != target_stream) {
        const cudaError_t err = cudaStreamWaitEvent(target_stream, cs->ev_done, 0u);
        if (err != cudaSuccess) {
            set_cuda_err("cudaStreamWaitEvent cross-stream", err);
            return FOVEA_KV_COMPASS_ERR_CUDA;
        }
    }
    return FOVEA_KV_COMPASS_OK;
}

/* Publish all zero-inits and dirty host mirrors strictly on cs->own_stream,
 * record ev_mirror_ready, and make target_stream explicitly wait on it before
 * any kernel consumes those buffers (zero default-stream dependency). */
int32_t sync_dirty_mirrors(fovea_kv_compass_t *ctx, cudaStream_t target_stream) {
    auto *cs = ctx->cuda;
    if (!cs->cuda_dirty_init && !ctx->cuda_dirty_wpk &&
        !ctx->cuda_dirty_lm && !ctx->cuda_dirty_hub && !ctx->cuda_dirty_ema) {
        return FOVEA_KV_COMPASS_OK;
    }
    const int32_t wrc = fovea_compass_cuda_wait(ctx, nullptr);
    if (wrc != FOVEA_KV_COMPASS_OK) return wrc;

    cs->stream_dirty     = 1;
    cs->has_ev_done      = 0;
    cs->last_eval_stream = cs->own_stream;

    cudaError_t err;
    if (cs->cuda_dirty_init) {
        if ((err = cudaMemsetAsync(cs->d_retire_cnt, 0, sizeof(uint32_t), cs->own_stream)) != cudaSuccess) {
            set_cuda_err("init d_retire_cnt", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        if ((err = cudaMemsetAsync(cs->d_hit, 0, sizeof(fovea_kv_compass_hit_t), cs->own_stream)) != cudaSuccess) {
            set_cuda_err("init d_hit", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        cs->cuda_dirty_init = 0;
    }
    if (ctx->cuda_dirty_wpk) {
        const size_t wpk_b  = static_cast<size_t>(ctx->proj_dim) * static_cast<size_t>(ctx->hidden_dim) * sizeof(__half);
        const size_t bias_b = static_cast<size_t>(ctx->proj_dim) * sizeof(float);
        if ((err = cudaMemcpyAsync(cs->d_wpk, ctx->h_wpk, wpk_b, cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
            set_cuda_err("sync d_wpk", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        if ((err = cudaMemcpyAsync(cs->d_bias, ctx->h_bias, bias_b, cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
            set_cuda_err("sync d_bias", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        ctx->cuda_dirty_wpk = 0;
    }
    if (ctx->cuda_dirty_lm) {
        const size_t lm_b    = static_cast<size_t>(ctx->max_landmarks) * static_cast<size_t>(ctx->proj_dim) * sizeof(__half);
        const size_t ids_b   = static_cast<size_t>(ctx->max_landmarks) * sizeof(uint32_t);
        const size_t kinds_b = static_cast<size_t>(ctx->max_landmarks) * sizeof(uint8_t);
        if ((err = cudaMemcpyAsync(cs->d_landmarks, ctx->h_landmarks, lm_b, cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
            set_cuda_err("sync d_landmarks", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        if ((err = cudaMemcpyAsync(cs->d_ids, ctx->h_ids, ids_b, cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
            set_cuda_err("sync d_ids", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        if ((err = cudaMemcpyAsync(cs->d_kinds, ctx->h_kinds, kinds_b, cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
            set_cuda_err("sync d_kinds", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        ctx->cuda_dirty_lm = 0;
    }
    if (ctx->cuda_dirty_hub) {
        const size_t hub_b = static_cast<size_t>(ctx->max_landmarks) * sizeof(float);
        if ((err = cudaMemcpyAsync(cs->d_hub_bias, ctx->h_hub_bias, hub_b, cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
            set_cuda_err("sync d_hub_bias", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        ctx->cuda_dirty_hub = 0;
    }
    if (ctx->cuda_dirty_ema) {
        const size_t ema_b = static_cast<size_t>(ctx->proj_dim) * sizeof(float);
        if ((err = cudaMemcpyAsync(cs->d_ema_z, ctx->h_ema_z, ema_b, cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
            set_cuda_err("sync d_ema_z", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        if ((err = cudaMemcpyAsync(cs->d_ema_init, &ctx->h_ema_init, sizeof(int32_t), cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
            set_cuda_err("sync d_ema_init", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        ctx->cuda_dirty_ema = 0;
    }
    if ((err = cudaEventRecord(cs->ev_mirror_ready, cs->own_stream)) != cudaSuccess) {
        set_cuda_err("cudaEventRecord ev_mirror_ready", err); return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    if (target_stream != cs->own_stream) {
        if ((err = cudaStreamWaitEvent(target_stream, cs->ev_mirror_ready, 0u)) != cudaSuccess) {
            set_cuda_err("cudaStreamWaitEvent ev_mirror_ready", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
    }
    cs->stream_dirty = 0;
    return FOVEA_KV_COMPASS_OK;
}

} /* namespace */

extern "C" {

void fovea_compass_cuda_destroy(fovea_kv_compass_t *ctx) {
    if (!ctx || !ctx->cuda) return;
    auto *cs = ctx->cuda;
    if (cs->stream_dirty && cs->last_eval_stream) {
        (void)cudaStreamSynchronize(cs->last_eval_stream);
        cs->stream_dirty = 0;
    } else if (cs->has_ev_done && cs->ev_done) {
        (void)cudaEventSynchronize(cs->ev_done);
    }
    if (cs->own_stream) (void)cudaStreamSynchronize(cs->own_stream);
    cs->pending_dst_host     = nullptr;
    cs->pending_hit_enqueued = false;
    if (cs->ev_mirror_ready) (void)cudaEventDestroy(cs->ev_mirror_ready);
    if (cs->ev_done) (void)cudaEventDestroy(cs->ev_done);
    if (cs->ev_read_done) (void)cudaEventDestroy(cs->ev_read_done);
    if (cs->own_stream) (void)cudaStreamDestroy(cs->own_stream);
    if (cs->h_pinned) (void)cudaFreeHost(cs->h_pinned);
    if (cs->d_hit) (void)cudaFree(cs->d_hit);
    if (cs->d_retire_cnt) (void)cudaFree(cs->d_retire_cnt);
    if (cs->d_partials) (void)cudaFree(cs->d_partials);
    if (cs->d_h_snap_f16) (void)cudaFree(cs->d_h_snap_f16);
    if (cs->d_h_scratch) (void)cudaFree(cs->d_h_scratch);
    if (cs->d_z_norm) (void)cudaFree(cs->d_z_norm);
    if (cs->d_z_raw) (void)cudaFree(cs->d_z_raw);
    if (cs->d_ema_init) (void)cudaFree(cs->d_ema_init);
    if (cs->d_ema_z) (void)cudaFree(cs->d_ema_z);
    if (cs->d_hub_bias) (void)cudaFree(cs->d_hub_bias);
    if (cs->d_kinds) (void)cudaFree(cs->d_kinds);
    if (cs->d_ids) (void)cudaFree(cs->d_ids);
    if (cs->d_landmarks) (void)cudaFree(cs->d_landmarks);
    if (cs->d_bias) (void)cudaFree(cs->d_bias);
    if (cs->d_wpk) (void)cudaFree(cs->d_wpk);
    delete cs;
    ctx->cuda = nullptr;
}

size_t fovea_compass_cuda_vram_bytes(const fovea_kv_compass_t *ctx) {
    return (ctx && ctx->cuda) ? ctx->cuda->vram_bytes : 0u;
}

void fovea_compass_cuda_clear_pending_host(fovea_kv_compass_t *ctx) {
    if (!ctx || !ctx->cuda) return;
    ctx->cuda->pending_dst_host     = nullptr;
    ctx->cuda->pending_hit_enqueued = false;
}

int32_t fovea_compass_cuda_wait(fovea_kv_compass_t *ctx, fovea_kv_compass_hit_t *h_out_pinned) {
    auto *cs = ctx->cuda;
    if (!cs) return FOVEA_KV_COMPASS_OK;
    if (cs->stream_dirty && cs->last_eval_stream) {
        const cudaError_t err = cudaStreamSynchronize(cs->last_eval_stream);
        if (err != cudaSuccess) {
            cs->pending_dst_host     = nullptr;
            cs->pending_hit_enqueued = false;
            ctx->last_hit_valid      = 0;
            set_cuda_err("wait dirty stream sync", err);
            return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        cs->stream_dirty  = 0;
        cs->pending_async = 0;
        cs->has_ev_done   = 0;
    } else if (cs->has_ev_done && cs->ev_done) {
        const cudaError_t err = cudaEventSynchronize(cs->ev_done);
        if (err != cudaSuccess) {
            cs->stream_dirty         = 1;
            cs->pending_dst_host     = nullptr;
            cs->pending_hit_enqueued = false;
            ctx->last_hit_valid      = 0;
            set_cuda_err("wait cudaEventSynchronize", err);
            return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        cs->pending_async = 0;
        cs->has_ev_done   = 0;
    }
    if (cs->pending_hit_enqueued && cs->pending_dst_host) {
        /* Transfer was enqueued AND stream/event drain succeeded: copy ONCE into owned storage. */
        fovea_kv_compass_hit_t *src = cs->pending_dst_host;
        cs->pending_dst_host     = nullptr;
        cs->pending_hit_enqueued = false;
        std::memcpy(&ctx->last_hit, src, sizeof(fovea_kv_compass_hit_t));
        ctx->last_hit_valid = 1;
    } else {
        cs->pending_dst_host     = nullptr;
        cs->pending_hit_enqueued = false;
    }
    if (h_out_pinned) {
        if (!ctx->last_hit_valid) {
            fovea_compass_internal_set_err("no completed compass hit available");
            return FOVEA_KV_COMPASS_ERR_STATE;
        }
        std::memcpy(h_out_pinned, &ctx->last_hit, sizeof(fovea_kv_compass_hit_t));
    }
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_compass_cuda_reset_ema(fovea_kv_compass_t *ctx, void *cuda_stream_opt) {
    auto *cs = ctx->cuda;
    if (cs->pending_hit_enqueued && cs->pending_dst_host) {
        const int32_t wrc = fovea_compass_cuda_wait(ctx, nullptr);
        if (wrc != FOVEA_KV_COMPASS_OK) return wrc;
    }
    cudaStream_t stream = cuda_stream_opt ? static_cast<cudaStream_t>(cuda_stream_opt) : cs->own_stream;
    const int32_t rc = order_after_prior(ctx, stream);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;

    cs->stream_dirty         = 1;
    cs->has_ev_done          = 0;
    cs->pending_dst_host     = nullptr;
    cs->pending_hit_enqueued = false;
    cs->last_eval_stream     = stream;

    cudaError_t err;
    if ((err = cudaMemsetAsync(cs->d_ema_init, 0, sizeof(int32_t), stream)) != cudaSuccess) {
        set_cuda_err("reset_ema d_ema_init", err); return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    if ((err = cudaMemsetAsync(cs->d_ema_z, 0, static_cast<size_t>(ctx->proj_dim) * sizeof(float), stream)) != cudaSuccess) {
        set_cuda_err("reset_ema d_ema_z", err); return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    if ((err = cudaEventRecord(cs->ev_done, stream)) != cudaSuccess) {
        set_cuda_err("reset_ema ev_done", err); return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    cs->stream_dirty  = 0;
    cs->has_ev_done   = 1;
    cs->pending_async = 1;
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_compass_cuda_sync_slot(fovea_kv_compass_t *ctx, int32_t slot) {
    auto *cs = ctx->cuda;
    cs->stream_dirty     = 1;
    cs->has_ev_done      = 0;
    cs->last_eval_stream = cs->own_stream;

    auto fail_slot = [&](const char *where, cudaError_t e) -> int32_t {
        ctx->cuda_dirty_lm  = 1;
        ctx->cuda_dirty_hub = 1;
        set_cuda_err(where, e);
        return FOVEA_KV_COMPASS_ERR_CUDA;
    };

    const size_t row_b = static_cast<size_t>(ctx->proj_dim) * sizeof(__half);
    const uint16_t *src_vec = ctx->h_landmarks + static_cast<size_t>(slot) * static_cast<size_t>(ctx->proj_dim);
    __half *dst_vec = cs->d_landmarks + static_cast<size_t>(slot) * static_cast<size_t>(ctx->proj_dim);
    cudaError_t err;
    if ((err = cudaMemcpyAsync(dst_vec, src_vec, row_b, cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
        return fail_slot("update_slot vec", err);
    }
    if ((err = cudaMemcpyAsync(cs->d_ids + slot, &ctx->h_ids[slot], sizeof(uint32_t), cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
        return fail_slot("update_slot id", err);
    }
    if ((err = cudaMemcpyAsync(cs->d_kinds + slot, &ctx->h_kinds[slot], sizeof(uint8_t), cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
        return fail_slot("update_slot kind", err);
    }
    if ((err = cudaMemcpyAsync(cs->d_hub_bias + slot, &ctx->h_hub_bias[slot], sizeof(float), cudaMemcpyHostToDevice, cs->own_stream)) != cudaSuccess) {
        return fail_slot("update_slot hub_bias", err);
    }
    if ((err = cudaStreamSynchronize(cs->own_stream)) != cudaSuccess) {
        return fail_slot("update_slot sync", err);
    }
    cs->stream_dirty = 0;
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_compass_cuda_sync_scalars(fovea_kv_compass_t *ctx) {
    (void)ctx;
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_compass_cuda_eval_device_ptr(
    fovea_kv_compass_t *ctx, const void *d_hidden, int32_t is_f16,
    int32_t n_rows, size_t row_stride_bytes, int32_t pool_mode,
    void *cuda_stream, int32_t sync_mode, fovea_kv_compass_hit_t *h_out_pinned) {
    if (!ctx || !d_hidden || n_rows <= 0) {
        fovea_compass_internal_set_err("invalid eval_device_ptr args");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (!ctx->wpk_loaded) {
        fovea_compass_internal_set_err("W_PK not loaded");
        return FOVEA_KV_COMPASS_ERR_STATE;
    }
    if (is_f16 != 0 && is_f16 != 1) {
        fovea_compass_internal_set_err("invalid is_f16 flag");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (sync_mode != FOVEA_KV_COMPASS_ASYNC_NONBLOCKING && sync_mode != FOVEA_KV_COMPASS_SYNC_IMMEDIATE) {
        fovea_compass_internal_set_err("invalid sync_mode");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (pool_mode != FOVEA_KV_COMPASS_POOL_LAST_ROW && pool_mode != FOVEA_KV_COMPASS_POOL_MEAN_ALL) {
        fovea_compass_internal_set_err("invalid pool_mode");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    const size_t elem_b = is_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t vec_b  = static_cast<size_t>(ctx->hidden_dim) * elem_b;
    if (row_stride_bytes != 0u && (row_stride_bytes < vec_b || (row_stride_bytes % elem_b) != 0u)) {
        fovea_compass_internal_set_err("row_stride_bytes must be >= dense row width and element-aligned");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    const size_t stride = (row_stride_bytes > 0u) ? row_stride_bytes : vec_b;

    int32_t rc = ensure_cuda_init(ctx);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;

    auto *cs = ctx->cuda;
    const bool caller_owns_stream = (cuda_stream != nullptr);
    cudaStream_t stream = caller_owns_stream ? static_cast<cudaStream_t>(cuda_stream) : cs->own_stream;

    rc = sync_dirty_mirrors(ctx, stream);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;

    rc = order_after_prior(ctx, stream);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;

    const void *d_vec = d_hidden;
    int32_t vec_is_f16 = is_f16;
    cudaError_t err;
    ctx->last_hit_valid      = 0;
    cs->pending_dst_host     = nullptr;
    cs->pending_hit_enqueued = false;

    if (pool_mode == FOVEA_KV_COMPASS_POOL_MEAN_ALL && n_rows > 1) {
        const int blocks = (ctx->hidden_dim + 255) / 256;
        cs->stream_dirty     = 1;
        cs->has_ev_done      = 0;
        cs->last_eval_stream = stream;
        mean_pool_rows_kernel<<<blocks, 256, 0, stream>>>(
            d_hidden, is_f16, ctx->hidden_dim, n_rows, stride, cs->d_h_scratch);
        if ((err = cudaGetLastError()) != cudaSuccess) {
            set_cuda_err("mean_pool_rows_kernel", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        d_vec = cs->d_h_scratch;
        vec_is_f16 = 0;
        if (!caller_owns_stream && sync_mode == FOVEA_KV_COMPASS_ASYNC_NONBLOCKING) {
            if ((err = cudaEventRecord(cs->ev_read_done, stream)) != cudaSuccess) {
                set_cuda_err("ev_read_done record (mean)", err); return FOVEA_KV_COMPASS_ERR_CUDA;
            }
            if ((err = cudaEventSynchronize(cs->ev_read_done)) != cudaSuccess) {
                set_cuda_err("ev_read_done sync (mean)", err); return FOVEA_KV_COMPASS_ERR_CUDA;
            }
        }
    } else {
        if (n_rows > 1) {
            d_vec = static_cast<const uint8_t *>(d_hidden) + static_cast<size_t>(n_rows - 1) * stride;
        }
        if (!caller_owns_stream && sync_mode == FOVEA_KV_COMPASS_ASYNC_NONBLOCKING) {
            void *d_snap = is_f16 ? static_cast<void *>(cs->d_h_snap_f16) : static_cast<void *>(cs->d_h_scratch);
            cs->stream_dirty     = 1;
            cs->has_ev_done      = 0;
            cs->last_eval_stream = stream;
            if ((err = cudaMemcpyAsync(d_snap, d_vec, vec_b, cudaMemcpyDeviceToDevice, stream)) != cudaSuccess) {
                set_cuda_err("D2D snapshot", err); return FOVEA_KV_COMPASS_ERR_CUDA;
            }
            if ((err = cudaEventRecord(cs->ev_read_done, stream)) != cudaSuccess) {
                set_cuda_err("ev_read_done record", err); return FOVEA_KV_COMPASS_ERR_CUDA;
            }
            if ((err = cudaEventSynchronize(cs->ev_read_done)) != cudaSuccess) {
                set_cuda_err("ev_read_done sync", err); return FOVEA_KV_COMPASS_ERR_CUDA;
            }
            d_vec = d_snap;
        }
    }

    const uint64_t next_seq = ++ctx->seq;
    /* Post-launch partial-failure tracking: mark stream dirty & invalidate ev_done BEFORE launch checks. */
    cs->stream_dirty     = 1;
    cs->has_ev_done      = 0;
    cs->last_eval_stream = stream;

    err = launch_compass(
        d_vec, vec_is_f16,
        cs->d_wpk, cs->d_bias,
        cs->d_landmarks, cs->d_ids, cs->d_kinds,
        cs->d_hub_bias, ctx->lambda_hub,
        ctx->ema_alpha, cs->d_ema_z, cs->d_ema_init,
        ctx->hidden_dim, ctx->proj_dim, ctx->n_active,
        next_seq, ctx->kernel_mode,
        cs->d_z_raw, cs->d_z_norm, cs->d_partials,
        cs->d_retire_cnt, cs->d_hit, stream);

    if (err != cudaSuccess) {
        set_cuda_err("launch_compass", err); return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    ctx->ema_on_device = 1;

    fovea_kv_compass_hit_t *dst_host = h_out_pinned ? h_out_pinned : cs->h_pinned;
    if ((err = cudaMemcpyAsync(dst_host, cs->d_hit, sizeof(fovea_kv_compass_hit_t),
                               cudaMemcpyDeviceToHost, stream)) != cudaSuccess) {
        /* Keep pending_dst_host == nullptr and pending_hit_enqueued == false;
         * stream_dirty stays 1 so subsequent drains cannot publish an uncopied hit. */
        set_cuda_err("D2H hit", err); return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    if ((err = cudaEventRecord(cs->ev_done, stream)) != cudaSuccess) {
        set_cuda_err("cudaEventRecord done", err); return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    cs->pending_dst_host     = dst_host;
    cs->pending_hit_enqueued = true;
    cs->stream_dirty         = 0;
    cs->has_ev_done          = 1;

    if (sync_mode == FOVEA_KV_COMPASS_SYNC_IMMEDIATE) {
        if ((err = cudaEventSynchronize(cs->ev_done)) != cudaSuccess) {
            cs->stream_dirty         = 1;
            cs->has_ev_done          = 0;
            cs->pending_dst_host     = nullptr;
            cs->pending_hit_enqueued = false;
            ctx->last_hit_valid      = 0;
            set_cuda_err("cudaEventSynchronize done", err); return FOVEA_KV_COMPASS_ERR_CUDA;
        }
        cs->pending_async        = 0;
        cs->has_ev_done          = 0;
        cs->pending_dst_host     = nullptr;
        cs->pending_hit_enqueued = false;
        std::memcpy(&ctx->last_hit, dst_host, sizeof(fovea_kv_compass_hit_t));
        ctx->last_hit_valid      = 1;
    } else {
        cs->pending_async = 1;
    }
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_compass_cuda_pull_z(fovea_kv_compass_t *ctx, float *h_z_out) {
    const int32_t rc = fovea_compass_cuda_wait(ctx, nullptr);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;
    const cudaError_t err = cudaMemcpy(h_z_out, ctx->cuda->d_z_norm,
                                       static_cast<size_t>(ctx->proj_dim) * sizeof(float),
                                       cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        set_cuda_err("pull_z D2H", err);
        return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_compass_cuda_pull_ema(fovea_kv_compass_t *ctx) {
    const int32_t rc = fovea_compass_cuda_wait(ctx, nullptr);
    if (rc != FOVEA_KV_COMPASS_OK) return rc;
    cudaError_t err;
    if ((err = cudaMemcpy(ctx->h_ema_z, ctx->cuda->d_ema_z,
                          static_cast<size_t>(ctx->proj_dim) * sizeof(float),
                          cudaMemcpyDeviceToHost)) != cudaSuccess) {
        set_cuda_err("pull_ema d_ema_z", err); return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    if ((err = cudaMemcpy(&ctx->h_ema_init, ctx->cuda->d_ema_init,
                          sizeof(int32_t), cudaMemcpyDeviceToHost)) != cudaSuccess) {
        set_cuda_err("pull_ema d_ema_init", err); return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_compass_cuda_alloc_pinned_hit(fovea_kv_compass_hit_t **out_ptr) {
    if (!out_ptr) {
        fovea_compass_internal_set_err("null out_ptr in alloc_pinned_hit");
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    fovea_kv_compass_hit_t *p = nullptr;
    const cudaError_t err = cudaHostAlloc(&p, sizeof(fovea_kv_compass_hit_t), cudaHostAllocDefault);
    if (err != cudaSuccess) {
        set_cuda_err("cudaHostAlloc", err);
        return FOVEA_KV_COMPASS_ERR_CUDA;
    }
    std::memset(p, 0, sizeof(fovea_kv_compass_hit_t));
    *out_ptr = p;
    return FOVEA_KV_COMPASS_OK;
}

void fovea_compass_cuda_free_pinned_hit(fovea_kv_compass_hit_t *ptr) {
    if (ptr) (void)cudaFreeHost(ptr);
}

} /* extern "C" */
