/* SPDX-License-Identifier: MIT
 * Live GPU Stage 2 verification harness for Fovea W_PK Compass (sm_89, RTX 4050).
 *
 * Checks:
 *   A. Device-ptr GPU vs CPU parity (N=1024, D=2560, P=256, 96 queries x 1024 slots):
 *      - Raw (alpha=1.0, lambda=0.0) and EMA+TOPIC-only CSLS (alpha=0.15, lambda=1.0)
 *      - Both two-kernel (mode=1) and fused-single (mode=2) paths, FP16 and FP32 inputs
 *      - Poisoned hub_bias on non-TOPIC slots + slot kind-transition clearing
 *      - Host eval_host after GPU eval pulls device EMA state consistently
 *   B. Unwaited 2-stream cross-stream ordering stress:
 *      - 32/32 raw + 32/32 EMA+CSLS back-to-back on alternating streams without caller waits
 *      - Mid-flight slot mutation visible on next cross-stream eval
 *   C. Live model attachment parity + Auto Flash Attention check (OCC-4B-Q6_K, l_out-10):
 *      - enable_taps=false; verifies completed GGML_OP_FLASH_ATTN_EXT > 0 (all GPU) and
 *        GGML_OP_SOFT_MAX == 0
 *      - Deterministic greedy decode (8 prompts x 64 tokens by default) comparing unattached
 *        vs Compass-attached (N=1024, EMA+CSLS, ASYNC_NONBLOCKING): 0.000000 max abs logit
 *        diff across every decode step + 100% identical token IDs
 *   D. Interleaved ABBA decode throughput benchmark (N=1024, EMA+CSLS, ASYNC_NONBLOCKING):
 *      - Paired clean vs Compass-attached steady-state decode tok/s and % overhead
 *
 * Strictly zero <assert.h>, abort(), or fork().
 */
#include "fovea_kv.h"
#include "fovea_kv_compass.h"
#include <llama.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

#define CUDA_CHECK(expr)                                                                      \
    do {                                                                                      \
        const cudaError_t _e = (expr);                                                        \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s (%d)\n",                          \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_e), (int)_e);         \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

namespace {

/* --- Graph-node observer (exact repo pattern from flash_test.cpp) --- */
ggml_backend_sched_eval_callback g_orig_cb = nullptr;
bool     g_sample_ops   = false;
uint64_t g_flash_ops    = 0;
uint64_t g_gpu_flash    = 0;
uint64_t g_softmax_ops  = 0;

bool observe_ops(struct ggml_tensor *t, bool ask, void *user_data) {
    if (g_sample_ops && t && (t->op == GGML_OP_FLASH_ATTN_EXT || t->op == GGML_OP_SOFT_MAX)) {
        if (!ask) {
            if (t->op == GGML_OP_FLASH_ATTN_EXT) {
                ++g_flash_ops;
                auto buft = ggml_backend_buffer_get_type(t->buffer);
                auto dev  = ggml_backend_buft_get_device(buft);
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    ++g_gpu_flash;
                }
            } else {
                ++g_softmax_ops;
            }
        }
        if (g_orig_cb) g_orig_cb(t, ask, user_data);
        return true;
    }
    return g_orig_cb && g_orig_cb(t, ask, user_data);
}

/* --- Deterministic PRNG --- */
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next_f32() {
        return static_cast<float>(static_cast<double>(next_u64() >> 40) /
                                  static_cast<double>(1ULL << 24)) * 2.0f - 1.0f;
    }
};

uint16_t f32_to_f16(float f) {
    const __half_raw hr = __float2half_rn(f);
    return hr.x;
}

float f16_to_f32(uint16_t u) {
    __half_raw hr;
    hr.x = u;
    return __half2float(hr);
}

void normalize_row(std::vector<float> &v, size_t off, size_t len) {
    double n2 = 0.0;
    for (size_t i = 0; i < len; ++i) n2 += static_cast<double>(v[off + i]) * v[off + i];
    const float inv = (n2 > 1e-30) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
    for (size_t i = 0; i < len; ++i) v[off + i] *= inv;
}

float cosine_err(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    if (den <= 1e-30) return 0.0f;
    return static_cast<float>(std::fabs(1.0 - dot / den));
}

struct FieldFixture {
    int32_t D = 2560;
    int32_t P = 256;
    int32_t N = 1024;
    std::vector<uint16_t> wpk_f16;
    std::vector<float>    bias_f32;
    std::vector<uint16_t> lms_f16;
    std::vector<uint32_t> ids;
    std::vector<uint8_t>  kinds;
    std::vector<float>    hub_bias;

    void build(int32_t d_in, int32_t p_in, int32_t n_in, uint64_t seed) {
        D = d_in; P = p_in; N = n_in;
        SplitMix64 rng(seed);
        wpk_f16.resize(static_cast<size_t>(P) * static_cast<size_t>(D));
        bias_f32.resize(static_cast<size_t>(P));
        for (int32_t k = 0; k < P; ++k) {
            std::vector<float> row(static_cast<size_t>(D));
            for (int32_t d = 0; d < D; ++d) row[d] = rng.next_f32() * 0.05f;
            normalize_row(row, 0, static_cast<size_t>(D));
            for (int32_t d = 0; d < D; ++d) wpk_f16[static_cast<size_t>(k) * D + d] = f32_to_f16(row[d]);
            bias_f32[k] = rng.next_f32() * 0.03f;
        }
        lms_f16.resize(static_cast<size_t>(N) * static_cast<size_t>(P));
        ids.resize(static_cast<size_t>(N));
        kinds.resize(static_cast<size_t>(N));
        hub_bias.resize(static_cast<size_t>(N));
        for (int32_t i = 0; i < N; ++i) {
            std::vector<float> row(static_cast<size_t>(P));
            for (int32_t k = 0; k < P; ++k) row[k] = rng.next_f32();
            normalize_row(row, 0, static_cast<size_t>(P));
            for (int32_t k = 0; k < P; ++k) lms_f16[static_cast<size_t>(i) * P + k] = f32_to_f16(row[k]);
            ids[i] = static_cast<uint32_t>(1000 + i);
            /* Mix all kinds; poison non-TOPIC hub_bias aggressively to prove masking! */
            const int mod = i % 16;
            if (mod == 15 && i >= 64) {
                kinds[i]    = FOVEA_KV_LM_EMPTY;
                ids[i]      = (i % 32 == 15) ? FOVEA_KV_COMPASS_INVALID_ID : ids[i];
                hub_bias[i] = 10.0f;
            } else if (mod < 4) {
                kinds[i]    = FOVEA_KV_LM_ACTION;
                hub_bias[i] = 5.0f;
            } else if (mod < 8) {
                kinds[i]    = FOVEA_KV_LM_MOUNTED;
                hub_bias[i] = 5.0f;
            } else if (mod < 12) {
                kinds[i]    = FOVEA_KV_LM_TOPIC;
                hub_bias[i] = std::fabs(rng.next_f32()) * 0.25f;
            } else {
                kinds[i]    = FOVEA_KV_LM_DISTRACTOR;
                hub_bias[i] = 5.0f;
            }
        }
    }

    int load_into(fovea_kv_compass_t *c, float lambda_hub, float alpha) const {
        CHECK(fovea_kv_compass_load_wpk_f16(c, wpk_f16.data(), bias_f32.data()) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_upload_landmarks_f16(c, N, lms_f16.data(), ids.data(), kinds.data()) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_upload_hub_bias_f32(c, N, hub_bias.data(), lambda_hub) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_set_ema(c, alpha) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_reset_ema(c, nullptr) == FOVEA_KV_COMPASS_OK);
        return 0;
    }
};

void print_vram_usage(const char *tag) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const double used_mib  = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
        const double total_mib = static_cast<double>(total_b) / (1024.0 * 1024.0);
        std::printf("[VRAM %s] %.1f / %.1f MiB used\n", tag, used_mib, total_mib);
    }
}

/* Check A: 96 queries x 1024 slots GPU vs CPU parity (raw + EMA+CSLS, modes 1/2, F16/F32). */
int run_check_a() {
    constexpr int32_t D = 2560, P = 256, N = 1024, Q = 96;
    FieldFixture fx;
    fx.build(D, P, N, 0xC0FFEE240ULL);

    SplitMix64 rng(0x123456789ABCDEF0ULL);
    std::vector<float>    q_f32(static_cast<size_t>(Q) * D);
    std::vector<uint16_t> q_f16(static_cast<size_t>(Q) * D);
    std::vector<float>    q_f16_as_f32(static_cast<size_t>(Q) * D);
    for (size_t i = 0; i < q_f32.size(); ++i) {
        const float v = rng.next_f32() * 1.5f;
        q_f32[i] = v;
        q_f16[i] = f32_to_f16(v);
        q_f16_as_f32[i] = f16_to_f32(q_f16[i]);
    }

    float    *d_qf32 = nullptr;
    uint16_t *d_qf16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qf32, q_f32.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qf16, q_f16.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_qf32, q_f32.data(), q_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qf16, q_f16.data(), q_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    fovea_kv_compass_hit_t *h_pin = nullptr;
    CHECK(fovea_kv_compass_alloc_pinned_hit(&h_pin) == FOVEA_KV_COMPASS_OK);

    struct Arm { const char *name; int32_t kmode; int32_t is_f16; float alpha; float lambda; };
    const Arm arms[] = {
        {"raw_two_f16",      1, 1, 1.0f,  0.0f},
        {"raw_two_f32",      1, 0, 1.0f,  0.0f},
        {"raw_fused_f16",    2, 1, 1.0f,  0.0f},
        {"ema_csls_two_f16", 1, 1, 0.15f, 1.0f},
        {"ema_csls_two_f32", 1, 0, 0.15f, 1.0f},
        {"ema_csls_fus_f16", 2, 1, 0.15f, 1.0f},
    };

    for (const auto &arm : arms) {
        fovea_kv_compass_t *c_cpu = fovea_kv_compass_create(D, P, N, 8);
        fovea_kv_compass_t *c_gpu = fovea_kv_compass_create(D, P, N, 8);
        CHECK(c_cpu && c_gpu);
        CHECK(fx.load_into(c_cpu, arm.lambda, arm.alpha) == 0);
        CHECK(fx.load_into(c_gpu, arm.lambda, arm.alpha) == 0);
        CHECK(fovea_kv_compass_set_kernel_mode(c_gpu, arm.kmode) == FOVEA_KV_COMPASS_OK);

        int top1_ok = 0, top8_ok = 0, chan_ok = 0;
        float max_cos_err = 0.0f, max_score_err = 0.0f;
        std::vector<float> z_cpu(P), z_gpu(P);

        for (int q = 0; q < Q; ++q) {
            const float *h_row = (arm.is_f16 ? q_f16_as_f32.data() : q_f32.data()) + static_cast<size_t>(q) * D;
            const void  *d_row = arm.is_f16
                ? static_cast<const void *>(d_qf16 + static_cast<size_t>(q) * D)
                : static_cast<const void *>(d_qf32 + static_cast<size_t>(q) * D);
            fovea_kv_compass_hit_t hc{}, hg{};
            CHECK(fovea_kv_compass_eval_host(c_cpu, h_row, 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hc) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_eval_device_ptr(c_gpu, d_row, arm.is_f16, 1,
                                                     FOVEA_KV_COMPASS_POOL_LAST_ROW, nullptr,
                                                     FOVEA_KV_COMPASS_SYNC_IMMEDIATE, h_pin) == FOVEA_KV_COMPASS_OK);
            std::memcpy(&hg, h_pin, sizeof(hg));
            CHECK(hg.seq == hc.seq && hg.n_active == static_cast<uint32_t>(N));
            CHECK(fovea_kv_compass_copy_last_z_f32(c_cpu, z_cpu.data()) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_copy_last_z_f32(c_gpu, z_gpu.data()) == FOVEA_KV_COMPASS_OK);
            max_cos_err = std::max(max_cos_err, cosine_err(z_cpu, z_gpu));

            bool t8 = true;
            for (uint32_t k = 0; k < FOVEA_KV_COMPASS_TOP_K; ++k) {
                CHECK(hg.top_kinds[k] != FOVEA_KV_LM_EMPTY);
                CHECK(hg.top_ids[k] != FOVEA_KV_COMPASS_INVALID_ID);
                if (hg.top_ids[k] != hc.top_ids[k] || hg.top_kinds[k] != hc.top_kinds[k]) t8 = false;
                max_score_err = std::max(max_score_err, std::fabs(hg.top_scores[k] - hc.top_scores[k]));
            }
            if (hg.top_ids[0] == hc.top_ids[0]) ++top1_ok;
            if (t8) ++top8_ok;
            if (hg.action_id == hc.action_id && hg.mounted_id == hc.mounted_id && hg.topic_id == hc.topic_id) ++chan_ok;
            max_score_err = std::max(max_score_err, std::fabs(hg.action_score - hc.action_score));
            max_score_err = std::max(max_score_err, std::fabs(hg.mounted_score - hc.mounted_score));
            max_score_err = std::max(max_score_err, std::fabs(hg.topic_score - hc.topic_score));
            max_score_err = std::max(max_score_err, std::fabs(hg.topic_second_score - hc.topic_second_score));
        }

        /* Also verify eval_host after GPU eval pulls device EMA state consistently! */
        if (arm.alpha < 1.0f) {
            const float *h_last = (arm.is_f16 ? q_f16_as_f32.data() : q_f32.data());
            fovea_kv_compass_hit_t hc2{}, hg2{};
            CHECK(fovea_kv_compass_eval_host(c_cpu, h_last, 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hc2) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_eval_host(c_gpu, h_last, 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hg2) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_copy_last_z_f32(c_cpu, z_cpu.data()) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_copy_last_z_f32(c_gpu, z_gpu.data()) == FOVEA_KV_COMPASS_OK);
            max_cos_err = std::max(max_cos_err, cosine_err(z_cpu, z_gpu));
            CHECK(hg2.top_ids[0] == hc2.top_ids[0]);
        }

        std::printf("[Check A] %-17s cos_err=%.3e score_err=%.3e top1=%d/%d top8=%d/%d chan=%d/%d\n",
                    arm.name, max_cos_err, max_score_err, top1_ok, Q, top8_ok, Q, chan_ok, Q);
        CHECK(max_cos_err < 1e-3f);
        CHECK(max_score_err < 1e-3f);
        CHECK(top1_ok == Q);
        CHECK(top8_ok == Q);
        CHECK(chan_ok == Q);
        fovea_kv_compass_destroy(c_cpu);
        fovea_kv_compass_destroy(c_gpu);
    }

    /* Targeted GPU TOPIC-only hub_bias & kind-transition clearing test */
    {
        fovea_kv_compass_t *cc = fovea_kv_compass_create(4, 2, 8, 8);
        fovea_kv_compass_t *cg = fovea_kv_compass_create(4, 2, 8, 8);
        CHECK(cc && cg);
        const uint16_t wpk[8] = {f32_to_f16(1.0f), 0, 0, 0, 0, f32_to_f16(1.0f), 0, 0};
        const uint16_t lms[6] = {f32_to_f16(1.0f), 0, f32_to_f16(1.0f), 0, f32_to_f16(0.6f), f32_to_f16(0.8f)};
        const uint32_t ids[3] = {10u, 20u, 21u};
        const uint8_t  kds[3] = {FOVEA_KV_LM_ACTION, FOVEA_KV_LM_TOPIC, FOVEA_KV_LM_TOPIC};
        const float    hb[3]  = {0.8f, 0.5f, 0.0f};
        const float    hv[4]  = {1.0f, 0.0f, 0.0f, 0.0f};
        float *d_hv = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hv, sizeof(hv)));
        CUDA_CHECK(cudaMemcpy(d_hv, hv, sizeof(hv), cudaMemcpyHostToDevice));
        for (auto *cx : {cc, cg}) {
            CHECK(fovea_kv_compass_load_wpk_f16(cx, wpk, nullptr) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_upload_landmarks_f16(cx, 3, lms, ids, kds) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_upload_hub_bias_f32(cx, 3, hb, 1.0f) == FOVEA_KV_COMPASS_OK);
        }
        fovea_kv_compass_hit_t hc{}, hg{};
        CHECK(fovea_kv_compass_eval_host(cc, hv, 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hc) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_eval_device_ptr(cg, d_hv, 0, 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, nullptr,
                                                 FOVEA_KV_COMPASS_SYNC_IMMEDIATE, h_pin) == FOVEA_KV_COMPASS_OK);
        std::memcpy(&hg, h_pin, sizeof(hg));
        CHECK(hg.action_id == 10u && std::fabs(hg.action_score - 1.0f) < 1e-4f);
        CHECK(hg.topic_id == 21u && std::fabs(hg.topic_score - 0.6f) < 1e-3f);
        /* Transition slot 1 TOPIC -> ACTION -> TOPIC must zero hub_bias[1] on GPU too! */
        for (auto *cx : {cc, cg}) {
            CHECK(fovea_kv_compass_update_slot_f16(cx, 1, 20u, FOVEA_KV_LM_ACTION, lms + 2) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_update_slot_f16(cx, 1, 20u, FOVEA_KV_LM_TOPIC, lms + 2) == FOVEA_KV_COMPASS_OK);
        }
        CHECK(fovea_kv_compass_eval_device_ptr(cg, d_hv, 0, 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, nullptr,
                                                 FOVEA_KV_COMPASS_SYNC_IMMEDIATE, h_pin) == FOVEA_KV_COMPASS_OK);
        std::memcpy(&hg, h_pin, sizeof(hg));
        CHECK(hg.topic_id == 20u && std::fabs(hg.topic_score - 1.0f) < 1e-4f);
        CUDA_CHECK(cudaFree(d_hv));
        fovea_kv_compass_destroy(cc);
        fovea_kv_compass_destroy(cg);
        std::printf("[Check A] slot_kind_transition_hub_clear PASS\n");
    }

    fovea_kv_compass_free_pinned_hit(h_pin);
    CUDA_CHECK(cudaFree(d_qf32));
    CUDA_CHECK(cudaFree(d_qf16));
    return 0;
}

/* Check B: Unwaited 2-stream cross-stream ordering stress (32/32 raw + 32/32 EMA+CSLS). */
int run_check_b() {
    constexpr int32_t D = 2560, P = 256, N = 1024, PAIRS = 32;
    FieldFixture fx;
    fx.build(D, P, N, 0xBEEF2402ULL);

    SplitMix64 rng(0x55AA112233445566ULL);
    std::vector<uint16_t> q_f16(static_cast<size_t>(PAIRS * 2) * D);
    std::vector<float>    q_ref(static_cast<size_t>(PAIRS * 2) * D);
    for (size_t i = 0; i < q_f16.size(); ++i) {
        q_f16[i] = f32_to_f16(rng.next_f32() * 1.5f);
        q_ref[i] = f16_to_f32(q_f16[i]);
    }
    uint16_t *d_q = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_f16.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_q, q_f16.data(), q_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    cudaStream_t sA = nullptr, sB = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&sA, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&sB, cudaStreamNonBlocking));

    fovea_kv_compass_hit_t *pA = nullptr, *pB = nullptr;
    CHECK(fovea_kv_compass_alloc_pinned_hit(&pA) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_alloc_pinned_hit(&pB) == FOVEA_KV_COMPASS_OK);

    struct Mode { const char *name; float alpha; float lambda; };
    const Mode modes[] = {
        {"raw_2stream",      1.0f,  0.0f},
        {"ema_csls_2stream", 0.15f, 1.0f},
    };
    for (const auto &m : modes) {
        fovea_kv_compass_t *c_cpu = fovea_kv_compass_create(D, P, N, 8);
        fovea_kv_compass_t *c_gpu = fovea_kv_compass_create(D, P, N, 8);
        CHECK(c_cpu && c_gpu);
        CHECK(fx.load_into(c_cpu, m.lambda, m.alpha) == 0);
        CHECK(fx.load_into(c_gpu, m.lambda, m.alpha) == 0);

        int pairs_ok = 0;
        float max_cos = 0.0f;
        std::vector<float> z_cpu(P), z_gpu(P);

        for (int p = 0; p < PAIRS; ++p) {
            const int iA = 2 * p, iB = 2 * p + 1;
            fovea_kv_compass_hit_t hcA{}, hcB{}, hgB{};
            CHECK(fovea_kv_compass_eval_host(c_cpu, q_ref.data() + static_cast<size_t>(iA) * D, 1,
                                             FOVEA_KV_COMPASS_POOL_LAST_ROW, &hcA) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_eval_host(c_cpu, q_ref.data() + static_cast<size_t>(iB) * D, 1,
                                             FOVEA_KV_COMPASS_POOL_LAST_ROW, &hcB) == FOVEA_KV_COMPASS_OK);

            /* Back-to-back unwaited async launches across distinct streams sA -> sB */
            CHECK(fovea_kv_compass_eval_device_ptr(c_gpu, d_q + static_cast<size_t>(iA) * D, 1, 1,
                                                     FOVEA_KV_COMPASS_POOL_LAST_ROW, sA,
                                                     FOVEA_KV_COMPASS_ASYNC_NONBLOCKING, pA) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_eval_device_ptr(c_gpu, d_q + static_cast<size_t>(iB) * D, 1, 1,
                                                     FOVEA_KV_COMPASS_POOL_LAST_ROW, sB,
                                                     FOVEA_KV_COMPASS_ASYNC_NONBLOCKING, pB) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_wait(c_gpu, &hgB) == FOVEA_KV_COMPASS_OK);
            fovea_kv_compass_hit_t hgA{};
            std::memcpy(&hgA, pA, sizeof(hgA));
            CHECK(fovea_kv_compass_copy_last_z_f32(c_cpu, z_cpu.data()) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_copy_last_z_f32(c_gpu, z_gpu.data()) == FOVEA_KV_COMPASS_OK);
            const float ce = cosine_err(z_cpu, z_gpu);
            max_cos = std::max(max_cos, ce);
            if (hgA.seq == hcA.seq && hgA.top_ids[0] == hcA.top_ids[0] &&
                hgB.seq == hcB.seq && hgB.top_ids[0] == hcB.top_ids[0] &&
                hgB.topic_id == hcB.topic_id && ce < 1e-3f) {
                ++pairs_ok;
            }
        }
        /* Extra unwaited full burst (all 64 steps with zero waits until the very end) */
        CHECK(fovea_kv_compass_reset_ema(c_cpu, nullptr) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_reset_ema(c_gpu, sA) == FOVEA_KV_COMPASS_OK);
        fovea_kv_compass_hit_t hc_end{}, hg_end{};
        for (int i = 0; i < PAIRS * 2; ++i) {
            cudaStream_t st = (i & 1) ? sB : sA;
            fovea_kv_compass_hit_t *dst = (i & 1) ? pB : pA;
            CHECK(fovea_kv_compass_eval_host(c_cpu, q_ref.data() + static_cast<size_t>(i) * D, 1,
                                             FOVEA_KV_COMPASS_POOL_LAST_ROW, &hc_end) == FOVEA_KV_COMPASS_OK);
            CHECK(fovea_kv_compass_eval_device_ptr(c_gpu, d_q + static_cast<size_t>(i) * D, 1, 1,
                                                     FOVEA_KV_COMPASS_POOL_LAST_ROW, st,
                                                     FOVEA_KV_COMPASS_ASYNC_NONBLOCKING, dst) == FOVEA_KV_COMPASS_OK);
        }
        CHECK(fovea_kv_compass_wait(c_gpu, &hg_end) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_copy_last_z_f32(c_cpu, z_cpu.data()) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_copy_last_z_f32(c_gpu, z_gpu.data()) == FOVEA_KV_COMPASS_OK);
        const float burst_cos = cosine_err(z_cpu, z_gpu);
        CHECK(hg_end.seq == hc_end.seq && hg_end.top_ids[0] == hc_end.top_ids[0] && burst_cos < 1e-3f);

        /* Mid-flight slot mutation visible on subsequent cross-stream eval */
        std::vector<uint16_t> new_vec(P);
        for (int32_t k = 0; k < P; ++k) new_vec[k] = f32_to_f16(z_cpu[k]);
        CHECK(fovea_kv_compass_eval_device_ptr(c_gpu, d_q, 1, 1,
                                                 FOVEA_KV_COMPASS_POOL_LAST_ROW, sA,
                                                 FOVEA_KV_COMPASS_ASYNC_NONBLOCKING, pA) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_update_slot_f16(c_cpu, 0, 99999u, FOVEA_KV_LM_ACTION, new_vec.data()) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_update_slot_f16(c_gpu, 0, 99999u, FOVEA_KV_LM_ACTION, new_vec.data()) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_eval_device_ptr(c_gpu, d_q, 1, 1,
                                                 FOVEA_KV_COMPASS_POOL_LAST_ROW, sB,
                                                 FOVEA_KV_COMPASS_ASYNC_NONBLOCKING, pB) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_wait(c_gpu, &hg_end) == FOVEA_KV_COMPASS_OK);
        fovea_kv_compass_hit_t hc_mf{};
        CHECK(fovea_kv_compass_eval_host(c_cpu, q_ref.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hc_mf) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_eval_host(c_cpu, q_ref.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hc_mf) == FOVEA_KV_COMPASS_OK);
        CHECK(hg_end.action_id == hc_mf.action_id && hg_end.top_ids[0] == hc_mf.top_ids[0]);

        std::printf("[Check B] %-17s pairs=%d/%d max_cos=%.3e burst_cos=%.3e midflight_slot=PASS\n",
                    m.name, pairs_ok, PAIRS, max_cos, burst_cos);
        CHECK(pairs_ok == PAIRS);
        fovea_kv_compass_destroy(c_cpu);
        fovea_kv_compass_destroy(c_gpu);
    }

    fovea_kv_compass_free_pinned_hit(pA);
    fovea_kv_compass_free_pinned_hit(pB);
    CUDA_CHECK(cudaStreamDestroy(sA));
    CUDA_CHECK(cudaStreamDestroy(sB));
    CUDA_CHECK(cudaFree(d_q));
    return 0;
}

/* Check C & D: Live model logit parity, Flash Attention confirmation, and ABBA throughput. */
int run_model_checks(const char *model_path, int32_t tap_layer, const char *label,
                     int n_prompts, int n_parity_toks, int n_bench_prompts, int n_bench_toks) {
    static const char *kPrompts[8] = {
        "Explain briefly why cache locality improves matrix multiplication throughput on modern GPUs:",
        "Write a concise summary of how a sliding window attention cache differs from a global cache:",
        "List three practical techniques for reducing memory bandwidth pressure during token decoding:",
        "Describe in clear technical prose how exponential moving averages smooth noisy vector streams:",
        "Outline the steps to validate numerical parity between two floating-point inference pipelines:",
        "Explain the purpose of a hubness-centering bias when ranking unit vectors by cosine similarity:",
        "Summarize why non-blocking CUDA streams require explicit event synchronization before buffer reuse:",
        "Describe how atomic rollback protects a multi-sequence KV pool against allocation failures:",
    };
    const std::string force_128 =
        "The quick brown fox jumps over the lazy dog near the quiet river bank while steady autumn winds "
        "carry dry leaves across the stone bridge and distant hills reflect the late afternoon sun. "
        "Engineers measure latency, throughput, memory bandwidth, cache residency, and numerical parity "
        "across repeated warm trials so every reported ratio rests on reproducible hardware evidence. "
        "Consistent ordering, clean resource cleanup, and strict bounds checking prevent silent drift "
        "during long autoregressive generation sessions across both pure attention and hybrid models. "
        "The quick brown fox jumps over the lazy dog near the quiet river bank while steady autumn winds "
        "carry dry leaves across the stone bridge and distant hills reflect the late afternoon sun.";

    fovea_kv_config_t cfg{};
    fovea_kv_config_default(&cfg);
    cfg.model_path = model_path;
    cfg.n_ctx = 1024;
    cfg.n_ubatch = 128;
    cfg.band1_pool_cap = 128;
    cfg.band1_max_slots = 4;
    cfg.ngl = 99;
    cfg.threads = 4;
    cfg.enable_taps = false;

    char err[512]{};
    fovea_kv_t *kv = nullptr;
    CHECK(fovea_kv_open(&cfg, &kv, err, sizeof(err)) == FOVEA_KV_OK);
    fovea_kv_model_info_t mi{};
    CHECK(fovea_kv_model_info(kv, &mi) == FOVEA_KV_OK);
    CHECK(mi.open_nvidia_fds > 0);
    if (tap_layer < 0) tap_layer = static_cast<int32_t>(mi.n_layer / 2u);
    CHECK(tap_layer >= 0 && static_cast<uint32_t>(tap_layer) < mi.n_layer);

    std::printf("[%s] opened n_layer=%u n_embd=%u vocab=%u tap_layer=%d open_nvidia_fds=%u\n",
                label, mi.n_layer, mi.n_embd, mi.vocab_size, tap_layer, mi.open_nvidia_fds);
    print_vram_usage(label);

    FieldFixture fx;
    fx.build(static_cast<int32_t>(mi.n_embd), 256, 1024, 0xF0BEA240ULL);
    fovea_kv_compass_t *comp = fovea_kv_compass_create(static_cast<int32_t>(mi.n_embd), 256, 1024, 8);
    CHECK(comp != nullptr);
    CHECK(fx.load_into(comp, 1.0f, 0.15f) == 0);

    /* Probe Flash Attention active with unattached handle AND Compass-attached handle */
    uint32_t kva = 0;
    auto probe_flash = [&](const char *arm, bool attached) -> int {
        g_flash_ops = 0; g_gpu_flash = 0; g_softmax_ops = 0;
        if (attached) {
            CHECK(fovea_kv_attach_compass(kv, comp, tap_layer, FOVEA_KV_COMPASS_POOL_LAST_ROW,
                                          FOVEA_KV_COMPASS_ASYNC_NONBLOCKING) == FOVEA_KV_OK);
        }
        CHECK(fovea_kv_stream_reset(kv) == FOVEA_KV_OK);
        CHECK(fovea_kv_stream_begin(kv, "Flash probe token", &kva) == FOVEA_KV_OK);
        g_sample_ops = true;
        uint32_t appended = 0;
        CHECK(fovea_kv_stream_append(kv, " check", &appended, &kva) == FOVEA_KV_OK);
        g_sample_ops = false;
        if (attached) {
            fovea_kv_compass_hit_t hit{};
            CHECK(fovea_kv_last_compass_hit(kv, &hit) == FOVEA_KV_OK);
            CHECK(hit.seq >= 1u && hit.n_active == 1024u);
            CHECK(fovea_kv_detach_compass(kv) == FOVEA_KV_OK);
        }
        std::printf("[Check C %s %s] FLASH_ATTN_EXT=%llu (gpu=%llu) SOFT_MAX=%llu\n",
                    label, arm,
                    static_cast<unsigned long long>(g_flash_ops),
                    static_cast<unsigned long long>(g_gpu_flash),
                    static_cast<unsigned long long>(g_softmax_ops));
        CHECK(g_flash_ops > 0 && g_gpu_flash == g_flash_ops && g_softmax_ops == 0);
        return 0;
    };
    CHECK(probe_flash("clean", false) == 0);
    CHECK(probe_flash("compass_attached", true) == 0);

    /* Check C: greedy decode full-vocab logit & token-ID parity (clean vs Compass-attached) */
    std::vector<std::vector<std::vector<float>>> ref_logits(static_cast<size_t>(n_prompts));
    std::vector<std::vector<int32_t>>            ref_tokens(static_cast<size_t>(n_prompts));
    std::vector<float> cur_logits(mi.vocab_size);
    size_t n_logits = 0;

    auto run_greedy_prompt = [&](int pi, bool capture_ref, float &max_err, int &tok_match, int &tok_total) -> int {
        CHECK(fovea_kv_stream_reset(kv) == FOVEA_KV_OK);
        CHECK(fovea_kv_stream_begin(kv, kPrompts[pi % 8], &kva) == FOVEA_KV_OK);
        if (capture_ref) {
            ref_logits[pi].clear();
            ref_tokens[pi].clear();
        }
        fovea_kv_gen_cfg_t gc{};
        fovea_kv_gen_cfg_default(&gc);
        gc.max_tokens = 1;
        gc.temperature = 0.0f;
        for (int t = 0; t < n_parity_toks; ++t) {
            CHECK(fovea_kv_get_logits(kv, cur_logits.data(), cur_logits.size(), &n_logits) == FOVEA_KV_OK);
            CHECK(n_logits == mi.vocab_size);
            if (capture_ref) {
                for (size_t v = 0; v < mi.vocab_size; ++v) CHECK(std::isfinite(cur_logits[v]));
                ref_logits[pi].push_back(cur_logits);
            } else {
                const auto &rl = ref_logits[pi][t];
                for (size_t v = 0; v < mi.vocab_size; ++v) {
                    CHECK(std::isfinite(cur_logits[v]) && std::isfinite(rl[v]));
                    const float d = std::fabs(cur_logits[v] - rl[v]);
                    if (d > max_err) max_err = d;
                }
            }
            fovea_kv_gen_result_t res{};
            CHECK(fovea_kv_stream_generate(kv, &gc, &res) == FOVEA_KV_OK);
            if (res.n_tokens == 0u) {
                fovea_kv_gen_result_free(&res);
                break;
            }
            const int32_t tok = res.token_ids[0];
            fovea_kv_gen_result_free(&res);
            if (capture_ref) {
                ref_tokens[pi].push_back(tok);
            } else {
                ++tok_total;
                if (t < static_cast<int>(ref_tokens[pi].size()) && tok == ref_tokens[pi][t]) ++tok_match;
            }
        }
        return 0;
    };

    float max_logit_err = 0.0f;
    int tok_match = 0, tok_total = 0;
    for (int pi = 0; pi < n_prompts; ++pi) {
        CHECK(run_greedy_prompt(pi, true, max_logit_err, tok_match, tok_total) == 0);
    }
    CHECK(fovea_kv_compass_reset_ema(comp, nullptr) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_attach_compass(kv, comp, tap_layer, FOVEA_KV_COMPASS_POOL_LAST_ROW,
                                  FOVEA_KV_COMPASS_ASYNC_NONBLOCKING) == FOVEA_KV_OK);
    for (int pi = 0; pi < n_prompts; ++pi) {
        CHECK(run_greedy_prompt(pi, false, max_logit_err, tok_match, tok_total) == 0);
        fovea_kv_compass_hit_t hit{};
        CHECK(fovea_kv_last_compass_hit(kv, &hit) == FOVEA_KV_OK);
        CHECK(hit.seq >= 1u && hit.n_active == 1024u);
    }
    CHECK(fovea_kv_detach_compass(kv) == FOVEA_KV_OK);
    std::printf("[Check C %s] %dx%d greedy parity: max_abs_logit_err=%.6f token_match=%d/%d\n",
                label, n_prompts, n_parity_toks, max_logit_err, tok_match, tok_total);
    CHECK(max_logit_err == 0.0f);
    CHECK(tok_match == tok_total && tok_total > 0);

    /* Check D: Interleaved ABBA paired decode throughput benchmark */
    if (n_bench_prompts > 0 && n_bench_toks > 0) {
        auto run_bench_pass = [&](bool attached, int pi, double &toks_out, double &ms_out) -> int {
            if (attached) {
                CHECK(fovea_kv_compass_reset_ema(comp, nullptr) == FOVEA_KV_COMPASS_OK);
                CHECK(fovea_kv_attach_compass(kv, comp, tap_layer, FOVEA_KV_COMPASS_POOL_LAST_ROW,
                                              FOVEA_KV_COMPASS_ASYNC_NONBLOCKING) == FOVEA_KV_OK);
            }
            CHECK(fovea_kv_stream_reset(kv) == FOVEA_KV_OK);
            CHECK(fovea_kv_stream_begin(kv, kPrompts[pi % 8], &kva) == FOVEA_KV_OK);
            fovea_kv_gen_cfg_t gc{};
            fovea_kv_gen_cfg_default(&gc);
            gc.max_tokens = static_cast<uint32_t>(n_bench_toks);
            gc.temperature = 0.0f;
            gc.force_text = force_128.c_str();
            fovea_kv_gen_result_t res{};
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(fovea_kv_stream_generate(kv, &gc, &res) == FOVEA_KV_OK);
            if (attached) {
                fovea_kv_compass_hit_t hit{};
                CHECK(fovea_kv_last_compass_hit(kv, &hit) == FOVEA_KV_OK);
            }
            const auto t1 = std::chrono::steady_clock::now();
            toks_out = static_cast<double>(res.n_tokens);
            ms_out   = std::chrono::duration<double, std::milli>(t1 - t0).count();
            fovea_kv_gen_result_free(&res);
            if (attached) {
                CHECK(fovea_kv_detach_compass(kv) == FOVEA_KV_OK);
            }
            return 0;
        };

        /* Warm up both arms */
        double wt = 0.0, wm = 0.0;
        CHECK(run_bench_pass(false, 0, wt, wm) == 0);
        CHECK(run_bench_pass(true, 0, wt, wm) == 0);

        double clean_tok = 0.0, clean_ms = 0.0, comp_tok = 0.0, comp_ms = 0.0;
        const bool abba[4] = {false, true, true, false};
        for (int r = 0; r < n_bench_prompts; ++r) {
            for (int k = 0; k < 4; ++k) {
                double tk = 0.0, ms = 0.0;
                CHECK(run_bench_pass(abba[k], r, tk, ms) == 0);
                if (abba[k]) { comp_tok += tk; comp_ms += ms; }
                else         { clean_tok += tk; clean_ms += ms; }
            }
        }
        const double clean_tps = clean_tok / (clean_ms / 1000.0);
        const double comp_tps  = comp_tok / (comp_ms / 1000.0);
        const double delta_pct = (comp_tps / clean_tps - 1.0) * 100.0;
        std::printf("[Check D %s] ABBA %dx%d(x2/arm): clean=%.4f tok/s (%.0f tok / %.2f ms) compass=%.4f tok/s (%.0f tok / %.2f ms) delta=%+.4f%%\n",
                    label, n_bench_prompts, n_bench_toks,
                    clean_tps, clean_tok, clean_ms, comp_tps, comp_tok, comp_ms, delta_pct);
        print_vram_usage(label);
    }

    fovea_kv_compass_destroy(comp);
    fovea_kv_close(kv);
    return 0;
}

} /* namespace */

extern "C" llama_context *llama_init_from_model(llama_model *model, llama_context_params cp) {
    using fn_t = llama_context *(*)(llama_model *, llama_context_params);
    static fn_t next = reinterpret_cast<fn_t>(dlsym(RTLD_NEXT, "llama_init_from_model"));
    if (!next) return nullptr;
    if (cp.cb_eval && cp.cb_eval_user_data != nullptr) {
        g_orig_cb = cp.cb_eval;
        cp.cb_eval = observe_ops;
    }
    return next(model, cp);
}

int main(int argc, char **argv) {
    int dev_count = 0;
    const cudaError_t derr = cudaGetDeviceCount(&dev_count);
    if (derr != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "SKIP compass_gpu_stage2_test: no CUDA device available (%s)\n",
                     cudaGetErrorString(derr));
        return 77;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== compass_gpu_stage2_test on %s (sm_%d%d, %.0f MiB) ===\n",
                prop.name, prop.major, prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0));

    const char *occ_model  = nullptr;
    const char *qwen_model = nullptr;
    int32_t occ_layer = 10;
    int n_prompts = 8, n_toks = 64, n_bench_prompts = 4, n_bench_toks = 128;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--occ-model") == 0 && i + 1 < argc) occ_model = argv[++i];
        else if (std::strcmp(argv[i], "--qwen-model") == 0 && i + 1 < argc) qwen_model = argv[++i];
        else if (std::strcmp(argv[i], "--occ-layer") == 0 && i + 1 < argc) occ_layer = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--parity-prompts") == 0 && i + 1 < argc) n_prompts = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--parity-toks") == 0 && i + 1 < argc) n_toks = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bench-prompts") == 0 && i + 1 < argc) n_bench_prompts = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bench-toks") == 0 && i + 1 < argc) n_bench_toks = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    CHECK(run_check_a() == 0);
    CHECK(run_check_b() == 0);
    if (qwen_model && qwen_model[0] != '\0') {
        CHECK(run_model_checks(qwen_model, -1, "Qwen3-0.6B", 2, 32, 0, 0) == 0);
    }
    if (occ_model && occ_model[0] != '\0') {
        CHECK(run_model_checks(occ_model, occ_layer, "OCC-4B", n_prompts, n_toks,
                               n_bench_prompts, n_bench_toks) == 0);
    }
    std::printf("PASS compass_gpu_stage2_test\n");
    return 0;
}
