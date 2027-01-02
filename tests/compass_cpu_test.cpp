/* SPDX-License-Identifier: MIT
 * CPU-only unit tests for Fovea Compass v2.4.0 (zero <assert.h> / abort() / CUDA runtime).
 */
#include "fovea_compass_internal.h"
#include "fovea_kv.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <limits>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);         \
            return 1;                                                            \
        }                                                                        \
    } while (0)

static_assert(sizeof(fovea_kv_compass_hit_t) == 120u, "hit struct must be 120 B");

namespace {

uint16_t f32_to_f16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) {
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

int32_t count_nvidia_fds() {
    int32_t count = 0;
    DIR *d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    while (struct dirent *ent = ::readdir(d)) {
        if (ent->d_name[0] == '.') continue;
        char path[128];
        const int ln = std::snprintf(path, sizeof(path), "/proc/self/fd/%s", ent->d_name);
        if (ln <= 0 || static_cast<size_t>(ln) >= sizeof(path)) continue;
        char tgt[256];
        const ssize_t n = ::readlink(path, tgt, sizeof(tgt) - 1);
        if (n > 0) {
            tgt[n] = '\0';
            if (std::strstr(tgt, "nvidia") != nullptr) ++count;
        }
    }
    ::closedir(d);
    return count;
}

std::vector<double> ref_project(
    const std::vector<uint16_t> &wpk,
    const std::vector<float> &bias,
    const std::vector<float> &h,
    int32_t D, int32_t P) {
    double hn2 = 0.0;
    for (int32_t d = 0; d < D; ++d) hn2 += static_cast<double>(h[d]) * static_cast<double>(h[d]);
    const double hinv = (std::sqrt(hn2) > 1e-20) ? (1.0 / std::sqrt(hn2)) : 0.0;
    std::vector<double> z(static_cast<size_t>(P), 0.0);
    double zn2 = 0.0;
    for (int32_t k = 0; k < P; ++k) {
        double acc = 0.0;
        for (int32_t d = 0; d < D; ++d) {
            acc += static_cast<double>(f16_to_f32(wpk[static_cast<size_t>(k) * D + d])) *
                   static_cast<double>(h[d]);
        }
        z[k] = acc * hinv + static_cast<double>(bias[k]);
        zn2 += z[k] * z[k];
    }
    const double zinv = (std::sqrt(zn2) > 1e-20) ? (1.0 / std::sqrt(zn2)) : 0.0;
    for (int32_t k = 0; k < P; ++k) z[k] *= zinv;
    return z;
}

} /* namespace */

int main() {
    CHECK(fovea_kv_compass_abi_version() == FOVEA_KV_COMPASS_ABI_VERSION);

    /* 1. Dimension rejection (including hidden_dim > 8192 smem safety cap) */
    CHECK(fovea_kv_compass_create(7, 4, 16, 8) == nullptr);     /* odd hidden_dim */
    CHECK(fovea_kv_compass_create(8, 3, 16, 8) == nullptr);     /* odd proj_dim */
    CHECK(fovea_kv_compass_create(8, 514, 16, 8) == nullptr);   /* proj_dim > 512 */
    CHECK(fovea_kv_compass_create(8194, 4, 16, 8) == nullptr);  /* > 8192 exceeds default 48 KiB smem */
    CHECK(fovea_kv_compass_create(8, 4, 0, 8) == nullptr);      /* max_landmarks == 0 */
    CHECK(fovea_kv_compass_create(8, 4, 16, 4) == nullptr);     /* top_k != 8 */
    CHECK(fovea_kv_compass_create(0, 4, 16, 8) == nullptr);
    {
        fovea_kv_compass_t *c_max = fovea_kv_compass_create(8192, 4, 4, 8);
        CHECK(c_max != nullptr);
        fovea_kv_compass_destroy(c_max);
    }

    constexpr int32_t D = 8;
    constexpr int32_t P = 4;
    constexpr int32_t MAX_LM = 16;
    fovea_kv_compass_t *c = fovea_kv_compass_create(D, P, MAX_LM, 8);
    CHECK(c != nullptr);

    /* Construct deterministic W_PK [P x D] and centering bias [P] */
    std::vector<uint16_t> wpk(P * D, 0u);
    for (int32_t k = 0; k < P; ++k) {
        wpk[k * D + k] = f32_to_f16(1.0f);
        wpk[k * D + (k + 4)] = f32_to_f16(0.25f);
    }
    const std::vector<float> bias = {0.1f, -0.2f, 0.05f, 0.0f};
    const std::vector<float> zero_bias(P, 0.0f);

    /* Eval before W_PK loaded fails with ERR_STATE */
    const std::vector<float> h0 = {1.0f, 0.5f, -0.25f, 0.75f, 0.1f, -0.2f, 0.3f, 0.4f};
    fovea_kv_compass_hit_t hit{};
    CHECK(fovea_kv_compass_eval_host(c, h0.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
          FOVEA_KV_COMPASS_ERR_STATE);

    /* Reject NaN/Inf in W_PK and bias */
    std::vector<uint16_t> bad_wpk = wpk;
    bad_wpk[3] = 0x7E00u; /* FP16 NaN */
    CHECK(fovea_kv_compass_load_wpk_f16(c, bad_wpk.data(), bias.data()) == FOVEA_KV_COMPASS_ERR_ARG);
    std::vector<float> bad_bias = bias;
    bad_bias[1] = std::numeric_limits<float>::infinity();
    CHECK(fovea_kv_compass_load_wpk_f16(c, wpk.data(), bad_bias.data()) == FOVEA_KV_COMPASS_ERR_ARG);

    /* Load W_PK + centering bias */
    CHECK(fovea_kv_compass_load_wpk_f16(c, wpk.data(), bias.data()) == FOVEA_KV_COMPASS_OK);

    /* Verify centering bias changes z_norm accurately vs FP64 ref */
    CHECK(fovea_kv_compass_eval_host(c, h0.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
          FOVEA_KV_COMPASS_OK);
    std::vector<float> z_got(P, 0.0f);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_got.data()) == FOVEA_KV_COMPASS_OK);
    const auto z_ref0 = ref_project(wpk, bias, h0, D, P);
    for (int32_t k = 0; k < P; ++k) {
        CHECK(std::fabs(static_cast<double>(z_got[k]) - z_ref0[k]) < 1e-5);
    }

    /* Verify NULL bias resets bias to zero */
    CHECK(fovea_kv_compass_load_wpk_f16(c, wpk.data(), nullptr) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_eval_host(c, h0.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
          FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_got.data()) == FOVEA_KV_COMPASS_OK);
    const auto z_nobias = ref_project(wpk, zero_bias, h0, D, P);
    for (int32_t k = 0; k < P; ++k) {
        CHECK(std::fabs(static_cast<double>(z_got[k]) - z_nobias[k]) < 1e-5);
    }

    /* 2. Landmarks + EMPTY masking + CSLS TOPIC-only + kind-transition clearing */
    /* Five slots:
     *   0: ACTION     id=10  vec=(1,0,0,0)
     *   1: MOUNTED    id=20  vec=(0,1,0,0)
     *   2: TOPIC      id=30  vec=(1,0,0,0)
     *   3: TOPIC      id=31  vec=(0.8,0.6,0,0)
     *   4: DISTRACTOR id=40  vec=(1,0,0,0)
     *   5: EMPTY      id=50  vec=(1,0,0,0)  (must NEVER rank!)
     */
    const float raw_vecs[6][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.8f, 0.6f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
    };
    std::vector<uint16_t> lm(6 * P, 0u);
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < P; ++j)
            lm[i * P + j] = f32_to_f16(raw_vecs[i][j]);
    const uint32_t ids[6]   = {10, 20, 30, 31, 40, 50};
    const uint8_t  kinds[6] = {
        FOVEA_KV_LM_ACTION, FOVEA_KV_LM_MOUNTED, FOVEA_KV_LM_TOPIC,
        FOVEA_KV_LM_TOPIC, FOVEA_KV_LM_DISTRACTOR, FOVEA_KV_LM_EMPTY
    };
    CHECK(fovea_kv_compass_upload_landmarks_f16(c, 6, lm.data(), ids, kinds) == FOVEA_KV_COMPASS_OK);

    /* Reject sparse hole slot > n_active and invalid kind */
    CHECK(fovea_kv_compass_update_slot_f16(c, 7, 99, FOVEA_KV_LM_TOPIC, lm.data()) == FOVEA_KV_COMPASS_ERR_ARG);
    CHECK(fovea_kv_compass_update_slot_f16(c, -1, 99, FOVEA_KV_LM_TOPIC, lm.data()) == FOVEA_KV_COMPASS_ERR_ARG);
    CHECK(fovea_kv_compass_update_slot_f16(c, 0, 99, 99, lm.data()) == FOVEA_KV_COMPASS_ERR_ARG);
    CHECK(fovea_kv_compass_update_slot_f16(c, MAX_LM, 99, FOVEA_KV_LM_TOPIC, lm.data()) == FOVEA_KV_COMPASS_ERR_ARG);

    /* Reject NaN/Inf in hub_bias & lambda_hub */
    const float bad_hub[6] = {0.5f, 0.5f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.5f, 0.5f};
    CHECK(fovea_kv_compass_upload_hub_bias_f32(c, 6, bad_hub, 1.0f) == FOVEA_KV_COMPASS_ERR_ARG);
    CHECK(fovea_kv_compass_set_hub_lambda(c, std::numeric_limits<float>::infinity()) == FOVEA_KV_COMPASS_ERR_ARG);

    /* Upload hub_bias with huge 0.5f on ALL slots (ACTION, MOUNTED, TOPIC, DISTRACTOR, EMPTY).
     * Verify TOPIC-only CSLS hub_bias is ignored on non-TOPIC slots (ACTION, MOUNTED, DISTRACTOR). */
    const std::vector<float> h_e0 = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(fovea_kv_compass_eval_host(c, h_e0.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
          FOVEA_KV_COMPASS_OK);
    CHECK(hit.action_id == 10 && std::fabs(hit.action_score - 1.0f) < 1e-5f);
    CHECK(hit.mounted_id == 20 && std::fabs(hit.mounted_score - 0.0f) < 1e-5f);
    CHECK(hit.topic_id == 30 && std::fabs(hit.topic_score - 1.0f) < 1e-5f);
    CHECK(std::fabs(hit.topic_second_score - 0.8f) < 1e-3f);
    /* Verify EMPTY slot id=50 is NEVER in top_ids */
    for (int i = 0; i < 8; ++i) CHECK(hit.top_ids[i] != 50u);
    CHECK(hit.top_ids[5] == FOVEA_KV_COMPASS_INVALID_ID);

    const float hub_all[6] = {0.5f, 0.5f, 0.4f, 0.0f, 0.5f, 0.5f};
    CHECK(fovea_kv_compass_upload_hub_bias_f32(c, 6, hub_all, 1.0f) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_eval_host(c, h_e0.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
          FOVEA_KV_COMPASS_OK);
    /* Non-TOPIC slots untouched: ACTION=1.0, MOUNTED=0.0, DISTRACTOR(id=40)=1.0 */
    CHECK(hit.action_id == 10 && std::fabs(hit.action_score - 1.0f) < 1e-5f);
    CHECK(hit.mounted_id == 20 && std::fabs(hit.mounted_score - 0.0f) < 1e-5f);
    bool saw_distractor_unpenalized = false;
    for (int i = 0; i < 8; ++i) {
        CHECK(hit.top_ids[i] != 50u);
        if (hit.top_ids[i] == 40u) {
            CHECK(std::fabs(hit.top_scores[i] - 1.0f) < 1e-5f);
            saw_distractor_unpenalized = true;
        }
    }
    CHECK(saw_distractor_unpenalized);
    /* TOPIC slot 30 penalized: 1.0 - 1.0*0.4 = 0.6, so topic 31 (0.8) wins! */
    CHECK(hit.topic_id == 31 && std::fabs(hit.topic_score - 0.8f) < 1e-3f);
    CHECK(std::fabs(hit.topic_second_score - 0.6f) < 1e-3f);

    /* Kind-transition auto-clear test:
     * Demote slot 2 (id=30, hub_bias=0.4) -> ACTION, then promote back -> TOPIC.
     * Its stale hub_bias (0.4) MUST have been wiped to 0.0 so slot 30 scores 1.0 again! */
    CHECK(fovea_kv_compass_update_slot_f16(c, 2, 30, FOVEA_KV_LM_ACTION, lm.data() + 2 * P) ==
          FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_update_slot_f16(c, 2, 30, FOVEA_KV_LM_TOPIC, lm.data() + 2 * P) ==
          FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_eval_host(c, h_e0.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
          FOVEA_KV_COMPASS_OK);
    CHECK(hit.topic_id == 30 && std::fabs(hit.topic_score - 1.0f) < 1e-5f);

    /* 3. EMA validation, step-by-step FP64 parity, and reset_ema */
    CHECK(fovea_kv_compass_set_hub_lambda(c, 0.0f) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_set_ema(c, 0.0f) == FOVEA_KV_COMPASS_ERR_ARG);
    CHECK(fovea_kv_compass_set_ema(c, -0.2f) == FOVEA_KV_COMPASS_ERR_ARG);
    CHECK(fovea_kv_compass_set_ema(c, 1.01f) == FOVEA_KV_COMPASS_ERR_ARG);
    CHECK(fovea_kv_compass_set_ema(c, std::numeric_limits<float>::quiet_NaN()) == FOVEA_KV_COMPASS_ERR_ARG);
    CHECK(fovea_kv_compass_set_ema(c, std::numeric_limits<float>::infinity()) == FOVEA_KV_COMPASS_ERR_ARG);

    const float alpha = 0.25f;
    CHECK(fovea_kv_compass_set_ema(c, alpha) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_reset_ema(c, nullptr) == FOVEA_KV_COMPASS_OK);

    const std::vector<std::vector<float>> seq_h = {
        {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.3f, 0.7f, 0.2f, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.1f, 0.2f, 0.9f, 0.4f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    };
    std::vector<double> ema_ref(P, 0.0);
    bool ema_init = false;
    uint64_t prev_seq = hit.seq;
    for (const auto &hv : seq_h) {
        const auto zt = ref_project(wpk, zero_bias, hv, D, P);
        double en2 = 0.0;
        for (int32_t k = 0; k < P; ++k) {
            ema_ref[k] = ema_init ? ((1.0 - alpha) * ema_ref[k] + alpha * zt[k]) : zt[k];
            en2 += ema_ref[k] * ema_ref[k];
        }
        ema_init = true;
        const double einv = 1.0 / std::sqrt(en2);
        CHECK(fovea_kv_compass_eval_host(c, hv.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
              FOVEA_KV_COMPASS_OK);
        CHECK(hit.seq == prev_seq + 1u);
        prev_seq = hit.seq;
        CHECK(fovea_kv_compass_copy_last_z_f32(c, z_got.data()) == FOVEA_KV_COMPASS_OK);
        for (int32_t k = 0; k < P; ++k) {
            CHECK(std::fabs(static_cast<double>(z_got[k]) - ema_ref[k] * einv) < 1e-5);
        }
    }
    /* reset_ema must restore exact Step-0 behavior */
    CHECK(fovea_kv_compass_reset_ema(c, nullptr) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_eval_host(c, seq_h[1].data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
          FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_got.data()) == FOVEA_KV_COMPASS_OK);
    const auto z_step0 = ref_project(wpk, zero_bias, seq_h[1], D, P);
    for (int32_t k = 0; k < P; ++k) {
        CHECK(std::fabs(static_cast<double>(z_got[k]) - z_step0[k]) < 1e-5);
    }

    /* 4. MEAN_ALL pooling with padded stride and F16 input + NaN input rejection */
    CHECK(fovea_kv_compass_set_ema(c, 1.0f) == FOVEA_KV_COMPASS_OK);
    const size_t pad_stride = (D + 2) * sizeof(uint16_t);
    std::vector<uint16_t> rows_f16(2 * (D + 2), 0x7E00u); /* NaN in padding must be ignored! */
    for (int32_t d = 0; d < D; ++d) {
        rows_f16[d] = f32_to_f16(seq_h[0][d]);
        rows_f16[(D + 2) + d] = f32_to_f16(seq_h[1][d]);
    }
    CHECK(fovea_kv_compass_eval_host_strided(
              c, rows_f16.data(), 1, 2, pad_stride, FOVEA_KV_COMPASS_POOL_MEAN_ALL, &hit) ==
          FOVEA_KV_COMPASS_OK);
    std::vector<float> h_mean(D, 0.0f);
    for (int32_t d = 0; d < D; ++d) h_mean[d] = 0.5f * (seq_h[0][d] + seq_h[1][d]);
    const auto z_mean_ref = ref_project(wpk, zero_bias, h_mean, D, P);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_got.data()) == FOVEA_KV_COMPASS_OK);
    for (int32_t k = 0; k < P; ++k) {
        CHECK(std::fabs(static_cast<double>(z_got[k]) - z_mean_ref[k]) < 1e-5);
    }
    std::vector<float> h_nan = h0;
    h_nan[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(fovea_kv_compass_eval_host(c, h_nan.data(), 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
          FOVEA_KV_COMPASS_ERR_ARG);

    /* 5. Fail-closed callback validation bitmask (0x0F) + strict dense stride + 3D QSA layout */
    int32_t cb_mask = 0;
    if (fovea_compass_validate_tensor_view(2560, 1024, 1, FOVEA_COMPASS_DTYPE_F32, 4, 4096, 0, 1) ==
        FOVEA_KV_COMPASS_ERR_ARG) cb_mask |= 1;
    if (fovea_compass_validate_tensor_view(2560, 2560, 1, 99, 4, 2560 * 4, 0, 1) ==
        FOVEA_KV_COMPASS_ERR_UNSUPPORTED) cb_mask |= 2;
    if (fovea_compass_validate_tensor_view(2560, 2560, 1, FOVEA_COMPASS_DTYPE_F32, 8, 2560 * 4, 0, 1) ==
        FOVEA_KV_COMPASS_ERR_UNSUPPORTED) cb_mask |= 4;
    if (fovea_compass_validate_tensor_view(2560, 2560, 1, FOVEA_COMPASS_DTYPE_F32, 4, 2560 * 4, 1, 1) ==
        FOVEA_KV_COMPASS_ERR_UNSUPPORTED) cb_mask |= 8;
    CHECK(cb_mask == 0x0F);
    /* Exact dense F16 passes; padded, misaligned, short, and >INT32_MAX rows ALL fail closed in cb_eval. */
    CHECK(fovea_compass_validate_tensor_view(2560, 2560, 4, FOVEA_COMPASS_DTYPE_F16, 2, 2560 * 2, 1, 0) ==
          FOVEA_KV_COMPASS_OK);
    CHECK(fovea_compass_validate_tensor_view(2560, 2560, 4, FOVEA_COMPASS_DTYPE_F16, 2, 2560 * 2 + 16, 1, 0) ==
          FOVEA_KV_COMPASS_ERR_UNSUPPORTED);
    CHECK(fovea_compass_validate_tensor_view(2560, 2560, 4, FOVEA_COMPASS_DTYPE_F32, 4, 2560 * 4 + 2, 1, 0) ==
          FOVEA_KV_COMPASS_ERR_UNSUPPORTED);
    CHECK(fovea_compass_validate_tensor_view(2560, 2560, 4, FOVEA_COMPASS_DTYPE_F32, 4, 2560 * 4 - 4, 1, 0) ==
          FOVEA_KV_COMPASS_ERR_UNSUPPORTED);
    CHECK(fovea_compass_validate_tensor_view(2560, 2560, static_cast<int64_t>(INT32_MAX) + 1,
                                             FOVEA_COMPASS_DTYPE_F32, 4, 2560 * 4, 1, 0) ==
          FOVEA_KV_COMPASS_ERR_ARG);
    /* 3D multi-stream QSA layout [hidden_dim, n_streams=4, n_tokens=2] */
    CHECK(fovea_compass_validate_tensor_view_ex(8, 8, 4, 2, FOVEA_COMPASS_DTYPE_F32,
                                                4, 8 * 4, 4 * 8 * 4, 1, 1, 0) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_compass_validate_tensor_view_ex(8, 8, 4, 2, FOVEA_COMPASS_DTYPE_F32,
                                                4, 8 * 4, 4 * 8 * 4 + 4, 1, 1, 0) == FOVEA_KV_COMPASS_ERR_UNSUPPORTED);
    CHECK(fovea_compass_validate_tensor_view_ex(8, 8, 4, static_cast<int64_t>(INT32_MAX) + 1,
                                                FOVEA_COMPASS_DTYPE_F32, 4, 8 * 4, 4 * 8 * 4, 1, 1, 0) ==
          FOVEA_KV_COMPASS_ERR_ARG);

    /* Multi-stream QSA reduction parity: 2-token 1-call LAST_ROW == 2nd-token single-token call! */
    {
        constexpr int32_t S = 4;
        constexpr int32_t T = 2;
        std::vector<float> ms(T * S * D, 0.0f);
        for (int32_t s = 0; s < S; ++s) {
            for (int32_t d = 0; d < D; ++d) {
                ms[(0 * S + s) * D + d] = seq_h[0][d] + 0.1f * static_cast<float>(s);
                ms[(1 * S + s) * D + d] = seq_h[1][d] - 0.05f * static_cast<float>(s);
            }
        }
        std::vector<float> red_last(D, 0.0f), red_tok1(D, 0.0f), red_all(T * D, 0.0f);
        int32_t nr_last = 0, nr_tok1 = 0, nr_all = 0;
        CHECK(fovea_compass_reduce_multistream_host(ms.data(), 0, D, S, T, 1, red_last.data(), &nr_last) ==
              FOVEA_KV_COMPASS_OK && nr_last == 1);
        CHECK(fovea_compass_reduce_multistream_host(ms.data() + S * D, 0, D, S, 1, 1, red_tok1.data(), &nr_tok1) ==
              FOVEA_KV_COMPASS_OK && nr_tok1 == 1);
        CHECK(fovea_compass_reduce_multistream_host(ms.data(), 0, D, S, T, 0, red_all.data(), &nr_all) ==
              FOVEA_KV_COMPASS_OK && nr_all == T);
        std::vector<float> z_1call(P), z_split(P), z_mean(P);
        CHECK(fovea_kv_compass_eval_host(c, red_last.data(), nr_last, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
              FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_copy_last_z_f32(c, z_1call.data()) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_eval_host(c, red_tok1.data(), nr_tok1, FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) ==
              FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_copy_last_z_f32(c, z_split.data()) == FOVEA_KV_COMPASS_OK);
        for (int32_t k = 0; k < P; ++k) CHECK(z_1call[k] == z_split[k]);

        std::vector<float> exp_mean(D, 0.0f);
        for (int32_t d = 0; d < D; ++d) exp_mean[d] = 0.5f * (red_all[d] + red_all[D + d]);
        const auto z_exp_mean = ref_project(wpk, zero_bias, exp_mean, D, P);
        CHECK(fovea_kv_compass_eval_host(c, red_all.data(), nr_all, FOVEA_KV_COMPASS_POOL_MEAN_ALL, &hit) ==
              FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_copy_last_z_f32(c, z_mean.data()) == FOVEA_KV_COMPASS_OK);
        for (int32_t k = 0; k < P; ++k) CHECK(std::fabs(static_cast<double>(z_mean[k]) - z_exp_mean[k]) < 1e-5);
    }

    /* Misaligned row_stride_bytes rejected by public strided API */
    CHECK(fovea_kv_compass_eval_host_strided(
              c, rows_f16.data(), 1, 1, D * sizeof(uint16_t) + 1u,
              FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) == FOVEA_KV_COMPASS_ERR_ARG);

    fovea_kv_compass_destroy(c);

    /* 6. Optional live CPU attachment + 1-call vs 2-call split parity tests */
    auto check_live_split_parity = [&](const char *path) -> int {
        fovea_kv_config_t cfg{};
        fovea_kv_config_default(&cfg);
        cfg.model_path = path;
        cfg.n_ctx = 512;
        cfg.band1_pool_cap = 64;
        cfg.band1_max_slots = 4;
        cfg.ngl = 0;
        cfg.threads = 4;
        cfg.enable_taps = false;
        fovea_kv_t *kv = nullptr;
        char err[512]{};
        CHECK(fovea_kv_open(&cfg, &kv, err, sizeof(err)) == FOVEA_KV_OK);
        fovea_kv_model_info_t mi{};
        CHECK(fovea_kv_model_info(kv, &mi) == FOVEA_KV_OK);
        CHECK(mi.open_nvidia_fds == 0);
        const int32_t tap_layer = (mi.n_layer > 2u) ? 1 : 0;
        fovea_kv_compass_t *lc = fovea_kv_compass_create(static_cast<int32_t>(mi.n_embd), 8, 8, 8);
        CHECK(lc != nullptr);
        std::vector<uint16_t> lw(static_cast<size_t>(8) * mi.n_embd, 0u);
        for (size_t k = 0; k < 8u; ++k) {
            for (size_t d = 0; d < mi.n_embd; ++d) {
                const float v = std::sin(static_cast<float>((k + 1u) * 131u + d * 17u)) * 0.05f;
                lw[k * mi.n_embd + d] = f32_to_f16(v);
            }
        }
        std::vector<uint16_t> ll(static_cast<size_t>(2) * 8, f32_to_f16(0.25f));
        const uint32_t lids[2] = {101, 202};
        const uint8_t lkinds[2] = {FOVEA_KV_LM_ACTION, FOVEA_KV_LM_TOPIC};
        CHECK(fovea_kv_compass_load_wpk_f16(lc, lw.data(), nullptr) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_compass_upload_landmarks_f16(lc, 2, ll.data(), lids, lkinds) == FOVEA_KV_COMPASS_OK);
        CHECK(fovea_kv_attach_compass(kv, lc, tap_layer, FOVEA_KV_COMPASS_POOL_LAST_ROW,
                                      FOVEA_KV_COMPASS_SYNC_IMMEDIATE) == FOVEA_KV_OK);
        uint32_t kva = 0, app_n = 0;
        CHECK(fovea_kv_stream_begin(kv, "Hello world", &kva) == FOVEA_KV_OK);
        fovea_kv_compass_hit_t lhit{};
        CHECK(fovea_kv_last_compass_hit(kv, &lhit) == FOVEA_KV_OK);
        CHECK(lhit.seq >= 1u && lhit.n_active == 2u && lhit.action_id == 101u && lhit.topic_id == 202u);
        std::vector<float> z_full(8, 0.0f), z_split(8, 0.0f);
        CHECK(fovea_kv_compass_copy_last_z_f32(lc, z_full.data()) == FOVEA_KV_COMPASS_OK);

        CHECK(fovea_kv_stream_reset(kv) == FOVEA_KV_OK);
        CHECK(fovea_kv_stream_begin(kv, "Hello", &kva) == FOVEA_KV_OK);
        CHECK(fovea_kv_stream_append(kv, " world", &app_n, &kva) == FOVEA_KV_OK);
        CHECK(fovea_kv_compass_copy_last_z_f32(lc, z_split.data()) == FOVEA_KV_COMPASS_OK);
        for (int k = 0; k < 8; ++k) CHECK(std::fabs(z_full[k] - z_split[k]) == 0.0f);

        CHECK(fovea_kv_detach_compass(kv) == FOVEA_KV_OK);
        CHECK(fovea_kv_last_compass_hit(kv, &lhit) == FOVEA_KV_ERR_NOT_INITIALIZED);
        fovea_kv_close(kv);
        fovea_kv_compass_destroy(lc);
        return 0;
    };

    const char *model_path = std::getenv("FOVEA_KV_TEST_MODEL");
    if (model_path && model_path[0] != '\0') CHECK(check_live_split_parity(model_path) == 0);
    const char *qsa_path = std::getenv("FOVEA_KV_TEST_QSA");
    if (qsa_path && qsa_path[0] != '\0') CHECK(check_live_split_parity(qsa_path) == 0);

    CHECK(count_nvidia_fds() == 0);
    std::printf("PASS compass_cpu_test (cuda_compiled=%d, open_nvidia_fds=0)\n",
                fovea_kv_compass_cuda_compiled());
    return 0;
}
