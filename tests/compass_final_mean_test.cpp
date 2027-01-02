/* SPDX-License-Identifier: MIT
 * CPU regression verifying final-layer Fovea Compass MEAN_ALL against an
 * independent stock llama.cpp control that explicitly requests every output row.
 * Zero <assert.h>, abort(), or GPU execution.
 */
#include "fovea_kv.h"
#include "fovea_compass_internal.h"
#include <llama.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

namespace {

int count_nvidia_fds() {
    DIR *dir = opendir("/proc/self/fd");
    if (!dir) return 0;
    int count = 0;
    while (struct dirent *ent = readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        char path[320], target[256];
        std::snprintf(path, sizeof(path), "/proc/self/fd/%s", ent->d_name);
        const ssize_t n = ::readlink(path, target, sizeof(target) - 1);
        if (n > 0) {
            target[n] = '\0';
            if (std::strstr(target, "/dev/nvidia") != nullptr) ++count;
        }
    }
    closedir(dir);
    return count;
}

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

struct CaptureState {
    std::string target_name;
    int32_t hidden_dim = 0;
    int32_t n_rows     = 0;
    bool    seen       = false;
    bool    bad        = false;
    std::vector<float> rows;
};

bool capture_cb(struct ggml_tensor *t, bool ask, void *user_data) {
    auto *st = static_cast<CaptureState *>(user_data);
    if (ask) {
        return t && t->name[0] != '\0' && st->target_name == t->name;
    }
    if (!t || st->target_name != t->name) return true;
    const bool is_f16 = (t->type == GGML_TYPE_F16);
    if (t->type != GGML_TYPE_F32 && !is_f16) { st->bad = true; return false; }
    if (t->ne[0] != st->hidden_dim || t->ne[1] <= 0 || t->ne[2] <= 0) {
        st->bad = true;
        return false;
    }
    const bool multi_stream = (st->target_name.rfind("l_last-", 0) == 0);
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    if (multi_stream) {
        const int32_t S = static_cast<int32_t>(t->ne[1]);
        const int32_t T = static_cast<int32_t>(t->ne[2]);
        st->rows.resize(static_cast<size_t>(T) * static_cast<size_t>(st->hidden_dim));
        if (fovea_compass_reduce_multistream_host(
                raw.data(), is_f16 ? 1 : 0, st->hidden_dim, S, T, 0,
                st->rows.data(), &st->n_rows) != FOVEA_KV_COMPASS_OK) {
            st->bad = true;
            return false;
        }
    } else {
        const int32_t R = static_cast<int32_t>(t->ne[1]);
        st->n_rows = R;
        st->rows.resize(static_cast<size_t>(R) * static_cast<size_t>(st->hidden_dim));
        if (is_f16) {
            const auto *p = reinterpret_cast<const uint16_t *>(raw.data());
            for (size_t i = 0; i < st->rows.size(); ++i) {
                st->rows[i] = fovea_compass_inline_f16_to_f32(p[i]);
            }
        } else {
            std::memcpy(st->rows.data(), raw.data(), st->rows.size() * sizeof(float));
        }
    }
    st->seen = true;
    return true;
}

} /* namespace */

int main(int argc, char **argv) {
    CHECK(argc == 2);
    const char *model_path = argv[1];
    const char *prompt = "Hello world";
    const char *single_prompt = "Hello";
    const int32_t P = 8;

    fovea_kv_config_t cfg{};
    fovea_kv_config_default(&cfg);
    cfg.model_path = model_path;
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
    const int32_t D = static_cast<int32_t>(mi.n_embd);
    const int32_t final_layer = static_cast<int32_t>(mi.n_layer - 1u);

    int32_t toks[64]{};
    size_t n_toks = 0;
    CHECK(fovea_kv_tokenize(kv, prompt, false, toks, 64, &n_toks) == FOVEA_KV_OK);
    CHECK(n_toks >= 2u);

    fovea_kv_compass_t *c = fovea_kv_compass_create(D, P, 8, 8);
    CHECK(c != nullptr);
    std::vector<uint16_t> wpk(static_cast<size_t>(P) * static_cast<size_t>(D), 0u);
    for (int32_t k = 0; k < P; ++k) {
        for (int32_t d = 0; d < D; ++d) {
            const float v = std::sin(static_cast<float>((k + 1) * 131 + d * 17)) * 0.05f;
            wpk[static_cast<size_t>(k) * static_cast<size_t>(D) + static_cast<size_t>(d)] = f32_to_f16(v);
        }
    }
    std::vector<uint16_t> lms(static_cast<size_t>(2) * static_cast<size_t>(P), f32_to_f16(0.25f));
    const uint32_t lids[2] = {101u, 202u};
    const uint8_t lkinds[2] = {FOVEA_KV_LM_ACTION, FOVEA_KV_LM_TOPIC};
    CHECK(fovea_kv_compass_load_wpk_f16(c, wpk.data(), nullptr) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_upload_landmarks_f16(c, 2, lms.data(), lids, lkinds) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_set_ema(c, 1.0f) == FOVEA_KV_COMPASS_OK);

    uint32_t kva = 0;
    std::vector<float> z_last(P, 0.0f), z_mean(P, 0.0f), z_one_last(P, 0.0f), z_one_mean(P, 0.0f);

    CHECK(fovea_kv_attach_compass(kv, c, final_layer, FOVEA_KV_COMPASS_POOL_LAST_ROW,
                                  FOVEA_KV_COMPASS_SYNC_IMMEDIATE) == FOVEA_KV_OK);
    CHECK(fovea_kv_stream_begin(kv, prompt, &kva) == FOVEA_KV_OK);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_last.data()) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_stream_reset(kv) == FOVEA_KV_OK);
    CHECK(fovea_kv_stream_begin(kv, single_prompt, &kva) == FOVEA_KV_OK);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_one_last.data()) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_detach_compass(kv) == FOVEA_KV_OK);

    CHECK(fovea_kv_attach_compass(kv, c, final_layer, FOVEA_KV_COMPASS_POOL_MEAN_ALL,
                                  FOVEA_KV_COMPASS_SYNC_IMMEDIATE) == FOVEA_KV_OK);
    CHECK(fovea_kv_stream_reset(kv) == FOVEA_KV_OK);
    CHECK(fovea_kv_stream_begin(kv, prompt, &kva) == FOVEA_KV_OK);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_mean.data()) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_stream_reset(kv) == FOVEA_KV_OK);
    CHECK(fovea_kv_stream_begin(kv, single_prompt, &kva) == FOVEA_KV_OK);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_one_mean.data()) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_detach_compass(kv) == FOVEA_KV_OK);
    fovea_kv_close(kv);

    /* Independent stock llama.cpp control requesting output rows on EVERY token. */
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(model_path, mp);
    CHECK(model != nullptr);
    char arch_name[64]{};
    const bool is_qsa = (llama_model_meta_val_str(model, "general.architecture",
                                                  arch_name, sizeof(arch_name)) > 0 &&
                         std::strcmp(arch_name, "qwen4exp") == 0);
    CaptureState cap{};
    cap.hidden_dim = D;
    cap.target_name = (is_qsa ? "l_last-" : "l_out-") + std::to_string(final_layer);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.cb_eval = capture_cb;
    cp.cb_eval_user_data = &cap;
    llama_context *lctx = llama_init_from_model(model, cp);
    CHECK(lctx != nullptr);

    llama_batch_ext *batch = llama_batch_ext_init(lctx);
    CHECK(batch != nullptr);
    for (size_t i = 0; i < n_toks; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
        CHECK(idx >= 0);
        const llama_pos pos = static_cast<llama_pos>(i);
        CHECK(llama_batch_ext_set_pos(batch, idx, &pos));
        CHECK(llama_batch_ext_set_output_logits(batch, idx, true));
    }
    const int rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    llama_free(lctx);
    llama_model_free(model);
    CHECK(rc == 0 && cap.seen && !cap.bad && cap.n_rows == static_cast<int32_t>(n_toks));

    std::vector<float> z_ctrl_last(P, 0.0f), z_ctrl_mean(P, 0.0f);
    fovea_kv_compass_hit_t hit{};
    CHECK(fovea_kv_compass_eval_host(c, cap.rows.data(), cap.n_rows,
                                     FOVEA_KV_COMPASS_POOL_LAST_ROW, &hit) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_ctrl_last.data()) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_eval_host(c, cap.rows.data(), cap.n_rows,
                                     FOVEA_KV_COMPASS_POOL_MEAN_ALL, &hit) == FOVEA_KV_COMPASS_OK);
    CHECK(fovea_kv_compass_copy_last_z_f32(c, z_ctrl_mean.data()) == FOVEA_KV_COMPASS_OK);
    fovea_kv_compass_destroy(c);

    float max_ctrl_last = 0.0f, max_ctrl_mean = 0.0f, max_mean_vs_last = 0.0f, max_one = 0.0f;
    for (int32_t k = 0; k < P; ++k) {
        max_ctrl_last = std::fmax(max_ctrl_last, std::fabs(z_last[k] - z_ctrl_last[k]));
        max_ctrl_mean = std::fmax(max_ctrl_mean, std::fabs(z_mean[k] - z_ctrl_mean[k]));
        max_mean_vs_last = std::fmax(max_mean_vs_last, std::fabs(z_mean[k] - z_last[k]));
        max_one = std::fmax(max_one, std::fabs(z_one_mean[k] - z_one_last[k]));
    }
    CHECK(max_one == 0.0f);
    CHECK(max_ctrl_last <= 1e-6f);
    CHECK(max_ctrl_mean <= 1e-6f);
    CHECK(max_mean_vs_last > 0.05f);
    CHECK(count_nvidia_fds() == 0);
    std::printf("PASS compass_final_mean_test (layer=%d n_toks=%zu ctrl_last=%.6g ctrl_mean=%.6g mean_vs_last=%.6f open_nvidia_fds=0)\n",
                final_layer, n_toks, max_ctrl_last, max_ctrl_mean, max_mean_vs_last);
    return 0;
}
