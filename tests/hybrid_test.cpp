// SPDX-License-Identifier: MIT
#include "fovea_kv.h"
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) try {
    if (argc != 2) return 2;
    fovea_kv_config_t cfg{};
    fovea_kv_config_default(&cfg);
    cfg.model_path = argv[1];
    cfg.n_ctx = 2048;
    cfg.band1_max_slots = 2;
    cfg.n_ubatch = 16;
    cfg.ngl = 0;
    char error[512]{};
    fovea_kv_t *h = nullptr;
    if (fovea_kv_open(&cfg, &h, error, sizeof(error))) throw std::runtime_error(error);
    std::unique_ptr<fovea_kv_t, decltype(&fovea_kv_close)> owner(h, fovea_kv_close);
    auto check = [&](fovea_kv_status_t rc) {
        if (rc) throw std::runtime_error(fovea_kv_last_error(h));
    };
    auto require = [](bool ok, const char *why) {
        if (!ok) throw std::runtime_error(why);
    };
    fovea_kv_arch_info_t a{};
    fovea_kv_model_info_t info{};
    check(fovea_kv_model_info(h, &info));
    check(fovea_kv_arch_info(h, &a));
    require(info.open_nvidia_fds == 0 && a.is_hybrid && a.n_global_attn_layers &&
            a.n_global_attn_layers < a.n_layer && a.kv_bytes_per_token &&
            a.is_nope != a.rope_bokeh_supported, "architecture or CPU isolation");
    auto layer = info.resolved_gaze_layer;
    require((a.global_attn_mask[layer / 64] >> (layer % 64)) & 1, "inactive gaze");
    auto logits = [&] {
        std::vector<float> values(info.vocab_size);
        size_t n = 0;
        check(fovea_kv_get_logits(h, values.data(), values.size(), &n));
        require(n == values.size(), "missing logits");
        return values;
    };
    require(fovea_kv_pool_save_ckvp(h, "one", "unused") == FOVEA_KV_ERR_INVALID_ARG &&
            fovea_kv_pool_load_ckvp(h, "one", "unused", nullptr) == FOVEA_KV_ERR_INVALID_ARG,
            "hybrid CKVP must fail before file access");
    check(fovea_kv_set_sinks_text(h, "Read these entries.\n", nullptr));
    check(fovea_kv_pool_encode_page(h, "one", "The key is red.\n", nullptr));
    check(fovea_kv_pool_set_state(h, "one", FOVEA_KV_PAGE_SHARP, 0));
    check(fovea_kv_stream_begin(h, "What is the key?", nullptr));
    check(fovea_kv_stream_append(h, " Answer", nullptr, nullptr));
    fovea_kv_gen_cfg_t gen{};
    fovea_kv_gen_cfg_default(&gen);
    gen.force_text = ":";
    gen.max_tokens = 1;
    fovea_kv_gen_result_t out{};
    check(fovea_kv_stream_generate(h, &gen, &out));
    fovea_kv_gen_result_free(&out);
    auto original = logits();
    check(fovea_kv_pool_encode_page(h, "two", "The sky is blue.\n", nullptr));
    require(logits() == original, "encoding mutated live logits");
    check(fovea_kv_stream_append(h, " yes", nullptr, nullptr));
    auto continuation = logits();
    check(fovea_kv_stream_reset(h));
    check(fovea_kv_stream_begin(h, "What is the key?", nullptr));
    check(fovea_kv_stream_append(h, " Answer", nullptr, nullptr));
    check(fovea_kv_stream_generate(h, &gen, &out));
    fovea_kv_gen_result_free(&out);
    require(logits() == original, "repeat stream drift");
    if (a.is_nope) {
        require(fovea_kv_pool_set_state(h, "two", FOVEA_KV_PAGE_BOKEH, 16) ==
                FOVEA_KV_ERR_INVALID_ARG, "NoPE accepted a gap");
    }
    setenv("FOVEA_KV_FAULT_REMOUNT_AFTER_SEQ0", "1", 1);
    auto rc = fovea_kv_pool_set_state(h, "two", FOVEA_KV_PAGE_SHARP, 0);
    unsetenv("FOVEA_KV_FAULT_REMOUNT_AFTER_SEQ0");
    require(rc && logits() == original, "late remount rollback");
    setenv("FOVEA_KV_FAULT_APPEND_MID_CHUNK", "1", 1);
    rc = fovea_kv_stream_append(h, std::string(100, '1').c_str(), nullptr, nullptr);
    unsetenv("FOVEA_KV_FAULT_APPEND_MID_CHUNK");
    require(rc && logits() == original, "append rollback");
    setenv("FOVEA_KV_FAULT_POOL_OOM_AFTER_REMOUNT", "1", 1);
    rc = fovea_kv_pool_encode_page(h, "one", "Replacement", nullptr);
    unsetenv("FOVEA_KV_FAULT_POOL_OOM_AFTER_REMOUNT");
    require(rc == FOVEA_KV_ERR_OOM && logits() == original, "replacement rollback");
    check(fovea_kv_stream_append(h, " yes", nullptr, nullptr));
    const auto actual = logits();
    double max_error = 0;
    for (size_t i = 0; i < actual.size(); ++i)
        max_error = std::max(max_error, std::abs(double(actual[i]) - continuation[i]));
    std::printf("rollback continuation max error %.9g\n", max_error);
    require(actual == continuation, "rollback changed continuation");
    check(fovea_kv_pool_set_state(h, "two", a.is_nope ? FOVEA_KV_PAGE_SHARP : FOVEA_KV_PAGE_BOKEH,
                                 a.is_nope ? 0 : 16));
    uint32_t dropped = 0;
    check(fovea_kv_stream_evict_ring(h, 1, &dropped, nullptr));
    require(dropped == 1, "ring eviction");
    check(fovea_kv_set_sinks_text(h, "Updated reference data.\n", nullptr));
    check(fovea_kv_pool_evict(h, "one"));
    check(fovea_kv_stream_reset(h));
    check(fovea_kv_pool_clear(h));
    check(fovea_kv_set_sinks_text(h, "", nullptr));
    check(fovea_kv_pool_encode_page(h, "solo", "Isolated.", nullptr));
    check(fovea_kv_pool_set_state(h, "solo", FOVEA_KV_PAGE_SHARP, 0));
    check(fovea_kv_stream_begin(h, "Fresh", nullptr));
    check(fovea_kv_model_info(h, &info));
    require(!info.open_nvidia_fds, "CPU isolation");
    std::printf("PASS globals=%u bytes/token=%llu open_nvidia_fds=%d\n", a.n_global_attn_layers,
                static_cast<unsigned long long>(a.kv_bytes_per_token), info.open_nvidia_fds);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "hybrid test failed: %s\n", e.what());
    return 1;
}
