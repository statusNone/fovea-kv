// SPDX-License-Identifier: MIT
// Observe completed nodes in the real driver's context without production instrumentation.
#include "fovea_kv.h"
#include "../src/parity_reference.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>

namespace {
ggml_backend_sched_eval_callback original_cb;
void *original_data;
unsigned flash_ops, cuda_flash_ops, softmax_ops;
bool sample_execution;
bool deny_flash_kernel;
bool observe(ggml_tensor *t, bool ask, void *data) {
    if (sample_execution && (t->op == GGML_OP_FLASH_ATTN_EXT || t->op == GGML_OP_SOFT_MAX)) {
        if (!ask) {
            if (t->op == GGML_OP_FLASH_ATTN_EXT) {
                ++flash_ops;
                auto buft = ggml_backend_buffer_get_type(t->buffer);
                auto dev = ggml_backend_buft_get_device(buft);
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU)
                    ++cuda_flash_ops;
            } else ++softmax_ops;
        }
        // Propagate the driver's attention tap on softmax rows.
        if (original_cb) original_cb(t, ask, data);
        return true;
    }
    return original_cb && original_cb(t, ask, data);
}

struct Trial {
    int delta;
    bool continuation;
    std::vector<float> logits;
    bool conditioned_page = false;
};
}

// The reference installs its own independent key-shift callback.
extern "C" llama_context *llama_init_from_model(llama_model *model, llama_context_params cp) {
    static auto next = reinterpret_cast<decltype(&llama_init_from_model)>(dlsym(RTLD_NEXT, "llama_init_from_model"));
    if (!next) {
        std::fprintf(stderr, "missing symbol: llama_init_from_model\n");
        std::_Exit(1);
    }
    if (cp.cb_eval && cp.cb_eval_user_data != nullptr && (!original_data || cp.cb_eval == original_cb)) {
        original_cb = cp.cb_eval;
        original_data = cp.cb_eval_user_data;
        cp.cb_eval = observe;
    }
    return next(model, cp);
}

int main(int argc, char **argv) try {
    if (argc > 1 && std::string(argv[argc - 1]) == "--deny-flash-kernel") {
        deny_flash_kernel = true;
        --argc;
    }
    if (argc < 5 || argc > 6) throw std::runtime_error("usage: flash_test MODEL NGL DELTA TAPS [PROFILE] [--deny-flash-kernel]");
    const int delta = std::stoi(argv[3]);
    fovea_kv_config_t cfg{};
    fovea_kv_config_default(&cfg);
    cfg.model_path = argv[1];
    cfg.ngl = std::stoi(argv[2]);
    cfg.enable_taps = std::stoi(argv[4]) != 0;
    cfg.threads = 4;
    cfg.n_ctx = delta + 256;
    cfg.n_ubatch = 128;
    cfg.band1_max_slots = 2;
    char err[512]{};
    if (argc == 6) {
        int32_t calibrated = 0;
        if (fovea_kv_load_profile(argv[5], true, &cfg, &calibrated) != FOVEA_KV_OK || calibrated != delta)
            throw std::runtime_error("profile/delta mismatch");
    }
    fovea_kv_t *h = nullptr;
    if (fovea_kv_open(&cfg, &h, err, sizeof(err)) != FOVEA_KV_OK) throw std::runtime_error(err);
    std::unique_ptr<fovea_kv_t, decltype(&fovea_kv_close)> owner(h, fovea_kv_close);
    auto check = [&](fovea_kv_status_t st) {
        if (st != FOVEA_KV_OK) throw std::runtime_error(fovea_kv_last_error(h));
    };
    fovea_kv_model_info_t info{};
    fovea_kv_arch_info_t arch{};
    check(fovea_kv_model_info(h, &info));
    check(fovea_kv_arch_info(h, &arch));
    if ((info.open_nvidia_fds != 0) != (cfg.ngl > 0)) throw std::runtime_error("device isolation");
    std::vector<const char *> words;
    std::vector<int32_t> tokens;
    for (auto word : {"cat", "yes", "a", "b", "1", "2"}) {
        int32_t ids[16]; size_t n = 0;
        check(fovea_kv_tokenize(h, word, false, ids, 16, &n));
        if (n == 1) { words.push_back(word); tokens.push_back(ids[0]); }
        if (words.size() == 2) break;
    }
    if (words.size() != 2) throw std::runtime_error("two single-token probes required");
    auto logits = [&]() {
        std::vector<float> out(info.vocab_size); size_t n = 0;
        check(fovea_kv_get_logits(h, out.data(), out.size(), &n));
        if (out.size() != n) throw std::runtime_error("incomplete logits");
        return out;
    };
    std::vector<Trial> trials;
    uint32_t window = 0;
    check(fovea_kv_swa_info(h, &window));
    // Preserve the empty-prefix SWA oracle and also exercise conditioned pages.
    const std::vector<bool> prefixes = window && !arch.is_hybrid
        ? std::vector<bool>{false, true} : std::vector<bool>{bool(arch.is_hybrid)};
    for (bool prefix : prefixes) {
        for (int gap : {0, delta}) {
            const int cycles = gap && prefix ? 5 : 1;
            std::vector<float> first;
            for (int cycle = 0; cycle < cycles; ++cycle) {
                check(fovea_kv_stream_reset(h));
                check(fovea_kv_pool_clear(h));
                if (prefix) check(fovea_kv_set_sinks_text(h, words[1], nullptr));
                check(fovea_kv_pool_encode_page(h, "page", words[0], nullptr));
                check(fovea_kv_pool_set_state(h, "page", gap ? FOVEA_KV_PAGE_BOKEH : FOVEA_KV_PAGE_SHARP, gap));
                check(fovea_kv_stream_begin(h, words[1], nullptr));
                auto current = logits();
                if (cycle == 0) first = std::move(current);
                else if (current != first) throw std::runtime_error("nonempty-sink handle reuse changed logits");
            }
            trials.push_back({gap, false, std::move(first), prefix});
            if (cycles > 1) std::puts("five consecutive nonempty-sink cycles: max_abs_logit_diff 0.000000");
            if (gap && !arch.is_hybrid) {
                check(fovea_kv_stream_append(h, words[1], nullptr, nullptr));
                trials.push_back({gap, true, logits(), prefix});
            }
        }
    }
    sample_execution = true;
    check(fovea_kv_stream_append(h, words[1], nullptr, nullptr));
    sample_execution = false;
    owner.reset();
    std::printf("completed Flash Attention nodes %u (GPU %u), softmax nodes %u\n",
                flash_ops, cuda_flash_ops, softmax_ops);
    if ((cfg.enable_taps || deny_flash_kernel) ? (flash_ops || !softmax_ops) :
        (!flash_ops || cuda_flash_ops != (cfg.ngl > 0 ? flash_ops : 0)))
        throw std::runtime_error("unexpected executed attention graph");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = cfg.ngl;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(cfg.model_path, mp), llama_model_free);
    if (!model) throw std::runtime_error("reference model load failed");
    for (const auto &trial : trials) {
        const auto error = fovea_reference::reference_error(model.get(), cfg.threads, tokens[0], tokens[1],
            trial.delta, trial.logits, tokens[1], trial.continuation,
            (cfg.enable_taps || deny_flash_kernel) ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO, cfg.ngl > 0, cfg.n_ctx, true, trial.conditioned_page);
        std::printf("delta %d sink %d continuation %d max_abs_logit_diff %.9g\n",
                    trial.delta, trial.conditioned_page, trial.continuation, error);
        if (error != 0) return 1;
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
