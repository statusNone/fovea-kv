// SPDX-License-Identifier: MIT
#pragma once
#include <llama.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace fovea_reference {
inline void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

// Independent reference: advance only the cached page's position metadata.
// Suppress the K-shift graph's rotation so K stays at zero. The query is then
// decoded normally at delta+1, with no input-position bridge or frequency rescaling.
static bool hold_key(ggml_tensor *t, bool ask, void *data) noexcept {
    if (ask && t->op == GGML_OP_ROPE && t->src[0] && t->src[1] &&
        !std::strncmp(t->src[0]->name, "cache_k_l", 9) && t->src[1]->type == GGML_TYPE_I32) {
        ggml_backend_tensor_memset(t->src[1], 0, 0, ggml_nbytes(t->src[1]));
        *static_cast<bool *>(data) = true;
    }
    return false;
}

inline double reference_error(llama_model *model, int threads, llama_token page, llama_token query, int delta,
                       const std::vector<float> &actual, llama_token sink, bool continuation = false,
                       llama_flash_attn_type flash = LLAMA_FLASH_ATTN_TYPE_DISABLED,
                       bool offload = false, uint32_t context = 256, bool match_pool = false,
                       bool conditioned_page = false) {
    bool held = false;
    auto cp = llama_context_default_params();
    cp.cb_eval = hold_key;
    cp.cb_eval_user_data = &held;
    const bool hybrid = llama_model_is_hybrid(model);
    if (hybrid) {
        cp.n_seq_max = 2;
        cp.kv_unified = true;
    }
    if (match_pool) {
        cp.kv_unified = true;
        cp.swa_full = llama_model_n_swa(model) > 0;
    }
    cp.n_ctx = context;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = offload;
    cp.flash_attn_type = flash;

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, cp), llama_free);
    check(bool(ctx), "cannot initialize parity reference");
    auto decode = [&](llama_pos pos, llama_token token, bool output) {
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        check(bool(batch), "cannot allocate reference batch");
        int i = llama_batch_ext_add_token(batch.get(), 0, token);
        check(i >= 0 && llama_batch_ext_set_pos(batch.get(), i, &pos) &&
                    llama_batch_ext_set_output_logits(batch.get(), i, output) &&
                    llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "reference decode failed");
    };
    auto mem = llama_get_memory(ctx.get());
    if (hybrid) {
        // Independent reference encodes directly on one sequence, with no
        // page copy or mount. Discard only the page's recurrent contribution.
        constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        auto save = [&](int seq) {
            std::vector<uint8_t> data(llama_state_seq_get_size_ext(ctx.get(), seq, flags));
            check(data.size() && llama_state_seq_get_data_ext(ctx.get(), data.data(), data.size(),
                                                               seq, flags) == data.size(), "reference save");
            return data;
        };
        auto load = [&](int seq, const std::vector<uint8_t> &data) {
            check(llama_state_seq_set_data_ext(ctx.get(), data.data(), data.size(), seq, flags) ==
                    data.size(), "reference restore");
        };
        decode(0, sink, false);
        auto state = save(0);
        decode(1, page, false);
        if (llama_memory_can_shift(mem)) {
            load(1, state);
            llama_memory_seq_add(mem, 1, 0, -1, 1 + delta);
            state = save(1);
            if (delta) llama_memory_seq_add(mem, 0, 1, 2, delta);
        }
        load(0, state);
        decode(2 + delta, query, true);
        check(!delta || !llama_memory_can_shift(mem) || held ||
                llama_model_rope_type(model) == LLAMA_ROPE_TYPE_NONE, "missing reference key shift");
    } else {
        const llama_pos page_pos = conditioned_page ? 1 : 0;
        if (conditioned_page) decode(0, sink, false);
        decode(page_pos, page, false);
        if (delta) llama_memory_seq_add(mem, 0, 0, page_pos + 1, delta);
        decode(page_pos + 1 + delta, query, true);
        if (continuation) decode(page_pos + 2 + delta, query, true);
        check(!delta || held, "missing reference key shift");
    }
    const float *ref = llama_get_logits_ith(ctx.get(), -1);
    check(ref, "missing reference logits");
    double error = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        check(std::isfinite(ref[i]) && std::isfinite(actual[i]), "nonfinite logits");
        error = std::max(error, std::abs(double(actual[i]) - ref[i]));
    }
    return error;
}

} // namespace fovea_reference
