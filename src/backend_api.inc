// Included inside the public C linkage block.
static thread_local char backend_open_error[512] = "null handle";

static fovea_kv_status_t backend_open_fail(const char *msg,
                                           fovea_kv_status_t status = FOVEA_KV_ERR_INVALID_ARG) {
    std::snprintf(backend_open_error, sizeof backend_open_error, "%s", msg);
    return status;
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_create_with_backend(const fovea_kv_backend_v1_t *v, void *ctx,
                                                            const fovea_kv_config_t *cfg,
                                                            fovea_kv_t **out) {
    if (!out)
        return backend_open_fail("null output");
    *out = nullptr;
    if (!cfg || !v || !ctx)
        return backend_open_fail("null config, vtable or context");
    if (v->struct_size != FOVEA_KV_BACKEND_V1_V23_SIZE &&
        v->struct_size != offsetof(fovea_kv_backend_v1_t, read_loop_gaze) &&
        v->struct_size != sizeof(*v))
        return backend_open_fail("wrong vtable struct_size");
    fovea_kv_backend_v1_t table_copy{};
    std::memcpy(&table_copy, v, v->struct_size);
    if (table_copy.abi_version != FOVEA_KV_BACKEND_ABI_V1)
        return backend_open_fail("unsupported backend ABI");
    if (!table_copy.name || !*table_copy.name)
        return backend_open_fail("missing backend name");
    const uint64_t caps = table_copy.capabilities;
    if ((caps >> 11) || !(caps & FOVEA_KV_CAP_PAGE_TABLE))
        return backend_open_fail("invalid page capabilities");
    if (!table_copy.describe || !table_copy.tokenize || !table_copy.detokenize || !table_copy.encode ||
        !table_copy.release_page || !table_copy.page_bytes || !table_copy.mount || !table_copy.unmount ||
        !table_copy.clear || !table_copy.reset || !table_copy.forward || !table_copy.sample)
        return backend_open_fail("missing mandatory callback");
    if (bool(caps & FOVEA_KV_CAP_GAZE) != bool(table_copy.gaze) ||
        bool(caps & FOVEA_KV_CAP_WSIG_TAP) != bool(table_copy.wsig) ||
        ((caps & FOVEA_KV_CAP_EARLY_ABORT) && !table_copy.wsig) ||
        bool(caps & FOVEA_KV_CAP_CKVP_WARM) != bool(table_copy.save_ckvp) ||
        bool(table_copy.save_ckvp) != bool(table_copy.load_ckvp) ||
        ((caps & (FOVEA_KV_CAP_CLAMPED_CLOCK | FOVEA_KV_CAP_EARLY_LANDING)) && !table_copy.set_clock_policy))
        return backend_open_fail("capability and callbacks disagree");
    if (!cfg->n_ctx || !cfg->band1_max_slots || !cfg->band1_pool_cap)
        return backend_open_fail("invalid context or page capacity");
    try {
        auto h = std::make_unique<fovea_kv_handle>();
        auto b = std::make_unique<BackendDriver>(table_copy, ctx, *cfg);
        auto st = table_copy.describe(ctx, &b->model, &b->arch);
        if (st != FOVEA_KV_OK)
            return backend_open_fail("backend describe failed", st);
        if (!b->model.n_layer || !b->model.n_embd || !b->model.vocab_size ||
            b->model.n_layer != b->arch.n_layer ||
            b->arch.rope_bokeh_supported != bool(caps & FOVEA_KV_CAP_ROPE_BOKEH))
            return backend_open_fail("inconsistent model description");
        if (cfg->gaze_layer < -1 || cfg->wsig_layer < -1 ||
            (cfg->gaze_layer >= 0 && uint32_t(cfg->gaze_layer) >= b->model.n_layer) ||
            (cfg->wsig_layer >= 0 && uint32_t(cfg->wsig_layer) >= b->model.n_layer))
            return backend_open_fail("configured readout layer exceeds the model");
        if (cfg->gaze_layer >= 0)
            b->model.resolved_gaze_layer = uint32_t(cfg->gaze_layer);
        if (cfg->wsig_layer >= 0)
            b->model.resolved_wsig_layer = uint32_t(cfg->wsig_layer);
        if (b->model.resolved_gaze_layer >= b->model.n_layer ||
            b->model.resolved_wsig_layer >= b->model.n_layer)
            return backend_open_fail("invalid backend readout layer");
        b->logits.resize(b->model.vocab_size);
        if (cfg->enable_taps && table_copy.wsig) b->last_hidden.resize(b->model.n_embd);
        h->arch = b->arch;
        h->backend = std::move(b);
        h->backend->owns = true;
        *out = h.release();
        return FOVEA_KV_OK;
    } catch (const std::bad_alloc &) {
        return backend_open_fail("out of memory", FOVEA_KV_ERR_OOM);
    } catch (...) {
        return backend_open_fail("backend initialization failed", FOVEA_KV_ERR_INTERNAL);
    }
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_set_backend_layers(fovea_kv_t *h, int32_t gaze, int32_t wsig) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!h->backend) return FOVEA_KV_ERR_UNSUPPORTED;
    auto &b = *h->backend;
    auto valid = [&](int32_t layer) {
        return layer == -1 || (layer >= 0 && uint32_t(layer) < b.model.n_layer);
    };
    if (!valid(gaze) || !valid(wsig) || !b.history.empty() || !b.pages.empty())
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "set valid layers before encoding or streaming");
    if (gaze >= 0) b.model.resolved_gaze_layer = uint32_t(gaze);
    if (wsig >= 0) b.model.resolved_wsig_layer = uint32_t(wsig);
    return FOVEA_KV_OK;
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_set_backend_loops(fovea_kv_t *h, uint32_t k) {
    if (!h || !k || k > INT32_MAX) return FOVEA_KV_ERR_INVALID_ARG;
    if (!h->backend || (k != 1 && !h->backend->has(FOVEA_KV_CAP_ELASTIC_LOOPS)))
        return FOVEA_KV_ERR_UNSUPPORTED;
    auto &b = *h->backend;
    if (!b.history.empty() || !b.pages.empty())
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "set loop depth before encoding or streaming");
    b.loop_depth = k;
    return FOVEA_KV_OK;
}

FOVEA_KV_API const char *fovea_kv_backend_name(const fovea_kv_t *h) {
    return h ? (h->backend ? h->backend->name.c_str() : "llama.cpp") : nullptr;
}
FOVEA_KV_API uint64_t fovea_kv_backend_caps(const fovea_kv_t *h) {
    if (!h)
        return 0;
    if (h->backend)
        return h->backend->api.capabilities;
    return FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_CKVP_WARM |
           (h->enable_taps ? FOVEA_KV_CAP_GAZE | FOVEA_KV_CAP_WSIG_TAP : 0) |
           (h->arch.is_hybrid ? FOVEA_KV_CAP_RECURRENT_ISOLATED : 0) |
           (h->arch.rope_bokeh_supported ? FOVEA_KV_CAP_ROPE_BOKEH : 0);
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_set_beta(fovea_kv_t *h, const char *id, float beta) {
    if (!h)
        return FOVEA_KV_ERR_INVALID_ARG;
    const char *reason = nullptr;
    if (!validate_page_id(id, reason))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, reason);
    if (!std::isfinite(beta) || beta < 0)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "beta must be finite and nonnegative");
    if (!(fovea_kv_backend_caps(h) & FOVEA_KV_CAP_NOPE_DIMMER))
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "backend has no NoPE dimmer");
    FOVEA_C_TRY
    return h->backend_status(h->backend->focus(id, FOVEA_KV_PAGE_SHARP, 0, beta));
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_page_gaze(fovea_kv_t *h, const char *id, uint32_t layer,
                                                  float *mass) {
    if (!h)
        return FOVEA_KV_ERR_INVALID_ARG;
    if (!id || !mass)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "null page or gaze output");
    if (!h->backend || !h->backend->api.gaze)
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "no direct gaze readout");
    FOVEA_C_TRY
    auto &b = *h->backend;
    auto it = b.pages.find(id);
    if (it == b.pages.end())
        return h->backend_status(FOVEA_KV_ERR_NOT_FOUND);
    if (layer >= b.model.n_layer)
        return h->backend_status(FOVEA_KV_ERR_INVALID_ARG);
    float value = std::numeric_limits<float>::quiet_NaN();
    auto st = b.api.gaze(b.ctx, it->second.handle, layer, &value);
    if (st != FOVEA_KV_OK)
        return h->backend_status(st);
    if (!std::isfinite(value) || value < 0) {
        *mass = 0;
        return h->fail_cstr(FOVEA_KV_ERR_NONFINITE, "backend gaze mass must be finite and nonnegative");
    }
    *mass = value;
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}
FOVEA_KV_API fovea_kv_status_t fovea_kv_query_wsig(fovea_kv_t *h, const int32_t *ids,
                                                   size_t n, float *out, size_t width) {
    if (!h || !ids || !n || !out) return FOVEA_KV_ERR_INVALID_ARG;
    FOVEA_C_TRY
    const auto *b = h->backend.get();
    const auto vocab = b ? b->model.vocab_size : h->vocab_size;
    const auto dim = b ? b->model.n_embd : h->n_embd;
    const auto context = b ? b->cfg.n_ctx : h->n_ctx;
    const auto prefix = b ? b->sinks.size() : h->sink_toks.size();
    if (width < dim || n >= context || prefix + n + 1 > context)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid query readout dimensions");
    for (size_t i = 0; i < n; ++i)
        if (ids[i] < 0 || uint32_t(ids[i]) >= vocab)
            return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid query token");
    if (b) {
        auto &driver = *h->backend;
        if (!b->cfg.enable_taps || !b->api.wsig) return FOVEA_KV_ERR_UNSUPPORTED;
        std::vector<float> logits(vocab);
        const auto layer = int32_t(b->model.resolved_wsig_layer);
        auto forward = [&](const int32_t *tokens, size_t count, float *hidden) {
            return b->api.forward(b->ctx, tokens, count, b->loop_depth, logits.data(), vocab,
                                  hidden ? layer : -1, hidden, hidden ? dim : 0);
        };
        auto st = b->api.reset(b->ctx);
        if (st == FOVEA_KV_OK) st = b->api.clear(b->ctx);
        if (st == FOVEA_KV_OK && prefix) st = forward(b->sinks.data(), prefix, nullptr);
        if (st == FOVEA_KV_OK) st = forward(ids, n, out);
        int32_t token = -1;
        if (st == FOVEA_KV_OK) st = b->api.sample(b->ctx, logits.data(), vocab, &token);
        if (st == FOVEA_KV_OK && token != -1) {
            if (token < 0 || uint32_t(token) >= vocab) st = FOVEA_KV_ERR_CORRUPT;
            else st = forward(&token, 1, out);
        }
        if (!driver.restore()) {
            driver.valid_logits = false;
            return h->backend_status(FOVEA_KV_ERR_INTERNAL);
        }
        if (st != FOVEA_KV_OK) return h->backend_status(st);
    } else {
        if (!h->enable_taps) return FOVEA_KV_ERR_UNSUPPORTED;
        const auto span = prefix + n + 1;
        if (h->exceeds_window(span) || h->total_phys_used_cells() + span > context)
            return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "insufficient space for query readout");
        auto mem = llama_get_memory(h->ctx);
        fovea_kv_handle::Scratch stage{mem, h->staging_seq};
        llama_memory_seq_rm(mem, stage.id, -1, -1);
        struct RestoreSignature {
            TapContext &tap;
            bool seen = tap.last_wsig_seen;
            std::vector<float> saved = tap.last_wsig_vec;
            ~RestoreSignature() {
                tap.last_wsig_seen = seen;
                tap.last_wsig_vec.swap(saved);
            }
        } restore{h->tap};
        std::string err;
        auto decode = [&](const llama_token *tokens, size_t count, llama_pos pos, bool capture) {
            return h->decode_chunked(tokens, count, pos, stage.id, capture, false, capture, false,
                                     false, false, 0, nullptr, nullptr, nullptr, err);
        };
        if ((prefix && !decode(h->sink_toks.data(), prefix, 0, false)) ||
            !decode(ids, n, prefix, true)) return h->fail(FOVEA_KV_ERR_INTERNAL, err);
        llama_token token = -1;
        std::mt19937_64 rng(0);
        if (!sample_next_token(llama_get_logits_ith(h->ctx, -1), vocab, 0, 1, rng, token, err))
            return h->fail(FOVEA_KV_ERR_NONFINITE, err);
        if (!llama_vocab_is_eog(h->vocab, token) && !decode(&token, 1, prefix + n, true))
            return h->fail(FOVEA_KV_ERR_INTERNAL, err);
        if (!h->tap.last_wsig_seen || h->tap.last_wsig_vec.size() != dim)
            return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "missing query signature");
        std::copy(h->tap.last_wsig_vec.begin(), h->tap.last_wsig_vec.end(), out);
    }
    if (!std::all_of(out, out + dim, [](float x) { return std::isfinite(x); }))
        return h->fail_cstr(FOVEA_KV_ERR_NONFINITE, "non-finite query signature");
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_read_wsig(fovea_kv_t *h, const int32_t *ids, size_t n,
                                                  uint32_t layer, bool early_abort, uint32_t k,
                                                  float *out, size_t width) {
    if (!h)
        return FOVEA_KV_ERR_INVALID_ARG;
    if (!ids || !n || !out || !k)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid tap inputs");
    if (!h->backend) {
        if (!h->enable_taps || k != 1 || early_abort)
            return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "unsupported native tap mode");
        if (layer >= h->n_layer || n > h->n_ctx || width < h->n_embd)
            return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid tap dimensions");
        for (size_t i = 0; i < n; ++i)
            if (ids[i] < 0 || uint32_t(ids[i]) >= h->vocab_size)
                return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid token");
        if (h->exceeds_window(n) || h->total_phys_used_cells() + n > h->n_ctx)
            return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "insufficient space for isolated readout");
        FOVEA_C_TRY
        auto mem = llama_get_memory(h->ctx);
        fovea_kv_handle::Scratch stage{mem, h->staging_seq};
        llama_memory_seq_rm(mem, stage.id, -1, -1);
        struct RestoreTap {
            fovea_kv_handle &h;
            uint32_t layer = h.tap.wsig_layer;
            bool seen = h.tap.last_wsig_seen;
            std::vector<float> saved = h.tap.last_wsig_vec;
            ~RestoreTap() {
                h.tap.wsig_layer = layer;
                h.tap.last_wsig_seen = seen;
                h.tap.last_wsig_vec.swap(saved);
            }
        } restore{*h};
        h->tap.wsig_layer = layer;
        std::string err;
        if (!h->decode_chunked(ids, n, 0, stage.id, true, false, true, false, false, false,
                               n, nullptr, nullptr, nullptr, err))
            return h->fail(FOVEA_KV_ERR_INTERNAL, err);
        auto &sig = h->tap.last_wsig_vec;
        if (sig.size() != h->n_embd ||
            !std::all_of(sig.begin(), sig.end(), [](float x) { return std::isfinite(x); }))
            return h->fail_cstr(FOVEA_KV_ERR_NONFINITE, "invalid native signature");
        std::copy(sig.begin(), sig.end(), out);
        return FOVEA_KV_OK;
        FOVEA_C_CATCH_HANDLE(h)
    }
    if (!h->backend || !h->backend->api.wsig)
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "no direct W_sig tap");
    auto &b = *h->backend;
    if ((early_abort && !b.has(FOVEA_KV_CAP_EARLY_ABORT)) ||
        (k != 1 && !b.has(FOVEA_KV_CAP_ELASTIC_LOOPS)))
        return h->backend_status(FOVEA_KV_ERR_UNSUPPORTED);
    if (n > b.cfg.n_ctx || width < b.model.n_embd || layer >= b.model.n_layer)
        return h->backend_status(FOVEA_KV_ERR_INVALID_ARG);
    FOVEA_C_TRY
    return h->backend_status(b.tap(ids, n, layer, early_abort, k, out));
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_page_bytes(fovea_kv_t *h, const char *id, size_t *out) {
    if (!h)
        return FOVEA_KV_ERR_INVALID_ARG;
    if (!id || !out)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "missing page or byte count output");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        auto it = b.pages.find(id);
        if (it == b.pages.end())
            return h->backend_status(FOVEA_KV_ERR_NOT_FOUND);
        *out = b.api.page_bytes(b.ctx, it->second.handle);
        return FOVEA_KV_OK;
    }
    fovea_kv_page_meta_t meta{};
    auto st = fovea_kv_pool_get_page_meta(h, id, &meta);
    if (st == FOVEA_KV_OK)
        *out = size_t(meta.n_tokens) * h->arch.kv_bytes_per_token;
    return st;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_forward_tokens(fovea_kv_t *h, const int32_t *ids, size_t n,
                                                       uint32_t k) {
    if (!h)
        return FOVEA_KV_ERR_INVALID_ARG;
    if (!ids || !n || !k)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid raw token span or loop depth");
    if (!h->backend)
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "raw token forward requires a callback backend");
    auto &b = *h->backend;
    if (k != 1 && !b.has(FOVEA_KV_CAP_ELASTIC_LOOPS))
        return h->backend_status(FOVEA_KV_ERR_UNSUPPORTED);
    FOVEA_C_TRY
    BackendDriver::StreamTransaction tx(b, false);
    auto st = b.feed(ids, n, k);
    tx.committed = st == FOVEA_KV_OK;
    return h->backend_status(st);
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_set_clock_policy(fovea_kv_t *h,
                                                         const fovea_kv_clock_policy_t *policy) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!policy) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "null clock policy");
    if (policy->mode != FOVEA_KV_CLOCK_NATIVE &&
        policy->mode != FOVEA_KV_CLOCK_CLAMPED &&
        policy->mode != FOVEA_KV_CLOCK_EARLY_LAND)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid clock mode");
    if (!policy->total_loops || policy->total_loops > 64u ||
        !policy->cond_k || policy->cond_k > 64u)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid clock loop parameters");
    if (policy->mode == FOVEA_KV_CLOCK_EARLY_LAND &&
        (policy->land_at_loop == 0u || policy->land_at_loop > policy->total_loops))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid early landing loop target");
    if (policy->mode != FOVEA_KV_CLOCK_EARLY_LAND && policy->land_at_loop > policy->total_loops)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "land_at_loop exceeds total_loops");
    if (!h->backend || !h->backend->api.set_clock_policy)
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "backend has no clock policy callback");
    auto &b = *h->backend;
    if (policy->mode == FOVEA_KV_CLOCK_CLAMPED && !b.has(FOVEA_KV_CAP_CLAMPED_CLOCK))
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "backend lacks FOVEA_KV_CAP_CLAMPED_CLOCK");
    if (policy->mode == FOVEA_KV_CLOCK_EARLY_LAND && !b.has(FOVEA_KV_CAP_EARLY_LANDING))
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "backend lacks FOVEA_KV_CAP_EARLY_LANDING");
    FOVEA_C_TRY
    const int32_t rc = b.api.set_clock_policy(b.ctx, policy);
    const fovea_kv_status_t st = (rc >= 0 && rc <= int32_t(FOVEA_KV_ERR_UNSUPPORTED))
        ? static_cast<fovea_kv_status_t>(rc)
        : FOVEA_KV_ERR_INTERNAL;
    return h->backend_status(st);
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_read_loop_gaze(fovea_kv_t *h,
                                                       int32_t loop_idx,
                                                       fovea_kv_loop_gaze_t *out) {
    if (out) std::memset(out, 0, sizeof(*out));
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!out || loop_idx < 0)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid loop_gaze arguments");
    if (!h->backend || !h->backend->api.read_loop_gaze)
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "backend has no read_loop_gaze callback");
    auto &b = *h->backend;
    FOVEA_C_TRY
    fovea_kv_loop_gaze_t tmp{};
    const int32_t rc = b.api.read_loop_gaze(b.ctx, loop_idx, &tmp);
    const fovea_kv_status_t st = (rc >= 0 && rc <= int32_t(FOVEA_KV_ERR_UNSUPPORTED))
        ? static_cast<fovea_kv_status_t>(rc)
        : FOVEA_KV_ERR_INTERNAL;
    if (st != FOVEA_KV_OK)
        return h->backend_status(st);
    if (tmp.loop_idx != loop_idx) {
        return h->fail_cstr(FOVEA_KV_ERR_CORRUPT, "loop gaze index mismatch");
    }
    if (!std::isfinite(tmp.band1_mass) || tmp.band1_mass < 0.0f || tmp.band1_mass > 1.0f ||
        !std::isfinite(tmp.delta_3_1_lag2) ||
        !std::isfinite(tmp.delta_3_2) ||
        !std::isfinite(tmp.p1_top_prob) || tmp.p1_top_prob < 0.0f || tmp.p1_top_prob > 1.0f) {
        return h->fail_cstr(FOVEA_KV_ERR_NONFINITE, "non-finite or invalid loop gaze telemetry");
    }
    *out = tmp;
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}
