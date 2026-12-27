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
    if (v->struct_size != sizeof(*v))
        return backend_open_fail("wrong vtable struct_size");
    if (v->abi_version != FOVEA_KV_BACKEND_ABI_V1)
        return backend_open_fail("unsupported backend ABI");
    if (!v->name || !*v->name)
        return backend_open_fail("missing backend name");
    const uint64_t caps = v->capabilities;
    if ((caps >> 9) || !(caps & FOVEA_KV_CAP_PAGE_TABLE))
        return backend_open_fail("invalid page capabilities");
    if (!v->describe || !v->tokenize || !v->detokenize || !v->encode || !v->release_page ||
        !v->page_bytes || !v->mount || !v->unmount || !v->clear || !v->reset || !v->forward ||
        !v->sample)
        return backend_open_fail("missing mandatory callback");
    if (bool(caps & FOVEA_KV_CAP_GAZE) != bool(v->gaze) ||
        bool(caps & FOVEA_KV_CAP_WSIG_TAP) != bool(v->wsig) ||
        ((caps & FOVEA_KV_CAP_EARLY_ABORT) && !v->wsig) ||
        bool(caps & FOVEA_KV_CAP_CKVP_WARM) != bool(v->save_ckvp) ||
        bool(v->save_ckvp) != bool(v->load_ckvp))
        return backend_open_fail("capability and callbacks disagree");
    if (!cfg->n_ctx || !cfg->band1_max_slots || !cfg->band1_pool_cap)
        return backend_open_fail("invalid context or page capacity");
    try {
        auto h = std::make_unique<fovea_kv_handle>();
        auto b = std::make_unique<BackendDriver>(*v, ctx, *cfg);
        auto st = v->describe(ctx, &b->model, &b->arch);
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
FOVEA_KV_API fovea_kv_status_t fovea_kv_read_wsig(fovea_kv_t *h, const int32_t *ids, size_t n,
                                                  uint32_t layer, bool early_abort, uint32_t k,
                                                  float *out, size_t width) {
    if (!h)
        return FOVEA_KV_ERR_INVALID_ARG;
    if (!ids || !n || !out || !k)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid tap inputs");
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
