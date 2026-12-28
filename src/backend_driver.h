// SPDX-License-Identifier: MIT
// Private implementation included after the shared ABI helpers.
struct BackendDriver {
    fovea_kv_backend_v1_t api;
    void *ctx;
    std::string name;
    fovea_kv_config_t cfg;
    fovea_kv_model_info_t model{};
    fovea_kv_arch_info_t arch{};
    // Retain the encoding recipe while a committed stream references the page.
    // Eviction can immediately release its KV allocation.
    struct Payload {
        BackendDriver &owner;
        void *handle = nullptr;
        std::vector<int32_t> ids;
        size_t prefix = 0;
        bool resident = true;
        explicit Payload(BackendDriver &driver) : owner(driver) {}
        void release() {
            if (handle)
                owner.api.release_page(owner.ctx, handle);
            handle = nullptr;
        }
        ~Payload() { release(); }
    };
    struct Mount {
        std::shared_ptr<Payload> page;
        int32_t offset;
        float beta;
    };
    struct Frame {
        uint32_t loops;
        std::vector<Mount> mounts;
        std::vector<int32_t> ids;
    };
    std::vector<Mount> mounts;
    std::vector<Frame> history;
    struct Page {
        std::shared_ptr<Payload> payload;
        void *handle = nullptr;
        fovea_kv_page_meta_t meta{};
        float beta = 0;
        uint64_t last_used = 0;
        std::vector<float> wsig;
    };
    std::map<std::string, Page> pages;
    std::vector<int32_t> sinks;
    std::vector<float> logits;
    uint32_t stream_tokens = 0;
    uint64_t clock = 0, evictions = 0;
    uint32_t loop_depth = 1;
    std::vector<float> last_hidden;
    bool valid_logits = false;
    bool owns = false;
    BackendDriver(const fovea_kv_backend_v1_t &table, void *context, const fovea_kv_config_t &config)
        : api(table), ctx(context), name(table.name), cfg(config) {
        cfg.model_path = cfg.eplh_path = nullptr;
    }
    ~BackendDriver() {
        if (!owns)
            return;
        if (!pages.empty())
            api.clear(ctx);
        history.clear();
        mounts.clear();
        pages.clear();
        if (api.destroy)
            api.destroy(ctx);
    }
    bool has(uint64_t bit) const { return (api.capabilities & bit) != 0; }
    fovea_kv_status_t tokens(const char *text, std::vector<int32_t> &ids) {
        size_t n = 0;
        auto st = api.tokenize(ctx, text, false, nullptr, 0, &n);
        if (st != FOVEA_KV_OK)
            return st;
        if (n > cfg.n_ctx)
            return FOVEA_KV_ERR_CTX_FULL;
        ids.resize(n);
        if (!n)
            return FOVEA_KV_OK;
        st = api.tokenize(ctx, text, false, ids.data(), n, &n);
        if (st == FOVEA_KV_OK && n != ids.size())
            return FOVEA_KV_ERR_CORRUPT;
        return st;
    }
    fovea_kv_stats_t stats() const {
        fovea_kv_stats_t s{};
        s.band1_pool_cap = cfg.band1_pool_cap;
        s.slots_max = cfg.band1_max_slots;
        s.slots_used = pages.size();
        s.evictions_total = evictions;
        s.band0_tokens = sinks.size();
        s.band2_tokens = stream_tokens;
        for (const auto &entry : pages) {
            const auto &meta = entry.second.meta;
            s.band1_pinned_tokens += meta.n_tokens;
            if (meta.mode != FOVEA_KV_PAGE_INACTIVE) {
                s.band1_mounted_tokens += meta.n_tokens;
                s.logical_pos += meta.rope_delta;
            }
        }
        s.kv_active = s.band0_tokens + s.band1_mounted_tokens + s.band2_tokens;
        s.logical_pos += s.kv_active;
        return s;
    }
    fovea_kv_status_t encode(const char *id, const char *text, fovea_kv_page_meta_t *out) {
        std::vector<int32_t> ids;
        auto st = tokens(text, ids);
        if (st != FOVEA_KV_OK)
            return st;
        if (ids.empty())
            return FOVEA_KV_ERR_INVALID_ARG;
        if (pages.count(id))
            return FOVEA_KV_ERR_INVALID_ARG;
        auto s = stats();
        if (ids.size() > cfg.band1_pool_cap)
            return FOVEA_KV_ERR_POOL_FULL;
        std::vector<decltype(pages.begin())> victims;
        if (pages.size() >= cfg.band1_max_slots ||
            ids.size() + s.band1_pinned_tokens > cfg.band1_pool_cap) {
            if (!cfg.auto_evict_lru) return FOVEA_KV_ERR_POOL_FULL;
            for (auto it = pages.begin(); it != pages.end(); ++it)
                if (it->second.meta.mode == FOVEA_KV_PAGE_INACTIVE) victims.push_back(it);
            std::sort(victims.begin(), victims.end(), [](auto a, auto b) {
                return a->second.last_used < b->second.last_used;
            });
            size_t used = 0;
            while (pages.size() - used >= cfg.band1_max_slots ||
                   ids.size() + s.band1_pinned_tokens > cfg.band1_pool_cap) {
                if (used == victims.size()) return FOVEA_KV_ERR_POOL_FULL;
                s.band1_pinned_tokens -= victims[used++]->second.meta.n_tokens;
            }
            victims.resize(used);
        }
        if (ids.size() + sinks.size() > cfg.n_ctx)
            return FOVEA_KV_ERR_CTX_FULL;
        Page page;
        page.meta.pos_min = page.meta.pos_max = page.meta.seq_id = -1;
        page.meta.n_tokens = ids.size();
        page.meta.wsig_dim = cfg.enable_taps && api.wsig ? model.n_embd : 0;
        uint8_t digest[32];
        if (!sha256_buf(reinterpret_cast<const uint8_t *>(text), std::strlen(text), digest))
            return FOVEA_KV_ERR_INTERNAL;
        hex_encode_fixed(digest, 32, page.meta.content_sha256, sizeof(page.meta.content_sha256));
        ids.insert(ids.begin(), sinks.begin(), sinks.end());
        page.payload = std::make_shared<Payload>(*this);
        page.payload->ids = ids;
        page.payload->prefix = sinks.size();
        if (page.meta.wsig_dim) {
            page.wsig.resize(page.meta.wsig_dim);
            st = tap(ids.data(), ids.size(), model.resolved_wsig_layer,
                     has(FOVEA_KV_CAP_EARLY_ABORT), loop_depth, page.wsig.data());
            if (st != FOVEA_KV_OK) return st;
        }
        auto it = pages.emplace(id, std::move(page)).first;
        st = api.encode(ctx, ids.data(), ids.size(), sinks.size(), &it->second.handle);
        if (st != FOVEA_KV_OK || !it->second.handle) {
            pages.erase(it);
            return st == FOVEA_KV_OK ? FOVEA_KV_ERR_CORRUPT : st;
        }
        it->second.payload->handle = it->second.handle;
        it->second.last_used = ++clock;
        for (auto victim : victims) {
            retire(victim->second);
            pages.erase(victim);
            ++evictions;
        }
        if (out)
            *out = it->second.meta;
        return FOVEA_KV_OK;
    }
    fovea_kv_status_t focus(const char *id, fovea_kv_page_mode_t mode, int32_t delta, float beta) {
        auto it = pages.find(id);
        if (it == pages.end())
            return FOVEA_KV_ERR_NOT_FOUND;
        auto &p = it->second;
        if (mode != FOVEA_KV_PAGE_BOKEH && mode != FOVEA_KV_PAGE_SHARP && mode != FOVEA_KV_PAGE_INACTIVE)
            return FOVEA_KV_ERR_INVALID_ARG;
        if (mode == FOVEA_KV_PAGE_BOKEH && !has(FOVEA_KV_CAP_ROPE_BOKEH))
            return FOVEA_KV_ERR_UNSUPPORTED;
        if (mode == FOVEA_KV_PAGE_BOKEH ? (delta < 1 || delta > 2048) : delta != 0)
            return FOVEA_KV_ERR_INVALID_ARG;
        if (mode != FOVEA_KV_PAGE_INACTIVE) {
            // The current span already contains the tokens and gap of a mounted page.
            uint64_t span = stats().logical_pos;
            if (p.meta.mode == FOVEA_KV_PAGE_INACTIVE)
                span += p.meta.n_tokens;
            else
                span -= p.meta.rope_delta;
            if (span + uint32_t(delta) > cfg.n_ctx)
                return FOVEA_KV_ERR_CTX_FULL;
        }
        if (mode == FOVEA_KV_PAGE_INACTIVE && p.meta.mode == mode)
            return FOVEA_KV_OK;
        auto index = std::find_if(mounts.begin(), mounts.end(),
                                  [&](const Mount &m) { return m.page == p.payload; }) -
                     mounts.begin();
        if (mode != FOVEA_KV_PAGE_INACTIVE && static_cast<size_t>(index) == mounts.size())
            mounts.reserve(mounts.size() + 1);
        auto st = mode == FOVEA_KV_PAGE_INACTIVE ? api.unmount(ctx, p.handle)
                                                 : api.mount(ctx, p.handle, delta, beta);
        if (st == FOVEA_KV_OK) {
            if (mode == FOVEA_KV_PAGE_INACTIVE)
                mounts.erase(mounts.begin() + index);
            else if (static_cast<size_t>(index) == mounts.size())
                mounts.push_back({p.payload, delta, beta});
            else
                mounts[index] = {p.payload, delta, beta};
            p.meta.mode = mode;
            p.meta.rope_delta = delta;
            p.beta = beta;
            p.last_used = ++clock;
        }
        return st;
    }
    void retire(Page &page) {
        page.payload->resident = false;
        // A restored warm image has no encoding recipe. Its final reference
        // drops with the stream which used it.
        if (!page.payload->ids.empty())
            page.payload->release();
    }
    fovea_kv_status_t evict(const char *id) {
        auto it = pages.find(id);
        if (it == pages.end())
            return FOVEA_KV_ERR_NOT_FOUND;
        auto st = focus(id, FOVEA_KV_PAGE_INACTIVE, 0, 0);
        if (st != FOVEA_KV_OK)
            return st;
        retire(it->second);
        pages.erase(it);
        return FOVEA_KV_OK;
    }
    fovea_kv_status_t clear() {
        auto st = api.clear(ctx);
        if (st != FOVEA_KV_OK)
            return st;
        mounts.clear();
        for (auto &entry : pages)
            retire(entry.second);
        pages.clear();
        return FOVEA_KV_OK;
    }
    fovea_kv_status_t reset() {
        auto st = api.reset(ctx);
        if (st == FOVEA_KV_OK) {
            valid_logits = false;
            stream_tokens = 0;
            history.clear();
        }
        return st;
    }

    fovea_kv_status_t replay_mounts(const std::vector<Mount> &saved) {
        auto st = api.clear(ctx);
        if (st != FOVEA_KV_OK)
            return st;
        for (const auto &m : saved) {
            auto &p = *m.page;
            if (!p.handle) {
                st = api.encode(ctx, p.ids.data(), p.ids.size(), p.prefix, &p.handle);
                if (st != FOVEA_KV_OK)
                    return st;
            }
            st = api.mount(ctx, p.handle, m.offset, m.beta);
            if (st != FOVEA_KV_OK)
                return st;
        }
        return FOVEA_KV_OK;
    }
    static bool same_mounts(const std::vector<Mount> &a, const std::vector<Mount> &b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto &x, const auto &y) {
            return x.page == y.page && x.offset == y.offset && x.beta == y.beta;
        });
    }
    bool restore() {
        if (api.reset(ctx) != FOVEA_KV_OK)
            return false;
        const std::vector<Mount> empty;
        if (api.clear(ctx) != FOVEA_KV_OK) return false;
        const std::vector<Mount> *current = &empty;
        for (const auto &frame : history) {
            if (!same_mounts(*current, frame.mounts) && replay_mounts(frame.mounts) != FOVEA_KV_OK)
                return false;
            current = &frame.mounts;
            if (api.forward(ctx, frame.ids.data(), frame.ids.size(), frame.loops, logits.data(),
                            logits.size(), last_hidden.empty() ? -1 : int32_t(model.resolved_wsig_layer),
                            last_hidden.empty() ? nullptr : last_hidden.data(), last_hidden.size()) != FOVEA_KV_OK)
                return false;
        }
        if (!same_mounts(*current, mounts) && replay_mounts(mounts) != FOVEA_KV_OK)
            return false;
        for (const auto &frame : history)
            for (const auto &m : frame.mounts)
                if (!m.page->resident && !m.page->ids.empty())
                    m.page->release();
        return true;
    }
    // Reserve transcript storage before touching the backend. On failure
    // replay exactly the committed batches with the original optical settings.
    struct StreamTransaction {
        BackendDriver &b;
        std::vector<Frame> previous;
        size_t length;
        uint32_t count;
        bool valid;
        bool replace;
        bool committed = false;
        StreamTransaction(BackendDriver &driver, bool begin)
            : b(driver), length(b.history.size()), count(b.stream_tokens), valid(b.valid_logits),
              replace(begin) {
            if (replace)
                previous.swap(b.history);
        }
        ~StreamTransaction() {
            if (committed)
                return;
            if (replace)
                b.history.swap(previous);
            else
                b.history.resize(length);
            b.stream_tokens = count;
            b.valid_logits = b.restore() && valid;
        }
    };
    fovea_kv_status_t advance(const int32_t *ids, size_t n, uint32_t loops = 1,
                              float *hidden = nullptr, bool sinks_only = false) {
        history.push_back({loops, sinks_only ? std::vector<Mount>{} : mounts, std::vector<int32_t>(ids, ids + n)});
        if (!hidden && !last_hidden.empty()) hidden = last_hidden.data();
        return api.forward(ctx, ids, n, loops, logits.data(), logits.size(),
                           hidden ? int32_t(model.resolved_wsig_layer) : -1, hidden,
                           hidden ? model.n_embd : 0);
    }
    fovea_kv_status_t feed(const int32_t *ids, size_t n, uint32_t loops = 1, float *hidden = nullptr) {
        const auto s = stats();
        if (!n || n > cfg.n_ctx)
            return FOVEA_KV_ERR_INVALID_ARG;
        for (size_t i = 0; i < n; ++i)
            if (ids[i] < 0 || uint32_t(ids[i]) >= model.vocab_size)
                return FOVEA_KV_ERR_INVALID_ARG;
        if (n + s.logical_pos > cfg.n_ctx)
            return FOVEA_KV_ERR_CTX_FULL;
        if (cfg.band2_ring_cap && n + stream_tokens > cfg.band2_ring_cap)
            return FOVEA_KV_ERR_RING_FULL;
        if (!history.empty() && loops != history.back().loops)
            return FOVEA_KV_ERR_INVALID_ARG;
        auto st = advance(ids, n, loops, hidden);
        valid_logits = st == FOVEA_KV_OK;
        if (valid_logits)
            stream_tokens += n;
        return st;
    }
    fovea_kv_status_t tap(const int32_t *ids, size_t n, uint32_t layer, bool early, uint32_t loops,
                          float *out) {
        // Run the readout with no mounts or live recurrent state, then replay
        // committed batches. This also works on engines with one sequence.
        if (!api.wsig)
            return FOVEA_KV_ERR_UNSUPPORTED;
        for (size_t i = 0; i < n; ++i)
            if (ids[i] < 0 || uint32_t(ids[i]) >= model.vocab_size)
                return FOVEA_KV_ERR_INVALID_ARG;
        auto read = [&] {
            auto st = api.wsig(ctx, ids, n, layer, early, loops, out, model.n_embd);
            if (st == FOVEA_KV_OK &&
                !std::all_of(out, out + model.n_embd, [](float x) { return std::isfinite(x); }))
                return FOVEA_KV_ERR_NONFINITE;
            return st;
        };
        if (history.empty() && mounts.empty()) return read();
        auto st = api.reset(ctx);
        if (st == FOVEA_KV_OK)
            st = api.clear(ctx);
        if (st == FOVEA_KV_OK)
            st = read();
        if (!restore()) {
            valid_logits = false;
            return FOVEA_KV_ERR_INTERNAL;
        }
        return st;
    }
    fovea_kv_status_t prompt(const char *text, bool begin, uint32_t *count, uint32_t *active) {
        std::vector<int32_t> ids;
        auto st = tokens(text, ids);
        if (st != FOVEA_KV_OK)
            return st;
        StreamTransaction tx(*this, begin);
        if (begin) {
            st = reset();
            if (st != FOVEA_KV_OK)
                return st;
            if (!sinks.empty()) {
                st = api.clear(ctx);
                if (st == FOVEA_KV_OK)
                    st = advance(sinks.data(), sinks.size(), loop_depth, nullptr, true);
                if (st == FOVEA_KV_OK) st = replay_mounts(mounts);
                if (st != FOVEA_KV_OK)
                    return st;
                valid_logits = true;
                if (ids.empty()) {
                    tx.committed = true;
                    if (active)
                        *active = stats().kv_active;
                    return FOVEA_KV_OK;
                }
            }
        } else if (!valid_logits)
            return FOVEA_KV_ERR_NOT_INITIALIZED;
        st = ids.empty() && !begin ? FOVEA_KV_OK : feed(ids.data(), ids.size(), loop_depth);
        if (st == FOVEA_KV_OK) {
            tx.committed = true;
            if (active)
                *active = stats().kv_active;
            if (count)
                *count = ids.size();
        }
        return st;
    }
    fovea_kv_status_t generate(const fovea_kv_gen_cfg_t &gen, fovea_kv_gen_result_t &result) {
        if (!valid_logits)
            return FOVEA_KV_ERR_NOT_INITIALIZED;
        if (!gen.max_tokens || gen.max_tokens > cfg.n_ctx)
            return FOVEA_KV_ERR_INVALID_ARG;
        if (!std::isfinite(gen.temperature)) return FOVEA_KV_ERR_NONFINITE;
        if (gen.temperature < 0) return FOVEA_KV_ERR_INVALID_ARG;
        if (gen.temperature > 1e-6f || gen.n_stop_seqs || gen.force_text)
            return FOVEA_KV_ERR_UNSUPPORTED;
        if (!std::isfinite(gen.top_p) || gen.top_p <= 0 || gen.top_p > 1)
            return FOVEA_KV_ERR_INVALID_ARG;
        std::vector<int32_t> ids;
        ids.reserve(gen.max_tokens);
        struct MeasuredPage {
            const std::string &id;
            const Page &page;
            double sum;
        };
        std::vector<MeasuredPage> gaze;
        if (gen.capture_gaze && cfg.enable_taps && api.gaze)
            for (const auto &[id, page] : pages)
                if (page.meta.mode != FOVEA_KV_PAGE_INACTIVE)
                    gaze.push_back({id, page, 0});
        std::vector<float> hidden;
        if (gen.capture_wsig && cfg.enable_taps && api.wsig)
            hidden.resize(model.n_embd);
        std::string text;
        StreamTransaction tx(*this, false);
        for (size_t i = 0; i < gen.max_tokens; ++i) {
            if (cfg.band2_ring_cap && stream_tokens >= cfg.band2_ring_cap) {
                result.stop_reason = FOVEA_KV_STOP_RING_LIMIT;
                break;
            }
            int32_t token = -1;
            auto st = api.sample(ctx, logits.data(), logits.size(), &token);
            if (st != FOVEA_KV_OK)
                return st;
            if (token == -1) {
                result.stop_reason = FOVEA_KV_STOP_EOG;
                break;
            }
            if (token < 0 || size_t(token) >= logits.size())
                return FOVEA_KV_ERR_CORRUPT;
            size_t len = 0;
            st = api.detokenize(ctx, &token, 1, nullptr, 0, &len);
            if (st != FOVEA_KV_OK)
                return st;
            if (len >= text.max_size() - text.size())
                return FOVEA_KV_ERR_CORRUPT;
            const size_t pos = text.size();
            text.resize(pos + len + 1);
            size_t wrote = 0;
            st = api.detokenize(ctx, &token, 1, &text[pos], len + 1, &wrote);
            if (st != FOVEA_KV_OK)
                return st;
            if (wrote != len)
                return FOVEA_KV_ERR_CORRUPT;
            text.resize(pos + len);
            st = feed(&token, 1, history.empty() ? 1 : history.back().loops,
                      hidden.empty() ? nullptr : hidden.data());
            if (st != FOVEA_KV_OK)
                return st;
            for (auto &row : gaze) {
                float mass = 0;
                st = api.gaze(ctx, row.page.handle, model.resolved_gaze_layer, &mass);
                if (st != FOVEA_KV_OK)
                    return st;
                if (!std::isfinite(mass) || mass < 0)
                    return FOVEA_KV_ERR_NONFINITE;
                row.sum += mass;
            }
            ids.push_back(token);
            if (!hidden.empty()) last_hidden = hidden;
            if (cfg.band2_ring_cap && stream_tokens == cfg.band2_ring_cap) {
                result.stop_reason = FOVEA_KV_STOP_RING_LIMIT;
                break;
            }
        }
        result.token_ids =
            static_cast<int32_t *>(std::malloc(std::max<size_t>(1, ids.size()) * sizeof(int32_t)));
        result.text = static_cast<char *>(std::malloc(text.size() + 1));
        if (!result.text || !result.token_ids) {
            fovea_kv_gen_result_free(&result);
            return FOVEA_KV_ERR_OOM;
        }
        if (!ids.empty())
            std::memcpy(result.token_ids, ids.data(), ids.size() * sizeof(int32_t));
        std::memcpy(result.text, text.c_str(), text.size() + 1);
        if (!hidden.empty()) {
            if (ids.empty()) hidden = last_hidden;
            if (!std::all_of(hidden.begin(), hidden.end(), [](float x) { return std::isfinite(x); })) {
                fovea_kv_gen_result_free(&result);
                return FOVEA_KV_ERR_NONFINITE;
            }
            result.query_wsig = static_cast<float *>(std::malloc(hidden.size() * sizeof(float)));
            if (!result.query_wsig) {
                fovea_kv_gen_result_free(&result);
                return FOVEA_KV_ERR_OOM;
            }
            std::copy(hidden.begin(), hidden.end(), result.query_wsig);
            result.query_wsig_dim = hidden.size();
        }
        if (!ids.empty() && !gaze.empty()) {
            result.page_gaze = static_cast<fovea_kv_gaze_entry_t *>(
                std::calloc(gaze.size(), sizeof(*result.page_gaze)));
            if (!result.page_gaze) {
                fovea_kv_gen_result_free(&result);
                return FOVEA_KV_ERR_OOM;
            }
            result.n_page_gaze = gaze.size();
            for (size_t i = 0; i < gaze.size(); ++i) {
                auto &dst = result.page_gaze[i];
                const auto &row = gaze[i];
                dst.label = ::strdup(row.id.c_str());
                if (!dst.label) {
                    fovea_kv_gen_result_free(&result);
                    return FOVEA_KV_ERR_OOM;
                }
                dst.n_tokens = row.page.meta.n_tokens;
                dst.raw_mass = row.sum / ids.size();
                dst.norm_mass = dst.raw_mass / dst.n_tokens;
                result.gaze_mass_sum += dst.raw_mass;
            }
        }
        tx.committed = true;
        result.n_tokens = ids.size();
        result.text_len = text.size();
        const auto usage = stats();
        result.kv_active = usage.kv_active;
        result.logical_pos = usage.logical_pos;
        return FOVEA_KV_OK;
    }
};
