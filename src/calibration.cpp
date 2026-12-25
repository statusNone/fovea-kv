// SPDX-License-Identifier: MIT
#include "calibration_internal.h"

#include <jansson.h>
#include "llama.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {
using Json = std::unique_ptr<json_t, decltype(&json_decref)>;
using Curve = std::vector<double>;
constexpr char schema[] = "fovea_calibration_v2";
constexpr int shifts[] = {0, 256, 512, 1024, 2048};
constexpr double tolerance = 1e-6;
constexpr double min_retention = 0.8;

constexpr char gaze_metric[] = "rotated_target_minus_max";
constexpr double min_band1_mass = 0.10;

// The final l_out can contain only selected output rows instead of the full page.
constexpr int last_candidate(int n) {
    return std::min(n - 2, (17 * n) / 20);
}
constexpr int first_candidate(int n) {
    return std::min(last_candidate(n), (2 * n + 4) / 5);
}
static_assert(first_candidate(2) == 0 && last_candidate(2) == 0);
static_assert(first_candidate(3) == 1 && last_candidate(3) == 1);
static_assert(first_candidate(4) == 2 && last_candidate(4) == 2);
int select_shift(json_t *rows, int context, double base, int tokens);

void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

void set(json_t *obj, const char *key, json_t *value) {
    if (json_object_set_new(obj, key, value))
        throw std::bad_alloc();
}

void append(json_t *array, json_t *value) {
    if (json_array_append_new(array, value))
        throw std::bad_alloc();
}

void curve(json_t *obj, const char *name, const Curve &values) {
    auto *array = json_array();
    set(obj, name, array);
    for (double v : values)
        append(array, json_real(v));
}

std::string metadata(llama_model *model, const std::string &key) {
    char value[256]{};
    int n = llama_model_meta_val_str(model, key.c_str(), value, sizeof(value));
    require(n < int(sizeof(value)), "oversized model metadata");
    return n > 0 ? value : "";
}

double cosine(const Curve &a, const Curve &b) {
    auto dot = [](const Curve &x, const Curve &y) {
        return std::inner_product(x.begin(), x.end(), y.begin(), 0.0);
    };
    double result = dot(a, b) / std::sqrt(dot(a, a) * dot(b, b));
    require(std::isfinite(result), "invalid signature");
    return result;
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

double reference_error(llama_model *model, int threads, llama_token page, llama_token query, int delta,
                       const std::vector<float> &actual, llama_token sink, bool continuation = false) {
    bool held = false;
    auto cp = llama_context_default_params();
    cp.cb_eval = hold_key;
    cp.cb_eval_user_data = &held;
    const bool hybrid = llama_model_is_hybrid(model);
    if (hybrid) {
        cp.n_seq_max = 2;
        cp.kv_unified = true;
    }
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, cp), llama_free);
    require(bool(ctx), "cannot initialize parity reference");
    auto decode = [&](llama_pos pos, llama_token token, bool output) {
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        require(bool(batch), "cannot allocate reference batch");
        int i = llama_batch_ext_add_token(batch.get(), 0, token);
        require(i >= 0 && llama_batch_ext_set_pos(batch.get(), i, &pos) &&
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
            require(data.size() && llama_state_seq_get_data_ext(ctx.get(), data.data(), data.size(),
                                                               seq, flags) == data.size(), "reference save");
            return data;
        };
        auto load = [&](int seq, const std::vector<uint8_t> &data) {
            require(llama_state_seq_set_data_ext(ctx.get(), data.data(), data.size(), seq, flags) ==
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
        require(!delta || !llama_memory_can_shift(mem) || held ||
                llama_model_rope_type(model) == LLAMA_ROPE_TYPE_NONE, "missing reference key shift");
    } else {
        decode(0, page, false);
        if (delta) llama_memory_seq_add(mem, 0, 0, 1, delta);
        decode(1 + delta, query, true);
        if (continuation) decode(2 + delta, query, true);
        require(!delta || held, "missing reference key shift");
    }
    const float *ref = llama_get_logits_ith(ctx.get(), -1);
    require(ref, "missing reference logits");
    double error = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(ref[i]), "nonfinite reference logits");
        error = std::max(error, std::abs(double(actual[i]) - ref[i]));
    }
    return error;
}

class Probes {
    LayerSweep &sweep;
    fovea_kv_t *h;
    fovea_kv_model_info_t info{};
    fovea_kv_arch_info_t layout{};
    bool global(size_t i) const {
        return layout.global_attn_mask[i / 64] & (uint64_t{1} << (i % 64));
    }
    llama_model *model;
    json_t *report;
    double conservation = 0;
    double base = 10000;
    int context = 0;
    size_t peak = 0;

    void check(fovea_kv_status_t rc) {
        if (rc != FOVEA_KV_OK)
            throw std::runtime_error(fovea_kv_last_error(h));
    }

    void reset() {
        check(fovea_kv_stream_reset(h));
        check(fovea_kv_pool_clear(h));
    }

    std::vector<int32_t> tokens(const char *text) {
        std::vector<int32_t> ids(128);
        size_t count = 0;
        check(fovea_kv_tokenize(h, text, false, ids.data(), ids.size(), &count));
        require(count > 0, "empty probe tokenization");
        ids.resize(count);
        return ids;
    }

    void mount(const char *id, const char *text, int delta = 0) {
        if (text)
            check(fovea_kv_pool_encode_page(h, id, text, nullptr));
        check(fovea_kv_pool_set_state(h, id, delta ? FOVEA_KV_PAGE_BOKEH : FOVEA_KV_PAGE_SHARP, delta));
    }

    void probe(const char *prompt, size_t slots) {
        sweep.gaze.assign(info.n_layer, {});
        check(fovea_kv_stream_begin(h, prompt, nullptr));
        for (size_t i = 0; i < sweep.gaze.size(); ++i) {
            if (!global(i)) continue;
            const auto &g = sweep.gaze[i];
            require(g.valid && g.page_raw.size() == slots, "missing layer attention");
            conservation =
                std::max({conservation, g.max_head_err, std::abs(g.mass_sum - 1), std::abs(g.pad_mass)});
            require(conservation <= tolerance, "attention conservation exceeds 1e-6");
        }
    }

    std::vector<float> logits() {
        std::vector<float> values(info.vocab_size);
        size_t n = 0;
        check(fovea_kv_get_logits(h, values.data(), values.size(), &n));
        require(n && n == values.size(), "missing logits");
        for (float v : values)
            require(std::isfinite(v), "nonfinite logits");
        return values;
    }

    void architecture() {
        check(fovea_kv_arch_info(h, &layout));
        auto rope = llama_model_rope_type(model);
        require(layout.is_hybrid || (info.memory_can_shift &&
                (rope == LLAMA_ROPE_TYPE_NORM || rope == LLAMA_ROPE_TYPE_NEOX)),
                "unsupported position encoding");
        const int window = llama_model_n_swa(model);
        set(report, "arch_kind", json_string(window ? "SWA_GLOBAL" : !layout.is_hybrid ? "PURE_GQA" :
            layout.is_nope ? "HYBRID_RECURRENT_NOPE" : "HYBRID_RECURRENT_ROPE"));
        set(report, "kv_bytes_per_token", json_integer(layout.kv_bytes_per_token));
        set(report, "n_global_attn_layers", json_integer(layout.n_global_attn_layers));
        auto *ids = json_array();
        set(report, "global_attn_layers", ids);
        for (unsigned i = 0; i < layout.n_layer; ++i)
            if (global(i)) append(ids, json_integer(i));
        set(report, "bokeh_mode", json_string(layout.is_nope ? "nope_paginate" : "rope"));
        set(report, "bokeh_supported", json_boolean(layout.rope_bokeh_supported));
        int train = llama_model_n_ctx_train(model);
        context = std::min(train, window ? std::min(4096, window) : 4096);
        auto arch = metadata(model, "general.architecture");
        auto freq = metadata(model, arch + ".rope.freq_base");
        if (!freq.empty()) {
            auto end = freq.data() + freq.size();
            auto parsed = std::from_chars(freq.data(), end, base);
            require(parsed.ec == std::errc() && parsed.ptr == end, "invalid RoPE base");
        }
        auto scaling = metadata(model, arch + ".rope.scaling.type");
        double scale = llama_model_rope_freq_scale_train(model);
        require(!arch.empty() && base >= 1 && std::isfinite(base) && scale > 0 && std::isfinite(scale) &&
                    context >= 256 && info.n_layer >= 2 && info.n_layer <= 4096 && info.n_head &&
                    info.n_head_kv && info.n_embd,
                "invalid architecture");
        set(report, "architecture", json_string(arch.c_str()));
        set(report, "n_layer", json_integer(info.n_layer));
        set(report, "n_head", json_integer(info.n_head));
        set(report, "n_head_kv", json_integer(info.n_head_kv));
        set(report, "n_embd", json_integer(info.n_embd));
        set(report, "n_ctx_train", json_integer(train));
        set(report, "n_ctx", json_integer(context));
        set(report, "rope_freq_base", layout.is_nope ? json_null() : json_real(base));
        set(report, "rope_freq_scale", layout.is_nope ? json_null() : json_real(scale));
        set(report, "rope_scaling", json_string(scaling.empty() ? "none" : scaling.c_str()));
        set(report, "sliding_window", json_integer(window));
        set(report, "recurrent", json_false());
        set(report, "hybrid", json_boolean(layout.is_hybrid));
        if (arch == "dory2") {
            set(report, "kv_cache_mode", json_string("last_loop"));
            set(report, "num_loops", json_integer(std::stoi(metadata(model, "dory2.num_loops"))));
        }
    }

    bool parity(int threads) {
        std::vector<const char *> words;
        for (auto word : {"cat", "yes", "a", "b", "1", "2", ".", "?"}) {
            if (tokens(word).size() == 1)
                words.push_back(word);
            if (words.size() == 2)
                break;
        }
        require(words.size() == 2, "cannot form single-token parity probe");
        std::vector<float> sharp;
        if (layout.is_hybrid) {
            check(fovea_kv_set_sinks_text(h, words[1], nullptr));
            sweep.check_state = true;
        }
        auto run = [&](int delta) {
            const int gap = layout.is_nope ? 0 : delta;
            sweep.state_verified = false;
            mount("page", words[0], gap);
            probe(words[1], 1);
            fovea_kv_stats_t stats{};
            check(fovea_kv_pool_stats(h, &stats));
            require(stats.logical_pos == unsigned(2 + layout.is_hybrid + gap) && stats.kv_active == unsigned(2 + layout.is_hybrid),
                    "incorrect hollow-gap positions");
            auto actual = logits();
            if (!delta)
                sharp = actual;
            else if (layout.is_nope)
                require(actual == sharp, "unstable NoPE logits");
            else
                require(actual != sharp, "hollow gap had no effect on logits");
            double err =
                reference_error(model, threads, tokens(words[0])[0], tokens(words[1])[0], delta, actual, tokens(words[1])[0]);
            set(report, delta ? (layout.is_nope ? "gap16_logit_error" : "bokeh16_logit_error") : "sharp_logit_error", json_real(err));
            require(err == 0, "logit parity failed");
            if (delta && llama_model_n_swa(model) && !layout.is_nope) {
                check(fovea_kv_stream_append(h, words[1], nullptr, nullptr));
                auto next = reference_error(model, threads, tokens(words[0])[0], tokens(words[1])[0],
                                            delta, logits(), tokens(words[1])[0], true);
                set(report, "bokeh16_continuation_error", json_real(next));
                require(next == 0, "post-shift continuation parity failed");
            }
            require(!layout.is_hybrid || sweep.state_verified, "missing recurrent verification");
            reset();
        };
        run(0);
        const bool swa = llama_model_n_swa(model) > 0;
        if (swa && layout.is_nope) return false;
        const double sharp_conservation = conservation;
        try {
            run(16);
        } catch (const std::runtime_error &e) {
            if (!swa) throw;
            set(report, "bokeh_rejection", json_string(e.what()));
            reset();
            conservation = sharp_conservation;
            return false;
        }
        if (layout.is_hybrid) {
            sweep.check_state = false;
            set(report, "recurrent_state_bleed", json_real(0));
            check(fovea_kv_set_sinks_text(h, "Reference entries:\n", nullptr));
        }
        return !layout.is_nope;
    }

    void needle() {
        constexpr const char *pages[] = {
            "The code for box B is red.\n", "The table is made of wood.\n", "The train leaves at noon.\n"
        };
        constexpr const char *queries[] = {
            "What color is assigned to box B? Answer:", "Which color belongs to box B? Answer:"
        };
        constexpr size_t slots = std::size(pages);
        static_assert(slots == 3);
        Curve gaze(info.n_layer), minimum(info.n_layer, 1.0);
        // Each page visits each position once. Always score the same target
        // against the stronger distractor in the actual mounted order.
        for (size_t target = 0; target < slots; ++target) {
            for (size_t i = 0; i < slots; ++i)
                mount(std::to_string(i).c_str(), pages[(i + slots - target) % slots]);
            for (const auto *query : queries) {
                // Release the previous prompt before decoding. Its cells would
                // otherwise affect the placement of this independent trial.
                check(fovea_kv_stream_reset(h));
                probe(query, slots);
                for (size_t layer = 0; layer < info.n_layer; ++layer) {
                    if (!global(layer)) continue;
                    const auto &mass = sweep.gaze[layer].page_raw;
                    double total = std::accumulate(mass.begin(), mass.end(), 0.0);
                    minimum[layer] = std::min(minimum[layer], total);
                    double other = std::max(mass[(target + 1) % slots], mass[(target + 2) % slots]);
                    gaze[layer] += mass[target] - other;
                }
            }
            reset();
        }
        for (size_t i = 0; i < gaze.size(); ++i)
            gaze[i] = minimum[i] < min_band1_mass ? 0 : gaze[i] / (slots * std::size(queries));
        peak = std::max_element(gaze.begin(), gaze.end()) - gaze.begin();
        require(gaze[peak] > 0, "no discriminative needle attention");
        set(report, "gaze_metric", json_string(gaze_metric));
        curve(report, "per_layer_gaze", gaze);
        set(report, "peak_gaze_layer", json_integer(peak));
        set(report, "peak_gaze_depth", json_real(double(peak) / info.n_layer));
    }

    void semantics() {
        // Each pair shares a concept. All other concepts provide matched negatives.
        // Standardize each feature across the token-mean page signatures to keep
        // large common residual components from dominating cosine similarity.
        const char *pairs[][2] = {{"The physician treats sick patients.", "The doctor cares for patients."},
                                  {"The train arrives at the station.", "The train reaches the platform."},
                                  {"The rain soaked the garden.", "The garden got wet in a shower."},
                                  {"The chef baked bread.", "The cook made a loaf of bread."},
                                  {"The child plays the piano.", "The boy performs music on a piano."},
                                  {"The ship crossed the sea.", "The ship sailed across the ocean."},
                                  {"The banker approved a loan.", "The lender agreed to provide a loan."},
                                  {"The mechanic repaired a car.", "The technician fixed the car."}};
        using Layers = std::vector<Curve>;
        std::vector<Layers> features;
        unsigned low = first_candidate(info.n_layer), high = last_candidate(info.n_layer);
        for (auto &pair : pairs) {
            for (auto text : pair) {
                sweep.sums.assign(high + 1, Curve(info.n_embd));
                sweep.counts.assign(high + 1, 0);
                fovea_kv_page_meta_t meta{};
                check(fovea_kv_pool_encode_page(h, "pair", text, &meta));
                for (unsigned i = low; i <= high; ++i)
                    require(meta.n_tokens && sweep.counts[i] == meta.n_tokens, "incomplete signature");
                for (auto &row : sweep.sums)
                    for (auto &v : row)
                        v /= meta.n_tokens;
                features.emplace_back(std::move(sweep.sums));
                sweep.sums.clear();
            }
        }
        auto *margins = json_array();
        set(report, "per_layer_wsig_margin", margins);
        double best = -3;
        unsigned layer = low;
        for (unsigned i = 0; i < info.n_layer; ++i) {
            if (i < low || i > high) {
                append(margins, json_null());
                continue;
            }
            Curve center(info.n_embd);
            for (auto &f : features)
                for (size_t k = 0; k < center.size(); ++k)
                    center[k] += f[i][k] / features.size();
            for (auto &f : features)
                for (size_t k = 0; k < center.size(); ++k)
                    f[i][k] -= center[k];
            Curve variance(info.n_embd);
            for (auto &f : features)
                for (size_t k = 0; k < center.size(); ++k)
                    variance[k] += f[i][k] * f[i][k];
            for (auto &f : features)
                for (size_t k = 0; k < center.size(); ++k)
                    f[i][k] /= std::sqrt(variance[k] + 1e-12);
            double margin = 0;
            for (size_t a = 0; a < features.size(); ++a) {
                margin += cosine(features[a][i], features[a ^ 1][i]);
                for (size_t b = 0; b < features.size(); ++b)
                    if (a / 2 != b / 2)
                        margin -= cosine(features[a][i], features[b][i]) / (features.size() - 2);
            }
            margin /= features.size();
            append(margins, json_real(margin));
            if (margin > best) {
                best = margin;
                layer = i;
            }
        }
        require(best > 0, "no positive semantic margin");
        set(report, "peak_wsig_layer", json_integer(layer));
        reset();
    }

    void bokeh() {
        auto *rows = json_array();
        set(report, "bokeh_sweep", rows);
        const char *bg = "The code for box A is blue.\n";
        const char *fg = "The code for box B is red.\n";
        const char *prompt = "The code for box B is";
        size_t length = tokens(bg).size() + tokens(fg).size() + tokens(prompt).size();
        // Score the continuation in context. Standalone tokenization may add a
        // word boundary or a leading space absent from the full sentence.
        auto prefix = tokens(prompt);
        auto full = tokens("The code for box B is red");
        require(full.size() > prefix.size() && std::equal(prefix.begin(), prefix.end(), full.begin()),
                "unstable recall token boundary");
        int target = full[prefix.size()];
        set(report, "bokeh_tokens", json_integer(length));
        double baseline = 0;
        for (int d : shifts) {
            if (length + d + 4 >= size_t(context) || d > base)
                continue;
            if (!d) {
                mount("background", bg);
                mount("foreground", fg);
            } else {
                check(fovea_kv_stream_reset(h));
                mount("background", nullptr, d);
            }
            probe(prompt, 2);
            const auto &mass = sweep.gaze[peak].page_raw;
            double contrast = std::log((mass[1] + 1e-9) / (mass[0] + 1e-9));
            auto scores = logits();
            double top = *std::max_element(scores.begin(), scores.end()), total = 0;
            for (double v : scores)
                total += std::exp(v - top);
            double recall = std::exp(scores.at(target) - top) / total;
            if (!d)
                baseline = recall;
            bool safe = recall > 0 && recall >= baseline * min_retention;

            append(rows, json_pack("{s:i,s:f,s:f,s:f,s:f,s:b}", "delta", d, "foreground", mass[1],
                                   "background", mass[0], "log_contrast", contrast, "recall_probability",
                                   recall, "safe", int(safe)));
        }
        require(baseline > 0, "no usable recall baseline");
        set(report, "recommended_bokeh_delta", json_integer(select_shift(rows, context, base, length)));
        reset();
    }

    // Reverse the old and new values. Neither value nor its token identity
    // alone should explain a win in both orientations.
    int conflict(int delta) {
        const char *prompt = "The current code is";
        auto prefix = tokens(prompt);
        auto red = tokens("The current code is red"), blue = tokens("The current code is blue");
        require(red.size() == prefix.size() + 1 && blue.size() == prefix.size() + 1 &&
                std::equal(prefix.begin(), prefix.end(), red.begin()) &&
                std::equal(prefix.begin(), prefix.end(), blue.begin()), "unstable conflict tokenization");
        int wins = 0;
        for (int i = 0; i < 2; ++i) {
            mount("old", i ? "The code is red.\n" : "The code is blue.\n", delta);
            mount("new", i ? "The code is blue.\n" : "The code is red.\n");
            probe(prompt, 2);
            auto scores = logits();
            const int greedy = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
            wins += greedy == (i ? blue.back() : red.back());
            reset();
        }
        set(report, delta ? "conflict_wins" : "sharp_conflict_wins", json_integer(wins));
        return wins;
    }

    void primacy() {
        for (auto id : {"a", "b", "c"})
            mount(id, "A plain sheet of paper.\n");
        Curve bias(3);
        for (auto [key, prompt] : {std::pair{"question_mass", "What is listed?"},
                                   std::pair{"instruction_mass", "List the items.\nAnswer:"}}) {
            check(fovea_kv_stream_reset(h));
            probe(prompt, 3);
            const auto &mass = sweep.gaze[peak].page_raw;
            double total = std::accumulate(mass.begin(), mass.end(), 0.0);
            require(total > 0, "no neutral attention");
            for (size_t i = 0; i < bias.size(); ++i)
                bias[i] += mass[i] / (2 * total);
            curve(report, key, mass);
        }
        curve(report, "slot_primacy_bias", bias);
    }

  public:
    Probes(fovea_kv_t *handle, LayerSweep &layers, json_t *obj) : sweep(layers), h(handle), report(obj) {}
    void run(int threads) {
        check(fovea_kv_model_info(h, &info));
        require(info.open_nvidia_fds == 0, "CPU isolation failed");
        std::string digest;
        model = attach_sweep(h, sweep, digest);
        set(report, "gguf_sha256", json_string(digest.c_str()));
        architecture();
        const bool swa = llama_model_n_swa(model) > 0;
        bool optics = parity(threads);
        needle();
        semantics();
        if (swa && optics) {
            double sharp_conservation = conservation;
            try {
                bokeh();
                int candidate = json_integer_value(json_object_get(report, "recommended_bokeh_delta"));
                const int flat = conflict(0);
                optics = candidate > 0 && conflict(candidate) == 2 && flat < 2;
                if (!optics) set(report, "bokeh_rejection", json_string("conflict gate failed"));
            } catch (const std::runtime_error &e) {
                reset();
                optics = false;
                set(report, "bokeh_rejection", json_string(e.what()));
            }
            if (!optics) conservation = sharp_conservation;
        }
        if (!optics) {
            set(report, "bokeh_supported", json_false());
            set(report, "bokeh_mode", json_string("nope_paginate"));
            set(report, "recommended_bokeh_delta", json_integer(0));
            set(report, "bokeh_sweep", json_array());
        } else if (!swa) bokeh();
        set(report, "bokeh_delta", json_incref(json_object_get(report, "recommended_bokeh_delta")));
        primacy();
        check(fovea_kv_model_info(h, &info));
        require(info.open_nvidia_fds == 0, "CPU isolation failed");
        set(report, "open_nvidia_fds", json_integer(info.open_nvidia_fds));
        set(report, "conservation_error", json_real(conservation));
    }
};
} // namespace

fovea_kv_status_t fovea_kv_calibrate(const char *path, int32_t threads, char *out, size_t cap) try {
    if (!out || !cap)
        return FOVEA_KV_ERR_INVALID_ARG;
    *out = 0;
    Json obj(json_object(), json_decref);
    set(obj.get(), "schema", json_string(schema));
    fovea_kv_status_t status = FOVEA_KV_OK;
    try {
        require(threads > 0 && threads <= 256, "threads must be in [1,256]");
        fovea_kv_config_t cfg{};
        fovea_kv_config_default(&cfg);
        cfg.model_path = path;
        cfg.threads = threads;
        cfg.ngl = 0;
        // The normal page tap runs alongside the sweep. Avoid the final layer
        // even on small models where automatic depth would round up to it.
        cfg.wsig_layer = 0;
        cfg.n_ctx = 4096;
        cfg.band1_max_slots = 4;
        fovea_kv_t *raw = nullptr;
        char error[512]{};
        status = fovea_kv_open(&cfg, &raw, error, sizeof(error));
        require(status == FOVEA_KV_OK, error);
        LayerSweep sweep;
        std::unique_ptr<fovea_kv_t, decltype(&fovea_kv_close)> handle(raw, fovea_kv_close);
        Probes(raw, sweep, obj.get()).run(threads);
        set(obj.get(), "compatible", json_true());
    } catch (const std::runtime_error &e) {
        set(obj.get(), "compatible", json_false());
        set(obj.get(), "reason", json_string(e.what()));
        if (status == FOVEA_KV_OK)
            status = FOVEA_KV_ERR_INVALID_ARG;
    }
    size_t size = json_dumpb(obj.get(), out, cap, JSON_INDENT(2));
    if (!size || size >= cap) {
        *out = 0;
        return FOVEA_KV_ERR_BUFFER_TOO_SMALL;
    }
    out[size] = 0;
    return status;
} catch (const std::bad_alloc &) {
    return FOVEA_KV_ERR_OOM;
} catch (...) {
    return FOVEA_KV_ERR_INTERNAL;
}

namespace {
double number(json_t *value, double low, double high) {
    double x = json_number_value(value);
    require(json_is_number(value) && std::isfinite(x) && x >= low && x <= high, "invalid number");
    return x;
}

int integer(json_t *obj, const char *key, int low, int high) {
    auto *v = json_object_get(obj, key);
    require(json_is_integer(v), "expected integer");
    return int(number(v, low, high));
}

std::string_view string_field(json_t *obj, const char *key) {
    const char *s = json_string_value(json_object_get(obj, key));
    require(s && *s, "missing string");
    return s;
}

int peak_index(json_t *values, int n, bool semantic) {
    require(json_array_size(values) == size_t(n), "wrong curve length");
    double best = 0;
    int peak = -1;
    for (int i = 0; i < n; ++i) {
        auto *item = json_array_get(values, i);
        if (semantic && (i < first_candidate(n) || i > last_candidate(n))) {
            require(json_is_null(item), "unexpected candidate");
            continue;
        }
        double value = semantic ? number(item, -2, 2) : number(item, -1 - tolerance, 1 + tolerance);
        if (value > best) {
            peak = i;
            best = value;
        }
    }
    return peak;
}

void validate_slots(json_t *obj) {
    auto *bias = json_object_get(obj, "slot_primacy_bias");
    size_t n = json_array_size(bias);
    require(n >= 2 && n <= 4, "invalid slot count");
    Curve expected(n);
    for (auto key : {"question_mass", "instruction_mass"}) {
        auto *row = json_object_get(obj, key);
        require(json_array_size(row) == n, "invalid mass count");
        double sum = 0;
        for (size_t i = 0; i < n; ++i)
            sum += number(json_array_get(row, i), 0, 1 + tolerance);
        require(sum > 0 && sum <= 1 + tolerance, "invalid total mass");
        for (size_t i = 0; i < n; ++i)
            expected[i] += json_number_value(json_array_get(row, i)) / (2 * sum);
    }
    for (size_t i = 0; i < n; ++i)
        require(std::abs(expected[i] - number(json_array_get(bias, i), 0, 1)) <= tolerance,
                "invalid slot weight");
}

int select_shift(json_t *rows, int context, double base, int tokens) {
    auto size = json_array_size(rows);
    size_t expected = std::count_if(std::begin(shifts), std::end(shifts),
                                    [&](int d) { return d + tokens + 4 < context && d <= base; });
    require(size && size == expected, "invalid sweep length");
    int selected = 0;
    double best = -INFINITY, baseline = 0;
    for (size_t i = 0; i < size; ++i) {
        auto *row = json_array_get(rows, i);
        int delta = integer(row, "delta", 0, FOVEA_KV_MAX_BOKEH_DELTA);
        require(delta == shifts[i] && delta < context && delta <= base, "invalid shift");
        double fg = number(json_object_get(row, "foreground"), 0, 1 + tolerance);
        double bg = number(json_object_get(row, "background"), 0, 1 + tolerance);
        double score = number(json_object_get(row, "log_contrast"), -21, 21);
        require(fg + bg <= 1 + tolerance &&
                    std::abs(score - std::log((fg + 1e-9) / (bg + 1e-9))) <= tolerance,
                "invalid contrast");
        double recall = number(json_object_get(row, "recall_probability"), 0, 1);
        if (!i)
            baseline = recall;
        bool safe = recall > 0 && recall >= baseline * min_retention;
        require(baseline > 0 && json_object_get(row, "safe") == json_boolean(safe), "invalid recall");
        if (safe && score > best) {
            selected = delta;
            best = score;
        }
    }
    return selected;
}
} // namespace

fovea_kv_status_t fovea_kv_load_profile(const char *path, bool strict_hash, fovea_kv_config_t *cfg,
                                        int32_t *delta) try {
    if (!path || !*path || !cfg || !delta || (strict_hash && (!cfg->model_path || !*cfg->model_path)))
        return FOVEA_KV_ERR_INVALID_ARG;
    std::vector<uint8_t> bytes;
    if (!read_profile_bytes(path, bytes))
        return FOVEA_KV_ERR_IO;
    Json profile(json_loadb(reinterpret_cast<const char *>(bytes.data()), bytes.size(),
                            JSON_REJECT_DUPLICATES, nullptr),
                 json_decref);
    auto *obj = profile.get();
    if (!json_is_object(obj) || !json_is_true(json_object_get(obj, "compatible")) ||
        string_field(obj, "gaze_metric") != gaze_metric)
        return FOVEA_KV_ERR_CORRUPT;
    const bool legacy = string_field(obj, "schema") == "fovea_calibration_v1";
    if (!legacy && string_field(obj, "schema") != schema)
        return FOVEA_KV_ERR_CORRUPT;
    auto hash = string_field(obj, "gguf_sha256");
    constexpr char hex[] = "0123456789abcdef";
    if (hash.size() != 64 || hash.find_first_not_of(hex) != hash.npos)
        return FOVEA_KV_ERR_CORRUPT;
    int n = integer(obj, "n_layer", 2, 4096);
    int g = integer(obj, "peak_gaze_layer", 0, n - 1);
    int w = integer(obj, "peak_wsig_layer", 0, n - 1);
    int d = integer(obj, "recommended_bokeh_delta", 0, FOVEA_KV_MAX_BOKEH_DELTA);
    string_field(obj, "architecture");
    string_field(obj, "rope_scaling");
    integer(obj, "n_embd", 1, INT32_MAX);
    int heads = integer(obj, "n_head", 1, INT32_MAX);
    integer(obj, "n_head_kv", 1, heads);
    int train = integer(obj, "n_ctx_train", 256, INT32_MAX);
    int ctx = integer(obj, "n_ctx", 256, std::min(train, 4096));
    const bool no_freq = !legacy && (string_field(obj, "arch_kind") == "HYBRID_RECURRENT_NOPE" ||
        (string_field(obj, "arch_kind") == "SWA_GLOBAL" && string_field(obj, "architecture") == "muse-glimmer"));
    double base = 0;
    if (no_freq) {
        require(json_is_null(json_object_get(obj, "rope_freq_base")) &&
                json_is_null(json_object_get(obj, "rope_freq_scale")), "unexpected NoPE frequency");
    } else {
        base = number(json_object_get(obj, "rope_freq_base"), 1, 1e38);
        number(json_object_get(obj, "rope_freq_scale"), 1e-38, 1e38);
    }
    integer(obj, "open_nvidia_fds", 0, 0);
    const int window = integer(obj, "sliding_window", 0, legacy ? 0 : INT32_MAX);
    auto *hybrid = json_object_get(obj, "hybrid");
    require(json_is_false(json_object_get(obj, "recurrent")) && json_is_boolean(hybrid) &&
            (!legacy || json_is_false(hybrid)), "unsupported architecture");
    bool nope = false, paginate = false;
    if (!legacy) {
        auto kind = string_field(obj, "arch_kind");
        nope = no_freq;
        paginate = nope || (window && d == 0);
        if (window && !paginate) {
            number(json_object_get(obj, "bokeh16_continuation_error"), 0, 0);
            integer(obj, "conflict_wins", 2, 2);
            integer(obj, "sharp_conflict_wins", 0, 1);
        }
        require((kind == "SWA_GLOBAL") == (window > 0) && (!window || ctx <= window), "invalid sliding window");
        require(kind == "PURE_GQA" || kind == "HYBRID_RECURRENT_ROPE" || nope || kind == "SWA_GLOBAL", "unknown architecture");
        require(json_is_true(hybrid) == (kind == "HYBRID_RECURRENT_ROPE" || kind == "HYBRID_RECURRENT_NOPE") &&
                string_field(obj, "bokeh_mode") == (paginate ? "nope_paginate" : "rope") &&
                json_object_get(obj, "bokeh_supported") == json_boolean(!paginate) &&
                integer(obj, "bokeh_delta", 0, FOVEA_KV_MAX_BOKEH_DELTA) == d, "inconsistent architecture");
        int count = integer(obj, "n_global_attn_layers", 1, n);
        auto *ids = json_object_get(obj, "global_attn_layers");
        require(json_array_size(ids) == size_t(count) && (window ? count < n : json_is_true(hybrid) || count == n),
                "wrong global count");
        integer(obj, "kv_bytes_per_token", 1, INT32_MAX);
        int prev = -1;
        auto *gaze = json_object_get(obj, "per_layer_gaze");
        for (int i = 0; i <= count; ++i) {
            auto *id = json_array_get(ids, i);
            require(i == count || json_is_integer(id), "invalid layer index");
            int layer = i == count ? n : int(number(id, prev + 1, n - 1));
            for (int j = prev + 1; j < layer; ++j)
                number(json_array_get(gaze, j), 0, 0);
            prev = layer;
        }
        if (json_is_true(hybrid)) number(json_object_get(obj, "recurrent_state_bleed"), 0, 0);
        if (paginate) require(!d && json_is_array(json_object_get(obj, "bokeh_sweep")) &&
                          !json_array_size(json_object_get(obj, "bokeh_sweep")), "invalid NoPE sweep");
    }
    for (auto key : {"sharp_logit_error", nope ? "gap16_logit_error" : "bokeh16_logit_error"})
        if (!(window && paginate && std::strcmp(key, "sharp_logit_error")))
            require(number(json_object_get(obj, key), 0, legacy ? 0.01 : 0) < 0.01, "failed parity");
    number(json_object_get(obj, "conservation_error"), 0, tolerance);
    double depth = number(json_object_get(obj, "peak_gaze_depth"), 0, 1);
    if (std::abs(depth - double(g) / n) > tolerance ||
        peak_index(json_object_get(obj, "per_layer_gaze"), n, false) != g ||
        peak_index(json_object_get(obj, "per_layer_wsig_margin"), n, true) != w ||
        (!paginate && select_shift(json_object_get(obj, "bokeh_sweep"), ctx, base,
                               integer(obj, "bokeh_tokens", 3, ctx)) != d))
        return FOVEA_KV_ERR_CORRUPT;
    validate_slots(obj);
    if (strict_hash || window) {
        if (!cfg->model_path || !*cfg->model_path) return FOVEA_KV_ERR_INVALID_ARG;
        std::array<uint8_t, 32> digest{};
        uint64_t size;
        std::string error;
        if (!model_digest(cfg->model_path, digest, size, error, false))
            return FOVEA_KV_ERR_IO;
        for (size_t i = 0; i < digest.size(); ++i) {
            if (hash[2 * i] != hex[digest[i] >> 4] || hash[2 * i + 1] != hex[digest[i] & 15])
                return FOVEA_KV_ERR_CORRUPT;
        }
    }
    if (window) remember_swa_profile(std::string(hash), g, w, d);
    cfg->gaze_layer = g;
    cfg->wsig_layer = w;
    *delta = d;
    return FOVEA_KV_OK;
} catch (const std::runtime_error &) {
    return FOVEA_KV_ERR_CORRUPT;
} catch (const std::bad_alloc &) {
    return FOVEA_KV_ERR_OOM;
} catch (...) {
    return FOVEA_KV_ERR_INTERNAL;
}
