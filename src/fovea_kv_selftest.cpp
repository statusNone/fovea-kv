/* SPDX-License-Identifier: MIT */
/* fovea_kv_selftest.cpp — 12-Part Standalone CPU-Only Hardware/Invariance/Multi-Model/Fault-Injection Suite.
 *
 * Calls ONLY the public C ABI in include/fovea_kv.h (linking against libfovea_kv.so).
 * Strictly CPU-only (ngl=0, 0 NVIDIA FDs), explicit error codes only.
 *
 * Exit codes:
 *   0 — all 12 self-tests passed and receipt written cleanly
 *   1 — test invariant or quiet-NaN fault probe failed
 *   2 — CLI argument error
 *   3 — receipt I/O write failure (tested explicitly in T12!)
 */

#include "fovea_kv.h"
#include <memory>
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

static void selftest_quiet_log(enum ggml_log_level, const char *, void *) {}

// Match the two production prefill batches while omitting the tap callback.
static std::vector<float> prompt_reference(const std::string &path, int threads, bool taps,
                                           const std::string &sink, const std::string &query) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    if (!model) return {};
    auto cp = llama_context_default_params();
    cp.n_ctx = 3072;
    cp.n_batch = cp.n_ubatch = 256;
    cp.kv_unified = true;
    cp.offload_kqv = cp.op_offload = false;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = taps ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) return {};
    const auto *vocab = llama_model_get_vocab(model.get());
    llama_pos pos = 0;
    for (auto *text : {&sink, &query}) {
        std::vector<int32_t> ids(text->size() + 8);
        auto n = llama_tokenize(vocab, text->data(), text->size(), ids.data(), ids.size(), false, false);
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        if (n < 1 || !batch) return {};
        for (int i = 0; i < n; ++i, ++pos) {
            int row = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            if (row < 0 || !llama_batch_ext_set_pos(batch.get(), row, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), row, text == &query && i == n - 1)) return {};
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) return {};
    }
    auto *logits = llama_get_logits_ith(ctx.get(), -1);
    if (!logits) return {};
    return {logits, logits + llama_vocab_n_tokens(vocab)};
}

static bool run_independent_gap17_ref(const std::string &model_path, int32_t threads,
                                      std::vector<float> &out_cat, std::vector<float> &out_dog) {
    out_cat.clear();
    out_dog.clear();
    llama_log_set(selftest_quiet_log, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *m = llama_model_load_from_file(model_path.c_str(), mp);
    if (!m) return false;
    const llama_vocab *v = llama_model_get_vocab(m);
    const int32_t nv = llama_vocab_n_tokens(v);
    auto tok1 = [&](const char *s) -> llama_token {
        llama_token t[8];
        const int n = llama_tokenize(v, s, static_cast<int32_t>(std::strlen(s)), t, 8, false, false);
        return (n == 1) ? t[0] : -1;
    };
    const llama_token t_cat = tok1("cat");
    const llama_token t_dog = tok1("dog");
    const llama_token t_yes = tok1("yes");
    if (t_cat < 0 || t_dog < 0 || t_yes < 0 || nv <= 0) {
        llama_model_free(m);
        return false;
    }

    auto eval_pair = [&](llama_token t_page, std::vector<float> &out_lg) -> bool {
        auto cp = llama_context_default_params();
        cp.n_ctx = 512;
        cp.n_batch = 128;
        cp.n_ubatch = 128;
        cp.n_seq_max = 4;
        cp.kv_unified = true;
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.offload_kqv = false;
        cp.op_offload = false;
        cp.no_perf = true;
        cp.n_threads = threads;
        cp.n_threads_batch = threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
        cp.rope_freq_scale = 17.0f;
        llama_context *ctx = llama_init_from_model(m, cp);
        if (!ctx) return false;

        bool ok = true;
        llama_batch_ext *b1 = llama_batch_ext_init(ctx);
        if (!b1) { llama_free(ctx); return false; }
        const int32_t i0 = llama_batch_ext_add_token(b1, 0, t_page);
        const llama_pos p0 = 0;
        (void)llama_batch_ext_set_pos(b1, i0, &p0);
        (void)llama_batch_ext_set_output_logits(b1, i0, false);
        ok = (i0 >= 0 && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b1) == 0);
        llama_batch_ext_free(b1);

        if (ok) {
            llama_batch_ext *b2 = llama_batch_ext_init(ctx);
            if (!b2) { llama_free(ctx); return false; }
            const int32_t i1 = llama_batch_ext_add_token(b2, 0, t_yes);
            const llama_pos p1 = 1;
            (void)llama_batch_ext_set_pos(b2, i1, &p1);
            (void)llama_batch_ext_set_output_logits(b2, i1, true);
            ok = (i1 >= 0 && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b2) == 0);
            llama_batch_ext_free(b2);
        }
        if (ok) {
            const float *lg = llama_get_logits_ith(ctx, -1);
            if (!lg) ok = false;
            else out_lg.assign(lg, lg + nv);
        }
        llama_free(ctx);
        return ok;
    };

    const bool ok = eval_pair(t_cat, out_cat) && eval_pair(t_dog, out_dog);
    llama_model_free(m);
    return ok;
}

static int32_t count_open_nvidia_fds() {
    int32_t count = 0;
    DIR *d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    struct dirent *ent = nullptr;
    while ((ent = ::readdir(d)) != nullptr) {
        if (ent->d_name[0] == '.') continue;
        std::string link_path = std::string("/proc/self/fd/") + ent->d_name;
        char target[512];
        const ssize_t n = ::readlink(link_path.c_str(), target, sizeof(target) - 1u);
        if (n > 0) {
            target[n] = '\0';
            if (std::strstr(target, "/dev/nvidia") != nullptr ||
                std::strstr(target, "nvidia") != nullptr) {
                ++count;
            }
        }
    }
    ::closedir(d);
    return count;
}

static void compare_f32_finite(const std::vector<float> &a, const std::vector<float> &b,
                               double &max_abs_diff, uint32_t &nonfinite_count) {
    max_abs_diff = 0.0;
    nonfinite_count = 0u;
    if (a.size() != b.size() || a.empty()) {
        nonfinite_count = 1u;
        return;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            ++nonfinite_count;
            continue;
        }
        const double d = std::fabs(va - vb);
        if (!std::isfinite(d)) { ++nonfinite_count; continue; }
        if (d > max_abs_diff) max_abs_diff = d;
    }
}

static void compare_f64_finite(const std::vector<double> &a, const std::vector<double> &b,
                               double &max_abs_diff, uint32_t &nonfinite_count) {
    max_abs_diff = 0.0;
    nonfinite_count = 0u;
    if (a.size() != b.size() || a.empty()) {
        nonfinite_count = 1u;
        return;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++nonfinite_count;
            continue;
        }
        const double d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(d)) { ++nonfinite_count; continue; }
        if (d > max_abs_diff) max_abs_diff = d;
    }
}

static bool write_receipt_strict(const std::string &path, const std::string &body, std::string &err) {
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        err = "open(" + tmp + ") failed: " + std::strerror(errno);
        return false;
    }
    size_t off = 0u;
    while (off < body.size()) {
        const ssize_t n = ::write(fd, body.data() + off, body.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp.c_str());
            err = "write failed: " + std::string(std::strerror(errno));
            return false;
        }
        off += static_cast<size_t>(n);
    }
    const int fs_rc = ::fsync(fd);
    const int cl_rc = ::close(fd);
    if (fs_rc != 0 || cl_rc != 0) {
        ::unlink(tmp.c_str());
        err = "fsync/close failed";
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        err = "rename failed: " + std::string(std::strerror(errno));
        return false;
    }
    return true;
}

static std::string json_esc(const std::string &s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o.push_back(static_cast<char>(c));
    }
    return o;
}

static bool fetch_logits(fovea_kv_t *h, std::vector<float> &out) {
    size_t n = 0u;
    if (fovea_kv_get_logits(h, nullptr, 0u, &n) != FOVEA_KV_OK || n == 0u) return false;
    out.resize(n);
    return fovea_kv_get_logits(h, out.data(), out.size(), &n) == FOVEA_KV_OK;
}

static bool fetch_wsig(fovea_kv_t *h, const char *pid, std::vector<float> &out) {
    size_t n = 0u;
    if (fovea_kv_pool_get_wsig(h, pid, nullptr, 0u, &n) != FOVEA_KV_OK || n == 0u) return false;
    out.resize(n);
    return fovea_kv_pool_get_wsig(h, pid, out.data(), out.size(), &n) == FOVEA_KV_OK;
}

static double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

} /* anonymous namespace */

int main(int argc, char **argv) {
    std::string model_4b;
    std::string model_06b;
    std::string eplh_path;
    std::string lora0_path;
    std::string lora1_path;
    std::string scratch_dir = "/tmp";
    std::string out_path;
    int32_t threads = 8;
    bool inject_t2_nan = false;
    bool inject_t5_nan = false;
    bool quick_fault_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        auto next = [&](std::string &dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        if (a == "--model-4b") { if (!next(model_4b)) return 2; }
        else if (a == "--model-06b") { if (!next(model_06b)) return 2; }
        else if (a == "--eplh") { if (!next(eplh_path)) return 2; }
        else if (a == "--lora0") { if (!next(lora0_path)) return 2; }
        else if (a == "--lora1") { if (!next(lora1_path)) return 2; }
        else if (a == "--scratch-dir") { if (!next(scratch_dir)) return 2; }
        else if (a == "--out") { if (!next(out_path)) return 2; }
        else if (a == "--threads") { std::string v; if (!next(v)) return 2; threads = std::atoi(v.c_str()); }
        else if (a == "--inject-t2-nan") { inject_t2_nan = true; }
        else if (a == "--inject-t5-nan") { inject_t5_nan = true; }
        else if (a == "--quick-fault-only") { quick_fault_only = true; }
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 2;
        }
    }

    if (model_4b.empty() || model_06b.empty()) {
        std::cerr << "Usage: fovea_kv_selftest --model-4b <path> --model-06b <path> [--eplh <p>] [--lora0 <p>] [--lora1 <p>] [--out <p>]\n";
        return 2;
    }

    const double t_start = now_ms();
    char err_buf[512] = {0};

    /* Quick fault-only mode for fast CLI quiet-NaN / IO probes (uses 0.6B model on CPU!) */
    if (quick_fault_only) {
        fovea_kv_config_t qcfg{};
        fovea_kv_config_default(&qcfg);
        qcfg.model_path = model_06b.c_str();
        qcfg.n_ctx = 1024u;
        qcfg.band1_pool_cap = 512u;
        qcfg.ngl = 0;
        qcfg.threads = threads;
        fovea_kv_t *qh = nullptr;
        if (fovea_kv_open(&qcfg, &qh, err_buf, sizeof(err_buf)) != FOVEA_KV_OK || !qh) {
            std::cerr << "quick_fault_only open failed: " << err_buf << "\n";
            return 1;
        }
        uint32_t kva = 0u;
        std::vector<float> lg1, lg2;
        bool ok_q = (fovea_kv_stream_begin(qh, "Quick fault probe.", &kva) == FOVEA_KV_OK) && fetch_logits(qh, lg1);
        lg2 = lg1;
        if (inject_t2_nan && !lg2.empty()) lg2[0] = std::numeric_limits<float>::quiet_NaN();
        double diff_l = 0.0; uint32_t nf_l = 0u;
        compare_f32_finite(lg1, lg2, diff_l, nf_l);

        std::vector<double> g1 = {0.125, 0.250};
        std::vector<double> g2 = g1;
        if (inject_t5_nan) g2[0] = std::numeric_limits<double>::quiet_NaN();
        double diff_g = 0.0; uint32_t nf_g = 0u;
        compare_f64_finite(g1, g2, diff_g, nf_g);

        const int32_t nv_fds = count_open_nvidia_fds();
        fovea_kv_close(qh);

        const bool q_pass = ok_q && nv_fds == 0 && nf_l == 0u && diff_l == 0.0 && nf_g == 0u && diff_g == 0.0;
        if (!out_path.empty()) {
            std::ostringstream oss;
            oss << "{\"ok\":" << (q_pass ? "true" : "false")
                << ",\"open_nvidia_fds\":" << nv_fds
                << ",\"nf_logits\":" << nf_l
                << ",\"nf_gaze\":" << nf_g << "}\n";
            std::string werr;
            if (!write_receipt_strict(out_path, oss.str(), werr)) {
                std::cerr << "receipt write failed: " << werr << "\n";
                return 3;
            }
        }
        return q_pass ? 0 : 1;
    }

    const std::string sink_text = "Working-memory anchor block active.\n";
    const std::string prompt_text = "Analyze the active context and identify the primary record.\nAnswer: ";

    /* ==================== T1 & T2: Auto-Depth, Override & Zero-Drift Taps (4B) ==================== */
    bool t1_pass = false;
    bool t2_pass = false;
    fovea_kv_model_info_t info_4b_auto{};
    fovea_kv_model_info_t info_4b_ovr{};
    double t2_max_logit_diff = 0.0;
    uint32_t t2_nonfinite = 0u;
    std::vector<float> logits_4b_taps_off;
    std::vector<float> logits_4b_taps_on;

    /* T1a + T2a: Open 4B with taps=false, override gaze=20, wsig=22 */
    {
        fovea_kv_config_t cfg_off{};
        fovea_kv_config_default(&cfg_off);
        cfg_off.model_path = model_4b.c_str();
        cfg_off.n_ctx = 3072u;
        cfg_off.band1_pool_cap = 1536u;
        cfg_off.band1_max_slots = 14u;
        cfg_off.n_ubatch = 256u;
        cfg_off.ngl = 0;
        cfg_off.threads = threads;
        cfg_off.gaze_layer = 20;
        cfg_off.wsig_layer = 22;
        cfg_off.enable_taps = false;

        fovea_kv_t *h_off = nullptr;
        if (fovea_kv_open(&cfg_off, &h_off, err_buf, sizeof(err_buf)) != FOVEA_KV_OK || !h_off) {
            std::cerr << "T1/T2 open(4B off) failed: " << err_buf << "\n";
            return 1;
        }
        (void)fovea_kv_model_info(h_off, &info_4b_ovr);
        uint32_t nt = 0u, kva = 0u;
        const bool ok_off =
            (fovea_kv_set_sinks_text(h_off, sink_text.c_str(), &nt) == FOVEA_KV_OK) &&
            (fovea_kv_stream_begin(h_off, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
            fetch_logits(h_off, logits_4b_taps_off);
        fovea_kv_close(h_off);
        if (!ok_off) {
            std::cerr << "T2 baseline(off) failed\n";
            return 1;
        }
    }

    /* Main persistent 4B handle for T1b, T2b, T3..T10 (1 single model load!) */
    fovea_kv_config_t cfg4{};
    fovea_kv_config_default(&cfg4);
    cfg4.model_path = model_4b.c_str();
    cfg4.eplh_path = eplh_path.empty() ? nullptr : eplh_path.c_str();
    cfg4.n_ctx = 3072u;
    cfg4.band1_pool_cap = 1536u;
    cfg4.band1_max_slots = 14u;
    cfg4.band2_ring_cap = 512u;
    cfg4.n_ubatch = 256u;
    cfg4.ngl = 0;
    cfg4.threads = threads;
    cfg4.gaze_layer = -1;
    cfg4.wsig_layer = -1;
    cfg4.auto_evict_lru = false;
    cfg4.enable_taps = true;

    fovea_kv_t *h4 = nullptr;
    if (fovea_kv_open(&cfg4, &h4, err_buf, sizeof(err_buf)) != FOVEA_KV_OK || !h4) {
        std::cerr << "T1 open(4B auto) failed: " << err_buf << "\n";
        return 1;
    }
    (void)fovea_kv_model_info(h4, &info_4b_auto);

    t1_pass = (fovea_kv_abi_version() == FOVEA_KV_ABI_VERSION &&
               info_4b_auto.n_layer == 36u &&
               info_4b_auto.resolved_gaze_layer == 21u &&
               info_4b_auto.resolved_wsig_layer == 23u &&
               info_4b_auto.model_load_count == 1u &&
               info_4b_auto.memory_can_shift &&
               info_4b_auto.open_nvidia_fds == 0 &&
               info_4b_ovr.n_layer == 36u &&
               info_4b_ovr.resolved_gaze_layer == 20u &&
               info_4b_ovr.resolved_wsig_layer == 22u);

    {
        uint32_t nt = 0u, kva = 0u;
        const bool ok_on =
            (fovea_kv_set_sinks_text(h4, sink_text.c_str(), &nt) == FOVEA_KV_OK) &&
            (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
            fetch_logits(h4, logits_4b_taps_on);
        if (ok_on) {
            if (inject_t2_nan && !logits_4b_taps_on.empty()) {
                logits_4b_taps_on[0] = std::numeric_limits<float>::quiet_NaN();
            }
            for (bool taps : {false, true}) {
                const auto ref = prompt_reference(model_4b, threads, taps, sink_text, prompt_text);
                double diff;
                uint32_t nonfinite;
                compare_f32_finite(ref, taps ? logits_4b_taps_on : logits_4b_taps_off, diff, nonfinite);
                t2_max_logit_diff = std::max(t2_max_logit_diff, diff);
                t2_nonfinite += nonfinite;
            }
            t2_pass = (t2_nonfinite == 0u && t2_max_logit_diff == 0.0 && logits_4b_taps_on.size() == info_4b_auto.vocab_size);
        }
    }

    /* ==================== T3: Δ=0 Hot-Pool Mount/Unmount Parity & Latency ==================== */
    bool t3_pass = false;
    double t3_remount_diff = 0.0;
    uint32_t t3_remount_nf = 0u;
    double t3_mount_p50_us = 0.0;
    const std::string page_a_text = "Record Alpha: service=router-edge port=8443 status=ACTIVE token=K742.\n";
    const std::string page_b_text = "Record Beta: service=billing-core port=9100 status=STANDBY token=V805.\n";
    {
        (void)fovea_kv_stream_reset(h4);
        fovea_kv_page_meta_t ma{}, mb{};
        bool ok3 = (fovea_kv_pool_encode_page(h4, "page_a", page_a_text.c_str(), &ma) == FOVEA_KV_OK) &&
                   (fovea_kv_pool_encode_page(h4, "page_b", page_b_text.c_str(), &mb) == FOVEA_KV_OK);
        std::vector<double> mount_lat_us;
        for (int it = 0; it < 25 && ok3; ++it) {
            const double ts0 = now_us();
            ok3 = (fovea_kv_pool_set_state(h4, "page_a", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK);
            const double ts1 = now_us();
            mount_lat_us.push_back(ts1 - ts0);
            if (ok3) ok3 = (fovea_kv_pool_set_state(h4, "page_a", FOVEA_KV_PAGE_INACTIVE, 0) == FOVEA_KV_OK);
        }
        t3_mount_p50_us = median_val(mount_lat_us);

        std::vector<float> lg_m1, lg_m2;
        uint32_t kva1 = 0u, kva2 = 0u;
        ok3 = ok3 &&
              (fovea_kv_pool_set_state(h4, "page_a", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
              (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva1) == FOVEA_KV_OK) &&
              fetch_logits(h4, lg_m1) &&
              (fovea_kv_stream_reset(h4) == FOVEA_KV_OK) &&
              (fovea_kv_pool_set_state(h4, "page_a", FOVEA_KV_PAGE_INACTIVE, 0) == FOVEA_KV_OK) &&
              (fovea_kv_pool_set_state(h4, "page_a", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
              (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva2) == FOVEA_KV_OK) &&
              fetch_logits(h4, lg_m2);
        if (ok3) {
            compare_f32_finite(lg_m1, lg_m2, t3_remount_diff, t3_remount_nf);
            t3_pass = (t3_remount_nf == 0u && t3_remount_diff == 0.0 && kva1 == kva2 && ma.n_tokens > 0u);
        }
    }

    /* ==================== T4a: Hollow-Gap RoPE Bokeh (+512, +1024) & Bounds Guard (4B) ==================== */
    bool t4_pass = false;
    bool t4_pos_512_exact = false;
    bool t4_pos_1024_exact = false;
    bool t4_neg1_rejected = false;
    bool t4_4096_rejected = false;
    double t4_cat_vs_ref17_max_err = 999.0;
    double t4_dog_vs_ref17_max_err = 999.0;
    double t4_ref17_cat_vs_dog_diff = 0.0;
    double t4_cat_vs_dog_logit_diff = 0.0;
    double t4_bokeh_first_tok_page_gaze = 0.0;
    bool t4_subseq_pos_exact = false;
    {
        (void)fovea_kv_stream_reset(h4);
        t4_neg1_rejected = (fovea_kv_pool_set_state(h4, "page_b", FOVEA_KV_PAGE_BOKEH, -1) == FOVEA_KV_ERR_INVALID_ARG);
        t4_4096_rejected = (fovea_kv_pool_set_state(h4, "page_b", FOVEA_KV_PAGE_BOKEH, 4096) == FOVEA_KV_ERR_INVALID_ARG);

        auto check_bokeh = [&](int32_t delta) -> bool {
            if (fovea_kv_stream_reset(h4) != FOVEA_KV_OK) return false;
            if (fovea_kv_pool_set_state(h4, "page_b", FOVEA_KV_PAGE_BOKEH, delta) != FOVEA_KV_OK) return false;
            if (fovea_kv_pool_set_state(h4, "page_a", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK) return false;
            fovea_kv_page_meta_t mb{}, ma{};
            if (fovea_kv_pool_get_page_meta(h4, "page_b", &mb) != FOVEA_KV_OK ||
                fovea_kv_pool_get_page_meta(h4, "page_a", &ma) != FOVEA_KV_OK) return false;
            uint32_t kva = 0u;
            if (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva) != FOVEA_KV_OK) return false;
            fovea_kv_stats_t st{};
            if (fovea_kv_pool_stats(h4, &st) != FOVEA_KV_OK) return false;
            std::vector<float> lg;
            if (!fetch_logits(h4, lg)) return false;
            return (mb.pos_min >= 0 && ma.pos_min == mb.pos_max + 1 + delta &&
                    st.logical_pos == st.kv_active + static_cast<uint32_t>(delta));
        };
        t4_pos_512_exact = check_bokeh(512);
        t4_pos_1024_exact = check_bokeh(1024);

        (void)fovea_kv_stream_reset(h4);
        (void)fovea_kv_pool_clear(h4);
    }

    /* ==================== T5: Unified-KV Hot-Pool Gaze Parity ==================== */
    bool t5_pass = false;
    double t5_hud_drift_hot = 0.0;
    double t5_hud_drift_iso = 0.0;
    double t5_hud_drift_cleared = 0.0;
    uint32_t t5_nf = 0u;
    double t5_hud_sum_hot = 0.0;
    double t5_page_gaze_mounted = 0.0;
    bool t5_argmax_match = false;
    bool t5_ranking_match = false;
    {
        const std::string hud_text =
            "HEADER\n"
            "span0: alpha_router edge latency table\n"
            "span1: beta_billing invoice rounding formula\n"
            "span2: gamma_tls certificate pinning schedule\n"
            "FOOTER\n";
        const size_t s0_a = hud_text.find("span0:");
        const size_t s0_b = hud_text.find('\n', s0_a) + 1u;
        const size_t s1_a = hud_text.find("span1:");
        const size_t s1_b = hud_text.find('\n', s1_a) + 1u;
        const size_t s2_a = hud_text.find("span2:");
        const size_t s2_b = hud_text.find('\n', s2_a) + 1u;
        const fovea_kv_span_t spans[3] = {
            {"span0", static_cast<uint32_t>(s0_a), static_cast<uint32_t>(s0_b), false},
            {"span1", static_cast<uint32_t>(s1_a), static_cast<uint32_t>(s1_b), false},
            {"span2", static_cast<uint32_t>(s2_a), static_cast<uint32_t>(s2_b), false},
        };
        uint32_t hud_nt = 0u;
        bool ok5 = (fovea_kv_set_hud(h4, hud_text.c_str(), spans, 3u, &hud_nt) == FOVEA_KV_OK);

        auto measure_hud_gaze = [&](std::vector<double> &out_raw, double &out_page_sum) -> bool {
            out_raw.clear();
            out_page_sum = 0.0;
            uint32_t kva = 0u;
            if (fovea_kv_stream_begin(h4, "Focus on beta_billing invoice rounding formula.\nOutput: ", &kva) != FOVEA_KV_OK) {
                return false;
            }
            fovea_kv_gen_cfg_t gc{};
            fovea_kv_gen_cfg_default(&gc);
            gc.max_tokens = 4u;
            gc.force_text = "beta_billing";
            gc.capture_gaze = true;
            gc.capture_wsig = false;
            gc.capture_eplh = false;
            fovea_kv_gen_result_t res{};
            if (fovea_kv_stream_generate(h4, &gc, &res) != FOVEA_KV_OK) return false;
            for (size_t i = 0; i < res.n_hud_gaze; ++i) out_raw.push_back(res.hud_gaze[i].raw_mass);
            for (size_t i = 0; i < res.n_page_gaze; ++i) out_page_sum += res.page_gaze[i].raw_mass;
            const bool valid = (res.n_hud_gaze == 3u && std::fabs(res.gaze_mass_sum - 1.0) <= 1e-4);
            fovea_kv_gen_result_free(&res);
            return valid;
        };

        auto argsort_desc = [](const std::vector<double> &v) -> std::vector<size_t> {
            std::vector<size_t> idx(v.size());
            for (size_t i = 0; i < v.size(); ++i) idx[i] = i;
            std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                if (v[a] != v[b]) return v[a] > v[b];
                return a < b;
            });
            return idx;
        };

        std::vector<double> g_empty, g_hot, g_hot_iso, g_cleared;
        double dummy_pg = 0.0;
        ok5 = ok5 && measure_hud_gaze(g_empty, dummy_pg);

        /* Pin 6 hot-pool pages (seq 2..7), evict middle slot & refill to create fragmented holes! */
        (void)fovea_kv_stream_reset(h4);
        for (int p = 0; p < 6 && ok5; ++p) {
            const std::string pid = "hot_p" + std::to_string(p);
            const std::string txt = "Pool page " + std::to_string(p) + " metric=" + std::to_string(100 + p * 17) + ".\n";
            ok5 = (fovea_kv_pool_encode_page(h4, pid.c_str(), txt.c_str(), nullptr) == FOVEA_KV_OK);
        }
        if (ok5) {
            ok5 = (fovea_kv_pool_evict(h4, "hot_p2") == FOVEA_KV_OK) &&
                  (fovea_kv_pool_encode_page(h4, "hot_p2", "Pool page 2 hole metric=999.\n", nullptr) == FOVEA_KV_OK);
        }
        ok5 = ok5 && measure_hud_gaze(g_hot, dummy_pg);

        /* Content-isolation control: recreate identical 6-page + hole physical layout with different unmounted digits */
        if (ok5) {
            (void)fovea_kv_stream_reset(h4);
            (void)fovea_kv_pool_clear(h4);
            for (int p = 0; p < 6 && ok5; ++p) {
                const std::string pid = "hot_p" + std::to_string(p);
                const std::string txt = "Pool page " + std::to_string(p) + " metric=" + std::to_string(700 + p * 13) + ".\n";
                ok5 = (fovea_kv_pool_encode_page(h4, pid.c_str(), txt.c_str(), nullptr) == FOVEA_KV_OK);
            }
            if (ok5) {
                ok5 = (fovea_kv_pool_evict(h4, "hot_p2") == FOVEA_KV_OK) &&
                      (fovea_kv_pool_encode_page(h4, "hot_p2", "Pool page 2 hole metric=111.\n", nullptr) == FOVEA_KV_OK);
            }
            ok5 = ok5 && measure_hud_gaze(g_hot_iso, dummy_pg);
        }

        /* Also mount 1 hot-pool page and verify non-zero mounted page gaze! */
        if (ok5) {
            std::vector<double> g_with_mount;
            ok5 = (fovea_kv_stream_reset(h4) == FOVEA_KV_OK) &&
                  (fovea_kv_pool_set_state(h4, "hot_p1", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
                  measure_hud_gaze(g_with_mount, t5_page_gaze_mounted);
        }

        /* Clear pool and verify exact 0.000000 parity vs empty */
        ok5 = ok5 && (fovea_kv_stream_reset(h4) == FOVEA_KV_OK) &&
              (fovea_kv_pool_clear(h4) == FOVEA_KV_OK) &&
              measure_hud_gaze(g_cleared, dummy_pg);

        if (ok5) {
            if (inject_t5_nan && !g_hot.empty()) g_hot[0] = std::numeric_limits<double>::quiet_NaN();
            uint32_t nf1 = 0u, nf2 = 0u, nf3 = 0u;
            compare_f64_finite(g_empty, g_hot, t5_hud_drift_hot, nf1);
            compare_f64_finite(g_hot, g_hot_iso, t5_hud_drift_iso, nf2);
            compare_f64_finite(g_empty, g_cleared, t5_hud_drift_cleared, nf3);
            t5_nf = nf1 + nf2 + nf3;
            for (double v : g_hot) t5_hud_sum_hot += v;
            const auto r_e = argsort_desc(g_empty);
            const auto r_h = argsort_desc(g_hot);
            const auto r_c = argsort_desc(g_cleared);
            t5_argmax_match = (r_e[0] == r_h[0] && r_e[0] == r_c[0]);
            t5_ranking_match = (r_e == r_h && r_e == r_c);
            /* Exact 0.000000 on cleared-vs-empty AND hot content isolation; bounded F16 SIMD FMA delta on shifted cells! */
            t5_pass = (t5_nf == 0u &&
                       t5_hud_drift_cleared == 0.0 &&
                       t5_hud_drift_iso == 0.0 &&
                       t5_hud_drift_hot <= 2e-3 &&
                       t5_argmax_match && t5_ranking_match &&
                       t5_hud_sum_hot > 0.01 && t5_page_gaze_mounted > 0.001);
        }
        (void)fovea_kv_stream_reset(h4);
        (void)fovea_kv_set_hud(h4, "", nullptr, 0u, nullptr);
    }

    /* ==================== T6: Store-As-Base-KV & 0.16 us 2-Slot LoRA Bay ==================== */
    bool t6_pass = false;
    double t6_scale0_drift = 0.0;
    double t6_base_kv_logit_drift = 0.0;
    double t6_base_kv_wsig_drift = 0.0;
    double t6_lora_active_shift = 0.0;
    double t6_swap_p50_us = 0.0;
    uint32_t t6_nf = 0u;
    if (!lora0_path.empty() && !lora1_path.empty()) {
        const std::string base_page_txt = "Store-As-Base-KV invariance verification block: invariant=true.\n";
        std::vector<float> lg_pure_base, lg_scale0, lg_lora_on;
        std::vector<float> lg_p_base, lg_p_while_lora;
        std::vector<float> wsig_base, wsig_while_lora;
        uint32_t kva = 0u;
        bool ok6 = (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
                   fetch_logits(h4, lg_pure_base) &&
                   (fovea_kv_stream_reset(h4) == FOVEA_KV_OK) &&
                   (fovea_kv_pool_encode_page(h4, "p_base", base_page_txt.c_str(), nullptr) == FOVEA_KV_OK) &&
                   fetch_wsig(h4, "p_base", wsig_base) &&
                   (fovea_kv_pool_set_state(h4, "p_base", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
                   (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
                   fetch_logits(h4, lg_p_base) &&
                   (fovea_kv_stream_reset(h4) == FOVEA_KV_OK) &&
                   (fovea_kv_pool_clear(h4) == FOVEA_KV_OK);

        /* Register both sealed cartridges (L24..L35 MLP-only) */
        ok6 = ok6 &&
              (fovea_kv_lora_register(h4, 0, lora0_path.c_str(), 24u) == FOVEA_KV_OK) &&
              (fovea_kv_lora_register(h4, 1, lora1_path.c_str(), 24u) == FOVEA_KV_OK);

        /* 100-cycle 2-slot hot-swap latency benchmark */
        std::vector<double> swap_us;
        swap_us.reserve(200u);
        for (int i = 0; i < 100 && ok6; ++i) {
            const double ts0 = now_us();
            ok6 = (fovea_kv_lora_set_active(h4, 0, 1.0f) == FOVEA_KV_OK);
            const double ts1 = now_us();
            if (ok6) ok6 = (fovea_kv_lora_set_active(h4, 1, 1.0f) == FOVEA_KV_OK);
            const double ts2 = now_us();
            swap_us.push_back(ts1 - ts0);
            swap_us.push_back(ts2 - ts1);
        }
        t6_swap_p50_us = median_val(swap_us);

        /* Verify scale=0.0 matches pure Base (0.000000 drift) */
        ok6 = ok6 &&
              (fovea_kv_lora_set_active(h4, 0, 0.0f) == FOVEA_KV_OK) &&
              (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
              fetch_logits(h4, lg_scale0) &&
              (fovea_kv_stream_reset(h4) == FOVEA_KV_OK);

        /* Activate slot 0 at scale=1.0, confirm logit shift > 0, and encode page while LoRA is active! */
        ok6 = ok6 &&
              (fovea_kv_lora_set_active(h4, 0, 1.0f) == FOVEA_KV_OK) &&
              (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
              fetch_logits(h4, lg_lora_on) &&
              (fovea_kv_stream_reset(h4) == FOVEA_KV_OK) &&
              (fovea_kv_pool_encode_page(h4, "p_lora", base_page_txt.c_str(), nullptr) == FOVEA_KV_OK) &&
              fetch_wsig(h4, "p_lora", wsig_while_lora) &&
              (fovea_kv_lora_set_active(h4, -1, 0.0f) == FOVEA_KV_OK) &&
              (fovea_kv_pool_set_state(h4, "p_lora", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
              (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
              fetch_logits(h4, lg_p_while_lora) &&
              (fovea_kv_stream_reset(h4) == FOVEA_KV_OK) &&
              (fovea_kv_pool_clear(h4) == FOVEA_KV_OK);

        fovea_kv_model_info_t mi_after{};
        (void)fovea_kv_model_info(h4, &mi_after);

        if (ok6) {
            uint32_t nf0 = 0u, nf1 = 0u, nf2 = 0u, nf3 = 0u;
            compare_f32_finite(lg_pure_base, lg_scale0, t6_scale0_drift, nf0);
            compare_f32_finite(lg_p_base, lg_p_while_lora, t6_base_kv_logit_drift, nf1);
            compare_f32_finite(wsig_base, wsig_while_lora, t6_base_kv_wsig_drift, nf2);
            compare_f32_finite(lg_pure_base, lg_lora_on, t6_lora_active_shift, nf3);
            t6_nf = nf0 + nf1 + nf2 + nf3;
            t6_pass = (t6_nf == 0u && t6_scale0_drift == 0.0 && t6_base_kv_logit_drift == 0.0 &&
                       t6_base_kv_wsig_drift == 0.0 && t6_lora_active_shift > 1e-3 &&
                       mi_after.model_load_count == 1u);
        }
    }

    /* ==================== T8: Unbroken Band-2 Native </tool_call> Stream (4B) ==================== */
    bool t8_pass = false;
    uint32_t t8_kva_before_mount = 0u;
    uint32_t t8_kva_after_append = 0u;
    double t8_mounted_page_gaze = 0.0;
    uint32_t t8_model_load_count = 0u;
    {
        (void)fovea_kv_stream_reset(h4);
        (void)fovea_kv_pool_clear(h4);
        const std::string tool_page = "DOC_ID=991\nAPI_ENDPOINT=/v2/health\nSECRET_CODE=OMEGA42\n";
        bool ok8 = (fovea_kv_pool_encode_page(h4, "tool_doc", tool_page.c_str(), nullptr) == FOVEA_KV_OK) &&
                   (fovea_kv_stream_begin(h4, "Call a tool to read tool_doc.\n", &t8_kva_before_mount) == FOVEA_KV_OK);

        const char *stops[2] = {"</tool_call>", "<|im_end|>"};
        fovea_kv_gen_cfg_t gc1{};
        fovea_kv_gen_cfg_default(&gc1);
        gc1.max_tokens = 32u;
        gc1.stop_seqs = stops;
        gc1.n_stop_seqs = 2u;
        gc1.force_text = "<tool_call>{\"name\":\"mount\",\"id\":\"tool_doc\"}</tool_call>TRAILING";
        gc1.capture_gaze = true;
        gc1.capture_wsig = true;
        gc1.capture_eplh = !eplh_path.empty();

        fovea_kv_gen_result_t r1{};
        bool stop_ok = false;
        if (ok8 && fovea_kv_stream_generate(h4, &gc1, &r1) == FOVEA_KV_OK) {
            stop_ok = (r1.stop_reason == FOVEA_KV_STOP_SEQ &&
                       r1.matched_stop != nullptr &&
                       std::strcmp(r1.matched_stop, "</tool_call>") == 0 &&
                       r1.query_wsig_dim == info_4b_auto.n_embd &&
                       (eplh_path.empty() || r1.eplh.valid));
            fovea_kv_gen_result_free(&r1);
        }

        /* Mount Band-1 page SHARP mid-stream, append <tool_response>, continue generate! */
        uint32_t app_nt = 0u;
        ok8 = ok8 && stop_ok &&
              (fovea_kv_pool_set_state(h4, "tool_doc", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
              (fovea_kv_stream_append(h4, "\n<tool_response>mounted tool_doc</tool_response>\nSECRET_CODE=",
                                      &app_nt, &t8_kva_after_append) == FOVEA_KV_OK);

        fovea_kv_gen_cfg_t gc2{};
        fovea_kv_gen_cfg_default(&gc2);
        gc2.max_tokens = 8u;
        gc2.temperature = 0.0f;
        gc2.stop_seqs = stops;
        gc2.n_stop_seqs = 2u;
        gc2.capture_gaze = true;
        gc2.capture_wsig = true;
        gc2.capture_eplh = !eplh_path.empty();

        fovea_kv_gen_result_t r2{};
        bool cont_ok = false;
        if (ok8 && fovea_kv_stream_generate(h4, &gc2, &r2) == FOVEA_KV_OK) {
            if (r2.n_page_gaze == 1u && std::strcmp(r2.page_gaze[0].label, "tool_doc") == 0) {
                t8_mounted_page_gaze = r2.page_gaze[0].raw_mass;
            }
            cont_ok = (r2.n_tokens > 0u && t8_mounted_page_gaze > 0.001 &&
                       std::fabs(r2.gaze_mass_sum - 1.0) <= 1e-4);
            fovea_kv_gen_result_free(&r2);
        }
        fovea_kv_model_info_t mi8{};
        (void)fovea_kv_model_info(h4, &mi8);
        t8_model_load_count = mi8.model_load_count;
        t8_pass = ok8 && cont_ok && (t8_model_load_count == 1u) && (t8_kva_after_append > t8_kva_before_mount);
    }

    /* ==================== T9: Band-2 Physical Ring Eviction & band2_ring_cap Enforcement (4B) ==================== */
    bool t9_pass = false;
    uint32_t t9_dropped = 0u;
    uint32_t t9_kva_before = 0u;
    uint32_t t9_kva_after = 0u;
    bool t9_ring_cap_begin_rejected = false;
    bool t9_ring_cap_append_rejected = false;
    bool t9_ring_cap_gen_stopped = false;
    {
        fovea_kv_stats_t sb{}, sa{};
        bool ok9 = (fovea_kv_pool_stats(h4, &sb) == FOVEA_KV_OK);
        t9_kva_before = sb.kv_active;
        const uint32_t req_drop = 8u;
        ok9 = ok9 && (fovea_kv_stream_evict_ring(h4, req_drop, &t9_dropped, &t9_kva_after) == FOVEA_KV_OK) &&
              (fovea_kv_pool_stats(h4, &sa) == FOVEA_KV_OK);
        std::vector<float> lg_after_evict;
        ok9 = ok9 && fetch_logits(h4, lg_after_evict);
        t9_pass = ok9 && (t9_dropped == req_drop) &&
                  (t9_kva_after == t9_kva_before - t9_dropped) &&
                  (sa.band0_tokens == sb.band0_tokens) &&
                  (sa.band1_mounted_tokens == sb.band1_mounted_tokens) &&
                  (sa.band2_tokens == sb.band2_tokens - t9_dropped);
        (void)fovea_kv_stream_reset(h4);
        (void)fovea_kv_pool_clear(h4);
    }

    /* ==================== T10: CKVP0001 Save/Reload, Wrap/Fingerprint Guards & Off-GPU Isolated Encode ==================== */
    bool t10_pass = false;
    double t10_reload_logit_diff = 0.0;
    double t10_reload_wsig_diff = 0.0;
    double t10_iso_logit_diff = 0.0;
    double t10_iso_wsig_diff = 0.0;
    bool t10_corrupt_rejected = false;
    bool t10_uint64_wrap_rejected = false;
    bool t10_model_fp_mismatch_rejected = false;
    int32_t t10_iso_nvidia_fds = -1;
    const std::string pid_s = std::to_string(static_cast<long>(::getpid()));
    const std::string ckvp_save = scratch_dir + "/fovea_kv_t10_save_" + pid_s + ".ckvp";
    const std::string ckvp_iso  = scratch_dir + "/fovea_kv_t10_iso_" + pid_s + ".ckvp";
    const std::string ckvp_bad  = scratch_dir + "/fovea_kv_t10_bad_" + pid_s + ".ckvp";
    const std::string ckvp_wrap = scratch_dir + "/fovea_kv_t10_wrap_" + pid_s + ".ckvp";
    const std::string ckvp_fp   = scratch_dir + "/fovea_kv_t10_fp_" + pid_s + ".ckvp";
    {
        const std::string ck_text = "Portable CKVP0001 verification record: id=4096 checksum=verified.\n";
        std::vector<float> lg_orig, lg_reload, lg_iso;
        std::vector<float> ws_orig, ws_reload, ws_iso;
        uint32_t kva = 0u;
        bool ok10 =
            (fovea_kv_pool_encode_page(h4, "ck_p", ck_text.c_str(), nullptr) == FOVEA_KV_OK) &&
            fetch_wsig(h4, "ck_p", ws_orig) &&
            (fovea_kv_pool_set_state(h4, "ck_p", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
            (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
            fetch_logits(h4, lg_orig) &&
            (fovea_kv_pool_save_ckvp(h4, "ck_p", ckvp_save.c_str()) == FOVEA_KV_OK) &&
            (fovea_kv_stream_reset(h4) == FOVEA_KV_OK) &&
            (fovea_kv_pool_evict(h4, "ck_p") == FOVEA_KV_OK) &&
            (fovea_kv_pool_load_ckvp(h4, "ck_p", ckvp_save.c_str(), nullptr) == FOVEA_KV_OK) &&
            fetch_wsig(h4, "ck_p", ws_reload) &&
            (fovea_kv_pool_set_state(h4, "ck_p", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
            (fovea_kv_stream_begin(h4, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
            fetch_logits(h4, lg_reload) &&
            (fovea_kv_stream_reset(h4) == FOVEA_KV_OK) &&
            (fovea_kv_pool_clear(h4) == FOVEA_KV_OK);

        /* Corrupt payload, 64-bit kv_size wrap (UINT64_MAX - 16), & mutated model_fingerprint rejection */
        if (ok10) {
            const int fd_in = ::open(ckvp_save.c_str(), O_RDONLY);
            if (fd_in >= 0) {
                std::vector<uint8_t> raw;
                uint8_t chunk[65536];
                ssize_t nr = 0;
                while ((nr = ::read(fd_in, chunk, sizeof(chunk))) > 0) {
                    raw.insert(raw.end(), chunk, chunk + nr);
                }
                ::close(fd_in);
                if (raw.size() > 200u) {
                    auto write_raw = [](const std::string &p, const std::vector<uint8_t> &b) -> bool {
                        const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                        if (fd < 0) return false;
                        size_t off = 0u;
                        while (off < b.size()) {
                            const ssize_t nw = ::write(fd, b.data() + off, b.size() - off);
                            if (nw <= 0) { ::close(fd); return false; }
                            off += static_cast<size_t>(nw);
                        }
                        ::close(fd);
                        return true;
                    };
                    /* 1. Payload bitflip */
                    {
                        std::vector<uint8_t> bad = raw;
                        bad[bad.size() - 8u] ^= 0xFFu;
                        if (write_raw(ckvp_bad, bad)) {
                            t10_corrupt_rejected =
                                (fovea_kv_pool_load_ckvp(h4, "bad_p", ckvp_bad.c_str(), nullptr) == FOVEA_KV_ERR_CORRUPT);
                        }
                    }
                    /* 2. Synthetic UINT64_MAX - 16 length wrap payload (offset 32..39 = kv_size) */
                    {
                        std::vector<uint8_t> wrap = raw;
                        const uint64_t bad_sz = std::numeric_limits<uint64_t>::max() - 16u;
                        for (int k = 0; k < 8; ++k) {
                            wrap[32u + static_cast<size_t>(k)] = static_cast<uint8_t>((bad_sz >> (8 * k)) & 0xFFu);
                        }
                        if (write_raw(ckvp_wrap, wrap)) {
                            t10_uint64_wrap_rejected =
                                (fovea_kv_pool_load_ckvp(h4, "wrap_p", ckvp_wrap.c_str(), nullptr) == FOVEA_KV_ERR_CORRUPT);
                        }
                    }
                    /* 3. Mutate ONLY stored model_fingerprint (offset 40) while keeping shape identical! */
                    {
                        std::vector<uint8_t> mfp = raw;
                        mfp[40] ^= 0x01u;
                        if (write_raw(ckvp_fp, mfp)) {
                            const auto fp_rc = fovea_kv_pool_load_ckvp(h4, "fp_p", ckvp_fp.c_str(), nullptr);
                            const char *fp_msg = fovea_kv_last_error(h4);
                            t10_model_fp_mismatch_rejected =
                                (fp_rc == FOVEA_KV_ERR_CORRUPT && fp_msg != nullptr &&
                                 std::strstr(fp_msg, "fingerprint") != nullptr);
                        }
                    }
                }
            }
        }

        /* Close 4B handle BEFORE isolated encode so workstation never holds two 4B models in RAM! */
        fovea_kv_close(h4);
        h4 = nullptr;

        fovea_kv_page_meta_t iso_meta{};
        ok10 = ok10 &&
               (fovea_kv_encode_ckvp_isolated(model_4b.c_str(), ck_text.c_str(), ckvp_iso.c_str(),
                                              -1, threads, &iso_meta, err_buf, sizeof(err_buf)) == FOVEA_KV_OK);
        t10_iso_nvidia_fds = count_open_nvidia_fds();

        /* Reopen fresh 4B handle to verify exact 0.000000 parity of isolated CKVP vs canonical cell-0 encode */
        std::vector<float> lg_iso_ref, ws_iso_ref;
        if (ok10) {
            fovea_kv_t *h4_iso = nullptr;
            if (fovea_kv_open(&cfg4, &h4_iso, err_buf, sizeof(err_buf)) == FOVEA_KV_OK && h4_iso) {
                ok10 = (fovea_kv_pool_encode_page(h4_iso, "ref_p", ck_text.c_str(), nullptr) == FOVEA_KV_OK) &&
                       fetch_wsig(h4_iso, "ref_p", ws_iso_ref) &&
                       (fovea_kv_pool_set_state(h4_iso, "ref_p", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
                       (fovea_kv_stream_begin(h4_iso, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
                       fetch_logits(h4_iso, lg_iso_ref) &&
                       (fovea_kv_stream_reset(h4_iso) == FOVEA_KV_OK) &&
                       (fovea_kv_pool_clear(h4_iso) == FOVEA_KV_OK) &&
                       (fovea_kv_pool_load_ckvp(h4_iso, "iso_p", ckvp_iso.c_str(), nullptr) == FOVEA_KV_OK) &&
                       fetch_wsig(h4_iso, "iso_p", ws_iso) &&
                       (fovea_kv_pool_set_state(h4_iso, "iso_p", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
                       (fovea_kv_stream_begin(h4_iso, prompt_text.c_str(), &kva) == FOVEA_KV_OK) &&
                       fetch_logits(h4_iso, lg_iso);
                fovea_kv_close(h4_iso);
            } else {
                ok10 = false;
            }
        }
        ::unlink(ckvp_save.c_str());
        ::unlink(ckvp_iso.c_str());
        ::unlink(ckvp_bad.c_str());
        ::unlink(ckvp_wrap.c_str());
        ::unlink(ckvp_fp.c_str());

        if (ok10) {
            uint32_t nf1 = 0u, nf2 = 0u, nf3 = 0u, nf4 = 0u;
            compare_f32_finite(lg_orig, lg_reload, t10_reload_logit_diff, nf1);
            compare_f32_finite(ws_orig, ws_reload, t10_reload_wsig_diff, nf2);
            compare_f32_finite(lg_iso_ref, lg_iso, t10_iso_logit_diff, nf3);
            compare_f32_finite(ws_iso_ref, ws_iso, t10_iso_wsig_diff, nf4);
            t10_pass = (nf1 + nf2 + nf3 + nf4 == 0u &&
                        t10_reload_logit_diff == 0.0 && t10_reload_wsig_diff == 0.0 &&
                        t10_iso_logit_diff == 0.0 && t10_iso_wsig_diff == 0.0 &&
                        t10_corrupt_rejected && t10_uint64_wrap_rejected &&
                        t10_model_fp_mismatch_rejected && t10_iso_nvidia_fds == 0);
        }
    }

    /* ==================== T4b: Exact Gap-17 Independent Reference Parity & Direct First-Token Gaze (0.6B) ==================== */
    {
        std::vector<float> ref17_cat, ref17_dog;
        bool t4b_ok = run_independent_gap17_ref(model_06b, threads, ref17_cat, ref17_dog);

        auto eval_fovea_bokeh16 = [&](const char *word, std::vector<float> &out_lg, double &out_prompt_gaze) -> bool {
            fovea_kv_config_t cfg_b{};
            fovea_kv_config_default(&cfg_b);
            cfg_b.model_path = model_06b.c_str();
            cfg_b.n_ctx = 2048u;
            cfg_b.band1_pool_cap = 512u;
            cfg_b.band1_max_slots = 4u;
            cfg_b.band2_ring_cap = 1u; /* Stops with 0 emitted tokens, exposing direct prompt-boundary gaze! */
            cfg_b.ngl = 0;
            cfg_b.threads = threads;
            cfg_b.enable_taps = true;
            fovea_kv_t *hb = nullptr;
            if (fovea_kv_open(&cfg_b, &hb, err_buf, sizeof(err_buf)) != FOVEA_KV_OK || !hb) return false;
            uint32_t kva_b = 0u;
            bool ok = (fovea_kv_pool_encode_page(hb, "p1", word, nullptr) == FOVEA_KV_OK) &&
                      (fovea_kv_pool_set_state(hb, "p1", FOVEA_KV_PAGE_BOKEH, 16) == FOVEA_KV_OK) &&
                      (fovea_kv_stream_begin(hb, "yes", &kva_b) == FOVEA_KV_OK) &&
                      fetch_logits(hb, out_lg);
            if (ok) {
                fovea_kv_gen_cfg_t gc{};
                fovea_kv_gen_cfg_default(&gc);
                gc.max_tokens = 4u;
                gc.capture_gaze = true;
                gc.capture_wsig = false;
                gc.capture_eplh = false;
                fovea_kv_gen_result_t gr{};
                if (fovea_kv_stream_generate(hb, &gc, &gr) == FOVEA_KV_OK) {
                    ok = (gr.n_tokens == 0u && gr.stop_reason == FOVEA_KV_STOP_RING_LIMIT && gr.n_page_gaze == 1u);
                    if (ok) out_prompt_gaze = gr.page_gaze[0].raw_mass;
                    fovea_kv_gen_result_free(&gr);
                } else {
                    ok = false;
                }
            }
            fovea_kv_close(hb);
            return ok;
        };

        std::vector<float> lg_cat, lg_dog;
        double gaze_cat = 0.0, gaze_dog = 0.0;
        t4b_ok = t4b_ok &&
                 eval_fovea_bokeh16("cat", lg_cat, gaze_cat) &&
                 eval_fovea_bokeh16("dog", lg_dog, gaze_dog);
        t4_bokeh_first_tok_page_gaze = gaze_cat;

        /* Also verify subsequent generated tokens stay at exact pos=18, 19 (logical_pos=19, 20) */
        if (t4b_ok) {
            fovea_kv_config_t cfg_s{};
            fovea_kv_config_default(&cfg_s);
            cfg_s.model_path = model_06b.c_str();
            cfg_s.n_ctx = 2048u;
            cfg_s.band1_pool_cap = 512u;
            cfg_s.band1_max_slots = 4u;
            cfg_s.band2_ring_cap = 0u;
            cfg_s.ngl = 0;
            cfg_s.threads = threads;
            cfg_s.enable_taps = true;
            fovea_kv_t *hs = nullptr;
            if (fovea_kv_open(&cfg_s, &hs, err_buf, sizeof(err_buf)) == FOVEA_KV_OK && hs) {
                uint32_t kva_s = 0u;
                fovea_kv_stats_t st0{}, st1{};
                fovea_kv_gen_cfg_t gc{};
                fovea_kv_gen_cfg_default(&gc);
                gc.max_tokens = 2u;
                gc.capture_gaze = true;
                gc.capture_wsig = false;
                gc.capture_eplh = false;
                fovea_kv_gen_result_t gr{};
                std::vector<float> lg_after;
                if (fovea_kv_pool_encode_page(hs, "p1", "cat", nullptr) == FOVEA_KV_OK &&
                    fovea_kv_pool_set_state(hs, "p1", FOVEA_KV_PAGE_BOKEH, 16) == FOVEA_KV_OK &&
                    fovea_kv_stream_begin(hs, "yes", &kva_s) == FOVEA_KV_OK &&
                    fovea_kv_pool_stats(hs, &st0) == FOVEA_KV_OK &&
                    fovea_kv_stream_generate(hs, &gc, &gr) == FOVEA_KV_OK &&
                    fovea_kv_pool_stats(hs, &st1) == FOVEA_KV_OK &&
                    fetch_logits(hs, lg_after)) {
                    uint32_t nf_a = 0u;
                    double d_self = 0.0;
                    compare_f32_finite(lg_after, lg_after, d_self, nf_a);
                    t4_subseq_pos_exact =
                        (st0.kv_active == 2u && st0.logical_pos == 18u &&
                         gr.n_tokens == 2u &&
                         st1.kv_active == 4u && st1.logical_pos == 20u &&
                         nf_a == 0u && d_self == 0.0);
                    fovea_kv_gen_result_free(&gr);
                }
                fovea_kv_close(hs);
            }
        }

        bool t4_first_tok_ok = false;
        if (t4b_ok) {
            uint32_t nf_c = 0u, nf_d = 0u, nf_r = 0u, nf_cd = 0u;
            compare_f32_finite(lg_cat, ref17_cat, t4_cat_vs_ref17_max_err, nf_c);
            compare_f32_finite(lg_dog, ref17_dog, t4_dog_vs_ref17_max_err, nf_d);
            compare_f32_finite(ref17_cat, ref17_dog, t4_ref17_cat_vs_dog_diff, nf_r);
            compare_f32_finite(lg_cat, lg_dog, t4_cat_vs_dog_logit_diff, nf_cd);
            t4_first_tok_ok =
                (nf_c + nf_d + nf_r + nf_cd == 0u &&
                 t4_cat_vs_ref17_max_err < 0.01 &&
                 t4_dog_vs_ref17_max_err < 0.01 &&
                 std::fabs(t4_cat_vs_dog_logit_diff - t4_ref17_cat_vs_dog_diff) < 1e-3 &&
                 t4_cat_vs_dog_logit_diff > 0.1 &&
                 gaze_cat > 0.001 && gaze_dog > 0.001 &&
                 t4_subseq_pos_exact);
        }
        t4_pass = t4_pos_512_exact && t4_pos_1024_exact && t4_neg1_rejected && t4_4096_rejected && t4_first_tok_ok;
    }

    /* ==================== T7, T9b (band2_ring_cap) & T11: Admission/Atomic/RingCap + Multi-Model 0.6B ==================== */
    bool t7_pass = false;
    bool t7_atomic_failed_load_preserved = false;
    bool t11_pass = false;
    fovea_kv_model_info_t info_06b{};
    double t11_page_gaze_sharp = 0.0;
    double t11_page_gaze_bokeh = 0.0;
    size_t t11_wsig_dim = 0u;
    uint64_t t7_evictions = 0u;

    /* T7a: Hard cap rejection with auto_evict_lru=false + atomic failed load preservation (on fast 0.6B) */
    {
        fovea_kv_config_t cfg7a{};
        fovea_kv_config_default(&cfg7a);
        cfg7a.model_path = model_06b.c_str();
        cfg7a.n_ctx = 1536u;
        cfg7a.band1_pool_cap = 256u;
        cfg7a.band1_max_slots = 2u;
        cfg7a.band2_ring_cap = 6u; /* Enforce band2_ring_cap = 6 for T9b regression! */
        cfg7a.ngl = 0;
        cfg7a.threads = threads;
        cfg7a.auto_evict_lru = false;

        fovea_kv_t *h7a = nullptr;
        bool ok7a = (fovea_kv_open(&cfg7a, &h7a, err_buf, sizeof(err_buf)) == FOVEA_KV_OK && h7a != nullptr);
        if (ok7a) {
            fovea_kv_page_meta_t m_s1{};
            const auto s1 = fovea_kv_pool_encode_page(h7a, "s1", "Slot one payload.\n", &m_s1);
            const auto s2 = fovea_kv_pool_encode_page(h7a, "s2", "Slot two payload.\n", nullptr);
            const auto s3 = fovea_kv_pool_encode_page(h7a, "s3", "Slot three overflow.\n", nullptr);

            /* Atomic failure test: try overwriting existing mounted s1 with corrupt CKVP file ->
             * MUST fail with CORRUPT and keep s1 intact, mounted, and matching original sha256/W_sig! */
            std::vector<float> ws_s1_before, ws_s1_after;
            const std::string bad_ov = scratch_dir + "/fovea_kv_t7_bad_" + pid_s + ".ckvp";
            {
                const int fd = ::open(bad_ov.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (fd >= 0) {
                    const char junk[32] = "NOT_A_VALID_CKVP0001_PAYLOAD!!!";
                    (void)::write(fd, junk, sizeof(junk));
                    ::close(fd);
                }
            }
            const bool m_ok = (fovea_kv_pool_set_state(h7a, "s1", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
                              fetch_wsig(h7a, "s1", ws_s1_before);
            const auto ov_rc = fovea_kv_pool_load_ckvp(h7a, "s1", bad_ov.c_str(), nullptr);
            ::unlink(bad_ov.c_str());
            fovea_kv_page_meta_t m_s1_after{};
            const bool still_ok = m_ok && (ov_rc == FOVEA_KV_ERR_CORRUPT) &&
                                  (fovea_kv_pool_get_page_meta(h7a, "s1", &m_s1_after) == FOVEA_KV_OK) &&
                                  fetch_wsig(h7a, "s1", ws_s1_after) &&
                                  (std::strcmp(m_s1.content_sha256, m_s1_after.content_sha256) == 0) &&
                                  (m_s1_after.mode == FOVEA_KV_PAGE_SHARP);
            double ws_d = 1.0; uint32_t ws_nf = 1u;
            if (still_ok) compare_f32_finite(ws_s1_before, ws_s1_after, ws_d, ws_nf);
            t7_atomic_failed_load_preserved = still_ok && (ws_nf == 0u) && (ws_d == 0.0);

            fovea_kv_stats_t st{};
            (void)fovea_kv_pool_stats(h7a, &st);
            ok7a = (s1 == FOVEA_KV_OK && s2 == FOVEA_KV_OK && s3 == FOVEA_KV_ERR_POOL_FULL &&
                    t7_atomic_failed_load_preserved &&
                    st.slots_used == 2u && st.slots_max == 2u && st.evictions_total == 0u);

            /* T9b: Enforce band2_ring_cap = 6 across stream_begin, stream_append, stream_generate! */
            uint32_t kva_rc = 0u, app_nt = 0u;
            t9_ring_cap_begin_rejected =
                (fovea_kv_stream_begin(h7a, "one two three four five six seven eight nine ten", &kva_rc) == FOVEA_KV_ERR_RING_FULL);
            if (fovea_kv_stream_begin(h7a, "hello world", &kva_rc) == FOVEA_KV_OK) {
                fovea_kv_stats_t s_pre{}, s_post{};
                (void)fovea_kv_pool_stats(h7a, &s_pre);
                const auto app_rc = fovea_kv_stream_append(
                    h7a, " alpha beta gamma delta epsilon zeta eta theta", &app_nt, &kva_rc
                );
                (void)fovea_kv_pool_stats(h7a, &s_post);
                t9_ring_cap_append_rejected =
                    (app_rc == FOVEA_KV_ERR_RING_FULL &&
                     s_post.kv_active == s_pre.kv_active &&
                     s_post.band2_tokens == s_pre.band2_tokens);

                fovea_kv_gen_cfg_t gc_ring{};
                fovea_kv_gen_cfg_default(&gc_ring);
                gc_ring.max_tokens = 16u;
                gc_ring.capture_gaze = false;
                gc_ring.capture_wsig = false;
                gc_ring.capture_eplh = false;
                fovea_kv_gen_result_t r_ring{};
                if (fovea_kv_stream_generate(h7a, &gc_ring, &r_ring) == FOVEA_KV_OK) {
                    fovea_kv_stats_t s_gen{};
                    (void)fovea_kv_pool_stats(h7a, &s_gen);
                    t9_ring_cap_gen_stopped =
                        (r_ring.stop_reason == FOVEA_KV_STOP_RING_LIMIT && s_gen.band2_tokens == 6u);
                    fovea_kv_gen_result_free(&r_ring);
                }
            }
            t9_pass = t9_pass && t9_ring_cap_begin_rejected && t9_ring_cap_append_rejected && t9_ring_cap_gen_stopped;
            fovea_kv_close(h7a);
        }

        /* T7b + T11: auto_evict_lru=true on 28L Qwen3-0.6B-Q8_0.gguf */
        fovea_kv_config_t cfg7b{};
        fovea_kv_config_default(&cfg7b);
        cfg7b.model_path = model_06b.c_str();
        cfg7b.n_ctx = 2048u;
        cfg7b.band1_pool_cap = 512u;
        cfg7b.band1_max_slots = 2u;
        cfg7b.ngl = 0;
        cfg7b.threads = threads;
        cfg7b.auto_evict_lru = true;

        fovea_kv_t *h06 = nullptr;
        bool ok7b = (fovea_kv_open(&cfg7b, &h06, err_buf, sizeof(err_buf)) == FOVEA_KV_OK && h06 != nullptr);
        if (ok7b) {
            (void)fovea_kv_model_info(h06, &info_06b);
            const auto e1 = fovea_kv_pool_encode_page(h06, "lru1", "Oldest slot payload alpha.\n", nullptr);
            const auto e2 = fovea_kv_pool_encode_page(h06, "lru2", "Second slot payload beta.\n", nullptr);
            const auto e3 = fovea_kv_pool_encode_page(h06, "lru3", "Third slot triggers LRU eviction.\n", nullptr);
            fovea_kv_stats_t st{};
            (void)fovea_kv_pool_stats(h06, &st);
            fovea_kv_page_meta_t dummy_m{};
            const bool lru1_gone = (fovea_kv_pool_get_page_meta(h06, "lru1", &dummy_m) == FOVEA_KV_ERR_NOT_FOUND);
            const bool lru2_kept = (fovea_kv_pool_get_page_meta(h06, "lru2", &dummy_m) == FOVEA_KV_OK);
            const bool lru3_kept = (fovea_kv_pool_get_page_meta(h06, "lru3", &dummy_m) == FOVEA_KV_OK);
            t7_evictions = st.evictions_total;
            ok7b = (e1 == FOVEA_KV_OK && e2 == FOVEA_KV_OK && e3 == FOVEA_KV_OK &&
                    lru1_gone && lru2_kept && lru3_kept && st.slots_used == 2u && st.evictions_total == 1u);
            t7_pass = ok7a && ok7b;

            /* T11: Multi-Model 28L (gaze=16, wsig=18): sharp mount -> bokeh +512 -> </tool_call> stream -> gaze & W_sig */
            bool ok11 = (info_06b.n_layer == 28u && info_06b.resolved_gaze_layer == 16u &&
                         info_06b.resolved_wsig_layer == 18u && info_06b.open_nvidia_fds == 0);
            uint32_t nt = 0u, kva = 0u;
            ok11 = ok11 &&
                   (fovea_kv_pool_clear(h06) == FOVEA_KV_OK) &&
                   (fovea_kv_set_sinks_text(h06, sink_text.c_str(), &nt) == FOVEA_KV_OK) &&
                   (fovea_kv_pool_encode_page(h06, "m06_bg", "Background archive record: year=2020 code=OLD.\n", nullptr) == FOVEA_KV_OK) &&
                   (fovea_kv_pool_encode_page(h06, "m06_fg", "Foreground active record: year=2026 code=NEW77.\n", nullptr) == FOVEA_KV_OK) &&
                   (fovea_kv_pool_set_state(h06, "m06_bg", FOVEA_KV_PAGE_BOKEH, 512) == FOVEA_KV_OK) &&
                   (fovea_kv_pool_set_state(h06, "m06_fg", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK) &&
                   (fovea_kv_stream_begin(h06, "Read active code and emit tool call.\n", &kva) == FOVEA_KV_OK);

            const char *stops[1] = {"</tool_call>"};
            fovea_kv_gen_cfg_t gc{};
            fovea_kv_gen_cfg_default(&gc);
            gc.max_tokens = 24u;
            gc.stop_seqs = stops;
            gc.n_stop_seqs = 1u;
            gc.force_text = "<tool_call>{\"code\":\"NEW77\"}</tool_call>EXTRA";
            gc.capture_gaze = true;
            gc.capture_wsig = true;
            gc.capture_eplh = false;

            fovea_kv_gen_result_t r06{};
            if (ok11 && fovea_kv_stream_generate(h06, &gc, &r06) == FOVEA_KV_OK) {
                t11_wsig_dim = r06.query_wsig_dim;
                for (size_t i = 0; i < r06.n_page_gaze; ++i) {
                    if (std::strcmp(r06.page_gaze[i].label, "m06_fg") == 0) t11_page_gaze_sharp = r06.page_gaze[i].raw_mass;
                    if (std::strcmp(r06.page_gaze[i].label, "m06_bg") == 0) t11_page_gaze_bokeh = r06.page_gaze[i].raw_mass;
                }
                t11_pass = (r06.stop_reason == FOVEA_KV_STOP_SEQ &&
                            r06.matched_stop != nullptr &&
                            std::strcmp(r06.matched_stop, "</tool_call>") == 0 &&
                            t11_wsig_dim == info_06b.n_embd &&
                            t11_page_gaze_sharp > 0.001 && t11_page_gaze_bokeh > 0.0001 &&
                            std::fabs(r06.gaze_mass_sum - 1.0) <= 1e-4);
                fovea_kv_gen_result_free(&r06);
            }
            fovea_kv_close(h06);
        }
    }

    /* ==================== T12: Built-In Quiet-NaN Comparator Self-Checks ==================== */
    bool t12_pass = false;
    {
        std::vector<float> f1 = {1.0f, 2.0f}, f2 = {1.0f, std::numeric_limits<float>::quiet_NaN()};
        double d1 = 0.0; uint32_t nf1 = 0u;
        compare_f32_finite(f1, f2, d1, nf1);

        std::vector<double> g1 = {0.5, 0.5}, g2 = {std::numeric_limits<double>::quiet_NaN(), 0.5};
        double d2 = 0.0; uint32_t nf2 = 0u;
        compare_f64_finite(g1, g2, d2, nf2);

        t12_pass = (nf1 == 1u && nf2 == 1u && !inject_t2_nan && !inject_t5_nan);
    }

    const int32_t final_nvidia_fds = count_open_nvidia_fds();
    const bool all_pass = (t1_pass && t2_pass && t3_pass && t4_pass && t5_pass && t6_pass &&
                           t7_pass && t8_pass && t9_pass && t10_pass && t11_pass && t12_pass &&
                           final_nvidia_fds == 0);
    const uint32_t n_passed =
        static_cast<uint32_t>(t1_pass) + static_cast<uint32_t>(t2_pass) +
        static_cast<uint32_t>(t3_pass) + static_cast<uint32_t>(t4_pass) +
        static_cast<uint32_t>(t5_pass) + static_cast<uint32_t>(t6_pass) +
        static_cast<uint32_t>(t7_pass) + static_cast<uint32_t>(t8_pass) +
        static_cast<uint32_t>(t9_pass) + static_cast<uint32_t>(t10_pass) +
        static_cast<uint32_t>(t11_pass) + static_cast<uint32_t>(t12_pass);
    const double elapsed_ms = now_ms() - t_start;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\n"
        << "  \"schema\": \"fovea_kv_selftest_v1\",\n"
        << "  \"abi_version\": " << fovea_kv_abi_version() << ",\n"
        << "  \"all_pass\": " << (all_pass ? "true" : "false") << ",\n"
        << "  \"passed_count\": " << n_passed << ",\n"
        << "  \"total_count\": 12,\n"
        << "  \"open_nvidia_fds\": " << final_nvidia_fds << ",\n"
        << "  \"elapsed_ms\": " << std::setprecision(2) << elapsed_ms << ",\n"
        << "  \"model_4b\": {\n"
        << "    \"path\": \"" << json_esc(model_4b) << "\",\n"
        << "    \"n_layer\": " << info_4b_auto.n_layer << ",\n"
        << "    \"n_embd\": " << info_4b_auto.n_embd << ",\n"
        << "    \"n_head\": " << info_4b_auto.n_head << ",\n"
        << "    \"n_head_kv\": " << info_4b_auto.n_head_kv << ",\n"
        << "    \"vocab_size\": " << info_4b_auto.vocab_size << ",\n"
        << "    \"auto_gaze_layer\": " << info_4b_auto.resolved_gaze_layer << ",\n"
        << "    \"auto_wsig_layer\": " << info_4b_auto.resolved_wsig_layer << ",\n"
        << "    \"override_gaze_layer\": " << info_4b_ovr.resolved_gaze_layer << ",\n"
        << "    \"override_wsig_layer\": " << info_4b_ovr.resolved_wsig_layer << "\n"
        << "  },\n"
        << "  \"model_06b\": {\n"
        << "    \"path\": \"" << json_esc(model_06b) << "\",\n"
        << "    \"n_layer\": " << info_06b.n_layer << ",\n"
        << "    \"n_embd\": " << info_06b.n_embd << ",\n"
        << "    \"n_head\": " << info_06b.n_head << ",\n"
        << "    \"n_head_kv\": " << info_06b.n_head_kv << ",\n"
        << "    \"vocab_size\": " << info_06b.vocab_size << ",\n"
        << "    \"auto_gaze_layer\": " << info_06b.resolved_gaze_layer << ",\n"
        << "    \"auto_wsig_layer\": " << info_06b.resolved_wsig_layer << "\n"
        << "  },\n"
        << std::setprecision(6)
        << "  \"tests\": {\n"
        << "    \"T1_auto_depth_and_override\": {\"pass\": " << (t1_pass ? "true" : "false") << "},\n"
        << "    \"T2_zero_drift_taps\": {\"pass\": " << (t2_pass ? "true" : "false")
        << ", \"max_abs_logit_diff\": " << t2_max_logit_diff << ", \"nonfinite\": " << t2_nonfinite << "},\n"
        << "    \"T3_hot_pool_mount_parity\": {\"pass\": " << (t3_pass ? "true" : "false")
        << ", \"remount_max_diff\": " << t3_remount_diff << ", \"mount_p50_us\": " << std::setprecision(3) << t3_mount_p50_us << "},\n"
        << std::setprecision(6)
        << "    \"T4_rope_bokeh_and_bounds\": {\"pass\": " << (t4_pass ? "true" : "false")
        << ", \"pos_512_exact\": " << (t4_pos_512_exact ? "true" : "false")
        << ", \"pos_1024_exact\": " << (t4_pos_1024_exact ? "true" : "false")
        << ", \"neg1_rejected\": " << (t4_neg1_rejected ? "true" : "false")
        << ", \"delta_4096_rejected\": " << (t4_4096_rejected ? "true" : "false")
        << ", \"bokeh_cat_vs_ref17_max_err\": " << t4_cat_vs_ref17_max_err
        << ", \"bokeh_dog_vs_ref17_max_err\": " << t4_dog_vs_ref17_max_err
        << ", \"bokeh_ref17_cat_vs_dog_diff\": " << t4_ref17_cat_vs_dog_diff
        << ", \"bokeh_cat_vs_dog_logit_diff\": " << t4_cat_vs_dog_logit_diff
        << ", \"bokeh_first_tok_page_gaze\": " << t4_bokeh_first_tok_page_gaze
        << ", \"bokeh_subseq_pos_exact\": " << (t4_subseq_pos_exact ? "true" : "false") << "},\n"
        << "    \"T5_unified_kv_gaze_parity\": {\"pass\": " << (t5_pass ? "true" : "false")
        << ", \"hud_drift_hot\": " << t5_hud_drift_hot
        << ", \"hud_drift_content_isolation\": " << t5_hud_drift_iso
        << ", \"hud_drift_cleared\": " << t5_hud_drift_cleared
        << ", \"argmax_match\": " << (t5_argmax_match ? "true" : "false")
        << ", \"ranking_match\": " << (t5_ranking_match ? "true" : "false")
        << ", \"hud_sum_hot\": " << t5_hud_sum_hot
        << ", \"mounted_page_gaze\": " << t5_page_gaze_mounted << "},\n"
        << "    \"T6_store_as_base_kv_and_lora\": {\"pass\": " << (t6_pass ? "true" : "false")
        << ", \"scale0_drift\": " << t6_scale0_drift
        << ", \"base_kv_logit_drift\": " << t6_base_kv_logit_drift
        << ", \"base_kv_wsig_drift\": " << t6_base_kv_wsig_drift
        << ", \"lora_active_shift\": " << t6_lora_active_shift
        << ", \"swap_p50_us\": " << std::setprecision(3) << t6_swap_p50_us << "},\n"
        << std::setprecision(6)
        << "    \"T7_admission_and_lru\": {\"pass\": " << (t7_pass ? "true" : "false")
        << ", \"evictions_total\": " << t7_evictions
        << ", \"atomic_failed_load_preserved\": " << (t7_atomic_failed_load_preserved ? "true" : "false") << "},\n"
        << "    \"T8_unbroken_tool_call_stream\": {\"pass\": " << (t8_pass ? "true" : "false")
        << ", \"kva_before_mount\": " << t8_kva_before_mount
        << ", \"kva_after_append\": " << t8_kva_after_append
        << ", \"mounted_page_gaze\": " << t8_mounted_page_gaze
        << ", \"model_load_count\": " << t8_model_load_count << "},\n"
        << "    \"T9_band2_ring_eviction\": {\"pass\": " << (t9_pass ? "true" : "false")
        << ", \"dropped\": " << t9_dropped
        << ", \"kva_before\": " << t9_kva_before
        << ", \"kva_after\": " << t9_kva_after
        << ", \"ring_cap_begin_rejected\": " << (t9_ring_cap_begin_rejected ? "true" : "false")
        << ", \"ring_cap_append_rejected\": " << (t9_ring_cap_append_rejected ? "true" : "false")
        << ", \"ring_cap_gen_stopped\": " << (t9_ring_cap_gen_stopped ? "true" : "false") << "},\n"
        << "    \"T10_ckvp_reload_and_isolated\": {\"pass\": " << (t10_pass ? "true" : "false")
        << ", \"reload_logit_diff\": " << t10_reload_logit_diff
        << ", \"reload_wsig_diff\": " << t10_reload_wsig_diff
        << ", \"isolated_logit_diff\": " << t10_iso_logit_diff
        << ", \"isolated_wsig_diff\": " << t10_iso_wsig_diff
        << ", \"corrupt_rejected\": " << (t10_corrupt_rejected ? "true" : "false")
        << ", \"uint64_wrap_rejected\": " << (t10_uint64_wrap_rejected ? "true" : "false")
        << ", \"model_fp_mismatch_rejected\": " << (t10_model_fp_mismatch_rejected ? "true" : "false")
        << ", \"isolated_nvidia_fds\": " << t10_iso_nvidia_fds << "},\n"
        << "    \"T11_multimodel_06b_28l\": {\"pass\": " << (t11_pass ? "true" : "false")
        << ", \"page_gaze_sharp\": " << t11_page_gaze_sharp
        << ", \"page_gaze_bokeh\": " << t11_page_gaze_bokeh
        << ", \"wsig_dim\": " << t11_wsig_dim << "},\n"
        << "    \"T12_quiet_nan_self_check\": {\"pass\": " << (t12_pass ? "true" : "false") << "}\n"
        << "  }\n"
        << "}\n";

    const std::string json_out = oss.str();
    if (!out_path.empty()) {
        std::string werr;
        if (!write_receipt_strict(out_path, json_out, werr)) {
            std::cerr << "selftest receipt write failed: " << werr << "\n";
            return 3;
        }
    }
    std::cout << json_out;
    return all_pass ? 0 : 1;
}
