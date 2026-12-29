/* SPDX-License-Identifier: MIT */
/* fovea_kv_rollback_test.cpp — 9-Scenario Injected-OOM, Sustained-OOM, Ring-Evict & Serialized-Backup Suite.
 *
 * Built ONLY when -DFOVEA_KV_BUILD_FAULT_TEST=ON (never linked into shipped libfovea_kv.so).
 * Exercises:
 *   S1: 2-victim Phase-2 OOM during saved_pages capture (FOVEA_KV_ERR_OOM)
 *   S2: 2-victim late remount_seq0 failure after seq 0 mutation (FOVEA_KV_ERR_INTERNAL)
 *   S3: 2-victim late OOM after remount_seq0 mutation (FOVEA_KV_ERR_OOM)
 *   S4: Replace + victim + active stream rollback (OOM + late remount failure)
 *   S5: gen_result RAII mid-construction OOM (0 leaks + measured control logit parity + stats)
 *   S6: True sustained-OOM multi-victim admission rollback (verified admission_entered >= 1,
 *       victims_demoted >= 2, rollback_entered >= 1, rollback_heap_allocs == 0 via operator new
 *       interception, immediate get_logits 0.000000000 + live append continuation 0.000000000)
 *   S7: Failure inside refresh_seq0_last_logits on active-stream pool_encode_page & tapped pool_load_ckvp
 *   S8: Atomic full-operation ring eviction recovery + early planning rejection preserving HUD bookkeeping
 *   S9: Fail-closed serialized seq-0 backup rejection (before mutation) + checked serialized restore
 */

#include "fovea_kv.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

struct FoveaFaultTelemetry {
    uint64_t admission_entered;
    uint64_t victims_demoted;
    uint64_t rollback_entered;
    uint64_t rollback_heap_allocs;
    uint64_t serialized_backup_used;
    uint64_t serialized_backup_rejected;
    bool     in_commit_remount;
    bool     in_rollback_window;
    bool     fail_alloc_in_rollback;
};
extern FoveaFaultTelemetry g_fovea_fault_telemetry;

#if !defined(__SANITIZE_ADDRESS__)
__attribute__((noinline))
void *operator new(std::size_t sz) {
    if (g_fovea_fault_telemetry.in_rollback_window) {
        ++g_fovea_fault_telemetry.rollback_heap_allocs;
        if (g_fovea_fault_telemetry.fail_alloc_in_rollback) {
            throw std::bad_alloc();
        }
    }
    void *p = std::malloc(sz == 0u ? 1u : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

__attribute__((noinline))
void *operator new[](std::size_t sz) {
    return ::operator new(sz);
}

__attribute__((noinline))
void *operator new(std::size_t sz, const std::nothrow_t &) noexcept {
    if (g_fovea_fault_telemetry.in_rollback_window) {
        ++g_fovea_fault_telemetry.rollback_heap_allocs;
        if (g_fovea_fault_telemetry.fail_alloc_in_rollback) {
            return nullptr;
        }
    }
    return std::malloc(sz == 0u ? 1u : sz);
}

__attribute__((noinline))
void operator delete(void *p) noexcept {
    std::free(p);
}

__attribute__((noinline))
void operator delete[](void *p) noexcept {
    std::free(p);
}

__attribute__((noinline))
void operator delete(void *p, std::size_t) noexcept {
    std::free(p);
}

__attribute__((noinline))
void operator delete[](void *p, std::size_t) noexcept {
    std::free(p);
}
#endif

namespace {

static void reset_telemetry() noexcept {
    g_fovea_fault_telemetry.admission_entered = 0u;
    g_fovea_fault_telemetry.victims_demoted = 0u;
    g_fovea_fault_telemetry.rollback_entered = 0u;
    g_fovea_fault_telemetry.rollback_heap_allocs = 0u;
    g_fovea_fault_telemetry.serialized_backup_used = 0u;
    g_fovea_fault_telemetry.serialized_backup_rejected = 0u;
    g_fovea_fault_telemetry.in_commit_remount = false;
    g_fovea_fault_telemetry.in_rollback_window = false;
    g_fovea_fault_telemetry.fail_alloc_in_rollback = false;
}

static int count_open_nvidia_fds() {
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int count = 0;
    struct dirent *ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        if (ent->d_name[0] == '.') continue;
        std::string p = std::string("/proc/self/fd/") + ent->d_name;
        char buf[512];
        ssize_t n = readlink(p.c_str(), buf, sizeof(buf) - 1);
        if (n <= 0) continue;
        buf[n] = '\0';
        std::string tgt(buf);
        if (tgt.find("/dev/nvidia") != std::string::npos || tgt.find("nvidia") != std::string::npos) {
            ++count;
        }
    }
    closedir(d);
    return count;
}

static void clear_all_faults() {
    unsetenv("FOVEA_KV_FAULT_POOL_OOM_PHASE2");
    unsetenv("FOVEA_KV_FAULT_REMOUNT_AFTER_SEQ0");
    unsetenv("FOVEA_KV_FAULT_AFTER_SHADOW_DECODE");
    unsetenv("FOVEA_KV_FAULT_POOL_OOM_AFTER_REMOUNT");
    unsetenv("FOVEA_KV_FAULT_GEN_RESULT_OOM");
    unsetenv("FOVEA_KV_FAULT_GENERATE_SECOND_STEP");
    unsetenv("FOVEA_KV_FAULT_SUSTAINED_OOM_REMOUNT");
    unsetenv("FOVEA_KV_FAULT_REFRESH_FAIL");
    unsetenv("FOVEA_KV_FAULT_FORCE_SERIALIZED_BACKUP");
    unsetenv("FOVEA_KV_FAULT_INCOMPLETE_BACKUP");
    unsetenv("FOVEA_KV_FAULT_APPEND_MID_CHUNK");
    unsetenv("FOVEA_KV_FAULT_RESTORE_ZERO");
    g_fovea_fault_telemetry.fail_alloc_in_rollback = false;
}

static std::string make_exact_tokens_text(fovea_kv_t *h, uint32_t n_toks, const char *unit) {
    std::string out;
    out.reserve(static_cast<size_t>(n_toks) * 5u);
    for (uint32_t i = 0u; i < n_toks; ++i) {
        if (i > 0u) out += ' ';
        out += unit;
    }
    size_t got = 0u;
    if (fovea_kv_tokenize(h, out.c_str(), false, nullptr, 0u, &got) != FOVEA_KV_OK) {
        return std::string();
    }
    while (got < n_toks) {
        out += ' ';
        out += unit;
        if (fovea_kv_tokenize(h, out.c_str(), false, nullptr, 0u, &got) != FOVEA_KV_OK) return std::string();
    }
    return out;
}

static bool compare_logits_exact(const std::vector<float> &a,
                                 const std::vector<float> &b,
                                 double &out_max_diff,
                                 size_t &out_nonfinite) {
    out_max_diff = 0.0;
    out_nonfinite = 0u;
    if (a.size() != b.size() || a.empty()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++out_nonfinite;
            continue;
        }
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > out_max_diff) out_max_diff = d;
    }
    return (out_nonfinite == 0u && out_max_diff == 0.0);
}

struct ScenarioResult {
    std::string name;
    bool pass = false;
    int fault_rc = -1;
    int expected_rc = -1;
    uint32_t slots_used = 0u;
    uint64_t evictions_total = 0u;
    uint32_t band1_mounted_tokens = 0u;
    double max_abs_logit_diff = -1.0;
    size_t nonfinite = 0u;
    uint64_t admission_entered = 0u;
    uint64_t victims_demoted = 0u;
    uint64_t rollback_entered = 0u;
    uint64_t rollback_heap_allocs = 0u;
    uint64_t serialized_backup_used = 0u;
    uint64_t serialized_backup_rejected = 0u;
    std::string detail;
};

static bool enable_taps = true;

static fovea_kv_t *open_pool_handle(const std::string &model_path,
                                    uint32_t pool_cap,
                                    uint32_t max_slots,
                                    uint32_t &out_vocab,
                                    std::string &err) {
    fovea_kv_config_t cfg;
    fovea_kv_config_default(&cfg);
    cfg.model_path = model_path.c_str();
    cfg.n_ctx = 512u;
    cfg.band1_pool_cap = pool_cap;
    cfg.band1_max_slots = max_slots;
    cfg.band2_ring_cap = 64u;
    cfg.ngl = 0;
    cfg.threads = 4;
    cfg.auto_evict_lru = true;
    cfg.enable_taps = enable_taps;

    fovea_kv_t *h = nullptr;
    char ebuf[512] = {0};
    if (fovea_kv_open(&cfg, &h, ebuf, sizeof(ebuf)) != FOVEA_KV_OK || !h) {
        err = std::string("fovea_kv_open failed: ") + ebuf;
        return nullptr;
    }
    fovea_kv_model_info_t mi{};
    if (fovea_kv_model_info(h, &mi) != FOVEA_KV_OK || mi.open_nvidia_fds != 0 || mi.vocab_size == 0u) {
        err = "model_info check failed or non-zero NVIDIA FDs";
        fovea_kv_close(h);
        return nullptr;
    }
    out_vocab = mi.vocab_size;
    return h;
}

static bool capture_control_append_logits(const std::string &model_path,
                                          const char *begin_prompt,
                                          const char *append_txt,
                                          std::vector<float> &out_logits,
                                          uint32_t &out_vocab) {
    clear_all_faults();
    std::string err;
    fovea_kv_t *ctrl = open_pool_handle(model_path, 4u, 4u, out_vocab, err);
    if (!ctrl) return false;
    fovea_kv_page_meta_t ma{}, mb{};
    uint32_t kva0 = 0u, app_n = 0u, kva1 = 0u;
    size_t got = 0u;
    out_logits.assign(out_vocab, 0.0f);
    const bool ok =
        fovea_kv_pool_encode_page(ctrl, "a", "cat", &ma) == FOVEA_KV_OK &&
        fovea_kv_pool_set_state(ctrl, "a", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK &&
        fovea_kv_pool_encode_page(ctrl, "b", "dog", &mb) == FOVEA_KV_OK &&
        fovea_kv_pool_set_state(ctrl, "b", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK &&
        fovea_kv_stream_begin(ctrl, begin_prompt, &kva0) == FOVEA_KV_OK && kva0 > 2u &&
        fovea_kv_stream_append(ctrl, append_txt, &app_n, &kva1) == FOVEA_KV_OK && app_n > 0u &&
        fovea_kv_get_logits(ctrl, out_logits.data(), out_vocab, &got) == FOVEA_KV_OK && got == out_vocab;
    fovea_kv_close(ctrl);
    return ok;
}

static ScenarioResult run_two_victim_fault_scenario(const std::string &model_path,
                                                    const std::string &name,
                                                    const char *fault_env,
                                                    fovea_kv_status_t expected_rc) {
    ScenarioResult sr;
    sr.name = name;
    sr.expected_rc = static_cast<int>(expected_rc);
    clear_all_faults();
    reset_telemetry();

    uint32_t vocab = 0u;
    std::string oerr;
    fovea_kv_t *h = open_pool_handle(model_path, 2u, 2u, vocab, oerr);
    if (!h) {
        sr.detail = oerr;
        return sr;
    }

    fovea_kv_page_meta_t ma{}, mb{}, mnew{};
    if (fovea_kv_pool_encode_page(h, "a", "cat", &ma) != FOVEA_KV_OK || ma.n_tokens != 1u ||
        fovea_kv_pool_set_state(h, "a", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_pool_encode_page(h, "b", "dog", &mb) != FOVEA_KV_OK || mb.n_tokens != 1u ||
        fovea_kv_pool_set_state(h, "b", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK) {
        sr.detail = "setup of pages a & b failed";
        fovea_kv_close(h);
        return sr;
    }

    uint32_t kva_base = 0u;
    std::vector<float> base_logits(vocab, 0.0f);
    size_t got_n = 0u;
    if (fovea_kv_stream_begin(h, "yes", &kva_base) != FOVEA_KV_OK || kva_base != 3u ||
        fovea_kv_get_logits(h, base_logits.data(), vocab, &got_n) != FOVEA_KV_OK || got_n != vocab ||
        fovea_kv_stream_reset(h) != FOVEA_KV_OK) {
        sr.detail = "baseline logit capture failed";
        fovea_kv_close(h);
        return sr;
    }

    reset_telemetry();
    g_fovea_fault_telemetry.fail_alloc_in_rollback = true;
    setenv(fault_env, "1", 1);
    const fovea_kv_status_t rc = fovea_kv_pool_encode_page(h, "new", "cat dog", &mnew);
    clear_all_faults();
    sr.fault_rc = static_cast<int>(rc);
    sr.admission_entered = g_fovea_fault_telemetry.admission_entered;
    sr.victims_demoted = g_fovea_fault_telemetry.victims_demoted;
    sr.rollback_entered = g_fovea_fault_telemetry.rollback_entered;
    sr.rollback_heap_allocs = g_fovea_fault_telemetry.rollback_heap_allocs;

    fovea_kv_page_meta_t ma2{}, mb2{}, mchk{};
    const fovea_kv_status_t rca = fovea_kv_pool_get_page_meta(h, "a", &ma2);
    const fovea_kv_status_t rcb = fovea_kv_pool_get_page_meta(h, "b", &mb2);
    const fovea_kv_status_t rcnew = fovea_kv_pool_get_page_meta(h, "new", &mchk);

    fovea_kv_stats_t st{};
    const fovea_kv_status_t rcst = fovea_kv_pool_stats(h, &st);
    sr.slots_used = st.slots_used;
    sr.evictions_total = st.evictions_total;
    sr.band1_mounted_tokens = st.band1_mounted_tokens;

    uint32_t kva_post = 0u;
    std::vector<float> post_logits(vocab, 0.0f);
    size_t got_n2 = 0u;
    bool logits_ok = false;
    if (fovea_kv_stream_begin(h, "yes", &kva_post) == FOVEA_KV_OK && kva_post == 3u &&
        fovea_kv_get_logits(h, post_logits.data(), vocab, &got_n2) == FOVEA_KV_OK && got_n2 == vocab) {
        logits_ok = compare_logits_exact(base_logits, post_logits, sr.max_abs_logit_diff, sr.nonfinite);
    }

    bool recovery_ok = false;
    fovea_kv_page_meta_t mrec{};
    fovea_kv_stats_t st_after{};
    if (fovea_kv_stream_reset(h) == FOVEA_KV_OK &&
        fovea_kv_pool_encode_page(h, "new", "cat dog", &mrec) == FOVEA_KV_OK &&
        mrec.n_tokens == 2u &&
        fovea_kv_pool_stats(h, &st_after) == FOVEA_KV_OK &&
        st_after.slots_used == 1u && st_after.evictions_total == 2u && st_after.band1_mounted_tokens == 0u) {
        recovery_ok = true;
    }

    const bool state_ok =
        (rc == expected_rc) &&
        (sr.admission_entered >= 1u && sr.rollback_entered >= 1u && sr.rollback_heap_allocs == 0u) &&
        (rca == FOVEA_KV_OK && ma2.mode == FOVEA_KV_PAGE_SHARP && ma2.pos_min == 0 && ma2.pos_max == 0 &&
         std::strcmp(ma2.content_sha256, ma.content_sha256) == 0) &&
        (rcb == FOVEA_KV_OK && mb2.mode == FOVEA_KV_PAGE_SHARP && mb2.pos_min == 1 && mb2.pos_max == 1 &&
         std::strcmp(mb2.content_sha256, mb.content_sha256) == 0) &&
        (rcnew == FOVEA_KV_ERR_NOT_FOUND) &&
        (rcst == FOVEA_KV_OK && st.slots_used == 2u && st.evictions_total == 0u &&
         st.band1_mounted_tokens == 2u && st.band1_pinned_tokens == 2u &&
         st.kv_active == 2u && st.logical_pos == 2u);

    sr.pass = state_ok && logits_ok && recovery_ok;
    sr.detail = sr.pass ? "ok" : "two-victim fault rollback invariant failed";
    fovea_kv_close(h);
    return sr;
}

static ScenarioResult run_replace_plus_victim_active_stream(const std::string &model_path) {
    ScenarioResult sr;
    sr.name = "S4_replace_plus_victim_active_stream_rollback";
    sr.expected_rc = static_cast<int>(FOVEA_KV_ERR_INTERNAL);
    clear_all_faults();
    reset_telemetry();

    uint32_t vocab = 0u;
    std::string oerr;
    fovea_kv_t *h = open_pool_handle(model_path, 2u, 2u, vocab, oerr);
    if (!h) {
        sr.detail = oerr;
        return sr;
    }

    fovea_kv_page_meta_t ma{}, mb{}, mrep{};
    if (fovea_kv_pool_encode_page(h, "a", "cat", &ma) != FOVEA_KV_OK || ma.n_tokens != 1u ||
        fovea_kv_pool_set_state(h, "a", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_pool_encode_page(h, "b", "dog", &mb) != FOVEA_KV_OK || mb.n_tokens != 1u ||
        fovea_kv_pool_set_state(h, "b", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK) {
        sr.detail = "setup failed";
        fovea_kv_close(h);
        return sr;
    }

    uint32_t kva_base = 0u;
    std::vector<float> base_logits(vocab, 0.0f);
    size_t got_n = 0u;
    if (fovea_kv_stream_begin(h, "yes", &kva_base) != FOVEA_KV_OK || kva_base != 3u ||
        fovea_kv_get_logits(h, base_logits.data(), vocab, &got_n) != FOVEA_KV_OK || got_n != vocab) {
        sr.detail = "active stream baseline failed";
        fovea_kv_close(h);
        return sr;
    }

    reset_telemetry();
    g_fovea_fault_telemetry.fail_alloc_in_rollback = true;
    setenv("FOVEA_KV_FAULT_POOL_OOM_PHASE2", "1", 1);
    const fovea_kv_status_t rc_oom = fovea_kv_pool_encode_page(h, "a", "cat dog", &mrep);
    clear_all_faults();

    g_fovea_fault_telemetry.fail_alloc_in_rollback = true;
    setenv("FOVEA_KV_FAULT_REMOUNT_AFTER_SEQ0", "1", 1);
    const fovea_kv_status_t rc_rem = fovea_kv_pool_encode_page(h, "a", "cat dog", &mrep);
    clear_all_faults();
    sr.fault_rc = static_cast<int>(rc_rem);
    sr.admission_entered = g_fovea_fault_telemetry.admission_entered;
    sr.victims_demoted = g_fovea_fault_telemetry.victims_demoted;
    sr.rollback_entered = g_fovea_fault_telemetry.rollback_entered;
    sr.rollback_heap_allocs = g_fovea_fault_telemetry.rollback_heap_allocs;

    fovea_kv_page_meta_t ma2{}, mb2{};
    const fovea_kv_status_t rca = fovea_kv_pool_get_page_meta(h, "a", &ma2);
    const fovea_kv_status_t rcb = fovea_kv_pool_get_page_meta(h, "b", &mb2);
    fovea_kv_stats_t st{};
    const fovea_kv_status_t rcst = fovea_kv_pool_stats(h, &st);
    sr.slots_used = st.slots_used;
    sr.evictions_total = st.evictions_total;
    sr.band1_mounted_tokens = st.band1_mounted_tokens;

    std::vector<float> post_logits(vocab, 0.0f);
    size_t got_n2 = 0u;
    bool logits_ok = false;
    if (fovea_kv_get_logits(h, post_logits.data(), vocab, &got_n2) == FOVEA_KV_OK && got_n2 == vocab) {
        logits_ok = compare_logits_exact(base_logits, post_logits, sr.max_abs_logit_diff, sr.nonfinite);
    }

    const bool state_ok =
        (rc_oom == FOVEA_KV_ERR_OOM) &&
        (rc_rem == FOVEA_KV_ERR_INTERNAL) &&
        (sr.admission_entered == 2u && sr.victims_demoted == 2u && sr.rollback_entered == 2u && sr.rollback_heap_allocs == 0u) &&
        (rca == FOVEA_KV_OK && ma2.mode == FOVEA_KV_PAGE_SHARP && ma2.n_tokens == 1u &&
         ma2.pos_min == 0 && ma2.pos_max == 0 && std::strcmp(ma2.content_sha256, ma.content_sha256) == 0) &&
        (rcb == FOVEA_KV_OK && mb2.mode == FOVEA_KV_PAGE_SHARP && mb2.n_tokens == 1u &&
         mb2.pos_min == 1 && mb2.pos_max == 1 && std::strcmp(mb2.content_sha256, mb.content_sha256) == 0) &&
        (rcst == FOVEA_KV_OK && st.slots_used == 2u && st.evictions_total == 0u &&
         st.band1_mounted_tokens == 2u && st.kv_active == 3u && st.logical_pos == 3u);

    sr.pass = state_ok && logits_ok;
    sr.detail = sr.pass ? "ok" : "replace+victim active-stream rollback invariant failed";
    fovea_kv_close(h);
    return sr;
}

static ScenarioResult generation_rollback(const std::string &model_path, bool mid_call) {
    ScenarioResult sr;
    sr.name = mid_call ? "generate_second_step_restores_stream" : "S5_gen_result_raii_oom_no_leak";
    sr.expected_rc = mid_call ? FOVEA_KV_ERR_INTERNAL : FOVEA_KV_ERR_OOM;
    clear_all_faults();
    reset_telemetry();

    uint32_t vocab = 0u;
    std::string oerr;
    fovea_kv_t *h = open_pool_handle(model_path, 2u, 2u, vocab, oerr);
    if (!h) {
        sr.detail = oerr;
        return sr;
    }

    fovea_kv_page_meta_t ma{};
    if (fovea_kv_pool_encode_page(h, "a", "cat", &ma) != FOVEA_KV_OK ||
        fovea_kv_pool_set_state(h, "a", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_stream_begin(h, "yes", nullptr) != FOVEA_KV_OK) {
        sr.detail = "setup failed";
        fovea_kv_close(h);
        return sr;
    }

    fovea_kv_gen_cfg_t gc{};
    fovea_kv_gen_cfg_default(&gc);
    gc.force_text = "yes yes";
    gc.max_tokens = 2u;
    gc.capture_gaze = true;
    gc.capture_wsig = true;

    fovea_kv_gen_result_t r{};
    setenv(mid_call ? "FOVEA_KV_FAULT_GENERATE_SECOND_STEP" : "FOVEA_KV_FAULT_GEN_RESULT_OOM", "1", 1);
    const fovea_kv_status_t rc = fovea_kv_stream_generate(h, &gc, &r);
    clear_all_faults();
    sr.fault_rc = static_cast<int>(rc);

    const bool unpublished = (r.text == nullptr && r.token_ids == nullptr &&
                              r.page_gaze == nullptr && r.hud_gaze == nullptr &&
                              r.query_wsig == nullptr && r.matched_stop == nullptr);

    fovea_kv_gen_result_t r2{};
    const fovea_kv_status_t rc2 = fovea_kv_stream_generate(h, &gc, &r2);
    const bool follow_ok = (rc2 == FOVEA_KV_OK && r2.text != nullptr && r2.n_tokens == 2u &&
                            r2.n_page_gaze == unsigned(enable_taps) && (r2.query_wsig != nullptr) == enable_taps);
    fovea_kv_gen_result_free(&r2);

    std::vector<float> got_logits(vocab, 0.0f);
    size_t got_n = 0u;
    bool got_ok = (fovea_kv_get_logits(h, got_logits.data(), vocab, &got_n) == FOVEA_KV_OK && got_n == vocab);

    fovea_kv_stats_t st{};
    const bool st_ok = (fovea_kv_pool_stats(h, &st) == FOVEA_KV_OK &&
                        st.slots_used == 1u && st.evictions_total == 0u && st.band1_mounted_tokens == 1u);
    sr.slots_used = st.slots_used;
    sr.evictions_total = st.evictions_total;
    sr.band1_mounted_tokens = st.band1_mounted_tokens;
    fovea_kv_close(h);

    uint32_t ctrl_vocab = 0u;
    std::string cerr;
    fovea_kv_t *ctrl = open_pool_handle(model_path, 2u, 2u, ctrl_vocab, cerr);
    std::vector<float> ctrl_logits(vocab, 0.0f);
    bool logits_ok = false;
    if (ctrl && ctrl_vocab == vocab) {
        fovea_kv_page_meta_t cm{};
        fovea_kv_gen_result_t cr1{};
        size_t cn = 0u;
        if (fovea_kv_pool_encode_page(ctrl, "a", "cat", &cm) == FOVEA_KV_OK &&
            fovea_kv_pool_set_state(ctrl, "a", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK &&
            fovea_kv_stream_begin(ctrl, "yes", nullptr) == FOVEA_KV_OK &&
            fovea_kv_stream_generate(ctrl, &gc, &cr1) == FOVEA_KV_OK &&
            fovea_kv_get_logits(ctrl, ctrl_logits.data(), vocab, &cn) == FOVEA_KV_OK && cn == vocab && got_ok) {
            logits_ok = compare_logits_exact(ctrl_logits, got_logits, sr.max_abs_logit_diff, sr.nonfinite);
        }
        fovea_kv_gen_result_free(&cr1);
        fovea_kv_close(ctrl);
    }

    sr.pass = (static_cast<int>(rc) == sr.expected_rc) && unpublished && follow_ok && st_ok && logits_ok;
    sr.detail = sr.pass ? "ok" : "gen_result RAII OOM, stats, or measured logit parity invariant failed";
    return sr;
}

/* S6: TRUE Sustained-OOM Multi-Victim Admission Rollback!
 * Fault triggers STRICTLY inside commit_staged_page -> remount_seq0 (AFTER refresh_seq0_last_logits
 * succeeds AND AFTER both victims a & b have been demoted), with operator new blocked throughout
 * rollback to prove rollback_heap_allocs == 0! */
static ScenarioResult run_sustained_oom_active_stream_rollback(const std::string &model_path,
                                                               const std::vector<float> &ctrl_append_logits) {
    ScenarioResult sr;
    sr.name = "S6_sustained_oom_active_stream_rollback";
    sr.expected_rc = static_cast<int>(FOVEA_KV_ERR_OOM);
    clear_all_faults();
    reset_telemetry();

    uint32_t vocab = 0u;
    std::string oerr;
    fovea_kv_t *h = open_pool_handle(model_path, 2u, 2u, vocab, oerr);
    if (!h) {
        sr.detail = oerr;
        return sr;
    }

    fovea_kv_page_meta_t ma{}, mb{}, mnew{};
    if (fovea_kv_pool_encode_page(h, "a", "cat", &ma) != FOVEA_KV_OK || ma.n_tokens != 1u ||
        fovea_kv_pool_set_state(h, "a", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_pool_encode_page(h, "b", "dog", &mb) != FOVEA_KV_OK || mb.n_tokens != 1u ||
        fovea_kv_pool_set_state(h, "b", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK) {
        sr.detail = "setup failed";
        fovea_kv_close(h);
        return sr;
    }

    uint32_t kva_base = 0u;
    std::vector<float> base_logits(vocab, 0.0f);
    std::vector<float> imm_logits(vocab, 0.0f); /* Pre-allocated BEFORE fault arming! */
    size_t got_n = 0u;
    if (fovea_kv_stream_begin(h, "yes", &kva_base) != FOVEA_KV_OK || kva_base != 3u ||
        fovea_kv_get_logits(h, base_logits.data(), vocab, &got_n) != FOVEA_KV_OK || got_n != vocab) {
        sr.detail = "active stream baseline failed";
        fovea_kv_close(h);
        return sr;
    }

    reset_telemetry();
    g_fovea_fault_telemetry.fail_alloc_in_rollback = true;
    setenv("FOVEA_KV_FAULT_SUSTAINED_OOM_REMOUNT", "1", 1);
    const fovea_kv_status_t rc = fovea_kv_pool_encode_page(h, "new", "cat dog", &mnew);
    sr.fault_rc = static_cast<int>(rc);
    sr.admission_entered = g_fovea_fault_telemetry.admission_entered;
    sr.victims_demoted = g_fovea_fault_telemetry.victims_demoted;
    sr.rollback_entered = g_fovea_fault_telemetry.rollback_entered;
    sr.rollback_heap_allocs = g_fovea_fault_telemetry.rollback_heap_allocs;

    /* Immediately read logits WHILE sustained OOM is STILL armed (zero test-side alloc!) */
    size_t got_imm = 0u;
    const fovea_kv_status_t rc_gl = fovea_kv_get_logits(h, imm_logits.data(), vocab, &got_imm);
    clear_all_faults();

    double imm_diff = -1.0;
    size_t imm_nf = 0u;
    const bool imm_ok = (rc_gl == FOVEA_KV_OK && got_imm == vocab &&
                         compare_logits_exact(base_logits, imm_logits, imm_diff, imm_nf));

    fovea_kv_page_meta_t ma2{}, mb2{}, mchk{};
    const fovea_kv_status_t rca = fovea_kv_pool_get_page_meta(h, "a", &ma2);
    const fovea_kv_status_t rcb = fovea_kv_pool_get_page_meta(h, "b", &mb2);
    const fovea_kv_status_t rcnew = fovea_kv_pool_get_page_meta(h, "new", &mchk);
    fovea_kv_stats_t st{};
    const fovea_kv_status_t rcst = fovea_kv_pool_stats(h, &st);
    sr.slots_used = st.slots_used;
    sr.evictions_total = st.evictions_total;
    sr.band1_mounted_tokens = st.band1_mounted_tokens;

    uint32_t app_n = 0u, kva_app = 0u;
    std::vector<float> app_logits(vocab, 0.0f);
    size_t got_app = 0u;
    double app_diff = -1.0;
    size_t app_nf = 0u;
    bool app_ok = false;
    if (fovea_kv_stream_append(h, " ok", &app_n, &kva_app) == FOVEA_KV_OK && app_n > 0u &&
        fovea_kv_get_logits(h, app_logits.data(), vocab, &got_app) == FOVEA_KV_OK && got_app == vocab) {
        app_ok = compare_logits_exact(ctrl_append_logits, app_logits, app_diff, app_nf);
    }

    sr.max_abs_logit_diff = (imm_ok && app_ok) ? std::fmax(imm_diff, app_diff) : -1.0;
    sr.nonfinite = imm_nf + app_nf;

    const bool counters_ok =
        (sr.admission_entered >= 1u) &&
        (sr.victims_demoted >= 2u) &&
        (sr.rollback_entered >= 1u) &&
        (sr.rollback_heap_allocs == 0u);

    const bool state_ok =
        (rc == FOVEA_KV_ERR_OOM) &&
        counters_ok &&
        (rca == FOVEA_KV_OK && ma2.mode == FOVEA_KV_PAGE_SHARP && ma2.pos_min == 0 && ma2.pos_max == 0 &&
         std::strcmp(ma2.content_sha256, ma.content_sha256) == 0) &&
        (rcb == FOVEA_KV_OK && mb2.mode == FOVEA_KV_PAGE_SHARP && mb2.pos_min == 1 && mb2.pos_max == 1 &&
         std::strcmp(mb2.content_sha256, mb.content_sha256) == 0) &&
        (rcnew == FOVEA_KV_ERR_NOT_FOUND) &&
        (rcst == FOVEA_KV_OK && st.slots_used == 2u && st.evictions_total == 0u &&
         st.band1_mounted_tokens == 2u && st.kv_active == 3u && st.logical_pos == 3u);

    sr.pass = state_ok && imm_ok && app_ok;
    sr.detail = sr.pass ? "ok" : "sustained-OOM multi-victim admission rollback or counters failed";
    fovea_kv_close(h);
    return sr;
}

static ScenarioResult run_refresh_last_logits_failure(const std::string &model_path,
                                                      const std::vector<float> &ctrl_append_logits) {
    ScenarioResult sr;
    sr.name = "S7_refresh_last_logits_failure_recovery";
    sr.expected_rc = static_cast<int>(FOVEA_KV_ERR_INTERNAL);
    clear_all_faults();
    reset_telemetry();

    uint32_t vocab = 0u;
    std::string oerr;
    fovea_kv_t *h = open_pool_handle(model_path, 4u, 4u, vocab, oerr);
    if (!h) {
        sr.detail = oerr;
        return sr;
    }

    const std::string ckvp_path = "/tmp/fovea_s7_refresh_" + std::to_string(static_cast<long>(::getpid())) + ".ckvp";
    fovea_kv_page_meta_t ma{}, mb{}, mc{};
    if (fovea_kv_pool_encode_page(h, "a", "cat", &ma) != FOVEA_KV_OK || ma.n_tokens != 1u ||
        fovea_kv_pool_set_state(h, "a", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_pool_encode_page(h, "b", "dog", &mb) != FOVEA_KV_OK || mb.n_tokens != 1u ||
        fovea_kv_pool_set_state(h, "b", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_pool_save_ckvp(h, "b", ckvp_path.c_str()) != FOVEA_KV_OK) {
        ::unlink(ckvp_path.c_str());
        sr.detail = "setup failed";
        fovea_kv_close(h);
        return sr;
    }

    uint32_t kva_base = 0u;
    std::vector<float> base_logits(vocab, 0.0f);
    size_t got_n = 0u;
    if (fovea_kv_stream_begin(h, "yes", &kva_base) != FOVEA_KV_OK || kva_base != 3u ||
        fovea_kv_get_logits(h, base_logits.data(), vocab, &got_n) != FOVEA_KV_OK || got_n != vocab) {
        ::unlink(ckvp_path.c_str());
        sr.detail = "active stream baseline failed";
        fovea_kv_close(h);
        return sr;
    }

    setenv("FOVEA_KV_FAULT_REFRESH_FAIL", "1", 1);
    const fovea_kv_status_t rc_enc = fovea_kv_pool_encode_page(h, "c_enc", "bird", &mc);
    clear_all_faults();

    std::vector<float> post_enc_logits(vocab, 0.0f);
    size_t got_enc = 0u;
    double d_enc = -1.0;
    size_t nf_enc = 0u;
    const bool enc_logits_ok = (fovea_kv_get_logits(h, post_enc_logits.data(), vocab, &got_enc) == FOVEA_KV_OK &&
                                got_enc == vocab &&
                                compare_logits_exact(base_logits, post_enc_logits, d_enc, nf_enc));

    setenv("FOVEA_KV_FAULT_REFRESH_FAIL", "1", 1);
    const fovea_kv_status_t rc_ld = fovea_kv_pool_load_ckvp(h, "c_ckvp", ckvp_path.c_str(), &mc);
    clear_all_faults();
    ::unlink(ckvp_path.c_str());
    sr.expected_rc = enable_taps ? FOVEA_KV_ERR_INTERNAL : FOVEA_KV_OK;
    sr.fault_rc = static_cast<int>(rc_ld);

    std::vector<float> post_ld_logits(vocab, 0.0f);
    size_t got_ld = 0u;
    double d_ld = -1.0;
    size_t nf_ld = 0u;
    const bool ld_logits_ok = (fovea_kv_get_logits(h, post_ld_logits.data(), vocab, &got_ld) == FOVEA_KV_OK &&
                               got_ld == vocab &&
                               compare_logits_exact(base_logits, post_ld_logits, d_ld, nf_ld));

    fovea_kv_page_meta_t mchk1{}, mchk2{};
    const fovea_kv_status_t rcc1 = fovea_kv_pool_get_page_meta(h, "c_enc", &mchk1);
    const fovea_kv_status_t rcc2 = fovea_kv_pool_get_page_meta(h, "c_ckvp", &mchk2);
    fovea_kv_stats_t st{};
    const fovea_kv_status_t rcst = fovea_kv_pool_stats(h, &st);
    sr.slots_used = st.slots_used;
    sr.evictions_total = st.evictions_total;
    sr.band1_mounted_tokens = st.band1_mounted_tokens;

    uint32_t app_n = 0u, kva_app = 0u;
    std::vector<float> app_logits(vocab, 0.0f);
    size_t got_app = 0u;
    double d_app = -1.0;
    size_t nf_app = 0u;
    bool app_ok = false;
    if (fovea_kv_stream_append(h, " ok", &app_n, &kva_app) == FOVEA_KV_OK && app_n > 0u &&
        fovea_kv_get_logits(h, app_logits.data(), vocab, &got_app) == FOVEA_KV_OK && got_app == vocab) {
        app_ok = compare_logits_exact(ctrl_append_logits, app_logits, d_app, nf_app);
    }

    sr.max_abs_logit_diff = (enc_logits_ok && ld_logits_ok && app_ok)
                                ? std::fmax(d_enc, std::fmax(d_ld, d_app))
                                : -1.0;
    sr.nonfinite = nf_enc + nf_ld + nf_app;

    const bool state_ok =
        (rc_enc == FOVEA_KV_ERR_INTERNAL) &&
        (rc_ld == sr.expected_rc) &&
        (rcc1 == FOVEA_KV_ERR_NOT_FOUND) &&
        (rcc2 == (enable_taps ? FOVEA_KV_ERR_NOT_FOUND : FOVEA_KV_OK)) &&
        (rcst == FOVEA_KV_OK && st.slots_used == (enable_taps ? 2u : 3u) && st.evictions_total == 0u &&
         st.band1_mounted_tokens == 2u && st.kv_active == 3u && st.logical_pos == 3u);

    sr.pass = state_ok && enc_logits_ok && ld_logits_ok && app_ok;
    sr.detail = sr.pass ? "ok" : "refresh_seq0_last_logits failure recovery invariant failed";
    fovea_kv_close(h);
    return sr;
}

/* S8: Atomic full-operation ring eviction recovery + early planning rejection preserving HUD bookkeeping */
static ScenarioResult run_ring_evict_and_hud_planning_scenario(const std::string &model_path,
                                                               const std::vector<float> &ctrl_ring_append_logits) {
    ScenarioResult sr;
    sr.name = "S8_ring_evict_and_hud_planning_atomic";
    sr.expected_rc = static_cast<int>(FOVEA_KV_ERR_INTERNAL);
    clear_all_faults();
    reset_telemetry();

    uint32_t vocab = 0u;
    std::string oerr;
    fovea_kv_t *h = open_pool_handle(model_path, 4u, 4u, vocab, oerr);
    if (!h) {
        sr.detail = oerr;
        return sr;
    }

    fovea_kv_page_meta_t ma{}, mb{};
    uint32_t kva_base = 0u;
    std::vector<float> base_logits(vocab, 0.0f);
    size_t got_n = 0u;
    if (fovea_kv_pool_encode_page(h, "a", "cat", &ma) != FOVEA_KV_OK ||
        fovea_kv_pool_set_state(h, "a", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_pool_encode_page(h, "b", "dog", &mb) != FOVEA_KV_OK ||
        fovea_kv_pool_set_state(h, "b", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_stream_begin(h, "one two three four five six", &kva_base) != FOVEA_KV_OK ||
        fovea_kv_get_logits(h, base_logits.data(), vocab, &got_n) != FOVEA_KV_OK || got_n != vocab) {
        sr.detail = "ring eviction setup failed";
        fovea_kv_close(h);
        return sr;
    }

    fovea_kv_stats_t st_before{};
    if (fovea_kv_pool_stats(h, &st_before) != FOVEA_KV_OK || st_before.band2_tokens < 4u) {
        sr.detail = "ring stats before failed";
        fovea_kv_close(h);
        return sr;
    }

    /* Part A: Inject failure inside refresh_seq0_last_logits during stream_evict_ring(2) */
    reset_telemetry();
    setenv("FOVEA_KV_FAULT_REFRESH_FAIL", "1", 1);
    uint32_t dropped = 99u, kva_out = 0u;
    const fovea_kv_status_t rc_ring = fovea_kv_stream_evict_ring(h, 2u, &dropped, &kva_out);
    clear_all_faults();
    sr.fault_rc = static_cast<int>(rc_ring);
    sr.rollback_entered = g_fovea_fault_telemetry.rollback_entered;
    sr.rollback_heap_allocs = g_fovea_fault_telemetry.rollback_heap_allocs;
    sr.serialized_backup_used = g_fovea_fault_telemetry.serialized_backup_used;

    fovea_kv_stats_t st_after{};
    const bool ring_stats_ok =
        (rc_ring == FOVEA_KV_ERR_INTERNAL) &&
        (fovea_kv_pool_stats(h, &st_after) == FOVEA_KV_OK) &&
        (st_after.band2_tokens == st_before.band2_tokens) &&
        (st_after.kv_active == st_before.kv_active) &&
        (st_after.logical_pos == st_before.logical_pos) &&
        (st_after.slots_used == 2u && st_after.evictions_total == 0u && st_after.band1_mounted_tokens == 2u);
    sr.slots_used = st_after.slots_used;
    sr.evictions_total = st_after.evictions_total;
    sr.band1_mounted_tokens = st_after.band1_mounted_tokens;

    std::vector<float> imm_logits(vocab, 0.0f);
    size_t got_imm = 0u;
    double d_imm = -1.0;
    size_t nf_imm = 0u;
    const bool imm_ok = (fovea_kv_get_logits(h, imm_logits.data(), vocab, &got_imm) == FOVEA_KV_OK &&
                         got_imm == vocab &&
                         compare_logits_exact(base_logits, imm_logits, d_imm, nf_imm));

    /* Live continuation after failed ring eviction MUST match unfaulted control bit-for-bit! */
    uint32_t app_n = 0u, kva_app = 0u;
    std::vector<float> app_logits(vocab, 0.0f);
    size_t got_app = 0u;
    double d_app = -1.0;
    size_t nf_app = 0u;
    bool app_ok = false;
    if (fovea_kv_stream_append(h, " ok", &app_n, &kva_app) == FOVEA_KV_OK && app_n > 0u &&
        fovea_kv_get_logits(h, app_logits.data(), vocab, &got_app) == FOVEA_KV_OK && got_app == vocab) {
        app_ok = compare_logits_exact(ctrl_ring_append_logits, app_logits, d_app, nf_app);
    }

    /* Part B: Early planning rejection in fovea_kv_set_hud MUST preserve prior HUD cells & gaze! */
    bool hud_preserve_ok = false;
    uint32_t n_sink = 0u, n_hud = 0u;
    const char *hud_txt = "HUD:\nitem_a: alpha\nitem_b: beta\n";
    fovea_kv_span_t spans[2]{};
    spans[0].label = "item_a"; spans[0].start = 5u; spans[0].end = 19u; spans[0].is_token_span = false;
    spans[1].label = "item_b"; spans[1].start = 19u; spans[1].end = 32u; spans[1].is_token_span = false;
    if (fovea_kv_set_sinks_text(h, "Sink anchor.\n", &n_sink) == FOVEA_KV_OK && n_sink > 0u &&
        fovea_kv_set_hud(h, hud_txt, spans, 2u, &n_hud) == FOVEA_KV_OK && n_hud > 0u &&
        fovea_kv_stream_begin(h, "yes", nullptr) == FOVEA_KV_OK) {
        /* Build an oversized HUD (> 512 n_ctx) that triggers early planning rejection BEFORE seq0_mutated! */
        std::string huge_hud;
        huge_hud.reserve(4096u);
        for (int i = 0; i < 600; ++i) huge_hud += "word ";
        const fovea_kv_status_t rc_hud_rej = fovea_kv_set_hud(h, huge_hud.c_str(), nullptr, 0u, nullptr);

        fovea_kv_gen_cfg_t gc{};
        fovea_kv_gen_cfg_default(&gc);
        gc.force_text = "yes";
        gc.max_tokens = 1u;
        gc.capture_gaze = true;
        gc.capture_wsig = false;
        gc.capture_eplh = false;
        fovea_kv_gen_result_t gr{};
        const fovea_kv_status_t rc_gen = fovea_kv_stream_generate(h, &gc, &gr);
        hud_preserve_ok =
            (rc_hud_rej == FOVEA_KV_ERR_CTX_FULL) &&
            (rc_gen == FOVEA_KV_OK) &&
            (enable_taps ? (gr.n_hud_gaze == 2u) &&
            (gr.hud_gaze[0].raw_mass > 0.0 && gr.hud_gaze[1].raw_mass > 0.0) : gr.n_hud_gaze == 0);
        fovea_kv_gen_result_free(&gr);
    }

    sr.max_abs_logit_diff = (imm_ok && app_ok) ? std::fmax(d_imm, d_app) : (d_app >= 0.0 ? d_app : d_imm);
    sr.nonfinite = nf_imm + nf_app;
    sr.pass = ring_stats_ok && imm_ok && app_ok && hud_preserve_ok && (sr.rollback_entered >= 1u);
    if (sr.pass) {
        sr.detail = "ok";
    } else {
        std::ostringstream doss;
        doss << "ring_stats_ok=" << ring_stats_ok
             << " imm_ok=" << imm_ok << "(d=" << d_imm << ")"
             << " app_ok=" << app_ok << "(d=" << d_app << ")"
             << " hud_ok=" << hud_preserve_ok
             << " rb=" << sr.rollback_entered;
        sr.detail = doss.str();
    }
    fovea_kv_close(h);
    return sr;
}

/* S9: Fail-closed serialized seq-0 backup rejection (before mutation) + checked serialized restore */
static ScenarioResult run_serialized_backup_and_restore_scenario(const std::string &model_path,
                                                                 const std::vector<float> &ctrl_append_logits) {
    ScenarioResult sr;
    sr.name = "S9_serialized_backup_fail_closed_and_restore";
    sr.expected_rc = static_cast<int>(FOVEA_KV_ERR_INTERNAL);
    clear_all_faults();
    reset_telemetry();

    uint32_t vocab = 0u;
    std::string oerr;
    fovea_kv_t *h = open_pool_handle(model_path, 2u, 2u, vocab, oerr);
    if (!h) {
        sr.detail = oerr;
        return sr;
    }

    fovea_kv_page_meta_t ma{}, mb{}, mnew{};
    uint32_t kva_base = 0u;
    std::vector<float> base_logits(vocab, 0.0f);
    size_t got_n = 0u;
    if (fovea_kv_pool_encode_page(h, "a", "cat", &ma) != FOVEA_KV_OK ||
        fovea_kv_pool_set_state(h, "a", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_pool_encode_page(h, "b", "dog", &mb) != FOVEA_KV_OK ||
        fovea_kv_pool_set_state(h, "b", FOVEA_KV_PAGE_SHARP, 0) != FOVEA_KV_OK ||
        fovea_kv_stream_begin(h, "yes", &kva_base) != FOVEA_KV_OK || kva_base != 3u ||
        fovea_kv_get_logits(h, base_logits.data(), vocab, &got_n) != FOVEA_KV_OK || got_n != vocab) {
        sr.detail = "serialized backup setup failed";
        fovea_kv_close(h);
        return sr;
    }

    /* Part A: Incomplete serialized backup MUST reject BEFORE demoting any victim or mutating seq 0! */
    reset_telemetry();
    setenv("FOVEA_KV_FAULT_FORCE_SERIALIZED_BACKUP", "1", 1);
    setenv("FOVEA_KV_FAULT_INCOMPLETE_BACKUP", "1", 1);
    const fovea_kv_status_t rc_inc = fovea_kv_pool_encode_page(h, "new", "cat dog", &mnew);
    clear_all_faults();
    const uint64_t inc_adm = g_fovea_fault_telemetry.admission_entered;
    const uint64_t inc_dem = g_fovea_fault_telemetry.victims_demoted;
    const uint64_t inc_rej = g_fovea_fault_telemetry.serialized_backup_rejected;

    std::vector<float> post_inc_logits(vocab, 0.0f);
    size_t got_inc = 0u;
    double d_inc = -1.0;
    size_t nf_inc = 0u;
    const bool inc_ok =
        (rc_inc == FOVEA_KV_ERR_INTERNAL) &&
        (inc_adm == 1u && inc_dem == 0u && inc_rej >= 1u) &&
        (fovea_kv_get_logits(h, post_inc_logits.data(), vocab, &got_inc) == FOVEA_KV_OK &&
         got_inc == vocab && compare_logits_exact(base_logits, post_inc_logits, d_inc, nf_inc));

    /* Part B: Complete serialized backup + late remount failure -> checked restore + 1-token append + gaze! */
    reset_telemetry();
    setenv("FOVEA_KV_FAULT_FORCE_SERIALIZED_BACKUP", "1", 1);
    setenv("FOVEA_KV_FAULT_REMOUNT_AFTER_SEQ0", "1", 1);
    const fovea_kv_status_t rc_ser = fovea_kv_pool_encode_page(h, "new", "cat dog", &mnew);
    clear_all_faults();
    sr.fault_rc = static_cast<int>(rc_ser);
    sr.admission_entered = inc_adm + g_fovea_fault_telemetry.admission_entered;
    sr.victims_demoted = g_fovea_fault_telemetry.victims_demoted;
    sr.rollback_entered = g_fovea_fault_telemetry.rollback_entered;
    sr.rollback_heap_allocs = g_fovea_fault_telemetry.rollback_heap_allocs;
    sr.serialized_backup_used = g_fovea_fault_telemetry.serialized_backup_used;
    sr.serialized_backup_rejected = inc_rej;

    std::vector<float> post_ser_logits(vocab, 0.0f);
    size_t got_ser = 0u;
    double d_ser = -1.0;
    size_t nf_ser = 0u;
    const bool ser_imm_ok =
        (rc_ser == FOVEA_KV_ERR_INTERNAL) &&
        (sr.serialized_backup_used >= 1u && sr.victims_demoted == 2u && sr.rollback_entered >= 1u) &&
        (fovea_kv_get_logits(h, post_ser_logits.data(), vocab, &got_ser) == FOVEA_KV_OK &&
         got_ser == vocab && compare_logits_exact(base_logits, post_ser_logits, d_ser, nf_ser));

    fovea_kv_stats_t st{};
    const bool st_ok = (fovea_kv_pool_stats(h, &st) == FOVEA_KV_OK &&
                        st.slots_used == 2u && st.evictions_total == 0u &&
                        st.band1_mounted_tokens == 2u && st.kv_active == 3u && st.logical_pos == 3u);
    sr.slots_used = st.slots_used;
    sr.evictions_total = st.evictions_total;
    sr.band1_mounted_tokens = st.band1_mounted_tokens;

    /* 1-token continuation after serialized restore MUST match unfaulted control bit-for-bit! */
    uint32_t app_n = 0u, kva_app = 0u;
    std::vector<float> app_logits(vocab, 0.0f);
    size_t got_app = 0u;
    double d_app = -1.0;
    size_t nf_app = 0u;
    bool app_ok = false;
    if (fovea_kv_stream_append(h, " ok", &app_n, &kva_app) == FOVEA_KV_OK && app_n > 0u &&
        fovea_kv_get_logits(h, app_logits.data(), vocab, &got_app) == FOVEA_KV_OK && got_app == vocab) {
        app_ok = compare_logits_exact(ctrl_append_logits, app_logits, d_app, nf_app);
    }

    /* Confirm Band-1 page gaze cell mapping survived serialized restore intact */
    fovea_kv_gen_cfg_t gc{};
    fovea_kv_gen_cfg_default(&gc);
    gc.force_text = "yes";
    gc.max_tokens = 1u;
    gc.capture_gaze = true;
    gc.capture_wsig = false;
    gc.capture_eplh = false;
    fovea_kv_gen_result_t gr{};
    bool gaze_ok = false;
    if (fovea_kv_stream_generate(h, &gc, &gr) == FOVEA_KV_OK) {
        gaze_ok = enable_taps ? (gr.n_page_gaze == 2u && gr.page_gaze[0].raw_mass > 0.0 && gr.page_gaze[1].raw_mass > 0.0) : gr.n_page_gaze == 0;
        fovea_kv_gen_result_free(&gr);
    }

    sr.max_abs_logit_diff = (inc_ok && ser_imm_ok && app_ok) ? std::fmax(d_inc, std::fmax(d_ser, d_app)) : -1.0;
    sr.nonfinite = nf_inc + nf_ser + nf_app;
    sr.pass = inc_ok && ser_imm_ok && st_ok && app_ok && gaze_ok;
    sr.detail = sr.pass ? "ok" : "serialized backup fail-closed or checked restore invariant failed";
    fovea_kv_close(h);
    return sr;
}

/* S10: Partial stream_append physical capacity pre-check (production path) AND mid-chunk rollback */
static ScenarioResult run_append_capacity_and_midchunk_scenario(const std::string &model_path) {
    ScenarioResult sr;
    sr.name = "S10_append_capacity_and_midchunk_atomic";
    sr.expected_rc = static_cast<int>(FOVEA_KV_ERR_CTX_FULL);
    clear_all_faults();
    reset_telemetry();

    auto open_cap_handle = [&](fovea_kv_t **out_h, uint32_t &out_vocab) -> bool {
        fovea_kv_config_t cfg;
        fovea_kv_config_default(&cfg);
        cfg.model_path = model_path.c_str();
        cfg.n_ctx = 512u;
        cfg.n_ubatch = 32u;
        cfg.band1_pool_cap = 256u;
        cfg.band1_max_slots = 4u;
        cfg.band2_ring_cap = 512u;
        cfg.ngl = 0;
        cfg.threads = 4;
        cfg.auto_evict_lru = false;
        cfg.enable_taps = enable_taps;
        char ebuf[512] = {0};
        if (fovea_kv_open(&cfg, out_h, ebuf, sizeof(ebuf)) != FOVEA_KV_OK || !(*out_h)) return false;
        fovea_kv_model_info_t mi{};
        if (fovea_kv_model_info(*out_h, &mi) != FOVEA_KV_OK || mi.open_nvidia_fds != 0 || mi.vocab_size == 0u) {
            fovea_kv_close(*out_h);
            *out_h = nullptr;
            return false;
        }
        out_vocab = mi.vocab_size;
        return true;
    };

    fovea_kv_t *ctrl = nullptr;
    fovea_kv_t *h_a = nullptr;
    fovea_kv_t *h_b = nullptr;
    uint32_t vocab = 0u, v2 = 0u, v3 = 0u;
    if (!open_cap_handle(&ctrl, vocab) || !open_cap_handle(&h_a, v2) || !open_cap_handle(&h_b, v3) ||
        v2 != vocab || v3 != vocab) {
        if (ctrl) fovea_kv_close(ctrl);
        if (h_a) fovea_kv_close(h_a);
        if (h_b) fovea_kv_close(h_b);
        sr.detail = "open_cap_handle failed";
        return sr;
    }

    const std::string page180 = make_exact_tokens_text(ctrl, 180u, "cat");
    const std::string prompt10 = make_exact_tokens_text(ctrl, 10u, "dog");
    const std::string append360 = make_exact_tokens_text(ctrl, 360u, "yes");
    const std::string append64 = make_exact_tokens_text(ctrl, 64u, "yes");

    /* Unfaulted control: 180-tok inactive page + 10-tok prompt + 1-tok append */
    fovea_kv_page_meta_t mctrl{};
    uint32_t kva_c0 = 0u, app_c = 0u, kva_c1 = 0u;
    std::vector<float> ctrl_base(vocab, 0.0f), ctrl_next(vocab, 0.0f);
    size_t got = 0u;
    const bool ctrl_ok =
        fovea_kv_pool_encode_page(ctrl, "p180", page180.c_str(), &mctrl) == FOVEA_KV_OK && mctrl.n_tokens == 180u &&
        fovea_kv_stream_begin(ctrl, prompt10.c_str(), &kva_c0) == FOVEA_KV_OK && kva_c0 == 10u &&
        fovea_kv_get_logits(ctrl, ctrl_base.data(), vocab, &got) == FOVEA_KV_OK && got == vocab &&
        fovea_kv_stream_append(ctrl, " ok", &app_c, &kva_c1) == FOVEA_KV_OK && app_c == 1u && kva_c1 == 11u &&
        fovea_kv_get_logits(ctrl, ctrl_next.data(), vocab, &got) == FOVEA_KV_OK && got == vocab;
    fovea_kv_close(ctrl);

    /* Part A (Production path, zero fault env vars): 180-tok inactive page + 10-tok prompt + 360-tok append */
    fovea_kv_page_meta_t ma{};
    uint32_t kva_a0 = 0u, app_a_fail = 99u, kva_a_fail = 99u, app_a1 = 0u, kva_a1 = 0u;
    std::vector<float> a_imm(vocab, 0.0f), a_next(vocab, 0.0f);
    double d_a_imm = -1.0, d_a_next = -1.0;
    size_t nf_a_imm = 0u, nf_a_next = 0u;
    bool part_a_ok = false;
    if (ctrl_ok &&
        fovea_kv_pool_encode_page(h_a, "p180", page180.c_str(), &ma) == FOVEA_KV_OK && ma.n_tokens == 180u &&
        fovea_kv_stream_begin(h_a, prompt10.c_str(), &kva_a0) == FOVEA_KV_OK && kva_a0 == 10u) {
        const fovea_kv_status_t rc_over = fovea_kv_stream_append(h_a, append360.c_str(), &app_a_fail, &kva_a_fail);
        sr.fault_rc = static_cast<int>(rc_over);
        fovea_kv_stats_t st_a{};
        const bool st_a_ok = (fovea_kv_pool_stats(h_a, &st_a) == FOVEA_KV_OK &&
                              st_a.slots_used == 1u && st_a.evictions_total == 0u &&
                              st_a.band1_mounted_tokens == 0u &&
                              st_a.band2_tokens == 10u && st_a.kv_active == 10u && st_a.logical_pos == 10u);
        sr.slots_used = st_a.slots_used;
        sr.evictions_total = st_a.evictions_total;
        sr.band1_mounted_tokens = st_a.band1_mounted_tokens;
        const bool imm_ok = (fovea_kv_get_logits(h_a, a_imm.data(), vocab, &got) == FOVEA_KV_OK &&
                             got == vocab && compare_logits_exact(ctrl_base, a_imm, d_a_imm, nf_a_imm));
        const bool cont_ok = (fovea_kv_stream_append(h_a, " ok", &app_a1, &kva_a1) == FOVEA_KV_OK &&
                              app_a1 == 1u && kva_a1 == 11u &&
                              fovea_kv_get_logits(h_a, a_next.data(), vocab, &got) == FOVEA_KV_OK &&
                              got == vocab && compare_logits_exact(ctrl_next, a_next, d_a_next, nf_a_next));
        part_a_ok = (rc_over == FOVEA_KV_ERR_CTX_FULL) && st_a_ok && imm_ok && cont_ok;
    }
    fovea_kv_close(h_a);

    /* Part B (Mid-chunk rollback path): 180-tok inactive page + 10-tok prompt + 64-tok append failing after chunk 0 */
    fovea_kv_page_meta_t mb{};
    uint32_t kva_b0 = 0u, app_b_fail = 99u, kva_b_fail = 99u, app_b1 = 0u, kva_b1 = 0u;
    std::vector<float> b_imm(vocab, 0.0f), b_next(vocab, 0.0f);
    double d_b_imm = -1.0, d_b_next = -1.0;
    size_t nf_b_imm = 0u, nf_b_next = 0u;
    bool part_b_ok = false;
    if (ctrl_ok &&
        fovea_kv_pool_encode_page(h_b, "p180", page180.c_str(), &mb) == FOVEA_KV_OK && mb.n_tokens == 180u &&
        fovea_kv_stream_begin(h_b, prompt10.c_str(), &kva_b0) == FOVEA_KV_OK && kva_b0 == 10u) {
        setenv("FOVEA_KV_FAULT_APPEND_MID_CHUNK", "1", 1);
        const fovea_kv_status_t rc_mid = fovea_kv_stream_append(h_b, append64.c_str(), &app_b_fail, &kva_b_fail);
        clear_all_faults();
        fovea_kv_stats_t st_b{};
        const bool st_b_ok = (fovea_kv_pool_stats(h_b, &st_b) == FOVEA_KV_OK &&
                              st_b.band2_tokens == 10u && st_b.kv_active == 10u && st_b.logical_pos == 10u);
        const bool imm_ok = (fovea_kv_get_logits(h_b, b_imm.data(), vocab, &got) == FOVEA_KV_OK &&
                             got == vocab && compare_logits_exact(ctrl_base, b_imm, d_b_imm, nf_b_imm));
        const bool cont_ok = (fovea_kv_stream_append(h_b, " ok", &app_b1, &kva_b1) == FOVEA_KV_OK &&
                              app_b1 == 1u && kva_b1 == 11u &&
                              fovea_kv_get_logits(h_b, b_next.data(), vocab, &got) == FOVEA_KV_OK &&
                              got == vocab && compare_logits_exact(ctrl_next, b_next, d_b_next, nf_b_next));
        part_b_ok = (rc_mid == FOVEA_KV_ERR_INTERNAL) && st_b_ok && imm_ok && cont_ok;
    }
    fovea_kv_close(h_b);

    sr.max_abs_logit_diff = (part_a_ok && part_b_ok)
                                ? std::fmax(std::fmax(d_a_imm, d_a_next), std::fmax(d_b_imm, d_b_next))
                                : -1.0;
    sr.nonfinite = nf_a_imm + nf_a_next + nf_b_imm + nf_b_next;
    sr.pass = ctrl_ok && part_a_ok && part_b_ok;
    sr.detail = sr.pass ? "ok" : "append physical capacity pre-check or mid-chunk KV rollback failed";
    return sr;
}

/* S11: stream_begin peak-cell shadow->serialized fallback (production path) AND fail-closed short restore */
static ScenarioResult run_begin_peak_and_restore_fail_closed_scenario(const std::string &model_path) {
    ScenarioResult sr;
    sr.name = "S11_begin_peak_cells_and_restore_fail_closed";
    sr.expected_rc = static_cast<int>(FOVEA_KV_ERR_NOT_INITIALIZED);
    clear_all_faults();
    reset_telemetry();

    auto open_512 = [&](fovea_kv_t **out_h, uint32_t &out_vocab) -> bool {
        fovea_kv_config_t cfg;
        fovea_kv_config_default(&cfg);
        cfg.model_path = model_path.c_str();
        cfg.n_ctx = 512u;
        cfg.n_ubatch = 32u;
        cfg.band1_pool_cap = 256u;
        cfg.band1_max_slots = 4u;
        cfg.band2_ring_cap = 512u;
        cfg.ngl = 0;
        cfg.threads = 4;
        cfg.auto_evict_lru = false;
        cfg.enable_taps = enable_taps;
        char ebuf[512] = {0};
        if (fovea_kv_open(&cfg, out_h, ebuf, sizeof(ebuf)) != FOVEA_KV_OK || !(*out_h)) return false;
        fovea_kv_model_info_t mi{};
        if (fovea_kv_model_info(*out_h, &mi) != FOVEA_KV_OK || mi.open_nvidia_fds != 0 || mi.vocab_size == 0u) {
            fovea_kv_close(*out_h);
            *out_h = nullptr;
            return false;
        }
        out_vocab = mi.vocab_size;
        return true;
    };

    fovea_kv_t *h_peak = nullptr;
    fovea_kv_t *h_ctrl = nullptr;
    uint32_t vocab = 0u, v2 = 0u;
    if (!open_512(&h_peak, vocab) || !open_512(&h_ctrl, v2) || v2 != vocab) {
        if (h_peak) fovea_kv_close(h_peak);
        if (h_ctrl) fovea_kv_close(h_ctrl);
        sr.detail = "open_512 failed";
        return sr;
    }

    const std::string prompt100 = make_exact_tokens_text(h_peak, 100u, "cat");
    const std::string prompt470 = make_exact_tokens_text(h_peak, 470u, "dog");

    /* Part A (Production path, zero fault env vars): 100-tok prompt replaced by 470-tok prompt in n_ctx=512 */
    uint32_t kva100 = 0u, kva470 = 0u, kva_ctrl = 0u;
    std::vector<float> peak_logits(vocab, 0.0f), ctrl_logits(vocab, 0.0f);
    size_t got = 0u;
    double d_peak = -1.0;
    size_t nf_peak = 0u;
    reset_telemetry();
    const bool part_a_ok =
        fovea_kv_stream_begin(h_peak, prompt100.c_str(), &kva100) == FOVEA_KV_OK && kva100 == 100u &&
        fovea_kv_stream_begin(h_peak, prompt470.c_str(), &kva470) == FOVEA_KV_OK && kva470 == 470u &&
        fovea_kv_get_logits(h_peak, peak_logits.data(), vocab, &got) == FOVEA_KV_OK && got == vocab &&
        fovea_kv_stream_reset(h_ctrl) == FOVEA_KV_OK &&
        fovea_kv_stream_begin(h_ctrl, prompt470.c_str(), &kva_ctrl) == FOVEA_KV_OK && kva_ctrl == 470u &&
        fovea_kv_get_logits(h_ctrl, ctrl_logits.data(), vocab, &got) == FOVEA_KV_OK && got == vocab &&
        compare_logits_exact(ctrl_logits, peak_logits, d_peak, nf_peak);
    const uint64_t peak_ser_used = g_fovea_fault_telemetry.serialized_backup_used;
    fovea_kv_close(h_peak);
    fovea_kv_close(h_ctrl);

    /* Part B (Fail-closed short serialized restore): zero-byte restore during ring eviction MUST
     * clear stream_active & band2_tokens and reject subsequent stream_append with NOT_INITIALIZED! */
    fovea_kv_t *h_loss = nullptr;
    uint32_t v3 = 0u;
    bool part_b_ok = false;
    if (open_512(&h_loss, v3) && v3 == vocab) {
        uint32_t kva_l = 0u, dropped = 99u, kva_out = 99u;
        if (fovea_kv_stream_begin(h_loss, "one two three four", &kva_l) == FOVEA_KV_OK && kva_l == 4u) {
            reset_telemetry();
            setenv("FOVEA_KV_FAULT_REFRESH_FAIL", "1", 1);
            setenv("FOVEA_KV_FAULT_RESTORE_ZERO", "1", 1);
            const fovea_kv_status_t rc_ev = fovea_kv_stream_evict_ring(h_loss, 2u, &dropped, &kva_out);
            clear_all_faults();
            sr.rollback_entered = g_fovea_fault_telemetry.rollback_entered;
            sr.rollback_heap_allocs = g_fovea_fault_telemetry.rollback_heap_allocs;
            sr.serialized_backup_used = peak_ser_used + g_fovea_fault_telemetry.serialized_backup_used;

            fovea_kv_stats_t st_loss{};
            uint32_t app_n = 0u, kva_app = 0u;
            const fovea_kv_status_t rc_app = fovea_kv_stream_append(h_loss, " ok", &app_n, &kva_app);
            sr.fault_rc = static_cast<int>(rc_app);
            size_t got_l = 0u;
            const fovea_kv_status_t rc_gl = fovea_kv_get_logits(h_loss, nullptr, 0u, &got_l);
            const bool st_cleared = (fovea_kv_pool_stats(h_loss, &st_loss) == FOVEA_KV_OK &&
                                     st_loss.band2_tokens == 0u && st_loss.kv_active == 0u &&
                                     st_loss.logical_pos == 0u && st_loss.slots_used == 0u &&
                                     st_loss.evictions_total == 0u);
            /* Explicit re-begin must recover cleanly after context loss */
            uint32_t kva_rec = 0u;
            const bool reinit_ok = (fovea_kv_stream_begin(h_loss, "yes", &kva_rec) == FOVEA_KV_OK && kva_rec == 1u);
            part_b_ok = (rc_ev == FOVEA_KV_ERR_INTERNAL) &&
                        (rc_app == FOVEA_KV_ERR_NOT_INITIALIZED) &&
                        (rc_gl == FOVEA_KV_ERR_NOT_INITIALIZED) &&
                        st_cleared && reinit_ok && (sr.rollback_entered >= 1u);
        }
        fovea_kv_close(h_loss);
    }

    sr.slots_used = 0u;
    sr.evictions_total = 0u;
    sr.band1_mounted_tokens = 0u;
    sr.max_abs_logit_diff = part_a_ok ? d_peak : -1.0;
    sr.nonfinite = nf_peak;
    sr.pass = part_a_ok && (peak_ser_used >= 1u) && part_b_ok;
    sr.detail = sr.pass ? "ok" : "stream_begin peak-cell fallback or fail-closed restore check failed";
    return sr;
}

/* S12: v1.0.1 Empty-Pool Shadow-Seq Consecutive set_sinks_text Parity + Populated-Pool Sink Change & Rollback.
 * Verifies:
 *   Part A: Two consecutive fovea_kv_set_sinks_text() calls with an empty Band-1 pool (slots_used == 0),
 *           followed by stream_begin() + stream_generate(capture_gaze=true) -> OK, 0 conservation errors
 *           (|mass_sum - 1.0| <= 1e-4, |pad_mass| <= 1e-6), and exact 0.000000000 logit parity against a
 *           fresh context initialized directly with the second sink!
 *   Part B: Changing sinks on a populated pool (slots_used > 0, mounted SHARP page) succeeds cleanly with
 *           capture_gaze=true, and an injected remount failure during a subsequent sink change rolls back
 *           atomically with 0 rollback heap allocs and exact 0.000000000 logit preservation. */
static ScenarioResult run_empty_pool_shadow_sinks_and_populated_sinks_scenario(const std::string &model_path) {
    ScenarioResult sr{};
    sr.name = "S12_empty_pool_shadow_sinks_and_populated_sinks_parity";
    sr.expected_rc = static_cast<int>(FOVEA_KV_ERR_INTERNAL);
    clear_all_faults();
    reset_telemetry();

    auto open_ctx = [&](fovea_kv_t **out_h, uint32_t &out_vocab) -> bool {
        fovea_kv_config_t cfg;
        fovea_kv_config_default(&cfg);
        cfg.model_path = model_path.c_str();
        cfg.n_ctx = 1024u;
        cfg.band0_sink_cap = 256u;
        cfg.band1_pool_cap = 256u;
        cfg.band1_max_slots = 4u;
        cfg.band2_ring_cap = 512u;
        cfg.n_ubatch = 64u;
        cfg.ngl = 0;
        cfg.threads = 4;
        cfg.auto_evict_lru = false;
        cfg.enable_taps = enable_taps;
        char ebuf[512] = {0};
        if (fovea_kv_open(&cfg, out_h, ebuf, sizeof(ebuf)) != FOVEA_KV_OK || !(*out_h)) return false;
        fovea_kv_model_info_t mi{};
        if (fovea_kv_model_info(*out_h, &mi) != FOVEA_KV_OK || mi.open_nvidia_fds != 0 || mi.vocab_size == 0u) {
            fovea_kv_close(*out_h);
            *out_h = nullptr;
            return false;
        }
        out_vocab = mi.vocab_size;
        return true;
    };

    fovea_kv_t *h_seq = nullptr;
    fovea_kv_t *h_fresh = nullptr;
    uint32_t vocab = 0u, v2 = 0u;
    if (!open_ctx(&h_seq, vocab) || !open_ctx(&h_fresh, v2) || v2 != vocab) {
        if (h_seq) fovea_kv_close(h_seq);
        if (h_fresh) fovea_kv_close(h_fresh);
        sr.detail = "open_ctx failed";
        return sr;
    }

    const char *sink1 = "<|im_start|>system\nFirst system prompt with fourteen exact tokens.<|im_end|>\n";
    const char *sink2 = "<|im_start|>system\nSecond distinct system prompt with extra words.<|im_end|>\n";
    const char *sink3 = "<|im_start|>system\nThird updated system prompt on populated pool.<|im_end|>\n";
    const char *sink4_fail = "<|im_start|>system\nFourth sink that must roll back cleanly.<|im_end|>\n";
    const char *prompt = "Hi";

    /* Part A: Empty Band-1 pool + two consecutive set_sinks_text -> shadow_seq Band-0 relocation */
    uint32_t n1 = 0u, n2 = 0u, n2_fresh = 0u, kva_seq = 0u, kva_fresh = 0u;
    fovea_kv_stats_t st_empty{};
    fovea_kv_gen_cfg_t gcfg;
    fovea_kv_gen_cfg_default(&gcfg);
    gcfg.max_tokens = 4u;
    gcfg.temperature = 0.0f;
    gcfg.capture_gaze = true;
    gcfg.capture_wsig = true;
    gcfg.capture_eplh = false;

    fovea_kv_gen_result_t g_seq{}, g_fresh{};
    std::vector<float> lg_seq(vocab, 0.0f), lg_fresh(vocab, 0.0f);
    size_t got = 0u;
    double d_empty = -1.0;
    size_t nf_empty = 0u;

    const bool part_a_setup =
        fovea_kv_set_sinks_text(h_seq, sink1, &n1) == FOVEA_KV_OK && n1 > 0u &&
        fovea_kv_set_sinks_text(h_seq, sink2, &n2) == FOVEA_KV_OK && n2 > 0u &&
        fovea_kv_pool_stats(h_seq, &st_empty) == FOVEA_KV_OK && st_empty.slots_used == 0u &&
        fovea_kv_stream_begin(h_seq, prompt, &kva_seq) == FOVEA_KV_OK &&
        fovea_kv_get_logits(h_seq, lg_seq.data(), vocab, &got) == FOVEA_KV_OK && got == vocab &&
        fovea_kv_stream_generate(h_seq, &gcfg, &g_seq) == FOVEA_KV_OK &&
        fovea_kv_set_sinks_text(h_fresh, sink2, &n2_fresh) == FOVEA_KV_OK && n2_fresh == n2 &&
        fovea_kv_stream_begin(h_fresh, prompt, &kva_fresh) == FOVEA_KV_OK && kva_fresh == kva_seq &&
        fovea_kv_get_logits(h_fresh, lg_fresh.data(), vocab, &got) == FOVEA_KV_OK && got == vocab &&
        fovea_kv_stream_generate(h_fresh, &gcfg, &g_fresh) == FOVEA_KV_OK;

    const bool part_a_gaze_ok =
        part_a_setup &&
        std::fabs(g_seq.gaze_mass_sum - double(enable_taps)) <= 1e-4 &&
        std::fabs(g_seq.gaze_pad_mass) <= 1e-6 &&
        g_seq.n_tokens == g_fresh.n_tokens &&
        g_seq.text != nullptr && g_fresh.text != nullptr &&
        std::strcmp(g_seq.text, g_fresh.text) == 0 &&
        compare_logits_exact(lg_fresh, lg_seq, d_empty, nf_empty);

    fovea_kv_gen_result_free(&g_seq);
    fovea_kv_gen_result_free(&g_fresh);
    fovea_kv_close(h_fresh);

    /* Part B: Populated pool (slots_used > 0, mounted SHARP page) sink change + rollback preservation */
    fovea_kv_page_meta_t pm{};
    uint32_t n3 = 0u, n4 = 0u, kva_pop = 0u;
    fovea_kv_stats_t st_pop_before{}, st_pop_after{};
    std::vector<float> lg_pop_before(vocab, 0.0f), lg_pop_after(vocab, 0.0f);
    fovea_kv_gen_result_t g_pop{};
    double d_rb = -1.0;
    size_t nf_rb = 0u;
    bool part_b_ok = false;

    if (part_a_gaze_ok &&
        fovea_kv_stream_reset(h_seq) == FOVEA_KV_OK &&
        fovea_kv_pool_encode_page(h_seq, "p_s12", "[Memory Page]\nKEY=COBALT-101\n", &pm) == FOVEA_KV_OK &&
        fovea_kv_pool_set_state(h_seq, "p_s12", FOVEA_KV_PAGE_SHARP, 0) == FOVEA_KV_OK &&
        fovea_kv_set_sinks_text(h_seq, sink3, &n3) == FOVEA_KV_OK && n3 > 0u &&
        fovea_kv_stream_begin(h_seq, prompt, &kva_pop) == FOVEA_KV_OK &&
        fovea_kv_stream_generate(h_seq, &gcfg, &g_pop) == FOVEA_KV_OK &&
        std::fabs(g_pop.gaze_mass_sum - double(enable_taps)) <= 1e-4 &&
        std::fabs(g_pop.gaze_pad_mass) <= 1e-6 &&
        fovea_kv_pool_stats(h_seq, &st_pop_before) == FOVEA_KV_OK && st_pop_before.slots_used == 1u &&
        fovea_kv_get_logits(h_seq, lg_pop_before.data(), vocab, &got) == FOVEA_KV_OK && got == vocab) {

        reset_telemetry();
        setenv("FOVEA_KV_FAULT_REMOUNT_AFTER_SEQ0", "1", 1);
        const fovea_kv_status_t rc_fail = fovea_kv_set_sinks_text(h_seq, sink4_fail, &n4);
        clear_all_faults();
        sr.fault_rc = static_cast<int>(rc_fail);
        sr.rollback_entered = g_fovea_fault_telemetry.rollback_entered;
        sr.rollback_heap_allocs = g_fovea_fault_telemetry.rollback_heap_allocs;

        const bool after_ok =
            fovea_kv_pool_stats(h_seq, &st_pop_after) == FOVEA_KV_OK &&
            st_pop_after.slots_used == st_pop_before.slots_used &&
            st_pop_after.band0_tokens == st_pop_before.band0_tokens &&
            st_pop_after.band1_mounted_tokens == st_pop_before.band1_mounted_tokens &&
            st_pop_after.kv_active == st_pop_before.kv_active &&
            fovea_kv_get_logits(h_seq, lg_pop_after.data(), vocab, &got) == FOVEA_KV_OK && got == vocab &&
            compare_logits_exact(lg_pop_before, lg_pop_after, d_rb, nf_rb);

        sr.slots_used = st_pop_after.slots_used;
        sr.evictions_total = st_pop_after.evictions_total;
        sr.band1_mounted_tokens = st_pop_after.band1_mounted_tokens;
        part_b_ok = (rc_fail == FOVEA_KV_ERR_INTERNAL) && after_ok &&
                    (sr.rollback_entered >= 1u) && (sr.rollback_heap_allocs == 0u);
    }
    fovea_kv_gen_result_free(&g_pop);
    fovea_kv_close(h_seq);

    sr.max_abs_logit_diff = (part_a_gaze_ok && part_b_ok) ? std::max(d_empty, d_rb) : -1.0;
    sr.nonfinite = nf_empty + nf_rb;
    sr.pass = part_a_gaze_ok && part_b_ok;
    sr.detail = sr.pass ? "ok" : "empty-pool shadow-seq consecutive sinks or populated-pool rollback check failed";
    return sr;
}

} /* anonymous namespace */

static ScenarioResult hollow_gap(const std::string &model, bool rollback, bool serialized = false) {
    ScenarioResult result;
    result.name = rollback ? "hollow_gap_shadow_rollback" : "hollow_gap_shadow_commit";
    if (serialized) result.name = "hollow_gap_serialized_rollback";
    std::vector<float> control;
    for (int trial = 0; trial < 2; ++trial) {
        uint32_t vocab = 0;
        auto *h = open_pool_handle(model, 16, 2, vocab, result.detail);
        if (!h) return result;
        auto cleanup = std::unique_ptr<fovea_kv_t, decltype(&fovea_kv_close)>(h, fovea_kv_close);
        fovea_kv_stats_t stats{};
        if (fovea_kv_pool_encode_page(h, "page", "cat", nullptr) ||
            fovea_kv_pool_set_state(h, "page", FOVEA_KV_PAGE_BOKEH, 32) ||
            fovea_kv_stream_begin(h, "yes", nullptr) || fovea_kv_pool_stats(h, &stats) ||
            stats.band2_tokens != 1) return result;
        if (trial) {
            const char *fault = serialized ? "FOVEA_KV_FAULT_REMOUNT_AFTER_SEQ0" : "FOVEA_KV_FAULT_AFTER_SHADOW_DECODE";
            reset_telemetry();
            if (serialized) setenv("FOVEA_KV_FAULT_FORCE_SERIALIZED_BACKUP", "1", 1);
            if (rollback) setenv(fault, "1", 1);
            auto status = fovea_kv_pool_set_state(h, "page", FOVEA_KV_PAGE_BOKEH, 32);
            clear_all_faults();
            result.serialized_backup_used = g_fovea_fault_telemetry.serialized_backup_used;
            if (serialized && !result.serialized_backup_used) return result;
            result.fault_rc = status;
            result.expected_rc = rollback ? FOVEA_KV_ERR_CTX_FULL : FOVEA_KV_OK;
            if (result.fault_rc != result.expected_rc) return result;
        }
        std::vector<float> logits(vocab);
        size_t n = 0;
        if (fovea_kv_stream_append(h, " ok", nullptr, nullptr) ||
            fovea_kv_get_logits(h, logits.data(), vocab, &n) || n != vocab) return result;
        if (!trial) control.swap(logits);
        else result.pass = compare_logits_exact(control, logits, result.max_abs_logit_diff, result.nonfinite);
    }
    result.detail = result.pass ? "ok" : "continuation logits diverged";
    return result;
}

int main(int argc, char **argv) {
    std::string model_path;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--no-taps") {
            enable_taps = false;
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s --model <gguf> [--out <receipt.json>]\n", argv[0]);
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Missing required --model <gguf>\n");
        return 2;
    }

    std::vector<float> ctrl_append_logits;
    std::vector<float> ctrl_ring_append_logits;
    uint32_t ctrl_vocab = 0u;
    if (!capture_control_append_logits(model_path, "yes", " ok", ctrl_append_logits, ctrl_vocab) ||
        !capture_control_append_logits(model_path, "one two three four five six", " ok", ctrl_ring_append_logits, ctrl_vocab)) {
        std::fprintf(stderr, "Failed to capture unfaulted control append logits\n");
        return 1;
    }

    std::vector<ScenarioResult> results;
    results.push_back(run_two_victim_fault_scenario(
        model_path, "S1_two_victim_phase2_oom", "FOVEA_KV_FAULT_POOL_OOM_PHASE2", FOVEA_KV_ERR_OOM));
    results.push_back(run_two_victim_fault_scenario(
        model_path, "S2_two_victim_late_remount_fail", "FOVEA_KV_FAULT_REMOUNT_AFTER_SEQ0", FOVEA_KV_ERR_INTERNAL));
    results.push_back(run_two_victim_fault_scenario(
        model_path, "S3_two_victim_oom_after_remount", "FOVEA_KV_FAULT_POOL_OOM_AFTER_REMOUNT", FOVEA_KV_ERR_OOM));
    results.push_back(run_replace_plus_victim_active_stream(model_path));
    results.push_back(generation_rollback(model_path, false));
    results.push_back(generation_rollback(model_path, true));
    results.push_back(hollow_gap(model_path, false));
    results.push_back(hollow_gap(model_path, true));
    results.push_back(hollow_gap(model_path, true, true));
    results.push_back(run_sustained_oom_active_stream_rollback(model_path, ctrl_append_logits));
    results.push_back(run_refresh_last_logits_failure(model_path, ctrl_append_logits));
    results.push_back(run_ring_evict_and_hud_planning_scenario(model_path, ctrl_ring_append_logits));
    results.push_back(run_serialized_backup_and_restore_scenario(model_path, ctrl_append_logits));
    results.push_back(run_append_capacity_and_midchunk_scenario(model_path));
    results.push_back(run_begin_peak_and_restore_fail_closed_scenario(model_path));
    results.push_back(run_empty_pool_shadow_sinks_and_populated_sinks_scenario(model_path));

    const int nv_fds = count_open_nvidia_fds();
    int passed = 0;
    for (const auto &r : results) {
        if (r.pass) ++passed;
    }
    const bool all_pass = (passed == static_cast<int>(results.size())) && (nv_fds == 0);
#if !defined(__SANITIZE_ADDRESS__)
    const bool alloc_interposer_active = true;
#else
    const bool alloc_interposer_active = false;
#endif

    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"schema\": \"fovea_kv_rollback_fault_v1\",\n";
    oss << "  \"all_pass\": " << (all_pass ? "true" : "false") << ",\n";
    oss << "  \"alloc_interposer_active\": " << (alloc_interposer_active ? "true" : "false") << ",\n";
    oss << "  \"passed_count\": " << passed << ",\n";
    oss << "  \"total_count\": " << results.size() << ",\n";
    oss << "  \"open_nvidia_fds\": " << nv_fds << ",\n";
    oss << "  \"scenarios\": {\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto &r = results[i];
        oss << "    \"" << r.name << "\": {\n";
        oss << "      \"pass\": " << (r.pass ? "true" : "false") << ",\n";
        oss << "      \"fault_rc\": " << r.fault_rc << ",\n";
        oss << "      \"expected_rc\": " << r.expected_rc << ",\n";
        oss << "      \"slots_used\": " << r.slots_used << ",\n";
        oss << "      \"evictions_total\": " << r.evictions_total << ",\n";
        oss << "      \"band1_mounted_tokens\": " << r.band1_mounted_tokens << ",\n";
        oss << "      \"max_abs_logit_diff\": " << std::fixed << std::setprecision(9) << r.max_abs_logit_diff << ",\n";
        oss << "      \"nonfinite\": " << r.nonfinite << ",\n";
        oss << "      \"admission_entered\": " << r.admission_entered << ",\n";
        oss << "      \"victims_demoted\": " << r.victims_demoted << ",\n";
        oss << "      \"rollback_entered\": " << r.rollback_entered << ",\n";
        oss << "      \"rollback_heap_allocs\": " << r.rollback_heap_allocs << ",\n";
        oss << "      \"serialized_backup_used\": " << r.serialized_backup_used << ",\n";
        oss << "      \"serialized_backup_rejected\": " << r.serialized_backup_rejected << ",\n";
        oss << "      \"detail\": \"" << r.detail << "\"\n";
        oss << "    }" << (i + 1u < results.size() ? "," : "") << "\n";
    }
    oss << "  }\n";
    oss << "}\n";

    const std::string json_str = oss.str();
    if (!out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::out | std::ios::trunc);
        if (!ofs) {
            std::fprintf(stderr, "Failed to open output receipt: %s\n", out_path.c_str());
            return 3;
        }
        ofs << json_str;
        ofs.close();
        if (!ofs) return 3;
    }
    std::cout << json_str;
    return all_pass ? 0 : 1;
}
