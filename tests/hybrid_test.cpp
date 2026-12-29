// SPDX-License-Identifier: MIT
#include "fovea_kv.h"
#include <cstdio>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <openssl/evp.h>
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
#include "../src/calibration_internal.h"
std::vector<std::vector<uint8_t>> test_live_sequence_images(fovea_kv_t *);
#endif
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) try {
    bool gpu_state = false, enable_taps = true;
    if (argc < 2) return 2;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-taps") enable_taps = false;
        else if (std::string(argv[i]) == "--gpu-state") gpu_state = true;
        else return 2;
    }
    fovea_kv_config_t cfg{};
    fovea_kv_config_default(&cfg);
    cfg.model_path = argv[1];
    cfg.enable_taps = enable_taps;
    cfg.n_ctx = 2048;
    cfg.band1_max_slots = 2;
    cfg.n_ubatch = 16;
    cfg.ngl = gpu_state ? 99 : 0;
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
    require((gpu_state || info.open_nvidia_fds == 0) && a.is_hybrid && a.n_global_attn_layers &&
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
    namespace fs = std::filesystem;
    auto dir_template = (fs::temp_directory_path() / "hybrid-XXXXXX").string();
    if (!mkdtemp(dir_template.data())) throw std::runtime_error("mkdtemp");
    const fs::path dir(dir_template), snapshot = dir / "page", bad = dir / "bad";
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{dir};
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
    LayerSweep sweep;
    sweep.check_state = true;
    std::string digest;
    attach_sweep(h, sweep, digest);
#endif
    check(fovea_kv_set_sinks_text(h, "Read these entries.\n", nullptr));
    check(fovea_kv_pool_encode_page(h, "one", "The key is red.\n", nullptr));
    check(fovea_kv_pool_save_ckvp(h, "one", snapshot.c_str()));
    check(fovea_kv_pool_clear(h));
    if (!gpu_state) {
        check(fovea_kv_set_sinks_text(h, "Different prefix.", nullptr));
        require(fovea_kv_pool_load_ckvp(h, "one", snapshot.c_str(), nullptr) == FOVEA_KV_ERR_INVALID_ARG,
                "sink mismatch");
        check(fovea_kv_set_sinks_text(h, "Read these entries.\n", nullptr));
    }
    setenv("FOVEA_TEST_NO_FORWARD", "1", 1);
    check(fovea_kv_pool_load_ckvp(h, "one", snapshot.c_str(), nullptr));
    check(fovea_kv_pool_set_state(h, "one", FOVEA_KV_PAGE_SHARP, 0));
    unsetenv("FOVEA_TEST_NO_FORWARD");
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
    require(sweep.state_verified, "warm mount changed post-sink recurrent state");
    if (gpu_state || !enable_taps) {
        std::puts("Warm recurrent state matched the sink snapshot byte for byte");
        return 0;
    }
#endif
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
    std::ifstream input(snapshot, std::ios::binary);
    const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(input), {}};
    require(bytes.size() > 240, "short test snapshot");
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
    auto live_images = test_live_sequence_images(h);
#endif
    auto check_bad = [&](const fs::path &path) {
        require(fovea_kv_pool_load_ckvp(h, "one", path.c_str(), nullptr) != FOVEA_KV_OK &&
                logits() == original, "invalid file accepted or changed logits");
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
        require(test_live_sequence_images(h) == live_images, "rollback changed live sequence bytes");
#endif
    };
    auto negative = [&](std::vector<uint8_t> data, bool checksum) {
        if (checksum) {
            unsigned len = 0;
            const size_t end = data.size() - 32;
            require(EVP_Digest(data.data(), end, data.data()+end, &len, EVP_sha256(), nullptr) &&
                    len == 32, "digest");
        }
        std::ofstream(bad, std::ios::binary).write(reinterpret_cast<const char *>(data.data()), data.size());
        check_bad(bad);
    };
    fs::resize_file(snapshot, 513ULL * 1024 * 1024);
    check_bad(snapshot);
    std::ofstream(snapshot, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    for (size_t offset : {7, 16, 112, 184}) {
        auto data = bytes;
        data[offset] ^= 3;
        negative(std::move(data), true);
    }
    auto data = bytes;
    require(data[184] < 254 && !data[185] && !data[186] && !data[187], "unexpected test token count");
    ++data[184];
    data.insert(data.begin()+204, 4, 0); // valid lengths and token IDs, wrong native cell count
    negative(data, true);
    data = bytes;
    std::fill_n(data.begin()+204, 4, 0xff); // invalid token
    negative(data, true);
    data = bytes;
    const size_t signature = 204 + 4 * (bytes[184] | unsigned(bytes[185]) << 8);
    for (uint8_t fraction : {0x80, 0xc0}) {
        data[signature] = data[signature+1] = 0;
        data[signature+2] = fraction;
        data[signature+3] = 0x7f;
        negative(data, true);
    }
    data = bytes;
    data.back() ^= 1;
    negative(data, false);
    data.pop_back();
    negative(data, false);
    data = bytes;
    data.push_back(0);
    negative(data, false);
    // An otherwise valid envelope with a truncated backend image reaches staging.
    data = bytes;
    data.erase(data.end()-33);
    uint64_t payload = 0;
    for (int i = 0; i < 8; ++i) payload |= uint64_t(data[196+i]) << (8*i);
    --payload;
    for (int i = 0; i < 8; ++i) data[196+i] = uint8_t(payload >> (8*i));
    negative(data, true);
    fs::create_symlink(snapshot, dir/"link");
    require(mkfifo((dir/"fifo").c_str(), 0600) == 0, "mkfifo");
    for (const auto *name : {"link", "fifo"}) {
        const auto start = std::chrono::steady_clock::now();
        check_bad(dir/name);
        require(fovea_kv_pool_save_ckvp(h, "one", (dir/name).c_str()) == FOVEA_KV_ERR_IO,
                "invalid save destination accepted");
        require(std::chrono::steady_clock::now()-start < std::chrono::milliseconds(500), "blocked open");
    }
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
    setenv("FOVEA_KV_FAULT_POOL_OOM_AFTER_REMOUNT", "1", 1);
    auto load_rc = fovea_kv_pool_load_ckvp(h, "one", snapshot.c_str(), nullptr);
    unsetenv("FOVEA_KV_FAULT_POOL_OOM_AFTER_REMOUNT");
    require(load_rc == FOVEA_KV_ERR_OOM && logits() == original &&
            test_live_sequence_images(h) == live_images, "late warm rollback");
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
#endif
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
