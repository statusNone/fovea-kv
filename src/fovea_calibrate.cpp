// SPDX-License-Identifier: MIT
#include "fovea_kv.h"
#include <jansson.h>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
int usage() {
    std::cerr
        << "Usage: fovea-calibrate MODEL.gguf [--out PATH] [--ngl 0] [--threads N] [--json] [--strict-hash]\n"
           "       fovea-calibrate MODEL.gguf --load PROFILE [--strict-hash] [--json]\n";
    return 2;
}

// Publish only complete profiles, and never replace the input model.
void save(const std::string &path, const char *model, const char *data, bool strict) {
    namespace fs = std::filesystem;
    if (fs::exists(path) && fs::equivalent(model, path))
        throw std::runtime_error("output aliases model");
    std::string tmp = path + ".XXXXXX";
    int fd = mkstemp(tmp.data());
    if (fd < 0)
        throw std::runtime_error("cannot create output");
    FILE *file = fdopen(fd, "w");
    bool ok = false;
    if (file) {
        ok = std::fprintf(file, "%s\n", data) > 0;
        if (std::fclose(file))
            ok = false;
    } else {
        close(fd);
    }
    fovea_kv_config_t cfg{};
    cfg.model_path = model;
    int32_t delta = 0;
    if (ok && fovea_kv_load_profile(tmp.c_str(), strict, &cfg, &delta) != FOVEA_KV_OK) {
        unlink(tmp.c_str());
        throw std::runtime_error("profile validation failed");
    }
    if (!ok || std::rename(tmp.c_str(), path.c_str())) {
        unlink(tmp.c_str());
        throw std::runtime_error("cannot publish profile");
    }
}
} // namespace

int main(int argc, char **argv) try {
    bool json = false, strict = false;
    const char *model = nullptr, *load = nullptr;
    std::string out;
    int threads = 8;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--json")
            json = true;
        else if (arg == "--strict-hash")
            strict = true;
        else if (arg == "--out" || arg == "--ngl" || arg == "--threads" || arg == "--load") {
            if (++i == argc || !*argv[i])
                return usage();
            std::string value = argv[i];
            if (arg == "--out")
                out = value;
            if (arg == "--load")
                load = argv[i];
            if (arg == "--ngl" && value != "0")
                return usage();
            if (arg == "--threads") {
                auto end = value.data() + value.size();
                auto n = std::from_chars(value.data(), end, threads);
                if (n.ec != std::errc() || n.ptr != end || threads < 1 || threads > 256)
                    return usage();
            }
        } else if (!model && !arg.empty() && arg.front() != '-')
            model = argv[i];
        else
            return usage();
    }
    if (!model || (load && !out.empty()))
        return usage();
    if (load) {
        fovea_kv_config_t cfg{};
        cfg.model_path = model;
        int32_t delta = 0;
        if (fovea_kv_load_profile(load, strict, &cfg, &delta) != FOVEA_KV_OK) {
            std::cout << "{\"compatible\":false,\"reason\":\"invalid profile or GGUF hash mismatch\"}\n";
            return 1;
        }
        std::cout << "{\"compatible\":true,\"gaze_layer\":" << cfg.gaze_layer
                  << ",\"wsig_layer\":" << cfg.wsig_layer << ",\"bokeh_delta\":" << delta << "}\n";
        return 0;
    }
    std::vector<char> report(FOVEA_KV_PROFILE_CAP);
    auto status = fovea_kv_calibrate(model, threads, report.data(), report.size());
    if (status != FOVEA_KV_OK) {
        std::cout << (report[0] ? report.data() : "{\"compatible\":false,\"reason\":\"internal error\"}")
                  << '\n';
        return 1;
    }
    if (out.empty()) {
        std::unique_ptr<json_t, decltype(&json_decref)> profile(json_loads(report.data(), 0, nullptr),
                                                                json_decref);
        auto *hash = json_string_value(json_object_get(profile.get(), "gguf_sha256"));
        if (!hash)
            throw std::runtime_error("missing model digest");
        out = std::string(hash) + ".fovea.json";
    }
    save(out, model, report.data(), strict);
    std::cout << (json ? report.data() : out.c_str()) << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << "fovea-calibrate: " << e.what() << '\n';
    return 1;
}
