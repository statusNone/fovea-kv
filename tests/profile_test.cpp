// SPDX-License-Identifier: MIT
#include "fovea_kv.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    fovea_kv_config_t cfg{};
    fovea_kv_config_default(&cfg);
    int32_t delta = -1;
    // Four layers leave just L2 in the signature window. L3 is the final row.
    if (fovea_kv_load_profile(argv[1], false, &cfg, &delta) != FOVEA_KV_OK ||
        cfg.gaze_layer != 1 || cfg.wsig_layer != 2 || delta != 256) return 1;

    namespace fs = std::filesystem;
    const char *link = "profile-test-link.tmp";
    fs::create_symlink(fs::absolute(argv[1]), link);
    cfg.gaze_layer = cfg.wsig_layer = delta = -1;
    auto link_rc = fovea_kv_load_profile(link, false, &cfg, &delta);
    fs::remove(link);
    if (link_rc != FOVEA_KV_ERR_IO || cfg.gaze_layer != -1 || cfg.wsig_layer != -1 || delta != -1)
        return 1;

    std::ifstream input(argv[1]);
    std::string original((std::istreambuf_iterator<char>(input)), {});
    const char *tmp = "profile-test.tmp";
    const std::pair<std::string, std::string> invalid[] = {
        {"true", "false"}, {"true", "1"}, {"true", "true, \"compatible\":true"},
        {"0.000001", "0.0000011"}, {"0.000001", "1e999"}, {"0.000001", "NaN"},
        {"0.6", "-0.6"}, {"[0.1, 0.6", "[0.1"}, {"null, null", "null, 0"},
        {"layer\": 2", "layer\": 4"}, {"layer\": 1", "layer\": 1.0"},
        {"layer\": 1", "layer\": -1"}, {"layer\": 1", "layer\": 0"},
        {"delta\": 256", "delta\": 2049"}, {"0.4, \"safe\"", "0.3, \"safe\""},
        {"0.2, null]", "0.2, 0.8]"}, {"rotated_target_minus_max", "raw_mass"},
        {"-0.2]", "-1.2]"}, {"0.6, 0.4", "0, 0"},
        {"0.75", "0.74"}, {"ba7816", "xxxxxx"}, {"false", "true"}, {"512", "128"},
        {"v1", "v2"}, {"{", "/* comment */ {"}, {"}\n", "} junk\n"}
    };
    for (const auto &[key, value] : invalid) {
        auto data = original;
        auto pos = data.find(key);
        if (pos == data.npos) return 1;
        data.replace(pos, key.size(), value);
        std::ofstream(tmp) << data;
        cfg.gaze_layer = cfg.wsig_layer = delta = -1;
        auto rc = fovea_kv_load_profile(tmp, false, &cfg, &delta);
        std::remove(tmp);
        if (rc == FOVEA_KV_OK || cfg.gaze_layer != -1 || cfg.wsig_layer != -1 || delta != -1) {
            std::cerr << "Did not reject atomically: " << key << " -> " << value << '\n';
            return 1;
        }
    }
    char report[512]{};
    if (fovea_kv_calibrate(nullptr, 1, report, sizeof(report)) == FOVEA_KV_OK ||
        !std::strstr(report, "\"compatible\": false") || !std::strstr(report, "\"reason\"")) return 1;
    if (fovea_kv_calibrate(nullptr, 1, report, 2) != FOVEA_KV_ERR_BUFFER_TOO_SMALL || report[0]) return 1;
    std::cout << std::size(invalid) << " malformed profiles rejected atomically\n";
}
