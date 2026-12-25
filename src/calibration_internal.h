// SPDX-License-Identifier: MIT
#pragma once
#include "fovea_kv.h"
#include <array>
#include <string>
#include <vector>

struct llama_model;
struct GazeSnapshot {
    std::vector<double> hud_raw;
    std::vector<double> hud_norm;
    std::vector<double> page_raw;
    std::vector<double> page_norm;
    double mass_sum = 0.0;
    double max_head_err = 0.0;
    double pad_mass = 0.0;
    bool valid = false;
};

// Only attached to a private calibration handle. Empty vectors disable collection.
struct LayerSweep {
    bool check_state = false, state_verified = false;
    std::vector<GazeSnapshot> gaze;
    std::vector<std::vector<double>> sums;
    std::vector<size_t> counts;
};

void remember_swa_profile(const std::string &digest, int gaze, int signature, int delta);
int swa_profile_delta(const std::string &digest, int gaze, int signature);
llama_model *attach_sweep(fovea_kv_t *h, LayerSweep &sweep, std::string &digest);
bool model_digest(const char *path, std::array<uint8_t, 32> &sha, uint64_t &size, std::string &error,
                  bool allow_cache);
bool read_profile_bytes(const char *path, std::vector<uint8_t> &data);
