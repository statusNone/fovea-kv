/* SPDX-License-Identifier: MIT */
/* fovea_kv_backend.h — Additive v2.4.0 looped-model clock control, loop-gaze telemetry,
 * and per-pack calibration TOML ABI.
 *
 * Pure C11, zero external headers, zero <assert.h> or abort().
 */
#ifndef FOVEA_KV_BACKEND_H
#define FOVEA_KV_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef FOVEA_KV_BUILD_SHARED
#    define FOVEA_KV_EXT_API __declspec(dllexport)
#  else
#    define FOVEA_KV_EXT_API __declspec(dllimport)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FOVEA_KV_EXT_API __attribute__((visibility("default")))
#  else
#    define FOVEA_KV_EXT_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Additive v2.4.0 capability bits (appended above v2.3.2 bits 0..8). */
#define FOVEA_KV_CAP_CLAMPED_CLOCK (UINT64_C(1) << 9)
#define FOVEA_KV_CAP_EARLY_LANDING (UINT64_C(1) << 10)

#define FOVEA_KV_PACK_ID_MAX       128u
#define FOVEA_KV_CAL_SHA256_LEN    65u

/* Looped-model clock conditioning mode (Item #380 Dory 2.0 findings). */
typedef enum fovea_kv_clock_mode {
    FOVEA_KV_CLOCK_NATIVE     = 0, /* Factory loop schedule cond(visit, k) */
    FOVEA_KV_CLOCK_CLAMPED    = 1, /* Replay in-distribution cond(visit/k, k/4) past factory max k */
    FOVEA_KV_CLOCK_EARLY_LAND = 2  /* On-demand early landing cond(k, k) mid-loop */
} fovea_kv_clock_mode_t;

typedef struct fovea_kv_clock_policy {
    fovea_kv_clock_mode_t mode;
    uint32_t              total_loops;  /* e.g. 6 (clamped_d6) or 8 (clamped_d8) */
    uint32_t              cond_k;       /* conditioning divisor k (e.g. 4) */
    uint32_t              land_at_loop; /* target loop for EARLY_LAND (1..total_loops) */
} fovea_kv_clock_policy_t;

/* Per-loop Band-1 gaze & inter-loop wave telemetry for pre-Token-0 cousin-mount gating. */
typedef struct fovea_kv_loop_gaze {
    int32_t  loop_idx;
    float    band1_mass;
    float    delta_3_1_lag2;
    float    delta_3_2;
    float    p1_top_prob;
    uint32_t valid;
} fovea_kv_loop_gaze_t;

/* Per-pack calibration envelope (<pack>.cal.toml, [pack_calibration]).
 * Item #380 proved tau_gaze is NOT a single spine-universal scalar across packs. */
typedef struct fovea_kv_pack_cal {
    char   pack_id[FOVEA_KV_PACK_ID_MAX];
    char   model_sha256[FOVEA_KV_CAL_SHA256_LEN];
    double tau_gaze;
    double tau_delta_3_2;
    double tau_wpk_mounted;
    double tau_void;
    double ema_alpha;
    double hub_lambda;
} fovea_kv_pack_cal_t;

#ifdef __cplusplus
}
#endif

#endif /* FOVEA_KV_BACKEND_H */
