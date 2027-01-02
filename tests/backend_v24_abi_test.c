/* SPDX-License-Identifier: MIT
 * ABI backwards-compatibility and v2.4.0 clock-policy / loop-gaze tests
 * (zero <assert.h> / abort()).
 */
#include "fovea_kv.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);                  \
      return 1;                                                                \
    }                                                                          \
  } while (0)

typedef struct {
  int32_t clock_calls;
  fovea_kv_clock_policy_t last_policy;
  int32_t emit_nan;
  int32_t emit_oob_mass;
  int32_t emit_oob_prob;
  int32_t emit_wrong_idx;
} MockV24;

static fovea_kv_status_t m_describe(void *ctx, fovea_kv_model_info_t *m, fovea_kv_arch_info_t *a) {
  (void)ctx;
  m->n_layer = a->n_layer = 4;
  m->n_embd = 8;
  m->vocab_size = 16;
  return FOVEA_KV_OK;
}
static fovea_kv_status_t m_tokenize(void *c, const char *s, bool sp, int32_t *ids, size_t cap, size_t *n) {
  (void)c; (void)s; (void)sp; (void)ids; (void)cap; *n = 0; return FOVEA_KV_OK;
}
static fovea_kv_status_t m_detokenize(void *c, const int32_t *ids, size_t n, char *t, size_t cap, size_t *len) {
  (void)c; (void)ids; (void)n; (void)t; (void)cap; *len = 0; return FOVEA_KV_OK;
}
static fovea_kv_status_t m_encode(void *c, const int32_t *ids, size_t n, size_t p, void **out) {
  (void)ids; (void)n; (void)p; *out = c; return FOVEA_KV_OK;
}
static void m_release(void *c, void *p) { (void)c; (void)p; }
static size_t m_bytes(void *c, const void *p) { (void)c; (void)p; return 0; }
static fovea_kv_status_t m_mount(void *c, void *p, int32_t d, float b) {
  (void)c; (void)p; (void)d; (void)b; return FOVEA_KV_OK;
}
static fovea_kv_status_t m_unmount(void *c, void *p) { (void)c; (void)p; return FOVEA_KV_OK; }
static fovea_kv_status_t m_clear(void *c) { (void)c; return FOVEA_KV_OK; }
static fovea_kv_status_t m_reset(void *c) { (void)c; return FOVEA_KV_OK; }
static fovea_kv_status_t m_forward(void *c, const int32_t *ids, size_t n, uint32_t k,
                                   float *lg, size_t v, int32_t tl, float *lh, size_t hw) {
  (void)c; (void)ids; (void)n; (void)k; (void)lg; (void)v; (void)tl; (void)lh; (void)hw;
  return FOVEA_KV_OK;
}
static fovea_kv_status_t m_sample(void *c, const float *lg, size_t v, int32_t *tok) {
  (void)c; (void)lg; (void)v; *tok = -1; return FOVEA_KV_OK;
}

static int32_t m_set_clock(void *ctx, const fovea_kv_clock_policy_t *policy) {
  MockV24 *m = (MockV24 *)ctx;
  m->clock_calls++;
  m->last_policy = *policy;
  return FOVEA_KV_OK;
}

static int32_t m_read_loop_gaze(void *ctx, int32_t loop_idx, fovea_kv_loop_gaze_t *out) {
  MockV24 *m = (MockV24 *)ctx;
  out->loop_idx = m->emit_wrong_idx ? (loop_idx + 1) : loop_idx;
  out->band1_mass = m->emit_nan ? NAN : (m->emit_oob_mass ? 1.25f : 0.3139f);
  out->delta_3_1_lag2 = 0.2587f;
  out->delta_3_2 = 0.6480f;
  out->p1_top_prob = m->emit_oob_prob ? 1.5f : 0.3593f;
  out->valid = 1u;
  return FOVEA_KV_OK;
}

/* Exact v2.3.x legacy struct layout (no trailing v2.4.0 pointers). */
typedef struct {
  size_t struct_size;
  uint32_t abi_version;
  uint64_t capabilities;
  const char *name;
  void (*destroy)(void *);
  const char *(*last_error)(void *);
  fovea_kv_status_t (*describe)(void *, fovea_kv_model_info_t *, fovea_kv_arch_info_t *);
  fovea_kv_status_t (*tokenize)(void *, const char *, bool, int32_t *, size_t, size_t *);
  fovea_kv_status_t (*detokenize)(void *, const int32_t *, size_t, char *, size_t, size_t *);
  fovea_kv_status_t (*encode)(void *, const int32_t *, size_t, size_t, void **);
  void (*release_page)(void *, void *);
  size_t (*page_bytes)(void *, const void *);
  fovea_kv_status_t (*mount)(void *, void *, int32_t, float);
  fovea_kv_status_t (*unmount)(void *, void *);
  fovea_kv_status_t (*clear)(void *);
  fovea_kv_status_t (*reset)(void *);
  fovea_kv_status_t (*forward)(void *, const int32_t *, size_t, uint32_t, float *, size_t, int32_t, float *, size_t);
  fovea_kv_status_t (*sample)(void *, const float *, size_t, int32_t *);
  fovea_kv_status_t (*gaze)(void *, const void *, uint32_t, float *);
  fovea_kv_status_t (*wsig)(void *, const int32_t *, size_t, uint32_t, bool, uint32_t, float *, size_t);
  fovea_kv_status_t (*save_ckvp)(void *, const void *, const char *);
  fovea_kv_status_t (*load_ckvp)(void *, const char *, void **, fovea_kv_page_meta_t *);
} LegacyV23Table;

int main(void) {
  CHECK(sizeof(LegacyV23Table) == FOVEA_KV_BACKEND_V1_V23_SIZE);

  fovea_kv_config_t cfg;
  fovea_kv_config_default(&cfg);
  MockV24 mock;
  memset(&mock, 0, sizeof(mock));

  /* 1. Legacy v2.3.x vtable MUST open cleanly and return UNSUPPORTED on v2.4 callbacks */
  LegacyV23Table legacy = {
      sizeof(legacy), FOVEA_KV_BACKEND_ABI_V1, FOVEA_KV_CAP_PAGE_TABLE, "legacy-v23",
      NULL, NULL, m_describe, m_tokenize, m_detokenize, m_encode, m_release, m_bytes,
      m_mount, m_unmount, m_clear, m_reset, m_forward, m_sample, NULL, NULL, NULL, NULL
  };
  fovea_kv_t *h_old = NULL;
  CHECK(fovea_kv_create_with_backend((const fovea_kv_backend_v1_t *)&legacy, &mock, &cfg, &h_old) == FOVEA_KV_OK);
  fovea_kv_clock_policy_t pol = {FOVEA_KV_CLOCK_NATIVE, 4, 4, 0};
  CHECK(fovea_kv_set_clock_policy(h_old, &pol) == FOVEA_KV_ERR_UNSUPPORTED);
  fovea_kv_loop_gaze_t lg = {0};
  CHECK(fovea_kv_read_loop_gaze(h_old, 3, &lg) == FOVEA_KV_ERR_UNSUPPORTED);
  fovea_kv_close(h_old);

  /* 2. Full v2.4.0 vtable with CLAMPED_CLOCK + EARLY_LANDING + read_loop_gaze */
  fovea_kv_backend_v1_t v24 = {
      sizeof(v24), FOVEA_KV_BACKEND_ABI_V1,
      FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_CLAMPED_CLOCK | FOVEA_KV_CAP_EARLY_LANDING,
      "dory-v24",
      NULL, NULL, m_describe, m_tokenize, m_detokenize, m_encode, m_release, m_bytes,
      m_mount, m_unmount, m_clear, m_reset, m_forward, m_sample,
      NULL, NULL, NULL, NULL, m_set_clock, m_read_loop_gaze
  };
  fovea_kv_backend_v1_t bad_cap = v24;
  bad_cap.set_clock_policy = NULL;
  fovea_kv_t *h = NULL;
  CHECK(fovea_kv_create_with_backend(&bad_cap, &mock, &cfg, &h) == FOVEA_KV_ERR_INVALID_ARG);
  bad_cap = v24;
  bad_cap.capabilities |= (UINT64_C(1) << 62);
  CHECK(fovea_kv_create_with_backend(&bad_cap, &mock, &cfg, &h) == FOVEA_KV_ERR_INVALID_ARG);

  CHECK(fovea_kv_create_with_backend(&v24, &mock, &cfg, &h) == FOVEA_KV_OK);
  CHECK((fovea_kv_backend_caps(h) & (FOVEA_KV_CAP_CLAMPED_CLOCK | FOVEA_KV_CAP_EARLY_LANDING)) ==
        (FOVEA_KV_CAP_CLAMPED_CLOCK | FOVEA_KV_CAP_EARLY_LANDING));

  fovea_kv_clock_policy_t d6 = {FOVEA_KV_CLOCK_CLAMPED, 6, 4, 0};
  fovea_kv_clock_policy_t d8 = {FOVEA_KV_CLOCK_CLAMPED, 8, 4, 0};
  fovea_kv_clock_policy_t early = {FOVEA_KV_CLOCK_EARLY_LAND, 4, 4, 2};
  CHECK(fovea_kv_set_clock_policy(h, &d6) == FOVEA_KV_OK);
  CHECK(mock.clock_calls == 1 && mock.last_policy.total_loops == 6 && mock.last_policy.cond_k == 4);
  CHECK(fovea_kv_set_clock_policy(h, &d8) == FOVEA_KV_OK);
  CHECK(mock.clock_calls == 2 && mock.last_policy.total_loops == 8);
  CHECK(fovea_kv_set_clock_policy(h, &early) == FOVEA_KV_OK);
  CHECK(mock.clock_calls == 3 && mock.last_policy.mode == FOVEA_KV_CLOCK_EARLY_LAND && mock.last_policy.land_at_loop == 2);

  /* Invalid policy rejection */
  fovea_kv_clock_policy_t bad_pol = {FOVEA_KV_CLOCK_EARLY_LAND, 4, 4, 0};
  CHECK(fovea_kv_set_clock_policy(h, &bad_pol) == FOVEA_KV_ERR_INVALID_ARG);
  bad_pol.land_at_loop = 5;
  CHECK(fovea_kv_set_clock_policy(h, &bad_pol) == FOVEA_KV_ERR_INVALID_ARG);
  bad_pol = d6;
  bad_pol.cond_k = 0;
  CHECK(fovea_kv_set_clock_policy(h, &bad_pol) == FOVEA_KV_ERR_INVALID_ARG);

  /* Valid & non-finite loop gaze telemetry */
  CHECK(fovea_kv_read_loop_gaze(h, 3, &lg) == FOVEA_KV_OK);
  CHECK(lg.loop_idx == 3 && lg.valid == 1u);
  CHECK(fabsf(lg.band1_mass - 0.3139f) < 1e-6f);
  CHECK(fabsf(lg.delta_3_1_lag2 - 0.2587f) < 1e-6f);
  CHECK(fabsf(lg.delta_3_2 - 0.6480f) < 1e-6f);
  CHECK(fabsf(lg.p1_top_prob - 0.3593f) < 1e-6f);
  /* Zero-on-error checks: NULL handle, negative index, OOB mass/prob, mismatched loop_idx */
  lg.valid = 99u; lg.band1_mass = 0.5f;
  CHECK(fovea_kv_read_loop_gaze(NULL, 0, &lg) == FOVEA_KV_ERR_INVALID_ARG);
  CHECK(lg.valid == 0u && lg.band1_mass == 0.0f);
  lg.valid = 99u; lg.band1_mass = 0.5f;
  CHECK(fovea_kv_read_loop_gaze(h, -1, &lg) == FOVEA_KV_ERR_INVALID_ARG);
  CHECK(lg.valid == 0u && lg.band1_mass == 0.0f);
  mock.emit_nan = 1;
  CHECK(fovea_kv_read_loop_gaze(h, 3, &lg) == FOVEA_KV_ERR_NONFINITE);
  CHECK(lg.valid == 0u && lg.band1_mass == 0.0f);
  mock.emit_nan = 0; mock.emit_oob_mass = 1;
  CHECK(fovea_kv_read_loop_gaze(h, 3, &lg) == FOVEA_KV_ERR_NONFINITE);
  CHECK(lg.valid == 0u && lg.band1_mass == 0.0f);
  mock.emit_oob_mass = 0; mock.emit_oob_prob = 1;
  CHECK(fovea_kv_read_loop_gaze(h, 3, &lg) == FOVEA_KV_ERR_NONFINITE);
  CHECK(lg.valid == 0u && lg.p1_top_prob == 0.0f);
  mock.emit_oob_prob = 0; mock.emit_wrong_idx = 1;
  CHECK(fovea_kv_read_loop_gaze(h, 3, &lg) == FOVEA_KV_ERR_CORRUPT);
  CHECK(lg.valid == 0u && lg.loop_idx == 0);

  fovea_kv_close(h);
  printf("PASS backend_v24_abi_test\n");
  return 0;
}
