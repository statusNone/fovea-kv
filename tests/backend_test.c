// SPDX-License-Identifier: MIT
#include "fovea_kv.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef fovea_kv_status_t Status;
typedef struct {
  unsigned sequence, fail_after;
  unsigned destroy, release, mount, unmount, clear, k, abort;
  float beta, gaze_mass;
  bool rope, eog, nan_signature;
  unsigned mounted, sink_mounts, reads, read_length;
} Mock;
static void destroy(void *ctx) { ((Mock *)ctx)->destroy++; }
static const char *error(void *ctx) {
  (void)ctx;
  return "mock diagnostic";
}
static Status describe(void *ctx, fovea_kv_model_info_t *m,
                       fovea_kv_arch_info_t *arch) {
  arch->rope_bokeh_supported = ((Mock *)ctx)->rope;
  m->n_layer = arch->n_layer = 3;
  m->vocab_size = 4;
  m->n_embd = 2;
  return FOVEA_KV_OK;
}
static Status tokenize(void *ctx, const char *s, bool special, int32_t *ids,
                       size_t cap, size_t *n) {
  (void)ctx;
  (void)special;
  *n = strlen(s);
  if (ids && cap < *n)
    return FOVEA_KV_ERR_BUFFER_TOO_SMALL;
  if (ids)
    for (size_t i = 0; i < *n; i++)
      ids[i] = 1;
  return FOVEA_KV_OK;
}
static Status detokenize(void *ctx, const int32_t *ids, size_t n, char *s,
                         size_t cap, size_t *len) {
  (void)ctx;
  (void)ids;
  *len = n;
  if (s && cap <= n)
    return FOVEA_KV_ERR_BUFFER_TOO_SMALL;
  if (s) {
    memset(s, 'x', n);
    s[n] = 0;
  }
  return FOVEA_KV_OK;
}
static Status encode(void *ctx, const int32_t *ids, size_t n, size_t prefix,
                     void **page) {
  (void)ids;
  if (n <= prefix)
    return FOVEA_KV_ERR_INVALID_ARG;
  *page = ctx;
  return FOVEA_KV_OK;
}
static void release(void *ctx, void *p) {
  (void)p;
  ((Mock *)ctx)->release++;
}
static size_t bytes(void *ctx, const void *p) {
  (void)ctx;
  (void)p;
  return 4;
}
static Status mount(void *ctx, void *p, int32_t delta, float beta) {
  Mock *m = ctx;
  (void)p;
  (void)delta;
  if (beta > 2)
    return FOVEA_KV_ERR_IO;
  m->mount++;
  m->mounted = 1;
  m->beta = beta;
  return FOVEA_KV_OK;
}
static Status unmount(void *ctx, void *p) {
  (void)p;
  ((Mock *)ctx)->unmount++;
  return FOVEA_KV_OK;
}
static Status clear(void *ctx) {
  ((Mock *)ctx)->clear++;
  ((Mock *)ctx)->mounted = 0;
  return FOVEA_KV_OK;
}
static Status reset(void *ctx) {
  ((Mock *)ctx)->sequence = 0;
  return FOVEA_KV_OK;
}
static Status forward(void *ctx, const int32_t *ids, size_t n, uint32_t k,
                      float *out, size_t width, int32_t layer, float *hidden,
                      size_t hidden_width) {
  for (size_t i = 0; i < hidden_width; i++)
    hidden[i] = (float)layer + 1;
  Mock *m = ctx;
  (void)ids;
  m->k = k;
  if (!m->sequence && n == 2) m->sink_mounts = m->mounted;
  m->sequence += n;
  if (m->fail_after && !--m->fail_after)
    return FOVEA_KV_ERR_IO;
  for (size_t i = 0; i < width; ++i)
    out[i] = (float)m->sequence;
  return FOVEA_KV_OK;
}
static Status sample(void *ctx, const float *logits, size_t width,
                     int32_t *token) {
  (void)ctx;
  (void)logits;
  (void)width;
  *token = ((Mock *)ctx)->eog ? -1 : 1;
  return FOVEA_KV_OK;
}
static Status gaze(void *ctx, const void *p, uint32_t l, float *mass) {
  (void)p;
  (void)l;
  *mass = ((Mock *)ctx)->gaze_mass;
  return FOVEA_KV_OK;
}
static Status wsig(void *ctx, const int32_t *ids, size_t n, uint32_t l,
                   bool early, uint32_t k, float *out, size_t width) {
  (void)ids;
  (void)n;
  ((Mock *)ctx)->k = k;
  ((Mock *)ctx)->abort = early;
  ++((Mock *)ctx)->reads;
  ((Mock *)ctx)->read_length = n;
  for (size_t i = 0; i < width; i++)
    out[i] = ((Mock *)ctx)->nan_signature ? NAN : (float)l;
  return FOVEA_KV_OK;
}
#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "line %d: %s\n", __LINE__, #cond);                       \
      return 1;                                                                \
    }                                                                          \
  } while (0)
static int check_gaze(fovea_kv_t *h, Mock *m) {
  const float invalid[] = {NAN, INFINITY, -0.25f};
  for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i) {
    float output = 99;
    m->gaze_mass = invalid[i];
    CHECK(fovea_kv_page_gaze(h, "p", 1, &output) == FOVEA_KV_ERR_NONFINITE);
    CHECK(output == 0 && strstr(fovea_kv_last_error(h), "gaze"));
  }
  return 0;
}

static int check_span(fovea_kv_t *h, Mock *m) {
  // Two one-token pages in a context of six positions.
  CHECK(!fovea_kv_pool_set_state(h, "q", FOVEA_KV_PAGE_BOKEH, 1));
  CHECK(!fovea_kv_pool_set_state(h, "p", FOVEA_KV_PAGE_SHARP, 0));
  unsigned calls = m->mount;
  CHECK(fovea_kv_pool_set_state(h, "p", FOVEA_KV_PAGE_BOKEH, 4) ==
        FOVEA_KV_ERR_CTX_FULL);
  CHECK(m->mount == calls);
  CHECK(!fovea_kv_pool_set_state(h, "p", FOVEA_KV_PAGE_BOKEH, 2));
  CHECK(!fovea_kv_pool_set_state(h, "p", FOVEA_KV_PAGE_BOKEH, 3));
  CHECK(fovea_kv_pool_set_state(h, "p", FOVEA_KV_PAGE_BOKEH, 4) ==
        FOVEA_KV_ERR_CTX_FULL);
  CHECK(m->mount == calls + 2);
  fovea_kv_stats_t stats;
  CHECK(!fovea_kv_pool_stats(h, &stats) && stats.logical_pos == 6 &&
        stats.kv_active == 2);
  int32_t id = 1;
  CHECK(fovea_kv_forward_tokens(h, &id, 1, 1) == FOVEA_KV_ERR_CTX_FULL);
  CHECK(!fovea_kv_pool_set_state(h, "p", FOVEA_KV_PAGE_SHARP, 0));
  CHECK(!fovea_kv_forward_tokens(h, &id, 1, 1));
  return 0;
}

static Status unexpected_save(void *ctx, const void *page, const char *path) {
  (void)ctx;
  (void)page;
  (void)path;
  return FOVEA_KV_ERR_IO;
}
static Status unexpected_load(void *ctx, const char *path, void **page,
                              fovea_kv_page_meta_t *meta) {
  (void)ctx;
  (void)path;
  (void)page;
  (void)meta;
  return FOVEA_KV_ERR_IO;
}
static int check_load(fovea_kv_t *h) {
  CHECK(fovea_kv_pool_load_ckvp(h, "p", "unused", NULL) ==
        FOVEA_KV_ERR_INVALID_ARG);
  CHECK(fovea_kv_pool_load_ckvp(h, "new", "unused", NULL) ==
        FOVEA_KV_ERR_POOL_FULL);
  return 0;
}
static int check_ids(fovea_kv_t *h) {
  CHECK(fovea_kv_pool_set_beta(h, "", 0) == FOVEA_KV_ERR_INVALID_ARG);
  CHECK(fovea_kv_pool_set_beta(h, "p\n", 0) == FOVEA_KV_ERR_INVALID_ARG);
  CHECK(fovea_kv_pool_set_beta(h, "unknown", 0) == FOVEA_KV_ERR_NOT_FOUND);
  return 0;
}

static int signature_and_stream_contract(fovea_kv_backend_v1_t *table) {
  Mock m = {0};
  fovea_kv_config_t cfg;
  fovea_kv_config_default(&cfg);
  cfg.band1_max_slots = 1;
  cfg.auto_evict_lru = true;
  cfg.band2_ring_cap = 2;
  fovea_kv_t *h = NULL;
  CHECK(!fovea_kv_create_with_backend(table, &m, &cfg, &h));
  CHECK(!fovea_kv_set_backend_loops(h, 4));
  float sig[2];
  int32_t id = -1;
  CHECK(fovea_kv_read_wsig(h, &id, 1, 0, false, 4, sig, 2) == FOVEA_KV_ERR_INVALID_ARG);
  id = 4;
  CHECK(fovea_kv_read_wsig(h, &id, 1, 0, false, 4, sig, 2) == FOVEA_KV_ERR_INVALID_ARG && !m.reads);
  id = 0;
  m.nan_signature = true;
  CHECK(fovea_kv_read_wsig(h, &id, 1, 0, false, 4, sig, 2) == FOVEA_KV_ERR_NONFINITE);
  m.nan_signature = false;
  CHECK(!fovea_kv_set_sinks_text(h, "SS", NULL));
  CHECK(!fovea_kv_pool_encode_page(h, "old", "x", NULL));
  CHECK(!fovea_kv_pool_encode_page(h, "new", "abc", NULL));
  fovea_kv_page_meta_t meta;
  CHECK(fovea_kv_pool_get_page_meta(h, "old", &meta) == FOVEA_KV_ERR_NOT_FOUND);
  CHECK(m.read_length == 5 && m.k == 4);
  unsigned reads = m.reads;
  CHECK(!fovea_kv_pool_set_state(h, "new", FOVEA_KV_PAGE_SHARP, 0));
  CHECK(!fovea_kv_stream_begin(h, "q", NULL) && m.sink_mounts == 0 && m.mounted && m.k == 4);
  unsigned clears = m.clear;
  CHECK(!fovea_kv_pool_get_wsig(h, "new", sig, 2, NULL) && m.reads == reads && m.clear == clears);
  uint32_t count = 9;
  CHECK(!fovea_kv_stream_append(h, "", &count, NULL) && count == 0);
  fovea_kv_gen_cfg_t gen;
  fovea_kv_gen_cfg_default(&gen);
  gen.max_tokens = 3;
  gen.temperature = 1e-7f;
  m.eog = true;
  fovea_kv_gen_result_t result;
  CHECK(!fovea_kv_stream_generate(h, &gen, &result) && result.stop_reason == FOVEA_KV_STOP_EOG &&
        result.n_tokens == 0 && result.query_wsig_dim == 2 && result.query_wsig[0] == 1);
  fovea_kv_gen_result_free(&result);
  m.eog = false;
  CHECK(!fovea_kv_stream_generate(h, &gen, &result) && result.stop_reason == FOVEA_KV_STOP_RING_LIMIT &&
        result.n_tokens == 1);
  fovea_kv_gen_result_free(&result);
  fovea_kv_close(h);
  return 0;
}

int main(void) {
  Mock m = {.gaze_mass = 0.75f};
  fovea_kv_config_t cfg;
  fovea_kv_config_default(&cfg);
  fovea_kv_t *h = NULL;
  fovea_kv_backend_v1_t table = {
      sizeof(table),
      1,
      FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_NOPE_DIMMER | FOVEA_KV_CAP_GAZE |
          FOVEA_KV_CAP_WSIG_TAP | FOVEA_KV_CAP_EARLY_ABORT |
          FOVEA_KV_CAP_ELASTIC_LOOPS,
      "mock",
      destroy,
      error,
      describe,
      tokenize,
      detokenize,
      encode,
      release,
      bytes,
      mount,
      unmount,
      clear,
      reset,
      forward,
      sample,
      gaze,
      wsig,
      NULL,
      NULL};
  CHECK(!signature_and_stream_contract(&table));
#define INVALID(change)                                                        \
  do {                                                                         \
    fovea_kv_backend_v1_t bad = table;                                         \
    bad.change;                                                                \
    CHECK(fovea_kv_create_with_backend(&bad, &m, &cfg, &h) ==                  \
          FOVEA_KV_ERR_INVALID_ARG);                                           \
    CHECK(!h && *fovea_kv_last_error(NULL) && !m.destroy);                     \
  } while (0)
  CHECK(fovea_kv_create_with_backend(NULL, &m, &cfg, &h) ==
        FOVEA_KV_ERR_INVALID_ARG);
  CHECK(fovea_kv_create_with_backend(&table, &m, NULL, &h) ==
        FOVEA_KV_ERR_INVALID_ARG);
  CHECK(fovea_kv_create_with_backend(&table, &m, &cfg, NULL) ==
        FOVEA_KV_ERR_INVALID_ARG);
  INVALID(struct_size = sizeof(size_t));
  INVALID(abi_version = 2);
  INVALID(name = NULL);
  INVALID(tokenize = NULL);
  INVALID(detokenize = NULL);
  INVALID(encode = NULL);
  INVALID(release_page = NULL);
  INVALID(mount = NULL);
  INVALID(unmount = NULL);
  INVALID(page_bytes = NULL);
  INVALID(clear = NULL);
  INVALID(forward = NULL);
  INVALID(reset = NULL);
  INVALID(sample = NULL);
  INVALID(describe = NULL);
  INVALID(gaze = NULL);
  INVALID(wsig = NULL);
  INVALID(capabilities |= FOVEA_KV_CAP_CKVP_WARM);
  INVALID(capabilities |= UINT64_C(1) << 63);
  INVALID(capabilities = 0);
  CHECK(!fovea_kv_create_with_backend(&table, &m, &cfg, &h));
  CHECK(!strcmp(fovea_kv_backend_name(h), "mock") &&
        fovea_kv_backend_caps(h) == table.capabilities);
  CHECK(!fovea_kv_pool_encode_page(h, "p", "x", NULL));
  CHECK(!fovea_kv_pool_set_state(h, "p", FOVEA_KV_PAGE_SHARP, 0));
  CHECK(!fovea_kv_pool_set_beta(h, "p", 1) && m.beta == 1);
  CHECK(fovea_kv_pool_set_beta(h, "p", NAN) == FOVEA_KV_ERR_INVALID_ARG);
  CHECK(fovea_kv_pool_set_beta(h, "p", INFINITY) == FOVEA_KV_ERR_INVALID_ARG);
  CHECK(fovea_kv_pool_set_beta(h, "p", -.1f) == FOVEA_KV_ERR_INVALID_ARG);
  CHECK(fovea_kv_pool_set_beta(h, "p", 3) == FOVEA_KV_ERR_IO && m.mount == 2);
  CHECK(!strcmp(fovea_kv_last_error(h), "mock diagnostic"));
  CHECK(fovea_kv_pool_set_state(h, "p", FOVEA_KV_PAGE_BOKEH, 1) ==
        FOVEA_KV_ERR_UNSUPPORTED);
  float mass = 0, vec[2];
  int32_t id = 1;
  CHECK(!fovea_kv_page_gaze(h, "p", 1, &mass) && mass == .75f);
  CHECK(!fovea_kv_read_wsig(h, &id, 1, 2, true, 4, vec, 2) && m.k == 4 &&
        m.abort && vec[0] == 2);
  CHECK(!fovea_kv_stream_begin(h, "x", NULL));
  fovea_kv_gen_cfg_t gen;
  fovea_kv_gen_cfg_default(&gen);
  gen.max_tokens = 1;
  fovea_kv_gen_result_t res = {0};
  CHECK(!fovea_kv_stream_generate(h, &gen, &res));
  CHECK(!strcmp(res.text, "x") && res.n_page_gaze == 1 &&
        res.page_gaze[0].raw_mass == .75);
  CHECK(res.query_wsig_dim == 2 && res.query_wsig[1] == 1);
  fovea_kv_gen_result_free(&res);
  CHECK(!fovea_kv_pool_set_state(h, "p", FOVEA_KV_PAGE_INACTIVE, 0) &&
        m.unmount == 1);
  size_t page_bytes;
  CHECK(!fovea_kv_pool_page_bytes(h, "p", &page_bytes) && page_bytes == 4);
  gen.max_tokens = 3;
  m.fail_after = 2;
  CHECK(fovea_kv_stream_generate(h, &gen, &res) == FOVEA_KV_ERR_IO);
  CHECK(m.sequence == 2 && res.text == NULL);
  CHECK(!fovea_kv_stream_reset(h));
  CHECK(!fovea_kv_forward_tokens(h, &id, 1, 3) && m.k == 3);
  unsigned clears = m.clear;
  CHECK(!fovea_kv_pool_clear(h) && m.clear == clears + 1 && m.release == 1);
  fovea_kv_close(h);
  CHECK(m.destroy == 1);
  table.capabilities &= ~FOVEA_KV_CAP_NOPE_DIMMER;
  CHECK(!fovea_kv_create_with_backend(&table, &m, &cfg, &h));
  CHECK(fovea_kv_pool_set_beta(h, "p", 0) == FOVEA_KV_ERR_UNSUPPORTED);
  fovea_kv_close(h);
  CHECK(m.destroy == 2);
  cfg.band1_max_slots = 2;
  cfg.n_ctx = 6;
  m.rope = true;
  table.capabilities |= FOVEA_KV_CAP_ROPE_BOKEH | FOVEA_KV_CAP_NOPE_DIMMER |
                        FOVEA_KV_CAP_CKVP_WARM;
  table.save_ckvp = unexpected_save;
  table.load_ckvp = unexpected_load;
  CHECK(!fovea_kv_create_with_backend(&table, &m, &cfg, &h));
  CHECK(!fovea_kv_pool_encode_page(h, "p", "x", NULL));
  CHECK(!fovea_kv_pool_encode_page(h, "q", "y", NULL));
  int failures = check_ids(h);
  failures += check_load(h);
  failures += check_span(h, &m);
  failures += check_gaze(h, &m);
  fovea_kv_close(h);
  return failures != 0;
}
