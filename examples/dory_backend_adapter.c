// SPDX-License-Identifier: MIT
#include "dory_backend_adapter.h"
#include <dlfcn.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Mirror the public Dory C ABI locally so the example needs no engine SDK. */
typedef struct dory_engine Engine;
typedef struct dory_page Page;
typedef enum { CPU, CUDA } Device;
typedef enum { LAST_LOOP, PER_LOOP } Cache;
typedef struct {
  int32_t k;
  Cache cache;
  int32_t abort;
  uint64_t layers;
  uint32_t visits;
} Options;
typedef void (*Tap)(void *, int, int, size_t, const float *, size_t);
typedef struct {
  void *lib;
  Engine *engine;
  int running;
  int loops;
  Engine *(*load)(const char *, Device);
  void (*free_engine)(Engine *);
  const char *(*error)(void);
  int (*tokens)(Engine *, const char *, size_t, int, int32_t *, size_t);
  int (*piece)(Engine *, int32_t, char *, size_t);
  void (*reset)(Engine *);
  int (*forward)(Engine *, const int32_t *, size_t, const Options *, Tap,
                 void *, float *, size_t);
  int32_t (*sample)(const float *, size_t);
  Page *(*encode)(Engine *, const int32_t *, size_t, size_t, int);
  void (*release)(Page *);
  size_t (*bytes)(const Page *);
  int (*mount)(Engine *, const Page *, float);
  int (*unmount)(Engine *, const Page *);
  void (*clear)(Engine *);
  float (*gaze)(const Engine *, const Page *, int);
} Adapter;
typedef fovea_kv_status_t Status;
static Status checked(int rc) {
  return rc < 0 ? FOVEA_KV_ERR_INVALID_ARG : FOVEA_KV_OK;
}
static void destroy(void *ctx) {
  Adapter *a = ctx;
  if (a->engine)
    a->free_engine(a->engine);
  if (a->lib)
    dlclose(a->lib);
  free(a);
}
static const char *last_error(void *ctx) { return ((Adapter *)ctx)->error(); }
/* The bare-metal v1 ABI exposes no architecture descriptor. This example
 * targets the Dory 2.0 4B weights, vocabulary and global attention layout. */
static Status describe(void *ctx, fovea_kv_model_info_t *m,
                       fovea_kv_arch_info_t *arch) {
  (void)ctx;
  *m = (fovea_kv_model_info_t){.n_layer = 52,
                               .n_embd = 3072,
                               .n_head = 24,
                               .n_head_kv = 8,
                               .vocab_size = 131072,
                               .resolved_gaze_layer = 26,
                               .resolved_wsig_layer = 12,
                               .model_load_count = 1};
  *arch = (fovea_kv_arch_info_t){
      .arch_kind = FOVEA_KV_HYBRID_RECURRENT_NOPE,
      .n_layer = 52,
      .n_global_attn_layers = 6,
      .is_hybrid = true,
      .is_nope = true,
      .kv_bytes_per_token = 24576,
      .global_attn_mask = {(UINT64_C(1) << 5) | (UINT64_C(1) << 12) |
                           (UINT64_C(1) << 19) | (UINT64_C(1) << 26) |
                           (UINT64_C(1) << 33) | (UINT64_C(1) << 42)}};
  return FOVEA_KV_OK;
}
static Status tokenize(void *ctx, const char *text, bool special, int32_t *ids,
                       size_t cap, size_t *n) {
  Adapter *a = ctx;
  (void)special; /* Dory parses template delimiters and adds no BOS. */
  int rc = a->tokens(a->engine, text, strlen(text), 1, ids, cap);
  if (rc >= 0)
    *n = (size_t)rc;
  return checked(rc);
}
static Status detokenize(void *ctx, const int32_t *ids, size_t n, char *text,
                         size_t cap, size_t *len) {
  Adapter *a = ctx;
  size_t used = 0;
  for (size_t i = 0; i < n; ++i) {
    int rc = a->piece(a->engine, ids[i], NULL, 0);
    if (rc < 0 || SIZE_MAX - used <= (size_t)rc)
      return FOVEA_KV_ERR_INVALID_ARG;
    if (text) {
      if (used + (size_t)rc >= cap)
        return FOVEA_KV_ERR_BUFFER_TOO_SMALL;
      if (a->piece(a->engine, ids[i], text + used, cap - used) != rc)
        return FOVEA_KV_ERR_INTERNAL;
    }
    used += (size_t)rc;
  }
  if (text && used >= cap)
    return FOVEA_KV_ERR_BUFFER_TOO_SMALL;
  if (text)
    text[used] = 0;
  *len = used;
  return FOVEA_KV_OK;
}
static Status encode(void *ctx, const int32_t *ids, size_t n, size_t prefix,
                     void **page) {
  Adapter *a = ctx;
  *page = a->encode(a->engine, ids, n, prefix, a->loops);
  return *page ? FOVEA_KV_OK : FOVEA_KV_ERR_INTERNAL;
}
static void release(void *ctx, void *page) { ((Adapter *)ctx)->release(page); }
static size_t bytes(void *ctx, const void *page) {
  return ((Adapter *)ctx)->bytes(page);
}
static Status mount(void *ctx, void *page, int32_t delta, float beta) {
  Adapter *a = ctx;
  return delta ? FOVEA_KV_ERR_UNSUPPORTED
               : checked(a->mount(a->engine, page, beta));
}
static Status unmount(void *ctx, void *page) {
  Adapter *a = ctx;
  return checked(a->unmount(a->engine, page));
}
static Status clear(void *ctx) {
  Adapter *a = ctx;
  a->clear(a->engine);
  return FOVEA_KV_OK;
}
static Status reset(void *ctx) {
  Adapter *a = ctx;
  a->reset(a->engine);
  a->running = 0;
  return FOVEA_KV_OK;
}
static void copy_hidden(void *out, int layer, int loop, size_t pos,
                        const float *hidden, size_t width) {
  (void)layer;
  (void)loop;
  (void)pos;
  if (width == 3072)
    memcpy(out, hidden, width * sizeof(float));
}
static Status forward(void *ctx, const int32_t *ids, size_t n, uint32_t k,
                      float *out, size_t width, int32_t layer, float *hidden,
                      size_t hidden_width) {
  Adapter *a = ctx;
  if (hidden && (layer < 0 || layer >= 52 || hidden_width != 3072))
    return FOVEA_KV_ERR_INVALID_ARG;
  Options opt = {(int32_t)k, LAST_LOOP, -1, hidden ? UINT64_C(1) << layer : 0,
                 1};
  Status st = checked(a->forward(a->engine, ids, n, &opt,
                                 hidden ? copy_hidden : NULL, hidden, out, width));
  if (st == FOVEA_KV_OK) a->running = 1;
  return st;
}
static Status sample(void *ctx, const float *logits, size_t width,
                     int32_t *token) {
  *token = ((Adapter *)ctx)->sample(logits, width);
  if (*token == 11) {
    *token = -1;
    return FOVEA_KV_OK;
  }
  return checked(*token);
}
static Status gaze(void *ctx, const void *page, uint32_t layer, float *mass) {
  Adapter *a = ctx;
  *mass = a->gaze(a->engine, page, (int)layer);
  return isfinite(*mass) && *mass >= 0 ? FOVEA_KV_OK : FOVEA_KV_ERR_INVALID_ARG;
}
typedef struct {
  float *out;
  size_t width;
  size_t visits;
} Capture;
static void capture(void *user, int layer, int loop, size_t pos, const float *v,
                    size_t width) {
  (void)layer;
  (void)loop;
  (void)pos;
  Capture *c = user;
  if (width != c->width)
    return;
  for (size_t i = 0; i < width; ++i)
    c->out[i] += v[i];
  ++c->visits;
}
static Status wsig(void *ctx, const int32_t *ids, size_t n, uint32_t layer,
                   bool early, uint32_t k, float *out, size_t width) {
  Adapter *a = ctx;
  if (a->running)
    return FOVEA_KV_ERR_UNSUPPORTED;
  if (layer >= 52 || k < 1 || k > 4 || width != 3072)
    return FOVEA_KV_ERR_INVALID_ARG;
  Options opt = {(int32_t)k, LAST_LOOP, early ? (int32_t)layer : -1,
                 UINT64_C(1) << layer, 1};
  float *logits = early ? NULL : malloc(131072 * sizeof(float));
  if (!early && !logits)
    return FOVEA_KV_ERR_OOM;
  memset(out, 0, width * sizeof(float));
  Capture c = {out, width, 0};
  int rc = a->forward(a->engine, ids, n, &opt, capture, &c, logits,
                      early ? 0 : 131072);
  free(logits);
  a->reset(a->engine);
  if (rc || !c.visits)
    return FOVEA_KV_ERR_INTERNAL;
  for (size_t i = 0; i < width; ++i)
    out[i] /= (float)c.visits;
  return FOVEA_KV_OK;
}
int dory_adapter_open_loops(const char *library, const char *gguf, int loops,
                      fovea_kv_backend_v1_t *table, void **ctx) {
  if (!library || !gguf || !ctx || !table || loops < 1 || loops > 4)
    return -1;
  *ctx = NULL;
  Adapter *a = calloc(1, sizeof(*a));
  if (!a)
    return -1;
  a->loops = loops;
  a->lib = dlopen(library, RTLD_NOW | RTLD_LOCAL);
  if (!a->lib)
    goto fail;
#define LOAD(field, symbol)                                                    \
  do {                                                                         \
    void *p = dlsym(a->lib, "dory_" #symbol);                                  \
    if (!p)                                                                    \
      goto fail;                                                               \
    _Static_assert(sizeof(p) == sizeof(a->field),                              \
                   "POSIX function pointer size");                             \
    memcpy(&a->field, &p, sizeof(p));                                          \
  } while (0)
  LOAD(load, load);
  LOAD(free_engine, free);
  LOAD(error, last_error);
  LOAD(tokens, tokenize);
  LOAD(piece, token_to_piece);
  LOAD(reset, reset);
  LOAD(forward, forward_tokens);
  LOAD(sample, sample_greedy);
  LOAD(encode, encode_page_with_prefix);
  LOAD(release, page_free);
  LOAD(bytes, page_bytes);
  LOAD(mount, mount_page);
  LOAD(unmount, unmount_page);
  LOAD(clear, clear_pages);
  LOAD(gaze, get_band1_gaze);
#undef LOAD
  a->engine = a->load(gguf, CPU);
  if (!a->engine)
    goto fail;
  *table = (fovea_kv_backend_v1_t){
      sizeof(*table),
      FOVEA_KV_BACKEND_ABI_V1,
      FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_NOPE_DIMMER | FOVEA_KV_CAP_GAZE |
          FOVEA_KV_CAP_WSIG_TAP | FOVEA_KV_CAP_EARLY_ABORT |
          FOVEA_KV_CAP_ELASTIC_LOOPS | FOVEA_KV_CAP_RECURRENT_ISOLATED,
      "Dory CPU",
      destroy,
      last_error,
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
  *ctx = a;
  return 0;
fail:
  destroy(a);
  return -1;
}

int dory_adapter_open(const char *library, const char *gguf,
                      fovea_kv_backend_v1_t *table, void **ctx) {
  return dory_adapter_open_loops(library, gguf, 1, table, ctx);
}
