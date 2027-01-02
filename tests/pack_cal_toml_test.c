/* SPDX-License-Identifier: MIT
 * Strict C11 tests for <pack>.cal.toml load/save (zero <assert.h> / abort()).
 */
#define _POSIX_C_SOURCE 200809L

#include "fovea_kv.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);                  \
      return 1;                                                                \
    }                                                                          \
  } while (0)

static int write_raw(const char *path, const char *data, size_t len) {
  FILE *f = fopen(path, "wb");
  if (!f) return -1;
  const int ok = (fwrite(data, 1, len, f) == len);
  fclose(f);
  return ok ? 0 : -1;
}

int main(void) {
  char dir[] = "/tmp/fovea_pack_cal_XXXXXX";
  CHECK(mkdtemp(dir) != NULL);

  char path_a[256], path_b[256], path_link[256], path_fifo[256], path_bad[256];
  snprintf(path_a, sizeof(path_a), "%s/books30.cal.toml", dir);
  snprintf(path_b, sizeof(path_b), "%s/longmemeval_s.cal.toml", dir);
  snprintf(path_link, sizeof(path_link), "%s/link.cal.toml", dir);
  snprintf(path_fifo, sizeof(path_fifo), "%s/pipe.cal.toml", dir);
  snprintf(path_bad, sizeof(path_bad), "%s/bad.cal.toml", dir);

  const char *sha = "cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a";
  fovea_kv_pack_cal_t a = {0};
  strcpy(a.pack_id, "books30");
  strcpy(a.model_sha256, sha);
  a.tau_gaze = 0.1958;
  a.tau_delta_3_2 = 0.61;
  a.tau_wpk_mounted = 0.457859;
  a.tau_void = 0.478762;
  a.ema_alpha = 0.15;
  a.hub_lambda = 1.0;

  fovea_kv_pack_cal_t b = a;
  strcpy(b.pack_id, "longmemeval_s");
  b.tau_gaze = 0.2894;

  /* 1. Round-trip two distinct packs with different per-pack tau_gaze */
  CHECK(fovea_kv_save_pack_cal_toml(path_a, &a) == FOVEA_KV_OK);
  CHECK(fovea_kv_save_pack_cal_toml(path_b, &b) == FOVEA_KV_OK);

  fovea_kv_pack_cal_t ra = {0}, rb = {0};
  CHECK(fovea_kv_load_pack_cal_toml(path_a, &ra) == FOVEA_KV_OK);
  CHECK(fovea_kv_load_pack_cal_toml(path_b, &rb) == FOVEA_KV_OK);
  CHECK(strcmp(ra.pack_id, "books30") == 0 && ra.tau_gaze == 0.1958);
  CHECK(strcmp(rb.pack_id, "longmemeval_s") == 0 && rb.tau_gaze == 0.2894);
  CHECK(strcmp(ra.model_sha256, sha) == 0);
  CHECK(ra.tau_delta_3_2 == a.tau_delta_3_2);
  CHECK(ra.tau_wpk_mounted == a.tau_wpk_mounted);
  CHECK(ra.tau_void == a.tau_void);
  CHECK(ra.ema_alpha == a.ema_alpha);
  /* 1b. Representable IEEE-754 subnormal (DBL_TRUE_MIN) round-trips cleanly */
  fovea_kv_pack_cal_t sub = a;
  sub.tau_gaze = DBL_TRUE_MIN;
  CHECK(fovea_kv_save_pack_cal_toml(path_a, &sub) == FOVEA_KV_OK);
  fovea_kv_pack_cal_t rsub = {0};
  CHECK(fovea_kv_load_pack_cal_toml(path_a, &rsub) == FOVEA_KV_OK);
  CHECK(rsub.tau_gaze == DBL_TRUE_MIN);
  /* Restore a for symlink check below */
  CHECK(fovea_kv_save_pack_cal_toml(path_a, &a) == FOVEA_KV_OK);

  /* 2. Reject symlinks (load & save) and FIFOs (load) */
  CHECK(symlink(path_a, path_link) == 0);
  fovea_kv_pack_cal_t sentinel = {0};
  strcpy(sentinel.pack_id, "SENTINEL");
  sentinel.tau_gaze = 0.777;
  fovea_kv_pack_cal_t out = sentinel;
  CHECK(fovea_kv_load_pack_cal_toml(path_link, &out) == FOVEA_KV_ERR_IO);
  CHECK(strcmp(out.pack_id, "SENTINEL") == 0 && out.tau_gaze == 0.777);
  CHECK(fovea_kv_save_pack_cal_toml(path_link, &a) == FOVEA_KV_ERR_IO);

  CHECK(mkfifo(path_fifo, 0600) == 0);
  CHECK(fovea_kv_load_pack_cal_toml(path_fifo, &out) == FOVEA_KV_ERR_IO);
  CHECK(fovea_kv_save_pack_cal_toml(path_fifo, &a) == FOVEA_KV_ERR_IO);

  /* 3. Reject non-finite save inputs */
  fovea_kv_pack_cal_t bad_save = a;
  bad_save.tau_gaze = NAN;
  CHECK(fovea_kv_save_pack_cal_toml(path_bad, &bad_save) == FOVEA_KV_ERR_INVALID_ARG);
  bad_save = a;
  bad_save.ema_alpha = 0.0;
  CHECK(fovea_kv_save_pack_cal_toml(path_bad, &bad_save) == FOVEA_KV_ERR_INVALID_ARG);
  bad_save = a;
  bad_save.hub_lambda = -0.5;
  CHECK(fovea_kv_save_pack_cal_toml(path_bad, &bad_save) == FOVEA_KV_ERR_INVALID_ARG);
  bad_save = a;
  bad_save.model_sha256[0] = 'Z';
  CHECK(fovea_kv_save_pack_cal_toml(path_bad, &bad_save) == FOVEA_KV_ERR_INVALID_ARG);

  /* 4. Reject malformed/tampered TOML files atomically */
  const char *bad_docs[] = {
      /* Missing section */
      "pack_id = \"x\"\n",
      /* Unknown key */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 0.2\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\nextra = 1\n",
      /* NaN */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = nan\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* Inf */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = inf\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* Overflow */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 1e999\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* Out of range tau_gaze */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 1.5\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* Duplicate key */
      "[pack_calibration]\npack_id = \"x\"\npack_id = \"y\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 0.2\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* Missing key */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 0.2\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\n",
      /* Trailing garbage */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 0.2abc\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* Duplicate section */
      "[pack_calibration]\n[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 0.2\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* Leading zero integer */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 0.2\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 01\n",
      /* Negative leading zero */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 0.2\ntau_delta_3_2 = -01\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* Leading zero float */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 00.5\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* True underflow to 0.0 */
      "[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 1e-999\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
      /* Invalid UTF-8 in comment */
      "# bad comment \xff\xfe\n[pack_calibration]\npack_id = \"x\"\nmodel_sha256 = \"cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a\"\ntau_gaze = 0.2\ntau_delta_3_2 = 0.6\ntau_wpk_mounted = 0.4\ntau_void = 0.4\nema_alpha = 0.15\nhub_lambda = 1.0\n",
  };
  for (size_t i = 0; i < sizeof(bad_docs) / sizeof(bad_docs[0]); ++i) {
    CHECK(write_raw(path_bad, bad_docs[i], strlen(bad_docs[i])) == 0);
    out = sentinel;
    CHECK(fovea_kv_load_pack_cal_toml(path_bad, &out) == FOVEA_KV_ERR_CORRUPT);
    CHECK(strcmp(out.pack_id, "SENTINEL") == 0 && out.tau_gaze == 0.777);
  }
  /* Interior NUL byte */
  const char nul_doc[] = "[pack_calibration]\npack_id = \"a\0b\"\n";
  CHECK(write_raw(path_bad, nul_doc, sizeof(nul_doc) - 1) == 0);
  CHECK(fovea_kv_load_pack_cal_toml(path_bad, &out) == FOVEA_KV_ERR_CORRUPT);

  unlink(path_bad);
  unlink(path_fifo);
  unlink(path_link);
  unlink(path_b);
  unlink(path_a);
  rmdir(dir);
  printf("PASS pack_cal_toml_test\n");
  return 0;
}
