/* SPDX-License-Identifier: MIT */
/* Zero-dependency strict C11 TOML reader/writer for <pack>.cal.toml ([pack_calibration]).
 *
 * Security & correctness invariants:
 *   - Opens with O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC and requires S_ISREG.
 *   - Rejects symlinks, FIFOs, oversized files (> 64 KiB), interior NUL bytes,
 *     duplicate sections/keys, unknown keys, missing keys, non-finite floats,
 *     trailing garbage, and out-of-range values.
 *   - Leaves *out completely untouched on any failure.
 *   - Writes atomically via unique temp file (O_EXCL | O_NOFOLLOW) + fsync + rename.
 *   - Zero <assert.h>, abort(), or setrlimit().
 */
#define _POSIX_C_SOURCE 200809L

#include "fovea_kv.h"

#include <errno.h>
#include <fcntl.h>
#include <locale.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define FOVEA_CAL_TOML_MAX_BYTES 65536u

static _Atomic uint64_t g_cal_tmp_seq = 0u;

static bool is_valid_hex64(const char *s) {
    if (!s) return false;
    size_t i = 0u;
    for (; s[i] != '\0'; ++i) {
        const unsigned char c = (unsigned char)s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return i == 64u;
}

static bool is_valid_utf8_no_ctrl(const char *s, size_t max_len) {
    if (!s || s[0] == '\0') return false;
    size_t n = 0u;
    while (s[n] != '\0') {
        if (n + 1u >= max_len) return false;
        const unsigned char c = (unsigned char)s[n];
        if (c < 0x20u || c == 0x7Fu) return false;
        ++n;
    }
    size_t i = 0u;
    while (i < n) {
        const unsigned char c0 = (unsigned char)s[i];
        if (c0 <= 0x7Fu) {
            ++i;
        } else if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 1u >= n || (((unsigned char)s[i + 1u]) & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (c0 >= 0xE0u && c0 <= 0xEFu) {
            if (i + 2u >= n) return false;
            const unsigned char c1 = (unsigned char)s[i + 1u];
            const unsigned char c2 = (unsigned char)s[i + 2u];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            if (c0 == 0xE0u && c1 < 0xA0u) return false;
            if (c0 == 0xEDu && c1 >= 0xA0u) return false;
            i += 3u;
        } else if (c0 >= 0xF0u && c0 <= 0xF4u) {
            if (i + 3u >= n) return false;
            const unsigned char c1 = (unsigned char)s[i + 1u];
            const unsigned char c2 = (unsigned char)s[i + 2u];
            const unsigned char c3 = (unsigned char)s[i + 3u];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
            if (c0 == 0xF0u && c1 < 0x90u) return false;
            if (c0 == 0xF4u && c1 > 0x8Fu) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static bool validate_pack_cal(const fovea_kv_pack_cal_t *cal) {
    if (!cal) return false;
    /* Ensure both fixed char buffers are NUL-terminated inside bounds. */
    if (!memchr(cal->pack_id, '\0', sizeof(cal->pack_id))) return false;
    if (!memchr(cal->model_sha256, '\0', sizeof(cal->model_sha256))) return false;
    if (!is_valid_utf8_no_ctrl(cal->pack_id, sizeof(cal->pack_id))) return false;
    if (!is_valid_hex64(cal->model_sha256)) return false;
    if (!isfinite(cal->tau_gaze) || cal->tau_gaze < 0.0 || cal->tau_gaze > 1.0) return false;
    if (!isfinite(cal->tau_delta_3_2) || cal->tau_delta_3_2 < -2.0 || cal->tau_delta_3_2 > 2.0) return false;
    if (!isfinite(cal->tau_wpk_mounted) || cal->tau_wpk_mounted < -1.0 || cal->tau_wpk_mounted > 1.0) return false;
    if (!isfinite(cal->tau_void) || cal->tau_void < -1.0 || cal->tau_void > 1.0) return false;
    if (!isfinite(cal->ema_alpha) || cal->ema_alpha <= 0.0 || cal->ema_alpha > 1.0) return false;
    if (!isfinite(cal->hub_lambda) || cal->hub_lambda < 0.0 || cal->hub_lambda > 100.0) return false;
    return true;
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    return p;
}

static bool check_trailing_comment_or_ws(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p == end) return true;
    return *p == '#';
}

static bool parse_toml_basic_string(const char *p, const char *end, char *dst, size_t dst_cap) {
    if (p >= end || *p != '"') return false;
    ++p;
    size_t out_n = 0u;
    while (p < end && *p != '"') {
        unsigned char c = (unsigned char)*p++;
        if (c == '\\') {
            if (p >= end) return false;
            const char esc = *p++;
            if (esc == '"') c = '"';
            else if (esc == '\\') c = '\\';
            else return false; /* Reject control escapes (e.g. \n, \t, \u0000) in identifiers */
        } else if (c < 0x20u || c == 0x7Fu) {
            return false;
        }
        if (out_n + 1u >= dst_cap) return false;
        dst[out_n++] = (char)c;
    }
    if (p >= end || *p != '"') return false;
    ++p;
    dst[out_n] = '\0';
    return check_trailing_comment_or_ws(p, end);
}

static bool is_valid_utf8_doc(const char *s, size_t n) {
    size_t i = 0u;
    while (i < n) {
        const unsigned char c0 = (unsigned char)s[i];
        if (c0 < 0x20u && c0 != '\n' && c0 != '\r' && c0 != '\t') return false;
        if (c0 == 0x7Fu) return false;
        if (c0 <= 0x7Fu) {
            ++i;
        } else if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 1u >= n || (((unsigned char)s[i + 1u]) & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (c0 >= 0xE0u && c0 <= 0xEFu) {
            if (i + 2u >= n) return false;
            const unsigned char c1 = (unsigned char)s[i + 1u];
            const unsigned char c2 = (unsigned char)s[i + 2u];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            if (c0 == 0xE0u && c1 < 0xA0u) return false;
            if (c0 == 0xEDu && c1 >= 0xA0u) return false;
            i += 3u;
        } else if (c0 >= 0xF0u && c0 <= 0xF4u) {
            if (i + 3u >= n) return false;
            const unsigned char c1 = (unsigned char)s[i + 1u];
            const unsigned char c2 = (unsigned char)s[i + 2u];
            const unsigned char c3 = (unsigned char)s[i + 3u];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
            if (c0 == 0xF0u && c1 < 0x90u) return false;
            if (c0 == 0xF4u && c1 > 0x8Fu) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static bool parse_toml_strict_double(const char *p, const char *end, double *out_val) {
    p = skip_ws(p, end);
    if (p >= end) return false;
    const char *tok = p;
    while (p < end && *p != ' ' && *p != '\t' && *p != '#') ++p;
    const size_t len = (size_t)(p - tok);
    if (len == 0u || len >= 64u) return false;
    if (!check_trailing_comment_or_ws(p, end)) return false;

    /* Strict TOML numeric grammar: no NaN, Inf, hex, underscores, or leading zeros
     * (reject 01, -01, 00.5; allow 0, 0.5, -0.5, 0e0, representable subnormals). */
    size_t i = 0u;
    if (tok[i] == '+' || tok[i] == '-') ++i;
    size_t int_start = i;
    size_t int_digits = 0u;
    while (i < len && tok[i] >= '0' && tok[i] <= '9') { ++i; ++int_digits; }
    if (int_digits == 0u) return false;
    if (int_digits > 1u && tok[int_start] == '0') return false;
    if (i < len && tok[i] == '.') {
        ++i;
        size_t frac_digits = 0u;
        while (i < len && tok[i] >= '0' && tok[i] <= '9') { ++i; ++frac_digits; }
        if (frac_digits == 0u) return false;
    }
    if (i < len && (tok[i] == 'e' || tok[i] == 'E')) {
        ++i;
        if (i < len && (tok[i] == '+' || tok[i] == '-')) ++i;
        size_t exp_digits = 0u;
        while (i < len && tok[i] >= '0' && tok[i] <= '9') { ++i; ++exp_digits; }
        if (exp_digits == 0u) return false;
    }
    if (i != len) return false;

    char buf[64];
    memcpy(buf, tok, len);
    buf[len] = '\0';

    locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (!c_loc) return false;
    locale_t prev_loc = uselocale(c_loc);
    errno = 0;
    char *ep = NULL;
    const double v = strtod(buf, &ep);
    const int saved_errno = errno;
    uselocale(prev_loc);
    freelocale(c_loc);

    if (ep != buf + len || !isfinite(v)) return false;
    /* strtod_l sets ERANGE on representable subnormals (e.g. DBL_TRUE_MIN, nonzero)
     * as well as true underflow to 0.0; reject only true underflow/overflow. */
    if (saved_errno == ERANGE && v == 0.0) return false;
    *out_val = v;
    return true;
}

static bool write_all_fd(int fd, const uint8_t *data, size_t len) {
    size_t off = 0u;
    while (off < len) {
        const ssize_t n = write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += (size_t)n;
    }
    return true;
}

static void write_escaped_toml_str(FILE *dummy, const char *s, char *out, size_t cap, size_t *pos) {
    (void)dummy;
    for (size_t i = 0u; s[i] != '\0' && *pos + 2u < cap; ++i) {
        if (s[i] == '"' || s[i] == '\\') {
            out[(*pos)++] = '\\';
        }
        out[(*pos)++] = s[i];
    }
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_load_pack_cal_toml(const char *path, fovea_kv_pack_cal_t *out) {
    if (!path || path[0] == '\0' || !out) return FOVEA_KV_ERR_INVALID_ARG;

    const int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return FOVEA_KV_ERR_IO;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return FOVEA_KV_ERR_IO;
    }
    if (st.st_size <= 0 || (uint64_t)st.st_size > FOVEA_CAL_TOML_MAX_BYTES) {
        close(fd);
        return FOVEA_KV_ERR_CORRUPT;
    }
    const size_t fsz = (size_t)st.st_size;
    char *buf = (char *)malloc(fsz + 1u);
    if (!buf) {
        close(fd);
        return FOVEA_KV_ERR_OOM;
    }
    size_t off = 0u;
    while (off < fsz) {
        const ssize_t n = pread(fd, buf + off, fsz - off, (off_t)off);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            return FOVEA_KV_ERR_IO;
        }
        if (n == 0) break;
        off += (size_t)n;
    }
    uint8_t extra = 0u;
    ssize_t tail;
    do { tail = pread(fd, &extra, 1u, (off_t)off); } while (tail < 0 && errno == EINTR);
    close(fd);
    if (tail != 0 || off != fsz) {
        free(buf);
        return FOVEA_KV_ERR_IO;
    }
    if (memchr(buf, '\0', fsz) != NULL || !is_valid_utf8_doc(buf, fsz)) {
        free(buf);
        return FOVEA_KV_ERR_CORRUPT;
    }
    buf[fsz] = '\0';

    fovea_kv_pack_cal_t parsed;
    memset(&parsed, 0, sizeof(parsed));
    bool in_section = false;
    bool saw_section = false;
    uint32_t seen_mask = 0u;
    const uint32_t kAllKeys = (1u << 8) - 1u;

    const char *p = buf;
    const char *end = buf + fsz;
    bool ok = true;
    while (p < end && ok) {
        const char *eol = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *line_end = eol ? eol : end;
        const char *le = line_end;
        if (le > p && le[-1] == '\r') --le;

        const char *s = skip_ws(p, le);
        p = eol ? (eol + 1) : end;
        if (s == le || *s == '#') continue;

        if (*s == '[') {
            if (saw_section) { ok = false; break; }
            ++s;
            s = skip_ws(s, le);
            const char *name_end = s;
            while (name_end < le && *name_end != ']' && *name_end != ' ' && *name_end != '\t') ++name_end;
            const size_t nlen = (size_t)(name_end - s);
            const char *after = skip_ws(name_end, le);
            if (nlen != 16u || memcmp(s, "pack_calibration", 16u) != 0 ||
                after >= le || *after != ']' || !check_trailing_comment_or_ws(after + 1, le)) {
                ok = false;
                break;
            }
            in_section = true;
            saw_section = true;
            continue;
        }
        if (!in_section) { ok = false; break; }

        const char *key_start = s;
        while (s < le && ((*s >= 'a' && *s <= 'z') || (*s >= '0' && *s <= '9') || *s == '_')) ++s;
        const size_t klen = (size_t)(s - key_start);
        s = skip_ws(s, le);
        if (klen == 0u || s >= le || *s != '=') { ok = false; break; }
        s = skip_ws(s + 1, le);

        if (klen == 7u && memcmp(key_start, "pack_id", 7u) == 0) {
            if (seen_mask & (1u << 0)) { ok = false; break; }
            ok = parse_toml_basic_string(s, le, parsed.pack_id, sizeof(parsed.pack_id));
            seen_mask |= (1u << 0);
        } else if (klen == 12u && memcmp(key_start, "model_sha256", 12u) == 0) {
            if (seen_mask & (1u << 1)) { ok = false; break; }
            ok = parse_toml_basic_string(s, le, parsed.model_sha256, sizeof(parsed.model_sha256));
            seen_mask |= (1u << 1);
        } else if (klen == 8u && memcmp(key_start, "tau_gaze", 8u) == 0) {
            if (seen_mask & (1u << 2)) { ok = false; break; }
            ok = parse_toml_strict_double(s, le, &parsed.tau_gaze);
            seen_mask |= (1u << 2);
        } else if (klen == 13u && memcmp(key_start, "tau_delta_3_2", 13u) == 0) {
            if (seen_mask & (1u << 3)) { ok = false; break; }
            ok = parse_toml_strict_double(s, le, &parsed.tau_delta_3_2);
            seen_mask |= (1u << 3);
        } else if (klen == 15u && memcmp(key_start, "tau_wpk_mounted", 15u) == 0) {
            if (seen_mask & (1u << 4)) { ok = false; break; }
            ok = parse_toml_strict_double(s, le, &parsed.tau_wpk_mounted);
            seen_mask |= (1u << 4);
        } else if (klen == 8u && memcmp(key_start, "tau_void", 8u) == 0) {
            if (seen_mask & (1u << 5)) { ok = false; break; }
            ok = parse_toml_strict_double(s, le, &parsed.tau_void);
            seen_mask |= (1u << 5);
        } else if (klen == 9u && memcmp(key_start, "ema_alpha", 9u) == 0) {
            if (seen_mask & (1u << 6)) { ok = false; break; }
            ok = parse_toml_strict_double(s, le, &parsed.ema_alpha);
            seen_mask |= (1u << 6);
        } else if (klen == 10u && memcmp(key_start, "hub_lambda", 10u) == 0) {
            if (seen_mask & (1u << 7)) { ok = false; break; }
            ok = parse_toml_strict_double(s, le, &parsed.hub_lambda);
            seen_mask |= (1u << 7);
        } else {
            ok = false;
            break;
        }
    }
    free(buf);

    if (!ok || !saw_section || seen_mask != kAllKeys || !validate_pack_cal(&parsed)) {
        return FOVEA_KV_ERR_CORRUPT;
    }
    *out = parsed;
    return FOVEA_KV_OK;
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_save_pack_cal_toml(const char *path, const fovea_kv_pack_cal_t *cal) {
    if (!path || path[0] == '\0' || !cal) return FOVEA_KV_ERR_INVALID_ARG;
    if (!validate_pack_cal(cal)) return FOVEA_KV_ERR_INVALID_ARG;

    struct stat existing;
    if (lstat(path, &existing) == 0 && !S_ISREG(existing.st_mode)) {
        return FOVEA_KV_ERR_IO;
    }

    char esc_pack[FOVEA_KV_PACK_ID_MAX * 2u];
    size_t esc_pos = 0u;
    write_escaped_toml_str(NULL, cal->pack_id, esc_pack, sizeof(esc_pack), &esc_pos);
    esc_pack[esc_pos] = '\0';

    char content[2048];
    locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (!c_loc) return FOVEA_KV_ERR_INTERNAL;
    locale_t prev_loc = uselocale(c_loc);
    const int written = snprintf(
        content, sizeof(content),
        "[pack_calibration]\n"
        "pack_id = \"%s\"\n"
        "model_sha256 = \"%s\"\n"
        "tau_gaze = %.17g\n"
        "tau_delta_3_2 = %.17g\n"
        "tau_wpk_mounted = %.17g\n"
        "tau_void = %.17g\n"
        "ema_alpha = %.17g\n"
        "hub_lambda = %.17g\n",
        esc_pack,
        cal->model_sha256,
        cal->tau_gaze,
        cal->tau_delta_3_2,
        cal->tau_wpk_mounted,
        cal->tau_void,
        cal->ema_alpha,
        cal->hub_lambda);
    uselocale(prev_loc);
    freelocale(c_loc);
    if (written <= 0 || (size_t)written >= sizeof(content)) {
        return FOVEA_KV_ERR_INTERNAL;
    }

    const size_t path_len = strlen(path);
    const size_t tmp_cap = path_len + 64u;
    char *tmp_path = (char *)malloc(tmp_cap);
    if (!tmp_path) return FOVEA_KV_ERR_OOM;

    int fd = -1;
    for (int attempt = 0; attempt < 16; ++attempt) {
        const uint64_t seq = atomic_fetch_add_explicit(&g_cal_tmp_seq, 1u, memory_order_relaxed);
        const int tn = snprintf(tmp_path, tmp_cap, "%s.tmp.%ld.%llu",
                                path, (long)getpid(), (unsigned long long)seq);
        if (tn <= 0 || (size_t)tn >= tmp_cap) {
            free(tmp_path);
            return FOVEA_KV_ERR_INTERNAL;
        }
        fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0644);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            free(tmp_path);
            return FOVEA_KV_ERR_IO;
        }
    }
    if (fd < 0) {
        free(tmp_path);
        return FOVEA_KV_ERR_IO;
    }
    const bool ok_w = write_all_fd(fd, (const uint8_t *)content, (size_t)written);
    const int fs_rc = ok_w ? fsync(fd) : -1;
    const int cl_rc = close(fd);
    if (!ok_w || fs_rc != 0 || cl_rc != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return FOVEA_KV_ERR_IO;
    }
    if (rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return FOVEA_KV_ERR_IO;
    }
    free(tmp_path);
    return FOVEA_KV_OK;
}
