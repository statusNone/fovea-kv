/* SPDX-License-Identifier: MIT */
/* fovea_kv_core.cpp — Standalone Model-Agnostic C++20 3-Band KV-Cache Feed Driver.
 *
 * Clean shared-library implementation behind include/fovea_kv.h:
 * - Zero app logic (no domain prompts, no DSL, no eval hacks).
 * - Full C ABI exception firewall across every exported entry point and ggml callback.
 * - Non-allocating error reporting (fixed char[512] buffer) and atomic gen_result construction.
 * - Direct seq-0 hollow-gap RoPE Bokeh decode preserving full prefix attention on Token 0.
 * - Overflow-safe CKVP0001 length checks + content-bound model identity fingerprint.
 * - Enforced band2_ring_cap across stream_begin, stream_append, and stream_generate.
 * - Atomic staging_seq encode/load preserving existing pages & LRU victims on any failure.
 */

#include "fovea_kv.h"
#include "calibration_internal.h"
#include "fovea_compass_internal.h"

#include "llama.h"
#include <memory>
#include <stdexcept>
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <exception>
#include <fcntl.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

static constexpr llama_seq_id POOL_SEQ_FIRST = 2;
static constexpr uint32_t MAX_POOL_SLOTS_HARD = 30u;
static constexpr uint32_t MAX_N_CTX_HARD = 1048576u;
static constexpr uint32_t MAX_HUD_SPANS = 64u;
static constexpr size_t CKVP_MAX_FILE_BYTES = 512u * 1024u * 1024u;
static constexpr char CKVP_MAGIC[8] = {'C', 'K', 'V', 'P', '0', '0', '0', '1'};
static constexpr uint32_t CKVP_VERSION = 1u;
static constexpr size_t CKVP_FIXED_META_BYTES = 136u;
static constexpr size_t MODEL_FP_CHUNK_BYTES = 4u * 1024u * 1024u; /* 4 MiB streaming full-file SHA-256 */

static constexpr char EPLH_MAGIC[8] = {'E', 'P', 'L', 'H', '0', '0', '0', '1'};
static constexpr uint32_t EPLH_VERSION = 1u;
static constexpr uint32_t EPLH_DTYPE_F32 = 0u;
static constexpr uint32_t EPLH_DTYPE_F16 = 1u;
static constexpr uint32_t EPLH_NORM_LAYERNORM = 1u;
static constexpr uint32_t EPLH_NORM_RMSNORM = 2u;
static constexpr uint32_t EPLH_D_OUT = 5u;
static constexpr uint32_t EPLH_HEADER_BYTES = 96u;
static constexpr uint32_t EPLH_MAX_D_HID = 1024u;
static constexpr uint64_t EPLH_MAX_FILE_BYTES = 16ULL * 1024ULL * 1024ULL;
static constexpr double EPLH_NORM_EPS = 1e-5;

static void quiet_llama_log(enum ggml_log_level level, const char *text, void *user_data) {
    (void)user_data;
    if (level == GGML_LOG_LEVEL_ERROR && text) {
        std::fputs(text, stderr);
    }
}

static double now_ms() noexcept {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

static double now_us() noexcept {
    return std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

static int32_t count_open_nvidia_fds() noexcept {
    int32_t count = 0;
    DIR *d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    struct dirent *ent = nullptr;
    while ((ent = ::readdir(d)) != nullptr) {
        if (ent->d_name[0] == '.') continue;
        char link_path[128];
        const int ln = std::snprintf(link_path, sizeof(link_path), "/proc/self/fd/%s", ent->d_name);
        if (ln <= 0 || static_cast<size_t>(ln) >= sizeof(link_path)) continue;
        char target[512];
        const ssize_t n = ::readlink(link_path, target, sizeof(target) - 1u);
        if (n > 0) {
            target[n] = '\0';
            if (std::strstr(target, "/dev/nvidia") != nullptr ||
                std::strstr(target, "nvidia") != nullptr) {
                ++count;
            }
        }
    }
    ::closedir(d);
    return count;
}

static void write_err_buf_cstr(char *err_buf, size_t err_cap, const char *msg) noexcept {
    if (!err_buf || err_cap == 0u) return;
    if (!msg) { err_buf[0] = '\0'; return; }
    (void)std::snprintf(err_buf, err_cap, "%s", msg);
}

static char *dup_cstr(const std::string &s) noexcept {
    char *p = static_cast<char *>(std::malloc(s.size() + 1u));
    if (!p) return nullptr;
    if (!s.empty()) std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

/* ---------------- Little-Endian / CRC32 / SHA-256 / Atomic File I/O ---------------- */

static void put_u32_le(uint8_t *p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static void put_u64_le(uint8_t *p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

static void put_f32_le(uint8_t *p, float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    put_u32_le(p, u);
}

static uint16_t get_u16_le(const uint8_t *p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

static uint32_t get_u32_le(const uint8_t *p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

static uint64_t get_u64_le(const uint8_t *p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (static_cast<uint64_t>(p[i]) << (8 * i));
    return v;
}

static float get_f32_le(const uint8_t *p) noexcept {
    const uint32_t u = get_u32_le(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static uint32_t crc32_ieee(const uint8_t *data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = (crc & 1u) ? 0xEDB88320u : 0u;
            crc = (crc >> 1) ^ mask;
        }
    }
    return ~crc;
}

static bool sha256_buf(const uint8_t *data, size_t len, uint8_t out[32]) noexcept {
    unsigned int out_len = 0;
    return EVP_Digest(data, len, out, &out_len, EVP_sha256(), nullptr) == 1 && out_len == 32u;
}

static bool sha256_two(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen, uint8_t out[32]) noexcept {
    EVP_MD_CTX *m = EVP_MD_CTX_new();
    if (!m) return false;
    unsigned int out_len = 0;
    const bool ok = (EVP_DigestInit_ex(m, EVP_sha256(), nullptr) == 1) &&
                    (alen == 0u || EVP_DigestUpdate(m, a, alen) == 1) &&
                    (blen == 0u || EVP_DigestUpdate(m, b, blen) == 1) &&
                    (EVP_DigestFinal_ex(m, out, &out_len) == 1) &&
                    (out_len == 32u);
    EVP_MD_CTX_free(m);
    return ok;
}

static bool sha256_three(const uint8_t *a, size_t alen,
                         const uint8_t *b, size_t blen,
                         const uint8_t *c, size_t clen,
                         uint8_t out[32]) noexcept {
    EVP_MD_CTX *m = EVP_MD_CTX_new();
    if (!m) return false;
    unsigned int out_len = 0;
    const bool ok = (EVP_DigestInit_ex(m, EVP_sha256(), nullptr) == 1) &&
                    (alen == 0u || EVP_DigestUpdate(m, a, alen) == 1) &&
                    (blen == 0u || EVP_DigestUpdate(m, b, blen) == 1) &&
                    (clen == 0u || EVP_DigestUpdate(m, c, clen) == 1) &&
                    (EVP_DigestFinal_ex(m, out, &out_len) == 1) &&
                    (out_len == 32u);
    EVP_MD_CTX_free(m);
    return ok;
}

static void hex_encode_fixed(const uint8_t *data, size_t len, char *dst, size_t cap) noexcept {
    static const char kHex[] = "0123456789abcdef";
    if (!dst || cap == 0u) return;
    size_t pos = 0u;
    for (size_t i = 0; i < len && pos + 2u < cap; ++i) {
        dst[pos++] = kHex[(data[i] >> 4) & 0xFu];
        dst[pos++] = kHex[data[i] & 0xFu];
    }
    dst[pos] = '\0';
}

static bool is_valid_utf8_bytes(const char *data, size_t n) noexcept {
    size_t i = 0;
    while (i < n) {
        const unsigned char c0 = static_cast<unsigned char>(data[i]);
        if (c0 <= 0x7Fu) {
            ++i;
        } else if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 1u >= n || (static_cast<unsigned char>(data[i + 1u]) & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (c0 >= 0xE0u && c0 <= 0xEFu) {
            if (i + 2u >= n) return false;
            const unsigned char c1 = static_cast<unsigned char>(data[i + 1u]);
            const unsigned char c2 = static_cast<unsigned char>(data[i + 2u]);
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            if (c0 == 0xE0u && c1 < 0xA0u) return false;
            if (c0 == 0xEDu && c1 >= 0xA0u) return false;
            i += 3u;
        } else if (c0 >= 0xF0u && c0 <= 0xF4u) {
            if (i + 3u >= n) return false;
            const unsigned char c1 = static_cast<unsigned char>(data[i + 1u]);
            const unsigned char c2 = static_cast<unsigned char>(data[i + 2u]);
            const unsigned char c3 = static_cast<unsigned char>(data[i + 3u]);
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

static bool is_valid_utf8(const std::string &s) noexcept {
    return is_valid_utf8_bytes(s.data(), s.size());
}

static void append_utf8_cp(std::string &out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

static std::string drain_complete_utf8(std::string &pending, bool flush_incomplete) {
    std::string out;
    const size_t n = pending.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c0 = static_cast<unsigned char>(pending[i]);
        if (c0 <= 0x7Fu) {
            out.push_back(static_cast<char>(c0));
            ++i;
            continue;
        }
        size_t need = 0;
        if (c0 >= 0xC2u && c0 <= 0xDFu) need = 2u;
        else if (c0 >= 0xE0u && c0 <= 0xEFu) need = 3u;
        else if (c0 >= 0xF0u && c0 <= 0xF4u) need = 4u;
        else {
            append_utf8_cp(out, 0xFFFDu);
            ++i;
            continue;
        }
        if (i + need > n) {
            size_t cont = 1u;
            while (i + cont < n && (static_cast<unsigned char>(pending[i + cont]) & 0xC0u) == 0x80u) ++cont;
            if (i + cont == n && !flush_incomplete) break;
            append_utf8_cp(out, 0xFFFDu);
            i += cont;
            continue;
        }
        const std::string seq = pending.substr(i, need);
        if (is_valid_utf8(seq)) {
            out += seq;
            i += need;
        } else {
            append_utf8_cp(out, 0xFFFDu);
            ++i;
        }
    }
    pending.erase(0, i);
    return out;
}

static bool write_all_fd(int fd, const uint8_t *data, size_t len) noexcept {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

static bool atomic_write_file_strict(const std::string &path, const uint8_t *data, size_t len, std::string &err) {
    static std::atomic<uint64_t> g_tmp_seq{0u};
    int fd = -1;
    std::string tmp;
    for (int attempt = 0; attempt < 16; ++attempt) {
        const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
        tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." + std::to_string(seq);
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0644);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            err = "open(" + tmp + ") failed: " + std::strerror(errno);
            return false;
        }
    }
    if (fd < 0) {
        err = "open(" + tmp + ") failed: could not allocate unique temp file";
        return false;
    }
    const bool ok_w = write_all_fd(fd, data, len);
    const int fs_rc = ok_w ? ::fsync(fd) : -1;
    const int cl_rc = ::close(fd);
    if (!ok_w || fs_rc != 0 || cl_rc != 0) {
        ::unlink(tmp.c_str());
        err = "write/fsync/close failed for " + tmp;
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        err = "rename failed for " + path;
        return false;
    }
    return true;
}

static bool ensure_regular_file_nonblock(const char *path, std::string &err) {
    if (!path || path[0] == '\0') {
        err = "empty file path";
        return false;
    }
    const int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        err = std::string("open(") + path + ") failed: " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    const bool ok = (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode));
    ::close(fd);
    if (!ok) {
        err = std::string("not a regular file: ") + path;
        return false;
    }
    return true;
}

static bool validate_page_id(const char *page_id, const char *&out_reason) noexcept {
    if (!page_id || page_id[0] == '\0') {
        out_reason = "page_id must be non-empty";
        return false;
    }
    bool any_non_ws = false;
    size_t n = 0u;
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(page_id); *p != 0u; ++p, ++n) {
        const unsigned char c = *p;
        if (c < 0x20u || c == 0x7Fu) {
            out_reason = "page_id must not contain ASCII control characters";
            return false;
        }
        if (c != ' ') any_non_ws = true;
    }
    if (!any_non_ws) {
        out_reason = "page_id must not be whitespace-only";
        return false;
    }
    if (!is_valid_utf8_bytes(page_id, n)) {
        out_reason = "invalid UTF-8 in page_id";
        return false;
    }
    return true;
}

static bool read_file_strict(const std::string &path, size_t max_bytes, std::vector<uint8_t> &out,
                             std::string &err, int extra_flags = 0, bool descriptor_path = false) {
    out.clear();
    int fd = -1;
    constexpr std::string_view prefix = "/proc/self/fd/";
    if (descriptor_path && path.starts_with(prefix) && path.find('/', prefix.size()) == std::string::npos) {
        const auto *first = path.data() + prefix.size();
        const auto *end = path.data() + path.size();
        unsigned number = 0;
        const auto parsed = std::from_chars(first, end, number);
        if (parsed.ec == std::errc{} && parsed.ptr == end && number <= INT_MAX &&
            (end - first == 1 || *first != '0'))
            fd = ::fcntl(static_cast<int>(number), F_DUPFD_CLOEXEC, 0);
        if (fd < 0) { err = "invalid descriptor path"; return false; }
    } else {
        fd = ::open(path.c_str(), O_RDONLY | extra_flags | O_NONBLOCK | O_CLOEXEC);
    }
    if (fd < 0) {
        err = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "not a regular file: " + path;
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    if (fsz == 0u || fsz > max_bytes) {
        ::close(fd);
        err = "file size out of bounds: " + path;
        return false;
    }
    try { out.resize(static_cast<size_t>(fsz)); }
    catch (...) { ::close(fd); throw; }
    size_t off = 0;
    while (off < out.size()) {
        const ssize_t n = ::pread(fd, out.data() + off, out.size() - off, off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            err = "read failed: " + path;
            return false;
        }
        if (n == 0) break;
        off += static_cast<size_t>(n);
    }
    uint8_t extra;
    ssize_t tail;
    do { tail = ::pread(fd, &extra, 1, off); } while (tail < 0 && errno == EINTR);
    ::close(fd);
    if (tail != 0 || off != out.size()) {
        err = "short read on " + path;
        return false;
    }
    return true;
}

static bool parse_layer_suffix(const char *name, const char *prefix, uint32_t &out_lid) noexcept {
    if (!name || !prefix) return false;
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) return false;
    const char *p = name + plen;
    if (*p < '0' || *p > '9') return false;
    uint32_t val = 0;
    while (*p >= '0' && *p <= '9') {
        val = val * 10u + static_cast<uint32_t>(*p - '0');
        if (val > 4096u) return false;
        ++p;
    }
    if (*p != '\0') return false;
    out_lid = val;
    return true;
}

static uint32_t resolve_layer_depth(int32_t requested, double ratio, uint32_t n_layer, bool &ok) noexcept {
    ok = false;
    if (n_layer == 0u) return 0u;
    if (requested == -1) {
        const long r = std::lround(ratio * static_cast<double>(n_layer));
        const uint32_t clamped = static_cast<uint32_t>(
            std::clamp<long>(r, 0L, static_cast<long>(n_layer - 1u))
        );
        ok = true;
        return clamped;
    }
    if (requested < 0 || static_cast<uint32_t>(requested) >= n_layer) {
        return 0u;
    }
    ok = true;
    return static_cast<uint32_t>(requested);
}

static std::string token_piece(const llama_vocab *vocab, llama_token tok) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, tok, buf, static_cast<int32_t>(sizeof(buf)), 0, true);
    if (n < 0) {
        std::string big(static_cast<size_t>(-n), '\0');
        n = llama_token_to_piece(vocab, tok, big.data(), static_cast<int32_t>(big.size()), 0, true);
        if (n > 0) { big.resize(static_cast<size_t>(n)); return big; }
        return {};
    }
    return std::string(buf, static_cast<size_t>(n));
}

// Existing non-flash files distinguish whether the page carries a signature.
enum class SnapshotMode : uint32_t { Untapped = 0, Tapped = 1, Fused = 2 };

/* Content-bound model identity fingerprint (architecture + RoPE/metadata + tokenizer + file digest). */
static bool compute_model_content_fingerprint(
    const char *model_path,
    const llama_model *model,
    const llama_vocab *vocab,
    uint32_t n_layer,
    uint32_t n_embd,
    uint32_t n_head,
    uint32_t n_head_kv,
    uint32_t vocab_size,
    uint32_t wsig_layer,
    uint8_t out[32],
    std::string &err, char *raw_sha = nullptr, uint8_t *binary_sha = nullptr, SnapshotMode mode = SnapshotMode::Tapped
) {
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) { err = "EVP_MD_CTX_new failed"; return false; }
    bool ok = (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1);
    auto feed = [&](const void *p, size_t n) {
        if (ok && n > 0u) ok = (EVP_DigestUpdate(ctx, p, n) == 1);
    };
    auto feed_str = [&](const std::string &s) {
        uint8_t len_le[4];
        put_u32_le(len_le, static_cast<uint32_t>(s.size()));
        feed(len_le, 4u);
        feed(s.data(), s.size());
    };

    /* 1. Core shape + selected wsig layer */
    const std::string shape_tag = "fovea_kv_model_v2:" +
                                  std::to_string(n_layer) + ":" +
                                  std::to_string(n_embd) + ":" +
                                  std::to_string(n_head) + ":" +
                                  std::to_string(n_head_kv) + ":" +
                                  std::to_string(vocab_size) + ":" +
                                  std::to_string(wsig_layer);
    feed_str(shape_tag);
    if (mode == SnapshotMode::Untapped) feed_str("disabled-signature-tap");
    if (mode == SnapshotMode::Fused) feed_str("fused-flash-disabled-signature-tap");

    /* 2. RoPE configuration & all GGUF model metadata key/value strings */
    const int32_t rope_type = static_cast<int32_t>(llama_model_rope_type(model));
    const float rope_scale = llama_model_rope_freq_scale_train(model);
    uint8_t rbuf[8];
    put_u32_le(rbuf, static_cast<uint32_t>(rope_type));
    put_f32_le(rbuf + 4, rope_scale);
    feed(rbuf, 8u);

    const int32_t n_meta = llama_model_meta_count(model);
    char kbuf[256];
    char vbuf[512];
    for (int32_t i = 0; i < n_meta && ok; ++i) {
        const int32_t kl = llama_model_meta_key_by_index(model, i, kbuf, sizeof(kbuf));
        const int32_t vl = llama_model_meta_val_str_by_index(model, i, vbuf, sizeof(vbuf));
        if (kl > 0) feed_str(std::string(kbuf, std::min<size_t>(static_cast<size_t>(kl), sizeof(kbuf) - 1u)));
        if (vl >= 0) feed_str(std::string(vbuf, std::min<size_t>(static_cast<size_t>(vl), sizeof(vbuf) - 1u)));
    }

    /* 3. Tokenizer identity (BOS/EOS/EOT + sampled vocabulary pieces across head/mid/tail) */
    uint8_t tok_hdr[12];
    put_u32_le(tok_hdr + 0, static_cast<uint32_t>(llama_vocab_bos(vocab)));
    put_u32_le(tok_hdr + 4, static_cast<uint32_t>(llama_vocab_eos(vocab)));
    put_u32_le(tok_hdr + 8, static_cast<uint32_t>(llama_vocab_eot(vocab)));
    feed(tok_hdr, 12u);

    const uint32_t sample_n = std::min<uint32_t>(64u, vocab_size);
    const uint32_t starts[3] = {
        0u,
        (vocab_size > sample_n) ? (vocab_size / 2u - sample_n / 2u) : 0u,
        (vocab_size > sample_n) ? (vocab_size - sample_n) : 0u
    };
    for (uint32_t base : starts) {
        for (uint32_t k = 0; k < sample_n && ok; ++k) {
            feed_str(token_piece(vocab, static_cast<llama_token>(base + k)));
        }
    }

    /* 4. Full-file streaming SHA-256 of the GGUF model file (cached in-process by canonical path + size + mtime) */
    std::array<uint8_t, 32> file_sha{};
    uint64_t fsz = 0;
    bool hashed;
    try { hashed = model_digest(model_path, file_sha, fsz, err, true); }
    catch (...) { EVP_MD_CTX_free(ctx); throw; }
    if (!hashed) {
        EVP_MD_CTX_free(ctx);
        return false;
    }
    if (binary_sha) std::copy(file_sha.begin(), file_sha.end(), binary_sha);
    if (raw_sha) hex_encode_fixed(file_sha.data(), 32, raw_sha, FOVEA_KV_SHA256_HEX_LEN);
    uint8_t sz_le[8];
    put_u64_le(sz_le, fsz);
    feed(sz_le, 8u);
    feed(file_sha.data(), file_sha.size());

    unsigned int out_len = 0;
    ok = ok && (EVP_DigestFinal_ex(ctx, out, &out_len) == 1) && (out_len == 32u);
    EVP_MD_CTX_free(ctx);
    if (!ok) err = "model fingerprint SHA-256 finalization failed";
    return ok;
}

static bool validate_mlp_only_gguf(const std::string &gguf_path, uint32_t min_layer, uint32_t n_layer,
                                   uint32_t &out_n_tensors, std::string &err) {
    out_n_tensors = 0u;
    if (min_layer >= n_layer) {
        err = "min_layer >= model n_layer";
        return false;
    }
    if (!ensure_regular_file_nonblock(gguf_path.c_str(), err)) {
        return false;
    }
    struct gguf_init_params gp = { true, nullptr };
    struct gguf_context *gc = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gc) {
        err = "gguf_init_from_file failed for LoRA: " + gguf_path;
        return false;
    }
    const int64_t n_t = gguf_get_n_tensors(gc);
    if (n_t <= 0) {
        gguf_free(gc);
        err = "LoRA GGUF has 0 tensors: " + gguf_path;
        return false;
    }
    for (int64_t i = 0; i < n_t; ++i) {
        const char *tname = gguf_get_tensor_name(gc, i);
        if (!tname) {
            gguf_free(gc);
            err = "LoRA GGUF null tensor name";
            return false;
        }
        const std::string s(tname);
        if (s.rfind("blk.", 0) != 0) {
            gguf_free(gc);
            err = "LoRA GGUF non-block tensor rejected: " + s;
            return false;
        }
        const size_t dot2 = s.find('.', 4u);
        if (dot2 == std::string::npos || dot2 == 4u) {
            gguf_free(gc);
            err = "LoRA GGUF malformed block name: " + s;
            return false;
        }
        uint32_t lid = 0;
        for (size_t k = 4u; k < dot2; ++k) {
            if (s[k] < '0' || s[k] > '9') {
                gguf_free(gc);
                err = "LoRA GGUF non-numeric layer id: " + s;
                return false;
            }
            lid = lid * 10u + static_cast<uint32_t>(s[k] - '0');
        }
        if (lid < min_layer || lid >= n_layer) {
            gguf_free(gc);
            err = "LoRA GGUF layer out of allowed range [" + std::to_string(min_layer) + ".." +
                  std::to_string(n_layer - 1u) + "]: " + s;
            return false;
        }
        const std::string suffix = s.substr(dot2 + 1u);
        const bool ok_mlp =
            (suffix == "ffn_gate.weight.lora_a" || suffix == "ffn_gate.weight.lora_b" ||
             suffix == "ffn_up.weight.lora_a"   || suffix == "ffn_up.weight.lora_b"   ||
             suffix == "ffn_down.weight.lora_a" || suffix == "ffn_down.weight.lora_b");
        if (!ok_mlp) {
            gguf_free(gc);
            err = "LoRA GGUF non-MLP tensor rejected: " + s;
            return false;
        }
    }
    out_n_tensors = static_cast<uint32_t>(n_t);
    gguf_free(gc);
    return true;
}

/* ---------------- Optional EPLH0001 Epistemic Lock Head Runtime ---------------- */

static double stable_sigmoid(double z) noexcept {
    if (!std::isfinite(z)) return 0.5;
    if (z >= 0.0) {
        const double e = std::exp(-z);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(z);
    return e / (1.0 + e);
}

static float dot_f32_fast(const float *a, const float *b, uint32_t n) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc0);
    float sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

struct EplhHeader {
    uint32_t version = EPLH_VERSION;
    uint32_t dtype = EPLH_DTYPE_F32;
    uint32_t d_in = 0;
    uint32_t d_hid = 0;
    uint32_t d_out = EPLH_D_OUT;
    uint32_t norm_type = EPLH_NORM_LAYERNORM;
    uint32_t flags = 0;
    float temp_gap = 1.0f;
    float temp_lock = 1.0f;
    float temp_skill = 1.0f;
    float thresh_gap = 0.5f;
    float thresh_lock = 0.5f;
    uint64_t payload_bytes = 0;
    uint8_t integrity_sha256[32] = {0};
};

class EplhRuntime {
public:
    bool load(const std::string &path, uint32_t expected_embd, std::string &err) {
        loaded_ = false;
        std::vector<uint8_t> raw;
        if (!read_file_strict(path, static_cast<size_t>(EPLH_MAX_FILE_BYTES), raw, err)) return false;
        if (raw.size() < EPLH_HEADER_BYTES || std::memcmp(raw.data(), EPLH_MAGIC, 8) != 0) {
            err = "bad EPLH0001 magic or short header";
            return false;
        }
        EplhHeader h{};
        h.version       = get_u32_le(raw.data() + 8);
        h.dtype         = get_u32_le(raw.data() + 12);
        h.d_in          = get_u32_le(raw.data() + 16);
        h.d_hid         = get_u32_le(raw.data() + 20);
        h.d_out         = get_u32_le(raw.data() + 24);
        h.norm_type     = get_u32_le(raw.data() + 28);
        h.flags         = get_u32_le(raw.data() + 32);
        h.temp_gap      = get_f32_le(raw.data() + 36);
        h.temp_lock     = get_f32_le(raw.data() + 40);
        h.temp_skill    = get_f32_le(raw.data() + 44);
        h.thresh_gap    = get_f32_le(raw.data() + 48);
        h.thresh_lock   = get_f32_le(raw.data() + 52);
        h.payload_bytes = get_u64_le(raw.data() + 56);
        std::memcpy(h.integrity_sha256, raw.data() + 64, 32u);

        if (h.version != EPLH_VERSION || (h.dtype != EPLH_DTYPE_F32 && h.dtype != EPLH_DTYPE_F16) ||
            h.d_in != 2u * expected_embd + 5u || h.d_hid == 0u || h.d_hid > EPLH_MAX_D_HID ||
            h.d_out != EPLH_D_OUT || (h.norm_type != EPLH_NORM_LAYERNORM && h.norm_type != EPLH_NORM_RMSNORM) ||
            h.flags != 0u || !std::isfinite(h.temp_gap) || h.temp_gap <= 0.0f ||
            !std::isfinite(h.temp_lock) || h.temp_lock <= 0.0f || !std::isfinite(h.temp_skill) || h.temp_skill <= 0.0f) {
            err = "EPLH0001 invalid header fields";
            return false;
        }
        const uint64_t n_params = static_cast<uint64_t>(h.d_hid) * h.d_in +
                                  3ULL * h.d_hid +
                                  static_cast<uint64_t>(h.d_out) * h.d_hid +
                                  h.d_out;
        const uint64_t elem_bytes = (h.dtype == EPLH_DTYPE_F16) ? 2ULL : 4ULL;
        const uint64_t exp_payload = n_params * elem_bytes;
        const uint64_t rem = static_cast<uint64_t>(raw.size() - EPLH_HEADER_BYTES);
        if (h.payload_bytes != exp_payload || rem != exp_payload) {
            err = "EPLH0001 payload size mismatch";
            return false;
        }
        uint8_t got_integrity[32];
        if (!sha256_two(raw.data(), 64u, raw.data() + EPLH_HEADER_BYTES, static_cast<size_t>(exp_payload), got_integrity) ||
            std::memcmp(got_integrity, h.integrity_sha256, 32u) != 0) {
            err = "EPLH0001 integrity SHA-256 mismatch";
            return false;
        }
        const uint8_t *p = raw.data() + EPLH_HEADER_BYTES;
        size_t cursor = 0;
        auto read_vec = [&](std::vector<float> &dst, size_t count) -> bool {
            dst.resize(count);
            for (size_t i = 0; i < count; ++i) {
                float f = (h.dtype == EPLH_DTYPE_F32) ? get_f32_le(p + cursor) : f16_bits_to_f32(get_u16_le(p + cursor));
                cursor += (h.dtype == EPLH_DTYPE_F32) ? 4u : 2u;
                if (!std::isfinite(f)) { err = "non-finite weight in EPLH0001"; return false; }
                dst[i] = f;
            }
            return true;
        };
        if (!read_vec(w1_, static_cast<size_t>(h.d_hid) * h.d_in) ||
            !read_vec(b1_, h.d_hid) ||
            !read_vec(norm_gamma_, h.d_hid) ||
            !read_vec(norm_beta_, h.d_hid) ||
            !read_vec(w2_, static_cast<size_t>(h.d_out) * h.d_hid) ||
            !read_vec(b2_, h.d_out)) {
            return false;
        }
        hdr_ = h;
        loaded_ = true;
        return true;
    }

    bool is_loaded() const noexcept { return loaded_; }

    bool eval(const float *h_sem_raw, const float *h_final_raw, uint32_t n_embd,
              const float *logits, uint32_t n_vocab, fovea_kv_eplh_t &out, std::string &err) const {
        out = fovea_kv_eplh_t{};
        if (!loaded_) return true;
        if (!h_sem_raw || !h_final_raw || !logits || n_embd == 0u || n_vocab < 8u || hdr_.d_in != 2u * n_embd + 5u) {
            err = "EPLH0001 invalid inputs";
            return false;
        }
        double sq_sem = 0.0, sq_fin = 0.0;
        for (uint32_t d = 0; d < n_embd; ++d) {
            const float a = h_sem_raw[d];
            const float b = h_final_raw[d];
            if (!std::isfinite(a) || !std::isfinite(b)) { err = "non-finite residual in EPLH"; return false; }
            sq_sem += static_cast<double>(a) * static_cast<double>(a);
            sq_fin += static_cast<double>(b) * static_cast<double>(b);
        }
        const double inv_sem = 1.0 / (std::sqrt(sq_sem) + 1e-8);
        const double norm_fin = std::sqrt(sq_fin);
        const double inv_fin = 1.0 / (norm_fin + 1e-8);

        std::array<double, 8> top8;
        top8.fill(-1e300);
        double max_l = -1e300;
        for (uint32_t v = 0; v < n_vocab; ++v) {
            const float lf = logits[v];
            if (!std::isfinite(lf)) { err = "non-finite logit in EPLH"; return false; }
            const double l = static_cast<double>(lf);
            if (l > max_l) max_l = l;
            if (l > top8[7]) {
                top8[7] = l;
                for (int k = 7; k > 0 && top8[k] > top8[k - 1]; --k) std::swap(top8[k], top8[k - 1]);
            }
        }
        double sum_exp = 0.0, sum_l_exp = 0.0;
        for (uint32_t v = 0; v < n_vocab; ++v) {
            const double sh = static_cast<double>(logits[v]) - max_l;
            const double e = std::exp(sh);
            sum_exp += e;
            sum_l_exp += sh * e;
        }
        if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) { err = "EPLH softmax error"; return false; }
        const double full_ent = std::max(0.0, std::log(sum_exp) - (sum_l_exp / sum_exp));
        double top8_p[8];
        double top8_sum = 0.0;
        for (int k = 0; k < 8; ++k) {
            top8_p[k] = std::exp(top8[k] - max_l) / sum_exp;
            top8_sum += top8_p[k];
        }
        double top8_ent = 0.0;
        if (top8_sum > 0.0) {
            for (int k = 0; k < 8; ++k) {
                const double q = top8_p[k] / top8_sum;
                if (q > 1e-30) top8_ent -= q * std::log(q);
            }
            if (top8_ent < 0.0) top8_ent = 0.0;
        }

        std::vector<float> x(hdr_.d_in);
        for (uint32_t d = 0; d < n_embd; ++d) {
            x[d]          = static_cast<float>(static_cast<double>(h_sem_raw[d]) * inv_sem);
            x[n_embd + d] = static_cast<float>(static_cast<double>(h_final_raw[d]) * inv_fin);
        }
        x[2u * n_embd + 0u] = static_cast<float>(top8_p[0]);
        x[2u * n_embd + 1u] = static_cast<float>(top8_p[0] - top8_p[1]);
        x[2u * n_embd + 2u] = static_cast<float>(top8_ent);
        x[2u * n_embd + 3u] = static_cast<float>(full_ent);
        x[2u * n_embd + 4u] = static_cast<float>(std::log(norm_fin + 1e-8));

        float u_stack[EPLH_MAX_D_HID];
        for (uint32_t h = 0; h < hdr_.d_hid; ++h) {
            u_stack[h] = dot_f32_fast(w1_.data() + static_cast<size_t>(h) * hdr_.d_in, x.data(), hdr_.d_in) + b1_[h];
        }
        float h_act[EPLH_MAX_D_HID];
        constexpr double kInvSqrt2 = 0.70710678118654752440;
        if (hdr_.norm_type == EPLH_NORM_LAYERNORM) {
            double mean = 0.0;
            for (uint32_t h = 0; h < hdr_.d_hid; ++h) mean += static_cast<double>(u_stack[h]);
            mean /= static_cast<double>(hdr_.d_hid);
            double var = 0.0;
            for (uint32_t h = 0; h < hdr_.d_hid; ++h) {
                const double diff = static_cast<double>(u_stack[h]) - mean;
                var += diff * diff;
            }
            var /= static_cast<double>(hdr_.d_hid);
            const double inv_std = 1.0 / std::sqrt(var + EPLH_NORM_EPS);
            for (uint32_t h = 0; h < hdr_.d_hid; ++h) {
                const double v = ((static_cast<double>(u_stack[h]) - mean) * inv_std) *
                                     static_cast<double>(norm_gamma_[h]) +
                                 static_cast<double>(norm_beta_[h]);
                h_act[h] = static_cast<float>(0.5 * v * (1.0 + std::erf(v * kInvSqrt2)));
            }
        } else {
            double ms = 0.0;
            for (uint32_t h = 0; h < hdr_.d_hid; ++h) ms += static_cast<double>(u_stack[h]) * static_cast<double>(u_stack[h]);
            ms /= static_cast<double>(hdr_.d_hid);
            const double inv_rms = 1.0 / std::sqrt(ms + EPLH_NORM_EPS);
            for (uint32_t h = 0; h < hdr_.d_hid; ++h) {
                const double v = (static_cast<double>(u_stack[h]) * inv_rms) * static_cast<double>(norm_gamma_[h]);
                h_act[h] = static_cast<float>(0.5 * v * (1.0 + std::erf(v * kInvSqrt2)));
            }
        }
        double z[EPLH_D_OUT];
        for (uint32_t o = 0; o < EPLH_D_OUT; ++o) {
            double acc = static_cast<double>(b2_[o]);
            for (uint32_t h = 0; h < hdr_.d_hid; ++h) {
                acc += static_cast<double>(w2_[o * hdr_.d_hid + h]) * static_cast<double>(h_act[h]);
            }
            z[o] = acc;
        }
        const double pg = stable_sigmoid(z[0] / static_cast<double>(hdr_.temp_gap));
        const double pl = stable_sigmoid(z[1] / static_cast<double>(hdr_.temp_lock));
        const double inv_ts = 1.0 / static_cast<double>(hdr_.temp_skill);
        const double s0 = z[2] * inv_ts, s1 = z[3] * inv_ts, s2 = z[4] * inv_ts;
        const double smax = std::max(s0, std::max(s1, s2));
        const double e0 = std::exp(s0 - smax), e1 = std::exp(s1 - smax), e2 = std::exp(s2 - smax);
        const double esum = e0 + e1 + e2;
        out.valid = true;
        out.p_gap = pg;
        out.p_lock = pl;
        out.p_skill = (esum > 0.0) ? (e0 / esum) : 0.0;
        out.p_epi = (esum > 0.0) ? (e1 / esum) : 0.0;
        out.p_none = (esum > 0.0) ? (e2 / esum) : 0.0;
        out.full_vocab_entropy = full_ent;
        out.top1_prob = top8_p[0];
        out.top2_margin = top8_p[0] - top8_p[1];
        if (!std::isfinite(out.p_gap) || !std::isfinite(out.p_lock) || !std::isfinite(out.p_skill) ||
            !std::isfinite(out.p_epi) || !std::isfinite(out.p_none) || !std::isfinite(out.full_vocab_entropy)) {
            err = "non-finite EPLH output";
            out.valid = false;
            return false;
        }
        return true;
    }

private:
    bool loaded_ = false;
    EplhHeader hdr_{};
    std::vector<float> w1_, b1_, norm_gamma_, norm_beta_, w2_, b2_;
};

/* ---------------- Tokenizer Helpers ---------------- */

static std::vector<llama_token> tokenize_text(const llama_vocab *vocab, const std::string &text, bool add_special) {
    if (text.empty()) return {};
    const int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<llama_token> toks(static_cast<size_t>(cap));
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               toks.data(), cap, add_special, true);
    if (n < 0) {
        toks.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           toks.data(), static_cast<int32_t>(toks.size()), add_special, true);
    }
    if (n <= 0) return {};
    toks.resize(static_cast<size_t>(n));
    return toks;
}

struct TokenByteSpans {
    std::vector<llama_token> toks;
    std::vector<uint32_t> byte_starts;
    std::vector<uint32_t> byte_ends;
};

static TokenByteSpans tokenize_with_utf8_spans(const llama_vocab *vocab, const std::string &text) {
    TokenByteSpans out{};
    out.toks = tokenize_text(vocab, text, false);
    std::string rebuilt;
    rebuilt.reserve(text.size() + 32u);
    out.byte_starts.reserve(out.toks.size());
    out.byte_ends.reserve(out.toks.size());
    for (llama_token tk : out.toks) {
        const uint32_t s = static_cast<uint32_t>(rebuilt.size());
        rebuilt += token_piece(vocab, tk);
        const uint32_t e = static_cast<uint32_t>(rebuilt.size());
        out.byte_starts.push_back(s);
        out.byte_ends.push_back(e);
    }
    return out;
}

/* ---------------- Read-Only GGML Eval Tap (Model-Agnostic, Exception-Safe) ---------------- */

struct TapContext {
    LayerSweep *sweep = nullptr;
    std::vector<uint8_t> sliding;
    bool multi_stream = false;
    uint32_t mask_probe_layer = 0;
    uint32_t loop_start = 0, loop_size = 0, loops = 1;

    // Last-loop KV slots inside the loop already use physical indices.
    // Residuals use virtual indices, so keep only the final loop's output.
    bool physical(uint32_t &i, bool residual) const {
        if (loops <= 1 || i < loop_start) return true;
        const auto extra = loop_size * (loops - 1);
        if (residual && i < loop_start + extra) return false;
        if (residual || i >= loop_start + loop_size * loops) i -= extra;
        return true;
    }
    uint32_t n_layer = 0u;
    uint32_t n_q_heads = 0u;
    uint32_t n_embd = 0u;
    uint32_t gaze_layer = 0u;
    uint32_t wsig_layer = 0u;
    uint32_t sem_layer = 0u;
    uint32_t final_layer = 0u;

    bool probing_flash = false;
    bool saw_fused_attention = false;
    bool capture_gaze = false;
    bool capture_wsig_last = false;
    bool capture_wsig_mean = false;
    bool capture_eplh = false;
    bool capture_k_idxs = false;
    bool capture_kq_mask_l0 = false;
    bool unified_pool_mode = false;

    /* Optional attached Fovea Compass (v2.4.0): observes ONLY l_out-<tap_layer>,
     * keeping stock Flash Attention AUTO active when enable_taps == false. */
    fovea_kv_compass_t     *compass = nullptr;
    fovea_kv_compass_hit_t *compass_pinned_hit = nullptr;
    fovea_kv_compass_hit_t  last_compass_hit{};
    std::vector<float>      compass_ms_buf;
    bool    compass_enabled = false;
    bool    compass_expect_device = false;
    bool    compass_seen = false;
    int32_t compass_tap_layer = -1;
    int32_t compass_hidden_dim = 0;
    int32_t compass_pool_mode = FOVEA_KV_COMPASS_POOL_LAST_ROW;
    int32_t compass_sync_mode = FOVEA_KV_COMPASS_SYNC_IMMEDIATE;
    int32_t compass_rc = FOVEA_KV_COMPASS_OK;

    /* Exact Hollow-Gap RoPE bridge state:
     * Overrides inp_pos for the single post-gap token so Q/K are rotated to exact start_pos
     * while prefix K stays untouched at its true positions, then cancels the redundant K-shift
     * when llama_kv_cache::update() advances the logical cell position. */
    struct PendingKShiftCancel {
        uint32_t phys_cell = 0u;
        llama_pos logical_pos = 0;
        int32_t adj = 0;
        uint32_t swa_cell = 0;
        llama_seq_id owner = 0;
    };
    bool bridge_pos_active = false;
    int32_t bridge_pos_val = 0;
    bool bridge_pos_applied = false;
    const struct ggml_tensor *bridge_pos_last_src1 = nullptr;
    std::vector<PendingKShiftCancel> pending_k_shift_cancel;
    unsigned k_shift_applied = 0;
    std::array<const ggml_tensor *, 2> k_shift_last_src1{};
    int64_t bridge_swa_cell = -1;

    // Cache updates can reuse the same input tensor address for the two
    // graphs. Resolve the actual KV layer via the destination buffer.
    int cache_kind(const ggml_tensor *root) const {
        if (sliding.empty()) return 0;
        while (root && root->view_src) root = root->view_src;
        uint32_t layer = 0;
        if (!root || !parse_layer_suffix(root->name, "cache_k_l", layer) || layer >= sliding.size())
            return -1;
        return sliding[layer] ? 1 : 0;
    }

    void finish_shift() {
        if (!k_shift_applied) return;
        if (!sliding.empty() && k_shift_applied != 3)
            set_cb_error("incomplete interleaved KV shift");
        pending_k_shift_cancel.clear();
        k_shift_applied = 0;
    }
    std::vector<int32_t> tmp_k_shift;

    void discard_sequence(llama_seq_id seq) noexcept {
        pending_k_shift_cancel.erase(
            std::remove_if(pending_k_shift_cancel.begin(), pending_k_shift_cancel.end(),
                           [seq](const auto &entry) { return entry.owner == seq; }),
            pending_k_shift_cancel.end());
    }

    void prune_k_shift_cancel_ge(llama_pos p_min) noexcept {
        pending_k_shift_cancel.erase(
            std::remove_if(pending_k_shift_cancel.begin(), pending_k_shift_cancel.end(),
                           [&](const PendingKShiftCancel &e) { return e.logical_pos >= p_min; }),
            pending_k_shift_cancel.end()
        );
    }

    void prune_k_shift_cancel_range(llama_pos p0, llama_pos p1) noexcept {
        pending_k_shift_cancel.erase(
            std::remove_if(pending_k_shift_cancel.begin(), pending_k_shift_cancel.end(),
                           [&](const PendingKShiftCancel &e) { return e.logical_pos >= p0 && e.logical_pos < p1; }),
            pending_k_shift_cancel.end()
        );
    }

    void apply_k_shift_ring_evict(llama_pos p0, llama_pos p1, llama_pos drop) noexcept {
        prune_k_shift_cancel_range(p0, p1);
        for (auto &e : pending_k_shift_cancel) {
            if (e.logical_pos >= p1) e.logical_pos -= drop;
        }
    }

    uint32_t cur_kv_active = 0u;
    std::vector<std::vector<uint32_t>> hud_cells;
    std::vector<std::vector<uint32_t>> page_cells;
    std::vector<uint32_t> non_page_cells;

    bool got_k_idxs = false;
    std::vector<uint32_t> last_k_idxs;
    std::vector<int64_t> tmp_i64;

    bool got_kq_mask_l0 = false;
    std::vector<uint32_t> last_unmasked_cells;

    GazeSnapshot last_gaze;
    std::vector<float> last_wsig_vec;
    bool last_wsig_seen = false;
    std::vector<float> last_sem_vec;
    bool last_sem_seen = false;
    std::vector<float> last_final_vec;
    bool last_final_seen = false;

    std::vector<double> wsig_mean_sum;
    uint64_t wsig_mean_count = 0u;

    std::vector<float> tmp_head_row;
    std::vector<float> tmp_f32;
    std::vector<float> tmp_mask_f32;
    std::vector<ggml_fp16_t> tmp_mask_f16;
    std::vector<float> tmp_row;

    char cb_error[256] = {0};

    void set_cb_error(const char *msg) noexcept {
        if (!msg) { cb_error[0] = '\0'; return; }
        (void)std::snprintf(cb_error, sizeof(cb_error), "%s", msg);
    }

    bool has_cb_error() const noexcept { return cb_error[0] != '\0'; }

    void init(uint32_t nl, uint32_t nh, uint32_t ne, uint32_t gl, uint32_t wl) {
        n_layer = nl;
        n_q_heads = nh;
        n_embd = ne;
        gaze_layer = gl;
        wsig_layer = wl;
        sem_layer = (nl * 3u) / 4u;
        final_layer = nl - 1u;
        last_wsig_vec.assign(ne, 0.0f);
        last_sem_vec.assign(ne, 0.0f);
        last_final_vec.assign(ne, 0.0f);
        wsig_mean_sum.assign(ne, 0.0);
        wsig_mean_count = 0u;
        tmp_row.assign(ne, 0.0f);
        cb_error[0] = '\0';
    }

    void reset_wsig_mean() {
        wsig_mean_sum.assign(n_embd, 0.0);
        wsig_mean_count = 0u;
        cb_error[0] = '\0';
    }

    void reset_step() {
        last_gaze = GazeSnapshot{};
        last_wsig_seen = false;
        last_sem_seen = false;
        last_final_seen = false;
        got_k_idxs = false;
        bridge_swa_cell = -1;
        last_k_idxs.clear();
        got_kq_mask_l0 = false;
        last_unmasked_cells.clear();
        compass_seen = false;
        compass_rc = FOVEA_KV_COMPASS_OK;
        cb_error[0] = '\0';
    }
};

static bool extract_kq_mask_row(const struct ggml_tensor *mt, uint32_t ne0, uint32_t ne1,
                                TapContext *st, const float *&out_ptr) {
    out_ptr = nullptr;
    if (!mt || static_cast<uint32_t>(mt->ne[0]) != ne0 || static_cast<uint32_t>(mt->ne[1]) < ne1) {
        return false;
    }
    const size_t m_off = static_cast<size_t>(ne1 - 1u) * static_cast<size_t>(mt->nb[1]);
    if (mt->type == GGML_TYPE_F32) {
        st->tmp_mask_f32.resize(ne0);
        ggml_backend_tensor_get(mt, st->tmp_mask_f32.data(), m_off, static_cast<size_t>(ne0) * sizeof(float));
        out_ptr = st->tmp_mask_f32.data();
        return true;
    }
    if (mt->type == GGML_TYPE_F16) {
        st->tmp_mask_f16.resize(ne0);
        st->tmp_mask_f32.resize(ne0);
        ggml_backend_tensor_get(mt, st->tmp_mask_f16.data(), m_off, static_cast<size_t>(ne0) * sizeof(ggml_fp16_t));
        for (uint32_t k = 0; k < ne0; ++k) {
            st->tmp_mask_f32[k] = ggml_fp16_to_fp32(st->tmp_mask_f16[k]);
        }
        out_ptr = st->tmp_mask_f32.data();
        return true;
    }
    return false;
}

static bool aggregate_gaze_cells(
    const float *weights_hm,
    uint32_t n_head,
    uint32_t n_kv_stride,
    uint32_t n_kv_active,
    bool unified_pool_mode, bool sparse_selection,
    const std::vector<std::vector<uint32_t>> &hud_cells,
    const std::vector<std::vector<uint32_t>> &page_cells,
    const float *kq_mask_row,
    GazeSnapshot &out,
    std::string &err
) {
    out = GazeSnapshot{};
    if (!weights_hm || n_head == 0u || n_kv_active == 0u || n_kv_active > n_kv_stride) {
        err = "invalid aggregate_gaze_cells arguments";
        return false;
    }
    const uint32_t scan_end = unified_pool_mode ? n_kv_stride : n_kv_active;

    auto validate_groups = [&](const std::vector<std::vector<uint32_t>> &groups, const char *kind) -> bool {
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            for (uint32_t c : groups[gi]) {
                if (c >= scan_end) {
                    err = std::string("out-of-bounds physical ") + kind + " cell at idx=" + std::to_string(gi);
                    return false;
                }
                if (kq_mask_row != nullptr && !sparse_selection) {
                    const float mv = kq_mask_row[c];
                    if (!std::isfinite(mv) || mv < -1e9f) {
                        err = std::string("physical ") + kind + " cell masked out in kq_mask at idx=" + std::to_string(gi);
                        return false;
                    }
                }
            }
        }
        return true;
    };
    if (!validate_groups(hud_cells, "hud") || !validate_groups(page_cells, "page")) {
        return false;
    }

    std::vector<double> hud_acc(hud_cells.size(), 0.0);
    std::vector<double> page_acc(page_cells.size(), 0.0);
    double sum_acc = 0.0, pad_acc = 0.0, max_herr = 0.0;

    for (uint32_t h = 0; h < n_head; ++h) {
        const float *row = weights_hm + static_cast<size_t>(h) * n_kv_stride;
        double hsum = 0.0, hpad = 0.0;
        if (kq_mask_row != nullptr) {
            for (uint32_t k = 0; k < n_kv_stride; ++k) {
                const float wf = row[k];
                if (!std::isfinite(wf)) { err = "non-finite attention weight"; return false; }
                const float mv = kq_mask_row[k];
                if (!std::isfinite(mv) || mv < -1e9f) {
                    hpad += static_cast<double>(wf);
                } else {
                    hsum += static_cast<double>(wf);
                }
            }
        } else {
            for (uint32_t k = 0; k < scan_end; ++k) {
                const float wf = row[k];
                if (!std::isfinite(wf)) { err = "non-finite attention weight"; return false; }
                hsum += static_cast<double>(wf);
            }
            for (uint32_t k = scan_end; k < n_kv_stride; ++k) {
                const float wf = row[k];
                if (!std::isfinite(wf)) { err = "non-finite pad attention weight"; return false; }
                hpad += static_cast<double>(wf);
            }
        }
        if (!std::isfinite(hsum) || !std::isfinite(hpad)) { err = "non-finite attention sum"; return false; }
        const double herr = std::fabs(hsum - 1.0);
        if (herr > max_herr) max_herr = herr;
        if (herr > 1e-4 || std::fabs(hpad) > 1e-6) {
            err = "attention conservation violated";
            return false;
        }
        sum_acc += hsum;
        pad_acc += hpad;

        for (size_t gi = 0; gi < hud_cells.size(); ++gi) {
            double s = 0.0;
            for (uint32_t c : hud_cells[gi]) s += static_cast<double>(row[c]);
            hud_acc[gi] += s;
        }
        for (size_t gi = 0; gi < page_cells.size(); ++gi) {
            double s = 0.0;
            for (uint32_t c : page_cells[gi]) s += static_cast<double>(row[c]);
            page_acc[gi] += s;
        }
    }

    const double inv_h = 1.0 / static_cast<double>(n_head);
    out.hud_raw.resize(hud_cells.size());
    out.hud_norm.resize(hud_cells.size());
    for (size_t gi = 0; gi < hud_cells.size(); ++gi) {
        out.hud_raw[gi] = hud_acc[gi] * inv_h;
        out.hud_norm[gi] = hud_cells[gi].empty() ? 0.0 : (out.hud_raw[gi] / static_cast<double>(hud_cells[gi].size()));
    }
    out.page_raw.resize(page_cells.size());
    out.page_norm.resize(page_cells.size());
    for (size_t gi = 0; gi < page_cells.size(); ++gi) {
        out.page_raw[gi] = page_acc[gi] * inv_h;
        out.page_norm[gi] = page_cells[gi].empty() ? 0.0 : (out.page_raw[gi] / static_cast<double>(page_cells[gi].size()));
    }
    out.mass_sum = sum_acc * inv_h;
    out.max_head_err = max_herr;
    out.pad_mass = pad_acc * inv_h;
    out.valid = true;
    return true;
}

static bool is_inp_pos_tensor(const char *name) noexcept {
    if (!name) return false;
    if (std::strcmp(name, "inp_pos") == 0) return true;
    const char *p = std::strstr(name, "#inp_pos");
    return p != nullptr && (p[8] == '\0' || p[8] == '#');
}

static bool match_compass_l_out(const char *name, const char *prefix, uint32_t &out_lid) noexcept {
    if (!name || !prefix) return false;
    const char *p = name;
    const char *h1 = std::strchr(p, '#');
    char clean[64];
    if (h1) {
        p = h1 + 1;
        const char *h2 = std::strchr(p, '#');
        const size_t len = h2 ? static_cast<size_t>(h2 - p) : std::strlen(p);
        if (len >= sizeof(clean)) return false;
        std::memcpy(clean, p, len);
        clean[len] = '\0';
        p = clean;
    }
    return parse_layer_suffix(p, prefix, out_lid);
}

static bool fovea_eval_cb(struct ggml_tensor *t, bool ask, void *user_data) noexcept {
    auto *st = static_cast<TapContext *>(user_data);
    if (!st || !t) return false;
    try {
        if (st->probing_flash && t->op == GGML_OP_FLASH_ATTN_EXT) {
            if (!ask) st->saw_fused_attention = true;
            return true;
        }
        if (ask) {
            /* 1. Exact hollow-gap RoPE bridge: set inp_pos[0] = start_pos right before RoPE
             *    (handles both CPU "inp_pos" and ggml_backend_sched copies like "CUDA0#inp_pos#0"). */
            if (st->bridge_pos_active && t->op == GGML_OP_ROPE &&
                t->src[1] != nullptr && is_inp_pos_tensor(t->src[1]->name) &&
                t->src[1] != st->bridge_pos_last_src1) {
                if (t->src[1]->type != GGML_TYPE_I32 || t->src[1]->ne[0] != 1) {
                    st->set_cb_error("unexpected inp_pos tensor in hollow-gap bridge");
                    return false;
                }
                ggml_backend_tensor_set(t->src[1], &st->bridge_pos_val, 0, sizeof(int32_t));
                st->bridge_pos_last_src1 = t->src[1];
                st->bridge_pos_applied = true;
            }
            /* 2. Cancel redundant K-shift on already-rotated bridged cell during build_graph_shift */
            if (!st->pending_k_shift_cancel.empty() && t->op == GGML_OP_ROPE &&
                t->src[0] != nullptr && std::strncmp(t->src[0]->name, "cache_k_l", 9) == 0 &&
                t->src[1] != nullptr && t->src[1]->type == GGML_TYPE_I32 && t->src[1]->ne[0] > 0) {
                const int kind = st->cache_kind(t->src[0]);
                if (kind < 0) { st->set_cb_error("unknown shifted cache layer"); return false; }
                if (t->src[1] == st->k_shift_last_src1[kind]) return false;
                const size_t n_cells = static_cast<size_t>(t->src[1]->ne[0]);
                st->tmp_k_shift.resize(n_cells);
                ggml_backend_tensor_get(t->src[1], st->tmp_k_shift.data(), 0, n_cells * sizeof(int32_t));
                for (const auto &e : st->pending_k_shift_cancel) {
                    const auto cell = kind ? e.swa_cell : e.phys_cell;
                    if (cell >= n_cells) { st->set_cb_error("shift cell outside cache"); return false; }
                    st->tmp_k_shift[cell] += e.adj;
                }
                ggml_backend_tensor_set(t->src[1], st->tmp_k_shift.data(), 0, n_cells * sizeof(int32_t));
                st->k_shift_last_src1[kind] = t->src[1];
                st->k_shift_applied |= 1u << kind;
            }
        }

        if (!st->capture_gaze && !st->capture_wsig_last && !st->capture_wsig_mean &&
            !st->capture_eplh && !st->capture_k_idxs && !st->capture_kq_mask_l0 &&
            !st->compass_enabled) {
            return false;
        }

        // The two interleaved caches label their index tensors identically.
        // Identify the physical layer from the destination of the row write.
        if (st->capture_k_idxs && t->op == GGML_OP_SET_ROWS && t->src[1] &&
            std::strstr(t->src[1]->name, "attn_inp_k_idxs")) {
            const int kind = st->cache_kind(t->view_src);
            if (kind < 0) return false;
            if (kind == 1) {
                if (!st->bridge_pos_active || st->bridge_swa_cell >= 0) return false;
                if (ask) return true;
                auto *idx = t->src[1];
                if (idx->type != GGML_TYPE_I64 || idx->ne[0] != 1) {
                    st->set_cb_error("unexpected sliding cache bridge index");
                    return true;
                }
                ggml_backend_tensor_get(idx, &st->bridge_swa_cell, 0, sizeof(int64_t));
                return true;
            }
            if (st->got_k_idxs) return false;
            if (ask) return true;
            const struct ggml_tensor *idx_t = t->src[1];
            if (idx_t->type != GGML_TYPE_I64 || idx_t->ne[0] <= 0) {
                st->set_cb_error("unexpected attn_inp_k_idxs tensor type/shape");
                return true;
            }
            const size_t n_idx = static_cast<size_t>(idx_t->ne[0]);
            st->tmp_i64.resize(n_idx);
            ggml_backend_tensor_get(idx_t, st->tmp_i64.data(), 0, n_idx * sizeof(int64_t));
            st->last_k_idxs.resize(n_idx);
            for (size_t i = 0; i < n_idx; ++i) {
                if (st->tmp_i64[i] < 0 || st->tmp_i64[i] > static_cast<int64_t>(UINT32_MAX)) {
                    st->set_cb_error("invalid physical cell index in attn_inp_k_idxs");
                    return true;
                }
                st->last_k_idxs[i] = static_cast<uint32_t>(st->tmp_i64[i]);
            }
            st->got_k_idxs = true;
            return true;
        }

        uint32_t lid = 0;
        if ((st->capture_gaze || st->capture_kq_mask_l0) && parse_layer_suffix(t->name, "kq_soft_max-", lid)) {
            if (!st->physical(lid, false) ||
                (!st->sliding.empty() && (lid >= st->sliding.size() || st->sliding[lid]))) return false;
            const bool want_mask_probe = (st->capture_kq_mask_l0 && !st->got_kq_mask_l0 && lid == st->mask_probe_layer);
            const bool sweep = st->sweep && lid < st->sweep->gaze.size();
            const bool want_gaze = st->capture_gaze && (sweep || lid == st->gaze_layer);
            if (!want_mask_probe && !want_gaze) return false;
            if (ask) return true;
            if (t->type != GGML_TYPE_F32 || t->ne[0] <= 0 || t->ne[1] <= 0 ||
                static_cast<uint32_t>(t->ne[2]) != st->n_q_heads) {
                st->set_cb_error("unexpected kq_soft_max tensor");
                return true;
            }
            const uint32_t ne0 = static_cast<uint32_t>(t->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(t->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(t->ne[2]);
            const float *mask_ptr = nullptr;
            if (t->src[1] != nullptr) {
                (void)extract_kq_mask_row(t->src[1], ne0, ne1, st, mask_ptr);
            }
            if (sweep && !mask_ptr) {
                st->set_cb_error("missing attention mask in calibration");
                return true;
            }
            if (want_mask_probe) {
                if (!mask_ptr) {
                    st->set_cb_error("failed to inspect kq_mask at L0");
                    return true;
                }
                st->last_unmasked_cells.clear();
                for (uint32_t c = 0u; c < ne0; ++c) {
                    if (std::isfinite(mask_ptr[c]) && mask_ptr[c] >= -1e9f) {
                        st->last_unmasked_cells.push_back(c);
                    }
                }
                st->got_kq_mask_l0 = true;
            }
            if (want_gaze) {
                if (st->cur_kv_active == 0u || st->cur_kv_active > ne0) {
                    st->set_cb_error("kq_soft_max cur_kv_active > ne0");
                    return true;
                }
                const size_t row_bytes = static_cast<size_t>(ne0) * sizeof(float);
                const size_t nb1 = static_cast<size_t>(t->nb[1]);
                const size_t nb2 = static_cast<size_t>(t->nb[2]);
                const size_t slice_floats = static_cast<size_t>(ne2) * ne0;
                if (st->tmp_head_row.size() < slice_floats) st->tmp_head_row.resize(slice_floats);
                float *dst = st->tmp_head_row.data();

                if (ne1 == 1u && nb2 == row_bytes) {
                    ggml_backend_tensor_get(t, dst, 0, slice_floats * sizeof(float));
                } else {
                    const size_t span = static_cast<size_t>(ne2 - 1u) * nb2 + static_cast<size_t>(ne1 - 1u) * nb1 + row_bytes;
                    if (span <= 32u * 1024u * 1024u && (span % sizeof(float)) == 0u) {
                        if (st->tmp_f32.size() < span / sizeof(float)) st->tmp_f32.resize(span / sizeof(float));
                        ggml_backend_tensor_get(t, st->tmp_f32.data(), 0, span);
                        const uint8_t *rawb = reinterpret_cast<const uint8_t *>(st->tmp_f32.data());
                        for (uint32_t h = 0; h < ne2; ++h) {
                            const size_t off = static_cast<size_t>(h) * nb2 + static_cast<size_t>(ne1 - 1u) * nb1;
                            std::memcpy(dst + static_cast<size_t>(h) * ne0, rawb + off, row_bytes);
                        }
                    } else {
                        for (uint32_t h = 0; h < ne2; ++h) {
                            const size_t off = static_cast<size_t>(h) * nb2 + static_cast<size_t>(ne1 - 1u) * nb1;
                            ggml_backend_tensor_get(t, dst + static_cast<size_t>(h) * ne0, off, row_bytes);
                        }
                    }
                }
                std::string aerr;
                // Only the page directly after the sinks can reuse a canonical warm
                // snapshot. Its selected columns are the visible complement of all
                // known pages, sinks, HUD, stream and this ubatch's new cells.
                size_t warm_index = st->page_cells.size(), warm_tokens = 0;
                for (size_t i = 0; i < st->page_cells.size(); ++i) {
                    auto &group = st->page_cells[i];
                    if (group.empty() || group.front() != UINT32_MAX) continue;
                    if (!mask_ptr || !st->got_k_idxs || warm_tokens) {
                        st->set_cb_error("cannot identify warm gaze columns");
                        return true;
                    }
                    std::vector<uint8_t> known(ne0);
                    auto mark = [&](const auto &cells) {
                        for (auto c : cells) if (c < ne0) known[c] = 1;
                    };
                    mark(st->last_k_idxs);
                    mark(st->non_page_cells);
                    for (const auto &page : st->page_cells) mark(page);
                    warm_index = i;
                    warm_tokens = group.size();
                    group.clear();
                    for (uint32_t c = 0; c < ne0; ++c)
                        if (!known[c] && std::isfinite(mask_ptr[c]) && mask_ptr[c] >= -1e9f)
                            group.push_back(c);
                    if (group.size() > warm_tokens || (!st->multi_stream && group.size() != warm_tokens)) {
                        st->set_cb_error("warm gaze column count mismatch");
                        return true;
                    }
                }
                if (!aggregate_gaze_cells(dst, ne2, ne0, st->cur_kv_active, st->unified_pool_mode, st->multi_stream,
                                          st->hud_cells, st->page_cells, mask_ptr, st->last_gaze, aerr)) {
                    st->set_cb_error(aerr.c_str());
                    return true;
                }
                if (warm_tokens) {
                    st->last_gaze.page_norm[warm_index] = st->last_gaze.page_raw[warm_index] / warm_tokens;
                    st->page_cells[warm_index].assign(warm_tokens, UINT32_MAX);
                }
                if (sweep) st->sweep->gaze[lid] = st->last_gaze;
            }
            return true;
        }

        if (st->compass_enabled && st->compass != nullptr &&
            match_compass_l_out(t->name, st->multi_stream ? "l_last-" : "l_out-", lid)) {
            if (st->physical(lid, true) && lid < st->n_layer &&
                static_cast<int32_t>(lid) == st->compass_tap_layer) {
                if (ask) return true;
                const int32_t dtype_tag = (t->type == GGML_TYPE_F32) ? FOVEA_COMPASS_DTYPE_F32
                    : (t->type == GGML_TYPE_F16) ? FOVEA_COMPASS_DTYPE_F16 : -1;
                const bool on_host = (!t->buffer || ggml_backend_buffer_is_host(t->buffer));
                const int32_t vrc = fovea_compass_validate_tensor_view_ex(
                    st->compass_hidden_dim, t->ne[0], t->ne[1], t->ne[2], dtype_tag,
                    static_cast<size_t>(t->nb[0]), static_cast<size_t>(t->nb[1]),
                    static_cast<size_t>(t->nb[2]), st->multi_stream ? 1 : 0,
                    on_host ? 1 : 0, st->compass_expect_device ? 1 : 0);
                if (vrc != FOVEA_KV_COMPASS_OK || !t->data) {
                    st->compass_rc = (vrc != FOVEA_KV_COMPASS_OK) ? vrc : FOVEA_KV_COMPASS_ERR_ARG;
                    st->set_cb_error("compass l_out tensor validation failed");
                    return false;
                }
                const int32_t is_f16 = (dtype_tag == FOVEA_COMPASS_DTYPE_F16) ? 1 : 0;
                int32_t crc = FOVEA_KV_COMPASS_OK;
                if (st->multi_stream) {
                    if (!on_host) {
                        st->compass_rc = FOVEA_KV_COMPASS_ERR_UNSUPPORTED;
                        st->set_cb_error("multi-stream GPU l_last compass reduction not supported");
                        return false;
                    }
                    const int32_t n_streams = static_cast<int32_t>(t->ne[1]);
                    const int32_t n_tokens  = static_cast<int32_t>(t->ne[2]);
                    const int32_t only_last = (st->compass_pool_mode == FOVEA_KV_COMPASS_POOL_LAST_ROW) ? 1 : 0;
                    const int32_t out_cap   = only_last ? 1 : n_tokens;
                    st->compass_ms_buf.resize(static_cast<size_t>(out_cap) * static_cast<size_t>(st->compass_hidden_dim));
                    int32_t reduced_rows = 0;
                    crc = fovea_compass_reduce_multistream_host(
                        t->data, is_f16, st->compass_hidden_dim, n_streams, n_tokens,
                        only_last, st->compass_ms_buf.data(), &reduced_rows);
                    if (crc == FOVEA_KV_COMPASS_OK) {
                        crc = fovea_kv_compass_eval_host_strided(
                            st->compass, st->compass_ms_buf.data(), 0, reduced_rows,
                            static_cast<size_t>(st->compass_hidden_dim) * sizeof(float),
                            st->compass_pool_mode, &st->last_compass_hit);
                    }
                } else if (on_host) {
                    crc = fovea_kv_compass_eval_host_strided(
                        st->compass, t->data, is_f16,
                        static_cast<int32_t>(t->ne[1]), static_cast<size_t>(t->nb[1]),
                        st->compass_pool_mode, &st->last_compass_hit);
                } else {
                    fovea_kv_compass_hit_t *dst = st->compass_pinned_hit
                        ? st->compass_pinned_hit : &st->last_compass_hit;
                    crc = fovea_kv_compass_eval_device_ptr_strided(
                        st->compass, t->data, is_f16,
                        static_cast<int32_t>(t->ne[1]), static_cast<size_t>(t->nb[1]),
                        st->compass_pool_mode, nullptr, st->compass_sync_mode, dst);
                    if (crc == FOVEA_KV_COMPASS_OK &&
                        st->compass_sync_mode == FOVEA_KV_COMPASS_SYNC_IMMEDIATE &&
                        dst != &st->last_compass_hit) {
                        std::memcpy(&st->last_compass_hit, dst, sizeof(fovea_kv_compass_hit_t));
                    }
                }
                st->compass_rc = crc;
                if (crc != FOVEA_KV_COMPASS_OK) {
                    st->set_cb_error(fovea_kv_compass_last_error());
                    return false;
                }
                st->compass_seen = true;
                if (!(st->capture_wsig_last || st->capture_wsig_mean || st->capture_eplh)) {
                    return true;
                }
            }
        }

        if ((st->capture_wsig_last || st->capture_wsig_mean || st->capture_eplh) &&
            parse_layer_suffix(t->name, st->multi_stream ? "l_last-" : "l_out-", lid)) {
            if (!st->physical(lid, true) || lid >= st->n_layer) return false;
            const bool sweep = st->sweep && lid < st->sweep->sums.size();
            const bool want_mean = st->capture_wsig_mean && (sweep || lid == st->wsig_layer);
            const bool want_wsig_last = (st->capture_wsig_last && lid == st->wsig_layer);
            const bool want_sem = (st->capture_eplh && lid == st->sem_layer);
            const bool want_fin = (st->capture_eplh && lid == st->final_layer);
            if (!want_mean && !want_wsig_last && !want_sem && !want_fin) return false;
            if (ask) return true;
            if (t->type != GGML_TYPE_F32 || static_cast<uint32_t>(t->ne[0]) != st->n_embd || t->ne[1] <= 0 ||
                (st->multi_stream && (t->ne[2] <= 0 || t->nb[0] != sizeof(float)))) {
                st->set_cb_error("unexpected l_out tensor");
                return true;
            }
            const uint32_t ne1 = static_cast<uint32_t>(t->ne[st->multi_stream ? 2 : 1]);
            const size_t nb1 = static_cast<size_t>(t->nb[st->multi_stream ? 2 : 1]);
            const size_t nbytes = static_cast<size_t>(st->n_embd) * sizeof(float);
            auto read_row = [&](size_t off) {
                ggml_backend_tensor_get(t, st->tmp_row.data(), off, nbytes);
                if (!st->multi_stream) return;
                st->tmp_f32.resize(st->n_embd);
                for (int64_t s = 1; s < t->ne[1]; ++s) {
                    ggml_backend_tensor_get(t, st->tmp_f32.data(), off + s * t->nb[1], nbytes);
                    for (uint32_t d = 0; d < st->n_embd; ++d) st->tmp_row[d] += st->tmp_f32[d];
                }
                for (float &v : st->tmp_row) v /= t->ne[1];
            };
            if (want_mean) {
                if (st->tmp_row.size() != st->n_embd) st->tmp_row.assign(st->n_embd, 0.0f);
                for (uint32_t r = 0u; r < ne1; ++r) {
                    read_row(static_cast<size_t>(r) * nb1);
                    for (uint32_t d = 0u; d < st->n_embd; ++d) {
                        const float v = st->tmp_row[d];
                        if (!std::isfinite(v)) {
                            st->set_cb_error("non-finite l_out mean at wsig_layer");
                            return true;
                        }
                        if (sweep) st->sweep->sums[lid][d] += v;
                        if (lid == st->wsig_layer) st->wsig_mean_sum[d] += v;
                    }
                    if (sweep) ++st->sweep->counts[lid];
                    if (lid == st->wsig_layer) ++st->wsig_mean_count;
                }
            }
            if (want_wsig_last || want_sem || want_fin) {
                const size_t off = static_cast<size_t>(ne1 - 1u) * nb1;
                read_row(off);
                for (uint32_t d = 0u; d < st->n_embd; ++d) {
                    if (!std::isfinite(st->tmp_row[d])) {
                        st->set_cb_error("non-finite l_out value");
                        return true;
                    }
                }
                if (want_wsig_last) { st->last_wsig_vec = st->tmp_row; st->last_wsig_seen = true; }
                if (want_sem)       { st->last_sem_vec = st->tmp_row;  st->last_sem_seen = true; }
                if (want_fin)       { st->last_final_vec = st->tmp_row; st->last_final_seen = true; }
            }
            return true;
        }
        return false;
    } catch (const std::bad_alloc &) {
        st->set_cb_error("out of memory in ggml eval callback");
        return true;
    } catch (const std::exception &e) {
        st->set_cb_error(e.what());
        return true;
    } catch (...) {
        st->set_cb_error("unknown exception in ggml eval callback");
        return true;
    }
}

/* ---------------- Sampling ---------------- */

static bool sample_next_token(const float *logits, size_t n_vocab, float temperature, float top_p,
                              std::mt19937_64 &rng, llama_token &out_tok, std::string &err) {
    if (!logits || n_vocab == 0u) { err = "null logits"; return false; }
    if (!std::isfinite(temperature) || temperature < 0.0f || !std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) {
        err = "invalid temperature or top_p";
        return false;
    }
    if (temperature <= 1e-6f) {
        llama_token best = 0;
        double best_v = -1e300;
        for (size_t i = 0; i < n_vocab; ++i) {
            const float lf = logits[i];
            if (!std::isfinite(lf)) { err = "non-finite logit"; return false; }
            if (static_cast<double>(lf) > best_v) {
                best_v = static_cast<double>(lf);
                best = static_cast<llama_token>(i);
            }
        }
        out_tok = best;
        return true;
    }

    double max_l = -1e300;
    for (size_t i = 0; i < n_vocab; ++i) {
        const float lf = logits[i];
        if (!std::isfinite(lf)) { err = "non-finite logit"; return false; }
        if (static_cast<double>(lf) > max_l) max_l = static_cast<double>(lf);
    }
    const double inv_t = 1.0 / static_cast<double>(temperature);
    std::vector<std::pair<double, llama_token>> cands;
    cands.reserve(n_vocab);
    double sum = 0.0;
    for (size_t i = 0; i < n_vocab; ++i) {
        const double p = std::exp((static_cast<double>(logits[i]) - max_l) * inv_t);
        sum += p;
        cands.emplace_back(p, static_cast<llama_token>(i));
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) { err = "sampling softmax error"; return false; }

    size_t cutoff = cands.size();
    double eff_sum = sum;
    if (top_p < 0.9999f) {
        std::sort(cands.begin(), cands.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        const double thresh = static_cast<double>(top_p) * sum;
        double cum = 0.0;
        cutoff = 0u;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].first;
            ++cutoff;
            if (cum >= thresh) break;
        }
        eff_sum = cum;
    }

    std::uniform_real_distribution<double> udist(0.0, eff_sum);
    const double r = udist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < cutoff; ++i) {
        acc += cands[i].first;
        if (acc >= r) {
            out_tok = cands[i].second;
            return true;
        }
    }
    out_tok = cands[cutoff - 1u].second;
    return true;
}

/* ---------------- CKVP0001 Read/Write Helpers (Overflow-Safe Subtraction Checks) ---------------- */

static bool write_ckvp_bytes(
    const uint8_t *kv_data,
    size_t kv_len,
    uint32_t n_tokens,
    uint32_t n_layer,
    uint32_t n_embd,
    const uint8_t model_fp[32],
    const uint8_t content_sha[32],
    const std::vector<float> &wsig,
    const std::string &out_path,
    std::string &err
) {
    if (!kv_data || kv_len == 0u || n_tokens == 0u || wsig.size() != n_embd) {
        err = "invalid arguments for CKVP0001 write";
        return false;
    }
    if (n_embd > (CKVP_MAX_FILE_BYTES - CKVP_FIXED_META_BYTES) / sizeof(float)) {
        err = "CKVP0001 wsig_dim overflow";
        return false;
    }
    const size_t wsig_bytes = static_cast<size_t>(n_embd) * sizeof(float);
    const size_t header_bytes = CKVP_FIXED_META_BYTES + wsig_bytes;
    if (kv_len > CKVP_MAX_FILE_BYTES - header_bytes) {
        err = "CKVP0001 payload exceeds max file size";
        return false;
    }
    std::vector<uint8_t> buf(header_bytes + kv_len, 0u);
    uint8_t *wsig_dst = buf.data() + CKVP_FIXED_META_BYTES;
    uint8_t *kv_dst = buf.data() + header_bytes;
    std::memcpy(kv_dst, kv_data, kv_len);

    for (uint32_t i = 0; i < n_embd; ++i) {
        if (!std::isfinite(wsig[i])) {
            err = "non-finite W_sig float in CKVP0001 write";
            return false;
        }
        put_f32_le(wsig_dst + i * sizeof(float), wsig[i]);
    }

    const uint32_t crc = crc32_ieee(kv_dst, kv_len);
    std::memcpy(buf.data() + 0, CKVP_MAGIC, 8);
    put_u32_le(buf.data() + 8,  CKVP_VERSION);
    put_u32_le(buf.data() + 12, n_tokens);
    put_u32_le(buf.data() + 16, n_embd);
    put_u32_le(buf.data() + 20, n_layer);
    put_u32_le(buf.data() + 24, n_embd);
    put_u32_le(buf.data() + 28, crc);
    put_u64_le(buf.data() + 32, static_cast<uint64_t>(kv_len));
    std::memcpy(buf.data() + 40, model_fp, 32);
    std::memcpy(buf.data() + 72, content_sha, 32);

    uint8_t payload_sha[32];
    if (!sha256_three(buf.data(), 104u, wsig_dst, wsig_bytes, kv_dst, kv_len, payload_sha)) {
        err = "sha256_three failed";
        return false;
    }
    std::memcpy(buf.data() + 104, payload_sha, 32);
    return atomic_write_file_strict(out_path, buf.data(), buf.size(), err);
}

static bool parse_ckvp_bytes(
    const std::string &in_path,
    uint32_t expected_n_layer,
    uint32_t expected_n_embd,
    uint32_t n_ctx,
    const uint8_t expected_model_fp[32],
    const uint8_t *compatible_tapped_fp,
    uint32_t &out_n_tokens,
    uint8_t out_content_sha[32],
    std::vector<float> &out_wsig,
    std::vector<uint8_t> &out_kv_bytes,
    std::string &err
) {
    std::vector<uint8_t> raw;
    if (!read_file_strict(in_path, CKVP_MAX_FILE_BYTES, raw, err, O_NOFOLLOW, true)) return false;
    if (raw.size() < CKVP_FIXED_META_BYTES || std::memcmp(raw.data(), CKVP_MAGIC, 8) != 0) {
        err = "bad CKVP0001 magic or short header";
        return false;
    }
    const uint32_t ver      = get_u32_le(raw.data() + 8);
    const uint32_t n_tokens = get_u32_le(raw.data() + 12);
    const uint32_t wsig_dim = get_u32_le(raw.data() + 16);
    const uint32_t n_layer  = get_u32_le(raw.data() + 20);
    const uint32_t n_embd   = get_u32_le(raw.data() + 24);
    const uint32_t exp_crc  = get_u32_le(raw.data() + 28);
    const uint64_t kv_size  = get_u64_le(raw.data() + 32);

    if (ver != CKVP_VERSION || wsig_dim != expected_n_embd ||
        n_layer != expected_n_layer || n_embd != expected_n_embd ||
        n_tokens == 0u || n_tokens >= n_ctx) {
        err = "CKVP0001 metadata/architecture mismatch";
        return false;
    }
    if (std::memcmp(raw.data() + 40, expected_model_fp, 32) != 0 &&
        (!compatible_tapped_fp || std::memcmp(raw.data() + 40, compatible_tapped_fp, 32) != 0)) {
        err = "CKVP0001 model or Flash Attention layout fingerprint mismatch";
        return false;
    }
    if (wsig_dim > (SIZE_MAX - CKVP_FIXED_META_BYTES) / sizeof(float)) {
        err = "CKVP0001 wsig_dim overflow";
        return false;
    }
    const size_t wsig_bytes = static_cast<size_t>(wsig_dim) * sizeof(float);
    const size_t header_bytes = CKVP_FIXED_META_BYTES + wsig_bytes;
    /* Strict overflow-proof subtraction check BEFORE forming any payload pointer! */
    if (header_bytes > raw.size()) {
        err = "CKVP0001 truncated header";
        return false;
    }
    const uint64_t remaining = static_cast<uint64_t>(raw.size() - header_bytes);
    if (kv_size == 0u || kv_size > remaining || kv_size != remaining) {
        err = "CKVP0001 payload size mismatch";
        return false;
    }
    const uint8_t *wsig_ptr = raw.data() + CKVP_FIXED_META_BYTES;
    const uint8_t *kv_ptr = raw.data() + header_bytes;
    const size_t kv_len = static_cast<size_t>(kv_size);
    if (crc32_ieee(kv_ptr, kv_len) != exp_crc) {
        err = "CKVP0001 CRC32 mismatch";
        return false;
    }
    uint8_t got_sha[32];
    if (!sha256_three(raw.data(), 104u, wsig_ptr, wsig_bytes, kv_ptr, kv_len, got_sha) ||
        std::memcmp(got_sha, raw.data() + 104, 32) != 0) {
        err = "CKVP0001 SHA-256 mismatch";
        return false;
    }
    out_wsig.resize(wsig_dim);
    for (uint32_t i = 0; i < wsig_dim; ++i) {
        const float v = get_f32_le(wsig_ptr + i * sizeof(float));
        if (!std::isfinite(v)) {
            err = "CKVP0001 non-finite W_sig float";
            return false;
        }
        out_wsig[i] = v;
    }
    std::memcpy(out_content_sha, raw.data() + 72, 32);
    out_n_tokens = n_tokens;
    out_kv_bytes.assign(kv_ptr, kv_ptr + kv_len);
    return true;
}

/* ---------------- Core Handle State ---------------- */

struct HudSpanSpec {
    std::string label;
    uint32_t tok_start = 0u;
    uint32_t tok_end = 0u;
};

static bool read_page_image(llama_context *ctx, llama_seq_id seq, std::vector<uint8_t> &bytes) {
    const size_t size = llama_state_seq_get_size(ctx, seq);
    if (!size || size > CKVP_MAX_FILE_BYTES) return false;
    bytes.resize(size);
    return llama_state_seq_get_data(ctx, bytes.data(), size, seq) == size;
}

struct PoolPage {
    // FP16 RoPE shifts are lossy. Preserve the exact position-zero image on first relocation.
    std::vector<uint8_t> canonical_image;
    bool has_shifted = false;
    std::vector<llama_token> tokens;
    llama_pos cached_start = 0;
    uint64_t sink_revision = 0;
    uint64_t signature_revision = 0;
    std::string page_id;
    llama_seq_id seq_id = -1;
    uint32_t n_tokens = 0u;
    fovea_kv_page_mode_t mode = FOVEA_KV_PAGE_INACTIVE;
    int32_t rope_delta = 0;
    int32_t mounted_pos_min = -1;
    int32_t mounted_pos_max = -1;
    uint64_t last_used_tick = 0u;
    uint64_t mount_order = 0u;
    uint8_t content_sha256[32] = {0};
    std::vector<float> wsig;
    std::vector<uint32_t> phys_cells;
};

static_assert(std::is_nothrow_move_assignable_v<PoolPage>,
              "PoolPage move assignment must be noexcept for Point-of-No-Return pool commits");

#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
static bool fault_env_enabled(const char *env_name) noexcept {
    const char *v = std::getenv(env_name);
    return (v != nullptr && v[0] != '\0' && v[0] != '0');
}
#endif

} /* anonymous namespace */

#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
struct FoveaFaultTelemetry {
    uint64_t admission_entered = 0u;
    uint64_t victims_demoted = 0u;
    uint64_t rollback_entered = 0u;
    uint64_t rollback_heap_allocs = 0u;
    uint64_t serialized_backup_used = 0u;
    uint64_t serialized_backup_rejected = 0u;
    bool     in_commit_remount = false;
    bool     in_rollback_window = false;
    bool     fail_alloc_in_rollback = false;
};
FoveaFaultTelemetry g_fovea_fault_telemetry{};
#endif

#include "backend_driver.h"

struct fovea_kv_handle {
    std::unique_ptr<BackendDriver> backend;
    fovea_kv_status_t backend_status(fovea_kv_status_t st) {
        if (st != FOVEA_KV_OK) {
            const char *detail = backend->api.last_error ? backend->api.last_error(backend->ctx) : nullptr;
            set_err_cstr(detail && *detail ? detail : fovea_kv_status_str(st));
        }
        return st;
    }
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;

    uint32_t n_ctx = 4096u;
    uint32_t band0_sink_cap = 256u;
    uint32_t band1_pool_cap = 2048u;
    uint32_t band1_max_slots = 14u;
    uint32_t band2_ring_cap = 1024u;
    uint32_t n_ubatch = 256u;
    int32_t ngl = 0;
    int32_t threads = 8;
    bool auto_evict_lru = false;
    bool enable_taps = true;
    llama_seq_id active_seq = 0;
    llama_seq_id staging_seq = 16;

    llama_seq_id shadow_seq_id() const noexcept { return (active_seq == 0) ? 1 : 0; }

    uint32_t n_layer = 0u;
    uint32_t n_embd = 0u;
    uint32_t n_head = 0u;
    uint32_t n_head_kv = 0u;
    uint32_t vocab_size = 0u;
    uint32_t resolved_gaze_layer = 0u;
    uint32_t resolved_wsig_layer = 0u;
    uint32_t model_load_count = 0u;
    bool memory_can_shift = false;
    char digest[FOVEA_KV_SHA256_HEX_LEN]{};
    SnapshotMode snapshot_mode = SnapshotMode::Tapped;
    uint8_t model_fingerprint[32] = {0};
    uint8_t compatible_tapped_fingerprint[32] = {0};
    uint8_t model_sha[32]{};


    TapContext tap;
    EplhRuntime eplh;

    /* Optional LoRA slot bay */
    std::map<int32_t, struct llama_adapter_lora *> lora_slots;
    std::map<int32_t, std::string> lora_paths;
    int32_t active_lora_slot = -1;
    float active_lora_scale = 0.0f;

    /* Band 0 (Pinned Sinks) */
    std::vector<llama_token> sink_toks;
    std::vector<uint32_t> sink_phys_cells;
    bool band0_resident = false;
    bool sink_uses_adapter = false;

    /* Band 1 (Hot KV Pool) */
    std::map<std::string, PoolPage> pool;
    uint64_t lru_clock = 0u;
    uint64_t mount_seq = 0u;
    uint64_t evictions_total = 0u;
    double last_mount_us = 0.0;

    /* Page 0 (Generic HUD) */
    std::vector<llama_token> hud_toks;
    std::vector<HudSpanSpec> hud_spans;
    std::vector<uint32_t> hud_phys_cells;
    bool hud_in_seq0 = false;

    /* Band 2 (Live Stream) */
    std::vector<llama_token> stream_toks;
    std::vector<uint32_t> stream_phys_cells;
    uint32_t band2_pos_start = 0u;
    bool stream_active = false;

    /* Live seq 0 counters & mounted page list (in exact mounted order) */
    std::vector<std::string> mounted_order;
    uint32_t band1_mounted_tokens = 0u;
    uint32_t cur_kv_active = 0u;
    uint32_t cur_logical_pos = 0u;
    bool has_valid_logits = false;

    /* Pre-allocated cached copy of last live seq-0 logits (zero-alloc rollback & read) */
    std::vector<float> cached_logits;
    bool cached_logits_valid = false;

    /* 100% non-allocating error buffer! */
    char last_error[512] = {0};

    void capture_live_logits_noexcept() noexcept {
        const float *lp = ctx ? llama_get_logits_ith(ctx, -1) : nullptr;
        if (lp && cached_logits.size() == vocab_size && vocab_size > 0u) {
            std::memcpy(cached_logits.data(), lp, static_cast<size_t>(vocab_size) * sizeof(float));
            cached_logits_valid = true;
        } else {
            cached_logits_valid = false;
        }
    }

    const float *current_logits_ptr() const noexcept {
        if (cached_logits_valid && cached_logits.size() == vocab_size && vocab_size > 0u) {
            return cached_logits.data();
        }
        return ctx ? llama_get_logits_ith(ctx, -1) : nullptr;
    }

    int32_t swa_delta = 0;
    uint32_t swa_window = 0;
    // llama.cpp may reclaim a cell using seq_pos_max + 1 when allocating
    // another sequence. Reserve one position so pinned SWA rows stay live.
    bool exceeds_window(uint64_t end) const { return swa_window && end >= swa_window; }
    fovea_kv_arch_info_t arch{};
    using State = std::vector<uint8_t>;
    State empty_state;
    std::shared_ptr<const State> sink_state;
    uint64_t sink_revision = 0;

    bool global(uint32_t i) const {
        return i < n_layer && (arch.global_attn_mask[i / 64] & (uint64_t{1} << (i % 64)));
    }

    // A sharded model uses the ordered SHA-256 digests of every GGUF.
    // Read only tensor directories here, without mapping another set of weights.
    std::vector<uint8_t> inspect_hybrid_shards(const char *path, gguf_context *first) {
        const auto key = gguf_find_key(first, "split.count");
        if (key < 0) return {};
        if (gguf_get_kv_type(first, key) != GGUF_TYPE_UINT16)
            throw std::invalid_argument("invalid GGUF split count");
        const int count = gguf_get_val_u16(first, key);
        if (count <= 1) return {};
        std::vector<char> prefix(std::strlen(path) + 1), shard(prefix.size());
        if (llama_split_prefix(prefix.data(), prefix.size(), path, 0, count) <= 0)
            throw std::invalid_argument("invalid GGUF split filename");
        std::vector<uint8_t> global_layers(n_layer, 0);

        for (int j = 0; j < count; ++j) {
            if (llama_split_path(shard.data(), shard.size(), prefix.data(), j, count) <= 0)
                throw std::invalid_argument("invalid GGUF shard path");

            if (j == 0) continue;
            std::unique_ptr<gguf_context, decltype(&gguf_free)> part(
                gguf_init_from_file(shard.data(), {true, nullptr}), gguf_free);
            if (!part) throw std::invalid_argument("invalid GGUF shard directory");
            for (uint32_t layer = 0; layer < n_layer; ++layer) {
                const auto name = "blk." + std::to_string(layer) + ".attn_output.weight";
                if (gguf_find_tensor(part.get(), name.c_str()) >= 0) global_layers[layer] = 1;
            }
        }

        return global_layers;
    }

    void inspect_arch(const char *path) {
        swa_window = llama_model_n_swa(model);
        if (llama_model_is_recurrent(model)) throw std::invalid_argument("unsupported pure recurrent model");
        if (!n_layer || n_layer > 4096) throw std::invalid_argument("unsupported layer count");
        arch.n_layer = n_layer;
        arch.is_hybrid = llama_model_is_hybrid(model);
        const auto rope = llama_model_rope_type(model);
        arch.is_nope = rope == LLAMA_ROPE_TYPE_NONE;

        char name[128]{};
        llama_model_meta_val_str(model, "general.architecture", name, sizeof(name));
        auto value = [&](const char *suffix, uint32_t fallback) {
            char text[64]{};
            const auto key = std::string(name) + suffix;
            if (llama_model_meta_val_str(model, key.c_str(), text, sizeof(text)) <= 0) return fallback;
            char *end = nullptr;
            auto n = std::strtoul(text, &end, 10);
            return *end || n > UINT32_MAX ? fallback : static_cast<uint32_t>(n);
        };
        // On hybrids the public head count can describe a recurrent first layer.
        // Read tensor names only, without allocating weights a second time.
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(nullptr, gguf_free);
        if (arch.is_hybrid) {
            meta.reset(gguf_init_from_file(path, {true, nullptr}));
            if (!meta) throw std::invalid_argument("cannot inspect hybrid tensor directory");
            n_head = value(".attention.head_count", n_head);
            const auto key = std::string(name) + ".attention.head_count_kv";
            auto id = gguf_find_key(meta.get(), key.c_str());
            if (id >= 0 && gguf_get_kv_type(meta.get(), id) == GGUF_TYPE_ARRAY) {
                // Granite marks Mamba layers with zero KV heads.
                if (gguf_get_arr_type(meta.get(), id) != GGUF_TYPE_UINT32 ||
                    gguf_get_arr_n(meta.get(), id) < n_layer)
                    throw std::invalid_argument("invalid per-layer head counts");
                auto *counts = static_cast<const uint32_t *>(gguf_get_arr_data(meta.get(), id));
                n_head_kv = *std::max_element(counts, counts + n_layer);
                for (uint32_t i = 0; i < n_layer; ++i)
                    if (counts[i] && counts[i] != n_head_kv)
                        throw std::invalid_argument("variable global head counts");
            } else {
                n_head_kv = value(".attention.head_count_kv", n_head_kv);
            }
            if (!std::strcmp(name, "granitehybrid")) {
                auto flag = gguf_find_key(meta.get(), "granitehybrid.rope.scaling.finetuned");
                if (flag >= 0 && gguf_get_kv_type(meta.get(), flag) == GGUF_TYPE_BOOL)
                    arch.is_nope = !gguf_get_val_bool(meta.get(), flag);
            }
        }
        tap.multi_stream = !std::strcmp(name, "qwen4exp");
        if (swa_window) {
            const bool muse = !std::strcmp(name, "muse-glimmer");
            if (arch.is_hybrid || (!muse && std::strcmp(name, "gemma2")))
                throw std::invalid_argument("unknown sliding-window layout");
            arch.is_nope = muse;
            meta.reset(gguf_init_from_file(path, {true, nullptr}));
            if (!meta) throw std::invalid_argument("cannot inspect sliding-window pattern");
            tap.sliding.resize(n_layer);
            const auto key = std::string(name) + ".attention.sliding_window_pattern";
            const auto id = gguf_find_key(meta.get(), key.c_str());
            if (id >= 0 && gguf_get_kv_type(meta.get(), id) == GGUF_TYPE_ARRAY) {
                if (gguf_get_arr_type(meta.get(), id) != GGUF_TYPE_BOOL ||
                    gguf_get_arr_n(meta.get(), id) != n_layer)
                    throw std::invalid_argument("invalid sliding-window pattern");
                const auto *data = static_cast<const uint8_t *>(gguf_get_arr_data(meta.get(), id));
                std::copy_n(data, n_layer, tap.sliding.begin());
            } else {
                uint32_t period = muse ? 4 : 2;
                if (id >= 0) {
                    if (gguf_get_kv_type(meta.get(), id) != GGUF_TYPE_UINT32)
                        throw std::invalid_argument("invalid sliding-window period");
                    period = gguf_get_val_u32(meta.get(), id);
                }
                for (uint32_t i = 0; i < n_layer; ++i)
                    tap.sliding[i] = !period || (i + 1) % period != 0;
            }
        }
        arch.rope_bokeh_supported = !arch.is_nope;
        arch.arch_kind = swa_window ? FOVEA_KV_SWA_GLOBAL : !arch.is_hybrid ? FOVEA_KV_PURE_GQA :
                         arch.is_nope ? FOVEA_KV_HYBRID_RECURRENT_NOPE : FOVEA_KV_HYBRID_RECURRENT_ROPE;
        if (!std::strcmp(name, "dory2")) {
            tap.loop_start = value(".input_layer_count", 0);
            tap.loop_size = value(".recurrent_layer_count", 0);
            tap.loops = value(".num_loops", 0);
            if (!tap.loop_size || !tap.loops || tap.loops > 4096 ||
                uint64_t(tap.loop_start) + tap.loop_size > n_layer)
                throw std::invalid_argument("invalid loop layout");
        }
        auto other_global = arch.is_hybrid ? inspect_hybrid_shards(path, meta.get()) : std::vector<uint8_t>{};

        for (uint32_t i = 0; i < n_layer; ++i) {
            if (!tap.sliding.empty() && tap.sliding[i]) continue;
            const auto tensor = "blk." + std::to_string(i) + ".attn_output.weight";
            if (meta && (other_global.empty() || !other_global[i]) && gguf_find_tensor(meta.get(), tensor.c_str()) < 0) continue;
            arch.global_attn_mask[i / 64] |= uint64_t{1} << (i % 64);
            if (!arch.n_global_attn_layers && swa_window) tap.mask_probe_layer = i;
            ++arch.n_global_attn_layers;
        }
        if (!arch.n_global_attn_layers || (swa_window && arch.n_global_attn_layers == n_layer) ||
            !n_head || !n_head_kv)
            throw std::invalid_argument("unsupported attention layout");
        uint32_t k = value(".attention.key_length", n_embd / n_head);
        uint32_t v = value(".attention.value_length", k);
        arch.kv_bytes_per_token = 2ULL * (uint64_t(k) + v) * n_head_kv * (swa_window ? n_layer : arch.n_global_attn_layers);
    }

    static constexpr auto partial = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    State recurrent(llama_seq_id seq) {
        State data(llama_state_seq_get_size_ext(ctx, seq, partial));
        if (data.empty() || llama_state_seq_get_data_ext(ctx, data.data(), data.size(), seq, partial) != data.size())
            throw std::runtime_error("failed to snapshot recurrent state");
        return data;
    }

    void restore_recurrent(llama_seq_id seq, const State &data) {
        if (llama_state_seq_set_data_ext(ctx, data.data(), data.size(), seq, partial) != data.size())
            throw std::runtime_error("failed to restore recurrent state");
    }

    // A partial tail removal cannot rewind a recurrent model. Copy sequence
    // ownership via the public shared-cell API, then publish only on success.
    struct StreamStep {
        fovea_kv_handle &h;
        llama_seq_id seq;
        bool pending;
        explicit StreamStep(fovea_kv_handle &owner)
            : h(owner), seq(h.arch.is_hybrid ? h.shadow_seq_id() : h.active_seq), pending(h.arch.is_hybrid) {
            if (pending) llama_memory_seq_cp(llama_get_memory(h.ctx), h.active_seq, seq, -1, -1);
        }
        ~StreamStep() {
            if (pending) llama_memory_seq_rm(llama_get_memory(h.ctx), seq, -1, -1);
        }
        void commit() {
            if (!pending) return;
            llama_memory_seq_rm(llama_get_memory(h.ctx), h.active_seq, -1, -1);
            h.active_seq = seq;
            pending = false;
        }
    };

    struct Scratch {
        llama_memory_t mem;
        llama_seq_id id;
        ~Scratch() { llama_memory_seq_rm(mem, id, -1, -1); }
    };

    // Copying a page also copies its recurrent tail. Replace it with the
    // post-sink state. Only single-position models need a consecutive cursor.
    void finish_splice(llama_seq_id dst, llama_pos next) {
        auto mem = llama_get_memory(ctx);
        Scratch scratch{mem, staging_seq + 2};
        llama_pos advance = memory_can_shift && !sink_toks.empty()
                          ? next - static_cast<llama_pos>(sink_toks.size()) : 0;
        if (advance) {
            restore_recurrent(scratch.id, *sink_state);
            llama_memory_seq_add(mem, scratch.id, 0, -1, advance);
            restore_recurrent(dst, recurrent(scratch.id));
        } else {
            restore_recurrent(dst, *sink_state);
        }
        if (tap.sweep && tap.sweep->check_state) {
            // Compare opaque snapshots on the same sequence and timestamp.
            restore_recurrent(scratch.id, *sink_state);
            auto before = recurrent(scratch.id);
            restore_recurrent(scratch.id, recurrent(dst));
            if (advance) llama_memory_seq_add(mem, scratch.id, 0, -1, -advance);
            if (before != recurrent(scratch.id))
                throw std::runtime_error("recurrent state bleed");
            tap.sweep->state_verified = true;
        }
    }

    // Alternate sink ownership so rollback can keep using the previous revision.
    llama_seq_id sink_seq(uint64_t revision) const {
        return staging_seq + 1 + 2 * static_cast<llama_seq_id>(revision % 2);
    }

    llama_seq_id relocation_seq(const PoolPage &p) const {
        return staging_seq + 4 + (p.seq_id - POOL_SEQ_FIRST);
    }

    bool encode_hybrid(const std::vector<llama_token> &tokens, llama_seq_id seq,
                       llama_pos pos, bool mean, std::vector<uint32_t> &cells, std::string &err) {
        auto mem = llama_get_memory(ctx);
        const auto sl = static_cast<llama_pos>(sink_toks.size());
        if (sl) {
            llama_memory_seq_cp(mem, sink_seq(sink_revision), seq, -1, -1);
        }
        // A relocation is also a base-model encode, even mid-stream.
        struct AdapterGuard {
            fovea_kv_handle &h;
            int slot;
            float scale;
            ~AdapterGuard() { if (slot >= 0) h.set_lora_internal(slot, scale); }
        } adapter{*this, active_lora_slot, active_lora_scale};
        if (adapter.slot >= 0 && set_lora_internal(-1, 0) != FOVEA_KV_OK) {
            err = last_error;
            return false;
        }
        const auto start = memory_can_shift ? sl : pos;
        if (!decode_chunked(tokens.data(), tokens.size(), start, seq, false, false, false,
                            mean && enable_taps, false, false, 0, nullptr, nullptr,
                            enable_taps ? &cells : nullptr, err)) return false;
        if (sl && !llama_memory_seq_rm(mem, seq, 0, sl)) {
            err = "cannot detach page prefix";
            return false;
        }
        // A pool sequence owns global cells only, never the page's recurrent tail.
        restore_recurrent(seq, empty_state);
        if (start != pos) llama_memory_seq_add(mem, seq, 0, -1, pos - start);
        return true;
    }

    ~fovea_kv_handle() noexcept { cleanup(); }

    void cleanup() noexcept {
        if (tap.compass) {
            (void)fovea_kv_compass_wait(tap.compass, nullptr);
#ifdef FOVEA_KV_WITH_CUDA
            /* Terminal close: retire any borrowed pinned-hit pointer even if wait failed. */
            fovea_compass_cuda_clear_pending_host(tap.compass);
#endif
            tap.compass = nullptr;
        }
        tap.compass_enabled       = false;
        tap.compass_tap_layer     = -1;
        tap.compass_hidden_dim    = 0;
        tap.compass_expect_device = false;
        tap.compass_seen          = false;
        tap.compass_rc            = FOVEA_KV_COMPASS_OK;
        if (tap.compass_pinned_hit) {
            fovea_kv_compass_free_pinned_hit(tap.compass_pinned_hit);
            tap.compass_pinned_hit = nullptr;
        }
        if (ctx) { llama_free(ctx); ctx = nullptr; }
        for (auto &kv : lora_slots) {
            if (kv.second) llama_adapter_lora_free(kv.second);
        }
        lora_slots.clear();
        lora_paths.clear();
        active_lora_slot = -1;
        active_lora_scale = 0.0f;
        if (model) { llama_model_free(model); model = nullptr; }
        vocab = nullptr;
    }

    void set_err_cstr(const char *msg) noexcept {
        if (!msg) { last_error[0] = '\0'; return; }
        (void)std::snprintf(last_error, sizeof(last_error), "%s", msg);
    }

    fovea_kv_status_t fail_cstr(fovea_kv_status_t code, const char *msg) noexcept {
        set_err_cstr(msg);
        return code;
    }

    fovea_kv_status_t fail(fovea_kv_status_t code, const std::string &msg) noexcept {
        set_err_cstr(msg.c_str());
        return code;
    }

    fovea_kv_status_t set_lora_internal(int32_t slot_id, float scale) noexcept {
        if (!std::isfinite(scale)) return fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "non-finite LoRA scale");
        if (slot_id < 0 || scale == 0.0f) {
            if (llama_set_adapters_lora(ctx, nullptr, 0, nullptr) != 0) {
                return fail_cstr(FOVEA_KV_ERR_INTERNAL, "llama_set_adapters_lora(clear) failed");
            }
            active_lora_slot = -1;
            active_lora_scale = 0.0f;
            return FOVEA_KV_OK;
        }
        auto it = lora_slots.find(slot_id);
        if (it == lora_slots.end() || !it->second) {
            return fail_cstr(FOVEA_KV_ERR_NOT_FOUND, "unknown LoRA slot_id");
        }
        struct llama_adapter_lora *ptr = it->second;
        float sc = scale;
        if (llama_set_adapters_lora(ctx, &ptr, 1, &sc) != 0) {
            return fail_cstr(FOVEA_KV_ERR_INTERNAL, "llama_set_adapters_lora(active) failed");
        }
        active_lora_slot = slot_id;
        active_lora_scale = scale;
        return FOVEA_KV_OK;
    }

    void fill_gaze_cell_maps(std::vector<std::string> &out_hud_labels,
                             std::vector<std::vector<uint32_t>> &out_hud_cells,
                             std::vector<std::string> &out_page_labels,
                             std::vector<std::vector<uint32_t>> &out_page_cells) const {
        out_hud_labels.clear();
        out_hud_cells.clear();
        out_page_labels.clear();
        out_page_cells.clear();

        if (hud_in_seq0 && hud_phys_cells.size() == hud_toks.size()) {
            for (const auto &sp : hud_spans) {
                if (sp.tok_start < sp.tok_end && sp.tok_end <= hud_phys_cells.size()) {
                    out_hud_labels.push_back(sp.label);
                    out_hud_cells.emplace_back(hud_phys_cells.begin() + sp.tok_start,
                                               hud_phys_cells.begin() + sp.tok_end);
                }
            }
        }
        for (const auto &pid : mounted_order) {
            auto it = pool.find(pid);
            if (it == pool.end()) continue;
            if (arch.is_hybrid && it->second.phys_cells.empty() && enable_taps) {
                out_page_labels.push_back(pid);
                out_page_cells.emplace_back(it->second.n_tokens, UINT32_MAX);
            } else if (it->second.phys_cells.size() == it->second.n_tokens && !it->second.phys_cells.empty()) {
                out_page_labels.push_back(pid);
                out_page_cells.push_back(it->second.phys_cells);
            }
        }
    }

    /* Decodes directly on target seq_id at start_pos (including after hollow RoPE gaps on seq 0!).
     * Never bounces through a prefix-less scratch sequence, so Token 0 always attends to the
     * full preceding [Band 0 + BOKEH Page(s) + SHARP Page(s) + HUD] prefix! */
    bool decode_chunked(
        const llama_token *toks,
        size_t n_toks,
        llama_pos start_pos,
        llama_seq_id seq_id,
        bool want_last_logits,
        bool capture_gaze,
        bool capture_wsig_last,
        bool capture_wsig_mean,
        bool capture_eplh,
        bool capture_kq_mask_l0,
        uint32_t kv_active_after,
        const std::vector<std::vector<uint32_t>> *hud_cells_opt,
        const std::vector<std::vector<uint32_t>> *page_cells_opt,
        std::vector<uint32_t> *out_phys_cells,
        std::string &err
    ) {
        if (n_toks == 0u) return true;
        /* Context always uses kv_unified=true and Shadow-Sequence Double Buffering (active_seq in {0, 1}),
         * so active_seq physical KV cells may lie at non-contiguous columns >= cur_kv_active even when
         * the Band-1 pool is empty (e.g. after a second fovea_kv_set_sinks_text). */
        tap.unified_pool_mode = true;
        if (capture_wsig_mean) tap.reset_wsig_mean();
        auto prepare_warm_gaze = [&] {
            tap.non_page_cells.clear();
            if (std::none_of(tap.page_cells.begin(), tap.page_cells.end(), [](const auto &cells) {
                    return !cells.empty() && cells.front() == UINT32_MAX;
                })) return;
            tap.non_page_cells = sink_phys_cells;
            for (auto *cells : {&hud_phys_cells, &stream_phys_cells, out_phys_cells})
                if (cells) tap.non_page_cells.insert(tap.non_page_cells.end(), cells->begin(), cells->end());
        };

        size_t off = 0u;
        /* Exact Hollow-Gap RoPE bridge on unmodified llama.cpp (which enforces batch pos_min == seq_pos_max + 1):
         * Keep the existing seq-0 prefix [0..cur_max] completely UNTOUCHED at its true RoPE positions,
         * submit toks[0] on seq 0 at batch_pos = cur_max + 1 (so kq_mask sees the exact prefix with
         * zero dummy tokens), override inp_pos -> start_pos before layer-0 RoPE so Q and K_new are
         * rotated to exact start_pos (giving exact relative RoPE separation start_pos - pos_k on Token 0!),
         * then advance the new cell's logical KV pos from cur_max+1 to start_pos via seq_add(+gap) while
         * recording a one-shot -gap cancellation on build_graph_shift so K_new stays at exact start_pos
         * for Token 1 and every subsequent token! */
        if (memory_can_shift && (seq_id == 0 || seq_id == 1)) {
            llama_memory_t mem = llama_get_memory(ctx);
            const llama_pos cur_max = llama_memory_seq_pos_max(mem, seq_id);
            if (cur_max >= 0 && start_pos > cur_max + 1) {
                const llama_pos gap = start_pos - (cur_max + 1);
                const llama_pos batch_pos = cur_max + 1;
                const bool only_one = (n_toks == 1u);
                const uint32_t kva_step0 = only_one ? kv_active_after
                                                    : (kv_active_after - static_cast<uint32_t>(n_toks - 1u));

                const bool do_gaze = enable_taps && only_one && capture_gaze;
                const bool do_wsig_last = enable_taps && only_one && capture_wsig_last;
                const bool do_eplh = enable_taps && only_one && capture_eplh && eplh.is_loaded();
                const bool do_mask_l0 = enable_taps && only_one && capture_kq_mask_l0;

                tap.reset_step();
                tap.capture_gaze = do_gaze;
                tap.capture_wsig_last = do_wsig_last;
                tap.capture_wsig_mean = false;
                tap.capture_eplh = do_eplh;
                tap.capture_k_idxs = true; /* Always capture new physical cell index for k_shift cancel */
                tap.capture_kq_mask_l0 = do_mask_l0;
                tap.cur_kv_active = kva_step0;
                if (do_gaze) {
                    tap.hud_cells = hud_cells_opt ? *hud_cells_opt : std::vector<std::vector<uint32_t>>{};
                    tap.page_cells = page_cells_opt ? *page_cells_opt : std::vector<std::vector<uint32_t>>{};
                    prepare_warm_gaze();
                }
                tap.bridge_pos_active = true;
                tap.bridge_pos_val = static_cast<int32_t>(start_pos);
                tap.bridge_pos_applied = false;
                tap.bridge_pos_last_src1 = nullptr;
                tap.k_shift_last_src1.fill(nullptr);

#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
                if ((seq_id == 0 || seq_id == 1) && g_fovea_fault_telemetry.in_commit_remount &&
                    fault_env_enabled("FOVEA_KV_FAULT_SUSTAINED_OOM_REMOUNT")) {
                    throw std::bad_alloc();
                }
#endif
                llama_batch_ext *batch = llama_batch_ext_init(ctx);
                if (!batch) {
                    tap.bridge_pos_active = false;
                    tap.capture_k_idxs = false;
                    err = "llama_batch_ext_init failed in hollow-gap bridge";
                    return false;
                }
                const int32_t bidx = llama_batch_ext_add_token(batch, seq_id, toks[0]);
                if (bidx < 0) {
                    llama_batch_ext_free(batch);
                    tap.bridge_pos_active = false;
                    tap.capture_k_idxs = false;
                    err = "llama_batch_ext_add_token failed in hollow-gap bridge";
                    return false;
                }
                (void)llama_batch_ext_set_pos(batch, bidx, &batch_pos);
                (void)llama_batch_ext_set_output_logits(batch, bidx, only_one && want_last_logits);
                const int rc0 = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
                llama_batch_ext_free(batch);

                tap.bridge_pos_active = false;
                tap.bridge_pos_last_src1 = nullptr;
                tap.capture_gaze = false;
                tap.capture_wsig_last = false;
                tap.capture_wsig_mean = false;
                tap.capture_eplh = false;
                tap.capture_k_idxs = false;
                tap.capture_kq_mask_l0 = false;
                tap.k_shift_last_src1.fill(nullptr);
                tap.finish_shift();

                if (rc0 != 0) {
                    err = "hollow-gap bridge llama_process failed with rc=" + std::to_string(rc0);
                    return false;
                }
                if (tap.compass_rc != FOVEA_KV_COMPASS_OK) {
                    err = std::string("hollow-gap bridge compass error: ") + tap.cb_error;
                    return false;
                }
                if (tap.has_cb_error()) {
                    err = std::string("hollow-gap bridge cb_eval error: ") + tap.cb_error;
                    return false;
                }
                if (tap.compass_enabled && !tap.compass_seen) {
                    err = "hollow-gap bridge missing compass tap at l_out-" + std::to_string(tap.compass_tap_layer);
                    return false;
                }
                if (!tap.bridge_pos_applied) {
                    err = "hollow-gap bridge failed: inp_pos RoPE op not observed";
                    return false;
                }
                if (!tap.got_k_idxs || tap.last_k_idxs.size() != 1u) {
                    err = "hollow-gap bridge failed: missing attn_inp_k_idxs";
                    return false;
                }
                if (do_gaze && !tap.last_gaze.valid) {
                    err = "hollow-gap bridge missing kq_soft_max capture at gaze_layer L" + std::to_string(resolved_gaze_layer);
                    return false;
                }
                if (do_wsig_last && !tap.last_wsig_seen) {
                    err = "hollow-gap bridge missing l_out capture at wsig_layer L" + std::to_string(resolved_wsig_layer);
                    return false;
                }
                if (do_eplh && (!tap.last_sem_seen || !tap.last_final_seen)) {
                    err = "hollow-gap bridge missing l_out capture for EPLH0001";
                    return false;
                }
                if (do_mask_l0 && !tap.got_kq_mask_l0) {
                    err = "hollow-gap bridge missing kq_mask probe at L0";
                    return false;
                }

                if (swa_window && (tap.bridge_swa_cell < 0 || tap.bridge_swa_cell > UINT32_MAX)) {
                    err = "missing sliding cache bridge cell";
                    return false;
                }
                const uint32_t new_cell = tap.last_k_idxs[0];
                if (out_phys_cells != nullptr) {
                    out_phys_cells->push_back(new_cell);
                }

                /* Advance logical KV pos of the newly decoded cell from cur_max+1 -> start_pos,
                 * and schedule exact -gap cancellation on build_graph_shift since K is already at start_pos. */
                tap.pending_k_shift_cancel.reserve(tap.pending_k_shift_cancel.size() + 1);
                llama_memory_seq_add(mem, seq_id, batch_pos, batch_pos + 1, gap);
                tap.pending_k_shift_cancel.push_back(
                    TapContext::PendingKShiftCancel{new_cell, start_pos, -static_cast<int32_t>(gap),
                                                    static_cast<uint32_t>(tap.bridge_swa_cell), seq_id}
                );
                if (only_one) return true;
                off = 1u;
            }
        }
        while (off < n_toks) {
            const size_t chunk = std::min<size_t>(n_ubatch, n_toks - off);
            const bool is_last = (off + chunk == n_toks);

            const bool do_gaze = enable_taps && is_last && capture_gaze;
            const bool do_wsig_last = enable_taps && is_last && capture_wsig_last;
            const bool do_wsig_mean = enable_taps && capture_wsig_mean;
            const bool do_eplh = enable_taps && is_last && capture_eplh && eplh.is_loaded();
            const bool do_k_idxs = enable_taps && (out_phys_cells != nullptr);
            const bool do_mask_l0 = enable_taps && is_last && capture_kq_mask_l0;

            tap.reset_step();
            tap.capture_gaze = do_gaze;
            tap.capture_wsig_last = do_wsig_last;
            tap.capture_wsig_mean = do_wsig_mean;
            tap.capture_eplh = do_eplh;
            tap.capture_k_idxs = do_k_idxs;
            tap.capture_kq_mask_l0 = do_mask_l0;
            tap.cur_kv_active = kv_active_after;
            if (do_gaze) {
                tap.hud_cells = hud_cells_opt ? *hud_cells_opt : std::vector<std::vector<uint32_t>>{};
                tap.page_cells = page_cells_opt ? *page_cells_opt : std::vector<std::vector<uint32_t>>{};
                prepare_warm_gaze();
            }

#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
            if ((seq_id == 0 || seq_id == 1) && g_fovea_fault_telemetry.in_commit_remount &&
                fault_env_enabled("FOVEA_KV_FAULT_SUSTAINED_OOM_REMOUNT")) {
                throw std::bad_alloc();
            }
            if ((seq_id == 0 || seq_id == 1) && off > 0u &&
                fault_env_enabled("FOVEA_KV_FAULT_APPEND_MID_CHUNK")) {
                err = "injected mid-chunk decode_chunked failure";
                return false;
            }
#endif
            llama_batch_ext *batch = llama_batch_ext_init(ctx);
            if (!batch) { err = "llama_batch_ext_init failed"; return false; }
            for (size_t i = 0; i < chunk; ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch, seq_id, toks[off + i]);
                if (idx < 0) {
                    llama_batch_ext_free(batch);
                    err = "llama_batch_ext_add_token failed";
                    return false;
                }
                const llama_pos p = start_pos + static_cast<llama_pos>(off + i);
                (void)llama_batch_ext_set_pos(batch, idx, &p);
                // Stock llama.cpp may prune the final residual to requested output rows.
                // Mean-pooling that layer (for multi-stream W_sig or Compass MEAN_ALL) needs every row.
                const bool compass_final_mean = tap.compass_enabled &&
                                                tap.compass_pool_mode == FOVEA_KV_COMPASS_POOL_MEAN_ALL &&
                                                tap.compass_tap_layer + 1 == static_cast<int32_t>(n_layer);
                const bool final_mean = compass_final_mean ||
                                        (tap.multi_stream && do_wsig_mean &&
                                         (resolved_wsig_layer + 1 == n_layer || tap.sweep));
                const bool want_out = final_mean || (is_last && want_last_logits && i + 1u == chunk);
                (void)llama_batch_ext_set_output_logits(batch, idx, want_out);
            }
            tap.k_shift_last_src1.fill(nullptr);
            const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            llama_batch_ext_free(batch);

            tap.capture_gaze = false;
            tap.capture_wsig_last = false;
            tap.capture_wsig_mean = false;
            tap.capture_eplh = false;
            tap.capture_k_idxs = false;
            tap.capture_kq_mask_l0 = false;
            tap.k_shift_last_src1.fill(nullptr);
            tap.finish_shift();

            if (rc != 0) {
                err = "llama_process failed with rc=" + std::to_string(rc);
                return false;
            }
            if (tap.compass_rc != FOVEA_KV_COMPASS_OK) {
                err = std::string("compass cb_eval error: ") + tap.cb_error;
                return false;
            }
            if (tap.has_cb_error()) {
                err = std::string("cb_eval error: ") + tap.cb_error;
                return false;
            }
            if (tap.compass_enabled && !tap.compass_seen) {
                err = "missing compass tap at l_out-" + std::to_string(tap.compass_tap_layer);
                return false;
            }
            if (do_k_idxs) {
                if (!tap.got_k_idxs || tap.last_k_idxs.size() != chunk) {
                    err = "missing or size-mismatched attn_inp_k_idxs capture";
                    return false;
                }
                out_phys_cells->insert(out_phys_cells->end(), tap.last_k_idxs.begin(), tap.last_k_idxs.end());
            }
            if (do_gaze && !tap.last_gaze.valid) {
                err = "missing kq_soft_max capture at gaze_layer L" + std::to_string(resolved_gaze_layer);
                return false;
            }
            if (do_wsig_last && !tap.last_wsig_seen) {
                err = "missing l_out capture at wsig_layer L" + std::to_string(resolved_wsig_layer);
                return false;
            }
            if (do_eplh && (!tap.last_sem_seen || !tap.last_final_seen)) {
                err = "missing l_out capture for EPLH0001";
                return false;
            }
            if (do_mask_l0 && !tap.got_kq_mask_l0) {
                err = "missing kq_mask probe at L0";
                return false;
            }
            off += chunk;
        }
        return true;
    }

    uint32_t total_pinned_tokens() const noexcept {
        uint32_t tot = 0u;
        for (const auto &kv : pool) tot += kv.second.n_tokens;
        return tot;
    }

    uint64_t total_phys_used_cells() const noexcept {
        const uint64_t non_band1_active =
            (cur_kv_active >= band1_mounted_tokens)
                ? static_cast<uint64_t>(cur_kv_active - band1_mounted_tokens)
                : static_cast<uint64_t>(cur_kv_active);
        return static_cast<uint64_t>(total_pinned_tokens()) + non_band1_active;
    }

    bool ensure_band0_in_seq(llama_seq_id target_seq, std::string &err, bool *out_seq_mutated = nullptr) {
        llama_memory_t mem = llama_get_memory(ctx);
        if (sink_toks.empty()) {
            band0_resident = true;
            return true;
        }
        if (arch.is_hybrid && band0_resident) {
            llama_memory_seq_cp(mem, sink_seq(sink_revision), target_seq, -1, -1);
            return true;
        }
        if (target_seq == active_seq && band0_resident &&
            llama_memory_seq_pos_min(mem, target_seq) == 0 &&
            llama_memory_seq_pos_max(mem, target_seq) >= static_cast<llama_pos>(sink_toks.size() - 1u)) {
            return true;
        }
        if (target_seq != active_seq && band0_resident &&
            llama_memory_seq_pos_min(mem, active_seq) == 0 &&
            llama_memory_seq_pos_max(mem, active_seq) >= static_cast<llama_pos>(sink_toks.size() - 1u)) {
            llama_memory_seq_cp(mem, active_seq, target_seq, 0, static_cast<llama_pos>(sink_toks.size()));
            return true;
        }
        if (out_seq_mutated) *out_seq_mutated = true;
        llama_memory_seq_rm(mem, target_seq, -1, -1);
        tap.discard_sequence(target_seq);
        sink_phys_cells.clear();
        if (!decode_chunked(sink_toks.data(), sink_toks.size(), 0, target_seq,
                            false, false, false, false, false, false, 0u,
                            nullptr, nullptr, enable_taps ? &sink_phys_cells : nullptr, err)) {
            band0_resident = false;
            return false;
        }
        band0_resident = true;
        return true;
    }

    struct SavedPageState {
        PoolPage *page = nullptr;
        fovea_kv_page_mode_t mode = FOVEA_KV_PAGE_INACTIVE;
        int32_t rope_delta = 0;
        uint64_t mount_order = 0u;
        uint64_t last_used_tick = 0u;
        int32_t mounted_pos_min = -1;
        int32_t mounted_pos_max = -1;
    };

    struct SavedMountedPage {
        PoolPage *page = nullptr;
        int32_t pos_min = -1;
        int32_t pos_max = -1;
    };

    struct Relocation {
        PoolPage *page;
        std::vector<uint32_t> old_cells;
    };

    struct Seq0TxSnapshot {
        std::vector<Relocation> moved;
        std::shared_ptr<const State> old_sink_state;
        uint64_t old_revision = 0;
        std::vector<SavedPageState> saved_pages;
        std::vector<SavedMountedPage> saved_mounted_pages;
        std::vector<std::string> saved_mounted_order;
        std::vector<uint32_t> saved_sink_phys_cells;
        std::vector<uint32_t> saved_hud_phys_cells;
        std::vector<uint32_t> saved_stream_phys_cells;
        std::vector<TapContext::PendingKShiftCancel> saved_k_shift_cancel;
        std::vector<float> saved_logits;
        std::vector<uint8_t> saved_seq0_kv;
        decltype(TapContext::last_gaze) saved_tap_gaze;
        std::vector<float> saved_tap_wsig;
        std::vector<float> saved_tap_sem;
        std::vector<float> saved_tap_final;
        uint64_t lru_clock = 0u;
        uint64_t mount_seq = 0u;
        uint32_t band1_mounted_tokens = 0u;
        uint32_t cur_kv_active = 0u;
        uint32_t cur_logical_pos = 0u;
        uint32_t band2_pos_start = 0u;
        double last_mount_us = 0.0;
        bool band0_resident = false;
        bool has_valid_logits = false;
        bool cached_logits_valid = false;
        bool hud_in_seq0 = false;
        bool tap_wsig_seen = false;
        bool tap_sem_seen = false;
        bool tap_final_seen = false;
        bool use_shadow_seq = false;
        bool shadow_built = false;
        llama_seq_id shadow_seq = 1;
        bool had_seq0_cells = false;
        bool had_non_band1_cells = false;
        bool seq0_mutated = false;
    };

    /* Pre-allocates the full rollback snapshot BEFORE any page or active_seq mutation.
     * Primary mode uses Shadow-Sequence Double Buffering (active_seq in {0,1}): remount builds
     * on shadow_seq while leaving active_seq 100% untouched, so rollback only runs seq_rm on
     * shadow_seq (LITERALLY ZERO heap allocations across our code AND libllama.so!).
     * Selects shadow mode ONLY when peak physical KV cells (existing pool+active + proposed new
     * non-Band-1 cells) fit inside n_ctx; otherwise falls back to fail-closed serialized backup. */
    bool capture_seq0_snapshot(Seq0TxSnapshot &snap, std::string &err,
                               bool force_serialized = false,
                               uint64_t proposed_new_non_band1_cells = UINT64_MAX) {
        snap.old_sink_state = sink_state;
        snap.old_revision = sink_revision;
        snap.saved_mounted_pages.clear();
        snap.saved_mounted_pages.reserve(mounted_order.size());
        for (const std::string &mpid : mounted_order) {
            auto it = pool.find(mpid);
            if (it == pool.end()) continue;
            PoolPage &pg = it->second;
            snap.saved_mounted_pages.push_back(SavedMountedPage{&pg, pg.mounted_pos_min, pg.mounted_pos_max});
        }
        snap.saved_mounted_order = mounted_order;
        snap.saved_sink_phys_cells = sink_phys_cells;
        snap.saved_hud_phys_cells = hud_phys_cells;
        snap.saved_stream_phys_cells = stream_phys_cells;
        snap.saved_k_shift_cancel = tap.pending_k_shift_cancel;
        snap.saved_logits = cached_logits;
        snap.saved_tap_gaze = tap.last_gaze;
        snap.saved_tap_wsig = tap.last_wsig_vec;
        snap.saved_tap_sem = tap.last_sem_vec;
        snap.saved_tap_final = tap.last_final_vec;
        snap.saved_seq0_kv.clear();
        snap.lru_clock = lru_clock;
        snap.mount_seq = mount_seq;
        snap.band1_mounted_tokens = band1_mounted_tokens;
        snap.cur_kv_active = cur_kv_active;
        snap.cur_logical_pos = cur_logical_pos;
        snap.band2_pos_start = band2_pos_start;
        snap.last_mount_us = last_mount_us;
        snap.band0_resident = band0_resident;
        snap.has_valid_logits = has_valid_logits;
        snap.cached_logits_valid = cached_logits_valid;
        snap.hud_in_seq0 = hud_in_seq0;
        snap.tap_wsig_seen = tap.last_wsig_seen;
        snap.tap_sem_seen = tap.last_sem_seen;
        snap.tap_final_seen = tap.last_final_seen;
        snap.use_shadow_seq = false;
        snap.shadow_built = false;
        snap.shadow_seq = shadow_seq_id();
        snap.had_seq0_cells = false;
        snap.had_non_band1_cells = false;
        snap.seq0_mutated = false;

        llama_memory_t mem = llama_get_memory(ctx);
        snap.had_seq0_cells = (llama_memory_seq_pos_min(mem, active_seq) >= 0);

        const uint64_t new_non_band1 =
            (proposed_new_non_band1_cells == UINT64_MAX)
                ? (static_cast<uint64_t>(sink_toks.size())
                   + static_cast<uint64_t>(hud_toks.size())
                   + (stream_active ? static_cast<uint64_t>(stream_toks.size()) : 0u))
                : proposed_new_non_band1_cells;
        const uint64_t peak_shadow_cells = total_phys_used_cells() + new_non_band1;
        bool try_shadow = (!force_serialized) && (peak_shadow_cells <= static_cast<uint64_t>(n_ctx));
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
        if (fault_env_enabled("FOVEA_KV_FAULT_FORCE_SERIALIZED_BACKUP")) {
            try_shadow = false;
        }
#endif
        if (try_shadow) {
            snap.use_shadow_seq = true;
            return true;
        }

        if (arch.is_hybrid) {
            err = "insufficient shadow space for atomic hybrid remount";
            return false;
        }
        if (snap.had_seq0_cells) {
            /* Fail-closed serialized backup of non-Band-1 cells (Band-0 + HUD + Band-2).
             * Band-1 pages remain resident in their own pool sequences, so excluding them
             * avoids duplicate slots and preserves exact physical slot order on restore! */
            struct TmpShadowCleaner {
                llama_memory_t m = nullptr;
                llama_seq_id s = 1;
                ~TmpShadowCleaner() noexcept {
                    if (m) llama_memory_seq_rm(m, s, -1, -1);
                }
            } tmp_clean{mem, snap.shadow_seq};

            llama_memory_seq_rm(mem, snap.shadow_seq, -1, -1);
            llama_memory_seq_cp(mem, active_seq, snap.shadow_seq, -1, -1);
            for (const auto &mp : snap.saved_mounted_pages) {
                if (mp.pos_min >= 0 && mp.pos_max >= mp.pos_min) {
                    llama_memory_seq_rm(mem, snap.shadow_seq,
                                        static_cast<llama_pos>(mp.pos_min),
                                        static_cast<llama_pos>(mp.pos_max + 1));
                }
            }
            snap.had_non_band1_cells = (llama_memory_seq_pos_min(mem, snap.shadow_seq) >= 0);
            if (snap.had_non_band1_cells) {
                const size_t sz = llama_state_seq_get_size(ctx, snap.shadow_seq);
                if (sz == 0u) {
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
                    ++g_fovea_fault_telemetry.serialized_backup_rejected;
#endif
                    err = "failed to compute active seq backup size before mutation";
                    return false;
                }
                snap.saved_seq0_kv.resize(sz);
                size_t wrote = llama_state_seq_get_data(ctx, snap.saved_seq0_kv.data(),
                                                        snap.saved_seq0_kv.size(), snap.shadow_seq);
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
                if (fault_env_enabled("FOVEA_KV_FAULT_INCOMPLETE_BACKUP")) {
                    wrote = sz / 2u;
                }
#endif
                if (wrote == 0u || wrote != sz) {
                    snap.saved_seq0_kv.clear();
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
                    ++g_fovea_fault_telemetry.serialized_backup_rejected;
#endif
                    err = "incomplete active seq serialized backup before mutation";
                    return false;
                }
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
                ++g_fovea_fault_telemetry.serialized_backup_used;
#endif
            }
        }
        return true;
    }

    void commit_seq0_snapshot_noexcept(Seq0TxSnapshot &snap) noexcept {
        if (snap.use_shadow_seq && snap.shadow_built && ctx) {
            // Each relocated page owns a whole scratch sequence until commit.
            for (auto &move : snap.moved) {
                auto &p = *move.page;
                auto mem = llama_get_memory(ctx);
                llama_memory_seq_rm(mem, p.seq_id, -1, -1);
                llama_memory_seq_cp(mem, relocation_seq(p), p.seq_id, -1, -1);
                llama_memory_seq_rm(mem, relocation_seq(p), -1, -1);
                p.cached_start = p.mounted_pos_min;
                p.sink_revision = sink_revision;
            }
            if (snap.old_revision != sink_revision) llama_memory_seq_rm(llama_get_memory(ctx), sink_seq(snap.old_revision), -1, -1);
            const llama_seq_id old_active = active_seq;
            active_seq = snap.shadow_seq;
            tap.discard_sequence(old_active);
            llama_memory_seq_rm(llama_get_memory(ctx), old_active, -1, -1);
            snap.shadow_built = false;
        }
    }

    /* Strictly noexcept, ZERO-allocation rollback. Restores all page states AND metadata
     * unconditionally (even on early planning rejection before seq0_mutated). In shadow-seq
     * mode, only calls llama_memory_seq_rm(shadow_seq) — ZERO operator new calls in the entire
     * process (including libllama.so) while active_seq remains 100% untouched! */
    void restore_seq0_snapshot_noexcept(Seq0TxSnapshot &snap) noexcept {
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
        struct RollbackWindowScope {
            RollbackWindowScope() noexcept {
                ++g_fovea_fault_telemetry.rollback_entered;
                g_fovea_fault_telemetry.in_rollback_window = true;
            }
            ~RollbackWindowScope() noexcept {
                g_fovea_fault_telemetry.in_rollback_window = false;
            }
        } rb_window_scope;
#endif
        for (const auto &sp : snap.saved_pages) {
            sp.page->mode = sp.mode;
            sp.page->rope_delta = sp.rope_delta;
            sp.page->mount_order = sp.mount_order;
            sp.page->last_used_tick = sp.last_used_tick;
            sp.page->mounted_pos_min = sp.mounted_pos_min;
            sp.page->mounted_pos_max = sp.mounted_pos_max;
        }
        for (const auto &mp : snap.saved_mounted_pages) {
            mp.page->mounted_pos_min = mp.pos_min;
            mp.page->mounted_pos_max = mp.pos_max;
        }

        /* Restore ALL metadata unconditionally (0 allocs via pointer swaps) so early planning
         * rejections can NEVER leave HUD/sink/stream bookkeeping cleared! */
        if (snap.old_revision != sink_revision) llama_memory_seq_rm(llama_get_memory(ctx), sink_seq(sink_revision), -1, -1);
        for (auto &move : snap.moved) {
            llama_memory_seq_rm(llama_get_memory(ctx), relocation_seq(*move.page), -1, -1);
            move.page->phys_cells.swap(move.old_cells);
        }
        sink_state.swap(snap.old_sink_state);
        sink_revision = snap.old_revision;
        mounted_order.swap(snap.saved_mounted_order);
        sink_phys_cells.swap(snap.saved_sink_phys_cells);
        hud_phys_cells.swap(snap.saved_hud_phys_cells);
        stream_phys_cells.swap(snap.saved_stream_phys_cells);
        if (snap.use_shadow_seq)
            tap.discard_sequence(snap.shadow_seq);
        else if (snap.seq0_mutated)
            // Serialized cells are restored without deferred position shifts.
            tap.discard_sequence(active_seq);
        else
            tap.pending_k_shift_cancel.swap(snap.saved_k_shift_cancel);
        cached_logits.swap(snap.saved_logits);
        std::swap(tap.last_gaze, snap.saved_tap_gaze);
        tap.last_wsig_vec.swap(snap.saved_tap_wsig);
        tap.last_sem_vec.swap(snap.saved_tap_sem);
        tap.last_final_vec.swap(snap.saved_tap_final);

        lru_clock = snap.lru_clock;
        mount_seq = snap.mount_seq;
        band0_resident = snap.band0_resident;
        band1_mounted_tokens = snap.band1_mounted_tokens;
        cur_kv_active = snap.cur_kv_active;
        cur_logical_pos = snap.cur_logical_pos;
        band2_pos_start = snap.band2_pos_start;
        last_mount_us = snap.last_mount_us;
        has_valid_logits = snap.has_valid_logits;
        cached_logits_valid = snap.cached_logits_valid;
        hud_in_seq0 = snap.hud_in_seq0;
        tap.last_wsig_seen = snap.tap_wsig_seen;
        tap.last_sem_seen = snap.tap_sem_seen;
        tap.last_final_seen = snap.tap_final_seen;

        if (!snap.seq0_mutated) {
            return;
        }

        llama_memory_t mem = llama_get_memory(ctx);
        for (const auto &mp : snap.saved_mounted_pages) {
            if (arch.is_hybrid) continue;
            const llama_pos src_min = llama_memory_seq_pos_min(mem, mp.page->seq_id);
            if (src_min >= 0 && mp.pos_min >= 0) {
                const llama_pos shift = static_cast<llama_pos>(mp.pos_min) - src_min;
                if (shift != 0) {
                    llama_memory_seq_add(mem, mp.page->seq_id, -1, -1, shift);
                }
            }
        }

        if (snap.use_shadow_seq) {
            if (snap.shadow_built) {
                llama_memory_seq_rm(mem, snap.shadow_seq, -1, -1);
                snap.shadow_built = false;
            }
            /* active_seq was NEVER touched — 0 operator new calls across entire process! */
            return;
        }

        llama_memory_seq_rm(mem, active_seq, -1, -1);
        if (!snap.had_seq0_cells) {
            return;
        }

        /* Checked serialized restoration fallback (non-Band-1 cells + Band-1 re-share) */
        if (snap.had_non_band1_cells) {
            const size_t expected_sz = snap.saved_seq0_kv.size();
            size_t restored = (expected_sz > 0u)
                                  ? llama_state_seq_set_data(ctx, snap.saved_seq0_kv.data(), expected_sz, active_seq)
                                  : 0u;
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
            if (fault_env_enabled("FOVEA_KV_FAULT_RESTORE_ZERO")) {
                restored = 0u;
            }
#endif
            if (restored == 0u || restored != expected_sz) {
                /* Fail closed: irrecoverable context loss — require explicit stream_begin/reset! */
                llama_memory_seq_rm(mem, active_seq, -1, -1);
                stream_active = false;
                stream_toks.clear();
                stream_phys_cells.clear();
                band2_pos_start = 0u;
                has_valid_logits = false;
                cached_logits_valid = false;
                hud_in_seq0 = false;
                hud_phys_cells.clear();
                band0_resident = false;
                sink_phys_cells.clear();
                band1_mounted_tokens = 0u;
                cur_kv_active = 0u;
                cur_logical_pos = 0u;
                mounted_order.clear();
                for (const auto &mp : snap.saved_mounted_pages) {
                    mp.page->mounted_pos_min = -1;
                    mp.page->mounted_pos_max = -1;
                }
                return;
            }
        }
        /* Re-share Band-1 mounted pages' exact physical cells into active_seq (no holes!) */
        for (const auto &mp : snap.saved_mounted_pages) {
            if (mp.pos_min >= 0 && mp.pos_max >= mp.pos_min &&
                llama_memory_seq_pos_min(mem, mp.page->seq_id) == static_cast<llama_pos>(mp.pos_min)) {
                llama_memory_seq_cp(mem, mp.page->seq_id, active_seq, -1, -1);
            }
        }
    }

    struct Seq0RollbackGuard {
        fovea_kv_handle *self = nullptr;
        Seq0TxSnapshot *snapshot = nullptr;
        bool active = true;
        ~Seq0RollbackGuard() noexcept {
            if (active && self && snapshot) {
                self->restore_seq0_snapshot_noexcept(*snapshot);
            }
        }
        void commit() noexcept {
            active = false;
            if (self && snapshot) {
                self->commit_seq0_snapshot_noexcept(*snapshot);
            }
        }
    };

    bool remount_seq0(bool redecode_hud_and_stream, std::string &err, Seq0TxSnapshot *snap_opt = nullptr) {
        const double t0 = now_us();
        if (snap_opt) snap_opt->seq0_mutated = false;

        /* Phase A: 100% read-only planning, validation, and pre-allocation BEFORE mutating
         * any PoolPage mounted_pos_min/max or KV sequence! */
        const uint32_t n_b0 = static_cast<uint32_t>(sink_toks.size());
        std::vector<PoolPage *> bokeh_pages;
        std::vector<PoolPage *> sharp_pages;
        bokeh_pages.reserve(pool.size());
        sharp_pages.reserve(pool.size());
        for (auto &kv : pool) {
            if (kv.second.mode == FOVEA_KV_PAGE_BOKEH) bokeh_pages.push_back(&kv.second);
            else if (kv.second.mode == FOVEA_KV_PAGE_SHARP) sharp_pages.push_back(&kv.second);
        }
        auto by_mount_order = [](const PoolPage *a, const PoolPage *b) {
            if (a->mount_order != b->mount_order) return a->mount_order < b->mount_order;
            return a->page_id < b->page_id;
        };
        std::sort(bokeh_pages.begin(), bokeh_pages.end(), by_mount_order);
        std::sort(sharp_pages.begin(), sharp_pages.end(), by_mount_order);

        uint64_t sim_pos = n_b0;
        uint32_t sim_b1 = 0u;
        for (const PoolPage *p : bokeh_pages) {
            sim_pos += p->n_tokens + static_cast<uint32_t>(p->rope_delta);
            sim_b1 += p->n_tokens;
        }
        for (const PoolPage *p : sharp_pages) {
            sim_pos += p->n_tokens;
            sim_b1 += p->n_tokens;
        }
        const uint32_t extra_hud = redecode_hud_and_stream ? static_cast<uint32_t>(hud_toks.size()) : 0u;
        const uint32_t extra_b2 = (redecode_hud_and_stream && stream_active) ? static_cast<uint32_t>(stream_toks.size()) : 0u;
        if (exceeds_window(sim_pos + extra_hud + extra_b2))
            throw std::invalid_argument("mounted layout exceeds sliding window");
        if (sim_pos + extra_hud + extra_b2 + 4u >= n_ctx) {
            err = "mounted layout exceeds n_ctx budget";
            return false;
        }
        const uint64_t new_phys_cells = static_cast<uint64_t>(total_pinned_tokens())
                                      + static_cast<uint64_t>(n_b0)
                                      + static_cast<uint64_t>(extra_hud)
                                      + static_cast<uint64_t>(extra_b2);
        if (new_phys_cells > static_cast<uint64_t>(n_ctx)) {
            err = "mounted layout exceeds physical KV capacity";
            return false;
        }

        llama_memory_t mem = llama_get_memory(ctx);
        for (const PoolPage *p : bokeh_pages) {
            if (!arch.is_hybrid && llama_memory_seq_pos_min(mem, p->seq_id) < 0) {
                err = "pool slot KV unexpectedly empty for page: " + p->page_id;
                return false;
            }
        }
        for (const PoolPage *p : sharp_pages) {
            if (!arch.is_hybrid && llama_memory_seq_pos_min(mem, p->seq_id) < 0) {
                err = "pool slot KV unexpectedly empty for page: " + p->page_id;
                return false;
            }
        }

        std::vector<std::string> new_mounted_order;
        new_mounted_order.reserve(bokeh_pages.size() + sharp_pages.size());
        for (const PoolPage *p : bokeh_pages) new_mounted_order.push_back(p->page_id);
        for (const PoolPage *p : sharp_pages) new_mounted_order.push_back(p->page_id);

        const bool on_shadow = (snap_opt != nullptr && snap_opt->use_shadow_seq);
        const llama_seq_id dst_seq = on_shadow ? snap_opt->shadow_seq : active_seq;

        /* Phase B: Build new layout onto dst_seq (shadow_seq leaves active_seq 100% untouched!) */
        if (snap_opt) {
            snap_opt->seq0_mutated = true;
            if (on_shadow) snap_opt->shadow_built = true;
        }
        if (on_shadow) {
            llama_memory_seq_rm(mem, dst_seq, -1, -1);
            tap.discard_sequence(dst_seq);
        }
        const bool new_sinks = arch.is_hybrid && !band0_resident;
        if (!ensure_band0_in_seq(dst_seq, err, snap_opt ? &snap_opt->seq0_mutated : nullptr)) return false;

        if (new_sinks) {
            sink_state = std::make_shared<State>(recurrent(dst_seq));
            ++sink_revision;
            llama_memory_seq_cp(mem, dst_seq, sink_seq(sink_revision), -1, -1);
        }
        for (auto &kv : pool) {
            kv.second.mounted_pos_min = -1;
            kv.second.mounted_pos_max = -1;
        }

        if (!on_shadow) {
            if (n_b0 == 0u) {
                llama_memory_seq_rm(mem, dst_seq, -1, -1);
                tap.discard_sequence(dst_seq);
            } else {
                llama_memory_seq_rm(mem, dst_seq, static_cast<llama_pos>(n_b0), -1);
                tap.prune_k_shift_cancel_ge(static_cast<llama_pos>(n_b0));
            }
        }

        hud_phys_cells.clear();
        hud_in_seq0 = false;
        uint32_t cur_pos = n_b0;
        uint32_t cur_active = n_b0;

        auto mount_one = [&](PoolPage *p) -> bool {
            if (arch.is_hybrid) {
                if (!on_shadow) { err = "hybrid requires shadow"; return false; }
                if (p->cached_start == static_cast<llama_pos>(cur_pos) && p->sink_revision == sink_revision) {
                    llama_memory_seq_cp(mem, p->seq_id, dst_seq, -1, -1);
                } else {
                    // Register before encoding so an exception also releases a partial page.
                    snap_opt->moved.push_back({p, {}});
                    snap_opt->moved.back().old_cells.swap(p->phys_cells);
                    const auto scratch = relocation_seq(*p);
                    std::vector<uint32_t> cells;
                    if (!encode_hybrid(p->tokens, scratch, cur_pos, false, cells, err)) return false;
                    llama_memory_seq_cp(mem, scratch, dst_seq, -1, -1);
                    p->phys_cells.swap(cells);
                }
            } else {
                const llama_pos src_min = llama_memory_seq_pos_min(mem, p->seq_id);
                const llama_pos shift = static_cast<llama_pos>(cur_pos) - src_min;
                if (shift != 0) {
                    if (src_min == 0 && !p->has_shifted && p->canonical_image.empty()) {
                        std::vector<uint8_t> image;
                        // Oversized pages remain mountable even when CKVP cannot serialize them.
                        const size_t size = llama_state_seq_get_size(ctx, p->seq_id);
                        if (size <= CKVP_MAX_FILE_BYTES) {
                            image.resize(size);
                            if (!size || llama_state_seq_get_data(ctx, image.data(), size, p->seq_id) != size) {
                                err = "cannot preserve canonical page image";
                                return false;
                            }
                            p->canonical_image.swap(image);
                        }
                    }
                    llama_memory_seq_add(mem, p->seq_id, -1, -1, shift);
                    p->has_shifted = true;
                }
                llama_memory_seq_cp(mem, p->seq_id, dst_seq, -1, -1);
            }
            p->mounted_pos_min = static_cast<int32_t>(cur_pos);
            p->mounted_pos_max = static_cast<int32_t>(cur_pos + p->n_tokens - 1u);
            cur_active += p->n_tokens;
            cur_pos += p->n_tokens + (p->mode == FOVEA_KV_PAGE_BOKEH ? static_cast<uint32_t>(p->rope_delta) : 0u);
            return true;
        };

        for (PoolPage *p : bokeh_pages) if (!mount_one(p)) return false;
        for (PoolPage *p : sharp_pages) if (!mount_one(p)) return false;
        if (arch.is_hybrid && sim_b1) {
            finish_splice(dst_seq, cur_pos);
        }

        mounted_order.swap(new_mounted_order);
        band1_mounted_tokens = sim_b1;
        cur_kv_active = cur_active;
        cur_logical_pos = cur_pos;
        has_valid_logits = false;
        cached_logits_valid = false;
        last_mount_us = now_us() - t0;

#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
        if (fault_env_enabled("FOVEA_KV_FAULT_REMOUNT_AFTER_SEQ0")) {
            err = "injected late remount_seq0 failure";
            return false;
        }
#endif

        if (!redecode_hud_and_stream) {
            return true;
        }

        if (!hud_toks.empty()) {
            const uint32_t next_active = cur_kv_active + static_cast<uint32_t>(hud_toks.size());
            if (!decode_chunked(hud_toks.data(), hud_toks.size(), static_cast<llama_pos>(cur_logical_pos), dst_seq,
                                false, false, false, false, false, false, next_active,
                                nullptr, nullptr, enable_taps ? &hud_phys_cells : nullptr, err)) {
                return false;
            }
            cur_kv_active = next_active;
            cur_logical_pos += static_cast<uint32_t>(hud_toks.size());
            hud_in_seq0 = true;
        }

        band2_pos_start = cur_logical_pos;
        if (stream_active && !stream_toks.empty()) {
            stream_phys_cells.clear();
            const uint32_t next_active = cur_kv_active + static_cast<uint32_t>(stream_toks.size());
            std::vector<std::string> h_labels, p_labels;
            std::vector<std::vector<uint32_t>> h_cells, p_cells;
            fill_gaze_cell_maps(h_labels, h_cells, p_labels, p_cells);
            if (!decode_chunked(stream_toks.data(), stream_toks.size(), static_cast<llama_pos>(cur_logical_pos), dst_seq,
                                true, false, false, false, false, false, next_active,
                                &h_cells, &p_cells, enable_taps ? &stream_phys_cells : nullptr, err)) {
                return false;
            }
            cur_kv_active = next_active;
            cur_logical_pos += static_cast<uint32_t>(stream_toks.size());
            has_valid_logits = true;
            capture_live_logits_noexcept();
        }
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
        if (on_shadow && fault_env_enabled("FOVEA_KV_FAULT_AFTER_SHADOW_DECODE")) {
            err = "injected failure after shadow decode";
            return false;
        }
#endif
        return true;
    }

    bool refresh_seq0_last_logits(std::string &err) {
        if (!stream_active || stream_toks.empty() || cur_logical_pos == 0u) return true;
        llama_memory_t mem = llama_get_memory(ctx);
        const llama_seq_id live_seq = active_seq;
        const llama_seq_id pin_seq = shadow_seq_id();
        const llama_pos last_pos = static_cast<llama_pos>(cur_logical_pos - 1u);
        const llama_token last_tok = stream_toks.back();

        /* Pin the live last_pos cell in pin_seq and save pre-call shift/cell state BEFORE
         * seq_rm so any failure or exception restores the exact cell and cached logits! */
        std::vector<TapContext::PendingKShiftCancel> saved_k_shift = tap.pending_k_shift_cancel;
        const bool had_last_cell = !stream_phys_cells.empty();
        const uint32_t saved_last_cell = had_last_cell ? stream_phys_cells.back() : 0u;
        const bool saved_has_logits = has_valid_logits;
        const bool saved_cached_ok = cached_logits_valid;

        llama_memory_seq_rm(mem, pin_seq, -1, -1);
        llama_memory_seq_cp(mem, live_seq, pin_seq, last_pos, last_pos + 1);

        struct RefreshGuard {
            fovea_kv_handle *self = nullptr;
            llama_memory_t mem_handle = nullptr;
            llama_seq_id live = 0;
            llama_seq_id pin = 1;
            llama_pos pos = -1;
            std::vector<TapContext::PendingKShiftCancel> *k_shift = nullptr;
            bool restore_cell = false;
            uint32_t prev_cell = 0u;
            bool prev_has_logits = false;
            bool prev_cached_ok = false;
            bool active = true;
            ~RefreshGuard() noexcept {
                if (active && self && mem_handle) {
                    llama_memory_seq_rm(mem_handle, live, pos, pos + 1);
                    bool restored_ok = false;
                    try {
                        llama_memory_seq_cp(mem_handle, pin, live, pos, pos + 1);
                        restored_ok = (llama_memory_seq_pos_max(mem_handle, live) >= pos);
                    } catch (...) {
                        restored_ok = false;
                    }
                    llama_memory_seq_rm(mem_handle, pin, -1, -1);
                    if (restored_ok) {
                        if (k_shift) self->tap.pending_k_shift_cancel.swap(*k_shift);
                        if (restore_cell && !self->stream_phys_cells.empty()) {
                            self->stream_phys_cells.back() = prev_cell;
                        }
                        self->has_valid_logits = prev_has_logits;
                        self->cached_logits_valid = prev_cached_ok;
                    } else {
                        /* Fail closed: live last cell could not be restored! */
                        llama_memory_seq_rm(mem_handle, live, -1, -1);
                        self->stream_active = false;
                        self->stream_toks.clear();
                        self->stream_phys_cells.clear();
                        self->band2_pos_start = 0u;
                        self->has_valid_logits = false;
                        self->cached_logits_valid = false;
                        self->hud_in_seq0 = false;
                        self->hud_phys_cells.clear();
                        self->band0_resident = false;
                        self->sink_phys_cells.clear();
                        self->band1_mounted_tokens = 0u;
                        self->cur_kv_active = 0u;
                        self->cur_logical_pos = 0u;
                        self->mounted_order.clear();
                    }
                }
            }
            void commit() noexcept {
                active = false;
                if (mem_handle) llama_memory_seq_rm(mem_handle, pin, -1, -1);
            }
        } refresh_guard{this, mem, live_seq, pin_seq, last_pos, &saved_k_shift, had_last_cell, saved_last_cell,
                        saved_has_logits, saved_cached_ok, true};

        if (!llama_memory_seq_rm(mem, live_seq, last_pos, last_pos + 1)) {
            err = "refresh_seq0_last_logits: seq_rm failed";
            return false;
        }
        tap.prune_k_shift_cancel_range(last_pos, last_pos + 1);
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
        if (fault_env_enabled("FOVEA_KV_FAULT_REFRESH_FAIL")) {
            err = "injected failure inside refresh_seq0_last_logits";
            return false;
        }
#endif
        std::vector<uint32_t> refreshed_cell;
        if (!decode_chunked(&last_tok, 1u, last_pos, live_seq,
                            true, false, false, false, false, false, cur_kv_active,
                            nullptr, nullptr, enable_taps ? &refreshed_cell : nullptr, err)) {
            return false;
        }
        if (enable_taps && !stream_phys_cells.empty() && refreshed_cell.size() == 1u) {
            stream_phys_cells.back() = refreshed_cell[0];
        }
        has_valid_logits = true;
        capture_live_logits_noexcept();
        refresh_guard.commit();
        return true;
    }

    /* Non-mutating admission pre-check before touching staging_seq or any existing slot! */
    fovea_kv_status_t precheck_pool_admission(const std::string &incoming_page_id, uint32_t incoming_tokens) noexcept {
        if (incoming_tokens == 0u || incoming_tokens > band1_pool_cap) {
            return fail_cstr(FOVEA_KV_ERR_POOL_FULL, "page token count exceeds band1_pool_cap");
        }
        auto existing = pool.find(incoming_page_id);
        const bool is_replace = (existing != pool.end());
        const uint32_t existing_tokens = is_replace ? existing->second.n_tokens : 0u;
        const uint32_t cur_slots = static_cast<uint32_t>(pool.size());
        const uint32_t cur_toks = total_pinned_tokens();
        const uint32_t projected_slots = is_replace ? cur_slots : (cur_slots + 1u);
        const uint32_t projected_toks = cur_toks - existing_tokens + incoming_tokens;
        if (!auto_evict_lru && (projected_slots > band1_max_slots || projected_toks > band1_pool_cap)) {
            return fail_cstr(FOVEA_KV_ERR_POOL_FULL, "Band 1 pool full (auto_evict_lru=false)");
        }
        return FOVEA_KV_OK;
    }

    /* Commit a fully-staged page from staging_seq into a pool slot with TRUE all-or-nothing
     * multi-victim transaction semantics:
     * 1. Plan all LRU victims and pre-allocate ALL bookkeeping (saved page states, seq-0 rollback
     *    snapshot, and destination std::map node) read-only BEFORE mutating any page or seq 0.
     * 2. Arm the exception-safe, non-allocating RAII rollback guard BEFORE the very first mutation,
     *    tentatively unmount replaced page + mounted victims, and run remount_seq0 ONCE.
     * 3. On ANY exception or failure (OOM or remount failure), restore every page's mode/delta/
     *    positions and seq 0 KV cleanly with zero allocations, and clear staging_seq.
     * 4. Point-of-no-return: strictly noexcept, zero-allocation KV removals, map erase, staging
     *    copy, noexcept move-assignment, and noexcept node_type insertion. */
    fovea_kv_status_t commit_staged_page(PoolPage &&staged, fovea_kv_page_meta_t *out_meta) {
        llama_memory_t mem = llama_get_memory(ctx);
        struct StagingGuard {
            llama_memory_t mem_handle = nullptr;
            llama_seq_id seq = -1;
            bool active = true;
            ~StagingGuard() noexcept {
                if (active && mem_handle) llama_memory_seq_rm(mem_handle, seq, -1, -1);
            }
        } staging_guard{mem, staging_seq, true};

        using PoolIter = std::map<std::string, PoolPage>::iterator;
        const std::string &pid = staged.page_id;
        const uint32_t incoming_tokens = staged.n_tokens;

        auto existing = pool.find(pid);
        const bool is_replace = (existing != pool.end());
        const uint32_t existing_tokens = is_replace ? existing->second.n_tokens : 0u;

        /* Phase 1: 100% read-only LRU victim planning */
        std::vector<PoolIter> victim_iters;
        victim_iters.reserve(pool.size());
        uint32_t sim_slots = is_replace ? static_cast<uint32_t>(pool.size())
                                        : (static_cast<uint32_t>(pool.size()) + 1u);
        uint32_t sim_toks = total_pinned_tokens() - existing_tokens + incoming_tokens;

        auto is_chosen = [&](PoolIter cand) noexcept -> bool {
            for (PoolIter v : victim_iters) {
                if (v == cand) return true;
            }
            return false;
        };

        while (sim_slots > band1_max_slots || sim_toks > band1_pool_cap) {
            if (!auto_evict_lru) {
                return fail_cstr(FOVEA_KV_ERR_POOL_FULL, "Band 1 pool full (auto_evict_lru=false)");
            }
            PoolIter best_it = pool.end();
            uint64_t best_tick = std::numeric_limits<uint64_t>::max();
            for (auto it = pool.begin(); it != pool.end(); ++it) {
                if (it == existing || is_chosen(it)) continue;
                if (it->second.mode == FOVEA_KV_PAGE_INACTIVE && it->second.last_used_tick < best_tick) {
                    best_tick = it->second.last_used_tick;
                    best_it = it;
                }
            }
            if (best_it == pool.end()) {
                for (auto it = pool.begin(); it != pool.end(); ++it) {
                    if (it == existing || is_chosen(it)) continue;
                    if (it->second.last_used_tick < best_tick) {
                        best_tick = it->second.last_used_tick;
                        best_it = it;
                    }
                }
            }
            if (best_it == pool.end()) {
                return fail_cstr(FOVEA_KV_ERR_POOL_FULL, "no evictable Band 1 slot found");
            }
            victim_iters.push_back(best_it);
            sim_slots -= 1u;
            sim_toks -= best_it->second.n_tokens;
        }

        /* Determine target_seq read-only BEFORE any mutation */
        llama_seq_id target_seq = -1;
        if (is_replace) {
            target_seq = existing->second.seq_id;
        } else {
            for (uint32_t i = 0u; i < band1_max_slots; ++i) {
                const llama_seq_id cand = static_cast<llama_seq_id>(POOL_SEQ_FIRST + i);
                bool used = false;
                for (auto it = pool.begin(); it != pool.end(); ++it) {
                    if (is_chosen(it)) continue;
                    if (it->second.seq_id == cand) { used = true; break; }
                }
                if (!used) { target_seq = cand; break; }
            }
            if (target_seq < 0) {
                return fail_cstr(FOVEA_KV_ERR_POOL_FULL, "no free Band 1 seq_id slot");
            }
        }

        /* Phase 1b: Pre-allocate ALL rollback bookkeeping AND destination map node BEFORE
         * touching any victim mode, replaced page mode, or active_seq! Arm Seq0RollbackGuard
         * immediately after capture_seq0_snapshot so shadow_seq is always cleaned up on any
         * exception (even during Phase 1b). */
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
        ++g_fovea_fault_telemetry.admission_entered;
#endif
        Seq0TxSnapshot snap;
        std::string snap_err;
        const uint64_t commit_shadow_need = static_cast<uint64_t>(incoming_tokens)
                                          + static_cast<uint64_t>(sink_toks.size())
                                          + static_cast<uint64_t>(hud_toks.size())
                                          + (stream_active ? static_cast<uint64_t>(stream_toks.size()) : 0u);
        if (!capture_seq0_snapshot(snap, snap_err, false, commit_shadow_need)) {
            return fail(FOVEA_KV_ERR_INTERNAL, snap_err);
        }
        Seq0RollbackGuard tx_guard{this, &snap, true};
        snap.saved_pages.reserve(victim_iters.size() + 1u);

        if (is_replace && existing->second.mode != FOVEA_KV_PAGE_INACTIVE) {
            PoolPage &ep = existing->second;
            snap.saved_pages.push_back(SavedPageState{
                &ep, ep.mode, ep.rope_delta, ep.mount_order, ep.last_used_tick,
                ep.mounted_pos_min, ep.mounted_pos_max
            });
        }
        for (PoolIter vit : victim_iters) {
            PoolPage &vp = vit->second;
            if (vp.mode != FOVEA_KV_PAGE_INACTIVE) {
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
                if (snap.saved_pages.size() == 1u && fault_env_enabled("FOVEA_KV_FAULT_POOL_OOM_PHASE2")) {
                    throw std::bad_alloc();
                }
#endif
                snap.saved_pages.push_back(SavedPageState{
                    &vp, vp.mode, vp.rope_delta, vp.mount_order, vp.last_used_tick,
                    vp.mounted_pos_min, vp.mounted_pos_max
                });
            }
        }

        std::map<std::string, PoolPage>::node_type extracted_node;
        if (!is_replace) {
            std::map<std::string, PoolPage> staged_node_holder;
            staged_node_holder.emplace(pid, PoolPage{});
            extracted_node = staged_node_holder.extract(staged_node_holder.begin());
        }

        /* Phase 2: Tentatively unmount replaced page + mounted victims and remount seq 0 ONCE. */
        for (auto &sp : snap.saved_pages) {
            sp.page->mode = FOVEA_KV_PAGE_INACTIVE;
            sp.page->rope_delta = 0;
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
            ++g_fovea_fault_telemetry.victims_demoted;
#endif
        }

        if (!snap.saved_pages.empty()) {
            std::string rerr;
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
            struct CommitRemountScope {
                CommitRemountScope() noexcept { g_fovea_fault_telemetry.in_commit_remount = true; }
                ~CommitRemountScope() noexcept { g_fovea_fault_telemetry.in_commit_remount = false; }
            } commit_remount_scope;
#endif
            if (!remount_seq0(stream_active, rerr, &snap)) {
                return fail(FOVEA_KV_ERR_INTERNAL, rerr);
            }
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
            if (fault_env_enabled("FOVEA_KV_FAULT_POOL_OOM_AFTER_REMOUNT")) {
                throw std::bad_alloc();
            }
#endif
        }

        /* Phase 3/4: Point of No Return (100% noexcept, ZERO heap allocations — cannot fail!) */
        tx_guard.commit();
        staging_guard.active = false;
        for (PoolIter vit : victim_iters) {
            llama_memory_seq_rm(mem, vit->second.seq_id, -1, -1);
            pool.erase(vit);
            evictions_total += 1u;
        }

        /* Move committed KV from staging_seq -> target_seq (preserves exact phys_cells!) */
        llama_memory_seq_rm(mem, target_seq, -1, -1);
        llama_memory_seq_cp(mem, staging_seq, target_seq, -1, -1);
        llama_memory_seq_rm(mem, staging_seq, -1, -1);

        staged.seq_id = target_seq;
        staged.mode = FOVEA_KV_PAGE_INACTIVE;
        staged.rope_delta = 0;
        staged.mounted_pos_min = -1;
        staged.mounted_pos_max = -1;
        staged.last_used_tick = ++lru_clock;

        if (is_replace) {
            existing->second = std::move(staged);
            fill_page_meta(existing->second, out_meta);
        } else {
            extracted_node.mapped() = std::move(staged);
            auto ins = pool.insert(std::move(extracted_node));
            fill_page_meta(ins.position->second, out_meta);
        }
        return FOVEA_KV_OK;
    }

    fovea_kv_status_t evict_page_internal(const std::string &page_id) {
        auto it = pool.find(page_id);
        if (it == pool.end()) {
            return fail(FOVEA_KV_ERR_NOT_FOUND, "unknown page_id: " + page_id);
        }
        const bool was_mounted = (it->second.mode != FOVEA_KV_PAGE_INACTIVE);
        const llama_seq_id seq_id = it->second.seq_id;

        if (was_mounted) {
            Seq0TxSnapshot snap;
            std::string snap_err;
            if (!capture_seq0_snapshot(snap, snap_err)) {
                return fail(FOVEA_KV_ERR_INTERNAL, snap_err);
            }
            Seq0RollbackGuard tx_guard{this, &snap, true};
            snap.saved_pages.reserve(1u);
            snap.saved_pages.push_back(SavedPageState{
                &it->second, it->second.mode, it->second.rope_delta,
                it->second.mount_order, it->second.last_used_tick,
                it->second.mounted_pos_min, it->second.mounted_pos_max
            });

            it->second.mode = FOVEA_KV_PAGE_INACTIVE;
            it->second.rope_delta = 0;

            std::string rerr;
            if (!remount_seq0(stream_active, rerr, &snap)) {
                return fail(FOVEA_KV_ERR_INTERNAL, rerr);
            }
            tx_guard.commit();
        }

        llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);
        pool.erase(it);
        evictions_total += 1u;
        return FOVEA_KV_OK;
    }

    static void fill_page_meta(const PoolPage &p, fovea_kv_page_meta_t *out) noexcept {
        if (!out) return;
        std::memset(out, 0, sizeof(*out));
        out->n_tokens = p.n_tokens;
        out->seq_id = static_cast<int32_t>(p.seq_id);
        out->mode = p.mode;
        out->rope_delta = p.rope_delta;
        out->pos_min = p.mounted_pos_min;
        out->pos_max = p.mounted_pos_max;
        out->wsig_dim = static_cast<uint32_t>(p.wsig.size());
        hex_encode_fixed(p.content_sha256, 32u, out->content_sha256, FOVEA_KV_SHA256_HEX_LEN);
    }
};

/* ---------------- C ABI Exception Firewall Helpers ---------------- */

#define FOVEA_C_TRY try {

#define FOVEA_C_CATCH_HANDLE(h_ptr) \
    } catch (const std::bad_alloc &) { \
        if (h_ptr) (h_ptr)->set_err_cstr("out of host memory"); \
        return FOVEA_KV_ERR_OOM; \
    } catch (const std::invalid_argument &e) { \
        if (h_ptr) (h_ptr)->set_err_cstr(e.what()); \
        return FOVEA_KV_ERR_INVALID_ARG; \
    } catch (const std::exception &e) { \
        if (h_ptr) (h_ptr)->set_err_cstr(e.what()); \
        return FOVEA_KV_ERR_INTERNAL; \
    } catch (...) { \
        if (h_ptr) (h_ptr)->set_err_cstr("unknown internal C++ exception"); \
        return FOVEA_KV_ERR_INTERNAL; \
    }

#define FOVEA_C_CATCH_ERRBUF(eb, ec) \
    } catch (const std::bad_alloc &) { \
        write_err_buf_cstr((eb), (ec), "out of host memory"); \
        return FOVEA_KV_ERR_OOM; \
    } catch (const std::exception &e) { \
        write_err_buf_cstr((eb), (ec), e.what()); \
        return FOVEA_KV_ERR_INTERNAL; \
    } catch (...) { \
        write_err_buf_cstr((eb), (ec), "unknown internal C++ exception"); \
        return FOVEA_KV_ERR_INTERNAL; \
    }

bool read_profile_bytes(const char *path, std::vector<uint8_t> &data) {
    std::string error;
    return read_file_strict(path, FOVEA_KV_PROFILE_CAP - 1, data, error, O_NOFOLLOW);
}

static bool file_digest(const char *model_path, std::array<uint8_t, 32> &file_sha, uint64_t &fsz,
                  std::string &err, bool allow_cache) {
    struct ModelFileHashEntry {
        uint64_t size = 0u;
        int64_t mtime_sec = 0;
        int64_t mtime_nsec = 0;
        dev_t device{};
        ino_t inode{};
        timespec change{};
        std::array<uint8_t, 32> sha256{};
    };
    static std::mutex g_model_hash_mu;
    static std::unordered_map<std::string, ModelFileHashEntry> g_model_hash_cache;

    char canon_buf[4096];
    const char *rp = ::realpath(model_path, canon_buf);
    const std::string cache_key = (rp != nullptr) ? std::string(rp) : std::string(model_path);

    const int fd = ::open(model_path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        err = std::string("model fingerprint open failed: ") + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        ::close(fd);
        err = "model fingerprint fstat failed";
        return false;
    }
    fsz = static_cast<uint64_t>(st.st_size);
    const int64_t mt_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    const int64_t mt_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);

    bool cache_hit = false;
    if (allow_cache) {
        std::lock_guard<std::mutex> lk(g_model_hash_mu);
        auto it = g_model_hash_cache.find(cache_key);
        if (it != g_model_hash_cache.end() &&
            it->second.size == fsz &&
            it->second.mtime_sec == mt_sec &&
            it->second.mtime_nsec == mt_nsec &&
            it->second.device == st.st_dev && it->second.inode == st.st_ino &&
            it->second.change.tv_sec == st.st_ctim.tv_sec &&
            it->second.change.tv_nsec == st.st_ctim.tv_nsec) {
            file_sha = it->second.sha256;
            cache_hit = true;
        }
    }

    if (!cache_hit) {
        std::vector<uint8_t> buf;
        try { buf.resize(MODEL_FP_CHUNK_BYTES); }
        catch (...) { ::close(fd); throw; }
        EVP_MD_CTX *fctx = EVP_MD_CTX_new();
        if (!fctx || EVP_DigestInit_ex(fctx, EVP_sha256(), nullptr) != 1) {
            if (fctx) EVP_MD_CTX_free(fctx);
            ::close(fd);
            err = "model full-file SHA-256 init failed";
            return false;
        }
        uint64_t total_read = 0u;
        bool f_ok = true;
        while (true) {
            const ssize_t n = ::read(fd, buf.data(), buf.size());
            if (n < 0) {
                if (errno == EINTR) continue;
                f_ok = false;
                break;
            }
            if (n == 0) break;
            if (EVP_DigestUpdate(fctx, buf.data(), static_cast<size_t>(n)) != 1) {
                f_ok = false;
                break;
            }
            total_read += static_cast<uint64_t>(n);
        }
        unsigned int flen = 0u;
        f_ok = f_ok && (total_read == fsz) &&
               (EVP_DigestFinal_ex(fctx, file_sha.data(), &flen) == 1) && (flen == 32u);
        EVP_MD_CTX_free(fctx);
        if (!f_ok) {
            ::close(fd);
            err = "model full-file SHA-256 read/finalize failed";
            return false;
        }
        ::close(fd);
        if (allow_cache) {
            std::lock_guard<std::mutex> lk(g_model_hash_mu);
            g_model_hash_cache[cache_key] = ModelFileHashEntry{
                fsz, mt_sec, mt_nsec, st.st_dev, st.st_ino, st.st_ctim, file_sha
            };
        }
    } else {
        ::close(fd);
    }
    return true;
}

bool model_digest(const char *path, std::array<uint8_t, 32> &digest, uint64_t &size,
                  std::string &err, bool allow_cache) {
    if (!file_digest(path, digest, size, err, allow_cache)) return false;
    int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) { err = "cannot inspect model metadata"; return false; }
    auto close_file = [](FILE *f) { std::fclose(f); };
    std::unique_ptr<FILE, decltype(close_file)> file(::fdopen(fd, "rb"), close_file);
    if (!file) { ::close(fd); err = "cannot inspect model metadata"; return false; }
    char magic[4];
    if (std::fread(magic, 1, sizeof(magic), file.get()) != sizeof(magic) ||
        std::memcmp(magic, "GGUF", 4) != 0) return true;
    std::rewind(file.get());
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
        gguf_init_from_file_ptr(file.get(), {true, nullptr}), gguf_free);
    if (!meta) { err = "invalid GGUF metadata"; return false; }
    const auto key = gguf_find_key(meta.get(), "split.count");
    if (key < 0) return true;
    if (gguf_get_kv_type(meta.get(), key) != GGUF_TYPE_UINT16) {
        err = "invalid GGUF split count"; return false;
    }
    const int count = gguf_get_val_u16(meta.get(), key);
    if (count <= 1) return count == 1;
    std::vector<char> prefix(std::strlen(path) + 1), name(prefix.size());
    if (llama_split_prefix(prefix.data(), prefix.size(), path, 0, count) <= 0) {
        err = "expected first GGUF shard"; return false;
    }
    std::vector<std::array<uint8_t, 32>> shards(count);
    shards.front() = digest;
    for (int i = 1; i < count; ++i) {
        uint64_t bytes;
        if (llama_split_path(name.data(), name.size(), prefix.data(), i, count) <= 0 ||
            !file_digest(name.data(), shards[i], bytes, err, allow_cache)) return false;
        if (bytes > UINT64_MAX - size) { err = "GGUF size overflow"; return false; }
        size += bytes;
    }
    return sha256_buf(reinterpret_cast<const uint8_t *>(shards.data()), shards.size() * 32, digest.data());
}

// A legacy config carries only the two selected layer indices. Bind the
// process-local optics result to those indices and the full GGUF digest.
// Each open handle takes an immutable snapshot of the certified delta.
namespace {
std::mutex swa_profiles_lock;
std::map<std::tuple<std::string, int, int>, int> swa_profiles;
}
void remember_swa_profile(const std::string &digest, int g, int w, int delta) {
    std::lock_guard lock(swa_profiles_lock);
    swa_profiles[{digest, g, w}] = delta;
}
int swa_profile_delta(const std::string &digest, int g, int w) {
    std::lock_guard lock(swa_profiles_lock);
    auto it = swa_profiles.find({digest, g, w});
    return it == swa_profiles.end() ? 0 : it->second;
}

llama_model *attach_sweep(fovea_kv_t *h, LayerSweep &sweep, std::string &digest) {
    h->tap.sweep = &sweep;
    if (h->swa_window) h->arch.rope_bokeh_supported = !h->arch.is_nope;
    digest = h->digest;
    return h->model;
}

#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
std::vector<std::vector<uint8_t>> test_live_sequence_images(fovea_kv_t *h) {
    std::vector<std::vector<uint8_t>> images;
    auto append = [&](llama_seq_id seq) {
        auto &image = images.emplace_back(llama_state_seq_get_size(h->ctx, seq));
        if (image.empty() || llama_state_seq_get_data(h->ctx, image.data(), image.size(), seq) != image.size())
            throw std::runtime_error("cannot capture live sequence for rollback comparison");
    };
    append(h->active_seq);
    append(h->sink_seq(h->sink_revision));
    for (const auto &entry : h->pool) append(entry.second.seq_id);
    return images;
}
#endif

/* ============================== Public C ABI ============================== */
extern "C" {

#include "backend_api.inc"

FOVEA_KV_API uint32_t fovea_kv_abi_version(void) {
    return FOVEA_KV_ABI_VERSION;
}

FOVEA_KV_API const char *fovea_kv_status_str(fovea_kv_status_t st) {
    if (st == FOVEA_KV_ERR_UNSUPPORTED) return "UNSUPPORTED";
    switch (st) {
        case FOVEA_KV_OK:                   return "OK";
        case FOVEA_KV_ERR_INVALID_ARG:      return "INVALID_ARG";
        case FOVEA_KV_ERR_NOT_INITIALIZED:  return "NOT_INITIALIZED";
        case FOVEA_KV_ERR_NOT_FOUND:        return "NOT_FOUND";
        case FOVEA_KV_ERR_POOL_FULL:        return "POOL_FULL";
        case FOVEA_KV_ERR_CTX_FULL:         return "CTX_FULL";
        case FOVEA_KV_ERR_IO:               return "IO";
        case FOVEA_KV_ERR_CORRUPT:          return "CORRUPT";
        case FOVEA_KV_ERR_NONFINITE:        return "NONFINITE";
        case FOVEA_KV_ERR_LORA_REJECTED:    return "LORA_REJECTED";
        case FOVEA_KV_ERR_BUFFER_TOO_SMALL: return "BUFFER_TOO_SMALL";
        case FOVEA_KV_ERR_INTERNAL:         return "INTERNAL";
        case FOVEA_KV_ERR_OOM:              return "OOM";
        case FOVEA_KV_ERR_RING_FULL:        return "RING_FULL";
        default:                            return "UNKNOWN";
    }
}

FOVEA_KV_API void fovea_kv_config_default(fovea_kv_config_t *out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->model_path = nullptr;
    out->eplh_path = nullptr;
    out->n_ctx = 4096u;
    out->band0_sink_cap = 256u;
    out->band1_pool_cap = 2048u;
    out->band1_max_slots = 14u;
    out->band2_ring_cap = 1024u;
    out->n_ubatch = 256u;
    out->ngl = 0;
    out->threads = 8;
    out->gaze_layer = -1;
    out->wsig_layer = -1;
    out->auto_evict_lru = false;
    out->enable_taps = true;
}

FOVEA_KV_API void fovea_kv_gen_cfg_default(fovea_kv_gen_cfg_t *out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->max_tokens = 128u;
    out->temperature = 0.0f;
    out->top_p = 1.0f;
    out->seed = 1337u;
    out->stop_seqs = nullptr;
    out->n_stop_seqs = 0u;
    out->capture_gaze = true;
    out->capture_wsig = true;
    out->capture_eplh = true;
    out->force_text = nullptr;
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_open(const fovea_kv_config_t *cfg,
                                             fovea_kv_t **out,
                                             char *err_buf,
                                             size_t err_cap) {
    write_err_buf_cstr(err_buf, err_cap, "");
    if (!cfg || !out) {
        write_err_buf_cstr(err_buf, err_cap, "cfg and out must be non-null");
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    *out = nullptr;
    fovea_kv_t *h = nullptr;
    FOVEA_C_TRY
    if (!cfg->model_path || cfg->model_path[0] == '\0') {
        write_err_buf_cstr(err_buf, err_cap, "model_path is required");
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    if (cfg->n_ctx < 256u || cfg->n_ctx > MAX_N_CTX_HARD ||
        cfg->n_ubatch == 0u || cfg->n_ubatch > cfg->n_ctx ||
        cfg->band1_max_slots == 0u || cfg->band1_max_slots > MAX_POOL_SLOTS_HARD ||
        cfg->threads <= 0 || cfg->ngl < 0) {
        write_err_buf_cstr(err_buf, err_cap, "invalid numeric config parameter");
        return FOVEA_KV_ERR_INVALID_ARG;
    }

    {
        std::string reg_err;
        if (!ensure_regular_file_nonblock(cfg->model_path, reg_err)) {
            write_err_buf_cstr(err_buf, err_cap, reg_err.c_str());
            return FOVEA_KV_ERR_IO;
        }
    }

    h = new (std::nothrow) fovea_kv_handle();
    if (!h) {
        write_err_buf_cstr(err_buf, err_cap, "out of host memory");
        return FOVEA_KV_ERR_OOM;
    }

    h->n_ctx = cfg->n_ctx;
    h->band0_sink_cap = cfg->band0_sink_cap;
    h->band1_pool_cap = cfg->band1_pool_cap;
    h->band1_max_slots = cfg->band1_max_slots;
    h->band2_ring_cap = cfg->band2_ring_cap;
    h->n_ubatch = cfg->n_ubatch;
    h->ngl = cfg->ngl;
    h->threads = cfg->threads;
    h->auto_evict_lru = cfg->auto_evict_lru;
    h->enable_taps = cfg->enable_taps;
    h->staging_seq = static_cast<llama_seq_id>(POOL_SEQ_FIRST + cfg->band1_max_slots);

    llama_log_set(quiet_llama_log, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg->ngl;
    llama_model_kv_override overrides[2]{};
    std::strcpy(overrides[0].key, "dory2.recurrent_kv_cache_mode");
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::strcpy(overrides[0].val_str, "last_loop");
    mp.kv_overrides = overrides;
    h->model = llama_model_load_from_file(cfg->model_path, mp);
    if (!h->model) {
        write_err_buf_cstr(err_buf, err_cap, "llama_model_load_from_file failed");
        delete h;
        return FOVEA_KV_ERR_IO;
    }
    h->model_load_count = 1u;

    h->vocab = llama_model_get_vocab(h->model);
    h->n_layer = static_cast<uint32_t>(llama_model_n_layer(h->model));
    h->n_embd = static_cast<uint32_t>(llama_model_n_embd(h->model));
    h->n_head = static_cast<uint32_t>(llama_model_n_head(h->model));
    h->n_head_kv = static_cast<uint32_t>(llama_model_n_head_kv(h->model));
    h->vocab_size = static_cast<uint32_t>(llama_vocab_n_tokens(h->vocab));
    h->inspect_arch(cfg->model_path);
    if (llama_vocab_type(h->vocab) == LLAMA_VOCAB_TYPE_NONE)
        throw std::invalid_argument("model lacks a tokenizer");
    h->cached_logits.assign(h->vocab_size, 0.0f);
    h->cached_logits_valid = false;

    bool ok_g = false, ok_w = false;
    h->resolved_gaze_layer = resolve_layer_depth(cfg->gaze_layer, 0.583, h->n_layer, ok_g);
    h->resolved_wsig_layer = resolve_layer_depth(cfg->wsig_layer, 0.639, h->n_layer, ok_w);
    if (ok_g && !h->global(h->resolved_gaze_layer)) {
        if (cfg->gaze_layer != -1) ok_g = false;
        else {
            const int requested = static_cast<int>(h->resolved_gaze_layer);
            uint32_t best = h->n_layer;
            for (uint32_t i = 0; i < h->n_layer; ++i) {
                auto d = static_cast<uint32_t>(std::abs(int(i) - requested));
                if (h->global(i) && d < best) { best = d; h->resolved_gaze_layer = i; }
            }
        }
    }
    if (!ok_g || !ok_w) {
        write_err_buf_cstr(err_buf, err_cap, "gaze_layer must be global and both layers in range");
        delete h;
        return FOVEA_KV_ERR_INVALID_ARG;
    }

    h->tap.init(h->n_layer, h->n_head, h->n_embd, h->resolved_gaze_layer, h->resolved_wsig_layer);

    if (cfg->eplh_path && cfg->eplh_path[0] != '\0') {
        std::string eerr;
        if (!h->eplh.load(cfg->eplh_path, h->n_embd, eerr)) {
            write_err_buf_cstr(err_buf, err_cap, eerr.c_str());
            delete h;
            return FOVEA_KV_ERR_CORRUPT;
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = h->n_ctx;
    cp.n_batch = h->n_ubatch;
    cp.n_ubatch = h->n_ubatch;
    cp.n_seq_max = static_cast<uint32_t>(h->staging_seq + (h->arch.is_hybrid ? 4 + cfg->band1_max_slots : 2));
    cp.n_outputs_max = std::max<uint32_t>(h->n_ubatch, 4u);
    cp.kv_unified = true;
    cp.swa_full = h->swa_window != 0;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = (cfg->ngl > 0);
    cp.op_offload = (cfg->ngl > 0);
    cp.no_perf = true;
    cp.n_threads = h->threads;
    cp.n_threads_batch = h->threads;
    cp.flash_attn_type = h->enable_taps ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    /* Always attach fovea_eval_cb so exact hollow-gap BOKEH bridging works identically
     * whether read-only telemetry taps (enable_taps) are ON or OFF! Read-only taps
     * remain strictly gated by h->enable_taps (0.000000 drift when OFF). */
    cp.cb_eval = fovea_eval_cb;
    cp.cb_eval_user_data = &h->tap;

    h->ctx = llama_init_from_model(h->model, cp);
    if (!h->ctx) {
        write_err_buf_cstr(err_buf, err_cap, "llama_init_from_model failed");
        delete h;
        return FOVEA_KV_ERR_INTERNAL;
    }
    if (!h->enable_taps) {
        // AUTO can disable the operator after allocating an untransposed V cache.
        // Probe the real context before publishing any state or installing adapters.
        h->tap.probing_flash = true;
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> probe(
            llama_batch_ext_init(h->ctx), llama_batch_ext_free);
        const llama_pos zero = 0;
        const int row = probe ? llama_batch_ext_add_token(probe.get(), 0, 0) : -1;
        if (row < 0 || !llama_batch_ext_set_pos(probe.get(), row, &zero) ||
            !llama_batch_ext_set_output_logits(probe.get(), row, true) ||
            llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, probe.get()) != 0) {
            probe.reset();
            write_err_buf_cstr(err_buf, err_cap, "cannot execute Flash Attention capability probe");
            delete h;
            return FOVEA_KV_ERR_INTERNAL;
        }
        llama_synchronize(h->ctx);
        probe.reset();
        h->tap.probing_flash = false;
        if (h->tap.saw_fused_attention) {
            h->snapshot_mode = SnapshotMode::Fused;
            llama_memory_clear(llama_get_memory(h->ctx), true);
        } else {
            h->snapshot_mode = SnapshotMode::Untapped;
            llama_free(h->ctx);
            h->ctx = nullptr;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            h->ctx = llama_init_from_model(h->model, cp);
            if (!h->ctx) {
                write_err_buf_cstr(err_buf, err_cap, "cannot initialize non-flash fallback context");
                delete h;
                return FOVEA_KV_ERR_INTERNAL;
            }
        }
    }
    std::string fp_err;
    auto fingerprint = [&](SnapshotMode mode, uint8_t *out_fp) {
        return compute_model_content_fingerprint(cfg->model_path, h->model, h->vocab,
            h->n_layer, h->n_embd, h->n_head, h->n_head_kv, h->vocab_size, h->resolved_wsig_layer,
            out_fp, fp_err, h->digest, h->model_sha, mode);
    };
    if (!fingerprint(h->snapshot_mode, h->model_fingerprint) ||
        (h->snapshot_mode == SnapshotMode::Untapped &&
         !fingerprint(SnapshotMode::Tapped, h->compatible_tapped_fingerprint))) {
        write_err_buf_cstr(err_buf, err_cap, fp_err.c_str());
        delete h;
        return FOVEA_KV_ERR_IO;
    }
    if (h->swa_window) {
        h->swa_delta = swa_profile_delta(h->digest, h->resolved_gaze_layer, h->resolved_wsig_layer);
        h->arch.rope_bokeh_supported = !h->arch.is_nope && h->swa_delta > 0 &&
                                       uint32_t(h->swa_delta + 1) < h->swa_window;
    }
    h->memory_can_shift = llama_memory_can_shift(llama_get_memory(h->ctx));
    const auto rope = llama_model_rope_type(h->model);
    if (!h->memory_can_shift && !(h->arch.is_hybrid &&
        (rope == LLAMA_ROPE_TYPE_IMROPE || rope == LLAMA_ROPE_TYPE_MROPE))) {
        write_err_buf_cstr(err_buf, err_cap, "unsupported non-shiftable architecture");
        delete h;
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    if (h->arch.is_hybrid) {
        h->empty_state = h->recurrent(0);
        h->sink_state = std::make_shared<fovea_kv_handle::State>(h->empty_state);
        h->band0_resident = true;
    }
    (void)llama_set_adapters_lora(h->ctx, nullptr, 0, nullptr);

    *out = h;
    return FOVEA_KV_OK;
    } catch (const std::bad_alloc &) {
        delete h;
        write_err_buf_cstr(err_buf, err_cap, "out of host memory");
        return FOVEA_KV_ERR_OOM;
    } catch (const std::invalid_argument &e) {
        delete h;
        write_err_buf_cstr(err_buf, err_cap, e.what());
        return FOVEA_KV_ERR_INVALID_ARG;
    } catch (const std::exception &e) {
        delete h;
        write_err_buf_cstr(err_buf, err_cap, e.what());
        return FOVEA_KV_ERR_INTERNAL;
    } catch (...) {
        delete h;
        write_err_buf_cstr(err_buf, err_cap, "unknown internal C++ exception");
        return FOVEA_KV_ERR_INTERNAL;
    }
}

FOVEA_KV_API void fovea_kv_close(fovea_kv_t *h) {
    delete h;
}

FOVEA_KV_API const char *fovea_kv_last_error(fovea_kv_t *h) {
    if (!h) return backend_open_error;
    return h->last_error;
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_arch_info(fovea_kv_t *h, fovea_kv_arch_info_t *out) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!out) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "out must be non-null");
    *out = h->arch;
    if (h->swa_window && h->swa_delta > 0 &&
        h->exceeds_window(uint64_t(h->cur_logical_pos) + h->swa_delta))
        out->rope_bokeh_supported = false;
    return FOVEA_KV_OK;
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_swa_info(fovea_kv_t *h, uint32_t *window) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!window) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "window must be non-null");
    *window = h->swa_window;
    return FOVEA_KV_OK;
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_model_info(fovea_kv_t *h, fovea_kv_model_info_t *out) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!out) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "out must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        *out = b.model; out->open_nvidia_fds = count_open_nvidia_fds(); return FOVEA_KV_OK;
    }
    std::memset(out, 0, sizeof(*out));
    out->n_layer = h->n_layer;
    out->n_embd = h->n_embd;
    out->n_head = h->n_head;
    out->n_head_kv = h->n_head_kv;
    out->vocab_size = h->vocab_size;
    out->resolved_gaze_layer = h->resolved_gaze_layer;
    out->resolved_wsig_layer = h->resolved_wsig_layer;
    out->model_load_count = h->model_load_count;
    out->memory_can_shift = h->memory_can_shift;
    out->open_nvidia_fds = count_open_nvidia_fds();
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_set_sinks_text(fovea_kv_t *h,
                                                       const char *utf8_text,
                                                       uint32_t *out_n_tokens) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!utf8_text) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "utf8_text must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        std::vector<int32_t> ids;
        auto st = b.tokens(utf8_text, ids);
        if (st != FOVEA_KV_OK) return h->backend_status(st);
        if ((b.cfg.band0_sink_cap && ids.size() > b.cfg.band0_sink_cap) || !b.pages.empty() || b.valid_logits)
            return h->backend_status(FOVEA_KV_ERR_INVALID_ARG);
        b.sinks.swap(ids);
        if (out_n_tokens) *out_n_tokens = b.sinks.size();
        return FOVEA_KV_OK;
    }
    const std::string txt(utf8_text);
    if (!is_valid_utf8(txt)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid UTF-8 in sinks_text");
    const std::vector<llama_token> toks = tokenize_text(h->vocab, txt, false);
    if (h->exceeds_window(toks.size()))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "logical span exceeds sliding window");
    if (h->band0_sink_cap > 0u && toks.size() > h->band0_sink_cap) {
        return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "sinks_text exceeds band0_sink_cap");
    }
    if (toks.size() + 8u >= h->n_ctx) {
        return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "sinks_text exceeds n_ctx");
    }
    fovea_kv_handle::Seq0TxSnapshot snap;
    std::string snap_err;
    const uint64_t sink_shadow_need = static_cast<uint64_t>(toks.size())
                                    + static_cast<uint64_t>(h->hud_toks.size())
                                    + (h->stream_active ? static_cast<uint64_t>(h->stream_toks.size()) : 0u);
    if (!h->capture_seq0_snapshot(snap, snap_err, false, sink_shadow_need)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, snap_err);
    }
    fovea_kv_handle::Seq0RollbackGuard seq_guard{h, &snap, true};
    std::vector<llama_token> prev_sinks = h->sink_toks;
    struct SinksVecGuard {
        fovea_kv_handle *self = nullptr;
        std::vector<llama_token> *saved_sinks = nullptr;
        bool active = true;
        ~SinksVecGuard() noexcept {
            if (active && self && saved_sinks) {
                self->sink_toks.swap(*saved_sinks);
            }
        }
    } sinks_vec_guard{h, &prev_sinks, true};

    struct RetiredPages {
        fovea_kv_handle &h;
        decltype(h.pool) pages;
        bool committed = false;
        ~RetiredPages() {
            if (!committed && !pages.empty()) h.pool.swap(pages);
        }
    } retired{*h, {}};
    if (h->swa_window && toks != h->sink_toks)
        retired.pages.swap(h->pool);
    // Conditioned pages share the resident base-model prefix. Re-encoding it
    // can permute physical rows and change the order of attention reductions.
    const bool reuse_sink = (h->arch.is_hybrid || h->swa_window) && h->band0_resident &&
                           !h->sink_uses_adapter && h->active_lora_slot < 0 &&
                           h->sink_toks == toks;
    h->sink_toks = toks;
    h->band0_resident = reuse_sink;
    std::string err;
    if (!h->remount_seq0(h->stream_active, err, &snap)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, err);
    }
    h->sink_uses_adapter = !h->sink_toks.empty() && h->active_lora_slot >= 0;
    sinks_vec_guard.active = false;
    seq_guard.commit();
    for (auto &entry : retired.pages)
        llama_memory_seq_rm(llama_get_memory(h->ctx), entry.second.seq_id, -1, -1);
    retired.committed = true;
    if (out_n_tokens) *out_n_tokens = static_cast<uint32_t>(h->sink_toks.size());
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_set_hud(fovea_kv_t *h,
                                                const char *utf8_text,
                                                const fovea_kv_span_t *spans,
                                                size_t n_spans,
                                                uint32_t *out_n_tokens) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!utf8_text) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "utf8_text must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        return h->backend_status(FOVEA_KV_ERR_UNSUPPORTED);
    }
    if (n_spans > 0u && !spans) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "null spans with n_spans > 0");
    if (n_spans > MAX_HUD_SPANS) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "too many HUD spans");

    const std::string txt(utf8_text);
    if (!is_valid_utf8(txt)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid UTF-8 in HUD text");
    TokenByteSpans tbs = tokenize_with_utf8_spans(h->vocab, txt);

    std::vector<HudSpanSpec> parsed;
    parsed.reserve(n_spans);
    for (size_t i = 0; i < n_spans; ++i) {
        const auto &sp = spans[i];
        if (!sp.label || sp.label[0] == '\0' || sp.start >= sp.end) {
            return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid HUD span label or bounds");
        }
        uint32_t t0 = 0u, t1 = 0u;
        if (sp.is_token_span) {
            if (sp.end > tbs.toks.size()) {
                return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "HUD token span out of bounds");
            }
            t0 = sp.start;
            t1 = sp.end;
        } else {
            if (sp.end > txt.size()) {
                return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "HUD byte span out of bounds");
            }
            t0 = static_cast<uint32_t>(tbs.toks.size());
            t1 = 0u;
            for (size_t k = 0; k < tbs.toks.size(); ++k) {
                if (tbs.byte_ends[k] > sp.start && tbs.byte_starts[k] < sp.end) {
                    if (k < t0) t0 = static_cast<uint32_t>(k);
                    if (k + 1u > t1) t1 = static_cast<uint32_t>(k + 1u);
                }
            }
            if (t0 >= t1) {
                return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "HUD byte span maps to 0 tokens");
            }
        }
        parsed.push_back(HudSpanSpec{std::string(sp.label), t0, t1});
    }

    fovea_kv_handle::Seq0TxSnapshot snap;
    std::string snap_err;
    const uint64_t hud_shadow_need = static_cast<uint64_t>(h->sink_toks.size())
                                   + static_cast<uint64_t>(tbs.toks.size())
                                   + (h->stream_active ? static_cast<uint64_t>(h->stream_toks.size()) : 0u);
    if (!h->capture_seq0_snapshot(snap, snap_err, false, hud_shadow_need)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, snap_err);
    }
    fovea_kv_handle::Seq0RollbackGuard seq_guard{h, &snap, true};
    std::vector<llama_token> prev_toks = h->hud_toks;
    std::vector<HudSpanSpec> prev_spans = h->hud_spans;
    struct HudMetaGuard {
        fovea_kv_handle *self = nullptr;
        std::vector<llama_token> *saved_toks = nullptr;
        std::vector<HudSpanSpec> *saved_spans = nullptr;
        bool active = true;
        ~HudMetaGuard() noexcept {
            if (active && self) {
                self->hud_toks.swap(*saved_toks);
                self->hud_spans.swap(*saved_spans);
            }
        }
    } hud_meta_guard{h, &prev_toks, &prev_spans, true};

    h->hud_toks = std::move(tbs.toks);
    h->hud_spans = std::move(parsed);

    if (h->stream_active) {
        std::string err;
        if (!h->remount_seq0(true, err, &snap)) {
            return h->fail(FOVEA_KV_ERR_CTX_FULL, err);
        }
    } else {
        h->hud_phys_cells.clear();
        h->hud_in_seq0 = false;
    }
    hud_meta_guard.active = false;
    seq_guard.commit();
    if (out_n_tokens) *out_n_tokens = static_cast<uint32_t>(h->hud_toks.size());
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_encode_page(fovea_kv_t *h,
                                                         const char *page_id,
                                                         const char *utf8_text,
                                                         fovea_kv_page_meta_t *out_meta) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    const char *pid_err = nullptr;
    if (!validate_page_id(page_id, pid_err)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, pid_err);
    if (!utf8_text) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "utf8_text must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.encode(page_id, utf8_text, out_meta));
    }
    const std::string pid(page_id);
    const std::string txt(utf8_text);
    if (!is_valid_utf8(txt)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid UTF-8 in page_text");

    const std::vector<llama_token> toks = tokenize_text(h->vocab, txt, false);
    if (toks.empty()) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "page_text tokenized to 0 tokens");
    if (h->exceeds_window(toks.size() + h->sink_toks.size()))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "page and sinks exceed sliding window");
    if (toks.size() + 8u >= h->n_ctx) return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "page_text exceeds n_ctx");

    /* Non-mutating pre-check before touching staging_seq or any existing slot! */
    const fovea_kv_status_t pre = h->precheck_pool_admission(pid, static_cast<uint32_t>(toks.size()));
    if (pre != FOVEA_KV_OK) return pre;

    /* Store-As-Base-KV invariant: force pure Base (scale = 0.0) during page encoding! */
    const int32_t saved_slot = h->active_lora_slot;
    const float saved_scale = h->active_lora_scale;
    const bool lora_suspended = (saved_slot >= 0 && saved_scale != 0.0f);
    if (lora_suspended) {
        const fovea_kv_status_t ls = h->set_lora_internal(-1, 0.0f);
        if (ls != FOVEA_KV_OK) return ls;
    }

    /* Populate staging_seq with RAII cleanup + LoRA restoration on any exception! */
    llama_memory_t mem = llama_get_memory(h->ctx);
    llama_memory_seq_rm(mem, h->staging_seq, -1, -1);

    struct EncodeStageGuard {
        fovea_kv_handle *self = nullptr;
        llama_memory_t mem_handle = nullptr;
        bool restore_lora = false;
        int32_t slot = -1;
        float scale = 0.0f;
        bool clear_staging = true;
        ~EncodeStageGuard() noexcept {
            if (clear_staging && mem_handle && self) {
                llama_memory_seq_rm(mem_handle, self->staging_seq, -1, -1);
            }
            if (restore_lora && self) {
                (void)self->set_lora_internal(slot, scale);
            }
        }
    } stage_guard{h, mem, lora_suspended, saved_slot, saved_scale, true};

    std::vector<uint32_t> phys_cells;
    std::string err;
    bool ok = true;
    if (h->arch.is_hybrid) {
        ok = h->encode_hybrid(toks, h->staging_seq, h->sink_toks.size(), true, phys_cells, err);
    } else {
        // Interleaved attention pages are independently conditioned on the
        // base-model sink prefix. Only the suffix enters the pinned pool.
        const auto prefix = h->swa_window ? h->sink_toks.size() : 0;
        // Share the original base-model cells. A duplicate prefix can place
        // the next query in the hole between its sink and page rows.
        if (prefix && h->band0_resident && !h->sink_uses_adapter) {
            llama_memory_seq_cp(mem, h->active_seq, h->staging_seq, 0, prefix);
        } else if (prefix) {
            ok = h->decode_chunked(h->sink_toks.data(), prefix, 0, h->staging_seq,
                                   false, false, false, false, false, false, 0,
                                   nullptr, nullptr, nullptr, err);
        }
        if (ok) ok = h->decode_chunked(toks.data(), toks.size(), prefix, h->staging_seq,
                                      false, false, false, h->enable_taps, false, false, 0u,
                                      nullptr, nullptr, h->enable_taps ? &phys_cells : nullptr, err);
        if (ok && prefix && !llama_memory_seq_rm(mem, h->staging_seq, 0, prefix)) {
            ok = false;
            err = "cannot detach sliding attention page prefix";
        }
    }
    std::vector<float> wsig(h->n_embd, 0.0f);
    if (ok && h->enable_taps) {
        if (h->tap.wsig_mean_count != toks.size() || h->tap.wsig_mean_sum.size() != h->n_embd) {
            ok = false;
            err = "W_sig mean-pool token count mismatch";
        } else {
            const double inv = 1.0 / static_cast<double>(h->tap.wsig_mean_count);
            for (uint32_t d = 0u; d < h->n_embd; ++d) {
                const float v = static_cast<float>(h->tap.wsig_mean_sum[d] * inv);
                if (!std::isfinite(v)) { ok = false; err = "non-finite W_sig float"; break; }
                wsig[d] = v;
            }
        }
    }

    if (lora_suspended) {
        stage_guard.restore_lora = false;
        const fovea_kv_status_t rls = h->set_lora_internal(saved_slot, saved_scale);
        if (ok && rls != FOVEA_KV_OK) {
            ok = false;
            err = h->last_error;
        }
    }
    if (ok && h->stream_active && !h->arch.is_hybrid) {
        if (!h->refresh_seq0_last_logits(err)) {
            ok = false;
        }
    }
    if (!ok) return h->fail(FOVEA_KV_ERR_INTERNAL, err);

    PoolPage staged{};
    if (h->arch.is_hybrid) {
        staged.tokens = toks;
        staged.cached_start = h->sink_toks.size();
        staged.signature_revision = staged.sink_revision = h->sink_revision;
    }
    staged.page_id = pid;
    staged.n_tokens = static_cast<uint32_t>(toks.size());
    sha256_buf(reinterpret_cast<const uint8_t *>(txt.data()), txt.size(), staged.content_sha256);
    staged.wsig = std::move(wsig);
    staged.phys_cells = std::move(phys_cells);

    /* Hand off staging_seq ownership to commit_staged_page's StagingGuard */
    stage_guard.clear_staging = false;
    return h->commit_staged_page(std::move(staged), out_meta);
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_get_wsig(fovea_kv_t *h,
                                                      const char *page_id,
                                                      float *out_vec,
                                                      size_t cap,
                                                      size_t *out_dim) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    const char *pid_err = nullptr;
    if (!validate_page_id(page_id, pid_err)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, pid_err);
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        auto it = b.pages.find(page_id);
        if (it == b.pages.end()) return h->backend_status(FOVEA_KV_ERR_NOT_FOUND);
        const auto &p = it->second;
        if (p.wsig.empty()) return h->backend_status(FOVEA_KV_ERR_UNSUPPORTED);
        if (out_dim) *out_dim = p.meta.wsig_dim;
        if (!out_vec) return FOVEA_KV_OK;
        if (cap < p.meta.wsig_dim) return h->backend_status(FOVEA_KV_ERR_BUFFER_TOO_SMALL);
        std::copy(p.wsig.begin(), p.wsig.end(), out_vec);
        return FOVEA_KV_OK;
    }
    auto it = h->pool.find(std::string(page_id));
    if (it == h->pool.end()) return h->fail_cstr(FOVEA_KV_ERR_NOT_FOUND, "unknown page_id");
    const size_t dim = it->second.wsig.size();
    if (out_dim) *out_dim = dim;
    if (!out_vec) return FOVEA_KV_OK;
    if (cap < dim) return h->fail_cstr(FOVEA_KV_ERR_BUFFER_TOO_SMALL, "wsig output buffer too small");
    if (dim > 0u) std::memcpy(out_vec, it->second.wsig.data(), dim * sizeof(float));
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_get_page_meta(fovea_kv_t *h,
                                                           const char *page_id,
                                                           fovea_kv_page_meta_t *out_meta) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    const char *pid_err = nullptr;
    if (!validate_page_id(page_id, pid_err)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, pid_err);
    if (!out_meta) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "out_meta must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        auto it = b.pages.find(page_id);
        if (it == b.pages.end()) return h->backend_status(FOVEA_KV_ERR_NOT_FOUND);
        *out_meta = it->second.meta;
        return FOVEA_KV_OK;
    }
    auto it = h->pool.find(std::string(page_id));
    if (it == h->pool.end()) return h->fail_cstr(FOVEA_KV_ERR_NOT_FOUND, "unknown page_id");
    fovea_kv_handle::fill_page_meta(it->second, out_meta);
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_set_state(fovea_kv_t *h,
                                                       const char *page_id,
                                                       fovea_kv_page_mode_t mode,
                                                       int32_t rope_delta) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    const char *pid_err = nullptr;
    if (!validate_page_id(page_id, pid_err)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, pid_err);
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.focus(page_id, mode, rope_delta, 0));
    }
    if (h->swa_window && mode == FOVEA_KV_PAGE_BOKEH && !h->tap.sweep &&
        (!h->arch.rope_bokeh_supported || rope_delta != h->swa_delta))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "SWA BOKEH requires a calibrated delta");
    if (h->arch.is_nope && (rope_delta || mode == FOVEA_KV_PAGE_BOKEH))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "NoPE requires pagination instead of BOKEH");
    if (rope_delta < 0 || rope_delta > FOVEA_KV_MAX_BOKEH_DELTA) {
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "rope_delta out of allowed range [0, 2048]");
    }
    if (mode == FOVEA_KV_PAGE_SHARP && rope_delta != 0) {
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "SHARP mode requires rope_delta == 0");
    }
    if (mode == FOVEA_KV_PAGE_BOKEH && rope_delta < 1) {
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "BOKEH mode requires rope_delta in [1, 2048]");
    }
    if (mode != FOVEA_KV_PAGE_INACTIVE && mode != FOVEA_KV_PAGE_SHARP && mode != FOVEA_KV_PAGE_BOKEH) {
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid page mode");
    }

    auto it = h->pool.find(std::string(page_id));
    if (it == h->pool.end()) return h->fail_cstr(FOVEA_KV_ERR_NOT_FOUND, "unknown page_id");

    fovea_kv_handle::Seq0TxSnapshot snap;
    std::string snap_err;
    if (!h->capture_seq0_snapshot(snap, snap_err)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, snap_err);
    }
    fovea_kv_handle::Seq0RollbackGuard state_guard{h, &snap, true};
    snap.saved_pages.reserve(1u);
    snap.saved_pages.push_back(fovea_kv_handle::SavedPageState{
        &it->second, it->second.mode, it->second.rope_delta,
        it->second.mount_order, it->second.last_used_tick,
        it->second.mounted_pos_min, it->second.mounted_pos_max
    });

    const fovea_kv_page_mode_t prev_mode = it->second.mode;
    it->second.mode = mode;
    it->second.rope_delta = (mode == FOVEA_KV_PAGE_BOKEH) ? rope_delta : 0;
    it->second.last_used_tick = ++h->lru_clock;
    if (mode != FOVEA_KV_PAGE_INACTIVE && prev_mode != mode) {
        it->second.mount_order = ++h->mount_seq;
    }

    std::string err;
    if (!h->remount_seq0(h->stream_active, err, &snap)) {
        return h->fail(FOVEA_KV_ERR_CTX_FULL, err);
    }
    state_guard.commit();
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

// CKVP0002 is a stateless checksummed envelope around an opaque stock sequence
// image. All integers, floats and token IDs in the envelope are little endian.
namespace {
constexpr size_t warm_header = 204;
constexpr size_t warm_checksum = 32;

std::array<uint8_t, 64> warm_layout(const fovea_kv_handle &h) {
    const uint32_t fields[] = {h.arch.is_hybrid, h.arch.is_nope, uint32_t(h.memory_can_shift),
        uint32_t(h.swa_window != 0), h.swa_window, h.arch.n_global_attn_layers, h.n_layer, h.n_embd,
        GGML_TYPE_F16, GGML_TYPE_F16, uint32_t(h.tap.loop_size != 0), h.tap.loop_start,
        h.tap.loop_size, h.tap.loops, LLAMA_STATE_SEQ_VERSION, uint32_t(h.snapshot_mode)};
    std::array<uint8_t, sizeof(fields)> layout{};
    for (size_t i = 0; i < std::size(fields); ++i) put_u32_le(layout.data() + 4*i, fields[i]);
    return layout;
}

bool sink_digest(const std::vector<llama_token> &tokens, uint8_t out[32]) {
    std::vector<uint8_t> bytes(tokens.size() * 4);
    for (size_t i = 0; i < tokens.size(); ++i) put_u32_le(bytes.data() + 4*i, tokens[i]);
    return sha256_buf(bytes.data(), bytes.size(), out);
}

fovea_kv_status_t save_warm(fovea_kv_handle &h, const PoolPage &page, const char *path) {
    struct stat dst{};
    if (::lstat(path, &dst) == 0) {
        if (!S_ISREG(dst.st_mode)) return h.fail_cstr(FOVEA_KV_ERR_IO, "destination is not a regular file");
    } else if (errno != ENOENT) {
        return h.fail_cstr(FOVEA_KV_ERR_IO, "cannot inspect snapshot destination");
    }
    if (h.sink_uses_adapter) return h.fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "snapshot requires base-model sinks");
    if (page.sink_revision != h.sink_revision || page.signature_revision != h.sink_revision)
        return h.fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "page or signature predates current sinks");
    auto seq = page.seq_id;
    const auto base = static_cast<llama_pos>(h.sink_toks.size());
    auto mem = llama_get_memory(h.ctx);
    fovea_kv_handle::Scratch scratch{mem, h.staging_seq};
    std::string err;
    if (page.cached_start != base) {
        // Always persist a canonical page. A non-shiftable backend conditions
        // its keys on position, so canonicalizing a relocated page needs decode.
        seq = scratch.id;
        std::vector<uint32_t> cells;
        TapContext saved = h.tap;
        struct RestoreTap {
            TapContext &tap, &saved;
            ~RestoreTap() { std::swap(tap, saved); }
        } restore{h.tap, saved};
        if (!h.encode_hybrid(page.tokens, seq, base, false, cells, err))
            return h.fail(FOVEA_KV_ERR_INTERNAL, err);
    }
    const auto payload = llama_state_seq_get_size_ext(h.ctx, seq, LLAMA_STATE_SEQ_FLAGS_NONE);
    const uint64_t overhead = warm_header + warm_checksum + 4ULL * (page.tokens.size() + page.wsig.size());
    if (!payload || overhead > CKVP_MAX_FILE_BYTES || payload > CKVP_MAX_FILE_BYTES - overhead)
        return h.fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "snapshot size out of bounds");
    std::vector<uint8_t> raw(overhead + payload);
    auto *p = raw.data();
    std::memcpy(p, "CKVP0002", 8);
    put_u32_le(p+8, 2);
    put_u32_le(p+12, warm_header);
    std::memcpy(p+16, h.model_sha, 32);
    if (!sink_digest(h.sink_toks, p+48)) return h.fail_cstr(FOVEA_KV_ERR_INTERNAL, "sink digest failed");
    std::memcpy(p+80, page.content_sha256, 32);
    auto layout = warm_layout(h);
    std::copy(layout.begin(), layout.end(), p+112);
    put_u32_le(p+176, h.sink_toks.size());
    put_u32_le(p+180, base);
    put_u32_le(p+184, page.n_tokens);
    put_u32_le(p+188, h.resolved_wsig_layer);
    put_u32_le(p+192, page.wsig.size());
    put_u64_le(p+196, payload);
    p += warm_header;
    for (auto t : page.tokens) { put_u32_le(p, t); p += 4; }
    for (float v : page.wsig) { put_f32_le(p, v); p += 4; }
    if (llama_state_seq_get_data_ext(h.ctx, p, payload, seq, LLAMA_STATE_SEQ_FLAGS_NONE) != payload)
        return h.fail_cstr(FOVEA_KV_ERR_INTERNAL, "incomplete sequence snapshot");
    if (!sha256_buf(raw.data(), raw.size() - warm_checksum, p + payload))
        return h.fail_cstr(FOVEA_KV_ERR_INTERNAL, "snapshot digest failed");
    if (!atomic_write_file_strict(path, raw.data(), raw.size(), err)) return h.fail(FOVEA_KV_ERR_IO, err);
    return FOVEA_KV_OK;
}

fovea_kv_status_t load_warm(fovea_kv_handle &h, const char *pid, const char *path, fovea_kv_page_meta_t *meta) {
    std::vector<uint8_t> raw;
    std::string err;
    if (!read_file_strict(path, CKVP_MAX_FILE_BYTES, raw, err, O_NOFOLLOW, true)) return h.fail(FOVEA_KV_ERR_IO, err);
    const auto *p = raw.data();
    if (raw.size() >= 8 && std::memcmp(p, CKVP_MAGIC, 8) == 0)
        return h.fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "CKVP0001 lacks hybrid relocation tokens");
    if (raw.size() < warm_header + warm_checksum || std::memcmp(p, "CKVP0002", 8) ||
        get_u32_le(p+8) != 2 || get_u32_le(p+12) != warm_header)
        return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "invalid CKVP0002 header");
    uint8_t digest[32];
    const size_t end = raw.size() - warm_checksum;
    if (!sha256_buf(p, end, digest) || std::memcmp(p+end, digest, 32))
        return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "snapshot checksum mismatch");
    auto layout = warm_layout(h);
    // A non-flash untapped reader may reuse the signature-bearing legacy layout.
    if (h.snapshot_mode == SnapshotMode::Untapped &&
        get_u32_le(p+112+layout.size()-4) == uint32_t(SnapshotMode::Tapped))
        put_u32_le(layout.data()+layout.size()-4, uint32_t(SnapshotMode::Tapped));
    if (std::memcmp(p+16, h.model_sha, 32) || std::memcmp(p+112, layout.data(), layout.size()) ||
        get_u32_le(p+188) != h.resolved_wsig_layer || get_u32_le(p+192) != h.n_embd)
        return h.fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "incompatible model or Flash Attention cache layout");
    if (h.sink_uses_adapter) return h.fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "snapshot requires base-model sinks");
    const auto base = get_u32_le(p+180);
    if (!sink_digest(h.sink_toks, digest)) return h.fail_cstr(FOVEA_KV_ERR_INTERNAL, "sink digest failed");
    if (std::memcmp(p+48, digest, 32) || get_u32_le(p+176) != h.sink_toks.size() || base != h.sink_toks.size())
        return h.fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "incompatible sink prefix");
    const auto n = get_u32_le(p+184);
    const uint64_t start = warm_header + 4ULL*n + 4ULL*h.n_embd;
    if (!n || uint64_t(base) + n >= h.n_ctx || start >= end || get_u64_le(p+196) != end - start)
        return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "invalid snapshot dimensions");
    PoolPage page{};
    page.page_id = pid;
    page.n_tokens = n;
    page.cached_start = base;
    page.signature_revision = page.sink_revision = h.sink_revision;
    std::memcpy(page.content_sha256, p+80, 32);
    p += warm_header;
    page.tokens.reserve(n);
    for (uint32_t i = 0; i < n; ++i, p += 4) {
        const auto id = get_u32_le(p);
        if (id >= h.vocab_size) return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "invalid page token");
        page.tokens.push_back(id);
    }
    page.wsig.reserve(h.n_embd);
    for (uint32_t i = 0; i < h.n_embd; ++i, p += 4) {
        const auto v = get_f32_le(p);
        if (!std::isfinite(v)) return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "invalid page signature");
        page.wsig.push_back(v);
    }
    auto rc = h.precheck_pool_admission(page.page_id, n);
    if (rc != FOVEA_KV_OK) return rc;
    auto mem = llama_get_memory(h.ctx);
    fovea_kv_handle::Scratch stage{mem, h.staging_seq};
    const size_t size = end - start;
    const auto empty = h.recurrent(stage.id);
    if (llama_state_seq_set_data_ext(h.ctx, p, size, stage.id, LLAMA_STATE_SEQ_FLAGS_NONE) != size)
        return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "incomplete hybrid restore: incompatible native KV layout or corrupt sequence");
    if (llama_state_seq_get_size_ext(h.ctx, stage.id, LLAMA_STATE_SEQ_FLAGS_NONE) != size)
        return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "restored sequence size mismatch");
    if (h.recurrent(stage.id) != empty)
        return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "page has recurrent state");
    if (llama_memory_seq_pos_min(mem, stage.id) != static_cast<llama_pos>(base))
        return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "restored sequence base mismatch");
    // Hybrid pos_max includes the empty recurrent cursor. Trim an alias to
    // verify the attention tail without touching the staged image.
    {
        fovea_kv_handle::Scratch alias{mem, h.staging_seq + 2};
        llama_memory_seq_cp(mem, stage.id, alias.id, -1, -1);
        const auto last = static_cast<llama_pos>(base + n - 1);
        // The public writer emits fixed-width rows for a single-sequence
        // FP16 attention cache. Measure the row stride on this backend.
        if (n >= 2) {
            if (n > 2 && !llama_memory_seq_rm(mem, alias.id, base, last-1))
                return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "cannot verify page row count");
            const size_t two = llama_state_seq_get_size_ext(h.ctx, alias.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (llama_memory_seq_pos_min(mem, alias.id) != last-1 ||
                !llama_memory_seq_rm(mem, alias.id, last-1, last))
                return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "missing page row");
            const size_t one = llama_state_seq_get_size_ext(h.ctx, alias.id, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (one >= two || two > size || size - one != uint64_t(n-1) * (two-one))
                return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "page row count mismatch");
        }
        if (llama_memory_seq_pos_min(mem, alias.id) != last ||
            !llama_memory_seq_rm(mem, alias.id, last, last+1) ||
            llama_memory_seq_pos_min(mem, alias.id) != -1)
            return h.fail_cstr(FOVEA_KV_ERR_CORRUPT, "page token span mismatch");
    }
    return h.commit_staged_page(std::move(page), meta);
}
} // namespace

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_save_ckvp(fovea_kv_t *h,
                                                       const char *page_id,
                                                       const char *path) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    const char *pid_err = nullptr;
    if (!validate_page_id(page_id, pid_err)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, pid_err);
    if (!path || path[0] == '\0') return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "path must be non-empty");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        if (!b.api.save_ckvp) return h->backend_status(FOVEA_KV_ERR_UNSUPPORTED);
        auto it = b.pages.find(page_id);
        if (it == b.pages.end()) return h->backend_status(FOVEA_KV_ERR_NOT_FOUND);
        return h->backend_status(b.api.save_ckvp(b.ctx, it->second.handle, path));
    }
    auto it = h->pool.find(std::string(page_id));
    if (it == h->pool.end()) return h->fail_cstr(FOVEA_KV_ERR_NOT_FOUND, "unknown page_id");
    const PoolPage &p = it->second;
    if (h->swa_window && !h->sink_toks.empty())
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "CKVP0001 cannot store sink-conditioned SWA pages");
    if (h->arch.is_hybrid) return save_warm(*h, p, path);

    llama_memory_t mem = llama_get_memory(h->ctx);
    const llama_pos src_min = llama_memory_seq_pos_min(mem, p.seq_id);
    if (src_min < 0) return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "pool slot empty");

    std::vector<uint8_t> kv_state;
    std::string err;
    if (!p.canonical_image.empty()) {
        if (!write_ckvp_bytes(p.canonical_image.data(), p.canonical_image.size(), p.n_tokens,
                              h->n_layer, h->n_embd, h->model_fingerprint, p.content_sha256,
                              p.wsig, path, err)) return h->fail(FOVEA_KV_ERR_IO, err);
        return FOVEA_KV_OK;
    }
    if (!p.has_shifted && src_min == 0) {
        if (!read_page_image(h->ctx, p.seq_id, kv_state))
            return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "incomplete page snapshot");
    } else {
        // A legacy snapshot may have arrived already displaced. Normalize an independent
        // copy, since seq_cp aliases cells shared with the active stream.
        fovea_kv_handle::Scratch scratch{mem, h->staging_seq};
        TapContext saved = h->tap;
        struct RestoreReadouts {
            TapContext &live, &saved;
            ~RestoreReadouts() {
                saved.pending_k_shift_cancel.swap(live.pending_k_shift_cancel);
                std::swap(live, saved);
            }
        } restore{h->tap, saved};
        const llama_token dummy = 0;
        auto flush = [&](llama_pos pos) {
            return h->decode_chunked(&dummy, 1, pos, scratch.id, false, false,
                                     false, false, false, false, 0, nullptr, nullptr, nullptr, err);
        };
        if (!flush(0)) return h->fail(FOVEA_KV_ERR_INTERNAL, err);
        llama_memory_seq_rm(mem, scratch.id, -1, -1);
        if (!read_page_image(h->ctx, p.seq_id, kv_state))
            return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "incomplete page snapshot");
        if (src_min != 0) {
            if (llama_state_seq_set_data(h->ctx, kv_state.data(), kv_state.size(), scratch.id) != kv_state.size())
                return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "cannot clone displaced page");
            llama_memory_seq_add(mem, scratch.id, -1, -1, -src_min);
            if (!flush(static_cast<llama_pos>(p.n_tokens)))
                return h->fail(FOVEA_KV_ERR_INTERNAL, err);
            if (!llama_memory_seq_rm(mem, scratch.id, p.n_tokens, -1) ||
                llama_memory_seq_pos_min(mem, scratch.id) != 0 || !read_page_image(h->ctx, scratch.id, kv_state))
                return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "cannot save page at position zero");
        }
    }
    if (!write_ckvp_bytes(kv_state.data(), kv_state.size(), p.n_tokens,
                          h->n_layer, h->n_embd, h->model_fingerprint, p.content_sha256,
                          p.wsig, std::string(path), err)) {
        return h->fail(FOVEA_KV_ERR_IO, err);
    }
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_load_ckvp(fovea_kv_t *h,
                                                       const char *page_id,
                                                       const char *path,
                                                       fovea_kv_page_meta_t *out_meta) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    const char *pid_err = nullptr;
    if (!validate_page_id(page_id, pid_err)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, pid_err);
    if (!path || path[0] == '\0') return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "path must be non-empty");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        if (!b.api.load_ckvp) return h->backend_status(FOVEA_KV_ERR_UNSUPPORTED);
        if (b.pages.count(page_id)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "duplicate page_id");
        if (b.pages.size() >= b.cfg.band1_max_slots) return h->backend_status(FOVEA_KV_ERR_POOL_FULL);
        auto remaining = b.cfg.band1_pool_cap - b.stats().band1_pinned_tokens;
        auto payload = std::make_shared<BackendDriver::Payload>(b);
        auto it = b.pages.try_emplace(page_id).first;
        auto &p = it->second;
        auto st = b.api.load_ckvp(b.ctx, path, &p.handle, &p.meta);
        if (st == FOVEA_KV_OK && (!p.handle || !p.meta.n_tokens || p.meta.n_tokens > remaining ||
                p.meta.mode != FOVEA_KV_PAGE_INACTIVE ||
                !std::memchr(p.meta.content_sha256, 0, sizeof(p.meta.content_sha256)))) {
            if (p.handle) b.api.release_page(b.ctx, p.handle);
            st = FOVEA_KV_ERR_CORRUPT;
        }
        if (st != FOVEA_KV_OK) b.pages.erase(it);
        else {
            payload->handle = p.handle;
            p.payload = std::move(payload);
            if (out_meta) *out_meta = p.meta;
        }
        return h->backend_status(st);
    }
    if (h->swa_window && !h->sink_toks.empty())
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "CKVP0001 requires empty SWA sinks");
    if (h->arch.is_hybrid) return load_warm(*h, page_id, path, out_meta);
    uint32_t n_tokens = 0u;
    uint8_t content_sha[32] = {0};
    std::vector<float> wsig;
    std::vector<uint8_t> kv_bytes;
    std::string err;
    if (!parse_ckvp_bytes(std::string(path), h->n_layer, h->n_embd, h->n_ctx, h->model_fingerprint,
                          h->snapshot_mode == SnapshotMode::Untapped ? h->compatible_tapped_fingerprint : nullptr,
                          n_tokens, content_sha, wsig, kv_bytes, err)) {
        return h->fail(FOVEA_KV_ERR_CORRUPT, err);
    }

    if (h->enable_taps && std::all_of(wsig.begin(), wsig.end(), [](float x) { return x == 0; }))
        return h->fail_cstr(FOVEA_KV_ERR_CORRUPT, "snapshot has no signature");
    if (h->exceeds_window(uint64_t(n_tokens) + 1))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "page exceeds sliding window");
    const std::string pid(page_id);
    const fovea_kv_status_t pre = h->precheck_pool_admission(pid, n_tokens);
    if (pre != FOVEA_KV_OK) return pre;

    /* Populate staging_seq with RAII cleanup so existing slots & LRU victims remain
     * untouched on any error or exception! */
    llama_memory_t mem = llama_get_memory(h->ctx);
    llama_memory_seq_rm(mem, h->staging_seq, -1, -1);

    struct LoadStageGuard {
        llama_memory_t mem_handle = nullptr;
        llama_seq_id seq = -1;
        bool active = true;
        ~LoadStageGuard() noexcept {
            if (active && mem_handle) llama_memory_seq_rm(mem_handle, seq, -1, -1);
        }
    } load_stage_guard{mem, h->staging_seq, true};

    if (llama_state_seq_set_data(h->ctx, kv_bytes.data(), kv_bytes.size(), h->staging_seq) == 0u) {
        return h->fail_cstr(FOVEA_KV_ERR_CORRUPT, "CKVP0001 restore failed: incompatible native KV layout or corrupt sequence");
    }

    /* Unconditional KV token-span verification (regardless of enable_taps!) */
    const llama_pos loaded_min = llama_memory_seq_pos_min(mem, h->staging_seq);
    const llama_pos loaded_max = llama_memory_seq_pos_max(mem, h->staging_seq);
    if (loaded_min < 0 || loaded_max < loaded_min ||
        static_cast<uint64_t>(loaded_max - loaded_min + 1) != static_cast<uint64_t>(n_tokens)) {
        return h->fail_cstr(FOVEA_KV_ERR_CORRUPT, "CKVP0001 loaded KV token span does not match header n_tokens");
    }

    if (h->exceeds_window(uint64_t(loaded_max) + 2))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "restored page exceeds sliding window");
    std::vector<uint32_t> phys_cells;
    if (h->enable_taps) {
        const llama_pos probe_pos = loaded_max + 1;
        const llama_token dummy_tok = 0;
        std::vector<uint32_t> dummy_cell;
        const bool ok_probe = h->decode_chunked(&dummy_tok, 1u, probe_pos, h->staging_seq,
                                                false, false, false, false, false, true, 0u,
                                                nullptr, nullptr, &dummy_cell, err);
        llama_memory_seq_rm(mem, h->staging_seq, probe_pos, -1);
        if (!ok_probe || dummy_cell.size() != 1u) {
            return h->fail(FOVEA_KV_ERR_INTERNAL, err.empty() ? "CKVP cell probe failed" : err);
        }
        const uint32_t dc = dummy_cell[0];
        for (uint32_t c : h->tap.last_unmasked_cells) {
            if (c != dc) phys_cells.push_back(c);
        }
        if (phys_cells.size() != n_tokens) {
            return h->fail_cstr(FOVEA_KV_ERR_CORRUPT, "CKVP physical cell count mismatch");
        }
        if (h->stream_active) {
            if (!h->refresh_seq0_last_logits(err)) {
                return h->fail(FOVEA_KV_ERR_INTERNAL, err);
            }
        }
    }

    PoolPage staged{};
    staged.page_id = pid;
    staged.n_tokens = n_tokens;
    staged.has_shifted = loaded_min != 0;
    std::memcpy(staged.content_sha256, content_sha, 32u);
    staged.wsig = std::move(wsig);
    staged.phys_cells = std::move(phys_cells);

    load_stage_guard.active = false;
    return h->commit_staged_page(std::move(staged), out_meta);
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_encode_ckvp_isolated(const char *model_path,
                                                             const char *utf8_text,
                                                             const char *out_path,
                                                             int32_t wsig_layer,
                                                             int32_t threads,
                                                             fovea_kv_page_meta_t *out_meta,
                                                             char *err_buf,
                                                             size_t err_cap) {
    write_err_buf_cstr(err_buf, err_cap, "");
    if (!model_path || model_path[0] == '\0' || !utf8_text || !out_path || out_path[0] == '\0' || threads <= 0) {
        write_err_buf_cstr(err_buf, err_cap, "invalid arguments to fovea_kv_encode_ckvp_isolated");
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    FOVEA_C_TRY
    const std::string txt(utf8_text);
    if (!is_valid_utf8(txt)) {
        write_err_buf_cstr(err_buf, err_cap, "invalid UTF-8 text");
        return FOVEA_KV_ERR_INVALID_ARG;
    }

    {
        std::string reg_err;
        if (!ensure_regular_file_nonblock(model_path, reg_err)) {
            write_err_buf_cstr(err_buf, err_cap, reg_err.c_str());
            return FOVEA_KV_ERR_IO;
        }
    }

    llama_log_set(quiet_llama_log, nullptr);
    llama_backend_init();

    /* Strict off-GPU isolated encoding rule: ngl=0, offload_kqv=false, op_offload=false, ubatch<=128 */
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        write_err_buf_cstr(err_buf, err_cap, "llama_model_load_from_file failed");
        return FOVEA_KV_ERR_IO;
    }

    if (llama_model_is_hybrid(model) || llama_model_is_recurrent(model) || llama_model_n_swa(model) != 0) {
        llama_model_free(model);
        write_err_buf_cstr(err_buf, err_cap, "CKVP0001 requires full attention");
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const uint32_t n_layer = static_cast<uint32_t>(llama_model_n_layer(model));
    const uint32_t n_embd = static_cast<uint32_t>(llama_model_n_embd(model));
    const uint32_t n_head = static_cast<uint32_t>(llama_model_n_head(model));
    const uint32_t n_head_kv = static_cast<uint32_t>(llama_model_n_head_kv(model));
    const uint32_t vocab_size = static_cast<uint32_t>(llama_vocab_n_tokens(vocab));

    bool ok_w = false;
    const uint32_t res_wsig = resolve_layer_depth(wsig_layer, 0.639, n_layer, ok_w);
    if (!ok_w) {
        llama_model_free(model);
        write_err_buf_cstr(err_buf, err_cap, "wsig_layer out of range");
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    const std::vector<llama_token> toks = tokenize_text(vocab, txt, false);
    if (toks.empty()) {
        llama_model_free(model);
        write_err_buf_cstr(err_buf, err_cap, "empty page");
        return FOVEA_KV_ERR_INVALID_ARG;
    }

    uint8_t model_fp[32];
    std::string fp_err;
    if (!compute_model_content_fingerprint(model_path, model, vocab, n_layer, n_embd,
                                           n_head, n_head_kv, vocab_size, res_wsig,
                                           model_fp, fp_err)) {
        llama_model_free(model);
        write_err_buf_cstr(err_buf, err_cap, fp_err.c_str());
        return FOVEA_KV_ERR_IO;
    }

    TapContext tap;
    tap.init(n_layer, n_head, n_embd, 0u, res_wsig);
    tap.reset_wsig_mean();
    tap.capture_wsig_mean = true;

    const uint32_t ubatch = 128u;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = std::max<uint32_t>(512u, static_cast<uint32_t>(toks.size()) + 32u);
    cp.n_batch = ubatch;
    cp.n_ubatch = ubatch;
    cp.n_seq_max = 2u;
    cp.n_outputs_max = ubatch;
    cp.kv_unified = true;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.no_perf = true;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = fovea_eval_cb;
    cp.cb_eval_user_data = &tap;

    ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        write_err_buf_cstr(err_buf, err_cap, "llama_init_from_model failed in isolated encode");
        return FOVEA_KV_ERR_INTERNAL;
    }

    size_t off = 0u;
    bool ok = true;
    std::string err;
    while (off < toks.size()) {
        const size_t chunk = std::min<size_t>(ubatch, toks.size() - off);
        llama_batch_ext *batch = llama_batch_ext_init(ctx);
        if (!batch) { ok = false; err = "isolated llama_batch_ext_init failed"; break; }
        for (size_t i = 0; i < chunk; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[off + i]);
            if (idx < 0) { ok = false; err = "isolated llama_batch_ext_add_token failed"; break; }
            const llama_pos p = static_cast<llama_pos>(off + i);
            (void)llama_batch_ext_set_pos(batch, idx, &p);
            (void)llama_batch_ext_set_output_logits(batch, idx, false);
        }
        const int rc = ok ? llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) : -1;
        llama_batch_ext_free(batch);
        if (rc != 0) { ok = false; err = "isolated llama_process failed"; break; }
        if (tap.has_cb_error()) { ok = false; err = tap.cb_error; break; }
        off += chunk;
    }
    tap.capture_wsig_mean = false;

    std::vector<float> wsig(n_embd, 0.0f);
    if (ok) {
        if (tap.wsig_mean_count != toks.size()) {
            ok = false;
            err = "isolated W_sig mean token count mismatch";
        } else {
            const double inv = 1.0 / static_cast<double>(tap.wsig_mean_count);
            for (uint32_t d = 0u; d < n_embd; ++d) {
                const float v = static_cast<float>(tap.wsig_mean_sum[d] * inv);
                if (!std::isfinite(v)) { ok = false; err = "non-finite isolated W_sig"; break; }
                wsig[d] = v;
            }
        }
    }

    std::vector<uint8_t> kv_state;
    if (ok) {
        const size_t sz = llama_state_seq_get_size(ctx, 0);
        if (sz == 0u) { ok = false; err = "isolated get_size returned 0"; }
        else {
            kv_state.resize(sz);
            const size_t wrote = llama_state_seq_get_data(ctx, kv_state.data(), kv_state.size(), 0);
            if (wrote == 0u) { ok = false; err = "isolated get_data returned 0"; }
            else kv_state.resize(wrote);
        }
    }

    llama_free(ctx); ctx = nullptr;
    llama_model_free(model); model = nullptr;

    if (!ok) {
        write_err_buf_cstr(err_buf, err_cap, err.c_str());
        return FOVEA_KV_ERR_INTERNAL;
    }

    uint8_t content_sha[32];
    sha256_buf(reinterpret_cast<const uint8_t *>(txt.data()), txt.size(), content_sha);

    if (!write_ckvp_bytes(kv_state.data(), kv_state.size(), static_cast<uint32_t>(toks.size()),
                          n_layer, n_embd, model_fp, content_sha, wsig, std::string(out_path), err)) {
        write_err_buf_cstr(err_buf, err_cap, err.c_str());
        return FOVEA_KV_ERR_IO;
    }

    if (out_meta) {
        std::memset(out_meta, 0, sizeof(*out_meta));
        out_meta->n_tokens = static_cast<uint32_t>(toks.size());
        out_meta->seq_id = -1;
        out_meta->mode = FOVEA_KV_PAGE_INACTIVE;
        out_meta->rope_delta = 0;
        out_meta->pos_min = -1;
        out_meta->pos_max = -1;
        out_meta->wsig_dim = n_embd;
        hex_encode_fixed(content_sha, 32u, out_meta->content_sha256, FOVEA_KV_SHA256_HEX_LEN);
    }
    return FOVEA_KV_OK;
    } catch (const std::bad_alloc &) {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        write_err_buf_cstr(err_buf, err_cap, "out of host memory");
        return FOVEA_KV_ERR_OOM;
    } catch (const std::exception &e) {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        write_err_buf_cstr(err_buf, err_cap, e.what());
        return FOVEA_KV_ERR_INTERNAL;
    } catch (...) {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        write_err_buf_cstr(err_buf, err_cap, "unknown internal C++ exception");
        return FOVEA_KV_ERR_INTERNAL;
    }
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_evict(fovea_kv_t *h, const char *page_id) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    const char *pid_err = nullptr;
    if (!validate_page_id(page_id, pid_err)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, pid_err);
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.evict(page_id));
    }
    return h->evict_page_internal(std::string(page_id));
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_clear(fovea_kv_t *h) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.clear());
    }
    llama_memory_t mem = llama_get_memory(h->ctx);
    fovea_kv_handle::Seq0TxSnapshot snap;
    std::string snap_err;
    if (!h->capture_seq0_snapshot(snap, snap_err)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, snap_err);
    }
    fovea_kv_handle::Seq0RollbackGuard clear_guard{h, &snap, true};
    snap.saved_pages.reserve(h->pool.size());
    for (auto &kv : h->pool) {
        if (kv.second.mode != FOVEA_KV_PAGE_INACTIVE) {
            snap.saved_pages.push_back(fovea_kv_handle::SavedPageState{
                &kv.second, kv.second.mode, kv.second.rope_delta,
                kv.second.mount_order, kv.second.last_used_tick,
                kv.second.mounted_pos_min, kv.second.mounted_pos_max
            });
        }
    }
    if (!snap.saved_pages.empty()) {
        for (auto &sp : snap.saved_pages) {
            sp.page->mode = FOVEA_KV_PAGE_INACTIVE;
            sp.page->rope_delta = 0;
        }
        std::string err;
        if (!h->remount_seq0(h->stream_active, err, &snap)) {
            return h->fail(FOVEA_KV_ERR_INTERNAL, err);
        }
    }
    clear_guard.commit();
    for (const auto &kv : h->pool) {
        llama_memory_seq_rm(mem, kv.second.seq_id, -1, -1);
        h->evictions_total += 1u;
    }
    h->pool.clear();
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_pool_stats(fovea_kv_t *h, fovea_kv_stats_t *out) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!out) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "out must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        *out = b.stats(); return FOVEA_KV_OK;
    }
    std::memset(out, 0, sizeof(*out));
    out->kv_active = h->cur_kv_active;
    out->logical_pos = h->cur_logical_pos;
    out->band0_tokens = static_cast<uint32_t>(h->sink_toks.size());
    out->band1_mounted_tokens = h->band1_mounted_tokens;
    out->band1_pinned_tokens = h->total_pinned_tokens();
    out->band1_pool_cap = h->band1_pool_cap;
    out->hud_tokens = static_cast<uint32_t>(h->hud_toks.size());
    out->band2_tokens = static_cast<uint32_t>(h->stream_toks.size());
    out->slots_used = static_cast<uint32_t>(h->pool.size());
    out->slots_max = h->band1_max_slots;
    out->evictions_total = h->evictions_total;
    out->last_mount_us = h->last_mount_us;
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_begin(fovea_kv_t *h,
                                                     const char *prompt_utf8,
                                                     uint32_t *out_kv_active) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!prompt_utf8) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "prompt_utf8 must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.prompt(prompt_utf8, true, nullptr, out_kv_active));
    }
    const std::string prompt(prompt_utf8);
    if (!is_valid_utf8(prompt)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid UTF-8 in prompt");

    std::vector<llama_token> ptoks = tokenize_text(h->vocab, prompt, false);
    if (ptoks.empty()) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "prompt tokenized to 0 tokens");
    if (h->band2_ring_cap > 0u && ptoks.size() > h->band2_ring_cap) {
        return h->fail_cstr(FOVEA_KV_ERR_RING_FULL, "prompt exceeds band2_ring_cap");
    }

    /* Check full layout + prompt n_ctx budget read-only BEFORE disturbing any prior stream! */
    uint64_t proj_pos = static_cast<uint64_t>(h->sink_toks.size()) + static_cast<uint64_t>(h->hud_toks.size());
    for (const auto &kv : h->pool) {
        if (kv.second.mode == FOVEA_KV_PAGE_BOKEH) {
            proj_pos += static_cast<uint64_t>(kv.second.n_tokens) + static_cast<uint64_t>(kv.second.rope_delta);
        } else if (kv.second.mode == FOVEA_KV_PAGE_SHARP) {
            proj_pos += static_cast<uint64_t>(kv.second.n_tokens);
        }
    }
    if (h->exceeds_window(proj_pos + ptoks.size()))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "logical span exceeds sliding window");
    if (proj_pos + static_cast<uint64_t>(ptoks.size()) + 4u >= static_cast<uint64_t>(h->n_ctx)) {
        return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "prompt exceeds n_ctx budget");
    }
    const uint64_t proposed_non_band1 = static_cast<uint64_t>(h->sink_toks.size())
                                      + static_cast<uint64_t>(h->hud_toks.size())
                                      + static_cast<uint64_t>(ptoks.size());
    if (static_cast<uint64_t>(h->total_pinned_tokens()) + proposed_non_band1 > static_cast<uint64_t>(h->n_ctx)) {
        return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "prompt exceeds physical KV capacity");
    }

    fovea_kv_handle::Seq0TxSnapshot snap;
    std::string snap_err;
    if (!h->capture_seq0_snapshot(snap, snap_err, false, proposed_non_band1)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, snap_err);
    }
    fovea_kv_handle::Seq0RollbackGuard seq_guard{h, &snap, true};
    std::vector<llama_token> prev_stream_toks = h->stream_toks;
    const bool prev_stream_active = h->stream_active;
    struct BeginStreamGuard {
        fovea_kv_handle *self = nullptr;
        std::vector<llama_token> *saved_toks = nullptr;
        bool saved_active = false;
        bool active = true;
        ~BeginStreamGuard() noexcept {
            if (active && self && saved_toks) {
                self->stream_toks.swap(*saved_toks);
                self->stream_active = saved_active;
            }
        }
    } begin_guard{h, &prev_stream_toks, prev_stream_active, true};

    h->stream_toks.clear();
    h->stream_phys_cells.clear();
    h->stream_active = false;
    h->has_valid_logits = false;
    h->cached_logits_valid = false;

    std::string err;
    if (!h->remount_seq0(true, err, &snap)) {
        return h->fail(FOVEA_KV_ERR_CTX_FULL, err);
    }
    if (h->cur_logical_pos + ptoks.size() + 4u >= h->n_ctx) {
        return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "prompt exceeds n_ctx budget");
    }

    h->band2_pos_start = h->cur_logical_pos;
    const uint32_t next_active = h->cur_kv_active + static_cast<uint32_t>(ptoks.size());
    std::vector<std::string> h_labels, p_labels;
    std::vector<std::vector<uint32_t>> h_cells, p_cells;
    h->fill_gaze_cell_maps(h_labels, h_cells, p_labels, p_cells);

    std::vector<uint32_t> p_phys;
    snap.seq0_mutated = true;
    const llama_seq_id target_seq = snap.use_shadow_seq ? snap.shadow_seq : h->active_seq;
    if (!h->decode_chunked(ptoks.data(), ptoks.size(), static_cast<llama_pos>(h->cur_logical_pos), target_seq,
                           true, h->enable_taps, h->enable_taps, false, h->enable_taps, false, next_active,
                           &h_cells, &p_cells, h->enable_taps ? &p_phys : nullptr, err)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, err);
    }

    h->stream_toks = std::move(ptoks);
    h->stream_phys_cells = std::move(p_phys);
    h->cur_kv_active = next_active;
    h->cur_logical_pos += static_cast<uint32_t>(h->stream_toks.size());
    h->stream_active = true;
    h->has_valid_logits = true;
    h->capture_live_logits_noexcept();
    begin_guard.active = false;
    seq_guard.commit();

    if (out_kv_active) *out_kv_active = h->cur_kv_active;
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_append(fovea_kv_t *h,
                                                      const char *utf8_text,
                                                      uint32_t *out_n_tokens,
                                                      uint32_t *out_kv_active) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!utf8_text) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "utf8_text must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.prompt(utf8_text, false, out_n_tokens, out_kv_active));
    }
    if (!h->stream_active) return h->fail_cstr(FOVEA_KV_ERR_NOT_INITIALIZED, "call fovea_kv_stream_begin first");

    const std::string txt(utf8_text);
    if (!is_valid_utf8(txt)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid UTF-8 in append text");
    const std::vector<llama_token> toks = tokenize_text(h->vocab, txt, false);
    if (toks.empty()) {
        if (out_n_tokens) *out_n_tokens = 0u;
        if (out_kv_active) *out_kv_active = h->cur_kv_active;
        return FOVEA_KV_OK;
    }
    if (h->band2_ring_cap > 0u && h->stream_toks.size() + toks.size() > h->band2_ring_cap) {
        return h->fail_cstr(FOVEA_KV_ERR_RING_FULL, "stream_append exceeds band2_ring_cap");
    }
    if (h->exceeds_window(h->cur_logical_pos + toks.size()))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "logical span exceeds sliding window");
    if (h->cur_logical_pos + toks.size() + 4u >= h->n_ctx) {
        return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "stream_append exceeds n_ctx budget");
    }
    if (h->total_phys_used_cells() + static_cast<uint64_t>(toks.size()) > static_cast<uint64_t>(h->n_ctx)) {
        return h->fail_cstr(FOVEA_KV_ERR_CTX_FULL, "stream_append exceeds physical KV capacity");
    }

    const uint32_t next_active = h->cur_kv_active + static_cast<uint32_t>(toks.size());
    std::vector<std::string> h_labels, p_labels;
    std::vector<std::vector<uint32_t>> h_cells, p_cells;
    h->fill_gaze_cell_maps(h_labels, h_cells, p_labels, p_cells);

    /* Pre-reserve stream vectors BEFORE decode_chunked so post-decode insertion is noexcept! */
    h->stream_toks.reserve(h->stream_toks.size() + toks.size());
    if (h->enable_taps) {
        h->stream_phys_cells.reserve(h->stream_phys_cells.size() + toks.size());
    }

    /* Save pre-append tap state and arm an atomic KV/metadata rollback guard so ANY mid-chunk
     * decode_chunked failure or exception removes all partially decoded cells [old_pos, -1)
     * and preserves pre-append cached_logits & tap telemetry cleanly! */
    const llama_pos old_pos = static_cast<llama_pos>(h->cur_logical_pos);
    auto saved_gaze = h->tap.last_gaze;
    std::vector<float> saved_wsig = h->tap.last_wsig_vec;
    std::vector<float> saved_sem = h->tap.last_sem_vec;
    std::vector<float> saved_final = h->tap.last_final_vec;
    const bool prev_wsig_seen = h->tap.last_wsig_seen;
    const bool prev_sem_seen = h->tap.last_sem_seen;
    const bool prev_final_seen = h->tap.last_final_seen;
    const bool prev_has_logits = h->has_valid_logits;
    const bool prev_cached_valid = h->cached_logits_valid;
    struct AppendRollbackGuard {
        fovea_kv_handle *self = nullptr;
        llama_pos cut_pos = 0;
        decltype(TapContext::last_gaze) *gaze = nullptr;
        std::vector<float> *wsig = nullptr;
        std::vector<float> *sem = nullptr;
        std::vector<float> *fin = nullptr;
        bool wsig_seen = false;
        bool sem_seen = false;
        bool fin_seen = false;
        bool has_logits = false;
        bool cached_ok = false;
        bool active = true;
        ~AppendRollbackGuard() noexcept {
            if (active && self && self->ctx) {
                if (!self->arch.is_hybrid)
                    llama_memory_seq_rm(llama_get_memory(self->ctx), self->active_seq, cut_pos, -1);
                self->tap.prune_k_shift_cancel_ge(cut_pos);
                if (gaze) std::swap(self->tap.last_gaze, *gaze);
                if (wsig) self->tap.last_wsig_vec.swap(*wsig);
                if (sem) self->tap.last_sem_vec.swap(*sem);
                if (fin) self->tap.last_final_vec.swap(*fin);
                self->tap.last_wsig_seen = wsig_seen;
                self->tap.last_sem_seen = sem_seen;
                self->tap.last_final_seen = fin_seen;
                self->has_valid_logits = has_logits;
                self->cached_logits_valid = cached_ok;
            }
        }
    } append_guard{h, old_pos, &saved_gaze, &saved_wsig, &saved_sem, &saved_final,
                   prev_wsig_seen, prev_sem_seen, prev_final_seen, prev_has_logits, prev_cached_valid, true};

    std::vector<uint32_t> new_cells;
    std::string err;
    fovea_kv_handle::StreamStep append_step(*h);
    if (!h->decode_chunked(toks.data(), toks.size(), old_pos, append_step.seq,
                           true, h->enable_taps, h->enable_taps, false, h->enable_taps, false, next_active,
                           &h_cells, &p_cells, h->enable_taps ? &new_cells : nullptr, err)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, err);
    }

    h->stream_toks.insert(h->stream_toks.end(), toks.begin(), toks.end());
    h->stream_phys_cells.insert(h->stream_phys_cells.end(), new_cells.begin(), new_cells.end());
    h->cur_kv_active = next_active;
    h->cur_logical_pos += static_cast<uint32_t>(toks.size());
    h->has_valid_logits = true;
    h->capture_live_logits_noexcept();
    append_step.commit();
    append_guard.active = false;

    if (out_n_tokens) *out_n_tokens = static_cast<uint32_t>(toks.size());
    if (out_kv_active) *out_kv_active = h->cur_kv_active;
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_generate(fovea_kv_t *h,
                                                        const fovea_kv_gen_cfg_t *cfg,
                                                        fovea_kv_gen_result_t *out) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!cfg || !out) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "cfg and out must be non-null");
    std::memset(out, 0, sizeof(*out));
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.generate(*cfg, *out));
    }
    if (!h->stream_active || !h->has_valid_logits) {
        return h->fail_cstr(FOVEA_KV_ERR_NOT_INITIALIZED, "call fovea_kv_stream_begin before generate");
    }
    if (cfg->max_tokens == 0u || cfg->max_tokens > h->n_ctx) {
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid max_tokens");
    }
    if (!std::isfinite(cfg->temperature) || !std::isfinite(cfg->top_p)) {
        return h->fail_cstr(FOVEA_KV_ERR_NONFINITE, "temperature and top_p must be finite");
    }
    if (cfg->temperature < 0.0f || cfg->top_p <= 0.0f || cfg->top_p > 1.0f) {
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "temperature must be >= 0 and top_p in (0, 1]");
    }
    if (cfg->n_stop_seqs > 0u && !cfg->stop_seqs) {
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "null stop_seqs with n_stop_seqs > 0");
    }

    const double t0 = now_ms();
    std::vector<std::string> stops;
    stops.reserve(cfg->n_stop_seqs);
    for (size_t i = 0; i < cfg->n_stop_seqs; ++i) {
        if (cfg->stop_seqs[i] && cfg->stop_seqs[i][0] != '\0') {
            stops.emplace_back(cfg->stop_seqs[i]);
        }
    }

    std::vector<llama_token> forced_toks;
    if (cfg->force_text && cfg->force_text[0] != '\0') {
        const std::string forced(cfg->force_text);
        if (!is_valid_utf8(forced))
            return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid UTF-8 in force_text");
        forced_toks = tokenize_text(h->vocab, forced, false);
        if (forced_toks.empty())
            return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "force_text produced no tokens");
    }

    std::vector<std::string> hud_labels, page_labels;
    std::vector<std::vector<uint32_t>> hud_cells, page_cells;
    h->fill_gaze_cell_maps(hud_labels, hud_cells, page_labels, page_cells);

    std::vector<double> acc_hud_raw(hud_labels.size(), 0.0);
    std::vector<double> acc_hud_norm(hud_labels.size(), 0.0);
    std::vector<double> acc_page_raw(page_labels.size(), 0.0);
    std::vector<double> acc_page_norm(page_labels.size(), 0.0);
    uint32_t n_gaze_steps = 0u;
    double last_mass_sum = 0.0, last_head_err = 0.0, last_pad_mass = 0.0;

    if (cfg->capture_gaze && h->enable_taps && h->tap.last_gaze.valid &&
        h->tap.last_gaze.hud_raw.size() == hud_labels.size() &&
        h->tap.last_gaze.page_raw.size() == page_labels.size()) {
        last_mass_sum = h->tap.last_gaze.mass_sum;
        last_head_err = h->tap.last_gaze.max_head_err;
        last_pad_mass = h->tap.last_gaze.pad_mass;
    }

    std::mt19937_64 rng(cfg->seed == 0u ? 1337u : cfg->seed);
    std::string acc_text;
    std::string utf8_pending;
    std::vector<int32_t> emitted_ids;
    std::string matched_stop;
    fovea_kv_stop_reason_t reason = FOVEA_KV_STOP_MAX_TOKENS;

    const uint32_t limit = forced_toks.empty()
                               ? cfg->max_tokens
                               : std::min<uint32_t>(cfg->max_tokens, static_cast<uint32_t>(forced_toks.size()));

    if (h->exceeds_window(uint64_t(h->cur_logical_pos) + limit))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "logical span exceeds sliding window");
    auto check_stop = [&](const std::string &s, std::string &matched) -> bool {
        for (const auto &st : stops) {
            if (s.size() >= st.size() && s.compare(s.size() - st.size(), st.size(), st) == 0) {
                matched = st;
                return true;
            }
        }
        return false;
    };

    struct GenerateTransaction {
        fovea_kv_handle &h;
        uint32_t pos = h.cur_logical_pos, active = h.cur_kv_active;
        size_t tokens = h.stream_toks.size(), cells = h.stream_phys_cells.size();
        decltype(h.cached_logits) logits = h.cached_logits;
        decltype(h.tap.last_gaze) gaze = h.tap.last_gaze;
        std::vector<float> wsig = h.tap.last_wsig_vec, sem = h.tap.last_sem_vec, final = h.tap.last_final_vec;
        bool cached = h.cached_logits_valid, w = h.tap.last_wsig_seen;
        bool s = h.tap.last_sem_seen, f = h.tap.last_final_seen;
        bool committed = false;
        ~GenerateTransaction() noexcept {
            if (committed) return;
            if (!h.arch.is_hybrid) {
                llama_memory_seq_rm(llama_get_memory(h.ctx), h.active_seq, pos, -1);
                h.tap.prune_k_shift_cancel_ge(pos);
            }
            h.stream_toks.resize(tokens);
            h.stream_phys_cells.resize(cells);
            h.cur_logical_pos = pos;
            h.cur_kv_active = active;
            h.cached_logits.swap(logits);
            h.cached_logits_valid = cached;
            std::swap(h.tap.last_gaze, gaze);
            h.tap.last_wsig_vec.swap(wsig);
            h.tap.last_sem_vec.swap(sem);
            h.tap.last_final_vec.swap(final);
            h.tap.last_wsig_seen = w;
            h.tap.last_sem_seen = s;
            h.tap.last_final_seen = f;
        }
    } transaction{*h};
    fovea_kv_handle::StreamStep token_step(*h);
    std::string err;
    for (uint32_t step = 0u; step < limit; ++step) {
#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
        if (step == 1 && fault_env_enabled("FOVEA_KV_FAULT_GENERATE_SECOND_STEP"))
            return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "injected second-step decode error");
#endif
        if (h->band2_ring_cap > 0u && h->stream_toks.size() >= h->band2_ring_cap) {
            reason = FOVEA_KV_STOP_RING_LIMIT;
            break;
        }
        if (h->cur_logical_pos + 2u >= h->n_ctx || h->total_phys_used_cells() + 1u > static_cast<uint64_t>(h->n_ctx)) {
            reason = FOVEA_KV_STOP_MAX_TOKENS;
            break;
        }
        llama_token next_tok = -1;
        if (!forced_toks.empty()) {
            next_tok = forced_toks[step];
        } else {
            const float *logits = h->current_logits_ptr();
            if (!sample_next_token(logits, h->vocab_size, cfg->temperature, cfg->top_p, rng, next_tok, err)) {
                return h->fail(FOVEA_KV_ERR_NONFINITE, err);
            }
        }
        if (forced_toks.empty() && llama_vocab_is_eog(h->vocab, next_tok)) {
            reason = FOVEA_KV_STOP_EOG;
            break;
        }

        emitted_ids.push_back(static_cast<int32_t>(next_tok));
        utf8_pending += token_piece(h->vocab, next_tok);
        acc_text += drain_complete_utf8(utf8_pending, false);

        const bool hit_stop = check_stop(acc_text, matched_stop);
        const bool hit_ring_after = (h->band2_ring_cap > 0u && h->stream_toks.size() + 1u >= h->band2_ring_cap);
        const bool is_last_step = hit_stop || hit_ring_after || (step + 1u == limit);
        const bool do_gaze = cfg->capture_gaze && h->enable_taps;
        const bool do_wsig = cfg->capture_wsig && h->enable_taps && is_last_step;
        const bool do_eplh = cfg->capture_eplh && h->enable_taps && is_last_step && h->eplh.is_loaded();

        const uint32_t next_active = h->cur_kv_active + 1u;
        std::vector<uint32_t> step_cell;
        if (!h->decode_chunked(&next_tok, 1u, static_cast<llama_pos>(h->cur_logical_pos), token_step.seq,
                               true, do_gaze, do_wsig, false, do_eplh, false, next_active,
                               &hud_cells, &page_cells, h->enable_taps ? &step_cell : nullptr, err)) {
            return h->fail(FOVEA_KV_ERR_INTERNAL, err);
        }
        h->stream_toks.push_back(next_tok);
        if (step_cell.size() == 1u) h->stream_phys_cells.push_back(step_cell[0]);
        h->cur_kv_active = next_active;
        h->cur_logical_pos += 1u;
        h->has_valid_logits = true;
        h->capture_live_logits_noexcept();

        if (do_gaze && h->tap.last_gaze.valid) {
            for (size_t i = 0; i < hud_labels.size(); ++i) {
                acc_hud_raw[i] += h->tap.last_gaze.hud_raw[i];
                acc_hud_norm[i] += h->tap.last_gaze.hud_norm[i];
            }
            for (size_t i = 0; i < page_labels.size(); ++i) {
                acc_page_raw[i] += h->tap.last_gaze.page_raw[i];
                acc_page_norm[i] += h->tap.last_gaze.page_norm[i];
            }
            last_mass_sum = h->tap.last_gaze.mass_sum;
            last_head_err = h->tap.last_gaze.max_head_err;
            last_pad_mass = h->tap.last_gaze.pad_mass;
            ++n_gaze_steps;
        }
        if (hit_stop) {
            reason = FOVEA_KV_STOP_SEQ;
            break;
        }
        if (hit_ring_after && (step + 1u < limit)) {
            reason = FOVEA_KV_STOP_RING_LIMIT;
            break;
        }
        if (hit_ring_after && (step + 1u == limit)) {
            reason = FOVEA_KV_STOP_RING_LIMIT;
        }
    }

    if (!utf8_pending.empty()) {
        acc_text += drain_complete_utf8(utf8_pending, true);
    }

    if (n_gaze_steps == 0u && cfg->capture_gaze && h->enable_taps && h->tap.last_gaze.valid &&
        h->tap.last_gaze.hud_raw.size() == hud_labels.size() &&
        h->tap.last_gaze.page_raw.size() == page_labels.size()) {
        acc_hud_raw = h->tap.last_gaze.hud_raw;
        acc_hud_norm = h->tap.last_gaze.hud_norm;
        acc_page_raw = h->tap.last_gaze.page_raw;
        acc_page_norm = h->tap.last_gaze.page_norm;
        n_gaze_steps = 1u;
    }

    /* Atomic RAII-guarded gen_result construction:
     * GenResultGuard owns every C allocation in `tmp` until publication at `*out = tmp;`,
     * guaranteeing zero memory leaks on ANY C++ exception (e.g., std::bad_alloc inside
     * eplh.eval) OR any early error return! */
    struct GenResultGuard {
        fovea_kv_gen_result_t *p = nullptr;
        explicit GenResultGuard(fovea_kv_gen_result_t *ptr) noexcept : p(ptr) {}
        ~GenResultGuard() noexcept {
            if (p) fovea_kv_gen_result_free(p);
        }
        GenResultGuard(const GenResultGuard &) = delete;
        GenResultGuard &operator=(const GenResultGuard &) = delete;
        void release() noexcept { p = nullptr; }
    };

    fovea_kv_gen_result_t tmp{};
    GenResultGuard tmp_guard(&tmp);
    auto abort_oom = [&]() -> fovea_kv_status_t {
        return h->fail_cstr(FOVEA_KV_ERR_OOM, "out of memory constructing gen_result");
    };

    tmp.text = dup_cstr(acc_text);
    if (!tmp.text) return abort_oom();
    tmp.text_len = acc_text.size();

    if (!emitted_ids.empty()) {
        tmp.token_ids = static_cast<int32_t *>(std::malloc(emitted_ids.size() * sizeof(int32_t)));
        if (!tmp.token_ids) return abort_oom();
        std::memcpy(tmp.token_ids, emitted_ids.data(), emitted_ids.size() * sizeof(int32_t));
        tmp.n_tokens = emitted_ids.size();
    }
    tmp.stop_reason = reason;
    if (!matched_stop.empty()) {
        tmp.matched_stop = dup_cstr(matched_stop);
        if (!tmp.matched_stop) return abort_oom();
    }
    tmp.kv_active = h->cur_kv_active;
    tmp.logical_pos = h->cur_logical_pos;
    tmp.gaze_mass_sum = last_mass_sum;
    tmp.gaze_max_head_err = last_head_err;
    tmp.gaze_pad_mass = last_pad_mass;

    if (n_gaze_steps > 0u) {
        const double inv = 1.0 / static_cast<double>(n_gaze_steps);
        if (!hud_labels.empty()) {
            tmp.hud_gaze = static_cast<fovea_kv_gaze_entry_t *>(
                std::calloc(hud_labels.size(), sizeof(fovea_kv_gaze_entry_t))
            );
            if (!tmp.hud_gaze) return abort_oom();
            tmp.n_hud_gaze = hud_labels.size();
            for (size_t i = 0; i < hud_labels.size(); ++i) {
                tmp.hud_gaze[i].label = dup_cstr(hud_labels[i]);
                if (!tmp.hud_gaze[i].label) return abort_oom();
                tmp.hud_gaze[i].raw_mass = acc_hud_raw[i] * inv;
                tmp.hud_gaze[i].norm_mass = acc_hud_norm[i] * inv;
                tmp.hud_gaze[i].n_tokens = static_cast<uint32_t>(hud_cells[i].size());
            }
        }
        if (!page_labels.empty()) {
            tmp.page_gaze = static_cast<fovea_kv_gaze_entry_t *>(
                std::calloc(page_labels.size(), sizeof(fovea_kv_gaze_entry_t))
            );
            if (!tmp.page_gaze) return abort_oom();
            tmp.n_page_gaze = page_labels.size();
            for (size_t i = 0; i < page_labels.size(); ++i) {
                tmp.page_gaze[i].label = dup_cstr(page_labels[i]);
                if (!tmp.page_gaze[i].label) return abort_oom();
                tmp.page_gaze[i].raw_mass = acc_page_raw[i] * inv;
                tmp.page_gaze[i].norm_mass = acc_page_norm[i] * inv;
                tmp.page_gaze[i].n_tokens = static_cast<uint32_t>(page_cells[i].size());
            }
        }
    }

    if (cfg->capture_wsig && h->enable_taps && h->tap.last_wsig_seen && !h->tap.last_wsig_vec.empty()) {
        tmp.query_wsig = static_cast<float *>(std::malloc(h->tap.last_wsig_vec.size() * sizeof(float)));
        if (!tmp.query_wsig) return abort_oom();
        std::memcpy(tmp.query_wsig, h->tap.last_wsig_vec.data(), h->tap.last_wsig_vec.size() * sizeof(float));
        tmp.query_wsig_dim = h->tap.last_wsig_vec.size();
    }

    if (cfg->capture_eplh && h->enable_taps && h->eplh.is_loaded() &&
        h->tap.last_sem_seen && h->tap.last_final_seen) {
        const float *logits = h->current_logits_ptr();
        std::string eerr;
        if (!h->eplh.eval(h->tap.last_sem_vec.data(), h->tap.last_final_vec.data(),
                          h->n_embd, logits, h->vocab_size, tmp.eplh, eerr)) {
            return h->fail(FOVEA_KV_ERR_NONFINITE, eerr);
        }
    }

#ifdef FOVEA_KV_ENABLE_FAULT_INJECTION
    if (fault_env_enabled("FOVEA_KV_FAULT_GEN_RESULT_OOM")) {
        throw std::bad_alloc();
    }
#endif

    tmp.elapsed_ms = now_ms() - t0;
    *out = tmp;
    token_step.commit();
    transaction.committed = true;
    tmp_guard.release();
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API void fovea_kv_gen_result_free(fovea_kv_gen_result_t *res) {
    if (!res) return;
    std::free(res->text);
    std::free(res->token_ids);
    std::free(res->matched_stop);
    if (res->hud_gaze) {
        for (size_t i = 0; i < res->n_hud_gaze; ++i) std::free(res->hud_gaze[i].label);
        std::free(res->hud_gaze);
    }
    if (res->page_gaze) {
        for (size_t i = 0; i < res->n_page_gaze; ++i) std::free(res->page_gaze[i].label);
        std::free(res->page_gaze);
    }
    std::free(res->query_wsig);
    std::memset(res, 0, sizeof(*res));
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_evict_ring(fovea_kv_t *h,
                                                          uint32_t drop_n_tokens,
                                                          uint32_t *out_dropped,
                                                          uint32_t *out_kv_active) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    FOVEA_C_TRY
    if (h->backend) {
        return h->backend_status(FOVEA_KV_ERR_UNSUPPORTED);
    }
    if (!h->stream_active || h->stream_toks.empty()) {
        if (out_dropped) *out_dropped = 0u;
        if (out_kv_active) *out_kv_active = h->cur_kv_active;
        return FOVEA_KV_OK;
    }
    const uint32_t avail = static_cast<uint32_t>(h->stream_toks.size());
    const uint32_t max_drop = (avail > 1u) ? (avail - 1u) : 0u;
    const uint32_t drop = std::min<uint32_t>(drop_n_tokens, max_drop);
    if (drop == 0u) {
        if (out_dropped) *out_dropped = 0u;
        if (out_kv_active) *out_kv_active = h->cur_kv_active;
        return FOVEA_KV_OK;
    }

    /* Atomic full-operation guard around ring eviction using an independent pre-allocated
     * serialized seq-0 backup so seq_rm + seq_add(-drop) + refresh_seq0_last_logits rolls back
     * bit-identically with zero K-shift corruption or partial prefix eviction on any failure! */
    fovea_kv_handle::Seq0TxSnapshot snap;
    std::string snap_err;
    if (!h->capture_seq0_snapshot(snap, snap_err, /*force_serialized=*/!h->arch.is_hybrid)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, snap_err);
    }
    fovea_kv_handle::Seq0RollbackGuard seq_guard{h, &snap, true};
    std::vector<llama_token> prev_stream_toks = h->stream_toks;
    struct RingToksGuard {
        fovea_kv_handle *self = nullptr;
        std::vector<llama_token> *saved_toks = nullptr;
        bool active = true;
        ~RingToksGuard() noexcept {
            if (active && self && saved_toks) {
                self->stream_toks.swap(*saved_toks);
            }
        }
    } ring_toks_guard{h, &prev_stream_toks, true};

    if (h->arch.is_hybrid) {
        h->stream_toks.erase(h->stream_toks.begin(), h->stream_toks.begin() + drop);
        std::string err;
        if (!h->remount_seq0(true, err, &snap)) return h->fail(FOVEA_KV_ERR_INTERNAL, err);
        ring_toks_guard.active = false;
        seq_guard.commit();
        if (out_dropped) *out_dropped = drop;
        if (out_kv_active) *out_kv_active = h->cur_kv_active;
        return FOVEA_KV_OK;
    }
    llama_memory_t mem = llama_get_memory(h->ctx);
    const llama_pos p0 = static_cast<llama_pos>(h->band2_pos_start);
    const llama_pos p1 = static_cast<llama_pos>(h->band2_pos_start + drop);
    snap.seq0_mutated = true;
    if (!llama_memory_seq_rm(mem, h->active_seq, p0, p1)) {
        return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "stream_evict_ring: llama_memory_seq_rm failed");
    }
    llama_memory_seq_add(mem, h->active_seq, p1, -1, -static_cast<llama_pos>(drop));
    h->tap.apply_k_shift_ring_evict(p0, p1, static_cast<llama_pos>(drop));

    h->stream_toks.erase(h->stream_toks.begin(), h->stream_toks.begin() + drop);
    if (h->stream_phys_cells.size() >= drop) {
        h->stream_phys_cells.erase(h->stream_phys_cells.begin(), h->stream_phys_cells.begin() + drop);
    }
    h->cur_kv_active -= drop;
    h->cur_logical_pos -= drop;

    std::string err;
    if (!h->refresh_seq0_last_logits(err)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, err);
    }

    const float *logits = h->current_logits_ptr();
    if (!logits) return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "null logits after ring eviction");
    for (uint32_t i = 0u; i < h->vocab_size; ++i) {
        if (!std::isfinite(logits[i])) {
            return h->fail_cstr(FOVEA_KV_ERR_NONFINITE, "non-finite logit detected after ring eviction");
        }
    }

    ring_toks_guard.active = false;
    seq_guard.commit();
    if (out_dropped) *out_dropped = drop;
    if (out_kv_active) *out_kv_active = h->cur_kv_active;
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_stream_reset(fovea_kv_t *h) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.reset());
    }
    fovea_kv_handle::Seq0TxSnapshot snap;
    std::string snap_err;
    const uint64_t reset_shadow_need = static_cast<uint64_t>(h->sink_toks.size())
                                     + static_cast<uint64_t>(h->hud_toks.size());
    if (!h->capture_seq0_snapshot(snap, snap_err, false, reset_shadow_need)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, snap_err);
    }
    fovea_kv_handle::Seq0RollbackGuard seq_guard{h, &snap, true};
    std::vector<llama_token> prev_stream_toks = h->stream_toks;
    const bool prev_stream_active = h->stream_active;
    struct ResetStreamGuard {
        fovea_kv_handle *self = nullptr;
        std::vector<llama_token> *saved_toks = nullptr;
        bool saved_active = false;
        bool active = true;
        ~ResetStreamGuard() noexcept {
            if (active && self && saved_toks) {
                self->stream_toks.swap(*saved_toks);
                self->stream_active = saved_active;
            }
        }
    } reset_guard{h, &prev_stream_toks, prev_stream_active, true};

    h->stream_toks.clear();
    h->stream_phys_cells.clear();
    h->stream_active = false;
    h->has_valid_logits = false;
    h->cached_logits_valid = false;
    std::string err;
    if (!h->remount_seq0(false, err, &snap)) {
        return h->fail(FOVEA_KV_ERR_INTERNAL, err);
    }
    reset_guard.active = false;
    seq_guard.commit();
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_lora_register(fovea_kv_t *h,
                                                      int32_t slot_id,
                                                      const char *gguf_path,
                                                      uint32_t min_layer) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (slot_id < 0 || !gguf_path || gguf_path[0] == '\0') {
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid slot_id or gguf_path");
    }
    FOVEA_C_TRY
    if (h->backend) {
        return h->backend_status(FOVEA_KV_ERR_UNSUPPORTED);
    }
    const std::string path(gguf_path);
    auto itp = h->lora_paths.find(slot_id);
    if (itp != h->lora_paths.end() && itp->second == path && h->lora_slots.count(slot_id)) {
        return FOVEA_KV_OK;
    }

    uint32_t n_tensors = 0u;
    std::string err;
    if (!validate_mlp_only_gguf(path, min_layer, h->n_layer, n_tensors, err)) {
        return h->fail(FOVEA_KV_ERR_LORA_REJECTED, err);
    }

    struct llama_adapter_lora *ad = llama_adapter_lora_init(h->model, path.c_str());
    if (!ad) {
        return h->fail(FOVEA_KV_ERR_IO, "llama_adapter_lora_init failed: " + path);
    }

    auto old = h->lora_slots.find(slot_id);
    if (old != h->lora_slots.end() && old->second) {
        if (h->active_lora_slot == slot_id) {
            (void)h->set_lora_internal(-1, 0.0f);
        }
        llama_adapter_lora_free(old->second);
    }
    h->lora_slots[slot_id] = ad;
    h->lora_paths[slot_id] = path;
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_lora_set_active(fovea_kv_t *h,
                                                        int32_t slot_id,
                                                        float scale) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    FOVEA_C_TRY
    if (h->backend) {
        return h->backend_status(FOVEA_KV_ERR_UNSUPPORTED);
    }
    return h->set_lora_internal(slot_id, scale);
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_tokenize(fovea_kv_t *h,
                                                 const char *utf8_text,
                                                 bool add_special,
                                                 int32_t *out_ids,
                                                 size_t cap,
                                                 size_t *out_n) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!utf8_text || !out_n) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "utf8_text and out_n must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.api.tokenize(b.ctx, utf8_text, add_special, out_ids, cap, out_n));
    }
    const std::string txt(utf8_text);
    if (!is_valid_utf8(txt)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid UTF-8 in tokenize");
    const std::vector<llama_token> toks = tokenize_text(h->vocab, txt, add_special);
    *out_n = toks.size();
    if (!out_ids) return FOVEA_KV_OK;
    if (cap < toks.size()) return h->fail_cstr(FOVEA_KV_ERR_BUFFER_TOO_SMALL, "out_ids buffer too small");
    for (size_t i = 0; i < toks.size(); ++i) out_ids[i] = static_cast<int32_t>(toks[i]);
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_detokenize(fovea_kv_t *h,
                                                   const int32_t *ids,
                                                   size_t n,
                                                   char *out_utf8,
                                                   size_t cap,
                                                   size_t *out_len) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!out_len || (n > 0u && !ids)) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "out_len (and ids when n > 0) must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        return h->backend_status(b.api.detokenize(b.ctx, ids, n, out_utf8, cap, out_len));
    }
    std::string rebuilt;
    rebuilt.reserve(n * 4u);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || static_cast<uint32_t>(ids[i]) >= h->vocab_size) {
            return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "token id out of vocab range");
        }
        rebuilt += token_piece(h->vocab, static_cast<llama_token>(ids[i]));
    }
    *out_len = rebuilt.size();
    if (!out_utf8) return FOVEA_KV_OK;
    if (cap < rebuilt.size() + 1u) return h->fail_cstr(FOVEA_KV_ERR_BUFFER_TOO_SMALL, "out_utf8 buffer too small");
    if (!rebuilt.empty()) std::memcpy(out_utf8, rebuilt.data(), rebuilt.size());
    out_utf8[rebuilt.size()] = '\0';
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_get_logits(fovea_kv_t *h,
                                                   float *out_logits,
                                                   size_t cap,
                                                   size_t *out_n) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!out_n) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "out_n must be non-null");
    FOVEA_C_TRY
    if (h->backend) {
        auto &b = *h->backend;
        if (!b.valid_logits) return h->backend_status(FOVEA_KV_ERR_NOT_INITIALIZED);
        *out_n = b.logits.size();
        if (out_logits && cap < *out_n) return h->backend_status(FOVEA_KV_ERR_BUFFER_TOO_SMALL);
        if (out_logits) std::copy(b.logits.begin(), b.logits.end(), out_logits);
        return FOVEA_KV_OK;
    }
    if (!h->has_valid_logits) return h->fail_cstr(FOVEA_KV_ERR_NOT_INITIALIZED, "no valid logits available");
    *out_n = h->vocab_size;
    if (!out_logits) return FOVEA_KV_OK;
    if (cap < h->vocab_size) return h->fail_cstr(FOVEA_KV_ERR_BUFFER_TOO_SMALL, "logits buffer too small");
    const float *lp = h->current_logits_ptr();
    if (!lp) return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, "llama_get_logits_ith returned null");
    for (uint32_t i = 0u; i < h->vocab_size; ++i) {
        if (!std::isfinite(lp[i])) return h->fail_cstr(FOVEA_KV_ERR_NONFINITE, "non-finite logit");
        out_logits[i] = lp[i];
    }
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_attach_compass(fovea_kv_t *h,
                                                       fovea_kv_compass_t *compass,
                                                       int32_t tap_layer,
                                                       int32_t pool_mode,
                                                       int32_t sync_mode) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!compass) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "compass must be non-null");
    if (h->backend)
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "compass attachment requires native llama.cpp handle");
    if (tap_layer < 0 || static_cast<uint32_t>(tap_layer) >= h->n_layer)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "compass tap_layer out of range");
    if (pool_mode != FOVEA_KV_COMPASS_POOL_LAST_ROW && pool_mode != FOVEA_KV_COMPASS_POOL_MEAN_ALL)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid compass pool_mode");
    if (sync_mode != FOVEA_KV_COMPASS_ASYNC_NONBLOCKING && sync_mode != FOVEA_KV_COMPASS_SYNC_IMMEDIATE)
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "invalid compass sync_mode");
    if (fovea_compass_internal_hidden_dim(compass) != static_cast<int32_t>(h->n_embd))
        return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "compass hidden_dim does not match model n_embd");
    const bool expect_device = (h->ngl > 0);
    if (expect_device && !fovea_kv_compass_cuda_compiled())
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "CUDA compass kernels not compiled for GPU handle");
    if (expect_device && h->tap.multi_stream)
        return h->fail_cstr(FOVEA_KV_ERR_UNSUPPORTED, "multi-stream GPU l_last compass reduction not supported; use CPU mode");
    FOVEA_C_TRY
    if (h->tap.compass) {
        const int32_t wrc = fovea_kv_compass_wait(h->tap.compass, nullptr);
        if (wrc != FOVEA_KV_COMPASS_OK) {
            return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, fovea_kv_compass_last_error());
        }
    }
    if (expect_device && !h->tap.compass_pinned_hit) {
        if (fovea_kv_compass_alloc_pinned_hit(&h->tap.compass_pinned_hit) != FOVEA_KV_COMPASS_OK) {
            return h->fail_cstr(FOVEA_KV_ERR_OOM, fovea_kv_compass_last_error());
        }
    }
    h->tap.compass               = compass;
    h->tap.compass_tap_layer     = tap_layer;
    h->tap.compass_hidden_dim    = static_cast<int32_t>(h->n_embd);
    h->tap.compass_pool_mode     = pool_mode;
    h->tap.compass_sync_mode     = sync_mode;
    h->tap.compass_expect_device = expect_device;
    h->tap.compass_seen          = false;
    h->tap.compass_rc            = FOVEA_KV_COMPASS_OK;
    h->tap.last_compass_hit      = fovea_kv_compass_hit_t{};
    h->tap.compass_enabled       = true;
    return FOVEA_KV_OK;
    FOVEA_C_CATCH_HANDLE(h)
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_detach_compass(fovea_kv_t *h) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (h->tap.compass) {
        const int32_t wrc = fovea_kv_compass_wait(h->tap.compass, nullptr);
        if (wrc != FOVEA_KV_COMPASS_OK) {
            return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, fovea_kv_compass_last_error());
        }
    }
    h->tap.compass_enabled       = false;
    h->tap.compass               = nullptr;
    h->tap.compass_tap_layer     = -1;
    h->tap.compass_hidden_dim    = 0;
    h->tap.compass_expect_device = false;
    h->tap.compass_seen          = false;
    h->tap.compass_rc            = FOVEA_KV_COMPASS_OK;
    if (h->tap.compass_pinned_hit) {
        fovea_kv_compass_free_pinned_hit(h->tap.compass_pinned_hit);
        h->tap.compass_pinned_hit = nullptr;
    }
    return FOVEA_KV_OK;
}

FOVEA_KV_API fovea_kv_status_t fovea_kv_last_compass_hit(fovea_kv_t *h,
                                                         fovea_kv_compass_hit_t *out_hit) {
    if (!h) return FOVEA_KV_ERR_INVALID_ARG;
    if (!out_hit) return h->fail_cstr(FOVEA_KV_ERR_INVALID_ARG, "out_hit must be non-null");
    if (!h->tap.compass_enabled || !h->tap.compass)
        return h->fail_cstr(FOVEA_KV_ERR_NOT_INITIALIZED, "no compass attached");
    if (h->tap.compass_pinned_hit) {
        const int32_t wrc = fovea_kv_compass_wait(h->tap.compass, &h->tap.last_compass_hit);
        if (wrc != FOVEA_KV_COMPASS_OK) {
            return h->fail_cstr(FOVEA_KV_ERR_INTERNAL, fovea_kv_compass_last_error());
        }
    }
    std::memcpy(out_hit, &h->tap.last_compass_hit, sizeof(fovea_kv_compass_hit_t));
    return FOVEA_KV_OK;
}

} /* extern "C" */
