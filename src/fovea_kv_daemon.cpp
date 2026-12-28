/* SPDX-License-Identifier: MIT */
/* fovea_kv_daemon.cpp — Thin line-delimited JSON-RPC stdio daemon built STRICTLY on fovea_kv.h.
 *
 * - Zero app logic, zero llama.cpp headers, explicit error status codes only.
 * - Hard 1 MiB JSON frame cap, strict UTF-8 validation, strict JSON parser.
 */

#include "fovea_kv.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

static constexpr size_t MAX_JSON_FRAME_BYTES = 1024u * 1024u;
static constexpr int MAX_JSON_DEPTH = 16;

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static void append_f64(std::ostringstream &oss, double v, int prec = 8) {
    if (!std::isfinite(v)) {
        oss << "null";
        return;
    }
    oss << std::fixed << std::setprecision(prec) << v;
}

static bool is_valid_utf8(const std::string &s) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c0 = static_cast<unsigned char>(s[i]);
        if (c0 <= 0x7Fu) ++i;
        else if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 1u >= n || (static_cast<unsigned char>(s[i + 1u]) & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (c0 >= 0xE0u && c0 <= 0xEFu) {
            if (i + 2u >= n) return false;
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1u]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2u]);
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            if (c0 == 0xE0u && c1 < 0xA0u) return false;
            if (c0 == 0xEDu && c1 >= 0xA0u) return false;
            i += 3u;
        } else if (c0 >= 0xF0u && c0 <= 0xF4u) {
            if (i + 3u >= n) return false;
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1u]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2u]);
            const unsigned char c3 = static_cast<unsigned char>(s[i + 3u]);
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

static void append_utf8_cp(std::string &out, uint32_t cp) {
    if (cp <= 0x7Fu) out.push_back(static_cast<char>(cp));
    else if (cp <= 0x7FFu) {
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

static bool parse_hex4(const std::string &s, size_t pos, uint32_t &out) {
    if (pos + 4u > s.size()) return false;
    uint32_t v = 0;
    for (size_t i = 0; i < 4u; ++i) {
        char c = s[pos + i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

static size_t skip_ws(const std::string &s, size_t pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    return pos;
}

static bool read_bounded_line(std::istream &in, std::string &out, bool &oversized) {
    out.clear();
    oversized = false;
    int ch = 0;
    bool got_any = false;
    while ((ch = in.get()) != std::char_traits<char>::eof()) {
        got_any = true;
        if (ch == '\n') break;
        if (!oversized) {
            if (out.size() >= MAX_JSON_FRAME_BYTES) {
                oversized = true;
                out.clear();
            } else {
                out.push_back(static_cast<char>(ch));
            }
        }
    }
    if (!got_any) return false;
    if (!oversized && !out.empty() && out.back() == '\r') out.pop_back();
    return true;
}

struct JsonVal {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool is_bool() const { return kind == Kind::Bool; }
    bool is_int() const { return kind == Kind::Int; }
    bool is_number() const { return kind == Kind::Int || kind == Kind::Double; }
    bool is_string() const { return kind == Kind::String; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_object() const { return kind == Kind::Object; }
    double as_double() const { return (kind == Kind::Int) ? static_cast<double>(ival) : dval; }

    const JsonVal *find(const std::string &k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

static bool parse_json_string(const std::string &s, size_t &pos, std::string &out, std::string &err) {
    pos = skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') { err = "expected JSON string"; return false; }
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const unsigned char uc = static_cast<unsigned char>(s[pos++]);
        if (uc == '"') return true;
        if (uc < 0x20u) { err = "unescaped control character"; return false; }
        if (uc == '\\') {
            if (pos >= s.size()) { err = "truncated escape"; return false; }
            const char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(s, pos, cp)) { err = "invalid \\uXXXX"; return false; }
                    pos += 4u;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos + 6u > s.size() || s[pos] != '\\' || s[pos + 1u] != 'u') {
                            err = "unpaired high surrogate"; return false;
                        }
                        uint32_t lo = 0;
                        if (!parse_hex4(s, pos + 2u, lo) || lo < 0xDC00u || lo > 0xDFFFu) {
                            err = "invalid low surrogate"; return false;
                        }
                        pos += 6u;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        err = "unpaired low surrogate"; return false;
                    }
                    if (cp == 0u) { err = "interior NUL (\\u0000) not allowed in JSON string"; return false; }
                    append_utf8_cp(out, cp);
                    break;
                }
                default: err = "unknown JSON escape"; return false;
            }
        } else {
            out.push_back(static_cast<char>(uc));
        }
    }
    err = "unterminated JSON string";
    return false;
}

static bool parse_json_value(const std::string &s, size_t &pos, int depth, JsonVal &out, std::string &err);

static bool parse_json_number(const std::string &s, size_t &pos, JsonVal &out, std::string &err) {
    const size_t start = pos;
    if (pos < s.size() && s[pos] == '-') ++pos;
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') { err = "invalid number"; return false; }
    if (s[pos] == '0') {
        ++pos;
        if (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') { err = "leading zero"; return false; }
    } else {
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    bool is_float = false;
    if (pos < s.size() && s[pos] == '.') {
        is_float = true;
        ++pos;
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') { err = "invalid fraction"; return false; }
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        is_float = true;
        ++pos;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') { err = "invalid exponent"; return false; }
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    const std::string tok = s.substr(start, pos - start);
    if (!is_float) {
        errno = 0;
        char *ep = nullptr;
        const long long v = std::strtoll(tok.c_str(), &ep, 10);
        if (errno == ERANGE || ep != tok.c_str() + tok.size()) { err = "int range error"; return false; }
        out.kind = JsonVal::Kind::Int;
        out.ival = static_cast<int64_t>(v);
        out.dval = static_cast<double>(v);
        return true;
    }
    errno = 0;
    char *ep = nullptr;
    const double d = std::strtod(tok.c_str(), &ep);
    if (errno == ERANGE || ep != tok.c_str() + tok.size() || !std::isfinite(d)) { err = "float range error"; return false; }
    out.kind = JsonVal::Kind::Double;
    out.dval = d;
    return true;
}

static bool parse_json_value(const std::string &s, size_t &pos, int depth, JsonVal &out, std::string &err) {
    if (depth > MAX_JSON_DEPTH) { err = "JSON max depth exceeded"; return false; }
    pos = skip_ws(s, pos);
    if (pos >= s.size()) { err = "unexpected end of JSON"; return false; }
    const char c = s[pos];
    if (c == '"') { out = JsonVal{}; out.kind = JsonVal::Kind::String; return parse_json_string(s, pos, out.sval, err); }
    if (c == '{') {
        out = JsonVal{}; out.kind = JsonVal::Kind::Object; ++pos;
        pos = skip_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        while (pos < s.size()) {
            std::string k;
            if (!parse_json_string(s, pos, k, err)) return false;
            pos = skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') { err = "expected ':'"; return false; }
            ++pos;
            JsonVal v{};
            if (!parse_json_value(s, pos, depth + 1, v, err)) return false;
            out.obj[std::move(k)] = std::move(v);
            pos = skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
            err = "expected ',' or '}'";
            return false;
        }
        err = "unterminated object"; return false;
    }
    if (c == '[') {
        out = JsonVal{}; out.kind = JsonVal::Kind::Array; ++pos;
        pos = skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        while (pos < s.size()) {
            JsonVal v{};
            if (!parse_json_value(s, pos, depth + 1, v, err)) return false;
            out.arr.push_back(std::move(v));
            pos = skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
            err = "expected ',' or ']'";
            return false;
        }
        err = "unterminated array"; return false;
    }
    if (c == 't' && s.compare(pos, 4u, "true") == 0) { out = JsonVal{}; out.kind = JsonVal::Kind::Bool; out.bval = true; pos += 4u; return true; }
    if (c == 'f' && s.compare(pos, 5u, "false") == 0) { out = JsonVal{}; out.kind = JsonVal::Kind::Bool; out.bval = false; pos += 5u; return true; }
    if (c == 'n' && s.compare(pos, 4u, "null") == 0) { out = JsonVal{}; out.kind = JsonVal::Kind::Null; pos += 4u; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) { out = JsonVal{}; return parse_json_number(s, pos, out, err); }
    err = "unexpected token";
    return false;
}

static bool parse_json_object(const std::string &line, JsonVal &out, std::string &err) {
    if (!is_valid_utf8(line)) { err = "invalid UTF-8 in JSON frame"; return false; }
    size_t pos = 0;
    if (!parse_json_value(line, pos, 0, out, err)) return false;
    if (!out.is_object()) { err = "JSON frame must be an object"; return false; }
    pos = skip_ws(line, pos);
    if (pos != line.size()) { err = "trailing data after JSON object"; return false; }
    return true;
}

static bool req_str(const JsonVal &o, const char *k, std::string &out, std::string &err) {
    const JsonVal *v = o.find(k);
    if (!v || !v->is_string()) { err = std::string("missing string field: ") + k; return false; }
    out = v->sval;
    return true;
}

static bool opt_int(const JsonVal &o, const char *k, int64_t &out, int64_t lo, int64_t hi, std::string &err) {
    const JsonVal *v = o.find(k);
    if (!v) return true;
    if (!v->is_int() || v->ival < lo || v->ival > hi) { err = std::string("invalid int field: ") + k; return false; }
    out = v->ival;
    return true;
}

static bool opt_double(const JsonVal &o, const char *k, double &out, double lo, double hi, std::string &err) {
    const JsonVal *v = o.find(k);
    if (!v) return true;
    if (!v->is_number()) { err = std::string("invalid number field: ") + k; return false; }
    const double d = v->as_double();
    if (!std::isfinite(d) || d < lo || d > hi) { err = std::string("out-of-range number field: ") + k; return false; }
    out = d;
    return true;
}

static bool opt_bool(const JsonVal &o, const char *k, bool &out, std::string &err) {
    const JsonVal *v = o.find(k);
    if (!v) return true;
    if (!v->is_bool()) { err = std::string("invalid bool field: ") + k; return false; }
    out = v->bval;
    return true;
}

static void reply_err(const std::string &code, const std::string &msg) {
    std::cout << "{\"ok\":false,\"status\":\"" << json_escape(code)
              << "\",\"error\":\"" << json_escape(msg) << "\"}\n" << std::flush;
}

static void emit_meta_fields(std::ostringstream &oss, const fovea_kv_page_meta_t &m) {
    const char *mstr = (m.mode == FOVEA_KV_PAGE_SHARP) ? "SHARP" :
                       (m.mode == FOVEA_KV_PAGE_BOKEH) ? "BOKEH" : "INACTIVE";
    oss << "\"n_tokens\":" << m.n_tokens
        << ",\"seq_id\":" << m.seq_id
        << ",\"mode\":\"" << mstr << "\""
        << ",\"rope_delta\":" << m.rope_delta
        << ",\"pos_min\":" << m.pos_min
        << ",\"pos_max\":" << m.pos_max
        << ",\"wsig_dim\":" << m.wsig_dim
        << ",\"content_sha256\":\"" << json_escape(m.content_sha256) << "\"";
}

static bool parse_u32_strict(const std::string &s, uint32_t min_v, uint32_t max_v, uint32_t &out) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    if (v < static_cast<unsigned long long>(min_v) || v > static_cast<unsigned long long>(max_v)) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

static bool parse_i32_strict(const std::string &s, int32_t min_v, int32_t max_v, int32_t &out) {
    if (s.empty()) return false;
    size_t pos = 0u;
    if (s[0] == '-') {
        if (s.size() == 1u) return false;
        pos = 1u;
    }
    for (size_t i = pos; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char *end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    if (v < static_cast<long long>(min_v) || v > static_cast<long long>(max_v)) return false;
    out = static_cast<int32_t>(v);
    return true;
}

} /* anonymous namespace */

int main(int argc, char **argv) {
    fovea_kv_config_t cfg{};
    fovea_kv_config_default(&cfg);
    std::string model_path;
    std::string eplh_path, profile_path;

    auto bad_num = [](const std::string &flag, const std::string &val) -> int {
        std::cerr << "Invalid value for " << flag << ": " << val << "\n";
        return 2;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        auto next = [&](std::string &dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        if (a == "--model") { if (!next(model_path)) return 2; }
        else if (a == "--profile") { if (!next(profile_path)) return 2; }
        else if (a == "--eplh") { if (!next(eplh_path)) return 2; }
        else if (a == "--n-ctx") {
            std::string v; if (!next(v)) return 2;
            if (!parse_u32_strict(v, 256u, 1048576u, cfg.n_ctx)) return bad_num(a, v);
        } else if (a == "--band0-cap") {
            std::string v; if (!next(v)) return 2;
            if (!parse_u32_strict(v, 0u, 1048576u, cfg.band0_sink_cap)) return bad_num(a, v);
        } else if (a == "--band1-cap") {
            std::string v; if (!next(v)) return 2;
            if (!parse_u32_strict(v, 0u, 1048576u, cfg.band1_pool_cap)) return bad_num(a, v);
        } else if (a == "--band1-slots") {
            std::string v; if (!next(v)) return 2;
            if (!parse_u32_strict(v, 1u, 30u, cfg.band1_max_slots)) return bad_num(a, v);
        } else if (a == "--band2-cap") {
            std::string v; if (!next(v)) return 2;
            if (!parse_u32_strict(v, 0u, 1048576u, cfg.band2_ring_cap)) return bad_num(a, v);
        } else if (a == "--n-ubatch") {
            std::string v; if (!next(v)) return 2;
            if (!parse_u32_strict(v, 1u, 1048576u, cfg.n_ubatch)) return bad_num(a, v);
        } else if (a == "--ngl") {
            std::string v; if (!next(v)) return 2;
            if (!parse_i32_strict(v, 0, 10000, cfg.ngl)) return bad_num(a, v);
        } else if (a == "--threads") {
            std::string v; if (!next(v)) return 2;
            if (!parse_i32_strict(v, 1, 4096, cfg.threads)) return bad_num(a, v);
        } else if (a == "--gaze-layer") {
            std::string v; if (!next(v)) return 2;
            if (!parse_i32_strict(v, -1, 4096, cfg.gaze_layer)) return bad_num(a, v);
        } else if (a == "--wsig-layer") {
            std::string v; if (!next(v)) return 2;
            if (!parse_i32_strict(v, -1, 4096, cfg.wsig_layer)) return bad_num(a, v);
        } else if (a == "--auto-evict-lru") { cfg.auto_evict_lru = true; }
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (model_path.empty()) {
        std::cerr << "Missing required --model <path>\n";
        return 2;
    }
    if (cfg.n_ubatch > cfg.n_ctx) {
        std::cerr << "Invalid --n-ubatch (" << cfg.n_ubatch << ") > --n-ctx (" << cfg.n_ctx << ")\n";
        return 2;
    }
    cfg.model_path = model_path.c_str();
    cfg.eplh_path = eplh_path.empty() ? nullptr : eplh_path.c_str();

    fovea_kv_t *h = nullptr;
    char err_buf[512] = {0};
    int32_t delta = 0;
    if (!profile_path.empty()) {
        auto rc = fovea_kv_load_profile(profile_path.c_str(), true, &cfg, &delta);
        if (rc != FOVEA_KV_OK) { std::cerr << "profile: " << fovea_kv_status_str(rc) << '\n'; return 1; }
    }
    bool used = false;
    const fovea_kv_status_t open_st = fovea_kv_open(&cfg, &h, err_buf, sizeof(err_buf));
    if (open_st != FOVEA_KV_OK || !h) {
        std::cerr << "fovea_kv_open failed (" << fovea_kv_status_str(open_st) << "): " << err_buf << "\n";
        return 1;
    }

    fovea_kv_model_info_t minfo{};
    (void)fovea_kv_model_info(h, &minfo);
    std::cout << "{\"ok\":true,\"event\":\"ready\",\"abi_version\":" << fovea_kv_abi_version()
              << ",\"n_layer\":" << minfo.n_layer
              << ",\"n_embd\":" << minfo.n_embd
              << ",\"n_head\":" << minfo.n_head
              << ",\"n_head_kv\":" << minfo.n_head_kv
              << ",\"vocab_size\":" << minfo.vocab_size
              << ",\"resolved_gaze_layer\":" << minfo.resolved_gaze_layer
              << ",\"resolved_wsig_layer\":" << minfo.resolved_wsig_layer
              << ",\"model_load_count\":" << minfo.model_load_count
              << ",\"memory_can_shift\":" << (minfo.memory_can_shift ? "true" : "false")
              << ",\"open_nvidia_fds\":" << minfo.open_nvidia_fds << "}\n" << std::flush;

    std::string line;
    bool oversized = false;
    while (read_bounded_line(std::cin, line, oversized)) {
        if (oversized) {
            reply_err("INVALID_ARG", "JSON frame exceeds 1 MiB limit");
            continue;
        }
        if (line.empty()) continue;

        JsonVal req{};
        std::string err;
        if (!parse_json_object(line, req, err)) {
            reply_err("INVALID_ARG", err);
            continue;
        }
        std::string cmd;
        if (!req_str(req, "cmd", cmd, err)) {
            reply_err("INVALID_ARG", err);
            continue;
        }

        if (cmd == "shutdown" || cmd == "quit") {
            std::cout << "{\"ok\":true,\"event\":\"shutdown\"}\n" << std::flush;
            break;
        }
        if (cmd == "model_info") {
            fovea_kv_model_info_t mi{};
            const auto st = fovea_kv_model_info(h, &mi);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true,\"abi_version\":" << fovea_kv_abi_version()
                      << ",\"n_layer\":" << mi.n_layer
                      << ",\"n_embd\":" << mi.n_embd
                      << ",\"n_head\":" << mi.n_head
                      << ",\"n_head_kv\":" << mi.n_head_kv
                      << ",\"vocab_size\":" << mi.vocab_size
                      << ",\"resolved_gaze_layer\":" << mi.resolved_gaze_layer
                      << ",\"resolved_wsig_layer\":" << mi.resolved_wsig_layer
                      << ",\"model_load_count\":" << mi.model_load_count
                      << ",\"memory_can_shift\":" << (mi.memory_can_shift ? "true" : "false")
                      << ",\"open_nvidia_fds\":" << mi.open_nvidia_fds << "}\n" << std::flush;
            continue;
        }
        if (cmd == "load_profile") {
            std::string path;
            bool strict = true;
            if (!req_str(req, "path", path, err) || !opt_bool(req, "strict_hash", strict, err)) {
                reply_err("INVALID_ARG", err); continue;
            }
            if (used) { reply_err("INVALID_ARG", "load the profile before configuring pages or streams"); continue; }
            auto next = cfg;
            auto rc = fovea_kv_load_profile(path.c_str(), strict, &next, &delta);
            fovea_kv_t *replacement = nullptr;
            if (rc == FOVEA_KV_OK) rc = fovea_kv_open(&next, &replacement, err_buf, sizeof(err_buf));
            if (rc != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(rc), "failed to apply profile"); continue; }
            fovea_kv_close(h);
            h = replacement;
            cfg = next;
            std::cout << "{\"ok\":true,\"bokeh_delta\":" << delta << "}\n" << std::flush;
            continue;
        }
        if (cmd == "arch_info") {
            fovea_kv_arch_info_t a{};
            auto rc = fovea_kv_arch_info(h, &a);
            if (rc != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(rc), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true,\"arch_kind\":" << a.arch_kind << ",\"n_layer\":" << a.n_layer
                      << ",\"n_global_attn_layers\":" << a.n_global_attn_layers
                      << ",\"is_hybrid\":" << (a.is_hybrid ? "true" : "false")
                      << ",\"is_nope\":" << (a.is_nope ? "true" : "false")
                      << ",\"rope_bokeh_supported\":" << (a.rope_bokeh_supported ? "true" : "false")
                      << ",\"kv_bytes_per_token\":" << a.kv_bytes_per_token << ",\"global_attn_layers\":[";
            bool comma = false;
            for (uint32_t i = 0; i < a.n_layer; ++i) {
                if (!(a.global_attn_mask[i / 64] & (UINT64_C(1) << (i % 64)))) continue;
                if (comma) std::cout << ",";
                std::cout << i;
                comma = true;
            }
            std::cout << "]}\n" << std::flush;
            continue;
        }
        if (cmd == "swa_info") {
            uint32_t window = 0;
            auto rc = fovea_kv_swa_info(h, &window);
            if (rc != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(rc), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true,\"window\":" << window << "}\n" << std::flush;
            continue;
        }
        if (cmd == "get_logits") {
            std::vector<float> logits(minfo.vocab_size);
            size_t n = 0;
            auto rc = fovea_kv_get_logits(h, logits.data(), logits.size(), &n);
            if (rc != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(rc), fovea_kv_last_error(h)); continue; }
            std::ostringstream out;
            out << "{\"ok\":true,\"logits\":[";
            for (size_t i = 0; i < n; ++i) {
                if (i) out << ",";
                append_f64(out, logits[i], 9);
            }
            std::cout << out.str() << "]}\n" << std::flush;
            continue;
        }
        if (cmd == "pool_get_page_meta") {
            std::string id;
            if (!req_str(req, "page_id", id, err)) { reply_err("INVALID_ARG", err); continue; }
            fovea_kv_page_meta_t meta{};
            auto rc = fovea_kv_pool_get_page_meta(h, id.c_str(), &meta);
            if (rc != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(rc), fovea_kv_last_error(h)); continue; }
            std::ostringstream out;
            out << "{\"ok\":true,";
            emit_meta_fields(out, meta);
            std::cout << out.str() << "}\n" << std::flush;
            continue;
        }
        if (cmd == "set_sinks_text" || cmd == "set_hud" || cmd == "pool_encode_page" ||
            cmd == "pool_load_ckvp" || cmd == "stream_begin" || cmd == "lora_register") used = true;
        if (cmd == "set_sinks_text") {
            std::string text;
            if (!req_str(req, "text", text, err)) { reply_err("INVALID_ARG", err); continue; }
            uint32_t nt = 0u;
            const auto st = fovea_kv_set_sinks_text(h, text.c_str(), &nt);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true,\"n_tokens\":" << nt << "}\n" << std::flush;
            continue;
        }
        if (cmd == "set_hud") {
            std::string text;
            if (!req_str(req, "text", text, err)) { reply_err("INVALID_ARG", err); continue; }
            std::vector<std::string> labels;
            std::vector<fovea_kv_span_t> spans;
            bool ok_sp = true;
            const JsonVal *sv = req.find("spans");
            if (sv) {
                if (!sv->is_array()) { ok_sp = false; err = "spans must be an array"; }
                else {
                    labels.reserve(sv->arr.size());
                    spans.reserve(sv->arr.size());
                    for (const auto &el : sv->arr) {
                        if (!el.is_object()) { ok_sp = false; err = "span must be object"; break; }
                        std::string lbl;
                        int64_t s0 = -1, s1 = -1;
                        bool is_tok = false;
                        if (!req_str(el, "label", lbl, err) ||
                            !opt_int(el, "start", s0, 0, INT32_MAX, err) ||
                            !opt_int(el, "end", s1, 0, INT32_MAX, err) ||
                            !opt_bool(el, "is_token_span", is_tok, err) ||
                            s0 < 0 || s1 <= s0) {
                            ok_sp = false;
                            if (err.empty()) err = "invalid span start/end";
                            break;
                        }
                        labels.push_back(lbl);
                        fovea_kv_span_t sp{};
                        sp.label = nullptr;
                        sp.start = static_cast<uint32_t>(s0);
                        sp.end = static_cast<uint32_t>(s1);
                        sp.is_token_span = is_tok;
                        spans.push_back(sp);
                    }
                    for (size_t i = 0; i < spans.size(); ++i) spans[i].label = labels[i].c_str();
                }
            }
            if (!ok_sp) { reply_err("INVALID_ARG", err); continue; }
            uint32_t nt = 0u;
            const auto st = fovea_kv_set_hud(h, text.c_str(), spans.empty() ? nullptr : spans.data(), spans.size(), &nt);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true,\"n_tokens\":" << nt << "}\n" << std::flush;
            continue;
        }
        if (cmd == "pool_encode_page") {
            std::string page_id, text;
            if (!req_str(req, "page_id", page_id, err) || !req_str(req, "text", text, err)) {
                reply_err("INVALID_ARG", err); continue;
            }
            fovea_kv_page_meta_t meta{};
            const auto st = fovea_kv_pool_encode_page(h, page_id.c_str(), text.c_str(), &meta);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::ostringstream oss;
            oss << "{\"ok\":true,";
            emit_meta_fields(oss, meta);
            oss << "}\n";
            std::cout << oss.str() << std::flush;
            continue;
        }
        if (cmd == "pool_get_wsig") {
            std::string page_id;
            if (!req_str(req, "page_id", page_id, err)) { reply_err("INVALID_ARG", err); continue; }
            size_t dim = 0u;
            auto st = fovea_kv_pool_get_wsig(h, page_id.c_str(), nullptr, 0u, &dim);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::vector<float> vec(dim, 0.0f);
            st = fovea_kv_pool_get_wsig(h, page_id.c_str(), vec.data(), vec.size(), &dim);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::ostringstream oss;
            oss << "{\"ok\":true,\"dim\":" << dim << ",\"wsig\":[";
            for (size_t i = 0; i < dim; ++i) {
                if (i) oss << ",";
                append_f64(oss, static_cast<double>(vec[i]), 7);
            }
            oss << "]}\n";
            std::cout << oss.str() << std::flush;
            continue;
        }
        if (cmd == "pool_set_state") {
            std::string page_id, mode_s;
            int64_t delta = 0;
            if (!req_str(req, "page_id", page_id, err) ||
                !req_str(req, "mode", mode_s, err) ||
                !opt_int(req, "rope_delta", delta, INT32_MIN, INT32_MAX, err)) {
                reply_err("INVALID_ARG", err); continue;
            }
            fovea_kv_page_mode_t mode = FOVEA_KV_PAGE_INACTIVE;
            if (mode_s == "INACTIVE") mode = FOVEA_KV_PAGE_INACTIVE;
            else if (mode_s == "SHARP") mode = FOVEA_KV_PAGE_SHARP;
            else if (mode_s == "BOKEH") mode = FOVEA_KV_PAGE_BOKEH;
            else { reply_err("INVALID_ARG", "mode must be INACTIVE, SHARP, or BOKEH"); continue; }
            const auto st = fovea_kv_pool_set_state(h, page_id.c_str(), mode, static_cast<int32_t>(delta));
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            fovea_kv_page_meta_t meta{};
            (void)fovea_kv_pool_get_page_meta(h, page_id.c_str(), &meta);
            std::ostringstream oss;
            oss << "{\"ok\":true,";
            emit_meta_fields(oss, meta);
            oss << "}\n";
            std::cout << oss.str() << std::flush;
            continue;
        }
        if (cmd == "pool_save_ckvp") {
            std::string page_id, path;
            if (!req_str(req, "page_id", page_id, err) || !req_str(req, "path", path, err)) {
                reply_err("INVALID_ARG", err); continue;
            }
            const auto st = fovea_kv_pool_save_ckvp(h, page_id.c_str(), path.c_str());
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true}\n" << std::flush;
            continue;
        }
        if (cmd == "pool_load_ckvp") {
            std::string page_id, path;
            if (!req_str(req, "page_id", page_id, err) || !req_str(req, "path", path, err)) {
                reply_err("INVALID_ARG", err); continue;
            }
            fovea_kv_page_meta_t meta{};
            const auto st = fovea_kv_pool_load_ckvp(h, page_id.c_str(), path.c_str(), &meta);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::ostringstream oss;
            oss << "{\"ok\":true,";
            emit_meta_fields(oss, meta);
            oss << "}\n";
            std::cout << oss.str() << std::flush;
            continue;
        }
        if (cmd == "pool_evict") {
            std::string page_id;
            if (!req_str(req, "page_id", page_id, err)) { reply_err("INVALID_ARG", err); continue; }
            const auto st = fovea_kv_pool_evict(h, page_id.c_str());
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true}\n" << std::flush;
            continue;
        }
        if (cmd == "pool_clear") {
            const auto st = fovea_kv_pool_clear(h);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true}\n" << std::flush;
            continue;
        }
        if (cmd == "pool_stats") {
            fovea_kv_stats_t s{};
            const auto st = fovea_kv_pool_stats(h, &s);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::ostringstream oss;
            oss << "{\"ok\":true,\"kv_active\":" << s.kv_active
                << ",\"logical_pos\":" << s.logical_pos
                << ",\"band0_tokens\":" << s.band0_tokens
                << ",\"band1_mounted_tokens\":" << s.band1_mounted_tokens
                << ",\"band1_pinned_tokens\":" << s.band1_pinned_tokens
                << ",\"band1_pool_cap\":" << s.band1_pool_cap
                << ",\"hud_tokens\":" << s.hud_tokens
                << ",\"band2_tokens\":" << s.band2_tokens
                << ",\"slots_used\":" << s.slots_used
                << ",\"slots_max\":" << s.slots_max
                << ",\"evictions_total\":" << s.evictions_total
                << ",\"last_mount_us\":"; append_f64(oss, s.last_mount_us, 3);
            oss << "}\n";
            std::cout << oss.str() << std::flush;
            continue;
        }
        if (cmd == "stream_begin") {
            std::string prompt;
            if (!req_str(req, "prompt", prompt, err)) { reply_err("INVALID_ARG", err); continue; }
            uint32_t kva = 0u;
            const auto st = fovea_kv_stream_begin(h, prompt.c_str(), &kva);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true,\"kv_active\":" << kva << "}\n" << std::flush;
            continue;
        }
        if (cmd == "stream_append") {
            std::string text;
            if (!req_str(req, "text", text, err)) { reply_err("INVALID_ARG", err); continue; }
            uint32_t nt = 0u, kva = 0u;
            const auto st = fovea_kv_stream_append(h, text.c_str(), &nt, &kva);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true,\"n_tokens\":" << nt << ",\"kv_active\":" << kva << "}\n" << std::flush;
            continue;
        }
        if (cmd == "stream_generate") {
            fovea_kv_gen_cfg_t gc{};
            fovea_kv_gen_cfg_default(&gc);
            int64_t max_tok = 128, seed = 1337;
            double temp = 0.0, top_p = 1.0;
            bool cap_gaze = true, cap_wsig = true, cap_eplh = true;
            std::string force_text;
            if (!opt_int(req, "max_tokens", max_tok, 1, 8192, err) ||
                !opt_double(req, "temperature", temp, 0.0, 5.0, err) ||
                !opt_double(req, "top_p", top_p, 0.01, 1.0, err) ||
                !opt_int(req, "seed", seed, 0, INT64_MAX, err) ||
                !opt_bool(req, "capture_gaze", cap_gaze, err) ||
                !opt_bool(req, "capture_wsig", cap_wsig, err) ||
                !opt_bool(req, "capture_eplh", cap_eplh, err)) {
                reply_err("INVALID_ARG", err); continue;
            }
            if (const JsonVal *ft = req.find("force_text")) {
                if (!ft->is_string()) { reply_err("INVALID_ARG", "force_text must be string"); continue; }
                force_text = ft->sval;
            }
            std::vector<std::string> stop_strs;
            std::vector<const char *> stop_ptrs;
            if (const JsonVal *ss = req.find("stop_seqs")) {
                if (!ss->is_array()) { reply_err("INVALID_ARG", "stop_seqs must be array"); continue; }
                for (const auto &el : ss->arr) {
                    if (!el.is_string()) { reply_err("INVALID_ARG", "stop_seqs element must be string"); stop_strs.clear(); break; }
                    stop_strs.push_back(el.sval);
                }
                if (stop_strs.size() != ss->arr.size()) continue;
                for (const auto &s : stop_strs) stop_ptrs.push_back(s.c_str());
            }
            gc.max_tokens = static_cast<uint32_t>(max_tok);
            gc.temperature = static_cast<float>(temp);
            gc.top_p = static_cast<float>(top_p);
            gc.seed = static_cast<uint64_t>(seed);
            gc.stop_seqs = stop_ptrs.empty() ? nullptr : stop_ptrs.data();
            gc.n_stop_seqs = stop_ptrs.size();
            gc.capture_gaze = cap_gaze;
            gc.capture_wsig = cap_wsig;
            gc.capture_eplh = cap_eplh;
            gc.force_text = force_text.empty() ? nullptr : force_text.c_str();

            fovea_kv_gen_result_t res{};
            const auto st = fovea_kv_stream_generate(h, &gc, &res);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }

            const char *sr = (res.stop_reason == FOVEA_KV_STOP_SEQ) ? "STOP_SEQ" :
                             (res.stop_reason == FOVEA_KV_STOP_EOG) ? "EOG" :
                             (res.stop_reason == FOVEA_KV_STOP_RING_LIMIT) ? "RING_LIMIT" : "MAX_TOKENS";
            std::ostringstream oss;
            oss << "{\"ok\":true,\"text\":\"" << json_escape(res.text ? res.text : "") << "\""
                << ",\"n_tokens\":" << res.n_tokens
                << ",\"token_ids\":[";
            for (size_t i = 0; i < res.n_tokens; ++i) {
                if (i) oss << ",";
                oss << res.token_ids[i];
            }
            oss << "],\"stop_reason\":\"" << sr << "\""
                << ",\"matched_stop\":";
            if (res.matched_stop) oss << "\"" << json_escape(res.matched_stop) << "\"";
            else oss << "null";
            oss << ",\"kv_active\":" << res.kv_active
                << ",\"logical_pos\":" << res.logical_pos
                << ",\"gaze_mass_sum\":"; append_f64(oss, res.gaze_mass_sum, 8);
            oss << ",\"gaze_max_head_err\":"; append_f64(oss, res.gaze_max_head_err, 8);
            oss << ",\"gaze_pad_mass\":"; append_f64(oss, res.gaze_pad_mass, 8);
            oss << ",\"hud_gaze\":[";
            for (size_t i = 0; i < res.n_hud_gaze; ++i) {
                if (i) oss << ",";
                oss << "{\"label\":\"" << json_escape(res.hud_gaze[i].label ? res.hud_gaze[i].label : "") << "\""
                    << ",\"raw_mass\":"; append_f64(oss, res.hud_gaze[i].raw_mass, 8);
                oss << ",\"norm_mass\":"; append_f64(oss, res.hud_gaze[i].norm_mass, 8);
                oss << ",\"n_tokens\":" << res.hud_gaze[i].n_tokens << "}";
            }
            oss << "],\"page_gaze\":[";
            for (size_t i = 0; i < res.n_page_gaze; ++i) {
                if (i) oss << ",";
                oss << "{\"label\":\"" << json_escape(res.page_gaze[i].label ? res.page_gaze[i].label : "") << "\""
                    << ",\"raw_mass\":"; append_f64(oss, res.page_gaze[i].raw_mass, 8);
                oss << ",\"norm_mass\":"; append_f64(oss, res.page_gaze[i].norm_mass, 8);
                oss << ",\"n_tokens\":" << res.page_gaze[i].n_tokens << "}";
            }
            oss << "],\"query_wsig_dim\":" << res.query_wsig_dim
                << ",\"eplh\":{\"valid\":" << (res.eplh.valid ? "true" : "false")
                << ",\"p_gap\":"; append_f64(oss, res.eplh.p_gap, 6);
            oss << ",\"p_lock\":"; append_f64(oss, res.eplh.p_lock, 6);
            oss << ",\"p_epi\":"; append_f64(oss, res.eplh.p_epi, 6);
            oss << ",\"p_skill\":"; append_f64(oss, res.eplh.p_skill, 6);
            oss << ",\"p_none\":"; append_f64(oss, res.eplh.p_none, 6);
            oss << ",\"full_vocab_entropy\":"; append_f64(oss, res.eplh.full_vocab_entropy, 6);
            oss << "},\"elapsed_ms\":"; append_f64(oss, res.elapsed_ms, 3);
            oss << "}\n";
            fovea_kv_gen_result_free(&res);
            std::cout << oss.str() << std::flush;
            continue;
        }
        if (cmd == "stream_evict_ring") {
            int64_t drop_n = 0;
            if (!opt_int(req, "drop_n_tokens", drop_n, 0, INT32_MAX, err)) { reply_err("INVALID_ARG", err); continue; }
            uint32_t dropped = 0u, kva = 0u;
            const auto st = fovea_kv_stream_evict_ring(h, static_cast<uint32_t>(drop_n), &dropped, &kva);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true,\"dropped\":" << dropped << ",\"kv_active\":" << kva << "}\n" << std::flush;
            continue;
        }
        if (cmd == "stream_reset") {
            const auto st = fovea_kv_stream_reset(h);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true}\n" << std::flush;
            continue;
        }
        if (cmd == "lora_register") {
            int64_t slot_id = -1, min_layer = 24;
            std::string path;
            if (!opt_int(req, "slot_id", slot_id, 0, 1024, err) ||
                !req_str(req, "gguf_path", path, err) ||
                !opt_int(req, "min_layer", min_layer, 0, 256, err) ||
                slot_id < 0) {
                reply_err("INVALID_ARG", err.empty() ? "slot_id required" : err); continue;
            }
            const auto st = fovea_kv_lora_register(h, static_cast<int32_t>(slot_id), path.c_str(), static_cast<uint32_t>(min_layer));
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true}\n" << std::flush;
            continue;
        }
        if (cmd == "lora_set_active") {
            int64_t slot_id = -1;
            double scale = 0.0;
            if (!opt_int(req, "slot_id", slot_id, -1, 1024, err) ||
                !opt_double(req, "scale", scale, 0.0, 10.0, err)) {
                reply_err("INVALID_ARG", err); continue;
            }
            const auto st = fovea_kv_lora_set_active(h, static_cast<int32_t>(slot_id), static_cast<float>(scale));
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::cout << "{\"ok\":true}\n" << std::flush;
            continue;
        }
        if (cmd == "tokenize") {
            std::string text;
            bool add_special = false;
            if (!req_str(req, "text", text, err) || !opt_bool(req, "add_special", add_special, err)) {
                reply_err("INVALID_ARG", err); continue;
            }
            size_t n = 0u;
            auto st = fovea_kv_tokenize(h, text.c_str(), add_special, nullptr, 0u, &n);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::vector<int32_t> ids(n, 0);
            st = fovea_kv_tokenize(h, text.c_str(), add_special, ids.data(), ids.size(), &n);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::ostringstream oss;
            oss << "{\"ok\":true,\"n_tokens\":" << n << ",\"ids\":[";
            for (size_t i = 0; i < n; ++i) { if (i) oss << ","; oss << ids[i]; }
            oss << "]}\n";
            std::cout << oss.str() << std::flush;
            continue;
        }
        if (cmd == "detokenize") {
            const JsonVal *iv = req.find("ids");
            if (!iv || !iv->is_array()) { reply_err("INVALID_ARG", "ids must be array of ints"); continue; }
            std::vector<int32_t> ids;
            ids.reserve(iv->arr.size());
            bool ok_i = true;
            for (const auto &el : iv->arr) {
                if (!el.is_int() || el.ival < 0 || el.ival > INT32_MAX) { ok_i = false; break; }
                ids.push_back(static_cast<int32_t>(el.ival));
            }
            if (!ok_i) { reply_err("INVALID_ARG", "invalid token id"); continue; }
            size_t len = 0u;
            auto st = fovea_kv_detokenize(h, ids.empty() ? nullptr : ids.data(), ids.size(), nullptr, 0u, &len);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            std::string buf(len + 1u, '\0');
            st = fovea_kv_detokenize(h, ids.empty() ? nullptr : ids.data(), ids.size(), buf.data(), buf.size(), &len);
            if (st != FOVEA_KV_OK) { reply_err(fovea_kv_status_str(st), fovea_kv_last_error(h)); continue; }
            buf.resize(len);
            std::cout << "{\"ok\":true,\"text\":\"" << json_escape(buf) << "\"}\n" << std::flush;
            continue;
        }
        reply_err("INVALID_ARG", "unknown cmd: " + cmd);
    }

    fovea_kv_close(h);
    return 0;
}
