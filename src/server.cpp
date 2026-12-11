// Minimal HTTP/1.1 inference server for SM89 (POSIX sockets + stdlib only).
//
//   GET  /health              -> {"status":"ok"}
//   GET  /v1/models           -> OpenAI model list (id "sm89-qwen4")
//   POST /v1/chat/completions -> OpenAI chat completions (stream + non-stream)
//   POST /v1/messages         -> Anthropic Messages   (stream + non-stream)
//
// One request per connection (Connection: close); thread-per-connection, but
// all model access is serialized behind a mutex (Model is single-sequence).
// Binds 127.0.0.1 only.
//
// v1 limitations (deliberate):
// - Chat template is hand-rolled for the common ChatML subset (leading
//   system/developer merged, then user/assistant/tool turns, <think> opened
//   for generation). Jinja features beyond roles (tools, vision counts,
//   reasoning effort, ...) are ignored; image parts become the vision-pad
//   placeholder token text and are NOT encoded.
// - Sampling is always greedy (Model::generate). A numeric "temperature" is
//   parsed and accepted but ignored in v1 (temperature > 0 still greedy).
// - No auth, no keep-alive, no request pipelining. Chunked request bodies
//   are decoded; streamed responses are close-delimited.

#include "sm89/server.hpp"
#include "sm89/vision.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sm89 {
namespace {

constexpr const char* kModelId = "sm89-qwen4";
constexpr size_t kMaxBodyBytes = 16u * 1024 * 1024;
constexpr size_t kMaxHeaderBytes = 64u * 1024;
constexpr int64_t kDefaultMaxNew = 1024;

// ---------------------------------------------------------------- utilities

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) ++a;
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::string to_lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string random_id(const char* prefix) {
    static std::atomic<uint64_t> counter{0};
    static thread_local std::mt19937_64 rng(
        std::random_device{}() ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() ^
        ((uint64_t) std::hash<std::thread::id>{}(std::this_thread::get_id()) << 32));
    uint64_t a = rng();
    uint64_t b = counter.fetch_add(1);
    char buf[96];
    std::snprintf(buf, sizeof buf, "%s%016llx%08llx", prefix, (unsigned long long) a,
                  (unsigned long long) (b & 0xffffffffull));
    return buf;
}

int64_t now_seconds() {
    return (int64_t) std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// ------------------------------------------------------------------- JSON

struct Json {
    enum class Type { Null, Bool, Num, Str, Arr, Obj };
    Type type = Type::Null;
    bool boolean = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json* find(const char* key) const {
        if (type != Type::Obj) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    bool is_obj() const { return type == Type::Obj; }
    bool is_arr() const { return type == Type::Arr; }
    bool is_str() const { return type == Type::Str; }
    bool is_num() const { return type == Type::Num; }
    bool is_bool() const { return type == Type::Bool; }
};

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char) cp);
    } else if (cp < 0x800) {
        out.push_back((char) (0xC0 | (cp >> 6)));
        out.push_back((char) (0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char) (0xE0 | (cp >> 12)));
        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char) (0xF0 | (cp >> 18)));
        out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char) (0x80 | (cp & 0x3F)));
    }
}

class JsonParser {
  public:
    explicit JsonParser(const std::string& text) : p_(text.data()), end_(text.data() + text.size()) {}

    bool parse(Json& out) {
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return p_ == end_;
    }

  private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    bool parse_value(Json& out, int depth) {
        if (depth > 100) return false;
        skip_ws();
        if (p_ >= end_) return false;
        switch (*p_) {
            case '{': return parse_obj(out, depth);
            case '[': return parse_arr(out, depth);
            case '"': {
                std::string s;
                if (!parse_string(s)) return false;
                out.type = Json::Type::Str;
                out.str = std::move(s);
                return true;
            }
            case 't': return parse_literal("true", Json::Type::Bool, true, out);
            case 'f': return parse_literal("false", Json::Type::Bool, false, out);
            case 'n': return parse_literal("null", Json::Type::Null, false, out);
            default: return parse_number(out);
        }
    }

    bool parse_literal(const char* word, Json::Type type, bool value, Json& out) {
        size_t n = std::strlen(word);
        if ((size_t) (end_ - p_) < n || std::strncmp(p_, word, n) != 0) return false;
        p_ += n;
        out.type = type;
        out.boolean = value;
        return true;
    }

    bool parse_number(Json& out) {
        const char* start = p_;
        if (p_ < end_ && *p_ == '-') ++p_;
        bool any = false;
        while (p_ < end_ && (std::isdigit((unsigned char) *p_) || *p_ == '.' || *p_ == 'e' ||
                             *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
            ++p_;
            any = true;
        }
        if (!any) return false;
        std::string tok(start, p_);
        char* tail = nullptr;
        double v = std::strtod(tok.c_str(), &tail);
        if (tail == tok.c_str() || *tail != '\0') return false;
        out.type = Json::Type::Num;
        out.num = v;
        return true;
    }

    bool parse_hex4(uint32_t& cp) {
        if (end_ - p_ < 4) return false;
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p_++;
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') cp |= (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= (uint32_t) (c - 'A' + 10);
            else return false;
        }
        return true;
    }

    bool parse_string(std::string& out) {
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        while (true) {
            if (p_ >= end_) return false;
            unsigned char c = (unsigned char) *p_++;
            if (c == '"') return true;
            if (c < 0x20) return false;
            if (c != '\\') {
                out.push_back((char) c);
                continue;
            }
            if (p_ >= end_) return false;
            char e = *p_++;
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
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && end_ - p_ >= 2 && p_[0] == '\\' && p_[1] == 'u') {
                        const char* save = p_;
                        p_ += 2;
                        uint32_t lo = 0;
                        if (parse_hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            p_ = save;
                            cp = 0xFFFD;
                        }
                    } else if (cp >= 0xD800 && cp <= 0xDFFF) {
                        cp = 0xFFFD;  // lone surrogate: tolerate as replacement char
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
    }

    bool parse_arr(Json& out, int depth) {
        ++p_;  // '['
        out.type = Json::Type::Arr;
        skip_ws();
        if (p_ < end_ && *p_ == ']') {
            ++p_;
            return true;
        }
        while (true) {
            Json v;
            if (!parse_value(v, depth + 1)) return false;
            out.arr.push_back(std::move(v));
            skip_ws();
            if (p_ >= end_) return false;
            if (*p_ == ']') {
                ++p_;
                return true;
            }
            if (*p_ != ',') return false;
            ++p_;
        }
    }

    bool parse_obj(Json& out, int depth) {
        ++p_;  // '{'
        out.type = Json::Type::Obj;
        skip_ws();
        if (p_ < end_ && *p_ == '}') {
            ++p_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (p_ >= end_ || *p_ != ':') return false;
            ++p_;
            Json v;
            if (!parse_value(v, depth + 1)) return false;
            out.obj.emplace_back(std::move(key), std::move(v));
            skip_ws();
            if (p_ >= end_) return false;
            if (*p_ == '}') {
                ++p_;
                return true;
            }
            if (*p_ != ',') return false;
            ++p_;
        }
    }
};

bool parse_json(const std::string& text, Json& out) { return JsonParser(text).parse(out); }

// ------------------------------------------------------------------ HTTP io

struct ConnReader {
    explicit ConnReader(int fd_) : fd(fd_) {}
    int fd;
    std::string buf;
    size_t pos = 0;

    bool fill() {
        char tmp[8192];
        ssize_t n;
        do {
            n = ::recv(fd, tmp, sizeof tmp, 0);
        } while (n < 0 && errno == EINTR);
        if (n <= 0) return false;
        if (pos > 0) {
            buf.erase(0, pos);
            pos = 0;
        }
        buf.append(tmp, (size_t) n);
        return true;
    }

    // Reads one line without the trailing CRLF/LF. False on EOF/error/overflow.
    bool read_line(std::string& out, size_t limit = 16384) {
        out.clear();
        while (true) {
            size_t nl = buf.find('\n', pos);
            if (nl != std::string::npos) {
                size_t len = nl - pos;
                if (len > 0 && buf[pos + len - 1] == '\r') --len;
                out = buf.substr(pos, len);
                pos = nl + 1;
                return out.size() <= limit;
            }
            if (buf.size() - pos > limit) return false;
            if (!fill()) return false;
        }
    }

    bool read_exact(size_t n, std::string& out) {
        out.clear();
        out.reserve(n);
        while (out.size() < n) {
            size_t avail = buf.size() - pos;
            if (avail == 0) {
                if (!fill()) return false;
                continue;
            }
            size_t take = std::min(avail, n - out.size());
            out.append(buf.data() + pos, take);
            pos += take;
        }
        return true;
    }
};

bool send_all(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t) n;
    }
    return true;
}

const char* reason_phrase(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default: return "Error";
    }
}

std::string error_body(const std::string& message, const std::string& type, int code) {
    return "{\"error\":{\"message\":" + json_escape(message) +
           ",\"type\":" + json_escape(type) + ",\"code\":" + std::to_string(code) + "}}";
}

bool send_json(int fd, int code, const std::string& body) {
    std::string head = "HTTP/1.1 " + std::to_string(code) + " " + reason_phrase(code) +
                       "\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) +
                       "\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n"
                       "Connection: close\r\n\r\n";
    return send_all(fd, head) && send_all(fd, body);
}

bool send_error(int fd, int code, const std::string& message, const std::string& type = "invalid_request_error") {
    return send_json(fd, code, error_body(message, type, code));
}

bool send_sse_headers(int fd) {
    const std::string head =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    return send_all(fd, head);
}

bool send_sse(int fd, const std::string& event, const std::string& data) {
    std::string out;
    if (!event.empty()) out += "event: " + event + "\r\n";
    out += "data: " + data + "\r\n\r\n";
    return send_all(fd, out);
}

struct Request {
    std::string method;
    std::string path;  // query string stripped
    std::map<std::string, std::string> headers;  // lower-cased names
    std::string body;
};

// Returns: 1 ok, 0 client went away / unreadable, -1 malformed, -2 too large.
int read_request(int fd, Request& req) {
    ConnReader r{fd};
    std::string line;
    if (!r.read_line(line)) return 0;

    // Request line: METHOD SP TARGET SP VERSION
    size_t s1 = line.find(' ');
    size_t s2 = (s1 == std::string::npos) ? std::string::npos : line.find(' ', s1 + 1);
    if (s1 == std::string::npos || s2 == std::string::npos) return -1;
    req.method = line.substr(0, s1);
    std::string target = line.substr(s1 + 1, s2 - s1 - 1);
    std::string version = trim(line.substr(s2 + 1));
    if (!starts_with(version, "HTTP/")) return -1;
    size_t q = target.find('?');
    req.path = (q == std::string::npos) ? target : target.substr(0, q);
    if (req.path.empty()) req.path = "/";

    size_t header_bytes = line.size();
    while (true) {
        if (!r.read_line(line)) return 0;
        header_bytes += line.size() + 2;
        if (header_bytes > kMaxHeaderBytes) return -2;
        if (line.empty()) break;
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;  // tolerate junk header lines
        req.headers[to_lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
    }

    auto expect = req.headers.find("expect");
    if (expect != req.headers.end() && to_lower(expect->second).find("100-continue") != std::string::npos) {
        send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    auto te = req.headers.find("transfer-encoding");
    if (te != req.headers.end() && to_lower(te->second).find("chunked") != std::string::npos) {
        while (true) {
            std::string size_line;
            if (!r.read_line(size_line)) return 0;
            size_t semi = size_line.find(';');
            if (semi != std::string::npos) size_line = size_line.substr(0, semi);
            char* tail = nullptr;
            long chunk = std::strtol(trim(size_line).c_str(), &tail, 16);
            if (tail == nullptr || *tail != '\0' || chunk < 0) return -1;
            if (chunk == 0) {
                std::string trailer;
                do {
                    if (!r.read_line(trailer)) return 0;
                } while (!trailer.empty());
                break;
            }
            if (req.body.size() + (size_t) chunk > kMaxBodyBytes) return -2;
            std::string piece;
            if (!r.read_exact((size_t) chunk, piece)) return 0;
            req.body += piece;
            std::string crlf;
            if (!r.read_line(crlf)) return 0;  // consume trailing CRLF of the chunk
        }
        return 1;
    }

    auto cl = req.headers.find("content-length");
    if (cl == req.headers.end()) return 1;  // no body
    char* tail = nullptr;
    long long len = std::strtoll(cl->second.c_str(), &tail, 10);
    if (tail == cl->second.c_str() || len < 0) return -1;
    if ((uint64_t) len > kMaxBodyBytes) return -2;
    if (len > 0 && !r.read_exact((size_t) len, req.body)) return 0;
    return 1;
}

// ------------------------------------------------------------ prompt shaping

struct ChatMsg {
    std::string role;       // system | user | assistant | tool
    std::string content;    // plain text
    std::string reasoning;  // reasoning_content / thinking blocks (assistant history)
    std::vector<std::string> images_b64;  // base64 payloads of image parts, in order
};

// Extracts plain text from an OpenAI/Anthropic `content` value: a string, or
// an array of parts ({type:"text",text}, image parts -> vision placeholder,
// Anthropic tool_result blocks -> their nested content, thinking blocks ->
// `reasoning_out` when given). Returns false on a shape we cannot handle.
bool content_to_text(const Json& content, std::string& out, std::string* reasoning_out = nullptr) {
    out.clear();
    if (content.type == Json::Type::Null) return true;
    if (content.is_str()) {
        out = content.str;
        return true;
    }
    if (!content.is_arr()) return false;
    for (const Json& part : content.arr) {
        if (part.is_str()) {
            out += part.str;
            continue;
        }
        if (!part.is_obj()) continue;
        const Json* type = part.find("type");
        std::string t = (type && type->is_str()) ? type->str : "";
        if (t == "text" || t == "input_text" || t.empty()) {
            if (const Json* text = part.find("text"); text && text->is_str()) out += text->str;
        } else if (t == "image" || t == "image_url" || t == "input_image" ||
                   part.find("image_url") != nullptr || part.find("image") != nullptr) {
            out += "<|vision_start|><|image_pad|><|vision_end|>";
        } else if (t == "tool_result") {
            std::string inner;
            if (const Json* inner_content = part.find("content")) {
                if (!content_to_text(*inner_content, inner, reasoning_out)) return false;
            }
            out += inner;
        } else if (t == "thinking" || t == "reasoning") {
            if (reasoning_out) {
                if (const Json* th = part.find("thinking"); th && th->is_str()) *reasoning_out += th->str;
                if (const Json* th = part.find("text"); th && th->is_str()) *reasoning_out += th->str;
            }
        }
        // anything else: ignored in v1.
    }
    return true;
}

// Compact JSON dump in Python json.dumps style (", " / ": " separators),
// for rendering tool schemas the way Basalt's Jinja `tojson` does.
std::string json_dump(const Json& v) {
    switch (v.type) {
        case Json::Type::Null: return "null";
        case Json::Type::Bool: return v.boolean ? "true" : "false";
        case Json::Type::Num: {
            if (std::isfinite(v.num) && std::floor(v.num) == v.num && std::fabs(v.num) < 1e15)
                return std::to_string((long long) v.num);
            char buf[40];
            std::snprintf(buf, sizeof(buf), "%.17g", v.num);
            return buf;
        }
        case Json::Type::Str: return json_escape(v.str);
        case Json::Type::Arr: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                out += json_dump(v.arr[i]);
            }
            return out + "]";
        }
        case Json::Type::Obj: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ", ";
                out += json_escape(v.obj[i].first) + ": " + json_dump(v.obj[i].second);
            }
            return out + "}";
        }
    }
    return "null";
}

// ---- effort resolution (Basalt serve/frontend.py + Qwen dialect) ----
// Template vocabulary: xhigh | high | low | off (default high).
// Dialect mapping: max->xhigh, medium->high (no native medium), minimal->off.
struct ChatOpts {
    std::string effort = "high";
    bool preserve_thinking = true;
    const Json* tools = nullptr;  // body "tools" array, if present
};

std::string map_effort_word(const std::string& raw) {
    std::string s = to_lower(trim(raw));
    if (s == "off" || s == "minimal" || s == "none") return "off";
    if (s == "max" || s == "xhigh") return "xhigh";
    if (s == "high" || s == "medium") return "high";
    if (s == "low") return "low";
    return "";
}

std::string effort_from_budget(double b) { return b <= 2048.0 ? "low" : "high"; }

const Json* obj_field(const Json* obj, const char* key) {
    return (obj && obj->is_obj()) ? obj->find(key) : nullptr;
}

bool bool_field(const Json* obj, const char* key, bool* present = nullptr) {
    const Json* v = obj_field(obj, key);
    if (present) *present = v && v->is_bool();
    return v && v->is_bool() && v->boolean;
}

std::string str_field(const Json* obj, const char* key) {
    const Json* v = obj_field(obj, key);
    return (v && v->is_str()) ? v->str : std::string();
}

double num_field(const Json* obj, const char* key, bool* present = nullptr) {
    const Json* v = obj_field(obj, key);
    if (present) *present = v && v->is_num();
    return (v && v->is_num()) ? v->num : 0.0;
}

ChatOpts resolve_effort_openai(const Json& body) {
    ChatOpts o;
    const Json* etk = body.find("chat_template_kwargs");
    bool present = false;
    bool off = false;
    if (bool_field(&body, "enable_thinking", &present) == false && present) off = true;
    if (bool_field(etk, "enable_thinking", &present) == false && present) off = true;
    if (str_field(obj_field(&body, "thinking"), "type") == "disabled") off = true;
    if (bool_field(etk, "preserve_thinking", &present)) o.preserve_thinking = true;
    else if (present) o.preserve_thinking = false;
    if (bool_field(&body, "preserve_thinking", &present)) o.preserve_thinking = true;
    else if (present) o.preserve_thinking = false;
    if (off) {
        o.effort = "off";
        return o;
    }
    std::string cand = str_field(etk, "reasoning_effort");
    if (cand.empty()) cand = str_field(&body, "reasoning_effort");
    if (cand.empty()) cand = str_field(obj_field(&body, "reasoning"), "effort");
    std::string mapped = cand.empty() ? std::string() : map_effort_word(cand);
    if (!mapped.empty()) {
        o.effort = mapped;
        return o;
    }
    bool p = false;
    double b = num_field(&body, "reasoning_budget_tokens", &p);
    if (!p) b = num_field(&body, "thinking_budget_tokens", &p);
    if (!p) b = num_field(&body, "reasoning_budget", &p);
    if (p) o.effort = effort_from_budget(b);
    return o;
}

ChatOpts resolve_effort_anthropic(const Json& body) {
    ChatOpts o;
    const Json* thinking = body.find("thinking");
    if (str_field(thinking, "type") == "disabled") {
        o.effort = "off";
        return o;
    }
    bool present = false;
    if (bool_field(&body, "enable_thinking", &present) == false && present) {
        o.effort = "off";
        return o;
    }
    std::string cand = str_field(obj_field(&body, "output_config"), "effort");
    std::string mapped = cand.empty() ? std::string() : map_effort_word(cand);
    if (!mapped.empty()) {
        o.effort = mapped;
        return o;
    }
    double b = num_field(thinking, "budget_tokens", &present);
    if (present) o.effort = effort_from_budget(b);
    return o;
}

// Pack template render_tools macro (tokenizer/chat_template.jinja:55-71).
std::string render_tools_block(const Json& tools) {
    std::string out =
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const Json& tool : tools.arr) {
        const Json* type = obj_field(&tool, "type");
        const Json* fn = obj_field(&tool, "function");
        if (type && type->is_str() && type->str == "function" && fn) {
            out += json_dump(tool);
        } else {
            Json wrap;
            wrap.type = Json::Type::Obj;
            Json t;
            t.type = Json::Type::Str;
            t.str = "function";
            Json f;
            f.type = Json::Type::Obj;
            f.obj = {{"type", t}, {"function", fn ? *fn : tool}};
            out += json_dump(f);
        }
        out += "\n";
    }
    out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
           "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
           "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    return out;
}

// Pack-template-faithful rendering for the text subset (verified against
// the live Basalt server by token counts: france-off 36, coding 58,
// trap 71). Deviations (documented): tool-result ordering sorts text-only
// runs by tool_call_id (we preserve order); assistant history tool_calls
// are not rendered; images render the pad placeholder (no vision yet).
std::string render_chat_prompt(const std::vector<ChatMsg>& msgs, const ChatOpts& opts) {
    std::string out = "<|im_start|>system\nReasoning effort is set to " + opts.effort + ".";
    if (opts.tools && opts.tools->is_arr() && !opts.tools->arr.empty())
        out += "\n\n" + render_tools_block(*opts.tools);
    out += "<|im_end|>\n";
    int64_t last_user = -1;
    for (size_t i = 0; i < msgs.size(); ++i)
        if (msgs[i].role == "user") last_user = (int64_t) i;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const ChatMsg& m = msgs[i];
        std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "system" || role == "user") {
            out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning =
                (!opts.preserve_thinking && (int64_t) i < last_user) ? std::string() : trim(m.reasoning);
            out += "<|im_start|>assistant\n<think>" + reasoning + "</think>" + trim(m.content) +
                   "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
        }
    }
    out += "<|im_start|>assistant\n<think>";
    if (opts.effort == "off") out += "</think>";
    return out;
}

bool parse_messages(const Json& arr, std::vector<ChatMsg>& msgs, std::string& error) {
    for (const Json& m : arr.arr) {
        if (!m.is_obj()) {
            error = "messages entries must be objects";
            return false;
        }
        const Json* role = m.find("role");
        if (!role || !role->is_str()) {
            error = "messages entries need a string role";
            return false;
        }
        std::string r = role->str;
        if (r != "system" && r != "developer" && r != "user" && r != "assistant" && r != "tool") {
            error = "unsupported role: " + r;
            return false;
        }
        const Json* content = m.find("content");
        ChatMsg msg;
        msg.role = r;
        if (content && !content_to_text(*content, msg.content, &msg.reasoning)) {
            error = "unsupported content shape for role " + r;
            return false;
        }
        if (const Json* rc = m.find("reasoning_content"); rc && rc->is_str()) msg.reasoning += rc->str;
        if (const Json* rc = m.find("reasoning"); rc && rc->is_str()) msg.reasoning += rc->str;
        if (content && content->is_arr()) {
            for (const Json& part : content->arr) {
                if (!part.is_obj()) continue;
                if (const Json* iu = part.find("image_url")) {
                    if (const Json* u = iu->find("url"); u && u->is_str()) {
                        std::string url = u->str;
                        const size_t comma = url.find(',');
                        if (comma != std::string::npos) url = url.substr(comma + 1);
                        msg.images_b64.push_back(url);
                    }
                    continue;
                }
                if (const Json* src = part.find("source")) {
                    if (const Json* d = src->find("data"); d && d->is_str()) msg.images_b64.push_back(d->str);
                    continue;
                }
            }
        }
        msgs.push_back(std::move(msg));
    }
    return true;
}

// --------------------------------------------------------------- generation

struct ServerCtx {
    Model& model;
    const Tokenizer& tok;
    std::mutex& gen_mutex;
};

bool is_stop_id(const ServerCtx& ctx, uint32_t id) {
    const ModelConfig& cfg = ctx.model.config();
    return id == cfg.eos_id || id == cfg.pad_id || id == ctx.tok.eos_id() || id == ctx.tok.pad_id();
}

// Removes EOS/PAD ids (generate() may or may not include the stopping id).
std::vector<uint32_t> filter_ids(const ServerCtx& ctx, const std::vector<uint32_t>& ids) {
    std::vector<uint32_t> out;
    out.reserve(ids.size());
    for (uint32_t id : ids) {
        if (!is_stop_id(ctx, id)) out.push_back(id);
    }
    return out;
}

std::string decode_ids(const ServerCtx& ctx, const std::vector<uint32_t>& ids) {
    return ctx.tok.decode(filter_ids(ctx, ids));
}

// One token's display text for streaming; "" for tokens that must not be sent
// (EOS/PAD, or control specials that decode to their literal markup).
std::string decode_one(const ServerCtx& ctx, uint32_t id) {
    if (is_stop_id(ctx, id)) return "";
    std::string piece = ctx.tok.decode({id});
    if (piece == "<|im_end|>" || piece == "<|endoftext|>") return "";
    return piece;
}

struct GenOutcome {
    std::vector<uint32_t> ids;  // raw, as generate() returned them
    std::string finish_reason;  // "stop" | "length"
};

GenOutcome finish_of(const std::vector<uint32_t>& raw_ids, int max_new) {
    GenOutcome o;
    o.ids = raw_ids;
    // generate() stops early only at EOS, so fewer than max_new means stop.
    o.finish_reason = ((int64_t) raw_ids.size() < (int64_t) max_new) ? "stop" : "length";
    return o;
}

// Validates/clamps max_new against the configured context. Returns the
// effective max_new, or -1 after sending a 400.
int64_t clamp_max_new(ServerCtx& ctx, int fd, const std::vector<uint32_t>& prompt_ids, int64_t want) {
    const int64_t ctx_len = ctx.model.config().context_length;
    if (ctx_len > 0) {
        if ((int64_t) prompt_ids.size() >= ctx_len) {
            send_error(fd, 400, "prompt exceeds the model context length");
            return -1;
        }
        int64_t room = ctx_len - (int64_t) prompt_ids.size();
        if (want > room) want = room;
    }
    if (want < 0) want = 0;
    return want;
}

int64_t requested_max_new(const Json& body, int64_t dflt) {
    if (const Json* v = body.find("max_tokens"); v && v->is_num()) return (int64_t) v->num;
    if (const Json* v = body.find("max_completion_tokens"); v && v->is_num()) return (int64_t) v->num;
    return dflt;
}

bool requested_stream(const Json& body) {
    const Json* v = body.find("stream");
    return v && v->is_bool() && v->boolean;
}

// ------------------------------------------------------------------- routes

void handle_models(ServerCtx& ctx, int fd) {
    const int64_t ctx_len = ctx.model.config().context_length;
    std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + std::string(kModelId) +
                       "\",\"object\":\"model\",\"created\":" + std::to_string(now_seconds()) +
                       ",\"owned_by\":\"sm89\"";
    if (ctx_len > 0) body += ",\"context_length\":" + std::to_string(ctx_len);
    body += "}]}";
    send_json(fd, 200, body);
}

// ---- think-block splitting (Basalt Qwen dialect reasoning_close
// "\n</think>\n\n": reasoning precedes the closer, content follows it) ----
struct SplitText {
    std::string reasoning;
    std::string content;
};

std::string strip_trailing_newlines(std::string s) {
    while (!s.empty() && s.back() == '\n') s.pop_back();
    return s;
}
std::string strip_leading_newlines(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && s[i] == '\n') ++i;
    return s.substr(i);
}

SplitText split_think_text(const std::string& raw, bool effort_off) {
    size_t pos = raw.find("</think>");
    if (pos == std::string::npos) {
        if (effort_off) return {"", raw};
        return {strip_trailing_newlines(raw), ""};
    }
    std::string reasoning = raw.substr(0, pos);
    if (reasoning.rfind("<think>", 0) == 0) reasoning = reasoning.substr(7);
    reasoning = strip_trailing_newlines(reasoning);
    return {reasoning, strip_leading_newlines(raw.substr(pos + 8))};
}

// Streaming splitter: feeds decoded pieces, emits (text, is_reasoning).
// Holds back a suffix that could be a prefix of the closer so a tag split
// across tokens is never emitted half-way.
class ThinkSplitter {
  public:
    explicit ThinkSplitter(bool in_think) : in_think_(in_think) {}
    bool in_think() const { return in_think_; }

    template <typename Emit>
    void feed(const std::string& piece, Emit&& emit) {
        buf_ += piece;
        drain(emit, false);
    }
    template <typename Emit>
    void flush(Emit&& emit) {
        drain(emit, true);
    }

  private:
    template <typename Emit>
    void drain(Emit& emit, bool final) {
        for (;;) {
            if (!in_think_) {
                if (!content_started_) {
                    size_t i = 0;
                    while (i < buf_.size() && buf_[i] == '\n') ++i;
                    buf_.erase(0, i);
                    if (buf_.empty()) return;
                    content_started_ = true;
                }
                if (buf_.empty()) return;
                emit(buf_, false);
                buf_.clear();
                return;
            }
            const std::string closer = "\n</think>";
            size_t pos = buf_.find(closer);
            size_t tag_len = closer.size();
            if (pos == std::string::npos) {
                pos = buf_.find("</think>");
                tag_len = 8;
            }
            if (pos != std::string::npos) {
                std::string reasoning = strip_trailing_newlines(buf_.substr(0, pos));
                if (!reasoning.empty()) emit(reasoning, true);
                buf_.erase(0, pos + tag_len);
                in_think_ = false;
                continue;
            }
            if (final) {
                emit(buf_, true);
                buf_.clear();
                return;
            }
            // Hold back the longest suffix that is a prefix of the closer.
            size_t hold = 0;
            for (size_t k = 1; k <= 8 && k <= buf_.size(); ++k) {
                if (buf_.compare(buf_.size() - k, k, closer, 0, k) == 0) hold = k;
            }
            if (hold >= buf_.size()) return;
            emit(buf_.substr(0, buf_.size() - hold), true);
            buf_.erase(0, buf_.size() - hold);
            return;
        }
    }
    bool in_think_;
    bool content_started_ = false;
    std::string buf_;
};

void openai_nonstream(int fd, const ServerCtx& ctx, const std::string& id, int64_t created,
                      const GenOutcome& outcome, size_t prompt_tokens, const SplitText& split) {
    size_t completion_tokens = filter_ids(ctx, outcome.ids).size();
    std::string msg = "{\"role\":\"assistant\",\"content\":" + json_escape(split.content);
    if (!split.reasoning.empty()) msg += ",\"reasoning_content\":" + json_escape(split.reasoning);
    msg += "}";
    std::string body = "{\"id\":" + json_escape(id) +
                       ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                       ",\"model\":\"" + kModelId + "\",\"choices\":[{\"index\":0,\"message\":" + msg +
                       ",\"finish_reason\":" + json_escape(outcome.finish_reason) +
                       "}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
                       ",\"completion_tokens\":" + std::to_string(completion_tokens) +
                       ",\"total_tokens\":" + std::to_string(prompt_tokens + completion_tokens) + "}}";
    send_json(fd, 200, body);
}

void anthropic_nonstream(int fd, const ServerCtx& ctx, const std::string& id, const GenOutcome& outcome,
                         size_t prompt_tokens, const SplitText& split) {
    size_t completion_tokens = filter_ids(ctx, outcome.ids).size();
    std::string stop = outcome.finish_reason == "stop" ? "end_turn" : "max_tokens";
    std::string blocks;
    if (!split.reasoning.empty())
        blocks += "{\"type\":\"thinking\",\"thinking\":" + json_escape(split.reasoning) + "},";
    blocks += "{\"type\":\"text\",\"text\":" + json_escape(split.content) + "}";
    std::string body = "{\"id\":" + json_escape(id) +
                       ",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + kModelId +
                       "\",\"content\":[" + blocks +
                       "],\"stop_reason\":" + json_escape(stop) +
                       ",\"stop_sequence\":null,\"usage\":{\"input_tokens\":" + std::to_string(prompt_tokens) +
                       ",\"output_tokens\":" + std::to_string(completion_tokens) + "}}";
    send_json(fd, 200, body);
}

// Runs generation under the model mutex. When `on_piece` is set it is called
// with each token's decoded piece as produced (streaming); returning false
// from a send just stops further sends, generation runs to its end.
GenOutcome run_generation(ServerCtx& ctx, const std::vector<uint32_t>& prompt_ids, int max_new,
                          const std::function<void(const std::string&)>& on_piece,
                          const VisionTokens* vision = nullptr) {
    std::vector<uint32_t> ids;
    {
        std::lock_guard<std::mutex> lock(ctx.gen_mutex);
        if (on_piece) {
            ids = ctx.model.generate(prompt_ids, max_new, [&ctx, &on_piece](uint32_t id) {
                std::string piece = decode_one(ctx, id);
                if (!piece.empty()) on_piece(piece);
            }, vision);
        } else {
            ids = ctx.model.generate(prompt_ids, max_new, {}, vision);
        }
    }
    return finish_of(ids, max_new);
}

// ---- vision prep: decode+encode images, expand pad placeholders ----
std::vector<uint8_t> b64_decode(const std::string& s) {
    static const std::array<int8_t, 256> kTab = [] {
        std::array<int8_t, 256> t;
        t.fill(-1);
        for (int i = 0; i < 26; ++i) t['A' + i] = (int8_t) i;
        for (int i = 0; i < 26; ++i) t['a' + i] = (int8_t) (26 + i);
        for (int i = 0; i < 10; ++i) t['0' + i] = (int8_t) (52 + i);
        t[(unsigned char) '+'] = 62;
        t[(unsigned char) '/'] = 63;
        return t;
    }();
    std::vector<uint8_t> vals;
    vals.reserve(s.size() * 3 / 4 + 3);
    uint32_t acc = 0;
    int nbits = 0;
    for (unsigned char c : s) {
        if (c == '=') break;
        const int8_t v = kTab[c];
        if (v < 0) continue;  // skip whitespace/junk
        acc = (acc << 6) | (uint32_t) v;
        nbits += 6;
        if (nbits >= 8) {
            nbits -= 8;
            vals.push_back((uint8_t) (acc >> nbits));
            if (nbits > 0) acc &= (uint32_t) ((1u << nbits) - 1);
            else acc = 0;
        }
    }
    return vals;
}

vision::VisionEncoder* vision_encoder(std::string& err) {
    static vision::VisionEncoder enc;
    static bool tried = false;
    static bool ok = false;
    if (!tried) {
        tried = true;
        const char* env = std::getenv("SM89_MMPROJ");
        std::string path = env ? env
                               : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") +
                                     "/models/Qwen4-35B-A3B/UD-Q4_K_S/mmproj-F16.gguf";
        ok = enc.load(path, err);
        if (!ok) std::fprintf(stderr, "sm89 serve: vision encoder load failed: %s\n", err.c_str());
    }
    return ok ? &enc : nullptr;
}

struct PreparedVision {
    std::vector<float> rows;
    std::vector<VisionRun> runs;
};

// Encodes every image part (in message order) and expands the single
// image_pad placeholder following each <|vision_start|> into nx*ny pads.
bool prepare_vision(const ServerCtx& ctx, const std::vector<ChatMsg>& msgs,
                    std::vector<uint32_t>& prompt_ids, PreparedVision& pv, std::string& err) {
    std::vector<std::string> images;
    for (const ChatMsg& m : msgs)
        for (const std::string& b64 : m.images_b64) images.push_back(b64);
    if (images.empty()) return true;
    vision::VisionEncoder* enc = vision_encoder(err);
    if (!enc) return false;
    for (const std::string& b64 : images) {
        const std::vector<uint8_t> bytes = b64_decode(b64);
        if (std::getenv("SM89_VISION_DEBUG")) {
            std::fprintf(stderr, "vision b64 len=%zu decoded=%zu first8:", b64.size(), bytes.size());
            for (size_t i = 0; i < bytes.size() && i < 8; ++i) std::fprintf(stderr, " %02x", bytes[i]);
            std::fprintf(stderr, "\n");
        }
        vision::Image img;
        if (!vision::decode_png(bytes.data(), bytes.size(), img, err)) return false;
        std::vector<float> rows;
        int nx = 0, ny = 0;
        if (!enc->encode(img, rows, nx, ny, err)) return false;
        VisionRun run;
        run.offset = (int64_t) (pv.rows.size() / 2048);
        run.nx = nx;
        run.ny = ny;
        pv.runs.push_back(run);
        pv.rows.insert(pv.rows.end(), rows.begin(), rows.end());
    }
    const std::vector<uint32_t> pad_ids = ctx.tok.encode("<|image_pad|>");
    const std::vector<uint32_t> vs_ids = ctx.tok.encode("<|vision_start|>");
    if (pad_ids.size() != 1 || vs_ids.size() != 1) {
        err = "vision special tokens not found in tokenizer";
        return false;
    }
    const uint32_t pad = pad_ids[0], vs = vs_ids[0];
    std::vector<uint32_t> expanded;
    expanded.reserve(prompt_ids.size());
    size_t run_idx = 0;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        const uint32_t id = prompt_ids[i];
        if (id == pad && i > 0 && prompt_ids[i - 1] == vs && run_idx < pv.runs.size()) {
            const VisionRun& run = pv.runs[run_idx++];
            for (int64_t k = 0; k < run.nx * run.ny; ++k) expanded.push_back(pad);
        } else {
            expanded.push_back(id);
        }
    }
    prompt_ids = std::move(expanded);
    return true;
}

void handle_chat_completions(ServerCtx& ctx, int fd, const std::string& body_text, bool& headers_sent) {
    Json body;
    if (!parse_json(body_text, body) || !body.is_obj()) {
        send_error(fd, 400, "malformed JSON body");
        return;
    }
    const Json* messages = body.find("messages");
    if (!messages || !messages->is_arr() || messages->arr.empty()) {
        send_error(fd, 400, "messages must be a non-empty array");
        return;
    }
    std::vector<ChatMsg> msgs;
    std::string error;
    if (!parse_messages(*messages, msgs, error)) {
        send_error(fd, 400, error);
        return;
    }
    // v1: greedy only. temperature is accepted (any numeric value) and ignored.
    const bool stream = requested_stream(body);
    int64_t want = requested_max_new(body, kDefaultMaxNew);
    if (want < 0) {
        send_error(fd, 400, "max_tokens must not be negative");
        return;
    }
    ChatOpts opts = resolve_effort_openai(body);
    opts.tools = body.find("tools");
    const std::string prompt_text = render_chat_prompt(msgs, opts);
    std::vector<uint32_t> prompt_ids = ctx.tok.encode(prompt_text);
    PreparedVision pv;
    {
        std::string verr;
        if (!prepare_vision(ctx, msgs, prompt_ids, pv, verr)) {
            send_error(fd, 500, verr);
            return;
        }
    }
    VisionTokens vision;
    const VisionTokens* vision_ptr = nullptr;
    if (!pv.runs.empty()) {
        vision.rows = pv.rows.data();
        vision.runs = pv.runs;
        vision_ptr = &vision;
    }
    const int64_t max_new64 = clamp_max_new(ctx, fd, prompt_ids, want);
    if (max_new64 < 0) return;
    const int max_new = (int) std::min<int64_t>(max_new64, 1 << 30);

    const std::string id = random_id("chatcmpl-");
    const int64_t created = now_seconds();
    const size_t prompt_tokens = prompt_ids.size();

    auto chunk = [&id, created](const std::string& delta_json, const char* finish) {
        return "{\"id\":" + json_escape(id) +
               ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
               ",\"model\":\"" + kModelId +
               "\",\"choices\":[{\"index\":0,\"delta\":" + delta_json + ",\"finish_reason\":" +
               (finish ? json_escape(finish) : std::string("null")) + "}]}";
    };

    if (!stream) {
        GenOutcome outcome;
        {
            std::lock_guard<std::mutex> lock(ctx.gen_mutex);
            outcome = finish_of(ctx.model.generate(prompt_ids, max_new, {}, vision_ptr), max_new);
        }
        headers_sent = true;
        openai_nonstream(fd, ctx, id, created, outcome, prompt_tokens,
                         split_think_text(decode_ids(ctx, outcome.ids), opts.effort == "off"));
        return;
    }

    if (!send_sse_headers(fd)) return;
    headers_sent = true;
    bool alive = send_sse(fd, "", chunk("{\"role\":\"assistant\",\"content\":\"\"}", nullptr));
    ThinkSplitter splitter(opts.effort != "off");
    auto emit_piece = [&fd, &alive, &chunk](const std::string& piece, bool is_reasoning) {
        if (!alive || piece.empty()) return;
        std::string delta = is_reasoning ? "{\"reasoning_content\":" + json_escape(piece) + "}"
                                         : "{\"content\":" + json_escape(piece) + "}";
        alive = send_sse(fd, "", chunk(delta, nullptr));
    };
    GenOutcome outcome = run_generation(ctx, prompt_ids, max_new, [&splitter, &emit_piece](const std::string& piece) {
        splitter.feed(piece, emit_piece);
    }, vision_ptr);
    splitter.flush(emit_piece);
    if (alive) {
        size_t completion_tokens = filter_ids(ctx, outcome.ids).size();
        std::string last =
            "{\"id\":" + json_escape(id) +
            ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
            ",\"model\":\"" + kModelId +
            "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" + json_escape(outcome.finish_reason) +
            "}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
            ",\"completion_tokens\":" + std::to_string(completion_tokens) +
            ",\"total_tokens\":" + std::to_string(prompt_tokens + completion_tokens) + "}}";
        alive = send_sse(fd, "", last);
    }
    if (alive) send_sse(fd, "", "[DONE]");
}

void handle_messages(ServerCtx& ctx, int fd, const std::string& body_text, bool& headers_sent) {
    Json body;
    if (!parse_json(body_text, body) || !body.is_obj()) {
        send_error(fd, 400, "malformed JSON body");
        return;
    }
    const Json* messages = body.find("messages");
    if (!messages || !messages->is_arr() || messages->arr.empty()) {
        send_error(fd, 400, "messages must be a non-empty array");
        return;
    }
    std::vector<ChatMsg> msgs;
    // Anthropic carries the system prompt outside messages.
    if (const Json* system = body.find("system")) {
        std::string text;
        if (!content_to_text(*system, text)) {
            send_error(fd, 400, "unsupported system content shape");
            return;
        }
        if (!trim(text).empty()) msgs.push_back(ChatMsg{"system", text, "", {}});
    }
    std::string error;
    std::vector<ChatMsg> rest;
    if (!parse_messages(*messages, rest, error)) {
        send_error(fd, 400, error);
        return;
    }
    for (auto& m : rest) {
        if (m.role == "system" || m.role == "developer") {
            send_error(fd, 400, "use the top-level system field, not a system message");
            return;
        }
        msgs.push_back(std::move(m));
    }
    const bool stream = requested_stream(body);
    int64_t want = requested_max_new(body, kDefaultMaxNew);
    if (want < 0) {
        send_error(fd, 400, "max_tokens must not be negative");
        return;
    }
    ChatOpts opts = resolve_effort_anthropic(body);
    std::vector<uint32_t> prompt_ids = ctx.tok.encode(render_chat_prompt(msgs, opts));
    PreparedVision pv;
    {
        std::string verr;
        if (!prepare_vision(ctx, msgs, prompt_ids, pv, verr)) {
            send_error(fd, 500, verr);
            return;
        }
    }
    VisionTokens vision;
    const VisionTokens* vision_ptr = nullptr;
    if (!pv.runs.empty()) {
        vision.rows = pv.rows.data();
        vision.runs = pv.runs;
        vision_ptr = &vision;
    }
    const int64_t max_new64 = clamp_max_new(ctx, fd, prompt_ids, want);
    if (max_new64 < 0) return;
    const int max_new = (int) std::min<int64_t>(max_new64, 1 << 30);

    const std::string id = random_id("msg_");
    const size_t prompt_tokens = prompt_ids.size();

    auto message_start = [&id, prompt_tokens]() {
        return "{\"type\":\"message_start\",\"message\":{\"id\":" + json_escape(id) +
               ",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + kModelId +
               "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
               "\"usage\":{\"input_tokens\":" +
               std::to_string(prompt_tokens) + ",\"output_tokens\":0}}}";
    };

    if (!stream) {
        GenOutcome outcome;
        {
            std::lock_guard<std::mutex> lock(ctx.gen_mutex);
            outcome = finish_of(ctx.model.generate(prompt_ids, max_new, {}, vision_ptr), max_new);
        }
        headers_sent = true;
        anthropic_nonstream(fd, ctx, id, outcome, prompt_tokens,
                            split_think_text(decode_ids(ctx, outcome.ids), opts.effort == "off"));
        return;
    }

    if (!send_sse_headers(fd)) return;
    headers_sent = true;
    bool alive = send_sse(fd, "message_start", message_start());
    alive = alive && send_sse(fd, "ping", "{\"type\":\"ping\"}");
    const bool thinking = opts.effort != "off";
    int block_idx = 0;
    bool text_block_open = !thinking;
    if (thinking) {
        alive = alive && send_sse(fd, "content_block_start",
                                  "{\"type\":\"content_block_start\",\"index\":0,"
                                  "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}");
    } else {
        alive = alive && send_sse(fd, "content_block_start",
                                  "{\"type\":\"content_block_start\",\"index\":0,"
                                  "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
    }
    ThinkSplitter splitter(thinking);
    auto emit_piece = [&fd, &alive, &block_idx, &text_block_open](const std::string& piece, bool is_reasoning) {
        if (!alive || piece.empty()) return;
        if (!is_reasoning && !text_block_open) {
            alive = send_sse(fd, "content_block_stop",
                             "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(block_idx) + "}");
            if (!alive) return;
            ++block_idx;
            text_block_open = true;
            alive = send_sse(fd, "content_block_start",
                             "{\"type\":\"content_block_start\",\"index\":" + std::to_string(block_idx) +
                                 ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
            if (!alive) return;
        }
        if (is_reasoning) {
            alive = send_sse(fd, "content_block_delta",
                             "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(block_idx) +
                                 ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":" +
                                 json_escape(piece) + "}}");
        } else {
            alive = send_sse(fd, "content_block_delta",
                             "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(block_idx) +
                                 ",\"delta\":{\"type\":\"text_delta\",\"text\":" + json_escape(piece) + "}}");
        }
    };
    GenOutcome outcome = run_generation(ctx, prompt_ids, max_new, [&splitter, &emit_piece](const std::string& piece) {
        splitter.feed(piece, emit_piece);
    }, vision_ptr);
    splitter.flush(emit_piece);
    if (alive) {
        alive = send_sse(fd, "content_block_stop",
                         "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(block_idx) + "}");
    }
    if (alive) {
        const std::string stop = outcome.finish_reason == "stop" ? "end_turn" : "max_tokens";
        size_t completion_tokens = filter_ids(ctx, outcome.ids).size();
        std::string delta = "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":" + json_escape(stop) +
                            ",\"stop_sequence\":null},\"usage\":{\"input_tokens\":" +
                            std::to_string(prompt_tokens) + ",\"output_tokens\":" +
                            std::to_string(completion_tokens) + "}}";
        alive = send_sse(fd, "message_delta", delta);
    }
    if (alive) send_sse(fd, "message_stop", "{\"type\":\"message_stop\"}");
}

std::string normalize_path(std::string path) {
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    return path;
}

void handle_connection(ServerCtx& ctx, int fd) {
    bool headers_sent = false;
    try {
        Request req;
        int rc = read_request(fd, req);
        if (rc == 0) return;  // client went away
        if (rc == -2) {
            send_error(fd, 413, "request body too large", "invalid_request_error");
            return;
        }
        if (rc < 0) {
            send_error(fd, 400, "malformed HTTP request");
            return;
        }
        const std::string path = normalize_path(req.path);

        if (req.method == "OPTIONS") {
            send_all(fd,
                     "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                     "Access-Control-Allow-Headers: Content-Type, Authorization, Anthropic-Version, X-Api-Key\r\n"
                     "Content-Length: 0\r\nConnection: close\r\n\r\n");
            return;
        }

        if (path == "/health") {
            if (req.method != "GET") {
                send_error(fd, 405, "method not allowed", "invalid_request_error");
                return;
            }
            headers_sent = true;
            send_json(fd, 200, "{\"status\":\"ok\"}");
        } else if (path == "/v1/models") {
            if (req.method != "GET") {
                send_error(fd, 405, "method not allowed", "invalid_request_error");
                return;
            }
            headers_sent = true;
            handle_models(ctx, fd);
        } else if (path == "/v1/chat/completions") {
            if (req.method != "POST") {
                send_error(fd, 405, "method not allowed", "invalid_request_error");
                return;
            }
            handle_chat_completions(ctx, fd, req.body, headers_sent);
        } else if (path == "/v1/messages") {
            if (req.method != "POST") {
                send_error(fd, 405, "method not allowed", "invalid_request_error");
                return;
            }
            handle_messages(ctx, fd, req.body, headers_sent);
        } else {
            send_error(fd, 404, "not found: " + req.method + " " + path, "not_found_error");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sm89 server: request failed: %s\n", e.what());
        if (!headers_sent) send_error(fd, 500, "internal server error", "server_error");
    } catch (...) {
        if (!headers_sent) send_error(fd, 500, "internal server error", "server_error");
    }
}

}  // namespace

int run_server(Model& model, const Tokenizer& tok, int port) {
    ::signal(SIGPIPE, SIG_IGN);

    int listener = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) {
        std::fprintf(stderr, "sm89 server: socket: %s\n", std::strerror(errno));
        return 1;
    }
    int reuse = 1;
    ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof reuse);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t) port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // 127.0.0.1 only (v1)
    if (::bind(listener, (sockaddr*) &addr, sizeof addr) < 0) {
        std::fprintf(stderr, "sm89 server: bind 127.0.0.1:%d: %s\n", port, std::strerror(errno));
        ::close(listener);
        return 1;
    }
    if (::listen(listener, 16) < 0) {
        std::fprintf(stderr, "sm89 server: listen: %s\n", std::strerror(errno));
        ::close(listener);
        return 1;
    }
    std::fprintf(stderr, "sm89 server: listening on http://127.0.0.1:%d/v1 (model %s)\n", port, kModelId);
    std::fflush(stderr);

    std::mutex gen_mutex;
    ServerCtx ctx{model, tok, gen_mutex};

    while (true) {
        int fd = ::accept(listener, nullptr, nullptr);
        if (fd < 0) {
            if (errno == EINTR) continue;
            std::fprintf(stderr, "sm89 server: accept: %s\n", std::strerror(errno));
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        timeval tv{};
        tv.tv_sec = 120;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        tv.tv_sec = 600;
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);

        std::thread([fd, &ctx]() mutable {
            handle_connection(ctx, fd);
            ::shutdown(fd, SHUT_RDWR);
            ::close(fd);
        }).detach();
    }
}

}  // namespace sm89
