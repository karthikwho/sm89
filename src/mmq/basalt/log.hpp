#pragma once
// Minimal shim for vendored Basalt-Ada MMQ sources (MIT): printf-style
// logging to stderr, matching basalt::log::{error,warn,info} call shapes.
#include <cstdio>

namespace basalt::log {

template<typename... A>
inline void error(const char* area, const char* fmt, A&&... a) {
    std::fprintf(stderr, "[%s] ", area);
    std::fprintf(stderr, fmt, a...);
    std::fprintf(stderr, "\n");
}
template<typename... A>
inline void warn(const char* area, const char* fmt, A&&... a) {
    error(area, fmt, a...);
}
template<typename... A>
inline void info(const char* area, const char* fmt, A&&... a) {
    error(area, fmt, a...);
}

}  // namespace basalt::log
