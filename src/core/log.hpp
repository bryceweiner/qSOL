#pragma once

#include <chrono>
#include <cstdio>
#include <mutex>
#include <string_view>

namespace qsol::log {

enum class Level : int {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
};

inline Level& min_level() {
    static Level lvl = Level::Info;
    return lvl;
}

inline std::mutex& log_mutex() {
    static std::mutex m;
    return m;
}

inline const char* level_name(Level l) {
    switch (l) {
        case Level::Debug: return "DEBUG";
        case Level::Info:  return "INFO";
        case Level::Warn:  return "WARN";
        case Level::Error: return "ERROR";
    }
    return "INFO";
}

inline void write(Level lvl, std::string_view component, std::string_view msg) {
    if (static_cast<int>(lvl) < static_cast<int>(min_level())) return;
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    std::lock_guard<std::mutex> lk(log_mutex());
    std::fprintf(stderr, "[%lld] [%s] [%.*s] %.*s\n",
                 static_cast<long long>(ms),
                 level_name(lvl),
                 static_cast<int>(component.size()), component.data(),
                 static_cast<int>(msg.size()), msg.data());
    std::fflush(stderr);
}

inline void debug(std::string_view c, std::string_view m) { write(Level::Debug, c, m); }
inline void info(std::string_view c, std::string_view m)  { write(Level::Info, c, m); }
inline void warn(std::string_view c, std::string_view m)  { write(Level::Warn, c, m); }
inline void error(std::string_view c, std::string_view m) { write(Level::Error, c, m); }

} // namespace qsol::log
