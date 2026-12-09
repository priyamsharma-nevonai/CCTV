#pragma once
// Minimal thread-safe logger. Usage: LOGI("camera " << id << " online");

#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>

namespace cctv::log {

enum class Level { Debug = 0, Info = 1, Warn = 2, Error = 3 };

inline Level& threshold() {
    static Level lvl = Level::Info;
    return lvl;
}

inline void setLevel(const std::string& s) {
    if (s == "debug") threshold() = Level::Debug;
    else if (s == "warn") threshold() = Level::Warn;
    else if (s == "error") threshold() = Level::Error;
    else threshold() = Level::Info;
}

inline std::tm localTime(std::time_t t) {
    std::tm out{};
#ifdef _WIN32
    localtime_s(&out, &t);
#else
    localtime_r(&t, &out);
#endif
    return out;
}

inline void write(Level lvl, const std::string& msg) {
    static std::mutex m;
    static const char* names[] = {"DEBUG", "INFO ", "WARN ", "ERROR"};
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    const std::tm tm = localTime(std::chrono::system_clock::to_time_t(now));
    std::lock_guard lk(m);
    auto& os = (lvl >= Level::Warn) ? std::cerr : std::cout;
    os << std::put_time(&tm, "%H:%M:%S") << '.' << std::setw(3) << std::setfill('0') << ms
       << std::setfill(' ') << ' ' << names[int(lvl)] << ' ' << msg << '\n';
    os.flush();  // lines appear at once also when the output goes to a file or another program
}

}  // namespace cctv::log

#define CCTV_LOG(lvl, expr)                                                   \
    do {                                                                      \
        if ((lvl) >= ::cctv::log::threshold()) {                              \
            std::ostringstream cctv_log_os_;                                  \
            cctv_log_os_ << expr;                                             \
            ::cctv::log::write((lvl), cctv_log_os_.str());                    \
        }                                                                     \
    } while (0)

#define LOGD(expr) CCTV_LOG(::cctv::log::Level::Debug, expr)
#define LOGI(expr) CCTV_LOG(::cctv::log::Level::Info, expr)
#define LOGW(expr) CCTV_LOG(::cctv::log::Level::Warn, expr)
#define LOGE(expr) CCTV_LOG(::cctv::log::Level::Error, expr)
