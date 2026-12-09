#include "events/events.hpp"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <fstream>
#include <iomanip>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "core/geometry.hpp"
#include "core/log.hpp"

namespace fs = std::filesystem;

namespace cctv {
namespace {

std::string jsonEscape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += char(c);
        }
    }
    return o;
}

std::string isoTime(TimeMs ts) {
    const std::tm tm = log::localTime(std::time_t(ts / 1000));
    std::ostringstream os;
    os << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S") << '.' << std::setw(3) << std::setfill('0') << ts % 1000;
    return os.str();
}

std::string dayStamp(TimeMs ts) {
    const std::tm tm = log::localTime(std::time_t(ts / 1000));
    std::ostringstream os;
    os << std::put_time(&tm, "%Y%m%d");
    return os.str();
}

std::string safeName(std::string s) {
    for (char& c : s)
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_') c = '_';
    return s;
}

}  // namespace

std::string toJson(const Event& e) {
    std::ostringstream os;
    os << "{\"event_id\":\"" << jsonEscape(e.id) << "\",\"type\":\"" << jsonEscape(e.type)
       << "\",\"severity\":\"" << toString(e.severity) << "\",\"camera_id\":\"" << jsonEscape(e.camera_id)
       << "\",\"source\":\"" << jsonEscape(e.source) << "\",\"zone\":\"" << jsonEscape(e.zone)
       << "\",\"timestamp\":\"" << isoTime(e.ts) << "\",\"ts_ms\":" << e.ts << ",\"confidence\":"
       << std::fixed << std::setprecision(3) << e.confidence << ",\"track_id\":" << e.track_id
       << ",\"detail\":\"" << jsonEscape(e.detail) << "\",\"bbox\":[" << std::setprecision(1) << e.box.x1 << ','
       << e.box.y1 << ',' << e.box.x2 << ',' << e.box.y2 << "],\"snapshot\":\"" << jsonEscape(e.snapshot_path)
       << "\",\"clip\":\"" << jsonEscape(e.clip_path) << "\",\"status\":\"" << e.status << "\"}";
    return os.str();
}

// ---------------------------------------------------------------------------------------
RulesEngine::RulesEngine(std::map<std::string, RuleConfig> rules) : rules_(std::move(rules)) {}

RuleConfig RulesEngine::ruleFor(const std::string& type) const {
    if (auto it = rules_.find(type); it != rules_.end()) return it->second;
    if (auto it = rules_.find("default"); it != rules_.end()) return it->second;
    RuleConfig r;
    // Info events (counting, entry/exit) are logs, not alerts: no cooldown by default.
    if (type == "vehicle_entry" || type == "vehicle_exit" || type == "person_in" || type == "person_out" ||
        type == "camera_online" || type == "camera_offline")
        r.cooldownS = 0;
    return r;
}

bool RulesEngine::admit(const Event& e) {
    const RuleConfig r = ruleFor(e.type);
    if (e.confidence < r.minConfidence) return false;
    if (r.cooldownS <= 0) return true;
    const std::string key = e.camera_id + '|' + e.type + '|' + (e.track_id >= 0 ? std::to_string(e.track_id) : e.zone);
    auto [it, inserted] = lastFired_.try_emplace(key, e.ts);
    if (!inserted) {
        if (e.ts - it->second < TimeMs(r.cooldownS * 1000)) return false;
        it->second = e.ts;
    }
    // Keep the map bounded: forget keys older than an hour.
    if (e.ts - lastPrune_ > 60000) {
        lastPrune_ = e.ts;
        for (auto i = lastFired_.begin(); i != lastFired_.end();)
            i = (e.ts - i->second > 3600000) ? lastFired_.erase(i) : std::next(i);
    }
    return true;
}

// ---------------------------------------------------------------------------------------
EventDispatcher::EventDispatcher(std::size_t capacity) : queue_(capacity) {}
EventDispatcher::~EventDispatcher() { stop(); }

void EventDispatcher::addSink(std::unique_ptr<EventSink> s) { sinks_.push_back(std::move(s)); }

void EventDispatcher::start() {
    if (!thread_.joinable()) thread_ = std::jthread([this](std::stop_token st) { run(st); });
}

void EventDispatcher::stop() {
    if (thread_.joinable()) {
        thread_.request_stop();
        queue_.close();
        thread_.join();
    }
}

void EventDispatcher::publish(Event e) {
    static std::atomic<std::uint64_t> counter{0};
    if (e.id.empty()) e.id = e.camera_id + "-" + std::to_string(e.ts) + "-" + std::to_string(++counter);
    if (!queue_.push(std::move(e))) LOGW("event queue full: dropped oldest event");
}

void EventDispatcher::run(std::stop_token st) {
    for (;;) {
        auto ev = queue_.pop(std::chrono::milliseconds(200));
        const TimeMs now = nowMs();
        if (ev) {
            for (auto& s : sinks_) {
                try {
                    s->handle(*ev);
                } catch (const std::exception& ex) {
                    LOGE("event sink failed: " << ex.what());
                }
            }
            ev->frame = {};  // release the pooled frame as soon as sinks are done
        }
        for (auto& s : sinks_) s->tick(now);
        if (st.stop_requested() && !ev) break;  // drain the queue before exiting
    }
    for (auto& s : sinks_) s->tick(std::numeric_limits<TimeMs>::max());  // flush pending clips
}

// ---------------------------------------------------------------------------------------
namespace {

class ConsoleSink final : public EventSink {
public:
    void handle(Event& e) override {
        const auto line = "[" + std::string(toString(e.severity)) + "] " + e.type + " camera=" + e.camera_id +
                          (e.zone.empty() ? "" : " zone=" + e.zone) +
                          (e.track_id >= 0 ? " track=" + std::to_string(e.track_id) : "") + " conf=" +
                          std::to_string(e.confidence).substr(0, 4) + (e.detail.empty() ? "" : " " + e.detail);
        if (e.severity == Severity::Info) LOGI("EVENT " << line);
        else LOGW("ALERT " << line);
    }
};

class JsonlSink final : public EventSink {
public:
    explicit JsonlSink(std::string dir) : dir_(std::move(dir)) { fs::create_directories(dir_); }
    void handle(Event& e) override {
        const std::string day = dayStamp(e.ts);
        if (day != day_ || !out_.is_open()) {
            out_.close();
            day_ = day;
            out_.open(fs::path(dir_) / ("events-" + day + ".jsonl"), std::ios::app);
        }
        out_ << toJson(e) << '\n';
        out_.flush();
    }

private:
    std::string dir_, day_;
    std::ofstream out_;
};

class EvidenceSink final : public EventSink {
public:
    EvidenceSink(std::string dir, std::map<std::string, std::shared_ptr<ClipBuffer>> clips, double pre, double post,
                 double fps)
        : dir_(std::move(dir)), clips_(std::move(clips)), preMs_(TimeMs(pre * 1000)), postMs_(TimeMs(post * 1000)),
          fps_(fps > 0 ? fps : 5) {
        fs::create_directories(fs::path(dir_) / "snapshots");
        fs::create_directories(fs::path(dir_) / "clips");
    }

    void handle(Event& e) override {
        const std::string base = safeName(e.camera_id) + "_" + safeName(e.type) + "_" + std::to_string(e.ts);
        if (e.frame) {
            // Draw on a copy: the pooled frame may still be read elsewhere.
            e.frame.image->copyTo(scratch_);
            const cv::Scalar col = e.severity == Severity::Critical ? cv::Scalar(0, 0, 255)
                                   : e.severity == Severity::High   ? cv::Scalar(0, 165, 255)
                                                                    : cv::Scalar(0, 200, 0);
            cv::rectangle(scratch_, e.box.toRect(), col, 3);
            cv::putText(scratch_, e.type + " " + e.detail, {12, 32}, cv::FONT_HERSHEY_SIMPLEX, 0.8, col, 2);
            const fs::path p = fs::path(dir_) / "snapshots" / (base + ".jpg");
            if (cv::imwrite(p.string(), scratch_, {cv::IMWRITE_JPEG_QUALITY, 85})) e.snapshot_path = p.string();
        }
        if (e.severity != Severity::Info && clips_.count(e.camera_id)) {
            const fs::path p = fs::path(dir_) / "clips" / (base + ".avi");
            e.clip_path = p.string();  // written once the post-event window is buffered
            pending_.push_back({e.camera_id, e.ts, p.string()});
        }
    }

    void tick(TimeMs now) override {
        for (auto it = pending_.begin(); it != pending_.end();) {
            if (now < it->ts + postMs_ + 500) { ++it; continue; }
            writeClip(*it);
            it = pending_.erase(it);
        }
    }

private:
    struct Job { std::string camera; TimeMs ts; std::string path; };

    void writeClip(const Job& j) {
        const auto frames = clips_[j.camera]->range(j.ts - preMs_, j.ts + postMs_);
        if (frames.empty()) return;
        cv::VideoWriter w;
        for (const auto& f : frames) {
            decoded_ = cv::imdecode(f.jpeg, cv::IMREAD_COLOR);
            if (decoded_.empty()) continue;
            if (!w.isOpened() && !w.open(j.path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps_, decoded_.size())) {
                LOGW("cannot write clip " << j.path);
                return;
            }
            w.write(decoded_);
        }
        LOGI("clip saved " << j.path << " (" << frames.size() << " frames)");
    }

    std::string dir_;
    std::map<std::string, std::shared_ptr<ClipBuffer>> clips_;
    TimeMs preMs_, postMs_;
    double fps_;
    std::vector<Job> pending_;
    cv::Mat scratch_, decoded_;  // reused
};

}  // namespace

std::unique_ptr<EventSink> makeConsoleSink() { return std::make_unique<ConsoleSink>(); }
std::unique_ptr<EventSink> makeJsonlSink(const std::string& dir) { return std::make_unique<JsonlSink>(dir); }
std::unique_ptr<EventSink> makeEvidenceSink(const std::string& dir,
                                            std::map<std::string, std::shared_ptr<ClipBuffer>> clips, double preS,
                                            double postS, double fps) {
    return std::make_unique<EvidenceSink>(dir, std::move(clips), preS, postS, fps);
}

}  // namespace cctv
