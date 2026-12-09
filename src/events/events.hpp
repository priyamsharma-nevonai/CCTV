#pragma once
// Layer 4 – rules engine + event dispatch.
//
// RulesEngine: minimum confidence and cooldown per (camera, type, track/zone), so
// thresholds change in config without touching models.
// EventDispatcher: bounded queue + one worker thread that fans events out to sinks
// (console, JSON-lines log, snapshot + pre/post clip). The bounded queue caps how many
// pooled frames can be pinned by pending events.

#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "config/config.hpp"
#include "core/containers.hpp"
#include "core/types.hpp"
#include "ingest/clip_buffer.hpp"

namespace cctv {

class RulesEngine {
public:
    explicit RulesEngine(std::map<std::string, RuleConfig> rules);
    // True if the event should become an alert; records it for cooldown.
    bool admit(const Event& e);

private:
    RuleConfig ruleFor(const std::string& type) const;
    std::map<std::string, RuleConfig> rules_;
    std::unordered_map<std::string, TimeMs> lastFired_;
    TimeMs lastPrune_ = 0;
};

class EventSink {
public:
    virtual ~EventSink() = default;
    virtual void handle(Event& e) = 0;  // may fill snapshot/clip paths
    virtual void tick(TimeMs) {}        // periodic work (deferred clip writing)
};

class EventDispatcher {
public:
    explicit EventDispatcher(std::size_t capacity = 256);
    ~EventDispatcher();
    void addSink(std::unique_ptr<EventSink> s);  // call before start()
    void start();
    void stop();
    void publish(Event e);
    std::uint64_t dropped() const { return queue_.dropped(); }

private:
    void run(std::stop_token st);
    BoundedQueue<Event> queue_;
    std::vector<std::unique_ptr<EventSink>> sinks_;
    std::jthread thread_;
};

// --- sinks -------------------------------------------------------------------------------

std::unique_ptr<EventSink> makeConsoleSink();
std::unique_ptr<EventSink> makeJsonlSink(const std::string& dir);
// Writes an annotated JPEG snapshot immediately and a pre/post MJPEG clip once the
// post-event window has been buffered.
std::unique_ptr<EventSink> makeEvidenceSink(const std::string& dir,
                                            std::map<std::string, std::shared_ptr<ClipBuffer>> clips,
                                            double preS, double postS, double fps);

std::string toJson(const Event& e);

}  // namespace cctv
