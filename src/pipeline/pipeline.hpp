#pragma once
// Glue: camera registry -> adapters -> stream readers -> shared base models (batched
// across cameras) -> per-camera tracker + analytics -> rules engine -> event sinks.

#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "analytics/analytics.hpp"
#include "config/config.hpp"
#include "core/frame_pool.hpp"
#include "events/events.hpp"
#include "infer/detector.hpp"
#include "ingest/stream_reader.hpp"

namespace cctv {

class Pipeline {
public:
    explicit Pipeline(AppConfig cfg);
    ~Pipeline();

    void start();
    void stop();

    // Composes the preview grid (call from the main/UI thread). Returns false if no tile yet.
    bool renderPreview(cv::Mat& grid);

    // True once every camera is a play-once video that has reached its end and its last
    // frame has been analysed.
    bool finished() const;
    // People counted over all counting lines of all cameras since start().
    struct Counts { std::uint64_t in = 0, out = 0; };
    Counts counts() const;
    // People in view right now (all cameras), from the last analysed frame.
    int peopleNow() const;

private:
    struct Camera;
    void inferenceLoop(std::stop_token st);
    void checkHealth(TimeMs now);
    void logStats(TimeMs now);
    void drawTile(Camera& c, const cv::Mat& frame, const std::vector<Track>& tracks,
                  const std::vector<Detection>* fire, const std::vector<Detection>* weapons);

    AppConfig cfg_;
    Notifier notifier_;
    std::unique_ptr<Detector> detector_, fireModel_, weaponModel_;
    ClassIds ids_;
    std::vector<std::string> detLabels_, fireLabels_, weaponLabels_;
    std::vector<std::unique_ptr<Camera>> cameras_;
    RulesEngine rules_;
    EventDispatcher dispatcher_;
    std::jthread inferThread_;
    int tileW_ = 640, tileH_ = 360;
};

}  // namespace cctv
