#pragma once
// One thread per camera: pulls the stream once (doc principle 2), keeps decoding so the
// network buffer never builds latency, and publishes a frame only at the camera's
// analysis fps. Reconnects with exponential backoff and exposes health counters.

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>

#include "core/containers.hpp"
#include "core/frame_pool.hpp"
#include "core/types.hpp"
#include "ingest/clip_buffer.hpp"

namespace cctv {

// Where to read from. Asked again before every (re)connect, so adapters whose URLs
// expire (YouTube) hand out a fresh one. An empty url counts as "cannot open".
struct StreamSource {
    std::string url;
    bool pace = false;  // read at the stream's own fps (recorded video, not live)
    bool once = false;  // video file: stop at the end instead of opening it again
};
using StreamSourceFn = std::function<StreamSource()>;

enum class StreamState { Connecting = 0, Online = 1, Offline = 2, Ended = 3 };

struct StreamHealth {
    StreamState state = StreamState::Connecting;
    TimeMs lastFrameMs = 0;
    std::uint64_t framesDecoded = 0;
    std::uint64_t framesPublished = 0;
    std::uint32_t reconnects = 0;
};

class StreamReader {
public:
    StreamReader(std::string cameraId, StreamSourceFn source, double analysisFps, double clipFps,
                 std::shared_ptr<FramePool> pool, LatestSlot<Frame>& out, ClipBuffer* clip);
    ~StreamReader();  // stops and joins

    StreamReader(const StreamReader&) = delete;
    StreamReader& operator=(const StreamReader&) = delete;

    void start();
    void stop();
    StreamHealth health() const;

private:
    void run(std::stop_token st);

    const std::string id_;
    const StreamSourceFn source_;
    const TimeMs publishIntervalMs_, clipIntervalMs_;
    std::shared_ptr<FramePool> pool_;
    LatestSlot<Frame>& out_;
    ClipBuffer* clip_;

    std::atomic<int> state_{int(StreamState::Connecting)};
    std::atomic<TimeMs> lastFrameMs_{0};
    std::atomic<std::uint64_t> decoded_{0}, published_{0};
    std::atomic<std::uint32_t> reconnects_{0};

    std::jthread thread_;
};

}  // namespace cctv
