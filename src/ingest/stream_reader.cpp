#include "ingest/stream_reader.hpp"

#include <algorithm>
#include <cctype>
#include <condition_variable>

#include <opencv2/videoio.hpp>

#include "adapters/camera_adapter.hpp"
#include "core/geometry.hpp"
#include "core/log.hpp"

namespace cctv {
namespace {

// Sleep that returns early when stop is requested.
void interruptibleSleep(std::stop_token st, std::chrono::milliseconds d) {
    std::mutex m;
    std::condition_variable_any cv;
    std::unique_lock lk(m);
    cv.wait_for(lk, st, d, [] { return false; });
}

bool isDeviceIndex(const std::string& s) {
    return !s.empty() && s.size() <= 2 && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}

// Resolved stream URLs (YouTube/HLS) run to hundreds of characters: keep logs readable.
std::string logUrl(const std::string& url) {
    const std::string r = redactUrl(url);
    return r.size() <= 100 ? r : r.substr(0, 100) + "...";
}

}  // namespace

StreamReader::StreamReader(std::string cameraId, StreamSourceFn source, double analysisFps, double clipFps,
                           std::shared_ptr<FramePool> pool, LatestSlot<Frame>& out, ClipBuffer* clip)
    : id_(std::move(cameraId)),
      source_(std::move(source)),
      publishIntervalMs_(TimeMs(1000.0 / std::max(0.1, analysisFps))),
      clipIntervalMs_(clipFps > 0 ? TimeMs(1000.0 / clipFps) : 0),
      pool_(std::move(pool)),
      out_(out),
      clip_(clip) {}

StreamReader::~StreamReader() { stop(); }

void StreamReader::start() {
    if (!thread_.joinable()) thread_ = std::jthread([this](std::stop_token st) { run(st); });
}

void StreamReader::stop() {
    if (thread_.joinable()) {
        thread_.request_stop();
        thread_.join();
    }
}

StreamHealth StreamReader::health() const {
    StreamHealth h;
    h.state = StreamState(state_.load());
    h.lastFrameMs = lastFrameMs_.load();
    h.framesDecoded = decoded_.load();
    h.framesPublished = published_.load();
    h.reconnects = reconnects_.load();
    return h;
}

void StreamReader::run(std::stop_token st) {
    auto backoff = std::chrono::milliseconds(1000);
    const auto maxBackoff = std::chrono::milliseconds(30000);
    std::uint64_t seq = 0;

    while (!st.stop_requested()) {
        state_ = int(StreamState::Connecting);
        cv::VideoCapture cap;
        bool opened = false;
        StreamSource src;
        try {
            src = source_();
            if (src.url.empty()) {
                // the adapter already logged why (e.g. yt-dlp error)
            } else if (isDeviceIndex(src.url)) {
                opened = cap.open(std::stoi(src.url), cv::CAP_ANY);
            } else {
                // Timeouts so a dead camera never blocks the thread forever (OpenCV >= 4.6).
                const std::vector<int> params{cv::CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                                              cv::CAP_PROP_READ_TIMEOUT_MSEC, 8000};
                opened = cap.open(src.url, cv::CAP_FFMPEG, params);
            }
        } catch (const std::exception& e) {
            LOGW("camera " << id_ << ": open threw " << e.what());
        }
        const std::string& url = src.url;

        if (!opened) {
            state_ = int(StreamState::Offline);
            LOGW("camera " << id_ << ": cannot open " << (url.empty() ? "(no url)" : logUrl(url)) << ", retry in "
                           << backoff.count() / 1000.0 << " s");
            interruptibleSleep(st, backoff);
            backoff = std::min(backoff * 2, maxBackoff);
            ++reconnects_;
            continue;
        }

        LOGI("camera " << id_ << ": connected " << logUrl(url) << " ("
                       << cap.get(cv::CAP_PROP_FRAME_WIDTH) << "x" << cap.get(cv::CAP_PROP_FRAME_HEIGHT) << ")");
        state_ = int(StreamState::Online);
        backoff = std::chrono::milliseconds(1000);
        TimeMs lastPublish = 0, lastClip = 0;

        // Pace at the stream's own fps for:
        //  - local files / recorded online videos: they decode faster than real time;
        //  - HLS (.m3u8, e.g. YouTube live): segments of several seconds arrive whole and
        //    decode in a burst, so wall-clock sampling would publish ~1 frame per segment.
        // Pacing spreads frames evenly, so the analysis fps and dwell/persistence timers
        // behave as with a camera. Live cameras (RTSP/MJPEG) are not paced: lowest latency.
        const bool isFile = !isDeviceIndex(url) && url.find("://") == std::string::npos;
        const bool isHls = url.find(".m3u8") != std::string::npos || url.find("/hls_playlist/") != std::string::npos;
        const double streamFps = (isFile || isHls || src.pace) ? cap.get(cv::CAP_PROP_FPS) : 0;
        const auto frameDur = std::chrono::duration<double>(streamFps > 1 && streamFps < 121 ? 1.0 / streamFps : 0);
        auto nextFrame = std::chrono::steady_clock::now();

        while (!st.stop_requested()) {
            if (frameDur.count() > 0) {
                nextFrame += std::chrono::duration_cast<std::chrono::steady_clock::duration>(frameDur);
                const auto t = std::chrono::steady_clock::now();
                // Behind by more than 2 s (network stall, slow decode): resync instead of
                // fast-forwarding through the backlog.
                if (nextFrame < t - std::chrono::seconds(2)) nextFrame = t;
                else std::this_thread::sleep_until(nextFrame);
            }
            // grab() reads+decodes the packet; retrieve() does colour conversion + copy.
            // We grab every frame (keeps latency low) but only retrieve sampled ones.
            if (!cap.grab()) {
                if (!(src.once && isFile)) LOGW("camera " << id_ << ": stream lost, reconnecting");
                break;
            }
            ++decoded_;
            const TimeMs now = nowMs();
            lastFrameMs_ = now;

            const bool publishDue = now - lastPublish >= publishIntervalMs_;
            const bool clipDue = clip_ && clipIntervalMs_ > 0 && now - lastClip >= clipIntervalMs_;
            if (!publishDue && !clipDue) continue;

            std::shared_ptr<cv::Mat> img = pool_->acquire();
            if (!cap.retrieve(*img) || img->empty()) continue;

            if (clipDue) {
                clip_->push(*img, now);
                lastClip = now;
            }
            if (publishDue) {
                out_.put(Frame{std::move(img), now, ++seq});
                ++published_;
                lastPublish = now;
            }
        }
        cap.release();
        if (src.once && isFile && !st.stop_requested()) {
            LOGI("camera " << id_ << ": video finished");
            state_ = int(StreamState::Ended);
            return;
        }
        state_ = int(StreamState::Offline);
        ++reconnects_;
        interruptibleSleep(st, std::chrono::milliseconds(500));
    }
    state_ = int(StreamState::Offline);
}

}  // namespace cctv
