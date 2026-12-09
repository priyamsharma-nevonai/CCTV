#pragma once
// Rolling pre/post-event buffer (architecture doc, Layer 2: "keep the last 30 s").
//
// Raw 720p BGR frames are 2.7 MB each, so 30 s x 15 fps would be ~1.2 GB per camera.
// Instead we keep JPEG-compressed, downscaled frames at a low fps (default 5 fps,
// 960 px wide, ~60-90 KB each => ~10-15 MB per camera), capped by both time and bytes.
// JPEG byte vectors are recycled to avoid allocator churn.

#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>

#include "core/types.hpp"

namespace cctv {

struct EncodedFrame {
    TimeMs ts = 0;
    std::vector<unsigned char> jpeg;
};

class ClipBuffer {
public:
    ClipBuffer(double maxSeconds, std::size_t maxBytes, int targetWidth, int jpegQuality = 80);

    // Called from the camera's reader thread.
    void push(const cv::Mat& bgr, TimeMs ts);

    // Copies out frames in [from, to]. Only called when an alert fires (rare).
    std::vector<EncodedFrame> range(TimeMs from, TimeMs to) const;

    std::size_t bytes() const;
    std::size_t frames() const;

private:
    void evictLocked(TimeMs now);

    const TimeMs maxAgeMs_;
    const std::size_t maxBytes_;
    const int targetWidth_;
    const std::vector<int> encodeParams_;

    mutable std::mutex m_;
    std::deque<EncodedFrame> frames_;
    std::vector<std::vector<unsigned char>> spare_;  // recycled JPEG buffers
    std::size_t bytes_ = 0;

    cv::Mat scaled_;                     // reused resize target (reader thread only)
    std::vector<unsigned char> encBuf_;  // reused encode target (reader thread only)
};

}  // namespace cctv
