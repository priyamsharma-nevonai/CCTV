#include "ingest/clip_buffer.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace cctv {

ClipBuffer::ClipBuffer(double maxSeconds, std::size_t maxBytes, int targetWidth, int jpegQuality)
    : maxAgeMs_(TimeMs(maxSeconds * 1000)),
      maxBytes_(maxBytes),
      targetWidth_(targetWidth),
      encodeParams_{cv::IMWRITE_JPEG_QUALITY, jpegQuality} {}

void ClipBuffer::push(const cv::Mat& bgr, TimeMs ts) {
    if (bgr.empty()) return;
    const cv::Mat* src = &bgr;
    if (targetWidth_ > 0 && bgr.cols > targetWidth_) {
        const int h = int(double(bgr.rows) * targetWidth_ / bgr.cols) & ~1;
        cv::resize(bgr, scaled_, cv::Size(targetWidth_, h), 0, 0, cv::INTER_AREA);
        src = &scaled_;
    }
    // Encode outside the lock; encBuf_ keeps its capacity between calls.
    if (!cv::imencode(".jpg", *src, encBuf_, encodeParams_)) return;

    std::lock_guard lk(m_);
    EncodedFrame f;
    f.ts = ts;
    if (!spare_.empty()) {
        f.jpeg = std::move(spare_.back());
        spare_.pop_back();
    }
    f.jpeg.assign(encBuf_.begin(), encBuf_.end());  // reuses recycled capacity
    bytes_ += f.jpeg.size();
    frames_.push_back(std::move(f));
    evictLocked(ts);
}

void ClipBuffer::evictLocked(TimeMs now) {
    while (!frames_.empty() && (now - frames_.front().ts > maxAgeMs_ || bytes_ > maxBytes_)) {
        bytes_ -= frames_.front().jpeg.size();
        if (spare_.size() < 8) spare_.push_back(std::move(frames_.front().jpeg));
        frames_.pop_front();
    }
}

std::vector<EncodedFrame> ClipBuffer::range(TimeMs from, TimeMs to) const {
    std::lock_guard lk(m_);
    std::vector<EncodedFrame> out;
    for (const auto& f : frames_)
        if (f.ts >= from && f.ts <= to) out.push_back(f);
    return out;
}

std::size_t ClipBuffer::bytes() const { std::lock_guard lk(m_); return bytes_; }
std::size_t ClipBuffer::frames() const { std::lock_guard lk(m_); return frames_.size(); }

}  // namespace cctv
