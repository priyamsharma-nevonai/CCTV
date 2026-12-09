#pragma once
// Plain data types shared by every layer. No heap-owning members except where noted.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>

#include <opencv2/core.hpp>

namespace cctv {

using TimeMs = std::int64_t;  // milliseconds since epoch (wall clock)

struct BoxF {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;

    float width() const { return std::max(0.f, x2 - x1); }
    float height() const { return std::max(0.f, y2 - y1); }
    float area() const { return width() * height(); }
    cv::Point2f center() const { return {(x1 + x2) * 0.5f, (y1 + y2) * 0.5f}; }
    // Bottom-centre: where a person/vehicle touches the floor. Used for zones and lines.
    cv::Point2f foot() const { return {(x1 + x2) * 0.5f, y2}; }
    cv::Rect toRect() const {
        return cv::Rect(cv::Point(int(x1), int(y1)), cv::Point(int(x2), int(y2)));
    }
    BoxF shifted(float dx, float dy) const { return {x1 + dx, y1 + dy, x2 + dx, y2 + dy}; }
    BoxF expanded(float frac) const {
        const float dw = width() * frac, dh = height() * frac;
        return {x1 - dw, y1 - dh, x2 + dw, y2 + dh};
    }
};

inline float intersectionArea(const BoxF& a, const BoxF& b) {
    const float w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    const float h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
    return (w > 0 && h > 0) ? w * h : 0.f;
}

inline float iou(const BoxF& a, const BoxF& b) {
    const float inter = intersectionArea(a, b);
    const float uni = a.area() + b.area() - inter;
    return uni > 0 ? inter / uni : 0.f;
}

struct Detection {
    BoxF box;
    float score = 0;
    int cls = -1;  // index into the model's label table
};

enum class Severity { Info, High, Critical };

inline const char* toString(Severity s) {
    switch (s) {
        case Severity::Critical: return "critical";
        case Severity::High: return "high";
        default: return "info";
    }
}

// A decoded frame. The pixel buffer comes from a FramePool and returns to it when the
// last shared_ptr owner drops it, so frames are never malloc'ed per decode.
// Rule: never keep a cv::Mat header that aliases *image beyond the Frame's lifetime.
struct Frame {
    std::shared_ptr<cv::Mat> image;
    TimeMs ts = 0;
    std::uint64_t seq = 0;
    explicit operator bool() const { return image && !image->empty(); }
};

// One event in the format the architecture doc defines (Layer 4).
struct Event {
    std::string id;
    std::string type;          // fire, smoke, unauthorized_person, crowd_rush, ...
    Severity severity = Severity::Info;
    std::string camera_id;
    std::string source;        // "A" (existing NVR) or "B" (Secureye) or "mobile"
    std::string zone;
    TimeMs ts = 0;
    float confidence = 0;
    int track_id = -1;
    std::string detail;        // free text: IN/OUT, density value, ...
    BoxF box;                  // in frame pixels, for the snapshot overlay
    std::string snapshot_path; // filled by the evidence sink
    std::string clip_path;     // filled by the evidence sink
    std::string status = "new";
    Frame frame;               // pixels at event time (keeps the pooled buffer alive briefly)
};

}  // namespace cctv
