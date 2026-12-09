#pragma once
// ByteTrack-style multi-object tracker (two-stage association: confident detections
// first, then low-score detections recover occluded tracks). Constant-velocity motion
// model on the box centre. All per-frame scratch storage is reused between calls.

#include <cmath>
#include <vector>

#include "core/containers.hpp"
#include "core/types.hpp"

namespace cctv {

struct TrackPoint {
    cv::Point2f foot;
    TimeMs ts = 0;
};

struct Track {
    int id = 0;
    int cls = -1;
    BoxF box;
    float score = 0;
    cv::Point2f velocity;  // px/s of the box centre
    TimeMs firstSeen = 0, lastSeen = 0;
    int hits = 0;
    bool confirmed = false;
    RingBuffer<TrackPoint, 32> history;  // fixed size, no heap

    float speedPxPerS() const { return std::hypot(velocity.x, velocity.y); }
};

struct TrackerParams {
    float highThresh = 0.5f;
    float lowThresh = 0.15f;
    float newTrackThresh = 0.55f;
    float matchIou = 0.3f;
    TimeMs maxLostMs = 1500;
    int minHits = 2;
};

class Tracker {
public:
    explicit Tracker(TrackerParams p = {}) : p_(p) {}

    // Returns confirmed tracks that were matched in this frame. Reference stays valid
    // until the next update().
    const std::vector<Track>& update(const std::vector<Detection>& dets, TimeMs ts);

    // For the preview only: confirmed tracks matched within the last holdMs, at their last
    // box. A person the detector misses for a frame or two then does not blink. Analytics
    // keep using update(). Reference stays valid until the next call.
    const std::vector<Track>& recent(TimeMs ts, TimeMs holdMs);

    std::size_t liveTracks() const { return tracks_.size(); }

private:
    struct Pair { int t, d; float iou; };
    void associate(const std::vector<int>& detIdx, const std::vector<Detection>& dets,
                   std::vector<char>& trackUsed, std::vector<char>& detUsed, TimeMs ts);

    TrackerParams p_;
    std::vector<Track> tracks_;
    std::vector<BoxF> predicted_;
    std::vector<Pair> pairs_;
    std::vector<int> high_, low_;
    std::vector<char> trackUsed_, detUsed_;
    std::vector<Track> out_, recent_;
    int nextId_ = 1;
};

}  // namespace cctv
