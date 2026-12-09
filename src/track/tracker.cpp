#include "track/tracker.hpp"

#include <algorithm>
#include <cmath>

namespace cctv {

void Tracker::associate(const std::vector<int>& detIdx, const std::vector<Detection>& dets,
                        std::vector<char>& trackUsed, std::vector<char>& detUsed, TimeMs ts) {
    pairs_.clear();
    for (int ti = 0; ti < int(tracks_.size()); ++ti) {
        if (trackUsed[ti]) continue;
        for (int di : detIdx) {
            if (detUsed[di] || dets[di].cls != tracks_[ti].cls) continue;
            const float v = iou(predicted_[ti], dets[di].box);
            if (v >= p_.matchIou) pairs_.push_back({ti, di, v});
        }
    }
    // Greedy by IoU: near-optimal for CCTV densities and O(n log n).
    std::sort(pairs_.begin(), pairs_.end(), [](const Pair& a, const Pair& b) { return a.iou > b.iou; });
    for (const Pair& pr : pairs_) {
        if (trackUsed[pr.t] || detUsed[pr.d]) continue;
        trackUsed[pr.t] = detUsed[pr.d] = 1;
        Track& t = tracks_[pr.t];
        const Detection& d = dets[pr.d];
        const float dt = float(ts - t.lastSeen) / 1000.f;
        if (dt > 0.f) {
            const cv::Point2f c0 = t.box.center(), c1 = d.box.center();
            const cv::Point2f v((c1.x - c0.x) / dt, (c1.y - c0.y) / dt);
            t.velocity = t.hits <= 1 ? v : t.velocity * 0.6f + v * 0.4f;  // EMA smooths jitter
        }
        t.box = d.box;
        t.score = d.score;
        t.lastSeen = ts;
        ++t.hits;
        if (t.hits >= p_.minHits) t.confirmed = true;
        t.history.push({d.box.foot(), ts});
    }
}

const std::vector<Track>& Tracker::update(const std::vector<Detection>& dets, TimeMs ts) {
    // 1. Predict every track forward to `ts`.
    predicted_.resize(tracks_.size());
    for (size_t i = 0; i < tracks_.size(); ++i) {
        const float dt = float(ts - tracks_[i].lastSeen) / 1000.f;
        predicted_[i] = tracks_[i].box.shifted(tracks_[i].velocity.x * dt, tracks_[i].velocity.y * dt);
    }

    // 2. Split detections by score.
    high_.clear();
    low_.clear();
    for (int i = 0; i < int(dets.size()); ++i) {
        if (dets[i].score >= p_.highThresh) high_.push_back(i);
        else if (dets[i].score >= p_.lowThresh) low_.push_back(i);
    }
    trackUsed_.assign(tracks_.size(), 0);
    detUsed_.assign(dets.size(), 0);

    // 3. Two-stage association (ByteTrack).
    associate(high_, dets, trackUsed_, detUsed_, ts);
    associate(low_, dets, trackUsed_, detUsed_, ts);

    // 4. New tracks from unmatched confident detections.
    for (int di : high_) {
        if (detUsed_[di] || dets[di].score < p_.newTrackThresh) continue;
        Track t;
        t.id = nextId_++;
        t.cls = dets[di].cls;
        t.box = dets[di].box;
        t.score = dets[di].score;
        t.firstSeen = t.lastSeen = ts;
        t.hits = 1;
        t.confirmed = p_.minHits <= 1;
        t.history.push({t.box.foot(), ts});
        tracks_.push_back(t);
    }

    // 5. Drop tracks lost for too long.
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [&](const Track& t) { return ts - t.lastSeen > p_.maxLostMs; }),
                  tracks_.end());

    out_.clear();
    for (const Track& t : tracks_)
        if (t.confirmed && t.lastSeen == ts) out_.push_back(t);
    return out_;
}

const std::vector<Track>& Tracker::recent(TimeMs ts, TimeMs holdMs) {
    recent_.clear();
    for (const Track& t : tracks_)
        if (t.confirmed && ts >= t.lastSeen && ts - t.lastSeen <= holdMs) recent_.push_back(t);
    return recent_;
}

}  // namespace cctv
