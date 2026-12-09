#pragma once
// Zones, lines, schedules and floor calibration helpers.

#include <chrono>
#include <cmath>
#include <ctime>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "core/log.hpp"
#include "core/types.hpp"

namespace cctv {

using Polygon = std::vector<cv::Point2f>;

// Config stores coordinates normalised to 0..1 so zones survive resolution changes
// (sub-stream vs main stream, phone portrait vs landscape).
inline Polygon denormalize(const Polygon& norm, cv::Size sz) {
    Polygon out;
    out.reserve(norm.size());
    for (const auto& p : norm) out.emplace_back(p.x * sz.width, p.y * sz.height);
    return out;
}

inline bool insidePolygon(const Polygon& poly, cv::Point2f p) {
    return poly.size() >= 3 && cv::pointPolygonTest(poly, p, false) >= 0;
}

// >0 left of a->b, <0 right, 0 on the line.
inline float sideOfLine(cv::Point2f a, cv::Point2f b, cv::Point2f p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

inline bool segmentsIntersect(cv::Point2f p1, cv::Point2f p2, cv::Point2f q1, cv::Point2f q2) {
    const float d1 = sideOfLine(q1, q2, p1), d2 = sideOfLine(q1, q2, p2);
    const float d3 = sideOfLine(p1, p2, q1), d4 = sideOfLine(p1, p2, q2);
    return ((d1 > 0) != (d2 > 0)) && ((d3 > 0) != (d4 > 0));
}

// "always", "" or "HH:MM-HH:MM" (overnight ranges like 20:00-06:00 are allowed).
class Schedule {
public:
    Schedule() = default;
    static std::optional<Schedule> parse(const std::string& s) {
        Schedule sc;
        if (s.empty() || s == "always") return sc;
        int h1, m1, h2, m2;
#ifdef _WIN32
        if (sscanf_s(s.c_str(), "%d:%d-%d:%d", &h1, &m1, &h2, &m2) != 4) return std::nullopt;
#else
        if (std::sscanf(s.c_str(), "%d:%d-%d:%d", &h1, &m1, &h2, &m2) != 4) return std::nullopt;
#endif
        sc.always_ = false;
        sc.start_ = h1 * 60 + m1;
        sc.end_ = h2 * 60 + m2;
        return sc;
    }
    bool activeAtMinute(int minuteOfDay) const {
        if (always_) return true;
        if (start_ <= end_) return minuteOfDay >= start_ && minuteOfDay < end_;
        return minuteOfDay >= start_ || minuteOfDay < end_;  // crosses midnight
    }
    bool activeAt(TimeMs ts) const {
        if (always_) return true;
        const std::tm tm = log::localTime(std::time_t(ts / 1000));
        return activeAtMinute(tm.tm_hour * 60 + tm.tm_min);
    }

private:
    bool always_ = true;
    int start_ = 0, end_ = 0;
};

// Pixel -> floor metres, from 4 marked floor points with known real coordinates.
class FloorCalibration {
public:
    bool valid() const { return !H_.empty(); }

    void set(const Polygon& imageNorm, const Polygon& worldMeters) {
        if (imageNorm.size() != 4 || worldMeters.size() != 4) return;
        imageNorm_ = imageNorm;
        world_ = worldMeters;
        size_ = {};
        H_.release();
    }
    // Homography depends on the frame size because image points are normalised.
    void ensureFor(cv::Size sz) {
        if (imageNorm_.size() != 4 || sz == size_) return;
        H_ = cv::getPerspectiveTransform(denormalize(imageNorm_, sz), world_);
        size_ = sz;
    }
    cv::Point2f toWorld(cv::Point2f px) const {
        const double* h = H_.ptr<double>();
        const double w = h[6] * px.x + h[7] * px.y + h[8];
        return {float((h[0] * px.x + h[1] * px.y + h[2]) / w), float((h[3] * px.x + h[4] * px.y + h[5]) / w)};
    }
    double areaM2(const Polygon& pixelPoly) const {
        Polygon w;
        w.reserve(pixelPoly.size());
        for (auto& p : pixelPoly) w.push_back(toWorld(p));
        return std::abs(cv::contourArea(w));
    }

private:
    Polygon imageNorm_, world_;
    cv::Size size_;
    cv::Mat H_;
};

inline TimeMs nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

}  // namespace cctv
