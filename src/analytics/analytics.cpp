#include <array>
#include "analytics/analytics.hpp"

#include <cmath>
#include <cstdio>
#include <unordered_set>

#include "core/log.hpp"

namespace cctv {
namespace {

Event makeEvent(const FrameContext& ctx, const char* type, Severity sev, float conf, const BoxF& box,
                int trackId = -1, std::string zone = {}, std::string detail = {}) {
    Event e;
    e.type = type;
    e.severity = sev;
    e.camera_id = ctx.camera->id;
    e.source = ctx.camera->source;
    e.ts = ctx.ts;
    e.confidence = conf;
    e.box = box;
    e.track_id = trackId;
    e.zone = std::move(zone);
    e.detail = std::move(detail);
    return e;
}

bool masked(const FrameContext& ctx, cv::Point2f p) {
    if (!ctx.ignoreMasks) return false;
    for (const auto& m : *ctx.ignoreMasks)
        if (insidePolygon(m, p)) return true;
    return false;
}

template <typename Map>
void pruneStale(Map& m, TimeMs ts, TimeMs maxAge) {
    for (auto it = m.begin(); it != m.end();)
        it = (ts - it->second.lastSeen > maxAge) ? m.erase(it) : std::next(it);
}

// ---------------------------------------------------------------------------------------
// Unauthorized person: person inside a restricted zone during its schedule for >= dwell.
// (Face whitelist check plugs in here once the face pipeline exists: skip enrolled faces.)
class IntrusionAnalytic final : public Analytic {
public:
    explicit IntrusionAnalytic(const ZoneConfig& z) : zone_(z), schedule_(*Schedule::parse(z.schedule)) {}
    const char* name() const override { return "intrusion"; }

    void update(const FrameContext& ctx, std::vector<Event>& out) override {
        if (ctx.size != size_) { poly_ = denormalize(zone_.points, ctx.size); size_ = ctx.size; }
        if (!schedule_.activeAt(ctx.ts)) { state_.clear(); return; }
        for (const Track& t : *ctx.tracks) {
            if (t.cls != ctx.ids->person) continue;
            if (!insidePolygon(poly_, t.box.foot())) { state_.erase(t.id); continue; }
            auto& s = state_[t.id];
            if (s.enteredAt == 0) s.enteredAt = ctx.ts;
            s.lastSeen = ctx.ts;
            if (!s.fired && ctx.ts - s.enteredAt >= TimeMs(zone_.dwellS * 1000)) {
                s.fired = true;
                out.push_back(makeEvent(ctx, "unauthorized_person", Severity::High, t.score, t.box, t.id, zone_.name,
                                        "in zone for " + std::to_string((ctx.ts - s.enteredAt) / 1000) + " s"));
            }
        }
        pruneStale(state_, ctx.ts, 5000);
    }

private:
    struct State { TimeMs enteredAt = 0, lastSeen = 0; bool fired = false; };
    ZoneConfig zone_;
    Schedule schedule_;
    Polygon poly_;
    cv::Size size_;
    std::unordered_map<int, State> state_;
};

// ---------------------------------------------------------------------------------------
// Crowd rush (count jumps + speed rises) and stampede risk (persons/m^2 sustained).
class CrowdAnalytic final : public Analytic {
public:
    CrowdAnalytic(const ZoneConfig& z, const CalibrationConfig& cal, const AnalyticsParams& p) : zone_(z), p_(p) {
        if (cal.imagePoints.size() == 4 && cal.worldPoints.size() == 4) calib_.set(cal.imagePoints, cal.worldPoints);
        else LOGW("crowd zone '" << z.name << "': no floor calibration, stampede density disabled (rush still works)");
    }
    const char* name() const override { return "crowd"; }

    void update(const FrameContext& ctx, std::vector<Event>& out) override {
        if (ctx.size != size_) {
            size_ = ctx.size;
            poly_ = denormalize(zone_.points, ctx.size);
            calib_.ensureFor(ctx.size);
            areaM2_ = calib_.valid() ? calib_.areaM2(poly_) : 0;
        }
        int count = 0;
        double speedSum = 0;
        for (const Track& t : *ctx.tracks) {
            if (t.cls != ctx.ids->person || !insidePolygon(poly_, t.box.foot())) continue;
            ++count;
            speedSum += speedOf(t, ctx.size);
        }
        const double meanSpeed = count ? speedSum / count : 0;
        history_.push({ctx.ts, count});

        // Baselines adapt slowly (tau = 60 s) and freeze while an anomaly is in progress.
        const double dt = lastTs_ ? double(ctx.ts - lastTs_) / 1000.0 : 0;
        lastTs_ = ctx.ts;
        const double a = dt > 0 ? 1.0 - std::exp(-dt / 60.0) : 0;

        // --- crowd limit: at least crowd_min_people in the zone for crowd_sustain_s. One
        // alert per crowded spell; a new one only after the count has stayed below the
        // limit for 3 s (a person hidden for a moment does not end the spell).
        if (count >= p_.crowdMinPeople) {
            underSince_ = 0;
            if (!overSince_) overSince_ = ctx.ts;
            if (!overFired_ && ctx.ts - overSince_ >= TimeMs(p_.crowdSustainS * 1000)) {
                overFired_ = true;
                out.push_back(makeEvent(ctx, "crowd_limit", Severity::High, 1.0f, bbox(), -1, zone_.name,
                                        std::to_string(count) + " people (limit " + std::to_string(p_.crowdMinPeople) + ")"));
            }
        } else {
            overSince_ = 0;
            if (overFired_) {
                if (!underSince_) underSince_ = ctx.ts;
                if (ctx.ts - underSince_ >= 3000) { overFired_ = false; underSince_ = 0; }
            }
        }

        // --- crowd rush
        const int pastCount = countAt(ctx.ts - TimeMs(p_.rushWindowS * 1000));
        const bool rush = count >= p_.crowdMinPeople && pastCount >= 0 &&
                          count >= pastCount * (1.0 + p_.rushCountIncrease) && baseSpeed_ > 0 &&
                          meanSpeed >= baseSpeed_ * p_.rushSpeedFactor;
        if (rush) {
            if (!rushSince_) rushSince_ = ctx.ts;
            if (!rushFired_ && ctx.ts - rushSince_ >= TimeMs(p_.rushWindowS * 1000)) {
                rushFired_ = true;
                out.push_back(makeEvent(ctx, "crowd_rush", Severity::High, 1.0f, bbox(), -1, zone_.name,
                                        "count " + std::to_string(pastCount) + "->" + std::to_string(count) +
                                            ", speed x" + fmt(meanSpeed / baseSpeed_)));
            }
        } else {
            rushSince_ = 0;
            rushFired_ = false;
            baseSpeed_ = baseSpeed_ <= 0 ? meanSpeed : baseSpeed_ + a * (meanSpeed - baseSpeed_);
        }

        // --- stampede risk (density)
        if (areaM2_ > 0.5) {
            const double density = count / areaM2_;
            const int level = density >= p_.densityCritical ? 2 : density >= p_.densityWarn ? 1 : 0;
            if (level != level_) { level_ = level; levelSince_ = ctx.ts; levelFired_ = false; }
            if (level > 0 && !levelFired_ && ctx.ts - levelSince_ >= TimeMs(p_.densitySustainS * 1000)) {
                levelFired_ = true;
                out.push_back(makeEvent(ctx, "stampede_risk", level == 2 ? Severity::Critical : Severity::High,
                                        float(density), bbox(), -1, zone_.name,
                                        std::string(level == 2 ? "critical " : "warning ") + fmt(density) +
                                            " persons/m2 (" + std::to_string(count) + " in " + fmt(areaM2_) + " m2)"));
            }
        }
    }

private:
    // m/s with calibration, otherwise frame-heights per second.
    double speedOf(const Track& t, cv::Size sz) const {
        if (calib_.valid()) {
            const cv::Point2f f = t.box.foot();
            const cv::Point2f w0 = calib_.toWorld(f), w1 = calib_.toWorld(f + t.velocity);
            return std::hypot(w1.x - w0.x, w1.y - w0.y);
        }
        return t.speedPxPerS() / std::max(1, sz.height);
    }
    int countAt(TimeMs ts) const {
        for (size_t i = history_.size(); i-- > 0;)
            if (history_[i].ts <= ts) return history_[i].count;
        return -1;
    }
    BoxF bbox() const {
        const cv::Rect r = cv::boundingRect(poly_);
        return {float(r.x), float(r.y), float(r.x + r.width), float(r.y + r.height)};
    }
    static std::string fmt(double v) {
        char b[32];
        std::snprintf(b, sizeof b, "%.2f", v);
        return b;
    }

    struct Sample { TimeMs ts; int count; };
    ZoneConfig zone_;
    AnalyticsParams p_;
    FloorCalibration calib_;
    Polygon poly_;
    cv::Size size_;
    double areaM2_ = 0;
    RingBuffer<Sample, 128> history_;
    TimeMs lastTs_ = 0, rushSince_ = 0, levelSince_ = 0;
    double baseSpeed_ = 0;
    bool rushFired_ = false, levelFired_ = false;
    TimeMs overSince_ = 0, underSince_ = 0;
    bool overFired_ = false;
    int level_ = 0;
};

// ---------------------------------------------------------------------------------------
// Fire: flame seen in K of the last N sampled frames. Smoke: persists for S seconds.
class FireSmokeAnalytic final : public Analytic {
public:
    explicit FireSmokeAnalytic(const AnalyticsParams& p) : p_(p) {}
    const char* name() const override { return "fire_smoke"; }

    void update(const FrameContext& ctx, std::vector<Event>& out) override {
        if (!ctx.fireSmoke) return;  // model did not run on this frame
        const Detection* bestFire = nullptr;
        const Detection* bestSmoke = nullptr;
        for (const auto& d : *ctx.fireSmoke) {
            if (masked(ctx, d.box.center())) continue;
            if (d.cls == ctx.ids->fire && (!bestFire || d.score > bestFire->score)) bestFire = &d;
            if (d.cls == ctx.ids->smoke && (!bestSmoke || d.score > bestSmoke->score)) bestSmoke = &d;
        }

        // fire window as a bitmask (fire_window <= 32)
        window_ = ((window_ << 1) | (bestFire ? 1u : 0u)) & mask();
        if (bestFire) lastFire_ = *bestFire;
        const int hits = popcount(window_);
        if (hits >= p_.fireHits && !fireFired_) {
            fireFired_ = true;
            out.push_back(makeEvent(ctx, "fire", Severity::Critical, lastFire_.score, lastFire_.box, -1, {},
                                    std::to_string(hits) + "/" + std::to_string(p_.fireWindow) + " frames"));
        } else if (hits == 0) {
            fireFired_ = false;
        }

        // smoke persistence with a 1.5 s gap tolerance
        if (bestSmoke) {
            if (!smokeSince_ || ctx.ts - smokeLast_ > 1500) { smokeSince_ = ctx.ts; smokeFired_ = false; }
            smokeLast_ = ctx.ts;
            if (!smokeFired_ && ctx.ts - smokeSince_ >= TimeMs(p_.smokePersistS * 1000)) {
                smokeFired_ = true;
                out.push_back(makeEvent(ctx, "smoke", Severity::High, bestSmoke->score, bestSmoke->box, -1, {},
                                        "persisted " + std::to_string((ctx.ts - smokeSince_) / 1000) + " s"));
            }
        } else if (smokeSince_ && ctx.ts - smokeLast_ > 1500) {
            smokeSince_ = 0;
        }
    }

private:
    std::uint32_t mask() const { return p_.fireWindow >= 32 ? 0xFFFFFFFFu : ((1u << p_.fireWindow) - 1u); }
    static int popcount(std::uint32_t v) { int n = 0; for (; v; v &= v - 1) ++n; return n; }

    AnalyticsParams p_;
    std::uint32_t window_ = 0;
    Detection lastFire_;
    bool fireFired_ = false, smokeFired_ = false;
    TimeMs smokeSince_ = 0, smokeLast_ = 0;
};

// ---------------------------------------------------------------------------------------
// Armed intruder: weapon box overlapping a person track in >= K frames.
class ArmedIntruderAnalytic final : public Analytic {
public:
    explicit ArmedIntruderAnalytic(const AnalyticsParams& p) : p_(p) {}
    const char* name() const override { return "armed_intruder"; }

    void update(const FrameContext& ctx, std::vector<Event>& out) override {
        if (!ctx.weapons) return;
        for (const auto& w : *ctx.weapons) {
            const Track* owner = nullptr;
            float best = 0.5f;  // >= 50% of the weapon box must lie on the (expanded) person
            for (const Track& t : *ctx.tracks) {
                if (t.cls != ctx.ids->person) continue;
                const float ov = intersectionArea(w.box, t.box.expanded(float(p_.weaponCropExpand))) / std::max(1.f, w.box.area());
                if (ov >= best) { best = ov; owner = &t; }
            }
            if (!owner) continue;
            auto& s = state_[owner->id];
            if (s.lastFrame == ctx.ts) continue;  // count each frame once per person
            s.lastFrame = s.lastSeen = ctx.ts;
            ++s.hits;
            s.bestScore = std::max(s.bestScore, w.score);
            if (w.cls >= 0 && w.cls < int(s.votes.size())) s.votes[size_t(w.cls)] += w.score;
            if (s.hits >= p_.weaponHits && !s.fired) {
                s.fired = true;
                // The weapon named is the one seen most (score-weighted) over all the frames, not
                // just this one: a bat seen as "knife" once is still reported as a bat.
                // w.cls indexes the weapon model's own class names, not the person detector's.
                const int cls = int(std::max_element(s.votes.begin(), s.votes.end()) - s.votes.begin());
                const std::string wname = ctx.weaponLabels && cls < int(ctx.weaponLabels->size())
                                              ? (*ctx.weaponLabels)[size_t(cls)] : "weapon";
                out.push_back(makeEvent(ctx, "armed_intruder", Severity::Critical, s.bestScore, owner->box, owner->id, {},
                                        wname + " seen in " + std::to_string(s.hits) + " frames"));
            }
        }
        pruneStale(state_, ctx.ts, 10000);
    }

private:
    struct State {
        int hits = 0;
        float bestScore = 0;
        TimeMs lastSeen = 0, lastFrame = 0;
        bool fired = false;
        std::array<float, 8> votes{};  // summed score per weapon class
    };
    AnalyticsParams p_;
    std::unordered_map<int, State> state_;
};

// ---------------------------------------------------------------------------------------
// Virtual line: direction of crossing gives IN / OUT (gate vehicles, people counting).
class LineCrossAnalytic final : public Analytic {
public:
    explicit LineCrossAnalytic(const LineConfig& l) : line_(l) {}
    const char* name() const override { return "line_cross"; }

    void update(const FrameContext& ctx, std::vector<Event>& out) override {
        const cv::Point2f a(line_.a.x * ctx.size.width, line_.a.y * ctx.size.height);
        const cv::Point2f b(line_.b.x * ctx.size.width, line_.b.y * ctx.size.height);
        for (const Track& t : *ctx.tracks) {
            const bool vehicle = ctx.ids->isVehicle(t.cls);
            if (!wanted(ctx, t.cls, vehicle)) continue;
            const cv::Point2f p = t.box.foot();
            auto& s = state_[t.id];
            s.lastSeen = ctx.ts;
            if (s.hasPrev && segmentsIntersect(s.prev, p, a, b)) {
                const bool toLeft = sideOfLine(a, b, p) > 0;
                const bool in = (line_.inDirection == "left") == toLeft;
                const std::string cls = ctx.labels ? (*ctx.labels)[size_t(t.cls)] : "object";
                const char* type = vehicle ? (in ? "vehicle_entry" : "vehicle_exit") : (in ? "person_in" : "person_out");
                out.push_back(makeEvent(ctx, type, Severity::Info, t.score, t.box, t.id, line_.name,
                                        std::string(in ? "IN " : "OUT ") + cls));
            }
            s.prev = p;
            s.hasPrev = true;
        }
        pruneStale(state_, ctx.ts, 5000);
    }

private:
    bool wanted(const FrameContext& ctx, int cls, bool vehicle) const {
        if (line_.classes.empty()) return vehicle || cls == ctx.ids->person;
        if (!ctx.labels || cls < 0 || cls >= int(ctx.labels->size())) return false;
        for (const auto& c : line_.classes)
            if (c == (*ctx.labels)[size_t(cls)]) return true;
        return false;
    }
    struct State { cv::Point2f prev; bool hasPrev = false; TimeMs lastSeen = 0; };
    LineConfig line_;
    std::unordered_map<int, State> state_;
};

bool has(const std::vector<std::string>& v, const char* s) {
    for (const auto& x : v) if (x == s) return true;
    return false;
}

}  // namespace

std::vector<std::unique_ptr<Analytic>> makeAnalytics(const CameraConfig& cam, const AnalyticsParams& p,
                                                     bool haveFireModel, bool haveWeaponModel) {
    static const std::unordered_set<std::string> known = {"intrusion", "crowd", "fire_smoke", "armed_intruder",
                                                          "line_cross", "face_attendance", "masked_intruder", "anpr"};
    std::vector<std::unique_ptr<Analytic>> out;
    for (const auto& a : cam.analytics)
        if (!known.count(a)) LOGW("camera " << cam.id << ": unknown analytic '" << a << "'");

    if (has(cam.analytics, "intrusion"))
        for (const auto& z : cam.zones)
            if (z.type == "restricted") out.push_back(std::make_unique<IntrusionAnalytic>(z));
    if (has(cam.analytics, "crowd"))
        for (const auto& z : cam.zones)
            if (z.type == "crowd") out.push_back(std::make_unique<CrowdAnalytic>(z, cam.calibration, p));
    if (has(cam.analytics, "line_cross"))
        for (const auto& l : cam.lines) out.push_back(std::make_unique<LineCrossAnalytic>(l));
    if (has(cam.analytics, "fire_smoke")) {
        if (haveFireModel) out.push_back(std::make_unique<FireSmokeAnalytic>(p));
        else LOGW("camera " << cam.id << ": fire_smoke enabled but models.fire_smoke.path is empty");
    }
    if (has(cam.analytics, "armed_intruder")) {
        if (haveWeaponModel) out.push_back(std::make_unique<ArmedIntruderAnalytic>(p));
        else LOGW("camera " << cam.id << ": armed_intruder enabled but models.weapon.path is empty");
    }
    for (const char* todo : {"face_attendance", "masked_intruder", "anpr"})
        if (has(cam.analytics, todo))
            LOGW("camera " << cam.id << ": '" << todo << "' is a Phase 2 module and not implemented yet");
    return out;
}

}  // namespace cctv
