#pragma once
// Layer 3 analytics. Each analytic reads the shared base-model outputs (tracks, fire/smoke
// boxes, weapon boxes) for one camera frame and emits candidate events. They never run
// models themselves (doc principle 4). The rules engine decides what becomes an alert.
//
// Implemented here (pilot scope): unauthorized person (zone + schedule + dwell),
// crowd rush, stampede risk (density with floor calibration), fire, smoke,
// armed intruder, line crossing (vehicle entry/exit, people counting).
// Face attendance, masked intruder and ANPR plug in through the same interface.

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "config/config.hpp"
#include "core/containers.hpp"
#include "core/geometry.hpp"
#include "track/tracker.hpp"

namespace cctv {

struct ClassIds {
    int person = -1;
    std::vector<int> vehicles;  // car, motorcycle, bus, truck, bicycle
    int fire = -1, smoke = -1;  // in the fire/smoke model's label table
    bool isVehicle(int c) const {
        for (int v : vehicles) if (v == c) return true;
        return false;
    }
};

struct FrameContext {
    const CameraConfig* camera = nullptr;
    TimeMs ts = 0;
    cv::Size size;
    const std::vector<Track>* tracks = nullptr;          // person + vehicle tracks
    const std::vector<Detection>* fireSmoke = nullptr;   // null when the model did not run this frame
    const std::vector<Detection>* weapons = nullptr;     // null when the model did not run this frame
    const ClassIds* ids = nullptr;
    const std::vector<std::string>* labels = nullptr;    // detector labels (for event detail)
    const std::vector<std::string>* weaponLabels = nullptr;  // weapon model labels (gun, knife, ...)
    const std::vector<Polygon>* ignoreMasks = nullptr;   // pixel polygons
};

class Analytic {
public:
    virtual ~Analytic() = default;
    virtual const char* name() const = 0;
    virtual void update(const FrameContext& ctx, std::vector<Event>& out) = 0;
};

// Builds the analytics enabled for a camera in the registry.
std::vector<std::unique_ptr<Analytic>> makeAnalytics(const CameraConfig& cam, const AnalyticsParams& p,
                                                     bool haveFireModel, bool haveWeaponModel);

}  // namespace cctv
