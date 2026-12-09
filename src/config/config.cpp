#include "config/config.hpp"

#include <stdexcept>

#include <opencv2/core/persistence.hpp>

namespace cctv {
namespace {

template <typename T>
void read(const cv::FileNode& n, const char* key, T& out) {
    const cv::FileNode v = n[key];
    if (!v.empty() && !v.isNone()) v >> out;
}

void read(const cv::FileNode& n, const char* key, bool& out) {
    const cv::FileNode v = n[key];
    if (!v.empty() && !v.isNone()) out = int(v) != 0;
}

void read(const cv::FileNode& n, const char* key, float& out) {
    const cv::FileNode v = n[key];
    if (!v.empty() && !v.isNone()) out = float(double(v));
}

std::vector<std::string> readStrings(const cv::FileNode& n) {
    std::vector<std::string> out;
    if (n.isSeq())
        for (const auto& e : n) out.push_back(std::string(e));
    else if (n.isString())
        out.push_back(std::string(n));
    return out;
}

// Flat list [x1, y1, x2, y2, ...] -> points
Polygon readPoints(const cv::FileNode& n) {
    std::vector<float> flat;
    if (n.isSeq())
        for (const auto& e : n) flat.push_back(float(double(e)));
    Polygon out;
    for (size_t i = 0; i + 1 < flat.size(); i += 2) out.emplace_back(flat[i], flat[i + 1]);
    return out;
}

ModelConfig readModel(const cv::FileNode& n) {
    ModelConfig m;
    if (n.empty()) return m;
    read(n, "path", m.path);
    read(n, "format", m.format);
    read(n, "provider", m.provider);
    read(n, "preprocess", m.preprocess);
    read(n, "normalize", m.normalize);
    read(n, "input_width", m.inputWidth);
    read(n, "input_height", m.inputHeight);
    read(n, "max_batch", m.maxBatch);
    read(n, "intra_threads", m.intraThreads);
    read(n, "device_id", m.deviceId);
    read(n, "conf", m.conf);
    read(n, "nms_iou", m.nmsIou);
    read(n, "max_detections", m.maxDetections);
    read(n, "trt_cache_dir", m.trtCacheDir);
    m.labels = readStrings(n["labels"]);
    m.classes = readStrings(n["classes"]);
    return m;
}

}  // namespace

AppConfig loadConfig(const std::string& path) {
    cv::FileStorage fs;
    try {
        fs.open(path, cv::FileStorage::READ);
    } catch (const cv::Exception& e) {
        throw std::runtime_error("cannot parse config '" + path + "': " + e.what());
    }
    if (!fs.isOpened()) throw std::runtime_error("cannot open config '" + path + "'");

    AppConfig c;
    const cv::FileNode rt = fs["runtime"];
    read(rt, "preview", c.runtime.preview);
    read(rt, "preview_width", c.runtime.previewWidth);
    read(rt, "preview_zones", c.runtime.previewZones);
    read(rt, "output_dir", c.runtime.outputDir);
    read(rt, "log_level", c.runtime.logLevel);
    read(rt, "offline_after_s", c.runtime.offlineAfterS);
    read(rt, "clip_pre_s", c.runtime.clipPreS);
    read(rt, "clip_post_s", c.runtime.clipPostS);
    read(rt, "clip_buffer_s", c.runtime.clipBufferS);
    read(rt, "clip_fps", c.runtime.clipFps);
    read(rt, "clip_width", c.runtime.clipWidth);
    read(rt, "clip_max_mb", c.runtime.clipMaxMB);
    read(rt, "rtsp_transport", c.runtime.rtspTransport);

    const cv::FileNode models = fs["models"];
    c.detector = readModel(models["detector"]);
    c.fireSmoke = readModel(models["fire_smoke"]);
    c.weapon = readModel(models["weapon"]);
    if (c.detector.path.empty()) throw std::runtime_error("models.detector.path is required");

    const cv::FileNode ap = fs["analytics"];
    auto& p = c.params;
    read(ap, "crowd_min_people", p.crowdMinPeople);
    read(ap, "crowd_sustain_s", p.crowdSustainS);
    read(ap, "rush_count_increase", p.rushCountIncrease);
    read(ap, "rush_speed_factor", p.rushSpeedFactor);
    read(ap, "rush_window_s", p.rushWindowS);
    read(ap, "density_warn", p.densityWarn);
    read(ap, "density_critical", p.densityCritical);
    read(ap, "density_sustain_s", p.densitySustainS);
    read(ap, "fire_window", p.fireWindow);
    read(ap, "fire_hits", p.fireHits);
    read(ap, "smoke_persist_s", p.smokePersistS);
    read(ap, "weapon_hits", p.weaponHits);
    read(ap, "weapon_min_person_px", p.weaponMinPersonPx);
    read(ap, "weapon_crop_expand", p.weaponCropExpand);
    read(ap, "track_high", p.trackHigh);
    read(ap, "track_low", p.trackLow);
    read(ap, "track_match_iou", p.trackMatchIou);
    read(ap, "track_lost_s", p.trackLostS);
    if (p.fireWindow < 1 || p.fireWindow > 32) throw std::runtime_error("analytics.fire_window must be 1..32");

    const cv::FileNode rules = fs["rules"];
    if (rules.isMap()) {
        for (const auto& r : rules) {
            RuleConfig rc;
            read(r, "min_confidence", rc.minConfidence);
            read(r, "cooldown_s", rc.cooldownS);
            c.rules[r.name()] = rc;
        }
    }

    const cv::FileNode cams = fs["cameras"];
    if (!cams.isSeq() || cams.size() == 0) throw std::runtime_error("config has no cameras");
    for (const auto& n : cams) {
        CameraConfig cam;
        read(n, "id", cam.id);
        read(n, "name", cam.name);
        read(n, "source", cam.source);
        read(n, "adapter", cam.adapter);
        read(n, "url", cam.url);
        read(n, "ytdlp_path", cam.ytdlpPath);
        read(n, "ytdlp_format", cam.ytdlpFormat);
        read(n, "host", cam.host);
        read(n, "port", cam.port);
        read(n, "user", cam.user);
        read(n, "password_env", cam.passwordEnv);
        read(n, "channel", cam.channel);
        read(n, "stream", cam.stream);
        read(n, "url_template", cam.urlTemplate);
        read(n, "enabled", cam.enabled);
        read(n, "analysis_fps", cam.analysisFps);
        read(n, "fire_fps", cam.fireFps);
        cam.analytics = readStrings(n["analytics"]);
        if (cam.id.empty()) throw std::runtime_error("every camera needs an id");
        if (cam.name.empty()) cam.name = cam.id;
        if (cam.analysisFps <= 0) cam.analysisFps = 8;

        for (const auto& z : n["zones"]) {
            ZoneConfig zc;
            read(z, "name", zc.name);
            read(z, "type", zc.type);
            read(z, "schedule", zc.schedule);
            read(z, "dwell_s", zc.dwellS);
            zc.points = readPoints(z["points"]);
            if (zc.points.size() < 3)
                throw std::runtime_error("zone '" + zc.name + "' on camera " + cam.id + " needs >= 3 points");
            if (!Schedule::parse(zc.schedule))
                throw std::runtime_error("bad schedule '" + zc.schedule + "' (use always or HH:MM-HH:MM)");
            cam.zones.push_back(std::move(zc));
        }
        for (const auto& l : n["lines"]) {
            LineConfig lc;
            read(l, "name", lc.name);
            read(l, "in_direction", lc.inDirection);
            lc.classes = readStrings(l["classes"]);
            const Polygon pts = readPoints(l["points"]);
            if (pts.size() != 2) throw std::runtime_error("line '" + lc.name + "' needs exactly 2 points");
            lc.a = pts[0];
            lc.b = pts[1];
            cam.lines.push_back(std::move(lc));
        }
        const cv::FileNode cal = n["calibration"];
        if (!cal.empty()) {
            cam.calibration.imagePoints = readPoints(cal["image_points"]);
            cam.calibration.worldPoints = readPoints(cal["world_points"]);
        }
        c.cameras.push_back(std::move(cam));
    }
    return c;
}

}  // namespace cctv
