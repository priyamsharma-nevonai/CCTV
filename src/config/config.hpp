#pragma once
// Camera registry + model + rules configuration, loaded from YAML via cv::FileStorage
// (no extra JSON/YAML dependency). Credentials are never stored in the file: each
// camera names an environment variable that holds its password.

#include <map>
#include <string>
#include <vector>

#include "core/geometry.hpp"

namespace cctv {

struct ZoneConfig {
    std::string name;
    std::string type = "restricted";  // restricted | crowd | ignore
    Polygon points;                   // normalised 0..1
    std::string schedule = "always";
    double dwellS = 3.0;
};

struct LineConfig {
    std::string name;
    cv::Point2f a, b;                  // normalised 0..1
    std::string inDirection = "left";  // crossing toward the left of a->b counts as IN
    std::vector<std::string> classes;  // empty = person + vehicles
};

struct CalibrationConfig {
    Polygon imagePoints;  // 4 normalised points on the floor
    Polygon worldPoints;  // the same 4 points in metres
};

struct CameraConfig {
    std::string id;
    std::string name;
    std::string source = "A";   // A = existing NVR/DVR, B = Secureye, mobile = phone test
    std::string adapter = "url";// url | youtube | hikvision | dahua | cpplus | secureye | template
    std::string url;            // adapter url: phones, files, "0" = webcam; adapter youtube: the YouTube link
    std::string ytdlpPath = "yt-dlp";                     // youtube: yt-dlp executable
    std::string ytdlpFormat = "bestvideo[height<=720]/best[height<=720]/best";  // youtube: yt-dlp -f (video only: no audio needed)
    std::string host;
    int port = 554;
    std::string user;
    std::string passwordEnv;    // env var with the password
    int channel = 1;
    std::string stream = "sub"; // sub | main
    std::string urlTemplate;    // {user} {pass} {host} {port} {ch} {stream01} {streamNum}
    bool enabled = true;
    bool playOnce = false;      // video file: stop at the end instead of starting again (set by --video)
    double analysisFps = 8.0;
    double fireFps = 4.0;
    std::vector<std::string> analytics;
    std::vector<ZoneConfig> zones;
    std::vector<LineConfig> lines;
    CalibrationConfig calibration;
};

struct ModelConfig {
    std::string path;                // empty = model disabled
    std::string format = "auto";     // auto | yolo | yolov5 | yolo_e2e | detr
    std::string provider = "cuda";   // tensorrt | cuda | dml | cpu
    std::string preprocess = "auto"; // auto | letterbox | stretch
    std::string normalize = "auto";  // auto | unit | imagenet
    int inputWidth = 0, inputHeight = 0;  // 0 = read from model
    int maxBatch = 4;
    int intraThreads = 0;
    int deviceId = 0;
    float conf = 0.35f;
    float nmsIou = 0.5f;
    int maxDetections = 300;
    std::vector<std::string> labels;   // empty = COCO
    std::vector<std::string> classes;  // keep only these; empty = all
    std::string trtCacheDir = "trt_cache";
};

struct RuleConfig {
    float minConfidence = 0.0f;
    double cooldownS = 60.0;
};

struct AnalyticsParams {
    // crowd / stampede
    int crowdMinPeople = 6;
    double crowdSustainS = 2.0;  // crowd_limit alert: at least crowdMinPeople for this long
    double rushCountIncrease = 0.5;  // +50% within the window
    double rushSpeedFactor = 1.8;    // mean speed vs baseline
    double rushWindowS = 3.0;
    double densityWarn = 4.0;        // persons / m^2
    double densityCritical = 6.0;
    double densitySustainS = 5.0;
    // fire / smoke
    int fireWindow = 6;
    int fireHits = 4;
    double smokePersistS = 6.0;
    // armed intruder
    int weaponHits = 3;
    int weaponMinPersonPx = 100;  // smaller (far) people are not checked for weapons: too few pixels, false alarms
    double weaponCropExpand = 0.4;  // person box grown by this share per side for the weapon model (long weapons stick out)
    // tracker
    float trackHigh = 0.5f;
    float trackLow = 0.15f;
    float trackMatchIou = 0.3f;
    double trackLostS = 1.5;
};

struct RuntimeConfig {
    bool preview = true;
    int previewWidth = 1280;
    bool previewZones = true;  // draw zone outlines + counting lines in the preview
    std::string outputDir = "output";
    std::string logLevel = "info";
    double offlineAfterS = 10.0;
    double clipPreS = 10.0, clipPostS = 10.0;
    double clipBufferS = 30.0;
    double clipFps = 5.0;
    int clipWidth = 960;
    int clipMaxMB = 32;          // per camera cap for the in-memory clip ring
    std::string rtspTransport = "tcp";
};

struct AppConfig {
    RuntimeConfig runtime;
    ModelConfig detector, fireSmoke, weapon;
    AnalyticsParams params;
    std::map<std::string, RuleConfig> rules;  // keyed by event type
    std::vector<CameraConfig> cameras;
};

// Throws std::runtime_error with a readable message on invalid config.
AppConfig loadConfig(const std::string& path);

}  // namespace cctv
