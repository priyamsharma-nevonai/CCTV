// Number-plate text reader (OCR). Optional add-on: nothing in the pipeline depends on it.
//
// Model: models/plate_ocr.onnx, converted from plate_ocr.tflite with tf2onnx (opset 13).
//   input  "image"    float32 [1, 48*224*3]  one plate picture, 224 wide x 48 high, RGB,
//                                            values 0..1, row by row (the model scales it itself)
//   output "Identity" float32 [1, 56, 37]    56 positions left to right, each a probability
//                                            over: 0 = "nothing here", 1-10 = digits 0-9,
//                                            11-36 = letters A-Z
// The text is read by taking the most likely class at each position, merging repeats and
// dropping the "nothing" positions (CTC greedy decoding).
#pragma once

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "config/config.hpp"
#include "core/types.hpp"
#include "events/events.hpp"
#include "track/tracker.hpp"

namespace cctv {

struct PlateConfig {
    bool enabled = true;
    std::string model = "models/plate_ocr.onnx";
    std::string charset = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";  // classes 1..N; class 0 is "nothing"
    bool rgb = true;          // the model was trained on RGB pictures (OpenCV frames are BGR)
    float minConf = 0.6f;     // texts read with less confidence are reported as not readable
    int minChars = 4;         // shorter texts are not a plate
    int threads = 1;          // CPU threads for one read

    // --- live use: find the plate on each vehicle, then read it -------------------------
    // Plate detector: models/plate_detector.onnx (YOLOv9-t "license plates end2end" from the
    // open-image-models project). input "images" float32 [1,3,S,S] RGB 0..1 letterboxed;
    // output [N,7] = batch, x1, y1, x2, y2, class, score.
    std::string detectorModel = "models/plate_detector.onnx";
    std::vector<std::string> cameras;  // camera ids; empty = all cameras
    double fps = 4.0;         // plate passes per second per camera
    float detConf = 0.45f;    // plate detector confidence
    int minPlatePx = 60;      // narrower plates are boxed but not read (too few pixels per character)
    int maxVehicles = 4;      // vehicles looked at per pass (largest first)
    bool fullFrame = true;    // also look for plates outside vehicle boxes (close-up, vehicle not detected)
    int minReads = 2;         // the same text must be read this many times before it is reported
    int cooldownS = 60;       // the same plate text is not reported again within this time
    std::string severity = "info";
};

// $CCTV_PLATE_CONFIG, else config/plate.yaml.
std::string plateConfigPath();
// A missing file gives the defaults with enabled = false.
PlateConfig loadPlateConfig(const std::string& path);

struct PlateText {
    std::string text;         // e.g. "MH12AB1234"; empty if nothing was read
    float conf = 0;           // lowest confidence among the characters (0..1)
    float meanConf = 0;       // average confidence of the characters
    bool ok = false;          // text is long enough and conf >= minConf
};

class PlateReader {
public:
    // Null when disabled or when the model cannot be loaded (the reason is logged).
    static std::shared_ptr<PlateReader> create(const PlateConfig& cfg);

    explicit PlateReader(const PlateConfig& cfg);  // throws on a missing/bad model
    ~PlateReader();
    PlateReader(const PlateReader&) = delete;
    PlateReader& operator=(const PlateReader&) = delete;

    const PlateConfig& config() const;

    // plate: a BGR picture cropped to the number plate (any size). Never throws.
    PlateText read(const cv::Mat& plate);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct PlateBox {
    BoxF box;        // in frame pixels
    float score = 0;
};

// Plate detector + reader, shared by all cameras.
class PlateEngine {
public:
    // Null when disabled or when a model cannot be loaded (the reason is logged).
    static std::shared_ptr<PlateEngine> create(const PlateConfig& cfg);

    explicit PlateEngine(const PlateConfig& cfg);  // throws on a missing/bad model
    ~PlateEngine();

    const PlateConfig& config() const;
    bool wantsCamera(const std::string& id) const;

    // Looks for plates inside roi (frame pixels). Appends to out, in frame coordinates.
    void detect(const cv::Mat& bgr, cv::Rect roi, std::vector<PlateBox>& out);
    PlateText read(const cv::Mat& bgr, const BoxF& plate);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Per-camera state: which vehicle has which plate, voting over several reads, overlay.
class PlateCamera {
public:
    PlateCamera(std::shared_ptr<PlateEngine> engine, const CameraConfig& cam);

    // Call for every analysed frame. Runs the models only at config().fps; appends
    // plate_read events (with their frame). Never throws.
    void process(const Frame& frame, const std::vector<Track>& tracks, const std::vector<int>& vehicleCls,
                 std::vector<Event>& out);

    // Draws plate boxes and texts on a preview tile. scale/ox/oy map frame pixels to tile pixels.
    void draw(cv::Mat& tile, float scale, int ox, int oy) const;

private:
    struct State {
        BoxF box;                 // plate, frame pixels
        TimeMs seen = 0, lastRead = 0;
        std::map<std::string, std::pair<int, float>> votes;  // text -> times read, best confidence
        std::string text;         // accepted text ("" until minReads agree)
        float conf = 0;
        std::string reported;     // text of the last event
    };

    void run(const Frame& frame, const std::vector<Track>& tracks, const std::vector<int>& vehicleCls,
             std::vector<Event>& out);

    std::shared_ptr<PlateEngine> engine_;
    std::string cameraId_, source_;
    std::unordered_map<int, State> states_;  // key: vehicle track id, or < 0 for a plate with no vehicle box
    std::unordered_map<std::string, TimeMs> lastEvent_;  // plate text -> time of its last event
    TimeMs now_ = 0, lastRun_ = 0, lastStats_ = 0;
    int nextFree_ = -1;
    std::vector<PlateBox> found_;  // reused
    int runs_ = 0, reads_ = 0;
    double msTotal_ = 0;
};

}  // namespace cctv
