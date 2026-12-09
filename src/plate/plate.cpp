#include "plate/plate.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

#include "core/log.hpp"

namespace cctv {
namespace fs = std::filesystem;

namespace {

Ort::Env& plateEnv() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cctv_plate");
    return env;
}

template <typename T>
void read(const cv::FileNode& n, const char* key, T& out) {
    const cv::FileNode v = n[key];
    if (!v.empty()) v >> out;
}
void read(const cv::FileNode& n, const char* key, bool& out) {
    const cv::FileNode v = n[key];
    if (!v.empty()) out = int(v) != 0;
}

}  // namespace

std::string plateConfigPath() {
    if (const char* p = std::getenv("CCTV_PLATE_CONFIG"); p && *p) return p;
    return "config/plate.yaml";
}

PlateConfig loadPlateConfig(const std::string& path) {
    PlateConfig c;
    if (!fs::exists(path)) {
        c.enabled = false;
        return c;
    }
    try {
        cv::FileStorage f(path, cv::FileStorage::READ);
        if (!f.isOpened()) throw std::runtime_error("cannot open");
        const cv::FileNode n = f.root();
        read(n, "enabled", c.enabled);
        read(n, "model", c.model);
        read(n, "charset", c.charset);
        read(n, "rgb", c.rgb);
        read(n, "min_conf", c.minConf);
        read(n, "min_chars", c.minChars);
        read(n, "threads", c.threads);
        read(n, "detector_model", c.detectorModel);
        read(n, "cameras", c.cameras);
        read(n, "fps", c.fps);
        read(n, "det_conf", c.detConf);
        read(n, "min_plate_px", c.minPlatePx);
        read(n, "max_vehicles", c.maxVehicles);
        read(n, "full_frame", c.fullFrame);
        read(n, "min_reads", c.minReads);
        read(n, "cooldown_s", c.cooldownS);
        read(n, "severity", c.severity);
    } catch (const std::exception& e) {
        LOGE("plate: bad config " << path << ": " << e.what() << " - plate reading disabled");
        c.enabled = false;
    }
    return c;
}

struct PlateReader::Impl {
    PlateConfig cfg;
    std::unique_ptr<Ort::Session> session;
    std::string inName, outName;
    int inW = 224, inH = 48;
    int64_t steps = 0, classes = 0;
    std::vector<float> input;
    cv::Mat resized, rgb;
};

PlateReader::PlateReader(const PlateConfig& cfg) : impl_(std::make_unique<Impl>()) {
    auto& I = *impl_;
    I.cfg = cfg;
    const fs::path p(cfg.model);
    if (!fs::exists(p)) throw std::runtime_error("model not found: " + cfg.model);

    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    so.SetIntraOpNumThreads(std::max(1, cfg.threads));
    so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    I.session = std::make_unique<Ort::Session>(plateEnv(), p.c_str(), so);

    Ort::AllocatorWithDefaultOptions alloc;
    if (I.session->GetInputCount() != 1 || I.session->GetOutputCount() != 1)
        throw std::runtime_error("expected a model with one input and one output");
    I.inName = I.session->GetInputNameAllocated(0, alloc).get();
    I.outName = I.session->GetOutputNameAllocated(0, alloc).get();
    const auto inShape = I.session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto outShape = I.session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (inShape.size() != 2 || inShape[1] != int64_t(I.inW) * I.inH * 3)
        throw std::runtime_error("unexpected model input (wanted [1, 32256] = 224x48x3)");
    if (outShape.size() != 3) throw std::runtime_error("unexpected model output (wanted [1, positions, classes])");
    I.steps = outShape[1];
    I.classes = outShape[2];
    if (I.classes != int64_t(cfg.charset.size()) + 1)
        throw std::runtime_error("charset has " + std::to_string(cfg.charset.size()) + " characters but the model has " +
                                 std::to_string(I.classes - 1));
    I.input.resize(size_t(I.inW) * I.inH * 3);
    LOGI("plate: OCR model loaded (cpu), " << I.inW << "x" << I.inH << " -> " << I.steps << " positions, "
                                           << cfg.charset.size() << " characters");
}

PlateReader::~PlateReader() = default;

std::shared_ptr<PlateReader> PlateReader::create(const PlateConfig& cfg) {
    if (!cfg.enabled) return nullptr;
    try {
        return std::make_shared<PlateReader>(cfg);
    } catch (const std::exception& e) {
        LOGE("plate: " << e.what() << " - plate reading disabled");
        return nullptr;
    }
}

const PlateConfig& PlateReader::config() const { return impl_->cfg; }

PlateText PlateReader::read(const cv::Mat& plate) {
    auto& I = *impl_;
    PlateText r;
    if (plate.empty() || plate.cols < 8 || plate.rows < 4) return r;
    try {
        // The whole plate is stretched to the model's 224x48 picture.
        cv::resize(plate, I.resized, cv::Size(I.inW, I.inH), 0, 0,
                   plate.cols > I.inW ? cv::INTER_AREA : cv::INTER_LINEAR);
        if (I.resized.channels() == 1) cv::cvtColor(I.resized, I.rgb, cv::COLOR_GRAY2BGR);
        else if (I.resized.channels() == 4) cv::cvtColor(I.resized, I.rgb, cv::COLOR_BGRA2BGR);
        else I.rgb = I.resized;
        if (I.cfg.rgb) cv::cvtColor(I.rgb, I.rgb, cv::COLOR_BGR2RGB);
        const cv::Mat flat(1, I.inW * I.inH * 3, CV_32F, I.input.data());
        I.rgb.reshape(1, 1).convertTo(flat, CV_32F, 1.0 / 255.0);  // rows of R,G,B (or B,G,R) values, 0..1

        static const Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 2> shape{1, int64_t(I.input.size())};
        Ort::Value in = Ort::Value::CreateTensor<float>(mem, I.input.data(), I.input.size(), shape.data(), shape.size());
        const char* inNames[] = {I.inName.c_str()};
        const char* outNames[] = {I.outName.c_str()};
        auto outs = I.session->Run(Ort::RunOptions{nullptr}, inNames, &in, 1, outNames, 1);
        const float* p = outs[0].GetTensorData<float>();

        // CTC greedy decoding: best class per position, merge repeats, drop class 0.
        int prev = -1;
        float lowest = 1, sum = 0;
        for (int64_t t = 0; t < I.steps; ++t, p += I.classes) {
            const int k = int(std::max_element(p, p + I.classes) - p);
            if (k != prev && k > 0) {
                r.text += I.cfg.charset[size_t(k - 1)];
                lowest = std::min(lowest, p[k]);
                sum += p[k];
            }
            prev = k;
        }
        if (!r.text.empty()) {
            r.conf = lowest;
            r.meanConf = sum / float(r.text.size());
            r.ok = int(r.text.size()) >= I.cfg.minChars && r.conf >= I.cfg.minConf;
        }
    } catch (const std::exception& e) {
        LOGW("plate: read failed: " << e.what());
        return {};
    }
    return r;
}

// ---------------------------------------------------------------------------------------
// Plate detector + reader
struct PlateEngine::Impl {
    PlateConfig cfg;
    std::unique_ptr<PlateReader> reader;
    std::unique_ptr<Ort::Session> det;
    std::string inName, outName;
    int size = 384;
    std::vector<float> input;
    cv::Mat canvas, scaled;
};

PlateEngine::PlateEngine(const PlateConfig& cfg) : impl_(std::make_unique<Impl>()) {
    auto& I = *impl_;
    I.cfg = cfg;
    I.reader = std::make_unique<PlateReader>(cfg);

    const fs::path p(cfg.detectorModel);
    if (!fs::exists(p)) throw std::runtime_error("plate detector model not found: " + cfg.detectorModel);
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    so.SetIntraOpNumThreads(std::max(1, cfg.threads));
    so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    I.det = std::make_unique<Ort::Session>(plateEnv(), p.c_str(), so);
    Ort::AllocatorWithDefaultOptions alloc;
    I.inName = I.det->GetInputNameAllocated(0, alloc).get();
    I.outName = I.det->GetOutputNameAllocated(0, alloc).get();
    const auto inShape = I.det->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto outShape = I.det->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (inShape.size() != 4 || inShape[1] != 3 || inShape[2] <= 0 || inShape[2] != inShape[3])
        throw std::runtime_error("unexpected plate detector input (wanted [1,3,S,S])");
    if (outShape.size() != 2 || outShape[1] != 7)
        throw std::runtime_error("unexpected plate detector output (wanted [N,7]: an 'end2end' export)");
    I.size = int(inShape[2]);
    I.input.resize(size_t(3) * I.size * I.size);
    LOGI("plate: detector loaded (cpu), " << I.size << "x" << I.size << ", fps=" << cfg.fps << " det_conf=" << cfg.detConf);
}

PlateEngine::~PlateEngine() = default;

std::shared_ptr<PlateEngine> PlateEngine::create(const PlateConfig& cfg) {
    if (!cfg.enabled) return nullptr;
    try {
        return std::make_shared<PlateEngine>(cfg);
    } catch (const std::exception& e) {
        LOGE("plate: " << e.what() << " - plate reading disabled");
        return nullptr;
    }
}

const PlateConfig& PlateEngine::config() const { return impl_->cfg; }

bool PlateEngine::wantsCamera(const std::string& id) const {
    const auto& c = impl_->cfg.cameras;
    return c.empty() || std::find(c.begin(), c.end(), id) != c.end();
}

void PlateEngine::detect(const cv::Mat& bgr, cv::Rect roi, std::vector<PlateBox>& out) {
    auto& I = *impl_;
    roi &= cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (roi.width < 24 || roi.height < 16) return;
    try {
        // Letterbox: the region keeps its shape, the rest of the square is grey.
        const int S = I.size;
        const float r = std::min(float(S) / float(roi.width), float(S) / float(roi.height));
        const int nw = std::max(1, int(std::lround(roi.width * r))), nh = std::max(1, int(std::lround(roi.height * r)));
        const int px = (S - nw) / 2, py = (S - nh) / 2;
        I.canvas.create(S, S, CV_8UC3);
        I.canvas.setTo(cv::Scalar(114, 114, 114));
        cv::resize(bgr(roi), I.scaled, cv::Size(nw, nh), 0, 0, r < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
        I.scaled.copyTo(I.canvas(cv::Rect(px, py, nw, nh)));
        // BGR bytes -> RGB planes, 0..1
        const size_t plane = size_t(S) * S;
        float* R = I.input.data();
        float* G = R + plane;
        float* B = G + plane;
        for (int y = 0; y < S; ++y) {
            const uchar* row = I.canvas.ptr<uchar>(y);
            for (int x = 0; x < S; ++x, row += 3) {
                const size_t i = size_t(y) * S + x;
                B[i] = row[0] * (1.f / 255.f);
                G[i] = row[1] * (1.f / 255.f);
                R[i] = row[2] * (1.f / 255.f);
            }
        }
        static const Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 4> shape{1, 3, S, S};
        Ort::Value in = Ort::Value::CreateTensor<float>(mem, I.input.data(), I.input.size(), shape.data(), shape.size());
        const char* inNames[] = {I.inName.c_str()};
        const char* outNames[] = {I.outName.c_str()};
        auto outs = I.det->Run(Ort::RunOptions{nullptr}, inNames, &in, 1, outNames, 1);
        const auto sh = outs[0].GetTensorTypeAndShapeInfo().GetShape();
        if (sh.size() != 2 || sh[1] != 7) return;
        const float* p = outs[0].GetTensorData<float>();
        for (int64_t i = 0; i < sh[0]; ++i, p += 7) {  // batch, x1, y1, x2, y2, class, score
            if (p[6] < I.cfg.detConf) continue;
            PlateBox b;
            b.box = {std::clamp((p[1] - px) / r + roi.x, 0.f, float(bgr.cols)), std::clamp((p[2] - py) / r + roi.y, 0.f, float(bgr.rows)),
                     std::clamp((p[3] - px) / r + roi.x, 0.f, float(bgr.cols)), std::clamp((p[4] - py) / r + roi.y, 0.f, float(bgr.rows))};
            b.score = p[6];
            if (b.box.width() < 8 || b.box.height() < 4) continue;
            out.push_back(b);
        }
    } catch (const std::exception& e) {
        LOGW("plate: detection failed: " << e.what());
    }
}

PlateText PlateEngine::read(const cv::Mat& bgr, const BoxF& plate) {
    // A small margin around the box: the detector's box is sometimes a little tight, and a
    // cut-off first or last character is the commonest reading mistake.
    const float mx = plate.width() * 0.03f, my = plate.height() * 0.08f;
    const cv::Rect roi = cv::Rect(cv::Point(int(plate.x1 - mx), int(plate.y1 - my)), cv::Point(int(plate.x2 + mx + 0.5f), int(plate.y2 + my + 0.5f))) &
                         cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (roi.width < 8 || roi.height < 4) return {};
    return impl_->reader->read(bgr(roi));
}

// ---------------------------------------------------------------------------------------
namespace {

const cv::Scalar kPlate(255, 220, 0);  // BGR: light blue, unlike any other box in the preview

Severity plateSeverity(const std::string& s) {
    return s == "critical" ? Severity::Critical : s == "high" ? Severity::High : Severity::Info;
}

std::string fmt2(float v) {
    char b[16];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
}

}  // namespace

PlateCamera::PlateCamera(std::shared_ptr<PlateEngine> engine, const CameraConfig& cam)
    : engine_(std::move(engine)), cameraId_(cam.id), source_(cam.source) {
    LOGI("plate: enabled on camera " << cameraId_);
}

void PlateCamera::process(const Frame& frame, const std::vector<Track>& tracks, const std::vector<int>& vehicleCls,
                          std::vector<Event>& out) {
    if (!frame) return;
    try {
        run(frame, tracks, vehicleCls, out);
    } catch (const std::exception& e) {
        // Plate reading must never cost a frame of the other analytics.
        LOGE("plate: camera " << cameraId_ << ": " << e.what());
    }
}

void PlateCamera::run(const Frame& frame, const std::vector<Track>& tracks, const std::vector<int>& vehicleCls,
                      std::vector<Event>& out) {
    const PlateConfig& cfg = engine_->config();
    const TimeMs ts = frame.ts;
    now_ = ts;
    for (auto it = states_.begin(); it != states_.end();)
        it = std::llabs(ts - it->second.seen) > 5000 ? states_.erase(it) : std::next(it);

    const TimeMs interval = TimeMs(1000.0 / std::max(0.1, cfg.fps));
    if (ts >= lastRun_ && ts - lastRun_ < interval) return;
    lastRun_ = ts;
    const auto t0 = std::chrono::steady_clock::now();
    const cv::Mat& img = *frame.image;

    // One look at a plate: remember where it is, read it, count the vote, report.
    const auto look = [&](int key, const PlateBox& pb) {
        State& s = states_[key];
        s.box = pb.box;
        s.seen = ts;
        if (pb.box.width() < float(cfg.minPlatePx)) return;  // too few pixels per character
        // A plate that has been read the same way several times is settled: it is then
        // re-read once a second only, which keeps the cost down while it stays in view.
        if (!s.text.empty() && s.votes[s.text].first >= 5 && ts - s.lastRead < 1000) return;
        s.lastRead = ts;
        const PlateText r = engine_->read(img, pb.box);
        ++reads_;
        LOGD("plate " << cameraId_ << " key " << key << ": " << (r.text.empty() ? "-" : r.text) << " conf " << r.conf
                      << (r.ok ? "" : " (not sure)") << ", " << int(pb.box.width()) << " px");
        if (!r.ok) return;
        auto& v = s.votes[r.text];
        ++v.first;
        v.second = std::max(v.second, r.conf);
        // The text read most often wins; between equals, the one read with more confidence.
        const std::string* best = nullptr;
        std::pair<int, float> bestVote{0, 0.f};
        for (const auto& [text, vote] : s.votes)
            if (vote > bestVote) { bestVote = vote; best = &text; }
        if (!best || bestVote.first < std::max(1, cfg.minReads)) return;
        s.text = *best;
        s.conf = bestVote.second;
        if (s.text == s.reported) return;
        s.reported = s.text;
        auto [it, fresh] = lastEvent_.try_emplace(s.text, ts);
        if (!fresh) {
            if (ts >= it->second && ts - it->second < TimeMs(cfg.cooldownS) * 1000) return;
            it->second = ts;
        }
        Event e;
        e.camera_id = cameraId_;
        e.source = source_;
        e.ts = ts;
        e.track_id = key > 0 ? key : -1;
        e.box = s.box;
        e.type = "plate_read";
        e.severity = plateSeverity(cfg.severity);
        e.confidence = s.conf;
        e.detail = "Plate: " + s.text + " (confidence " + fmt2(s.conf) + ", read " + std::to_string(bestVote.first) + " times)";
        e.frame = frame;
        static std::atomic<std::uint64_t> counter{0};
        e.id = cameraId_ + "-" + std::to_string(ts) + "-p" + std::to_string(++counter);
        out.push_back(std::move(e));
    };

    // 1. Vehicles, largest first: the plate is looked for inside the vehicle box only, so a
    //    far vehicle's plate is enlarged for the detector.
    std::vector<const Track*> vehicles;
    for (const Track& t : tracks)
        if (t.id > 0 && std::find(vehicleCls.begin(), vehicleCls.end(), t.cls) != vehicleCls.end()) vehicles.push_back(&t);
    std::sort(vehicles.begin(), vehicles.end(), [](const Track* a, const Track* b) { return a->box.area() > b->box.area(); });
    if (int(vehicles.size()) > cfg.maxVehicles) vehicles.resize(size_t(std::max(0, cfg.maxVehicles)));

    std::vector<BoxF> taken;
    for (const Track* t : vehicles) {
        const BoxF b = t->box.expanded(0.05f);
        found_.clear();
        engine_->detect(img, cv::Rect(cv::Point(int(b.x1), int(b.y1)), cv::Point(int(b.x2), int(b.y2))), found_);
        if (found_.empty()) continue;
        const auto best = std::max_element(found_.begin(), found_.end(), [](const PlateBox& a, const PlateBox& c) { return a.score < c.score; });
        taken.push_back(best->box);
        look(t->id, *best);
    }

    // 2. The whole frame: plates with no vehicle box (a close-up, or a vehicle the detector
    //    missed). A plate already handled above is skipped. To keep the cost down this
    //    look is skipped while every vehicle in view already has its plate.
    if (cfg.fullFrame && (vehicles.empty() || taken.size() < vehicles.size())) {
        found_.clear();
        engine_->detect(img, cv::Rect(0, 0, img.cols, img.rows), found_);
        for (const PlateBox& pb : found_) {
            const cv::Point2f c = pb.box.center();
            const bool dup = std::any_of(taken.begin(), taken.end(), [&](const BoxF& o) {
                return c.x >= o.x1 && c.x <= o.x2 && c.y >= o.y1 && c.y <= o.y2;
            });
            if (dup) continue;
            // Belongs to a vehicle whose own crop found nothing this time?
            int key = 0;
            for (const Track* t : vehicles)
                if (c.x >= t->box.x1 && c.x <= t->box.x2 && c.y >= t->box.y1 && c.y <= t->box.y2 &&
                    std::none_of(taken.begin(), taken.end(), [&](const BoxF& o) {
                        const cv::Point2f oc = o.center();
                        return oc.x >= t->box.x1 && oc.x <= t->box.x2 && oc.y >= t->box.y1 && oc.y <= t->box.y2;
                    })) {
                    key = t->id;
                    break;
                }
            if (key == 0) {  // the same loose plate as a moment ago (it has hardly moved)?
                float nearest = std::numeric_limits<float>::max();
                for (const auto& [k, s] : states_) {
                    if (k >= 0 || ts - s.seen > 2000 || s.seen == ts) continue;
                    const cv::Point2f d = s.box.center() - c;
                    const float dist = std::hypot(d.x, d.y);
                    if (dist < std::max(pb.box.width(), s.box.width()) && dist < nearest) { nearest = dist; key = k; }
                }
                if (key == 0) key = nextFree_--;
            }
            taken.push_back(pb.box);
            look(key, pb);
        }
    }

    ++runs_;
    msTotal_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (lastStats_ == 0) lastStats_ = ts;
    if (ts - lastStats_ >= 30000) {
        LOGI("stats plate " << cameraId_ << ": " << runs_ << " passes, " << msTotal_ / std::max(1, runs_) << " ms/pass, "
                            << reads_ << " reads");
        lastStats_ = ts;
        runs_ = reads_ = 0;
        msTotal_ = 0;
    }
}

void PlateCamera::draw(cv::Mat& tile, float scale, int ox, int oy) const {
    const TimeMs freshMs = TimeMs(1500.0 / std::max(0.1, engine_->config().fps)) + 300;
    for (const auto& [key, s] : states_) {
        if (now_ < s.seen || now_ - s.seen > freshMs) continue;
        const cv::Rect r(cv::Point(int(s.box.x1 * scale) + ox, int(s.box.y1 * scale) + oy),
                         cv::Point(int(s.box.x2 * scale) + ox, int(s.box.y2 * scale) + oy));
        cv::rectangle(tile, r, kPlate, 2);
        if (s.text.empty()) continue;
        int base = 0;
        const cv::Size sz = cv::getTextSize(s.text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &base);
        // Above the plate; below it when there is no room at the top of the picture.
        int y = r.y - 6;
        if (y - sz.height < 2) y = r.br().y + sz.height + 6;
        const int x = std::clamp(r.x, 0, std::max(0, tile.cols - sz.width - 6));
        cv::rectangle(tile, cv::Rect(x, y - sz.height - 4, sz.width + 6, sz.height + base + 6) & cv::Rect(0, 0, tile.cols, tile.rows), kPlate, cv::FILLED);
        cv::putText(tile, s.text, {x + 3, y}, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
    }
}

}  // namespace cctv
