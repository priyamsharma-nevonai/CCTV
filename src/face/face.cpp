#include "face/face.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>

#include <opencv2/core/persistence.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

#include "core/log.hpp"

namespace fs = std::filesystem;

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

bool isImage(const fs::path& p) {
    std::string e = p.extension().string();
    for (char& c : e) c = char(std::tolower(static_cast<unsigned char>(c)));
    return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp" || e == ".webp";
}

Severity parseSeverity(const std::string& s) {
    return s == "critical" ? Severity::Critical : s == "high" ? Severity::High : Severity::Info;
}

std::string fmt2(float v) {
    char b[16];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
}

// BGR. Unknown people are purple everywhere (preview and snapshots).
const cv::Scalar kKnown(0, 255, 0), kUnknown(255, 0, 170), kPending(0, 215, 255);

// Frames of unknown_face events wait here for makeFaceSnapshotSink (the Event itself
// carries no frame, so the standard evidence sink does not draw its own green box).
struct FrameStash {
    std::mutex m;
    std::vector<std::pair<std::string, Frame>> items;
    void put(const std::string& id, const Frame& f) {
        std::lock_guard lk(m);
        if (items.size() >= 16) items.erase(items.begin());  // bounded: never pin many frames
        items.emplace_back(id, f);
    }
    Frame take(const std::string& id) {
        std::lock_guard lk(m);
        for (auto it = items.begin(); it != items.end(); ++it)
            if (it->first == id) {
                Frame f = std::move(it->second);
                items.erase(it);
                return f;
            }
        return {};
    }
};
FrameStash& stash() {
    static FrameStash s;
    return s;
}

std::string safeName(std::string s) {
    for (char& c : s)
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_') c = '_';
    return s;
}

constexpr double kLabelFont = 0.45;

// Size of a label (text + padding) so its place can be chosen before it is drawn.
cv::Size labelSize(const std::string& text) {
    int base = 0;
    const cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, kLabelFont, 1, &base);
    return {sz.width + 8, sz.height + 8};
}

// Text on a filled background so it stays readable over any video.
void drawLabel(cv::Mat& img, const std::string& text, const cv::Rect& r, const cv::Scalar& col) {
    cv::rectangle(img, r & cv::Rect(0, 0, img.cols, img.rows), col, cv::FILLED);
    const cv::Scalar ink = col == kUnknown ? cv::Scalar(255, 255, 255) : cv::Scalar(0, 0, 0);
    cv::putText(img, text, {r.x + 4, r.br().y - 5}, cv::FONT_HERSHEY_SIMPLEX, kLabelFont, ink, 1, cv::LINE_AA);
}

}  // namespace

// ---------------------------------------------------------------------------------------
std::string faceConfigPath() {
    const char* env = std::getenv("CCTV_FACE_CONFIG");
    return env && *env ? env : "config/face.yaml";
}

FaceConfig loadFaceConfig(const std::string& path) {
    FaceConfig c;
    std::error_code ec;
    if (!fs::exists(path, ec)) return c;  // no file = feature off
    try {
        cv::FileStorage f(path, cv::FileStorage::READ);
        if (!f.isOpened()) {
            LOGW("face: cannot open " << path << " - face recognition disabled");
            return c;
        }
        const cv::FileNode n = f.root();
        read(n, "enabled", c.enabled);
        read(n, "detector_model", c.detectorModel);
        read(n, "recognizer_model", c.recognizerModel);
        read(n, "gallery_dir", c.galleryDir);
        read(n, "fps", c.fps);
        read(n, "detect_width", c.detectWidth);
        read(n, "det_conf", c.detConf);
        read(n, "min_face_px", c.minFacePx);
        read(n, "detect_upscale", c.detectUpscale);
        read(n, "small_face_px", c.smallFacePx);
        read(n, "small_face_extra", c.smallFaceExtra);
        read(n, "small_face_extra_hits", c.smallFaceExtraHits);
        read(n, "match_threshold", c.matchThreshold);
        read(n, "unknown_threshold", c.unknownThreshold);
        read(n, "match_margin", c.matchMargin);
        read(n, "max_yaw", c.maxYaw);
        read(n, "side_yaw", c.sideYaw);
        read(n, "side_extra", c.sideExtra);
        read(n, "side_extra_hits", c.sideExtraHits);
        read(n, "hold_tracked_s", c.holdTrackedS);
        read(n, "label_hold_s", c.labelHoldS);
        read(n, "verify_grace_s", c.verifyGraceS);
        read(n, "keep_margin", c.keepMargin);
        read(n, "fast_fps", c.fastFps);
        read(n, "clear_margin", c.clearMargin);
        read(n, "demote_misses", c.demoteMisses);
        read(n, "motion_diff", c.motionDiff);
        read(n, "motion_settle_s", c.motionSettleS);
        read(n, "zoom_person_frac", c.zoomPersonFrac);
        read(n, "zoom_max_persons", c.zoomMaxPersons);
        read(n, "unverified_unauthorized", c.unverifiedUnauthorized);
        read(n, "unverified_after_s", c.unverifiedAfterS);
        read(n, "flip_fusion", c.flipFusion);
        read(n, "smoothing", c.smoothing);
        read(n, "min_hits", c.minHits);
        read(n, "unknown_hits", c.unknownHits);
        read(n, "recheck_s", c.recheckS);
        read(n, "max_faces_per_frame", c.maxFacesPerFrame);
        read(n, "recognized_cooldown_s", c.recognizedCooldownS);
        read(n, "unknown_events", c.unknownEvents);
        read(n, "unknown_severity", c.unknownSeverity);
        read(n, "unknown_cooldown_s", c.unknownCooldownS);
        const cv::FileNode cams = n["cameras"];
        if (cams.isSeq())
            for (const auto& e : cams) c.cameras.push_back(std::string(e));
        else if (cams.isString())
            c.cameras.push_back(std::string(cams));
    } catch (const cv::Exception& e) {
        LOGW("face: cannot parse " << path << " (" << e.what() << ") - face recognition disabled");
        return FaceConfig{};
    }
    c.fps = std::clamp(c.fps, 0.2, 60.0);
    c.detectWidth = std::clamp(c.detectWidth, 160, 1920);
    c.minHits = std::max(1, c.minHits);
    c.unknownHits = std::max(1, c.unknownHits);
    c.maxFacesPerFrame = std::max(1, c.maxFacesPerFrame);
    c.unknownThreshold = std::min(c.unknownThreshold, c.matchThreshold);
    c.matchMargin = std::max(0.f, c.matchMargin);
    c.smoothing = std::clamp(c.smoothing, 0.0, 0.9);
    return c;
}

// ---------------------------------------------------------------------------------------
bool FaceIdentity::update(const FaceMatch& m, int minHits, int unknownHits, int demoteMisses) {
    if (m.known) {
        misses_ = 0;
        if (m.name == candidate_) ++candidateHits_;
        else { candidate_ = m.name; candidateHits_ = 1; }
        if (known && m.name == name) {
            sim = m.sim;
            return false;
        }
        // Hysteresis: someone already decided - a stranger, or confirmed under another name -
        // needs twice the evidence to change, so a few borderline looks cannot flip the label.
        if (candidateHits_ < (unknown || known ? minHits * 2 : minHits)) return false;
        known = true;
        unknown = false;
        name = m.name;
        sim = m.sim;
        return true;
    }
    // "Not sure" (bad angle, blur, two people scoring alike) is no evidence either way.
    if (m.uncertain) return false;
    candidate_.clear();
    candidateHits_ = 0;
    ++misses_;
    if (known) {
        // Turned heads and blurry frames never get here (they are skipped or "not sure"), so
        // three clear non-matches in a row mean this is no longer that person.
        if (misses_ < demoteMisses) return false;
        known = false;
        name.clear();
        sim = 0;
    }
    if (!unknown && misses_ >= unknownHits) {
        unknown = true;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------
struct FaceEngine::Impl {
    struct Entry {
        std::string name;
        cv::Mat feat;  // 1x128, L2-normalised
        int level = 0; // 0 = the photo as it is; N = the same photo as a face N px wide looks
        bool side = false;  // a side-view photo: compared with side-view faces only
    };
    FaceConfig cfg;
    cv::Ptr<cv::FaceDetectorYN> det;
    cv::Ptr<cv::FaceRecognizerSF> rec;
    std::vector<Entry> gallery;
    cv::Mat small, raw, aligned, flipped, feat, lowres, degraded, zoom;  // reused

    // Embedding of an already aligned 112x112 face, L2-normalised (empty on failure).
    cv::Mat embedAligned(const cv::Mat& al) {
        rec->feature(al, feat);
        cv::Mat out = feat.clone();  // feature() returns a view of the network's own buffer
        if (cfg.flipFusion) {
            // The mirrored face is the same person: adding its embedding cancels part of
            // the noise from lighting and pose.
            cv::flip(al, flipped, 1);
            rec->feature(flipped, feat);
            out += feat;
        }
        const double n = cv::norm(out);
        if (n < 1e-6) return {};
        out /= n;
        return out;
    }
};

namespace {
// A registered photo is also stored the way the face would look from far away, at these
// face widths (px). A distant face in the video is blurry in the same way, so it matches
// these copies much better than the sharp original (measured: +0.06 to +0.15 similarity
// for faces of 26 px and below).
constexpr int kFarLevels[] = {40, 28, 20};
}  // namespace

std::shared_ptr<FaceEngine> FaceEngine::create(const FaceConfig& cfg) {
    if (!cfg.enabled) return nullptr;
    try {
        auto e = std::make_shared<FaceEngine>(cfg);
        e->loadGallery();
        return e;
    } catch (const std::exception& ex) {
        LOGW("face: recognition disabled - " << ex.what());
        return nullptr;
    }
}

FaceEngine::FaceEngine(const FaceConfig& cfg) : impl_(std::make_unique<Impl>()) {
    auto& I = *impl_;
    I.cfg = cfg;
    for (const std::string* p : {&cfg.detectorModel, &cfg.recognizerModel})
        if (!fs::exists(*p))
            throw std::runtime_error("model not found: " + *p + " (run scripts\\download_face_models.ps1)");
    try {
        I.det = cv::FaceDetectorYN::create(cfg.detectorModel, "", cv::Size(320, 320), cfg.detConf, 0.3f, 500);
        I.rec = cv::FaceRecognizerSF::create(cfg.recognizerModel, "");
    } catch (const cv::Exception& e) {
        throw std::runtime_error(std::string("cannot load face models: ") + e.what());
    }
    LOGI("face: YuNet + SFace loaded (cpu), detect_width=" << cfg.detectWidth << " fps=" << cfg.fps
                                                           << " match_threshold=" << cfg.matchThreshold);
}

FaceEngine::~FaceEngine() = default;

const FaceConfig& FaceEngine::config() const { return impl_->cfg; }

bool FaceEngine::wantsCamera(const std::string& id) const {
    const auto& c = impl_->cfg.cameras;
    return c.empty() || std::find(c.begin(), c.end(), id) != c.end();
}

void FaceEngine::detect(const cv::Mat& bgr, std::vector<FaceBox>& out) {
    auto& I = *impl_;
    out.clear();
    if (bgr.empty()) return;
    // The detector sees a downscaled copy (fast); boxes and landmarks are scaled back so
    // the recogniser can crop the face from the full-resolution frame (accurate).
    // A small frame (640 px webcam) is enlarged instead: the detector then finds faces of
    // about 14 px, which is what makes far-away people detectable at all.
    const float s = std::min(std::max(1.f, I.cfg.detectUpscale),
                             float(I.cfg.detectWidth) / float(std::max(bgr.cols, bgr.rows)));
    const cv::Mat* in = &bgr;
    if (std::abs(s - 1.f) > 0.02f) {
        cv::resize(bgr, I.small, cv::Size(), s, s, s < 1.f ? cv::INTER_AREA : cv::INTER_LINEAR);
        in = &I.small;
    }
    I.det->setInputSize(in->size());
    I.det->detect(*in, I.raw);
    if (I.raw.empty() || I.raw.cols < 15) return;
    const cv::Rect2f bounds(0, 0, float(bgr.cols), float(bgr.rows));
    for (int r = 0; r < I.raw.rows; ++r) {
        FaceBox f;
        f.row = I.raw.row(r).clone();
        if (in != &bgr) {
            cv::Mat geom = f.row.colRange(0, 14);
            geom *= 1.0 / s;
        }
        const float* v = f.row.ptr<float>();
        const cv::Rect2f b = cv::Rect2f(v[0], v[1], v[2], v[3]) & bounds;
        if (b.width < 4 || b.height < 4) continue;
        f.box = {b.x, b.y, b.x + b.width, b.y + b.height};
        f.score = v[14];
        out.push_back(std::move(f));
    }
}

void FaceEngine::detectIn(const cv::Mat& bgr, cv::Rect roi, std::vector<FaceBox>& out) {
    auto& I = *impl_;
    roi &= cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (roi.width < 16 || roi.height < 16) return;
    // Enlarged so that a 12-20 px face becomes 40+ px for the detector. The recogniser
    // still crops from the original frame: enlarging adds no detail, only findability.
    const float z = std::clamp(320.f / float(std::max(roi.width, roi.height)), 1.f, 4.f);
    cv::resize(bgr(roi), I.zoom, cv::Size(), z, z, cv::INTER_CUBIC);
    I.det->setInputSize(I.zoom.size());
    I.det->detect(I.zoom, I.raw);
    if (I.raw.empty() || I.raw.cols < 15) return;
    const cv::Rect2f bounds(0, 0, float(bgr.cols), float(bgr.rows));
    for (int r = 0; r < I.raw.rows; ++r) {
        FaceBox f;
        f.row = I.raw.row(r).clone();
        float* v = f.row.ptr<float>();
        for (int i = 0; i < 14; ++i) v[i] /= z;
        v[0] += float(roi.x);
        v[1] += float(roi.y);
        for (int i = 4; i < 14; ++i) v[i] += float(i % 2 == 0 ? roi.x : roi.y);  // five landmarks (x, y)
        const cv::Rect2f b = cv::Rect2f(v[0], v[1], v[2], v[3]) & bounds;
        if (b.width < 4 || b.height < 4) continue;
        f.box = {b.x, b.y, b.x + b.width, b.y + b.height};
        f.score = v[14];
        out.push_back(std::move(f));
    }
}

cv::Mat FaceEngine::embed(const cv::Mat& bgr, const FaceBox& face) {
    auto& I = *impl_;
    try {
        I.rec->alignCrop(bgr, face.row, I.aligned);
        return I.embedAligned(I.aligned);
    } catch (const cv::Exception& e) {
        LOGD("face: embedding failed: " << e.what());
        return {};
    }
}

FaceMatch FaceEngine::match(const cv::Mat& embedding, float facePx, float probeYaw) const {
    FaceMatch m;
    if (embedding.empty()) return m;
    const FaceConfig& cfg = impl_->cfg;
    if (impl_->gallery.empty()) return m;  // sim 0, not known, not uncertain: a stranger
    // Each person's score is their best photo. The winner must clear the threshold and
    // also beat the runner-up, so a face that looks a bit like two people gets no name.
    m.sim = -1;
    float second = -1;
    std::string secondName;
    for (const auto& e : impl_->gallery) {
        // Low-resolution copies are for faces about that small only: against a large, sharp
        // face they would just add chances for a stranger to score high.
        if (e.level > 0 && (facePx <= 0 || facePx > float(e.level) * 1.6f)) continue;
        // Side-view photos likewise: only a face that is itself turned is compared with them.
        if (e.side && probeYaw < cfg.sideYaw) continue;
        const float sim = float(embedding.dot(e.feat));
        if (sim > m.sim) {
            if (e.name != m.name) { second = m.sim; secondName = m.name; }
            m.sim = sim;
            m.name = e.name;
        } else if (e.name != m.name && sim > second) {
            second = sim;
            secondName = e.name;
        }
    }
    const bool clear = secondName.empty() || m.sim - second >= cfg.matchMargin;
    m.known = m.sim >= cfg.matchThreshold && clear;
    m.uncertain = !m.known && m.sim >= cfg.unknownThreshold;
    return m;
}

float FaceEngine::yaw(const FaceBox& face) {
    if (face.row.empty() || face.row.cols < 14) return 0;
    // YuNet landmarks: right eye, left eye, nose tip, mouth corners (x, y pairs from col 4).
    const float* v = face.row.ptr<float>();
    const cv::Point2f eyeR(v[4], v[5]), eyeL(v[6], v[7]), nose(v[8], v[9]);
    const cv::Point2f axis = eyeL - eyeR;
    const float dist = std::hypot(axis.x, axis.y);
    if (dist < 1.f) return 1.f;
    // Nose offset from the midpoint of the eyes, along the eye line, in eye-distances.
    const cv::Point2f off = nose - (eyeR + eyeL) * 0.5f;
    return std::abs(off.x * axis.x + off.y * axis.y) / (dist * dist) * 2.f;
}

std::size_t FaceEngine::loadGallery() {
    auto& I = *impl_;
    I.gallery.clear();
    std::error_code ec;
    if (!fs::is_directory(I.cfg.galleryDir, ec)) {
        LOGW("face: gallery folder '" << I.cfg.galleryDir << "' not found - every face will show as unknown. "
                                         "Add photos as " << I.cfg.galleryDir << "/<name>/photo.jpg");
        return 0;
    }
    // faces/<name>/*.jpg, plus faces/<name>.jpg for a single photo.
    std::vector<std::pair<std::string, fs::path>> photos;
    for (const auto& d : fs::directory_iterator(I.cfg.galleryDir, ec)) {
        if (d.is_directory()) {
            for (const auto& f : fs::directory_iterator(d.path(), ec))
                if (f.is_regular_file() && isImage(f.path())) photos.emplace_back(d.path().filename().string(), f.path());
        } else if (d.is_regular_file() && isImage(d.path())) {
            photos.emplace_back(d.path().stem().string(), d.path());
        }
    }
    std::sort(photos.begin(), photos.end());

    std::vector<FaceBox> faces;
    for (const auto& [name, path] : photos) {
        cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR);
        if (img.empty()) {
            LOGW("face: cannot read " << path.string());
            continue;
        }
        detect(img, faces);
        if (faces.empty()) {
            // A photo cropped tight to the face: give the detector some margin and retry.
            const int px = img.cols / 2, py = img.rows / 2;
            cv::copyMakeBorder(img, img, py, py, px, px, cv::BORDER_CONSTANT, cv::Scalar(127, 127, 127));
            detect(img, faces);
        }
        if (faces.empty()) {
            LOGW("face: no face found in " << path.string() << " - skipped");
            continue;
        }
        const auto big = std::max_element(faces.begin(), faces.end(),
                                          [](const FaceBox& a, const FaceBox& b) { return a.box.area() < b.box.area(); });
        if (faces.size() > 1)
            LOGW("face: " << faces.size() << " faces in " << path.string() << " - using the largest one");
        // A side-view photo is kept, but marked: it is used only for faces that are turned
        // too (measured on real photos: same person side/side 0.48-0.69, side/front
        // 0.44-0.66, different people 0.00-0.18).
        const bool side = yaw(*big) > 0.85f;
        if (side) LOGI("face: " << path.string() << " is a side view - used for recognising turned heads");
        cv::Mat feat = embed(img, *big);
        if (feat.empty()) continue;
        I.gallery.push_back({name, std::move(feat), 0, side});
        // The same photo as a far-away face: embed() left the aligned crop in I.aligned.
        try {
            const cv::Mat sharp = I.aligned.clone();
            for (const int px : kFarLevels) {
                cv::resize(sharp, I.lowres, cv::Size(px, px), 0, 0, cv::INTER_AREA);
                cv::resize(I.lowres, I.degraded, sharp.size(), 0, 0, cv::INTER_LINEAR);
                cv::Mat far = I.embedAligned(I.degraded);
                if (!far.empty()) I.gallery.push_back({name, std::move(far), px, side});
            }
        } catch (const cv::Exception& e) {
            LOGW("face: low-resolution copies failed for " << path.string() << ": " << e.what());
        }
    }

    const auto ppl = people();
    if (ppl.empty()) {
        LOGW("face: gallery '" << I.cfg.galleryDir << "' has no usable photos - every face will show as unknown");
    } else {
        std::string list;
        for (const auto& [n, k] : ppl) list += (list.empty() ? "" : ", ") + n + " (" + std::to_string(k) + ")";
        LOGI("face: gallery " << ppl.size() << " people, " << embeddings() << " photos: " << list);
    }
    return embeddings();
}

// Photos, not embeddings: the low-resolution copies of a photo are not counted.
std::size_t FaceEngine::embeddings() const {
    std::size_t n = 0;
    for (const auto& e : impl_->gallery) n += e.level == 0;
    return n;
}

std::vector<std::pair<std::string, int>> FaceEngine::people() const {
    std::map<std::string, int> m;
    for (const auto& e : impl_->gallery)
        if (e.level == 0) ++m[e.name];
    return {m.begin(), m.end()};
}

// ---------------------------------------------------------------------------------------
FaceCamera::FaceCamera(std::shared_ptr<FaceEngine> engine, const CameraConfig& cam)
    : engine_(std::move(engine)), cameraId_(cam.id), source_(cam.source) {
    LOGI("face: enabled on camera " << cameraId_);
}

void FaceCamera::process(const Frame& frame, const std::vector<Track>& tracks, int personCls, std::vector<Event>& out) {
    if (!frame) return;
    try {
        run(frame, tracks, personCls, out);
    } catch (const std::exception& e) {
        // Face recognition must never cost a frame of the other analytics.
        LOGE("face: camera " << cameraId_ << ": " << e.what());
    }
}

void FaceCamera::run(const Frame& frame, const std::vector<Track>& tracks, int personCls, std::vector<Event>& out) {
    const FaceConfig& cfg = engine_->config();
    const TimeMs ts = frame.ts;
    now_ = ts;

    // A person stays "seen" while their track is alive, even with the face turned away.
    // How long each person has been followed (for "never verified -> unauthorized"), and
    // where. When the tracker gives a person a new number (it lost them for a moment), the
    // new box sits where the old one was: the person keeps their history and their label
    // instead of starting again as a new, unverified person.
    personCls_ = personCls;
    const auto alive = [&](int id) { return std::any_of(tracks.begin(), tracks.end(), [id](const Track& t) { return t.id == id; }); };
    const auto iou = [](const BoxF& a, const BoxF& b) {
        const float w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1), h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
        if (w <= 0 || h <= 0) return 0.f;
        return w * h / std::max(1.f, a.area() + b.area() - w * h);
    };
    for (const Track& t : tracks) {
        if (t.cls != personCls || t.id <= 0) continue;
        if (!personSince_.count(t.id)) {
            int from = 0;
            // Far people are small and their boxes jitter, so the overlap needed is modest,
            // and a box whose centre lies inside the old one counts as well.
            float best = 0.2f;
            for (const auto& [k, p] : personSince_) {
                if (ts < p.last || ts - p.last > 5000 || alive(k)) continue;
                const cv::Point2f c = t.box.center();
                const bool inside = c.x >= p.box.x1 && c.x <= p.box.x2 && c.y >= p.box.y1 && c.y <= p.box.y2 &&
                                    t.box.area() < 4 * p.box.area() && p.box.area() < 4 * t.box.area();
                const float o = std::max(iou(p.box, t.box), inside ? 0.21f : 0.f);
                if (o > best) { best = o; from = k; }
            }
            PersonSeen seen{ts, ts, t.box, false};
            if (from != 0) {
                const PersonSeen prev = personSince_[from];
                seen.first = prev.first;
                seen.unverified = prev.unverified;
                personSince_.erase(from);
                // The name moves with the box only on a close match, and then it is on
                // probation: this person's face has to confirm it within verifyGraceS, or it
                // is withdrawn. A different person stepping into the place of a registered
                // one must never keep that name. (Only a box that is practically the same
                // one, a moment later, is trusted without that check.)
                const float overlap = iou(prev.box, t.box);
                const TimeMs gap = ts - prev.last;
                if (auto old = states_.find(from); old != states_.end() && !states_.count(t.id)) {
                    if (overlap > 0.3f && gap <= 2000) {
                        State moved = std::move(old->second);
                        states_.erase(old);
                        moved.trackId = t.id;
                        if (!(overlap > 0.6f && gap <= 600)) {
                            moved.inherited = true;
                            moved.verifyBy = ts + TimeMs(cfg.verifyGraceS * 1000);
                            moved.lastRecog = 0;
                        }
                        states_[t.id] = std::move(moved);
                    } else {
                        states_.erase(old);
                    }
                }
            }
            personSince_[t.id] = seen;
            if (from != 0) LOGD("face " << cameraId_ << ": person #" << t.id << " continues #" << from);
            else LOGD("face " << cameraId_ << ": person #" << t.id << " is new");
        }
        PersonSeen& p = personSince_[t.id];
        p.last = ts;
        p.box = t.box;
        // While the camera is moving people get new numbers and faces are blurred, so the
        // "never verified" clock only runs on a steady picture.
        if (!p.unverified && ts - std::max(p.first, lastMotionTs_) >= TimeMs(cfg.unverifiedAfterS * 1000)) p.unverified = true;
    }
    for (auto it = personSince_.begin(); it != personSince_.end();)
        it = std::llabs(ts - it->second.last) > 5000 ? personSince_.erase(it) : std::next(it);

    // A person stays "seen" while their track is alive, even with the face turned away.
    for (const Track& t : tracks)
        if (auto it = states_.find(t.id); it != states_.end()) it->second.lastSeen = ts;
    for (auto it = states_.begin(); it != states_.end();)
        it = std::llabs(ts - it->second.lastSeen) > 5000 ? states_.erase(it) : std::next(it);

    // Probation over without a confirming look: the name is withdrawn.
    for (auto& [k, s] : states_) {
        if (s.verifyBy == 0 || ts <= s.verifyBy) continue;
        if (s.id.known || s.lastKnownTs > 0) LOGD("face " << cameraId_ << " key " << k << ": name not confirmed by the face - withdrawn");
        s.id = FaceIdentity{};
        s.smooth.release();
        s.wasKnown = s.inherited = false;
        s.lastKnownTs = 0;
        s.verifyBy = 0;
        s.odd = 0;
    }

    // While somebody in view is still undecided, look more often: the decision then comes
    // in about half the time. Once everybody has a label, back to the normal, cheaper rate.
    const bool deciding = std::any_of(states_.begin(), states_.end(), [&](const auto& kv) {
        const State& s = kv.second;
        return !s.id.known && !s.id.unknown && ts >= s.faceTs && ts - s.faceTs < 1000 &&
               s.faceBox.width() >= float(cfg.minFacePx);
    });
    const TimeMs interval = TimeMs(1000.0 / (deciding ? std::max(cfg.fps, cfg.fastFps) : cfg.fps));
    if (ts >= lastRun_ && ts - lastRun_ < interval) return;
    lastRun_ = ts;

    const auto t0 = std::chrono::steady_clock::now();
    const cv::Mat& img = *frame.image;

    // Is the camera itself moving? Compare a tiny grey copy of this frame with the last one:
    // a person walking changes a small part of it, a moving camera changes all of it.
    if (cfg.motionDiff > 0) {
        cv::resize(img, thumbDiff_, cv::Size(64, 36), 0, 0, cv::INTER_AREA);
        cv::cvtColor(thumbDiff_, thumb_, cv::COLOR_BGR2GRAY);
        if (prevThumb_.size() == thumb_.size()) {
            cv::absdiff(thumb_, prevThumb_, thumbDiff_);
            const double d = cv::mean(thumbDiff_)[0];
            if (d > cfg.motionDiff) {
                if (ts - lastMotionTs_ > 2000) LOGD("face " << cameraId_ << ": camera movement (" << d << ")");
                lastMotionTs_ = ts;
            }
        }
        cv::swap(thumb_, prevThumb_);
    }
    const bool moving = ts >= lastMotionTs_ && ts - lastMotionTs_ <= TimeMs(cfg.motionSettleS * 1000);

    engine_->detect(img, faces_);

    // Far people: where a small person box has no face yet, look again at its head area,
    // enlarged. This finds faces (also turned ones) that are too small in the full frame.
    if (cfg.zoomPersonFrac > 0) {
        int zoomed = 0;
        for (const Track& t : tracks) {
            if (zoomed >= cfg.zoomMaxPersons) break;
            if (t.cls != personCls || t.id <= 0) continue;
            const BoxF& b = t.box;
            if (b.height() < 24 || b.height() > cfg.zoomPersonFrac * float(img.rows)) continue;
            const bool hasFace = std::any_of(faces_.begin(), faces_.end(), [&](const FaceBox& f) {
                const cv::Point2f c = f.box.center();
                return c.x >= b.x1 && c.x <= b.x2 && c.y >= b.y1 && c.y <= b.y1 + b.height() * 0.6f;
            });
            if (hasFace) continue;
            ++zoomed;
            const float mx = b.width() * 0.15f, my = b.height() * 0.1f;
            const cv::Rect roi(cv::Point(int(b.x1 - mx), int(b.y1 - my)), cv::Point(int(b.x2 + mx), int(b.y1 + b.height() * 0.55f)));
            zoomFaces_.clear();
            engine_->detectIn(img, roi, zoomFaces_);
            for (FaceBox& z : zoomFaces_) {
                const bool dup = std::any_of(faces_.begin(), faces_.end(), [&](const FaceBox& f) {
                    const cv::Point2f d = f.box.center() - z.box.center();
                    return std::hypot(d.x, d.y) < 0.5f * std::max(f.box.width(), z.box.width());
                });
                if (!dup) faces_.push_back(std::move(z));
            }
        }
    }
    // Largest first: if the embedding budget runs out, the small far faces are the ones skipped.
    std::sort(faces_.begin(), faces_.end(), [](const FaceBox& a, const FaceBox& b) { return a.box.area() > b.box.area(); });

    taken_.clear();
    int embedded = 0;
    for (const FaceBox& f : faces_) {
        const int key = keyFor(f, tracks, personCls, ts, taken_);
        if (!states_.count(key)) {
            // New key. If a face was at this spot a moment ago under a key that is now gone
            // (the tracker renumbered the person), carry the identity over instead of
            // starting from "undecided" again.
            int from = 0;
            float bestDist = std::numeric_limits<float>::max();
            for (const auto& [k, o] : states_) {
                if (ts < o.faceTs || ts - o.faceTs > 2000) continue;
                if (std::find(taken_.begin(), taken_.end(), k) != taken_.end()) continue;
                if (k > 0 && std::any_of(tracks.begin(), tracks.end(), [k](const Track& t) { return t.id == k; })) continue;
                const cv::Point2f d = o.faceBox.center() - f.box.center();
                const float dist = std::hypot(d.x, d.y);
                // With the camera moving, everything shifts in the picture: look further.
                if (dist < (moving ? 1.5f : 1.f) * std::max(f.box.width(), o.faceBox.width()) && dist < bestDist) { bestDist = dist; from = k; }
            }
            if (from != 0) {
                State moved = std::move(states_[from]);
                states_.erase(from);
                moved.lastRecog = 0;  // verify on this very pass that it is the same face
                moved.inherited = true;
                moved.verifyBy = ts + TimeMs(cfg.verifyGraceS * 1000);
                states_[key] = std::move(moved);
            }
        }
        taken_.push_back(key);
        State& s = states_[key];
        s.trackId = key > 0 ? key : -1;
        if (s.firstTs == 0) s.firstTs = ts;
        // The face under this key jumped: it may be a different person now (two people close
        // together share or swap a person box). Check who it is right away.
        if (s.faceTs > 0 && !moving) {
            const cv::Point2f d = s.faceBox.center() - f.box.center();
            if (std::hypot(d.x, d.y) > 0.6f * std::max(f.box.width(), s.faceBox.width())) s.lastRecog = 0;
        }
        s.faceBox = f.box;
        s.faceTs = s.lastSeen = ts;
        s.hasBodyAtFace = false;
        if (key > 0)
            for (const Track& t : tracks)
                if (t.id == key) { s.bodyAtFace = t.box; s.hasBodyAtFace = true; break; }

        if (f.box.width() < float(cfg.minFacePx) || f.box.height() < float(cfg.minFacePx)) {
            // Too far to check who this is. A name that has not been confirmed for a few
            // seconds is not shown any longer: AUTHORIZED must always be a verified face.
            // A person the tracker is following is still the same person, so the label is
            // held much longer there (walking away, face getting smaller).
            if (s.id.known && ts - s.lastRecog > (key > 0 ? TimeMs(cfg.holdTrackedS) * 1000 : TimeMs(3000))) {
                s.id = FaceIdentity{};
                s.smooth.release();
            }
            continue;
        }
        const bool settled = s.id.known || s.id.unknown;
        if (s.tried && settled && ts - s.lastRecog < TimeMs(cfg.recheckS * 1000)) continue;
        if (embedded >= cfg.maxFacesPerFrame) continue;
        // A head turned far sideways gives an unreliable embedding: wait for a better view
        // instead of letting it vote for "unknown".
        if (FaceEngine::yaw(f) > cfg.maxYaw) {
            LOGD("face " << cameraId_ << " key " << key << ": skipped, yaw " << FaceEngine::yaw(f));
            continue;
        }

        const cv::Mat feat = engine_->embed(img, f);
        if (feat.empty()) continue;
        ++embedded;
        s.tried = true;
        s.lastRecog = ts;
        // Average this person's embeddings over the last passes: one blurred or shadowed
        // frame then moves the result only a little. A sudden jump means the key now
        // belongs to someone else (tracker id switch), so start again.
        // Identity check: this face must look like the face this key had before. If not, it
        // is another person, so the name and the votes are thrown away, never inherited.
        // (A head that has just turned sideways looks less like its own front view - the same
        // person still scores 0.44+, two different people 0.18 at most - so a lower bar there.)
        const float faceYaw = FaceEngine::yaw(f);
        const bool sideView = faceYaw >= cfg.sideYaw;
        // One odd look alone (motion blur, a hand over the face) proves nothing: it is ignored
        // and the face is checked again on the next pass. Two in a row is another person.
        const bool differs = !s.smooth.empty() && float(feat.dot(s.smooth)) < (sideView ? 0.28f : 0.35f);
        // While the camera moves, an odd look is just blur: not counted as "another person".
        // Either way the clock starts: without a look that agrees again within
        // verifyGraceS the name is withdrawn. A name taken over by position gets no such
        // patience - the first look that disagrees ends it.
        if (!differs) {
            s.verifyBy = 0;
            s.inherited = false;
        }
        // odd keeps the last four looks (one bit each), so two faces taking turns under one
        // key are noticed as well, not only two odd looks in a row.
        s.odd = ((s.odd << 1) | (differs ? 1 : 0)) & 0xF;
        const int oddLooks = (s.odd & 1) + ((s.odd >> 1) & 1) + ((s.odd >> 2) & 1) + ((s.odd >> 3) & 1);
        if (differs && !s.inherited && (moving || oddLooks < 2)) {
            if (s.verifyBy == 0) s.verifyBy = ts + TimeMs(cfg.verifyGraceS * 1000);
            s.lastRecog = 0;
            LOGD("face " << cameraId_ << " key " << key << ": odd look ignored");
            continue;
        }
        if (differs) {
            s.odd = 0;
            s.wasKnown = s.inherited = false;
            s.verifyBy = 0;
            s.lastKnownTs = 0;
            s.id = FaceIdentity{};
            s.smooth.release();
        }
        cv::Mat avg;
        if (s.smooth.empty() || cfg.smoothing <= 0) {
            avg = feat.clone();
        } else {
            avg = s.smooth * cfg.smoothing + feat * (1.0 - cfg.smoothing);
            avg /= std::max(1e-6, cv::norm(avg));
        }
        const float facePx = std::min(f.box.width(), f.box.height());
        FaceMatch m = engine_->match(avg, facePx, faceYaw);
        // A turned head scores less reliably (a stranger can reach 0.40 against a registered
        // person at an angle), so a turned face needs a higher score - rising with the turn
        // up to sideExtra - and more agreeing looks before a name (or "unauthorized") is
        // shown. The same goes for a far-away face: few pixels.
        const bool far = facePx < float(cfg.smallFacePx);
        const float turn = std::min(cfg.sideExtra, 0.2f * std::max(0.f, faceYaw - 0.25f));
        const float gainBar = cfg.matchThreshold + turn + (far ? cfg.smallFaceExtra : 0.f);
        if (m.known && m.sim < gainBar) {
            m.known = false;
            m.uncertain = true;
        }
        // Two thresholds (hysteresis): a person already confirmed under this name keeps it
        // down to gainBar - keepMargin, so a score hovering around the bar cannot switch the
        // label on and off.
        // The same lower bar holds for a name dropped only a moment ago (the label is still
        // held on screen): the person gets it back without having to clear gainBar again.
        const bool recentName = !s.id.known && s.lastKnownTs > 0 && ts >= s.lastKnownTs &&
                                ts - s.lastKnownTs <= TimeMs(cfg.labelHoldS * 1000) && m.name == s.lastKnownName;
        if (!m.known && ((s.id.known && m.name == s.id.name) || recentName) && m.sim >= gainBar - cfg.keepMargin) {
            m.known = true;
            m.uncertain = false;
        }
        const int extraHits = (far ? std::max(0, cfg.smallFaceExtraHits) : 0) + (sideView ? std::max(0, cfg.sideExtraHits) : 0);
        // Camera moving: the frame is blurred. A match still counts; anything else is not
        // evidence and is dropped, together with this frame's blurred embedding.
        if (moving && !m.known) {
            s.lastRecog = 0;
            LOGD("face " << cameraId_ << " key " << key << ": camera moving, look ignored (" << m.sim << ")");
            continue;
        }
        s.smooth = avg;
        LOGD("face " << cameraId_ << " key " << key << ": best " << m.name << " " << m.sim
                     << (m.known ? " match" : m.uncertain ? " not-sure" : " stranger") << ", yaw " << FaceEngine::yaw(f)
                     << ", " << int(f.box.width()) << " px");
        // A very clear look - far above the bar, or nowhere near anybody registered - counts
        // twice, so clear cases are decided in half the looks. Borderline ones still need
        // the full number. (Never used to take a confirmed name away faster.)
        const bool clearMatch = m.known && m.sim >= gainBar + cfg.clearMargin;
        const bool clearStranger = !m.known && !m.uncertain && !s.id.known && m.sim <= cfg.unknownThreshold - cfg.clearMargin;
        const int needHits = cfg.minHits + extraHits, needMisses = cfg.unknownHits + extraHits, demote = std::max(1, cfg.demoteMisses);
        bool changed = s.id.update(m, needHits, needMisses, demote);
        if (clearMatch || clearStranger) changed = s.id.update(m, needHits, needMisses, demote) || changed;
        if (changed) raise(s, f.score, ts, out);
        if (s.id.known) {
            s.wasKnown = true;
            s.lastKnownTs = ts;
            s.lastKnownName = s.id.name;
        } else if (s.id.unknown) {
            s.wasKnown = false;
        }
    }

    ++runs_;
    facesSeen_ += int(faces_.size());
    msTotal_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (lastStats_ == 0) lastStats_ = ts;
    if (ts - lastStats_ >= 30000) {
        int named = 0;
        for (const auto& [k, s] : states_) named += s.id.known ? 1 : 0;
        LOGI("stats face " << cameraId_ << ": " << runs_ << " passes, " << msTotal_ / std::max(1, runs_) << " ms/pass, "
                           << facesSeen_ << " faces, " << named << " named now");
        lastStats_ = ts;
        runs_ = facesSeen_ = 0;
        msTotal_ = 0;
    }
}

// The person track whose head area holds this face, else a stable negative key for a face
// that has no person box (very close to the camera, or the detector missed the body).
int FaceCamera::keyFor(const FaceBox& f, const std::vector<Track>& tracks, int personCls, TimeMs ts,
                       const std::vector<int>& taken) {
    const auto free = [&](int k) { return std::find(taken.begin(), taken.end(), k) == taken.end(); };
    const cv::Point2f c = f.box.center();

    const auto holds = [&](const Track& t) {
        const BoxF b = t.box.expanded(0.05f);
        return c.x >= b.x1 && c.x <= b.x2 && c.y >= b.y1 && c.y <= b.y1 + b.height() * 0.6f && f.box.width() <= b.width();
    };

    int best = 0;
    // 1. Continuity. When people stand close, their boxes overlap and one face lies inside
    //    two boxes. The face stays with the person it belonged to a moment ago (it has
    //    hardly moved), instead of hopping to the other person's box and taking that
    //    person's name with it.
    float nearest = std::numeric_limits<float>::max();
    for (const Track& t : tracks) {
        if (t.cls != personCls || t.id <= 0 || !free(t.id) || !holds(t)) continue;
        const auto it = states_.find(t.id);
        if (it == states_.end() || ts < it->second.faceTs || ts - it->second.faceTs > 1000) continue;
        const cv::Point2f d = it->second.faceBox.center() - c;
        const float dist = std::hypot(d.x, d.y);
        if (dist < 0.7f * std::max(f.box.width(), it->second.faceBox.width()) && dist < nearest) { nearest = dist; best = t.id; }
    }
    if (best > 0) return best;

    // 2. Otherwise the smallest person box that has the face in its head area - but not a
    //    box whose own face was seen somewhere else a moment ago.
    float bestArea = std::numeric_limits<float>::max();
    for (const Track& t : tracks) {
        if (t.cls == personCls && t.id > 0 && free(t.id) && holds(t)) {
            const auto it = states_.find(t.id);
            if (it != states_.end() && ts >= it->second.faceTs && ts - it->second.faceTs <= 600) {
                const cv::Point2f d = it->second.faceBox.center() - c;
                const bool elsewhere = std::hypot(d.x, d.y) > 1.5f * std::max(f.box.width(), it->second.faceBox.width());
                const bool otherFaceThere = std::any_of(faces_.begin(), faces_.end(), [&](const FaceBox& o) {
                    const cv::Point2f e = it->second.faceBox.center() - o.box.center();
                    return &o != &f && std::hypot(e.x, e.y) < 0.7f * std::max(o.box.width(), it->second.faceBox.width());
                });
                if (elsewhere && otherFaceThere) continue;  // that box's own face is still there
            }
        }
        if (t.cls != personCls || t.id <= 0 || !free(t.id)) continue;
        const BoxF b = t.box.expanded(0.05f);
        if (c.x < b.x1 || c.x > b.x2 || c.y < b.y1 || c.y > b.y1 + b.height() * 0.6f) continue;
        if (f.box.width() > b.width()) continue;
        if (b.area() < bestArea) { bestArea = b.area(); best = t.id; }
    }
    if (best > 0) return best;

    float bestDist = std::numeric_limits<float>::max();
    for (const auto& [k, s] : states_) {
        if (k >= 0 || !free(k) || ts - s.faceTs > 1500 || ts < s.faceTs) continue;
        const cv::Point2f d = s.faceBox.center() - c;
        const float dist = std::hypot(d.x, d.y);
        if (dist < std::max(f.box.width(), s.faceBox.width()) && dist < bestDist) { bestDist = dist; best = k; }
    }
    return best < 0 ? best : nextUntracked_--;
}

void FaceCamera::raise(const State& s, float detScore, TimeMs ts, std::vector<Event>& out) {
    const FaceConfig& cfg = engine_->config();
    Event e;
    e.camera_id = cameraId_;
    e.source = source_;
    e.ts = ts;
    e.track_id = s.trackId;
    e.box = s.faceBox;
    if (s.id.known) {
        auto [it, fresh] = lastNameEvent_.try_emplace(s.id.name, ts);
        if (!fresh) {
            if (ts >= it->second && ts - it->second < TimeMs(cfg.recognizedCooldownS * 1000)) return;
            it->second = ts;
        }
        e.type = "face_recognized";
        e.severity = Severity::Info;
        e.confidence = s.id.sim;
        e.detail = "Authorized: " + s.id.name + " (similarity " + fmt2(s.id.sim) + ")";
    } else {
        // Raised even with nobody registered yet; the cooldown keeps the log from flooding.
        if (!cfg.unknownEvents) return;
        if (lastUnknownEvent_ && ts >= lastUnknownEvent_ && ts - lastUnknownEvent_ < TimeMs(cfg.unknownCooldownS * 1000)) return;
        lastUnknownEvent_ = ts;
        e.type = "unknown_face";
        e.severity = parseSeverity(cfg.unknownSeverity);
        e.confidence = detScore;
        e.detail = "Unauthorized: person not registered";
    }
    static std::atomic<std::uint64_t> counter{0};
    e.id = cameraId_ + "-" + std::to_string(ts) + "-f" + std::to_string(++counter);
    out.push_back(std::move(e));
}

void FaceCamera::attachFrame(Event& e, const Frame& frame) {
    if (e.type == "unknown_face") stash().put(e.id, frame);  // snapshot by makeFaceSnapshotSink
    else e.frame = frame;
}

// ---------------------------------------------------------------------------------------
namespace {

class FaceSnapshotSink final : public EventSink {
public:
    explicit FaceSnapshotSink(std::string dir) : dir_(std::move(dir)) {
        std::error_code ec;
        fs::create_directories(fs::path(dir_) / "snapshots", ec);
    }
    void handle(Event& e) override {
        if (e.type != "unknown_face") return;
        const Frame frame = stash().take(e.id);
        if (!frame) return;
        frame.image->copyTo(scratch_);  // draw on a copy: the pooled frame is shared
        cv::rectangle(scratch_, e.box.toRect(), kUnknown, 3);
        cv::putText(scratch_, e.type + " " + e.detail, {12, 32}, cv::FONT_HERSHEY_SIMPLEX, 0.8, kUnknown, 2);
        const fs::path p = fs::path(dir_) / "snapshots" /
                           (safeName(e.camera_id) + "_" + safeName(e.type) + "_" + std::to_string(e.ts) + ".jpg");
        if (cv::imwrite(p.string(), scratch_, {cv::IMWRITE_JPEG_QUALITY, 85})) e.snapshot_path = p.string();
    }

private:
    std::string dir_;
    cv::Mat scratch_;  // reused
};

}  // namespace

std::unique_ptr<EventSink> makeFaceSnapshotSink(const std::string& outputDir) {
    return std::make_unique<FaceSnapshotSink>(outputDir);
}

void FaceCamera::draw(cv::Mat& tile, const std::vector<Track>& tracks, float scale, int ox, int oy) const {
    const auto map = [&](const BoxF& b) {
        return cv::Rect(cv::Point(int(b.x1 * scale) + ox, int(b.y1 * scale) + oy),
                        cv::Point(int(b.x2 * scale) + ox, int(b.y2 * scale) + oy));
    };
    const TimeMs freshMs = TimeMs(1500.0 / engine_->config().fps) + 250;
    const cv::Rect frame(0, 0, tile.cols, tile.rows);

    // One entry per person on screen. Everything is collected first so that all boxes are
    // drawn before any label, and each label can be placed where it covers nothing else.
    struct Item {
        cv::Rect face, body;
        bool faceFresh = false, hasBody = false, settled = false;
        cv::Scalar col;
        std::string text;
    };
    std::vector<Item> items;
    const FaceConfig& cfg = engine_->config();
    const auto unverified = [&](int trackId) {
        if (!cfg.unverifiedUnauthorized) return false;
        const auto p = personSince_.find(trackId);
        return p != personSince_.end() && p->second.unverified;
    };
    // The detector can lose a far person for a frame or two; their label must not blink.
    const auto bodyOf = [&](int trackId, cv::Rect& out) {
        for (const Track& t : tracks)
            if (t.id == trackId) { out = map(t.box); return true; }
        const auto p = personSince_.find(trackId);
        if (p == personSince_.end() || now_ < p->second.last || now_ - p->second.last > 700) return false;
        out = map(p->second.box);
        return true;
    };
    for (const auto& [key, s] : states_) {
        Item it;
        // Steady label: AUTHORIZED is kept for labelHoldS after the last matching look, so a
        // few bad frames cannot flip it to UNAUTHORIZED and back.
        const bool sticky = !s.id.known && s.lastKnownTs > 0 && now_ >= s.lastKnownTs &&
                            now_ - s.lastKnownTs <= TimeMs(cfg.labelHoldS * 1000);
        const bool known = s.id.known || sticky, unknown = s.id.unknown && !sticky;
        it.settled = known || unknown;
        it.col = known ? kKnown : unknown ? kUnknown : kPending;
        it.text = known ? "AUTHORIZED: " + (s.id.known ? s.id.name : s.lastKnownName) : "UNAUTHORIZED";
        it.face = map(s.faceBox);
        if (key > 0) it.hasBody = bodyOf(key, it.body);
        // Faces are looked for a few times a second, the person box on every frame. Between
        // looks the face box moves along with its person, and it is kept through a missed
        // look or two: otherwise it lags behind and blinks.
        bool follows = false;
        if (it.hasBody && s.hasBodyAtFace) {
            const cv::Rect was = map(s.bodyAtFace);
            it.face += cv::Point((it.body.x + it.body.width / 2) - (was.x + was.width / 2), it.body.y - was.y);
            follows = true;
        }
        const TimeMs hold = follows ? std::max(freshMs, TimeMs(1200)) : freshMs;
        it.faceFresh = now_ >= s.faceTs && now_ - s.faceTs <= hold;
        // Face not visible right now (turned away, too far): the tracker is still following
        // the same person, so the status stays on the person box for a while.
        const bool recent = now_ >= s.lastRecog && now_ - s.lastRecog <= TimeMs(cfg.holdTrackedS) * 1000;
        bool shown = it.settled && (it.faceFresh || (it.hasBody && (recent || unknown || sticky)));
        // Followed for a while and the face never matched anybody registered: unauthorized.
        // Not for somebody who was verified earlier and has only turned away since.
        // The same for a face that has no person box (the body detector missed the person).
        const bool faceOnly = !it.hasBody && it.faceFresh && cfg.unverifiedUnauthorized && s.firstTs > 0 &&
                              now_ - s.firstTs >= TimeMs(cfg.unverifiedAfterS * 1000);
        if (!shown && !s.wasKnown && ((it.hasBody && unverified(key)) || faceOnly)) {
            shown = it.settled = true;
            it.col = kUnknown;
            it.text = "UNAUTHORIZED";
        }
        if (shown || (it.faceFresh && !it.settled)) items.push_back(std::move(it));
    }
    // People with no face seen at all (back to the camera, very far).
    for (const auto& [id, seen] : personSince_) {
        if (states_.count(id) || !unverified(id)) continue;
        Item it;
        if (!bodyOf(id, it.body)) continue;
        it.hasBody = it.settled = true;
        it.col = kUnknown;
        it.text = "UNAUTHORIZED";
        items.push_back(std::move(it));
    }
    // Left to right, so labels keep the same places from frame to frame (no flicker).
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return (a.hasBody ? a.body.x : a.face.x) < (b.hasBody ? b.body.x : b.face.x);
    });

    // 1. Boxes. A decided person's body box is repainted in the status colour over the
    //    detector's thin green one, so each person has one colour, not two.
    for (const Item& it : items) {
        if (it.settled && it.hasBody) cv::rectangle(tile, it.body, it.col, 2);
        if (it.faceFresh) cv::rectangle(tile, it.face, it.col, it.settled ? 2 : 1);
    }

    // 2. Labels, one per decided person.
    std::vector<cv::Rect> used;
    used.emplace_back(0, 0, std::min(tile.cols, 320), 24);  // the camera title at the top left of the tile
    static const cv::Size personTag = labelSize("person #0000");  // the detector's own caption
    for (size_t i = 0; i < items.size(); ++i) {
        const Item& it = items[i];
        if (!it.settled) continue;
        cv::Size sz = labelSize(it.text);
        const auto free = [&](const cv::Rect& r) {
            if ((r & frame) != r) return false;
            for (const cv::Rect& u : used)
                if ((r & u).area() > 0) return false;
            for (size_t k = 0; k < items.size(); ++k)  // never cover somebody's face
                if (items[k].faceFresh && (r & items[k].face).area() > 0) return false;
            return true;
        };
        // Preferred places, best first.
        std::vector<cv::Rect> spots;
        if (it.hasBody) {
            // On top of the detector's "person #id" caption, wide enough to hide it: one
            // caption per person instead of two stacked ones.
            spots.emplace_back(it.body.x, it.body.y - sz.height, std::max(sz.width, personTag.width), sz.height);
            spots.emplace_back(it.body.x, it.body.y, sz.width, sz.height);  // just inside the box top
        }
        if (it.faceFresh) {
            spots.emplace_back(it.face.x, it.face.y - sz.height, sz.width, sz.height);  // above the face
            spots.emplace_back(it.face.x, it.face.br().y, sz.width, sz.height);         // below the face
        }
        const cv::Rect anchor = it.faceFresh ? it.face : it.body;
        for (int step = 1; step <= 8; ++step) {  // then keep moving down / up until a gap is found
            spots.emplace_back(anchor.x, anchor.br().y + step * sz.height, sz.width, sz.height);
            spots.emplace_back(anchor.x, anchor.y - (step + 1) * sz.height, sz.width, sz.height);
        }
        cv::Rect place;
        for (cv::Rect r : spots) {
            // Slide sideways into the picture rather than rejecting a spot at the edge.
            r.x = std::clamp(r.x, 0, std::max(0, tile.cols - r.width));
            if (free(r)) { place = r; break; }
        }
        if (place.area() == 0) continue;  // no room anywhere: the coloured box still tells the status
        drawLabel(tile, it.text, place, it.col);
        used.push_back(place);
    }
}

}  // namespace cctv
