#include "pipeline/pipeline.hpp"

#include <algorithm>
#include <filesystem>
#include <map>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "adapters/camera_adapter.hpp"
#include "core/log.hpp"
#include "face/face.hpp"
#include "plate/plate.hpp"

namespace cctv {

struct Pipeline::Camera {
    CameraConfig cfg;
    std::unique_ptr<CameraAdapter> adapter;
    LatestSlot<Frame> slot;
    std::shared_ptr<ClipBuffer> clip;
    std::unique_ptr<StreamReader> reader;
    Tracker tracker;
    std::vector<std::unique_ptr<Analytic>> analytics;
    bool wantsFire = false, wantsWeapon = false;
    TimeMs lastFireRun = 0;
    std::unique_ptr<FaceCamera> face;  // null unless config/face.yaml enables faces for this camera
    std::unique_ptr<PlateCamera> plate;  // null unless config/plate.yaml enables plates for this camera

    // per-frame working state (reused)
    Frame frame;
    std::vector<Detection> dets, fire, weapons;
    const std::vector<Track>* tracks = nullptr;  // owned by tracker, valid until next update
    bool fireRan = false, weaponRan = false;
    std::vector<Polygon> ignoreMasks;
    cv::Size maskSize;

    // health
    bool online = false;
    bool offlineReported = false;

    // stats
    std::uint64_t processed = 0, lastProcessed = 0;

    // people counting (written by the inference thread, read by the UI thread)
    bool counting = false;  // has a counting line
    std::atomic<std::uint64_t> peopleIn{0}, peopleOut{0};
    std::atomic<int> peopleNow{0};  // people tracked in the last analysed frame

    // preview tile (written by inference thread, read by UI thread)
    std::mutex tileMutex;
    cv::Mat tile;
    bool tileReady = false;

    Camera(const CameraConfig& c, Notifier* n, TrackerParams tp) : cfg(c), slot(n), tracker(tp) {}
};

Pipeline::Pipeline(AppConfig cfg) : cfg_(std::move(cfg)), rules_(cfg_.rules) {
    // Models (shared across all cameras, loaded once).
    detector_ = std::make_unique<Detector>(cfg_.detector);
    detLabels_ = detector_->labels();
    ids_.person = detector_->classId("person");
    for (const char* v : {"car", "motorcycle", "bus", "truck", "bicycle"})
        if (int id = detector_->classId(v); id >= 0) ids_.vehicles.push_back(id);
    if (ids_.person < 0) LOGW("detector has no 'person' class: person analytics will not fire");

    if (!cfg_.fireSmoke.path.empty()) {
        if (cfg_.fireSmoke.labels.empty()) cfg_.fireSmoke.labels = {"fire", "smoke"};
        fireModel_ = std::make_unique<Detector>(cfg_.fireSmoke);
        fireLabels_ = fireModel_->labels();
        ids_.fire = fireModel_->classId("fire");
        ids_.smoke = fireModel_->classId("smoke");
    }
    if (!cfg_.weapon.path.empty()) {
        if (cfg_.weapon.labels.empty()) cfg_.weapon.labels = {"gun", "knife"};
        weaponModel_ = std::make_unique<Detector>(cfg_.weapon);
        weaponLabels_ = weaponModel_->labels();
    }

    TrackerParams tp;
    tp.highThresh = cfg_.params.trackHigh;
    tp.lowThresh = cfg_.params.trackLow;
    tp.matchIou = cfg_.params.trackMatchIou;
    tp.maxLostMs = TimeMs(cfg_.params.trackLostS * 1000);
    tp.newTrackThresh = std::max(cfg_.params.trackHigh, cfg_.detector.conf);
    // Detector conf is the low-score floor; anything below it never reaches the tracker.
    tp.lowThresh = std::min(tp.lowThresh, cfg_.detector.conf);

    std::map<std::string, std::shared_ptr<ClipBuffer>> clipMap;
    for (const auto& cc : cfg_.cameras) {
        if (!cc.enabled) continue;
        auto cam = std::make_unique<Camera>(cc, &notifier_, tp);
        cam->adapter = makeAdapter(cc);
        cam->analytics = makeAnalytics(cc, cfg_.params, bool(fireModel_), bool(weaponModel_));
        for (const auto& a : cc.analytics) {
            if (a == "fire_smoke" && fireModel_) cam->wantsFire = true;
            if (a == "armed_intruder" && weaponModel_) cam->wantsWeapon = true;
            if (a == "line_cross" && !cc.lines.empty()) cam->counting = true;
        }
        cam->clip = std::make_shared<ClipBuffer>(cfg_.runtime.clipBufferS,
                                                 std::size_t(cfg_.runtime.clipMaxMB) * 1024 * 1024,
                                                 cfg_.runtime.clipWidth);
        clipMap[cc.id] = cam->clip;
        cameras_.push_back(std::move(cam));
    }
    if (cameras_.empty()) throw std::runtime_error("no enabled cameras");

    // Face recognition (optional, config/face.yaml): one shared engine, per-camera state.
    if (auto faces = FaceEngine::create(loadFaceConfig(faceConfigPath())))
        for (auto& cam : cameras_)
            if (faces->wantsCamera(cam->cfg.id)) cam->face = std::make_unique<FaceCamera>(faces, cam->cfg);

    // Number-plate reading (optional, config/plate.yaml): one shared engine, per-camera state.
    if (auto plates = PlateEngine::create(loadPlateConfig(plateConfigPath())))
        for (auto& cam : cameras_)
            if (plates->wantsCamera(cam->cfg.id)) cam->plate = std::make_unique<PlateCamera>(plates, cam->cfg);

    const std::string out = cfg_.runtime.outputDir;
    dispatcher_.addSink(makeConsoleSink());
    dispatcher_.addSink(makeEvidenceSink(out, clipMap, cfg_.runtime.clipPreS, cfg_.runtime.clipPostS, cfg_.runtime.clipFps));
    dispatcher_.addSink(makeFaceSnapshotSink(out));  // purple-box snapshot for unknown_face events
    dispatcher_.addSink(makeJsonlSink(out));  // last, so snapshot/clip paths are filled in

    const int cols = cameras_.size() <= 1 ? 1 : cameras_.size() <= 4 ? 2 : 3;
    tileW_ = std::max(160, cfg_.runtime.previewWidth / cols) & ~1;
    tileH_ = (tileW_ * 9 / 16) & ~1;
}

Pipeline::~Pipeline() { stop(); }

void Pipeline::start() {
    dispatcher_.start();
    for (auto& c : cameras_) {
        // Resolved on every (re)connect on the reader thread; the adapter outlives the reader
        // (declared before it in Camera), and only this reader calls it after start().
        const StreamProfile profile = c->cfg.stream == "main" ? StreamProfile::Main : StreamProfile::Sub;
        auto source = [ad = c->adapter.get(), ch = c->cfg.channel, profile, once = c->cfg.playOnce] {
            StreamSource s;
            s.url = ad->streamUrl(ch, profile);
            s.pace = ad->paceToFps();
            s.once = once;
            return s;
        };
        // A small pool per camera: slot (1) + in-flight inference (1) + pending events.
        auto pool = FramePool::create(6);
        c->reader = std::make_unique<StreamReader>(c->cfg.id, std::move(source), c->cfg.analysisFps, cfg_.runtime.clipFps, pool,
                                                   c->slot, c->clip.get());
        c->reader->start();
        LOGI("camera " << c->cfg.id << " (" << c->cfg.name << ") adapter=" << c->adapter->kind() << " analytics="
                       << c->analytics.size() << (c->wantsFire ? " +fire" : "") << (c->wantsWeapon ? " +weapon" : ""));
    }
    inferThread_ = std::jthread([this](std::stop_token st) { inferenceLoop(st); });
}

void Pipeline::stop() {
    if (inferThread_.joinable()) {
        inferThread_.request_stop();
        notifier_.notify();
        inferThread_.join();
    }
    for (auto& c : cameras_)
        if (c->reader) c->reader->stop();
    dispatcher_.stop();
}

void Pipeline::inferenceLoop(std::stop_token st) {
    std::vector<Camera*> ready;
    std::vector<cv::Mat> batch;            // Mat headers only (views), reused
    std::vector<std::vector<Detection>> results;
    std::vector<Camera*> owners;            // which camera each crop belongs to
    std::vector<cv::Point2f> offsets;       // crop origin per crop
    std::vector<Event> events;
    std::uint64_t seen = 0;
    TimeMs lastHealth = 0, lastStats = nowMs();

    while (!st.stop_requested()) {
        seen = notifier_.waitFor(seen, std::chrono::milliseconds(200));
        const TimeMs now = nowMs();
        if (now - lastHealth >= 1000) { checkHealth(now); lastHealth = now; }
        if (now - lastStats >= 30000) { logStats(now); lastStats = now; }

        // 1. Collect the newest frame of every camera that has one.
        ready.clear();
        for (auto& c : cameras_) {
            if (auto f = c->slot.tryTake()) {
                c->frame = std::move(*f);
                ready.push_back(c.get());
            }
        }
        if (ready.empty()) continue;

        try {
            // 2. Base detector, batched across cameras (doc: one GPU call per model).
            batch.clear();
            for (Camera* c : ready) batch.push_back(*c->frame.image);
            detector_->detect(batch, results);
            for (size_t i = 0; i < ready.size(); ++i) ready[i]->dets.swap(results[i]);

            // 3. Tracking per camera.
            for (Camera* c : ready) {
                c->tracks = &c->tracker.update(c->dets, c->frame.ts);
                c->peopleNow = int(std::count_if(c->tracks->begin(), c->tracks->end(),
                                                 [&](const Track& t) { return t.cls == ids_.person; }));
            }

            // 4. Fire/smoke at its own lower rate, batched.
            batch.clear();
            owners.clear();
            for (Camera* c : ready) {
                c->fireRan = false;
                if (c->wantsFire && c->frame.ts - c->lastFireRun >= TimeMs(1000.0 / std::max(0.5, c->cfg.fireFps))) {
                    batch.push_back(*c->frame.image);
                    owners.push_back(c);
                    c->lastFireRun = c->frame.ts;
                }
            }
            if (!batch.empty()) {
                fireModel_->detect(batch, results);
                for (size_t i = 0; i < owners.size(); ++i) { owners[i]->fire.swap(results[i]); owners[i]->fireRan = true; }
            }

            // 5. Weapons on person crops only (doc: reduces false alarms + compute).
            batch.clear();
            owners.clear();
            offsets.clear();
            for (Camera* c : ready) {
                c->weaponRan = false;
                c->weapons.clear();
                if (!c->wantsWeapon) continue;
                c->weaponRan = true;
                const cv::Mat& img = *c->frame.image;
                const cv::Rect bounds(0, 0, img.cols, img.rows);
                for (const Track& t : *c->tracks) {
                    if (t.cls != ids_.person) continue;
                    // Grown well beyond the body: a bat or rifle held at the side sticks out of
                    // the person box, and cut off it looks like a knife or nothing at all.
                    const cv::Rect r = t.box.expanded(float(std::clamp(cfg_.params.weaponCropExpand, 0.0, 1.0))).toRect() & bounds;
                    // A far person is a few dozen pixels: blown up to the model's 640x640 it
                    // gives guns that are not there. Only people tall enough are checked.
                    if (r.width < 24 || r.height < std::max(24, cfg_.params.weaponMinPersonPx)) continue;
                    batch.push_back(img(r));  // ROI view, no copy
                    owners.push_back(c);
                    offsets.emplace_back(float(r.x), float(r.y));
                }
            }
            if (!batch.empty()) {
                weaponModel_->detect(batch, results);
                for (size_t i = 0; i < owners.size(); ++i)
                    for (Detection d : results[i]) {
                        d.box = d.box.shifted(offsets[i].x, offsets[i].y);
                        owners[i]->weapons.push_back(d);
                    }
            }
            batch.clear();  // drop ROI headers before frames are released

            // 5b. Face recognition at its own lower rate (no-op for cameras without it).
            for (Camera* c : ready) {
                if (!c->face) continue;
                events.clear();
                c->face->process(c->frame, *c->tracks, ids_.person, events);
                for (auto& e : events) {
                    FaceCamera::attachFrame(e, c->frame);
                    dispatcher_.publish(std::move(e));
                }
            }

            // 5c. Number plates at their own lower rate (no-op for cameras without it).
            for (Camera* c : ready) {
                if (!c->plate) continue;
                events.clear();
                c->plate->process(c->frame, *c->tracks, ids_.vehicles, events);
                for (auto& e : events) dispatcher_.publish(std::move(e));
            }

            // 6. Analytics + rules per camera.
            for (Camera* c : ready) {
                const cv::Size sz = c->frame.image->size();
                if (sz != c->maskSize) {
                    c->maskSize = sz;
                    c->ignoreMasks.clear();
                    for (const auto& z : c->cfg.zones)
                        if (z.type == "ignore") c->ignoreMasks.push_back(denormalize(z.points, sz));
                }
                FrameContext ctx;
                ctx.camera = &c->cfg;
                ctx.ts = c->frame.ts;
                ctx.size = sz;
                ctx.tracks = c->tracks;
                ctx.fireSmoke = c->fireRan ? &c->fire : nullptr;
                ctx.weapons = c->weaponRan ? &c->weapons : nullptr;
                ctx.ids = &ids_;
                ctx.labels = &detLabels_;
                ctx.weaponLabels = &weaponLabels_;
                ctx.ignoreMasks = &c->ignoreMasks;

                events.clear();
                for (auto& a : c->analytics) a->update(ctx, events);
                for (auto& e : events) {
                    // Counted before the rules: a cooldown must never lose a person.
                    if (e.type == "person_in" || e.type == "vehicle_entry") ++c->peopleIn;
                    else if (e.type == "person_out" || e.type == "vehicle_exit") ++c->peopleOut;
                    if (!rules_.admit(e)) continue;
                    e.frame = c->frame;  // shares the pooled buffer, no pixel copy
                    dispatcher_.publish(std::move(e));
                }
                // Fire/smoke runs only a few times a second: its last result stays drawn in between (no blinking).
                if (cfg_.runtime.preview) drawTile(*c, *c->frame.image, c->tracker.recent(c->frame.ts, 400), c->wantsFire ? &c->fire : nullptr, ctx.weapons);
                ++c->processed;
                c->frame = {};  // return the buffer to the pool now
            }
        } catch (const std::exception& ex) {
            LOGE("inference loop: " << ex.what());
            for (Camera* c : ready) c->frame = {};
        }
    }
}

void Pipeline::checkHealth(TimeMs now) {
    for (auto& c : cameras_) {
        if (!c->reader) continue;
        const StreamHealth h = c->reader->health();
        if (h.state == StreamState::Ended) continue;  // a video that reached its end is not a dead camera
        const bool fresh = h.lastFrameMs > 0 && now - h.lastFrameMs < TimeMs(cfg_.runtime.offlineAfterS * 1000);
        if (fresh && !c->online) {
            c->online = true;
            if (c->offlineReported) {
                Event e;
                e.type = "camera_online"; e.severity = Severity::Info; e.camera_id = c->cfg.id;
                e.source = c->cfg.source; e.ts = now; e.confidence = 1;
                dispatcher_.publish(std::move(e));
                c->offlineReported = false;
            }
        } else if (!fresh && (c->online || (!c->offlineReported && h.reconnects > 0))) {
            // "camera offline / video loss" so a dead feed is never mistaken for "no fire".
            c->online = false;
            c->offlineReported = true;
            Event e;
            e.type = "camera_offline"; e.severity = Severity::High; e.camera_id = c->cfg.id;
            e.source = c->cfg.source; e.ts = now; e.confidence = 1;
            e.detail = "no frames for " + std::to_string(int(cfg_.runtime.offlineAfterS)) + " s";
            dispatcher_.publish(std::move(e));
        }
    }
}

void Pipeline::logStats(TimeMs) {
    for (auto& c : cameras_) {
        const StreamHealth h = c->reader ? c->reader->health() : StreamHealth{};
        const double fps = double(c->processed - c->lastProcessed) / 30.0;
        c->lastProcessed = c->processed;
        LOGI("stats " << c->cfg.id << ": analysed " << fps << " fps, decoded " << h.framesDecoded << ", published " << h.framesPublished << ", reconnects "
                      << h.reconnects << ", slot drops " << c->slot.dropped() << ", tracks " << c->tracker.liveTracks()
                      << ", clip buffer " << c->clip->frames() << " frames / " << c->clip->bytes() / 1024 << " KB");
    }
    LOGI("stats detector: " << detector_->provider() << " " << detector_->lastInferenceMs() << " ms/batch, event drops "
                            << dispatcher_.dropped());
}

void Pipeline::drawTile(Camera& c, const cv::Mat& frame, const std::vector<Track>& tracks,
                        const std::vector<Detection>* fire, const std::vector<Detection>* weapons) {
    // Fit (letterbox) into the tile: phones are often portrait.
    const float s = std::min(float(tileW_) / frame.cols, float(tileH_) / frame.rows);
    const int w = std::max(1, int(frame.cols * s)), h = std::max(1, int(frame.rows * s));
    const int ox = (tileW_ - w) / 2, oy = (tileH_ - h) / 2;
    auto map = [&](const BoxF& b) {
        return cv::Rect(cv::Point(int(b.x1 * s) + ox, int(b.y1 * s) + oy), cv::Point(int(b.x2 * s) + ox, int(b.y2 * s) + oy));
    };
    auto mapPt = [&](cv::Point2f p) { return cv::Point(int(p.x * w) + ox, int(p.y * h) + oy); };

    std::lock_guard lk(c.tileMutex);
    c.tile.create(tileH_, tileW_, CV_8UC3);
    c.tile.setTo(cv::Scalar(20, 20, 20));
    cv::resize(frame, c.tile(cv::Rect(ox, oy, w, h)), cv::Size(w, h), 0, 0, cv::INTER_AREA);

    // Zone outlines and lines (display only: the analytics use them either way).
    if (cfg_.runtime.previewZones) {
        for (const auto& z : c.cfg.zones) {
            std::vector<cv::Point> pts;
            for (const auto& p : z.points) pts.push_back(mapPt(p));
            const cv::Scalar col = z.type == "restricted" ? cv::Scalar(0, 0, 255) : z.type == "crowd" ? cv::Scalar(255, 160, 0) : cv::Scalar(128, 128, 128);
            cv::polylines(c.tile, pts, true, col, 1);
            cv::putText(c.tile, z.name, pts[0] + cv::Point(3, 14), cv::FONT_HERSHEY_SIMPLEX, 0.45, col, 1);
        }
        for (const auto& l : c.cfg.lines) cv::line(c.tile, mapPt(l.a), mapPt(l.b), cv::Scalar(255, 0, 255), 2);
    }

    for (const Track& t : tracks) {
        const bool person = t.cls == ids_.person;
        const cv::Scalar col = person ? cv::Scalar(0, 220, 0) : cv::Scalar(255, 200, 0);
        cv::rectangle(c.tile, map(t.box), col, 1);
        const std::string lbl = (t.cls >= 0 && t.cls < int(detLabels_.size()) ? detLabels_[t.cls] : "?") + " #" + std::to_string(t.id);
        cv::putText(c.tile, lbl, map(t.box).tl() + cv::Point(0, -3), cv::FONT_HERSHEY_SIMPLEX, 0.4, col, 1);
    }
    if (fire)
        for (const auto& d : *fire) {
            cv::rectangle(c.tile, map(d.box), cv::Scalar(0, 0, 255), 2);
            cv::putText(c.tile, d.cls >= 0 && d.cls < int(fireLabels_.size()) ? fireLabels_[d.cls] : "fire",
                        map(d.box).tl() + cv::Point(0, -3), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 255), 1);
        }
    if (weapons)
        for (const auto& d : *weapons) {
            cv::rectangle(c.tile, map(d.box), cv::Scalar(0, 0, 200), 2);
            cv::putText(c.tile, (d.cls >= 0 && d.cls < int(weaponLabels_.size()) ? weaponLabels_[size_t(d.cls)] : "weapon") +
                                    " " + std::to_string(d.score).substr(0, 4),
                        map(d.box).tl() + cv::Point(0, -3), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 255), 1);
        }
    if (c.face) c.face->draw(c.tile, tracks, s, ox, oy);
    if (c.plate) c.plate->draw(c.tile, s, ox, oy);

    const std::string hdr = c.cfg.name + "  " + std::to_string(tracks.size()) + " objects";
    cv::putText(c.tile, hdr, {6, 18}, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);

    // Crowd alert banner along the bottom while the people count is at the crowd limit.
    if (std::find(c.cfg.analytics.begin(), c.cfg.analytics.end(), "crowd") != c.cfg.analytics.end()) {
        const int n = c.peopleNow.load(), limit = cfg_.params.crowdMinPeople;
        const bool over = n >= limit;
        const std::string txt = over ? "CROWD ALERT: " + std::to_string(n) + " people (limit " + std::to_string(limit) + ")"
                                     : "People: " + std::to_string(n) + " / limit " + std::to_string(limit);
        const double fs = tileW_ >= 900 ? 0.9 : 0.55;
        const int th = tileW_ >= 900 ? 2 : 1, barH = tileW_ >= 900 ? 40 : 26;
        const cv::Rect bar(0, tileH_ - barH, tileW_, barH);
        cv::rectangle(c.tile, bar, over ? cv::Scalar(0, 0, 210) : cv::Scalar(40, 40, 40), cv::FILLED);
        int base = 0;
        const cv::Size ts = cv::getTextSize(txt, cv::FONT_HERSHEY_SIMPLEX, fs, th, &base);
        cv::putText(c.tile, txt, {(tileW_ - ts.width) / 2, bar.y + (barH + ts.height) / 2}, cv::FONT_HERSHEY_SIMPLEX, fs,
                    cv::Scalar(255, 255, 255), th, cv::LINE_AA);
    }

    // Running people count, top right.
    if (c.counting) {
        const std::uint64_t nIn = c.peopleIn.load(), nOut = c.peopleOut.load();
        const std::string parts[3] = {"IN " + std::to_string(nIn), "OUT " + std::to_string(nOut),
                                      "TOTAL " + std::to_string(nIn + nOut)};
        const cv::Scalar cols[3] = {cv::Scalar(0, 220, 0), cv::Scalar(0, 160, 255), cv::Scalar(255, 255, 255)};
        const double fs = tileW_ >= 900 ? 1.0 : 0.55;
        const int th = tileW_ >= 900 ? 2 : 1;
        int base = 0, w = 0, txtH = 0;
        cv::Size sz[3];
        for (int i = 0; i < 3; ++i) {
            sz[i] = cv::getTextSize(parts[i], cv::FONT_HERSHEY_SIMPLEX, fs, th, &base);
            w += sz[i].width;
            txtH = std::max(txtH, sz[i].height);
        }
        const int gap = txtH;
        w += 4 * gap;
        const cv::Rect panel = cv::Rect(std::max(0, tileW_ - w - 6), 6, w, txtH + base + gap) & cv::Rect(0, 0, tileW_, tileH_);
        cv::rectangle(c.tile, panel, cv::Scalar(0, 0, 0), cv::FILLED);
        const int y = panel.y + gap / 2 + txtH;
        int x = panel.x + gap;
        for (int i = 0; i < 3; ++i) {
            cv::putText(c.tile, parts[i], {x, y}, cv::FONT_HERSHEY_SIMPLEX, fs, cols[i], th, cv::LINE_AA);
            x += sz[i].width + gap;
        }
    }
    c.tileReady = true;
}

bool Pipeline::renderPreview(cv::Mat& grid) {
    const int n = int(cameras_.size());
    const int cols = n <= 1 ? 1 : n <= 4 ? 2 : 3;
    const int rows = (n + cols - 1) / cols;
    grid.create(rows * tileH_, cols * tileW_, CV_8UC3);
    grid.setTo(cv::Scalar(0, 0, 0));
    bool any = false;
    for (int i = 0; i < n; ++i) {
        auto& c = *cameras_[size_t(i)];
        const cv::Rect dst((i % cols) * tileW_, (i / cols) * tileH_, tileW_, tileH_);
        std::lock_guard lk(c.tileMutex);
        if (c.tileReady) {
            c.tile.copyTo(grid(dst));
            any = true;
            if (c.reader && c.reader->health().state == StreamState::Ended)
                cv::putText(grid, "VIDEO FINISHED - press q to close", dst.tl() + cv::Point(10, tileH_ - 14),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
        } else {
            const auto h = c.reader ? c.reader->health() : StreamHealth{};
            const char* st = h.state == StreamState::Online ? "waiting for first frame" : "connecting...";
            cv::putText(grid, c.cfg.name + ": " + st, dst.tl() + cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                        cv::Scalar(0, 200, 255), 1);
        }
    }
    return any || n > 0;
}

bool Pipeline::finished() const {
    for (const auto& c : cameras_)
        if (!c->reader || c->reader->health().state != StreamState::Ended) return false;
    return true;
}

int Pipeline::peopleNow() const {
    int n = 0;
    for (const auto& c : cameras_) n += c->peopleNow.load();
    return n;
}

Pipeline::Counts Pipeline::counts() const {
    Counts n;
    for (const auto& c : cameras_) {
        n.in += c->peopleIn.load();
        n.out += c->peopleOut.load();
    }
    return n;
}

}  // namespace cctv
