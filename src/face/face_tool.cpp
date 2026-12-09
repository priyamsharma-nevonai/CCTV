// cctv_face - enrol people and check face recognition without starting the whole pipeline.
//
//   cctv_face list
//   cctv_face test   <image>            [--out output/test_faces.jpg]
//   cctv_face enroll <name> <source>    [--count 6] [--no-preview]
//
// <source> is a photo, a webcam index ("0"), a video file or a camera URL.
// All commands accept  --config <path>  (default: config/face.yaml).

#include <algorithm>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "core/log.hpp"
#include "face/face.hpp"

namespace fs = std::filesystem;
using namespace cctv;

namespace {

void usage() {
    std::cout << "usage:\n"
                 "  cctv_face list\n"
                 "  cctv_face test   <image> [--out output/test_faces.jpg]\n"
                 "  cctv_face enroll <name> <source> [--count 8] [--no-preview]\n"
                 "      <source>: photo, webcam index (0), video file or camera URL\n"
                 "options: --config <path>   (default config/face.yaml)\n";
}

bool isImagePath(const std::string& p) {
    std::string e = fs::path(p).extension().string();
    for (char& c : e) c = char(std::tolower(static_cast<unsigned char>(c)));
    return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp" || e == ".webp";
}

// The name becomes a folder name: keep it to letters, digits, space, '-' and '_'.
bool validName(const std::string& n) {
    if (n.empty() || n.size() > 64 || n.front() == ' ' || n.back() == ' ') return false;
    return std::all_of(n.begin(), n.end(), [](unsigned char c) { return std::isalnum(c) || c == ' ' || c == '-' || c == '_'; });
}

const FaceBox* largest(const std::vector<FaceBox>& f) {
    if (f.empty()) return nullptr;
    return &*std::max_element(f.begin(), f.end(), [](const FaceBox& a, const FaceBox& b) { return a.box.area() < b.box.area(); });
}

// Face plus a generous margin, so the detector finds it again when the gallery is loaded.
cv::Mat paddedCrop(const cv::Mat& img, const BoxF& box) {
    return img(box.expanded(0.6f).toRect() & cv::Rect(0, 0, img.cols, img.rows)).clone();
}

std::string nextPhotoPath(const fs::path& dir, const std::string& name) {
    for (int i = 1;; ++i) {
        const fs::path p = dir / (name + "_" + std::to_string(i) + ".jpg");
        if (!fs::exists(p)) return p.string();
    }
}

int cmdList(FaceEngine& eng) {
    const auto ppl = eng.people();
    if (ppl.empty()) {
        std::cout << "gallery '" << eng.config().galleryDir << "' is empty\n";
        return 0;
    }
    for (const auto& [name, n] : ppl) std::cout << name << "  " << n << " photo(s)\n";
    return 0;
}

int cmdTest(FaceEngine& eng, const std::string& path, const std::string& outPath) {
    const cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    if (img.empty()) {
        LOGE("cannot read image " << path);
        return 1;
    }
    std::vector<FaceBox> faces;
    const auto t0 = std::chrono::steady_clock::now();
    eng.detect(img, faces);
    const double detMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    LOGI("image " << img.cols << "x" << img.rows << ": " << faces.size() << " face(s), detect " << detMs << " ms");

    cv::Mat out = img.clone();
    for (const auto& f : faces) {
        const auto t1 = std::chrono::steady_clock::now();
        const FaceMatch m = eng.match(eng.embed(img, f), std::min(f.box.width(), f.box.height()), FaceEngine::yaw(f));
        const double recMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        const std::string who = m.known ? m.name : "unknown";
        LOGI("  " << who << "  best=" << (m.name.empty() ? "-" : m.name) << " similarity=" << m.sim << " yaw=" << FaceEngine::yaw(f) << " det=" << f.score
                  << " box=[" << int(f.box.x1) << "," << int(f.box.y1) << "," << int(f.box.x2) << "," << int(f.box.y2)
                  << "] recognise " << recMs << " ms");
        const cv::Scalar col = m.known ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
        cv::rectangle(out, f.box.toRect(), col, 2);
        cv::putText(out, who + " " + std::to_string(m.sim).substr(0, 4), f.box.toRect().tl() + cv::Point(0, -6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, col, 2);
    }
    if (const fs::path dir = fs::path(outPath).parent_path(); !dir.empty()) fs::create_directories(dir);
    if (cv::imwrite(outPath, out)) LOGI("annotated image: " << outPath);
    return 0;
}

int cmdEnroll(FaceEngine& eng, const std::string& name, const std::string& source, int count, bool preview) {
    if (!validName(name)) {
        LOGE("name may only contain letters, digits, spaces, '-' and '_'");
        return 1;
    }
    const fs::path dir = fs::path(eng.config().galleryDir) / name;
    fs::create_directories(dir);
    std::vector<FaceBox> faces;
    int saved = 0;

    if (isImagePath(source)) {
        const cv::Mat img = cv::imread(source, cv::IMREAD_COLOR);
        if (img.empty()) {
            LOGE("cannot read image " << source);
            return 1;
        }
        eng.detect(img, faces);
        const FaceBox* f = largest(faces);
        if (!f) {
            LOGE("no face found in " << source);
            return 1;
        }
        const std::string p = nextPhotoPath(dir, name);
        cv::imwrite(p, paddedCrop(img, f->box));
        LOGI("saved " << p);
        saved = 1;
    } else {
        cv::VideoCapture cap;
        const bool index = !source.empty() && std::all_of(source.begin(), source.end(), [](unsigned char c) { return std::isdigit(c); });
        if (index) cap.open(std::stoi(source));
        else cap.open(source);
        if (!cap.isOpened()) {
            LOGE("cannot open " << source);
            return 1;
        }
        if (index) {  // webcams default to 640x480: ask for HD so the face has more detail
            cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
            cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
        }
        // Small head movements between photos teach the gallery how the person looks from
        // slightly different angles. The last two are real side views: the gallery uses them
        // only for faces that are turned too, so a person is recognised from the side as well.
        static const char* const poses[] = {"look straight at the camera", "look straight at the camera",
                                            "turn your head a little LEFT", "turn your head a little RIGHT",
                                            "lift your chin a little", "lower your chin a little",
                                            "turn your head far LEFT (side view)", "turn your head far RIGHT (side view)"};
        const int nPoses = int(sizeof(poses) / sizeof(poses[0]));
        const auto sidePose = [&](int i) { return i % nPoses >= 6; };
        LOGI("follow the instruction on screen for each photo" << (preview ? " (q / Esc to stop)" : ""));
        const char* win = "cctv_face enroll";
        if (preview) cv::namedWindow(win, cv::WINDOW_NORMAL);
        const auto start = std::chrono::steady_clock::now();
        auto last = start - std::chrono::seconds(10);
        cv::Mat frame, view;
        while (saved < count) {
            const auto now = std::chrono::steady_clock::now();
            if (now - start > std::chrono::seconds(90)) {
                LOGW("timed out after 90 s");
                break;
            }
            if (!cap.read(frame) || frame.empty()) break;  // end of file / stream lost
            eng.detect(frame, faces);
            const FaceBox* f = largest(faces);
            const bool closeEnough = f && f->box.width() >= 100 && f->box.height() >= 100;
            const bool wantSide = sidePose(saved);
            const float fy = f ? FaceEngine::yaw(*f) : 0.f;
            const bool frontal = f && (wantSide ? (fy >= 0.9f && fy <= 2.0f) : fy <= 0.45f);
            const bool good = f && f->score >= (wantSide ? 0.7f : 0.85f) && closeEnough && frontal;
            const char* hint = !f ? "no face" : !closeEnough ? "come closer" : frontal ? poses[saved % nPoses]
                               : !wantSide ? "face the camera more" : fy < 0.9f ? poses[saved % nPoses] : "turn back a little";
            if (good && now - last >= std::chrono::milliseconds(1500)) {
                const std::string p = nextPhotoPath(dir, name);
                cv::imwrite(p, paddedCrop(frame, f->box));
                LOGI("saved " << p);
                ++saved;
                last = now;
            }
            if (preview) {
                frame.copyTo(view);
                if (f) cv::rectangle(view, f->box.toRect(), good ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 215, 255), 2);
                cv::putText(view, name + "  " + std::to_string(saved) + "/" + std::to_string(count), {12, 30},
                            cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
                if (saved < count)
                    cv::putText(view, hint, {12, 64}, cv::FONT_HERSHEY_SIMPLEX, 0.8,
                                good ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 215, 255), 2);
                cv::imshow(win, view);
                const int k = cv::waitKey(1);
                if (k == 'q' || k == 27) break;
            }
        }
        if (preview) cv::destroyAllWindows();
    }

    if (saved == 0) {
        LOGE("nothing enrolled: no clear front-facing face (at least 100 px wide) was seen");
        return 1;
    }
    eng.loadGallery();
    LOGI("enrolled " << saved << " photo(s) for '" << name << "'. Restart cctv_edge to use them.");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string configPath = faceConfigPath(), outPath = "output/test_faces.jpg";
    int count = 8;  // six front / slightly turned photos, then two side views
    bool preview = true;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--config" || a == "-c") && i + 1 < argc) configPath = argv[++i];
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--count" && i + 1 < argc) count = std::max(1, std::atoi(argv[++i]));
        else if (a == "--no-preview") preview = false;
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else args.push_back(a);
    }
    if (args.empty()) { usage(); return 1; }

    try {
        FaceConfig cfg = loadFaceConfig(configPath);
        cfg.enabled = true;  // the tool works even while the pipeline has faces switched off
        FaceEngine eng(cfg);
        const std::string& cmd = args[0];
        if (cmd == "enroll" && args.size() == 3) return cmdEnroll(eng, args[1], args[2], count, preview);
        eng.loadGallery();
        if (cmd == "list" && args.size() == 1) return cmdList(eng);
        if (cmd == "test" && args.size() == 2) return cmdTest(eng, args[1], outPath);
        usage();
        return 1;
    } catch (const std::exception& e) {
        LOGE(e.what());
        return 1;
    }
}
