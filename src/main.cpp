// cctv_edge – edge AI CCTV analytics (pilot build).
//
//   cctv_edge [--config config/cameras.yaml] [--no-preview] [--print-urls]
//   cctv_edge --config config/video.yaml --video my_video.mp4     (count people in a video file)

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

#include <opencv2/core/utility.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "adapters/camera_adapter.hpp"
#include "config/config.hpp"
#include "core/log.hpp"
#include "pipeline/pipeline.hpp"

namespace {
std::atomic<bool> g_stop{false};
void onSignal(int) { g_stop = true; }

void setEnv(const char* k, const std::string& v) {
#ifdef _WIN32
    _putenv_s(k, v.c_str());
#else
    setenv(k, v.c_str(), 1);
#endif
}
// Runs the detector once on a still image: prints detections + timing, saves an annotated copy.
int runTestImage(const cctv::AppConfig& cfg, const std::string& path) {
    const cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    if (img.empty()) {
        LOGE("cannot read image " << path);
        return 1;
    }
    cctv::Detector det(cfg.detector);
    std::vector<std::vector<cctv::Detection>> res;
    std::vector<cv::Mat> batch{img};
    det.detect(batch, res);  // warm-up (CUDA/TensorRT init)
    constexpr int runs = 20;
    double total = 0;
    for (int i = 0; i < runs; ++i) {
        det.detect(batch, res);
        total += det.lastInferenceMs();
    }
    LOGI("image " << img.cols << "x" << img.rows << ": " << res[0].size() << " detections, " << total / runs
                  << " ms/inference avg on " << det.provider());
    cv::Mat out = img.clone();
    for (const auto& d : res[0]) {
        LOGI("  " << det.label(d.cls) << " " << d.score << " [" << int(d.box.x1) << "," << int(d.box.y1) << ","
                  << int(d.box.x2) << "," << int(d.box.y2) << "]");
        cv::rectangle(out, d.box.toRect(), cv::Scalar(0, 255, 0), 2);
        cv::putText(out, det.label(d.cls) + " " + std::to_string(d.score).substr(0, 4), d.box.toRect().tl() + cv::Point(2, 16),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
    }
    std::filesystem::create_directories(cfg.runtime.outputDir);
    const std::string outPath = (std::filesystem::path(cfg.runtime.outputDir) / "test_detections.jpg").string();
    cv::imwrite(outPath, out);
    LOGI("annotated image: " << outPath);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string configPath = "config/cameras.yaml";
    bool noPreview = false, printUrls = false;
    std::string testImage, video, previewFile;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--config" || a == "-c") && i + 1 < argc) configPath = argv[++i];
        else if (a == "--no-preview") noPreview = true;
        else if (a == "--print-urls") printUrls = true;
        else if (a == "--test-image" && i + 1 < argc) testImage = argv[++i];
        else if (a == "--video" && i + 1 < argc) video = argv[++i];
        else if (a == "--preview-file" && i + 1 < argc) previewFile = argv[++i];  // web interface: preview to a JPEG file
        else if (a == "--help" || a == "-h") {
            std::cout << "usage: cctv_edge [--config path.yaml] [--no-preview] [--print-urls] [--test-image img.jpg]\n"
                         "       cctv_edge --config config/video.yaml --video file.mp4   (played once, IN/OUT totals at the end)\n";
            return 0;
        }
    }

    try {
        cctv::AppConfig cfg = cctv::loadConfig(configPath);
        cctv::log::setLevel(cfg.runtime.logLevel);
        if (noPreview) cfg.runtime.preview = false;
        if (!previewFile.empty()) cfg.runtime.preview = true;  // drawn, but saved to a file, no window

        // --video: the first enabled camera of the config reads this file instead, once.
        if (!video.empty()) {
            if (!std::filesystem::is_regular_file(std::filesystem::path(video))) {
                LOGE("video file not found: " << video);
                return 1;
            }
            bool set = false;
            for (auto& c : cfg.cameras) {
                if (!c.enabled) continue;
                if (set) { c.enabled = false; continue; }  // one video, one tile
                c.adapter = "url";
                c.url = video;
                c.playOnce = true;
                set = true;
            }
            if (!set) {
                LOGE("--video needs a config with one enabled camera (e.g. config/video.yaml)");
                return 1;
            }
        }

        if (printUrls) {
            for (const auto& c : cfg.cameras) {
                auto ad = cctv::makeAdapter(c);
                if (ad->kind() == "youtube") {  // no main/sub; each call runs yt-dlp
                    std::cout << c.id << "  " << ad->streamUrl(c.channel, cctv::StreamProfile::Main) << "\n";
                    continue;
                }
                std::cout << c.id << "  main: " << cctv::redactUrl(ad->streamUrl(c.channel, cctv::StreamProfile::Main))
                          << "\n" << std::string(c.id.size(), ' ')
                          << "  sub:  " << cctv::redactUrl(ad->streamUrl(c.channel, cctv::StreamProfile::Sub)) << "\n";
            }
            return 0;
        }

        if (!testImage.empty()) return runTestImage(cfg, testImage);

        // RTSP over TCP avoids UDP packet loss on Wi-Fi; must be set before any capture opens.
        setEnv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;" + cfg.runtime.rtspTransport);
        cv::setNumThreads(2);  // OpenCV helpers stay light; ORT owns the heavy compute

        std::signal(SIGINT, onSignal);
        std::signal(SIGTERM, onSignal);

        LOGI("loading models...");
        cctv::Pipeline pipeline(cfg);
        pipeline.start();
        LOGI("running - " << (cfg.runtime.preview ? "press q / Esc in the preview window or " : "") << "Ctrl+C to stop");

        if (!previewFile.empty()) {
            // The web interface shows this file: written as a whole and then renamed, so a
            // reader never gets half a picture.
            const std::filesystem::path dst(previewFile), tmp(previewFile + ".tmp");
            cv::Mat grid;
            std::vector<uchar> jpg;
            const auto save = [&] {
                if (!pipeline.renderPreview(grid) || !cv::imencode(".jpg", grid, jpg, {cv::IMWRITE_JPEG_QUALITY, 80})) return;
                {
                    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
                    f.write(reinterpret_cast<const char*>(jpg.data()), std::streamsize(jpg.size()));
                    if (!f) return;
                }
                std::error_code ec;
                std::filesystem::remove(dst, ec);
                std::filesystem::rename(tmp, dst, ec);
            };
            auto lastCrowd = std::chrono::steady_clock::now();
            while (!g_stop && !pipeline.finished()) {
                save();
                // Once a second, for the web interface's crowd graph.
                if (const auto t = std::chrono::steady_clock::now(); t - lastCrowd >= std::chrono::seconds(1)) {
                    lastCrowd = t;
                    LOGI("CROWD people=" << pipeline.peopleNow());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));  // let the last frame be analysed
            save();
        } else if (cfg.runtime.preview) {
            const char* win = "CCTV edge preview";
            cv::namedWindow(win, cv::WINDOW_NORMAL);
            cv::Mat grid;
            while (!g_stop) {
                if (pipeline.renderPreview(grid)) cv::imshow(win, grid);
                const int k = cv::waitKey(40);
                if (k == 'q' || k == 27) break;
                if (cv::getWindowProperty(win, cv::WND_PROP_VISIBLE) < 1) break;
            }
            cv::destroyAllWindows();
        } else {
            while (!g_stop && !pipeline.finished()) std::this_thread::sleep_for(std::chrono::milliseconds(200));
            std::this_thread::sleep_for(std::chrono::milliseconds(500));  // let the last frame be analysed
        }
        if (!video.empty()) {
            const auto n = pipeline.counts();
            LOGI("RESULT  people IN: " << n.in << "   OUT: " << n.out << "   TOTAL: " << n.in + n.out << (pipeline.finished() ? "" : "   (stopped before the end of the video)"));
        }
        LOGI("stopping...");
        pipeline.stop();
    } catch (const std::exception& e) {
        LOGE(e.what());
        return 1;
    }
    return 0;
}
