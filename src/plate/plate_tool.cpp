// cctv_plate: number-plate test tool.
//
//   cctv_plate find <image> [<image> ...]    whole photo: finds the plates, then reads them;
//                                            saves an annotated copy to output/test_plates.jpg
//   cctv_plate read <image> [<image> ...]    picture already cropped to one plate: reads it
#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/log.hpp"
#include "plate/plate.hpp"

using namespace cctv;

namespace {

double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void usage() {
    std::cout << "usage:\n"
                 "  cctv_plate find <photo> [<photo> ...]         find the plates in a whole photo and read them\n"
                 "  cctv_plate read <plate image> [...]           read a picture already cropped to one plate\n"
                 "Settings: config/plate.yaml (or $CCTV_PLATE_CONFIG).\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (argc < 3 || (cmd != "read" && cmd != "find")) {
        usage();
        return 1;
    }
    PlateConfig cfg = loadPlateConfig(plateConfigPath());
    cfg.enabled = true;  // the tool is an explicit request

    int failed = 0;
    if (cmd == "read") {
        const auto reader = PlateReader::create(cfg);
        if (!reader) return 1;
        for (int i = 2; i < argc; ++i) {
            const cv::Mat img = cv::imread(argv[i], cv::IMREAD_COLOR);
            if (img.empty()) {
                LOGE("cannot read image " << argv[i]);
                ++failed;
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const PlateText r = reader->read(img);
            std::cout << argv[i] << "  text=" << (r.text.empty() ? "-" : r.text) << "  conf=" << r.conf << "  mean=" << r.meanConf
                      << "  " << (r.ok ? "OK" : "not sure") << "  " << msSince(t0) << " ms" << std::endl;
        }
        return failed ? 1 : 0;
    }

    const auto engine = PlateEngine::create(cfg);
    if (!engine) return 1;
    std::vector<PlateBox> plates;
    for (int i = 2; i < argc; ++i) {
        cv::Mat img = cv::imread(argv[i], cv::IMREAD_COLOR);
        if (img.empty()) {
            LOGE("cannot read image " << argv[i]);
            ++failed;
            continue;
        }
        plates.clear();
        auto t0 = std::chrono::steady_clock::now();
        engine->detect(img, cv::Rect(0, 0, img.cols, img.rows), plates);
        const double detMs = msSince(t0);
        std::cout << argv[i] << "  " << plates.size() << " plate(s) found, " << detMs << " ms" << std::endl;
        cv::Mat view = img.clone();
        for (const PlateBox& p : plates) {
            t0 = std::chrono::steady_clock::now();
            const PlateText r = engine->read(img, p.box);
            std::cout << "  box x " << int(p.box.x1) << "-" << int(p.box.x2) << ", y " << int(p.box.y1) << "-" << int(p.box.y2)
                      << " (" << int(p.box.width()) << " px wide)  det=" << p.score << "  text=" << (r.text.empty() ? "-" : r.text)
                      << "  conf=" << r.conf << "  " << (r.ok ? "OK" : "not sure") << "  " << msSince(t0) << " ms" << std::endl;
            cv::rectangle(view, p.box.toRect(), cv::Scalar(255, 220, 0), 2);
            cv::putText(view, r.text, {int(p.box.x1), std::max(16, int(p.box.y1) - 6)}, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                        cv::Scalar(255, 220, 0), 2, cv::LINE_AA);
        }
        std::error_code ec;
        std::filesystem::create_directories("output", ec);
        if (cv::imwrite("output/test_plates.jpg", view)) std::cout << "  annotated image: output/test_plates.jpg" << std::endl;
    }
    return failed ? 1 : 0;
}
