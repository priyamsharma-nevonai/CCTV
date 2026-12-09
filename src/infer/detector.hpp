#pragma once
// ONNX Runtime object detector that understands the common open-source output layouts:
//   detr     : RF-DETR / RT-DETR style, outputs boxes [B,Q,4] (cxcywh, 0..1) + logits [B,Q,C]
//   yolo     : YOLOv8 / YOLO11 / YOLO12 (Ultralytics) [B, 4+nc, A]  (or transposed)
//   yolov5   : YOLOv5 / v7 with objectness [B, A, 5+nc]
//   yolo_e2e : NMS-free YOLOv10 / YOLO26 [B, N, 6] = x1,y1,x2,y2,score,class
//
// Memory: the input tensor buffer, letterbox canvas and float scratch are allocated once
// for max_batch and reused for every call; ORT tensors wrap that buffer without copying.
// Output tensors come from ORT's arena allocator, which also recycles memory.

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "config/config.hpp"
#include "core/types.hpp"

namespace cctv {

class Detector {
public:
    // Throws std::runtime_error if the model cannot be loaded on any provider.
    explicit Detector(const ModelConfig& cfg);
    ~Detector();
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    // images: views (may be ROI views into a larger frame). results[i] is cleared and filled
    // in that image's own pixel coordinates. Splits into chunks of maxBatch() internally.
    void detect(const std::vector<cv::Mat>& images, std::vector<std::vector<Detection>>& results);

    int maxBatch() const;
    const std::string& label(int cls) const;
    const std::vector<std::string>& labels() const;
    int classId(const std::string& name) const;  // -1 if unknown
    const std::string& provider() const;
    double lastInferenceMs() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Class-aware greedy NMS, in place. Exposed for tests.
void nms(std::vector<Detection>& dets, float iouThr, int maxDet);

}  // namespace cctv
