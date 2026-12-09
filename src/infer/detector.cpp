#include "infer/detector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

#include "core/log.hpp"
#include "infer/labels.hpp"

namespace cctv {
namespace {

Ort::Env& ortEnv() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cctv");
    return env;
}

enum class Fmt { Unknown, Yolo, Yolov5, YoloE2E, Detr };

const char* fmtName(Fmt f) {
    switch (f) {
        case Fmt::Yolo: return "yolo";
        case Fmt::Yolov5: return "yolov5";
        case Fmt::YoloE2E: return "yolo_e2e";
        case Fmt::Detr: return "detr";
        default: return "unknown";
    }
}

std::string shapeStr(const std::vector<int64_t>& s) {
    std::string o = "[";
    for (size_t i = 0; i < s.size(); ++i) o += (i ? "," : "") + std::to_string(s[i]);
    return o + "]";
}

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// Inverse of the preprocessing transform for one image.
struct Xform {
    float padX = 0, padY = 0, invSx = 1, invSy = 1;
    int w = 0, h = 0;
};

}  // namespace

void nms(std::vector<Detection>& dets, float iouThr, int maxDet) {
    std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
    size_t kept = 0;
    for (size_t i = 0; i < dets.size() && int(kept) < maxDet; ++i) {
        bool suppress = false;
        for (size_t k = 0; k < kept; ++k) {
            if (dets[k].cls == dets[i].cls && iou(dets[k].box, dets[i].box) > iouThr) {
                suppress = true;
                break;
            }
        }
        if (!suppress) dets[kept++] = dets[i];
    }
    dets.resize(kept);
}

struct Detector::Impl {
    ModelConfig cfg;
    std::unique_ptr<Ort::Session> session;
    std::string provider;
    std::vector<std::string> inNames, outNames;
    std::vector<const char*> inPtrs, outPtrs;
    std::vector<std::vector<int64_t>> outShapes;
    int inW = 640, inH = 640, batch = 1;
    Fmt fmt = Fmt::Unknown;
    int boxesIdx = 0, logitsIdx = 1, labelOffset = 0;
    bool letterbox = true, imagenet = false;
    std::vector<std::string> labels;
    std::vector<char> keep;  // class allow-list mask
    double lastMs = 0;

    // Reused buffers (sized once).
    std::vector<float> input;
    cv::Mat resized, canvas, f32;
    std::vector<Xform> xf;
    std::vector<float> bestScore;
    std::vector<int> bestCls;

    Ort::SessionOptions makeOptions(const std::string& ep) {
        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (cfg.intraThreads > 0) so.SetIntraOpNumThreads(cfg.intraThreads);
        const std::string dev = std::to_string(cfg.deviceId);
        const auto& api = Ort::GetApi();

        if (ep == "tensorrt") {
            std::filesystem::create_directories(cfg.trtCacheDir);
            OrtTensorRTProviderOptionsV2* trt = nullptr;
            Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&trt));
            std::unique_ptr<OrtTensorRTProviderOptionsV2, decltype(api.ReleaseTensorRTProviderOptions)> guard(
                trt, api.ReleaseTensorRTProviderOptions);
            std::vector<std::string> keys = {"device_id", "trt_fp16_enable", "trt_engine_cache_enable",
                                             "trt_engine_cache_path", "trt_timing_cache_enable"};
            std::vector<std::string> vals = {dev, "1", "1", cfg.trtCacheDir, "1"};
            if (batch > 1 && !inNames.empty()) {
                const std::string dims = "x3x" + std::to_string(inH) + "x" + std::to_string(inW);
                keys.insert(keys.end(), {"trt_profile_min_shapes", "trt_profile_opt_shapes", "trt_profile_max_shapes"});
                vals.insert(vals.end(), {inNames[0] + ":1" + dims, inNames[0] + ":" + std::to_string(batch) + dims,
                                         inNames[0] + ":" + std::to_string(batch) + dims});
            }
            std::vector<const char*> k, v;
            for (size_t i = 0; i < keys.size(); ++i) { k.push_back(keys[i].c_str()); v.push_back(vals[i].c_str()); }
            Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(trt, k.data(), v.data(), k.size()));
            so.AppendExecutionProvider_TensorRT_V2(*trt);
        }
        if (ep == "tensorrt" || ep == "cuda") {
            OrtCUDAProviderOptionsV2* cuda = nullptr;
            Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cuda));
            std::unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)> guard(
                cuda, api.ReleaseCUDAProviderOptions);
            const char* k[] = {"device_id", "cudnn_conv_algo_search", "arena_extend_strategy"};
            const char* v[] = {dev.c_str(), "HEURISTIC", "kSameAsRequested"};
            Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda, k, v, 3));
            so.AppendExecutionProvider_CUDA_V2(*cuda);
        } else if (ep == "dml") {
            so.DisableMemPattern();
            so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            so.AppendExecutionProvider("DML", {});
        }
        return so;
    }

    void load() {
        const std::filesystem::path p(cfg.path);
        if (!std::filesystem::exists(p)) throw std::runtime_error("model not found: " + cfg.path);

        std::vector<std::string> chain;
        if (cfg.provider == "tensorrt") chain = {"tensorrt", "cuda", "cpu"};
        else if (cfg.provider == "cuda") chain = {"cuda", "cpu"};
        else if (cfg.provider == "dml") chain = {"dml", "cpu"};
        else chain = {"cpu"};

        // First pass on CPU options is not needed: shapes come from the model itself. We
        // still need input name/shape for TensorRT profiles, so probe once cheaply.
        {
            Ort::SessionOptions probe;
            probe.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
            Ort::Session s(ortEnv(), p.c_str(), probe);
            readIo(s);
        }
        for (const auto& ep : chain) {
            try {
                Ort::SessionOptions so = makeOptions(ep);
                auto s = std::make_unique<Ort::Session>(ortEnv(), p.c_str(), so);
                // Some providers only fail at the first Run (e.g. CUDA without cuDNN), so
                // validate with a dummy inference before accepting the provider.
                std::vector<float> zeros(size_t(batch) * 3 * inW * inH, 0.f);
                const std::array<int64_t, 4> shape{batch, 3, inH, inW};
                const Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
                Ort::Value in = Ort::Value::CreateTensor<float>(mem, zeros.data(), zeros.size(), shape.data(), 4);
                s->Run(Ort::RunOptions{nullptr}, inPtrs.data(), &in, 1, outPtrs.data(), outPtrs.size());
                session = std::move(s);
                provider = ep;
                break;
            } catch (const Ort::Exception& e) {
                std::string msg = e.what();
                if (msg.find("cudnn") != std::string::npos || msg.find("cuDNN") != std::string::npos)
                    msg = "cuDNN 9 not found (install cuDNN 9 for your CUDA version and add its bin folder to PATH)";
                LOGW("model " << p.filename().string() << ": provider '" << ep << "' unavailable, falling back: " << msg);
            }
        }
        if (!session) throw std::runtime_error("could not create a session for " + cfg.path);
    }

    void readIo(Ort::Session& s) {
        Ort::AllocatorWithDefaultOptions alloc;
        inNames.clear(); outNames.clear(); outShapes.clear();
        if (s.GetInputCount() != 1)
            throw std::runtime_error("expected 1 model input, got " + std::to_string(s.GetInputCount()) +
                                     " (export without the orig_target_sizes input)");
        inNames.push_back(s.GetInputNameAllocated(0, alloc).get());
        auto inInfo = s.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        if (inInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("model input must be float32 (export FP32; FP16 is applied by TensorRT)");
        const auto inShape = inInfo.GetShape();
        if (inShape.size() != 4 || (inShape[1] != 3 && inShape[1] != -1))
            throw std::runtime_error("expected NCHW input with 3 channels, got " + shapeStr(inShape));
        staticBatch = inShape[0] > 0;
        batch = staticBatch ? int(inShape[0]) : std::max(1, cfg.maxBatch);
        inH = inShape[2] > 0 ? int(inShape[2]) : (cfg.inputHeight > 0 ? cfg.inputHeight : 640);
        inW = inShape[3] > 0 ? int(inShape[3]) : (cfg.inputWidth > 0 ? cfg.inputWidth : 640);

        for (size_t i = 0; i < s.GetOutputCount(); ++i) {
            outNames.push_back(s.GetOutputNameAllocated(i, alloc).get());
            outShapes.push_back(s.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
        }
        inPtrs.clear(); outPtrs.clear();
        for (auto& n : inNames) inPtrs.push_back(n.c_str());
        for (auto& n : outNames) outPtrs.push_back(n.c_str());
    }

    void resolveFormat() {
        const int nLabels = int(cfg.labels.size());
        if (cfg.format == "detr") fmt = Fmt::Detr;
        else if (cfg.format == "yolo") fmt = Fmt::Yolo;
        else if (cfg.format == "yolov5") fmt = Fmt::Yolov5;
        else if (cfg.format == "yolo_e2e") fmt = Fmt::YoloE2E;

        if (fmt == Fmt::Unknown) {
            if (outShapes.size() >= 2) fmt = Fmt::Detr;
            else if (outShapes.size() == 1 && outShapes[0].size() == 3) {
                const int64_t d1 = outShapes[0][1], d2 = outShapes[0][2];
                if (d1 > 0 && (d2 < 0 || d1 < d2)) fmt = Fmt::Yolo;  // [B, 4+nc, A]
                else if (d2 == 6 && d1 > 0 && d1 <= 1000 && nLabels != 2) fmt = Fmt::YoloE2E;
                else if (d2 > 0 && nLabels > 0 && d2 == 5 + nLabels) fmt = Fmt::Yolov5;
                else if (d2 == 85 && nLabels == 0) fmt = Fmt::Yolov5;
                else fmt = Fmt::Yolo;
            } else {
                throw std::runtime_error("cannot infer output format; set models.*.format");
            }
        }

        int numClasses = -1;
        if (fmt == Fmt::Detr) {
            // boxes output has last dim 4; the other one is logits.
            boxesIdx = -1; logitsIdx = -1;
            for (size_t i = 0; i < outShapes.size(); ++i) {
                const auto& s = outShapes[i];
                if (s.size() == 3 && s[2] == 4 && boxesIdx < 0) boxesIdx = int(i);
                else if (s.size() == 3 && logitsIdx < 0) logitsIdx = int(i);
            }
            if (boxesIdx < 0 || logitsIdx < 0) throw std::runtime_error("DETR model needs boxes [B,Q,4] + logits [B,Q,C]");
            numClasses = int(outShapes[logitsIdx][2]);
        } else if (outShapes[0].size() == 3) {
            const int64_t d1 = outShapes[0][1], d2 = outShapes[0][2];
            if (fmt == Fmt::Yolo) numClasses = int((d1 > 0 && (d2 < 0 || d1 < d2)) ? d1 - 4 : d2 - 4);
            else if (fmt == Fmt::Yolov5) numClasses = int(d2 - 5);
        }

        // Label table.
        if (!cfg.labels.empty()) {
            labels = cfg.labels;
            if (fmt == Fmt::Detr && numClasses == nLabels + 1) labelOffset = 1;  // slot 0 = background
        } else if (fmt == Fmt::Detr && numClasses == 91) {
            labels = coco91();
        } else {
            labels = coco80();
        }
        if (numClasses > 0 && numClasses - labelOffset != int(labels.size()) && !(fmt == Fmt::Detr && numClasses == 91))
            LOGW("model " << cfg.path << ": " << numClasses << " class outputs but " << labels.size()
                          << " labels - set models.*.labels");

        // Preprocessing defaults per family.
        letterbox = cfg.preprocess == "auto" ? fmt != Fmt::Detr : cfg.preprocess == "letterbox";
        imagenet = cfg.normalize == "auto" ? fmt == Fmt::Detr : cfg.normalize == "imagenet";

        const int tableSize = std::max<int>(int(labels.size()) + labelOffset, std::max(numClasses, 1));
        keep.assign(size_t(tableSize), cfg.classes.empty() ? 1 : 0);
        for (const auto& c : cfg.classes) {
            bool found = false;
            for (size_t i = 0; i < labels.size(); ++i)
                if (labels[i] == c) { keep[i + labelOffset] = 1; found = true; }
            if (!found) LOGW("model " << cfg.path << ": class '" << c << "' not in label table");
        }
    }

    // Letterbox/stretch one image straight into the CHW float tensor slot (no temporaries
    // after the first call: resized/canvas/f32 keep their buffers; split writes in place).
    void preprocess(const cv::Mat& img, float* dst, Xform& t) {
        t.w = img.cols;
        t.h = img.rows;
        if (letterbox) {
            const float s = std::min(float(inW) / img.cols, float(inH) / img.rows);
            const int nw = std::max(1, int(std::round(img.cols * s)));
            const int nh = std::max(1, int(std::round(img.rows * s)));
            t.padX = float((inW - nw) / 2);
            t.padY = float((inH - nh) / 2);
            t.invSx = t.invSy = 1.f / s;
            cv::resize(img, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
            canvas.create(inH, inW, CV_8UC3);
            canvas.setTo(cv::Scalar(114, 114, 114));
            resized.copyTo(canvas(cv::Rect(int(t.padX), int(t.padY), nw, nh)));
        } else {
            t.padX = t.padY = 0;
            t.invSx = float(img.cols) / inW;
            t.invSy = float(img.rows) / inH;
            cv::resize(img, canvas, cv::Size(inW, inH), 0, 0, cv::INTER_LINEAR);
        }
        canvas.convertTo(f32, CV_32FC3, 1.0 / 255.0);
        const size_t plane = size_t(inW) * inH;
        // BGR -> RGB by pointing B at plane 2 and R at plane 0.
        cv::Mat planes[3] = {cv::Mat(inH, inW, CV_32F, dst + 2 * plane), cv::Mat(inH, inW, CV_32F, dst + plane),
                             cv::Mat(inH, inW, CV_32F, dst)};
        cv::split(f32, planes);
        if (imagenet) {
            static const float mean[3] = {0.406f, 0.456f, 0.485f};  // B, G, R order
            static const float stdv[3] = {0.225f, 0.224f, 0.229f};
            for (int c = 0; c < 3; ++c) planes[c].convertTo(planes[c], -1, 1.0 / stdv[c], -mean[c] / stdv[c]);
        }
    }

    void push(std::vector<Detection>& out, const Xform& t, float x1, float y1, float x2, float y2, float score, int cls) {
        Detection d;
        d.box.x1 = std::clamp((x1 - t.padX) * t.invSx, 0.f, float(t.w - 1));
        d.box.y1 = std::clamp((y1 - t.padY) * t.invSy, 0.f, float(t.h - 1));
        d.box.x2 = std::clamp((x2 - t.padX) * t.invSx, 0.f, float(t.w - 1));
        d.box.y2 = std::clamp((y2 - t.padY) * t.invSy, 0.f, float(t.h - 1));
        if (d.box.width() < 2 || d.box.height() < 2) return;
        d.score = score;
        d.cls = cls - labelOffset;
        out.push_back(d);
    }

    bool kept(int c) const { return c >= 0 && c < int(keep.size()) && keep[c]; }

    void decode(std::vector<Ort::Value>& outs, int b, const Xform& t, std::vector<Detection>& res) {
        res.clear();
        const float conf = cfg.conf;
        if (fmt == Fmt::Detr) {
            const auto bs = outs[boxesIdx].GetTensorTypeAndShapeInfo().GetShape();
            const auto ls = outs[logitsIdx].GetTensorTypeAndShapeInfo().GetShape();
            const int64_t Q = bs[1], C = ls[2];
            const float* boxes = outs[boxesIdx].GetTensorData<float>() + b * Q * 4;
            const float* logits = outs[logitsIdx].GetTensorData<float>() + b * Q * C;
            const float logitThr = std::log(conf / (1.f - conf));  // compare before sigmoid
            for (int64_t q = 0; q < Q; ++q) {
                const float* l = logits + q * C;
                int best = -1;
                float bestV = logitThr;
                for (int64_t c = 0; c < C; ++c)
                    if (l[c] > bestV && kept(int(c))) { bestV = l[c]; best = int(c); }
                if (best < 0) continue;
                const float* bx = boxes + q * 4;
                const float cx = bx[0] * inW, cy = bx[1] * inH, w = bx[2] * inW, h = bx[3] * inH;
                push(res, t, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, sigmoid(bestV), best);
            }
            std::sort(res.begin(), res.end(), [](auto& a, auto& b2) { return a.score > b2.score; });
            if (int(res.size()) > cfg.maxDetections) res.resize(size_t(cfg.maxDetections));
            return;
        }

        const auto shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
        const int64_t d1 = shape[1], d2 = shape[2];
        const float* base = outs[0].GetTensorData<float>() + b * d1 * d2;

        if (fmt == Fmt::YoloE2E) {
            for (int64_t i = 0; i < d1; ++i) {
                const float* r = base + i * d2;
                if (r[4] >= conf && kept(int(r[5]))) push(res, t, r[0], r[1], r[2], r[3], r[4], int(r[5]));
            }
            return;
        }
        if (fmt == Fmt::Yolov5) {
            const int nc = int(d2 - 5);
            for (int64_t i = 0; i < d1; ++i) {
                const float* r = base + i * d2;
                if (r[4] < conf) continue;
                int best = -1;
                float bestV = 0;
                for (int c = 0; c < nc; ++c)
                    if (r[5 + c] > bestV && kept(c)) { bestV = r[5 + c]; best = c; }
                const float s = bestV * r[4];
                if (best >= 0 && s >= conf) push(res, t, r[0] - r[2] / 2, r[1] - r[3] / 2, r[0] + r[2] / 2, r[1] + r[3] / 2, s, best);
            }
        } else if (d1 < d2) {
            // Ultralytics [4+nc, A]: iterate class rows (contiguous) -> cache friendly, SIMD friendly.
            const int nc = int(d1 - 4);
            const int64_t A = d2;
            bestScore.assign(size_t(A), 0.f);
            bestCls.assign(size_t(A), -1);
            for (int c = 0; c < nc; ++c) {
                if (!kept(c)) continue;
                const float* row = base + (4 + c) * A;
                for (int64_t a = 0; a < A; ++a)
                    if (row[a] > bestScore[a]) { bestScore[a] = row[a]; bestCls[a] = c; }
            }
            for (int64_t a = 0; a < A; ++a) {
                if (bestCls[a] < 0 || bestScore[a] < conf) continue;
                const float cx = base[a], cy = base[A + a], w = base[2 * A + a], h = base[3 * A + a];
                push(res, t, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, bestScore[a], bestCls[a]);
            }
        } else {
            const int nc = int(d2 - 4);
            for (int64_t i = 0; i < d1; ++i) {
                const float* r = base + i * d2;
                int best = -1;
                float bestV = conf;
                for (int c = 0; c < nc; ++c)
                    if (r[4 + c] >= bestV && kept(c)) { bestV = r[4 + c]; best = c; }
                if (best >= 0) push(res, t, r[0] - r[2] / 2, r[1] - r[3] / 2, r[0] + r[2] / 2, r[1] + r[3] / 2, bestV, best);
            }
        }
        nms(res, cfg.nmsIou, cfg.maxDetections);
    }

    void runChunk(const cv::Mat* imgs, size_t n, std::vector<Detection>* results) {
        const size_t per = size_t(3) * inW * inH;
        for (size_t i = 0; i < n; ++i) preprocess(imgs[i], input.data() + i * per, xf[i]);

        // A static-batch model must always get its full batch; a dynamic one gets exactly n.
        const int64_t runBatch = staticBatch ? batch : int64_t(n);
        if (staticBatch && n < size_t(batch)) std::fill(input.begin() + n * per, input.begin() + batch * per, 0.f);
        const std::array<int64_t, 4> shape{runBatch, 3, inH, inW};
        static const Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value in = Ort::Value::CreateTensor<float>(mem, input.data(), size_t(runBatch) * per, shape.data(), 4);

        const auto t0 = std::chrono::steady_clock::now();
        auto outs = session->Run(Ort::RunOptions{nullptr}, inPtrs.data(), &in, 1, outPtrs.data(), outPtrs.size());
        lastMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        for (size_t i = 0; i < n; ++i) decode(outs, int(i), xf[i], results[i]);
    }

    bool staticBatch = true;
};

Detector::Detector(const ModelConfig& cfg) : impl_(std::make_unique<Impl>()) {
    auto& I = *impl_;
    I.cfg = cfg;
    I.load();
    I.readIo(*I.session);
    I.resolveFormat();
    I.input.assign(size_t(I.batch) * 3 * I.inW * I.inH, 0.f);
    I.xf.resize(size_t(I.batch));

    std::string outs;
    for (size_t i = 0; i < I.outNames.size(); ++i) outs += " " + I.outNames[i] + shapeStr(I.outShapes[i]);
    LOGI("model " << std::filesystem::path(cfg.path).filename().string() << ": provider=" << I.provider
                  << " format=" << fmtName(I.fmt) << " input=" << I.inW << "x" << I.inH << " batch=" << I.batch
                  << (I.staticBatch ? " (static)" : " (dynamic)") << " outputs:" << outs
                  << " labels=" << I.labels.size() << (I.letterbox ? " letterbox" : " stretch")
                  << (I.imagenet ? " imagenet-norm" : ""));
}

Detector::~Detector() = default;

void Detector::detect(const std::vector<cv::Mat>& images, std::vector<std::vector<Detection>>& results) {
    auto& I = *impl_;
    results.resize(images.size());
    const size_t step = size_t(std::max(1, I.batch));
    for (size_t i = 0; i < images.size(); i += step) {
        const size_t n = std::min(step, images.size() - i);
        I.runChunk(images.data() + i, n, results.data() + i);
    }
}

int Detector::maxBatch() const { return impl_->batch; }
const std::string& Detector::label(int cls) const {
    static const std::string unknown = "?";
    return (cls >= 0 && cls < int(impl_->labels.size())) ? impl_->labels[size_t(cls)] : unknown;
}
const std::vector<std::string>& Detector::labels() const { return impl_->labels; }
int Detector::classId(const std::string& name) const {
    for (size_t i = 0; i < impl_->labels.size(); ++i)
        if (impl_->labels[i] == name) return int(i);
    return -1;
}
const std::string& Detector::provider() const { return impl_->provider; }
double Detector::lastInferenceMs() const { return impl_->lastMs; }

}  // namespace cctv
