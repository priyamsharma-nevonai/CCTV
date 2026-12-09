# CCTV Edge AI (C++)

This is the edge-inference service from *AI CCTV Architecture – Existing NVR + Secureye NVR*.
It pulls each camera once, runs the shared base models (batched across cameras), tracks
objects, and runs the analytics. It writes alert events as JSON, with snapshots and
pre/post-event clips.

Language: C++20. Dependencies: OpenCV (decoding, image ops, YAML config) and ONNX Runtime
(inference on TensorRT, CUDA, DirectML or CPU). Nothing else.

```
cameras / NVR / phones
   │  adapters (url | hikvision | dahua | cpplus | secureye template)
   ▼
StreamReader (1 thread/camera)  ── grabs every frame, retrieves only at analysis_fps
   │  LatestSlot (1 frame, overwrite)          └─► ClipBuffer (JPEG ring, 30 s, capped MB)
   ▼
Inference thread ── detector (batched across cameras)
                 ── fire/smoke model (own lower fps, batched)
                 ── weapon model (person crops only, ROI views)
                 ── ByteTrack-style tracker per camera
                 ── analytics per camera ──► RulesEngine (min conf, cooldown)
                                                  ▼
                              EventDispatcher (bounded queue, 1 thread)
                              ├─ console  ├─ snapshot + clip  └─ events-YYYYMMDD.jsonl
```

## Choosing the models

| Base model (doc, Layer 3) | Recommended open model | License | Status here |
|---|---|---|---|
| Person + vehicle + tracker | **RF-DETR Nano/Small** (COCO) + built-in ByteTrack-style tracker | Apache-2.0 | ✅ default |
| Alternative detector | YOLO11 / YOLO26 (Ultralytics) | **AGPL-3.0**: needs the Ultralytics enterprise licence for closed commercial use | ✅ supported format |
| Alternative detector | D-FINE / DEIM / RT-DETRv2 | Apache-2.0 | ✅ DETR format, if exported with one input |
| Fire + smoke | RF-DETR (or YOLO) **fine-tuned** on D-Fire (~21k images, fire/smoke) and then your own footage | Apache-2.0 model; check the dataset's terms | ✅ analytics ready, you train the model |
| Weapon | Same detector fine-tuned on a gun/knife dataset, run on person crops | depends on the dataset | ✅ analytics ready, you train the model |
| Face detect + recognition | YuNet + SFace (OpenCV Zoo), or SCRFD + ArcFace (InsightFace: **pretrained weights are non-commercial**) | MIT / Apache-2.0 | ⏳ Phase 2 |
| Plate detect + OCR | Fine-tuned detector + PaddleOCR (PP-OCR) trained on Indian plates | Apache-2.0 | ⏳ Phase 1 follow-up |

**Why RF-DETR:** it is the most accurate real-time detector under a permissive licence
(Nano/Small/Medium/Base are Apache-2.0; XL/2XL are not). It needs no NMS, transfers well
to new domains when you fine-tune it, and exports cleanly to ONNX/TensorRT. YOLO11/26 are
just as easy to run. Their AGPL licence is the problem for a commercial product, so the
runtime supports them, but the default is RF-DETR.

As the architecture doc says, accuracy on your own site comes mostly from fine-tuning on
1–2 weeks of your own footage, not from which model you pick.

## Windows setup (this PC: VS 2026, CUDA 13.4, RTX 4050)

1. **Dependencies**: OpenCV and ONNX Runtime GPU are downloaded into `third_party/`
   (about 500 MB):

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_deps_windows.ps1
   ```

   The script also installs **cuDNN 9 for CUDA 13** into `third_party\cudnn`. The build
   copies it next to the exe, and cuBLAS and the CUDA runtime come from the CUDA 13
   toolkit on `PATH`. Every provider must pass a test inference at startup, otherwise the
   app logs why and falls back to CPU. Measured on this RTX 4050 laptop with RF-DETR
   Nano: **14 ms/frame on CUDA vs 89 ms on CPU**. Set `provider: "tensorrt"` for the fastest FP16 engine. It needs TensorRT
   installed; the engine is cached in `trt_cache/` after the first run.

2. **Model**:

   ```powershell
   pip install -r scripts\requirements.txt
   python scripts\export_models.py            # -> models\detector.onnx (RF-DETR Nano)
   ```

3. **Build + test**:

   ```powershell
   cmake --preset windows
   cmake --build --preset windows-release
   ctest --preset windows
   ```

4. **Check the model** (runs once on a photo, prints detections and ms/frame, and saves
   `output/test_detections.jpg`):

   ```powershell
   .\build\Release\cctv_edge.exe --test-image some_photo.jpg
   ```

   A local video file also works as a camera `url`. It is played at its real frame rate,
   so you can replay recorded NVR clips to tune zones and thresholds.

5. **Run**:

   ```powershell
   .\build\Release\cctv_edge.exe --config config\cameras.yaml
   ```

## Testing with two phones on the same Wi-Fi

* **Android**: install **IP Webcam**, then tap *Start server*. Use the URL it shows, then
  `http://PHONE_IP:8080/video` (MJPEG) or `rtsp://PHONE_IP:8080/h264_ulaw.sdp` (H.264,
  lower bandwidth).
* **iPhone or Android**: **DroidCam** gives `http://PHONE_IP:4747/video`.
* Put both URLs in `config/cameras.yaml` under `phone1` / `phone2`.
  `--print-urls` shows the URLs the app will use.
* A laptop webcam also works for a quick check: `url: "0"`.
* Keep the phones on the charger, and turn off battery optimisation for the camera app.
* **YouTube** live streams or videos: `pip install yt-dlp`, then use `adapter: "youtube"`
  with the normal YouTube link as `url` (see the `youtube1` example). The app runs yt-dlp
  on every connect, because the stream links it returns expire after about 6 hours.
  Recorded videos play at their own frame rate. Use this for testing only: restreaming
  YouTube is against its terms of service.

To test each analytic: walk into the red *restricted* zone and stay 3 s, which gives
`unauthorized_person`. Cross the magenta line for `person_in`/`person_out`. Show a video of
a fire on a second screen for `fire`, once a fire model is configured.

## Output

```
output/events-20261204.jsonl   one JSON event per line (doc Layer 4 fields)
output/snapshots/*.jpg         annotated frame at the moment of the alert
output/clips/*.avi             pre + post event clip from the in-memory buffer
```

To feed MQTT/Kafka, the dashboard or a siren, add an `EventSink` in `src/events/`. Every
sink gets the same `Event`.

## Memory management

* **Frame pool**: decoded frames come from a recycled `cv::Mat` pool (`FramePool`).
  Once running, decode, resize and inference do no large heap allocations. A frame
  returns to the pool when its last `shared_ptr` owner releases it.
* **No unbounded queues**: camera → inference is a single-slot mailbox. If inference
  is slower, old frames are dropped (and counted), so RAM and latency don't grow.
  The event queue is bounded and drops the oldest event first.
* **Rolling buffer**: the 30 s clip buffer stores downscaled JPEGs, not raw frames
  (≈10–15 MB per camera instead of about 1.2 GB), capped by `clip_max_mb`, with recycled
  byte buffers.
* **Zero-copy inference input**: the tensor buffer is allocated once for `max_batch`.
  Preprocessing writes straight into it (`cv::split` into plane views), and the ORT
  tensor wraps it. Weapon crops are ROI views, not copies.
* **Decode only what you analyse**: every packet is `grab()`bed to keep latency low,
  but colour conversion and copying (`retrieve()`) happen only at `analysis_fps`.
* **RAII everywhere**: `std::jthread` joins on destruction, there is no raw
  `new`/`delete`, and tracker history is a fixed-size ring with no heap.
* **Checking**: the `windows-asan` preset (or `-DCCTV_ENABLE_ASAN=ON` on Linux) builds
  with AddressSanitizer, and `cctv_tests` covers the pool, queues, tracker, geometry,
  rules and clip buffer.

## What is implemented vs. planned

| Detection | State |
|---|---|
| Unauthorized person (zone + schedule + dwell) | ✅ (face whitelist hook is Phase 2) |
| Crowd rush | ✅ |
| Stampede risk (persons/m²) | ✅ needs `calibration` on the camera |
| Fire, Smoke | ✅ logic; needs a fire/smoke ONNX model |
| Armed intruder | ✅ logic; needs a weapon ONNX model |
| Vehicle entry/exit line | ✅ direction; plate OCR still to do |
| Face attendance, masked intruder, ANPR OCR | ⏳ Phase 2 (same `Analytic` interface) |
| ONVIF WS-Discovery / GetStreamUri | ⏳ templates for now (`url_template`) |
| Production decode (DeepStream / NVDEC) | ⏳ OpenCV-FFmpeg is the CPU pilot path the doc allows |

## Deploying on Jetson / Linux

Install OpenCV (with FFmpeg or GStreamer) and the ONNX Runtime GPU build for JetPack,
then:

```bash
cmake --preset linux -DONNXRUNTIME_ROOT=/opt/onnxruntime && cmake --build build -j
```
#   C C T V  
 