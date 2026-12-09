# Face detection + recognition

Adds the "Face detect + recognition" base model from the architecture doc: **YuNet** finds
faces, **SFace** identifies them (both from OpenCV Zoo, MIT / Apache-2.0). They run on the
CPU through the OpenCV that the project already uses, so there is no new dependency.

The feature is optional. With `config\face.yaml` deleted or `enabled: 0`, the app behaves
exactly as before.

## Setup

1. **Models** (already downloaded into `models\` on this PC):

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\download_face_models.ps1
   ```

2. **Build** (on the PC with Visual Studio, same commands as before):

   ```powershell
   cmake --preset windows
   cmake --build --preset windows-release
   ctest --preset windows
   ```

   This now also produces `build\Release\cctv_face.exe` and `cctv_face_tests.exe`.

3. **Enrol people.** Either copy photos into `faces\<Person Name>\`, or capture from a camera:

   ```powershell
   .\build\Release\cctv_face.exe enroll "Asha Verma" 0          # 0 = laptop webcam, takes 5 photos
   .\build\Release\cctv_face.exe enroll "Ravi" http://192.168.1.34:8080/video
   .\build\Release\cctv_face.exe enroll "Ravi" some_photo.jpg
   .\build\Release\cctv_face.exe list
   ```

4. **Check one photo** (prints the name and similarity, saves `output\test_faces.jpg`):

   ```powershell
   .\build\Release\cctv_face.exe test some_photo.jpg
   ```

5. **Run** as usual. The startup log shows `face: gallery N people ...` and
   `face: enabled on camera ...`:

   ```powershell
   .\build\Release\cctv_edge.exe --config config\cameras.yaml
   ```

## What you see

* Preview: green box + name and similarity for enrolled people, red box + `unknown` for
  others, thin yellow box while a face is still being decided or is too small to trust.
  When the face turns away, the name stays on the person box.
* Events, in `output\events-YYYYMMDD.jsonl` with a snapshot like every other event:

  | Event | When | Fields |
  |---|---|---|
  | `face_recognized` | an enrolled person is confirmed (once per person per camera per `recognized_cooldown_s`) | `detail`: name + similarity, `confidence`: similarity, `bbox`: face |
  | `unknown_face` | a face matches nobody in the gallery (once per camera per `unknown_cooldown_s`) | `confidence`: detector score, `bbox`: face |

  `unknown_face` is not raised while the gallery is empty. Both events use the cooldowns
  in `config\face.yaml`, not the `rules:` section of `cameras.yaml`.

## Tuning (`config\face.yaml`)

| Problem | Change |
|---|---|
| Strangers get an enrolled name | raise `match_threshold` to 0.40-0.45, add more photos per person |
| Enrolled people show as unknown | add photos taken from that camera's angle; lower `match_threshold` to 0.30 |
| Far-away faces are not boxed | raise `detect_width` to 960 or 1280 (costs CPU) |
| Small faces are boxed but never named | faces under `min_face_px` (40) are skipped on purpose; use the main stream or a closer camera |
| Pipeline slows down | lower `fps`, lower `max_faces_per_frame`, or list only some cameras in `cameras` |

Cost: about 27 ms per pass for one face on this laptop's CPU, so `fps: 5` uses roughly
an eighth of one core per camera. Each extra face being decided adds about 25 ms.

## How it fits in

```
Inference thread ── detector ── tracker ── fire/smoke ── weapon
                 ── 5b. face pass (every 1/fps s): YuNet on a 640 px copy
                        -> face matched to a person track -> SFace on the full-res crop
                        -> vote over several passes -> face_recognized / unknown_face
                 ── analytics ── rules ── events
```

* All logic is in `src\face\` (`face.hpp`, `face.cpp`, `face_tool.cpp`) and `tests\test_face.cpp`.
* Existing files only gained lines, none were changed or removed: 19 in
  `src\pipeline\pipeline.cpp` (include, one member, create, the 5b step, one draw call)
  and 19 in `CMakeLists.txt`.
* Not done: the intrusion analytic does not yet skip enrolled faces (that needs a change
  inside the existing `analytics.cpp`).

Face photos and embeddings are biometric personal data. Tell the people being enrolled,
and keep `faces\` out of shared backups and version control.
