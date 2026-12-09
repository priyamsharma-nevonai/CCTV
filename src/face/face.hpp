#pragma once
// Face detection + recognition (doc Layer 3, "Face detect + recognition").
//
//   YuNet  (cv::FaceDetectorYN)   finds faces + 5 landmarks        (MIT, OpenCV Zoo)
//   SFace  (cv::FaceRecognizerSF) turns an aligned face into a 128-d embedding (Apache-2.0)
//
// Both run through OpenCV's own DNN module on the CPU, so this adds no new dependency.
// The module is optional and self-contained: it has its own config file
// (config/face.yaml) and when that file is missing or says `enabled: 0`, nothing here
// runs and the rest of the pipeline behaves exactly as before.
//
// Enrolment is a folder of photos:   faces/<Person Name>/*.jpg
//
// Threading: FaceEngine and FaceCamera are used from the inference thread only.

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "config/config.hpp"
#include "core/types.hpp"
#include "events/events.hpp"
#include "track/tracker.hpp"

namespace cctv {

struct FaceConfig {
    bool enabled = false;
    std::string detectorModel = "models/face_detection_yunet_2023mar.onnx";
    std::string recognizerModel = "models/face_recognition_sface_2021dec.onnx";
    std::string galleryDir = "faces";      // faces/<name>/*.jpg
    std::vector<std::string> cameras;      // camera ids to run on; empty = every enabled camera
    double fps = 5.0;                      // face passes per second per camera
    int detectWidth = 1280;                // the detector sees the frame scaled so its longest side is this
    float detectUpscale = 2.0f;            // ...but never enlarged more than this (2 = a 640 px webcam frame is doubled,
                                           // which is what finds faces as small as ~14 px)
    float detConf = 0.7f;                  // YuNet score threshold
    int minFacePx = 18;                   // smaller faces are boxed but not recognised
    int smallFacePx = 40;                  // faces below this are "far": stricter rules apply to them
    float smallFaceExtra = 0.04f;          // far faces need this much more similarity for a name
    int smallFaceExtraHits = 2;            // ...and this many more matching passes
    float matchThreshold = 0.45f;          // SFace cosine similarity; higher = stricter
    float unknownThreshold = 0.28f;        // below this a face counts against the person; between
                                           // the two thresholds it is "not sure" and counts for nothing
    float matchMargin = 0.08f;             // best person must beat the second-best by this much
    float maxYaw = 2.5f;                   // skip faces turned further than this (0 = frontal, 0.6 = three-quarter view, 1+ = profile)
    float sideYaw = 0.5f;                  // from this turn on a face counts as a side view...
    float sideExtra = 0.05f;               // ...which must score this much above matchThreshold
    int sideExtraHits = 2;                 // ...on this many more passes
    // Far people: a second, enlarged look at the head area of each small person box in which
    // the full-frame pass found no face.
    float zoomPersonFrac = 0.5f;           // person boxes lower than this share of the frame height get the enlarged look (0 = off)
    int zoomMaxPersons = 4;                // per pass
    // A person followed for this long whose face never matched a registered one (too far,
    // turned away, hidden) is shown as UNAUTHORIZED. Preview only: no event is raised.
    bool unverifiedUnauthorized = true;
    float unverifiedAfterS = 1.2f;
    // Steady labels: AUTHORIZED stays this long after the last matching look, so a few bad
    // frames (blur, a hand over the face, a quick turn) do not flip the label.
    float labelHoldS = 5.0f;
    // A name that was carried over by position, or whose face suddenly looks different, must
    // be confirmed by the face within this time or it is withdrawn.
    float verifyGraceS = 1.5f;
    // Two thresholds: matchThreshold to GAIN a name, matchThreshold - keepMargin to KEEP it.
    // A confirmed person whose score dips for a moment (blur, movement) stays confirmed.
    float keepMargin = 0.10f;
    // Speed: looks per second while somebody is still undecided, and how far beyond the
    // thresholds a score must be to count as two looks.
    double fastFps = 10.0;
    float clearMargin = 0.12f;
    int demoteMisses = 5;                  // clear non-matches in a row before a confirmed name is dropped
    // Camera movement: when the whole picture changes between two passes by more than this
    // (mean grey-level difference, 0-255), frames are blurred and boxes jump. Only matches
    // are counted then; "does not match" is not trusted until the picture is steady. 0 = off.
    float motionDiff = 8.0f;
    float motionSettleS = 0.8f;            // how long after the movement the caution lasts
    int holdTrackedS = 20;     // a tracked person keeps the label this long while the face cannot be checked
    bool flipFusion = true;                // embed the face and its mirror image together (more stable)
    double smoothing = 0.6;                // 0..0.9: how much of the previous passes is kept per person
    int minHits = 3;                       // matching frames before a name is confirmed
    int unknownHits = 6;                   // non-matching frames before "unknown" is confirmed
    double recheckS = 0.6;                 // re-verify a confirmed identity this often
    int maxFacesPerFrame = 6;              // cap on embeddings per pass (bounds CPU time)
    double recognizedCooldownS = 60.0;     // per camera + person
    bool unknownEvents = true;
    std::string unknownSeverity = "info";  // info | high | critical
    double unknownCooldownS = 30.0;        // per camera
};

// $CCTV_FACE_CONFIG, or "config/face.yaml" (relative to the working directory).
std::string faceConfigPath();

// Never throws: a missing or broken file gives a config with enabled = false.
FaceConfig loadFaceConfig(const std::string& path);

struct FaceBox {
    BoxF box;         // in the pixels of the image passed to detect()
    float score = 0;
    cv::Mat row;      // 1x15 YuNet row (box, 5 landmarks, score), same coordinates
};

struct FaceMatch {
    std::string name;  // best gallery entry, even when below the threshold
    float sim = 0;     // cosine similarity, -1..1
    bool known = false;
    bool uncertain = false;  // neither a clear match nor a clear stranger: do not vote
};

// Per-person vote over several frames, so one lucky or unlucky frame does not decide.
struct FaceIdentity {
    bool known = false;    // name is confirmed
    bool unknown = false;  // confirmed as nobody in the gallery
    std::string name;
    float sim = 0;

    // Returns true when the confirmed status changed (became known, changed name, or
    // became unknown): that is the moment to raise an event.
    // demoteMisses: clear non-matches in a row before a confirmed name is taken away.
    bool update(const FaceMatch& m, int minHits, int unknownHits, int demoteMisses = 3);

private:
    std::string candidate_;
    int candidateHits_ = 0;
    int misses_ = 0;
};

class FaceEngine {
public:
    // Null when disabled or when the models cannot be loaded (the reason is logged).
    static std::shared_ptr<FaceEngine> create(const FaceConfig& cfg);

    explicit FaceEngine(const FaceConfig& cfg);  // throws on a missing/bad model
    ~FaceEngine();
    FaceEngine(const FaceEngine&) = delete;
    FaceEngine& operator=(const FaceEngine&) = delete;

    const FaceConfig& config() const;
    bool wantsCamera(const std::string& id) const;

    // How far the head is turned sideways, from the landmarks: 0 = frontal, ~1 = profile.
    static float yaw(const FaceBox& face);

    void detect(const cv::Mat& bgr, std::vector<FaceBox>& out);
    // Looks for faces in one region of the frame, enlarged. Appends to out (frame coordinates).
    void detectIn(const cv::Mat& bgr, cv::Rect roi, std::vector<FaceBox>& out);
    // L2-normalised 1x128 float embedding; empty if alignment failed.
    cv::Mat embed(const cv::Mat& bgr, const FaceBox& face);
    // facePx: width of the face in the frame. Small (far) faces are also compared with
    // low-resolution versions of the registered photos. 0 = full-resolution photos only.
    FaceMatch match(const cv::Mat& embedding, float facePx = 0, float probeYaw = 0) const;

    // (Re)reads the gallery folder. Returns the number of embeddings.
    std::size_t loadGallery();
    std::size_t embeddings() const;
    // Enrolled names with their photo counts, sorted by name.
    std::vector<std::pair<std::string, int>> people() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Per-camera state: which track is which person, cooldowns, preview overlay.
class FaceCamera {
public:
    FaceCamera(std::shared_ptr<FaceEngine> engine, const CameraConfig& cam);

    // Call for every analysed frame. Runs the models only at config().fps; appends
    // face_recognized / unknown_face events. Never throws.
    void process(const Frame& frame, const std::vector<Track>& tracks, int personCls, std::vector<Event>& out);

    // Gives a face event its picture. Unknown-person events get their snapshot from
    // makeFaceSnapshotSink (purple box) instead of the standard evidence sink.
    static void attachFrame(Event& e, const Frame& frame);

    // Draws names on a preview tile. scale/ox/oy map frame pixels to tile pixels.
    void draw(cv::Mat& tile, const std::vector<Track>& tracks, float scale, int ox, int oy) const;

private:
    struct State {
        FaceIdentity id;
        int trackId = -1;  // person track, or -1 for a face with no person box
        BoxF faceBox;
        BoxF bodyAtFace;            // the person box when faceBox was found (moves the face box between looks)
        bool hasBodyAtFace = false;
        TimeMs faceTs = 0, lastSeen = 0, lastRecog = 0, firstTs = 0;
        bool tried = false;
        bool wasKnown = false;  // this person was verified as registered at some point
        TimeMs lastKnownTs = 0; // last pass on which the face matched a registered person
        std::string lastKnownName;
        // A name must be backed by this person's own face. verifyBy > 0: a look that agrees
        // with the stored face is needed before that time, or the name is withdrawn.
        // inherited: the state was taken over by position (tracker renumbering), so the
        // very first look that disagrees ends it.
        TimeMs verifyBy = 0;
        bool inherited = false;
        int odd = 0;           // passes in a row on which the face looked like somebody else
        cv::Mat smooth;   // running average of this person's embeddings
    };

    void run(const Frame& frame, const std::vector<Track>& tracks, int personCls, std::vector<Event>& out);
    int keyFor(const FaceBox& f, const std::vector<Track>& tracks, int personCls, TimeMs ts,
               const std::vector<int>& taken);
    void raise(const State& s, float detScore, TimeMs ts, std::vector<Event>& out);

    std::shared_ptr<FaceEngine> engine_;
    std::string cameraId_, source_;
    std::unordered_map<int, State> states_;  // key: person track id, or < 0 for untracked faces
    std::unordered_map<std::string, TimeMs> lastNameEvent_;
    TimeMs lastUnknownEvent_ = 0;
    TimeMs now_ = 0, lastRun_ = 0, lastStats_ = 0;
    int nextUntracked_ = -1;
    std::vector<FaceBox> faces_;  // reused
    std::vector<int> taken_;      // reused
    std::vector<FaceBox> zoomFaces_;  // reused
    struct PersonSeen {
        TimeMs first = 0, last = 0;
        BoxF box;
        bool unverified = false;  // followed long enough without a matching face (stays set)
    };
    std::unordered_map<int, PersonSeen> personSince_;  // person track id -> how long followed, where
    int personCls_ = -1;
    cv::Mat thumb_, prevThumb_, thumbDiff_;  // tiny grey copies of the frame, for camera-movement detection
    TimeMs lastMotionTs_ = -100000;
    // stats
    int runs_ = 0, facesSeen_ = 0;
    double msTotal_ = 0;
};

// Writes the snapshot of unknown_face events with a purple box. Add it before the JSONL
// sink so the snapshot path is recorded.
std::unique_ptr<EventSink> makeFaceSnapshotSink(const std::string& outputDir);

}  // namespace cctv
