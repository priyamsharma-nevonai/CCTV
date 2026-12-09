// Dependency-free unit tests for the memory-sensitive and geometric building blocks.
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "adapters/camera_adapter.hpp"
#include "core/containers.hpp"
#include "core/frame_pool.hpp"
#include "core/geometry.hpp"
#include "events/events.hpp"
#include "infer/detector.hpp"
#include "ingest/clip_buffer.hpp"
#include "track/tracker.hpp"

using namespace cctv;

static int g_failed = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);          \
            ++g_failed;                                                          \
        }                                                                        \
    } while (0)

static void testRingBuffer() {
    RingBuffer<int, 3> r;
    for (int i = 1; i <= 5; ++i) r.push(i);
    CHECK(r.size() == 3);
    CHECK(r.front() == 3 && r.back() == 5);
}

static void testBoundedQueueDropsOldest() {
    BoundedQueue<int> q(2);
    CHECK(q.push(1));
    CHECK(q.push(2));
    CHECK(!q.push(3));  // dropped 1
    CHECK(q.dropped() == 1);
    CHECK(*q.pop(std::chrono::milliseconds(1)) == 2);
    CHECK(*q.pop(std::chrono::milliseconds(1)) == 3);
    CHECK(!q.pop(std::chrono::milliseconds(1)));
}

static void testLatestSlot() {
    LatestSlot<int> s;
    s.put(1);
    s.put(2);
    CHECK(s.dropped() == 1);
    CHECK(*s.tryTake() == 2);
    CHECK(!s.tryTake());
}

static void testFramePoolReusesBuffers() {
    auto pool = FramePool::create(2);
    const uchar* first = nullptr;
    {
        auto m = pool->acquire();
        m->create(720, 1280, CV_8UC3);
        first = m->data;
    }
    CHECK(pool->freeCount() == 1);
    auto m2 = pool->acquire();
    m2->create(720, 1280, CV_8UC3);  // same size -> no reallocation
    CHECK(m2->data == first);
    CHECK(pool->allocated() == 1);
    // Frame outliving the pool must not crash.
    pool.reset();
    m2.reset();
}

static void testFramePoolDetachesAliased() {
    auto pool = FramePool::create(2);
    cv::Mat alias;
    {
        auto m = pool->acquire();
        m->create(10, 10, CV_8UC1);
        m->setTo(7);
        alias = *m;  // someone kept a header (rule violation) -> pool must not recycle pixels
    }
    auto m2 = pool->acquire();
    m2->create(10, 10, CV_8UC1);
    m2->setTo(1);
    CHECK(alias.at<uchar>(0, 0) == 7);
}

static void testIouAndNms() {
    BoxF a{0, 0, 10, 10}, b{5, 0, 15, 10};
    CHECK(std::abs(iou(a, b) - 1.f / 3.f) < 1e-4f);
    std::vector<Detection> d = {{{0, 0, 10, 10}, 0.9f, 0}, {{1, 1, 10, 10}, 0.8f, 0}, {{1, 1, 10, 10}, 0.7f, 1}};
    nms(d, 0.5f, 100);
    CHECK(d.size() == 2);  // class-aware: the class-1 box survives
}

static void testTrackerKeepsIds() {
    Tracker t;
    int id = -1;
    for (int f = 0; f < 10; ++f) {
        std::vector<Detection> d = {{{float(10 + f * 5), 10, float(60 + f * 5), 110}, 0.9f, 0}};
        const auto& out = t.update(d, 1000 + f * 100);
        if (f >= 1) {
            CHECK(out.size() == 1);
            if (!out.empty()) {
                if (id < 0) id = out[0].id;
                CHECK(out[0].id == id);
                if (f > 3) CHECK(out[0].velocity.x > 30.f);  // ~50 px/s to the right
            }
        }
    }
}

static void testGeometry() {
    Polygon sq = {{0, 0}, {10, 0}, {10, 10}, {0, 10}};
    CHECK(insidePolygon(sq, {5, 5}));
    CHECK(!insidePolygon(sq, {15, 5}));
    CHECK(segmentsIntersect({0, 5}, {10, 5}, {5, 0}, {5, 10}));
    CHECK(!segmentsIntersect({0, 5}, {4, 5}, {5, 0}, {5, 10}));
    auto night = Schedule::parse("20:00-06:00");
    CHECK(night && night->activeAtMinute(23 * 60) && night->activeAtMinute(60) && !night->activeAtMinute(12 * 60));
    CHECK(!Schedule::parse("bogus"));
}

static void testCalibration() {
    FloorCalibration c;
    c.set({{0, 0}, {1, 0}, {1, 1}, {0, 1}}, {{0, 0}, {4, 0}, {4, 3}, {0, 3}});
    c.ensureFor({400, 300});
    CHECK(std::abs(c.areaM2({{0, 0}, {400, 0}, {400, 300}, {0, 300}}) - 12.0) < 1e-3);
}

static void testRulesCooldown() {
    RulesEngine r({{"fire", RuleConfig{0.3f, 60}}});
    Event e;
    e.type = "fire"; e.camera_id = "c1"; e.confidence = 0.9f; e.ts = 1000;
    CHECK(r.admit(e));
    e.ts = 30000;
    CHECK(!r.admit(e));
    e.ts = 62000;
    CHECK(r.admit(e));
    e.confidence = 0.1f; e.ts = 200000;
    CHECK(!r.admit(e));
}

static void testClipBufferBounded() {
    ClipBuffer cb(2.0, 1 << 20, 320);
    cv::Mat img(240, 320, CV_8UC3, cv::Scalar(10, 20, 30));
    for (int i = 0; i < 50; ++i) cb.push(img, 1000 + i * 200);  // 10 s of frames
    CHECK(cb.frames() <= 11);  // only ~2 s kept
    CHECK(!cb.range(10000, 11000).empty());
}

static void testYtDlpHelpers() {
    CHECK(ytdlp::safeArg("https://www.youtube.com/live/YWs0HMRVCBY?si=3-4Mux6FcB63_Bhr"));
    CHECK(ytdlp::safeArg("https://www.youtube.com/watch?v=abc&t=10s"));
    CHECK(ytdlp::safeArg("best[height<=720]/best"));
    CHECK(!ytdlp::safeArg(""));
    CHECK(!ytdlp::safeArg("https://x.com/\" & calc"));   // quote breaks out of the argument
    CHECK(!ytdlp::safeArg("https://x.com/%PATH%"));
    CHECK(!ytdlp::safeArg("https://x.com/$(id)"));
    CHECK(!ytdlp::safeArg("https://x.com/`id`"));
    CHECK(!ytdlp::safeArg("https://x.com/a b"));
    CHECK(!ytdlp::safeArg("https://x.com/a\nb"));

    auto r = ytdlp::parseOutput("True\r\nhttps://manifest.googlevideo.com/api/manifest/hls_playlist/index.m3u8\r\n");
    CHECK(r.live);
    CHECK(r.url == "https://manifest.googlevideo.com/api/manifest/hls_playlist/index.m3u8");
    r = ytdlp::parseOutput("False\nhttps://rr1.googlevideo.com/videoplayback?a=1\n");
    CHECK(!r.live && r.url == "https://rr1.googlevideo.com/videoplayback?a=1");
    r = ytdlp::parseOutput("ERROR: [youtube] abc: This live event has ended.\n");
    CHECK(r.url.empty() && r.error.find("ended") != std::string::npos);
    r = ytdlp::parseOutput("'yt-dlp' is not recognized as an internal or external command,\noperable program or batch file.\n");
    CHECK(r.url.empty() && r.error.find("not recognized") != std::string::npos);
}

int main() {
    testRingBuffer();
    testBoundedQueueDropsOldest();
    testLatestSlot();
    testFramePoolReusesBuffers();
    testFramePoolDetachesAliased();
    testIouAndNms();
    testTrackerKeepsIds();
    testGeometry();
    testCalibration();
    testRulesCooldown();
    testClipBufferBounded();
    testYtDlpHelpers();
    if (g_failed) {
        std::printf("%d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("all tests passed\n");
    return 0;
}
