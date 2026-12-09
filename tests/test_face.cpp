// Unit tests for the face module's model-free logic (voting, config defaults).
#include <cstdio>

#include "face/face.hpp"

using namespace cctv;

static int g_failed = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);          \
            ++g_failed;                                                          \
        }                                                                        \
    } while (0)

static FaceMatch hit(const char* name, float sim = 0.6f) { return {name, sim, true}; }
static FaceMatch miss() { return {"someone", 0.1f, false}; }

static void testNameNeedsRepeatedHits() {
    FaceIdentity id;
    CHECK(!id.update(hit("asha"), 2, 4));  // one frame is not enough
    CHECK(!id.known);
    CHECK(id.update(hit("asha"), 2, 4));   // confirmed: raise the event now
    CHECK(id.known && id.name == "asha");
    CHECK(!id.update(hit("asha"), 2, 4));  // no repeat event for the same person
}

static void testDifferentNamesDoNotConfirm() {
    FaceIdentity id;
    CHECK(!id.update(hit("asha"), 2, 4));
    CHECK(!id.update(hit("ravi"), 2, 4));
    CHECK(!id.known);
    CHECK(id.update(hit("ravi"), 2, 4));
    CHECK(id.name == "ravi");
}

static void testUnknownAfterMisses() {
    FaceIdentity id;
    for (int i = 0; i < 3; ++i) CHECK(!id.update(miss(), 2, 4));
    CHECK(id.update(miss(), 2, 4));
    CHECK(id.unknown && !id.known);
    CHECK(!id.update(miss(), 2, 4));  // reported once
    // An unknown person who later matches is promoted, but needs twice the evidence.
    for (int i = 0; i < 3; ++i) CHECK(!id.update(hit("asha"), 2, 4));
    CHECK(id.update(hit("asha"), 2, 4));
    CHECK(id.known && !id.unknown);
}

static void testKnownSurvivesAFewMisses() {
    FaceIdentity id;
    id.update(hit("asha"), 2, 4);
    id.update(hit("asha"), 2, 4);
    for (int i = 0; i < 2; ++i) CHECK(!id.update(miss(), 2, 4));  // two clear misses: still asha
    CHECK(id.known && id.name == "asha");
    CHECK(!id.update(miss(), 2, 4));  // third clear miss in a row: the name is dropped...
    CHECK(!id.known && !id.unknown);
    CHECK(id.update(miss(), 2, 4));   // ...and after unknown_hits misses it is a stranger
    CHECK(!id.known && id.unknown);
}

static void testTrackSwitchesPerson() {
    FaceIdentity id;
    id.update(hit("asha"), 2, 4);
    id.update(hit("asha"), 2, 4);
    for (int i = 0; i < 3; ++i) CHECK(!id.update(hit("ravi"), 2, 4));  // a confirmed name needs 2x min_hits to change
    CHECK(id.name == "asha");
    CHECK(id.update(hit("ravi"), 2, 4));  // tracker id moved to another person
    CHECK(id.name == "ravi");
}

static void testUncertainDoesNotVote() {
    const FaceMatch unsure{"asha", 0.30f, false, true};
    FaceIdentity id;
    for (int i = 0; i < 20; ++i) CHECK(!id.update(unsure, 2, 4));  // never becomes unknown
    CHECK(!id.known && !id.unknown);
    // Not-sure frames between two hits do not break the confirmation...
    CHECK(!id.update(hit("asha"), 2, 4));
    CHECK(!id.update(unsure, 2, 4));
    CHECK(id.update(hit("asha"), 2, 4));
    // ...and do not count toward dropping a confirmed name.
    for (int i = 0; i < 50; ++i) CHECK(!id.update(unsure, 2, 4));
    CHECK(id.known && id.name == "asha");
}

static void testMissingConfigMeansDisabled() {
    const FaceConfig c = loadFaceConfig("no/such/face.yaml");
    CHECK(!c.enabled);
    CHECK(FaceEngine::create(c) == nullptr);
}

int main() {
    testNameNeedsRepeatedHits();
    testDifferentNamesDoNotConfirm();
    testUnknownAfterMisses();
    testKnownSurvivesAFewMisses();
    testTrackSwitchesPerson();
    testUncertainDoesNotVote();
    testMissingConfigMeansDisabled();
    if (g_failed) {
        std::printf("%d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("all face tests passed\n");
    return 0;
}
