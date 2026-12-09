#pragma once
// Layer 1 – camera ingestion adapters.
// Every NVR brand is reduced to the same interface (architecture doc, Layer 1):
//   discover(), listChannels(), streamUrl(channel, main|sub), health()
// Only adapters know which brand they talk to; everything downstream sees URLs.

#include <memory>
#include <string>
#include <vector>

#include "config/config.hpp"

namespace cctv {

enum class StreamProfile { Main, Sub };

struct ChannelInfo {
    int channel = 1;
    std::string name;
};

struct AdapterHealth {
    bool reachable = false;
    std::string message;
};

class CameraAdapter {
public:
    virtual ~CameraAdapter() = default;
    virtual std::string kind() const = 0;
    // ONVIF WS-Discovery where supported. The template adapters return an empty list:
    // channels are then entered once in the config (doc: "entered once").
    virtual std::vector<std::string> discover() { return {}; }
    virtual std::vector<ChannelInfo> listChannels() = 0;
    virtual std::string streamUrl(int channel, StreamProfile profile) = 0;
    virtual AdapterHealth health() = 0;
    // True when the last streamUrl() is a recorded video rather than a live stream: the
    // reader then plays it at its own fps instead of as fast as it decodes.
    virtual bool paceToFps() const { return false; }
};

// Builds the right adapter for one camera row of the registry.
std::unique_ptr<CameraAdapter> makeAdapter(const CameraConfig& cam);

// Hide the password in URLs before logging them.
std::string redactUrl(const std::string& url);

// yt-dlp helpers, exposed for unit tests.
namespace ytdlp {
// True if s can go inside double quotes on a cmd.exe or POSIX shell command line without
// being expanded: printable ASCII, no spaces, none of " % ! ` $ \ .
bool safeArg(const std::string& s);
struct Resolved {
    std::string url;   // empty on failure
    bool live = false;
    std::string error;
};
// Parses the output of: yt-dlp --print is_live --print urls ... 2>&1
Resolved parseOutput(const std::string& out);
}  // namespace ytdlp

}  // namespace cctv
