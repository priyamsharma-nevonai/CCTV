#include "adapters/camera_adapter.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

#include "core/log.hpp"

namespace cctv {
namespace {

std::string urlEncode(const std::string& s) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out += char(c);
        } else {
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 15];
        }
    }
    return out;
}

std::string getEnv(const std::string& name) {
    if (name.empty()) return {};
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    std::string out;
    if (_dupenv_s(&buf, &len, name.c_str()) == 0 && buf) out = buf;
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name.c_str());
    return v ? v : "";
#endif
}

void replaceAll(std::string& s, const std::string& from, const std::string& to) {
    for (size_t pos = 0; (pos = s.find(from, pos)) != std::string::npos; pos += to.size())
        s.replace(pos, from.size(), to);
}

// Phones, files, webcams, or any full URL given directly.
class DirectUrlAdapter final : public CameraAdapter {
public:
    explicit DirectUrlAdapter(const CameraConfig& c) : url_(c.url), name_(c.name) {}
    std::string kind() const override { return "url"; }
    std::vector<ChannelInfo> listChannels() override { return {{1, name_}}; }
    std::string streamUrl(int, StreamProfile) override { return url_; }
    AdapterHealth health() override { return {true, "direct url"}; }

private:
    std::string url_, name_;
};

// Brand RTSP templates (Adapter A) and the Secureye fallback template (Adapter B).
class TemplateAdapter final : public CameraAdapter {
public:
    TemplateAdapter(const CameraConfig& c, std::string tmpl, std::string kind)
        : cam_(c), tmpl_(std::move(tmpl)), kind_(std::move(kind)) {}

    std::string kind() const override { return kind_; }
    std::vector<ChannelInfo> listChannels() override { return {{cam_.channel, cam_.name}}; }

    std::string streamUrl(int channel, StreamProfile profile) override {
        std::string url = tmpl_;
        const bool sub = profile == StreamProfile::Sub;
        const std::string pass = getEnv(cam_.passwordEnv);
        if (!cam_.passwordEnv.empty() && pass.empty())
            LOGW("camera " << cam_.id << ": env var " << cam_.passwordEnv << " is not set");
        std::string auth;
        if (!cam_.user.empty()) auth = urlEncode(cam_.user) + (pass.empty() ? "" : ":" + urlEncode(pass)) + "@";
        replaceAll(url, "{auth}", auth);
        replaceAll(url, "{user}", urlEncode(cam_.user));
        replaceAll(url, "{pass}", urlEncode(pass));
        replaceAll(url, "{host}", cam_.host);
        replaceAll(url, "{port}", std::to_string(cam_.port));
        replaceAll(url, "{ch}", std::to_string(channel));
        replaceAll(url, "{stream01}", sub ? "1" : "0");   // Dahua/CP Plus subtype
        replaceAll(url, "{streamNum}", sub ? "02" : "01"); // Hikvision 101/102
        replaceAll(url, "{stream}", sub ? "sub" : "main");
        return url;
    }
    AdapterHealth health() override { return {true, "template " + kind_}; }

private:
    CameraConfig cam_;
    std::string tmpl_, kind_;
};

// Runs a shell command and returns its stdout (stderr too if the command redirects it).
int runCommand(const std::string& cmd, std::string& out) {
#ifdef _WIN32
    // cmd /c strips the first and last quote when the line starts with one: wrap it.
    FILE* f = _popen(("\"" + cmd + "\"").c_str(), "r");
#else
    FILE* f = popen(cmd.c_str(), "r");
#endif
    if (!f) return -1;
    char buf[4096];
    while (std::fgets(buf, sizeof buf, f)) out += buf;
#ifdef _WIN32
    return _pclose(f);
#else
    return pclose(f);
#endif
}

bool safePath(const std::string& s) {
    if (s.empty() || s.size() > 1024) return false;
    for (unsigned char c : s)
        if (c < 0x20 || c > 0x7E || c == '"' || c == '%' || c == '!' || c == '`' || c == '$') return false;
    return true;
}

// YouTube live streams and videos (testing). yt-dlp turns the page link into the actual
// HLS/MP4 stream URL. Those URLs expire after ~6 h, so this runs again on every reconnect.
// Downloading/restreaming YouTube is against its terms of service: test use only.
class YouTubeAdapter final : public CameraAdapter {
public:
    explicit YouTubeAdapter(const CameraConfig& c) : cam_(c) {
        if (!ytdlp::safeArg(c.url))
            throw std::runtime_error("camera " + c.id + ": youtube url has characters that are not allowed (\" % ! ` $ \\ or spaces)");
        if (!ytdlp::safeArg(c.ytdlpFormat))
            throw std::runtime_error("camera " + c.id + ": ytdlp_format has characters that are not allowed");
        if (!safePath(c.ytdlpPath))
            throw std::runtime_error("camera " + c.id + ": ytdlp_path has characters that are not allowed");
    }

    std::string kind() const override { return "youtube"; }
    std::vector<ChannelInfo> listChannels() override { return {{1, cam_.name}}; }

    std::string streamUrl(int, StreamProfile) override {
        const std::string cmd = "\"" + cam_.ytdlpPath + "\" --no-warnings --no-playlist --socket-timeout 15 -f \"" +
                                cam_.ytdlpFormat + "\" --print is_live --print urls \"" + cam_.url + "\" 2>&1";
        std::string out;
        const int rc = runCommand(cmd, out);
        const ytdlp::Resolved r = ytdlp::parseOutput(out);
        if (r.url.empty()) {
            live_ = true;
            lastError_ = r.error.empty() ? "yt-dlp exit code " + std::to_string(rc) : r.error;
            LOGW("camera " << cam_.id << ": yt-dlp could not resolve " << cam_.url << ": " << lastError_
                           << (r.error.rfind("ERROR:", 0) == 0 ? "" : "  (is yt-dlp installed? pip install yt-dlp, or set ytdlp_path)"));
            return {};
        }
        live_ = r.live;
        lastError_.clear();
        LOGI("camera " << cam_.id << ": youtube " << (live_ ? "live stream" : "recorded video")
                       << " resolved");
        return r.url;
    }

    // Live (HLS) and recorded YouTube both arrive in bursts: always play at the video's fps.
    bool paceToFps() const override { return true; }
    AdapterHealth health() override {
        return {lastError_.empty(), lastError_.empty() ? "youtube via yt-dlp" : lastError_};
    }

private:
    CameraConfig cam_;
    bool live_ = true;
    std::string lastError_;
};

}  // namespace

namespace ytdlp {

bool safeArg(const std::string& s) {
    if (s.empty() || s.size() > 2048) return false;
    for (unsigned char c : s)
        if (c <= 0x20 || c > 0x7E || c == '"' || c == '%' || c == '!' || c == '`' || c == '$' || c == '\\') return false;
    return true;
}

Resolved parseOutput(const std::string& out) {
    Resolved r;
    std::string firstLine;
    std::istringstream in(out);
    for (std::string line; std::getline(in, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        if (firstLine.empty()) firstLine = line;
        if (line == "True") r.live = true;
        else if (line.rfind("http://", 0) == 0 || line.rfind("https://", 0) == 0) {
            if (r.url.empty()) r.url = line;
        } else if (line.rfind("ERROR:", 0) == 0 && r.error.empty()) r.error = line;
    }
    if (r.url.empty() && r.error.empty()) r.error = firstLine.empty() ? "no output from yt-dlp" : firstLine;
    return r;
}

}  // namespace ytdlp

std::unique_ptr<CameraAdapter> makeAdapter(const CameraConfig& c) {
    if (c.adapter == "url") {
        if (c.url.empty()) throw std::runtime_error("camera " + c.id + ": adapter 'url' needs url");
        return std::make_unique<DirectUrlAdapter>(c);
    }
    if (c.adapter == "youtube") {
        if (c.url.empty()) throw std::runtime_error("camera " + c.id + ": adapter 'youtube' needs url");
        return std::make_unique<YouTubeAdapter>(c);
    }
    std::string tmpl = c.urlTemplate;
    if (tmpl.empty()) {
        if (c.adapter == "hikvision")
            tmpl = "rtsp://{auth}{host}:{port}/Streaming/Channels/{ch}{streamNum}";
        else if (c.adapter == "dahua" || c.adapter == "cpplus")
            tmpl = "rtsp://{auth}{host}:{port}/cam/realmonitor?channel={ch}&subtype={stream01}";
        else if (c.adapter == "secureye")
            // The Secureye path differs by model/firmware (doc, Adapter B). Confirm it on the
            // NVR web page (Network -> RTSP/ONVIF) and put it in url_template.
            throw std::runtime_error("camera " + c.id +
                                     ": secureye needs url_template (check NVR Network -> RTSP page)");
        else
            throw std::runtime_error("camera " + c.id + ": unknown adapter '" + c.adapter + "'");
    }
    return std::make_unique<TemplateAdapter>(c, tmpl, c.adapter);
}

std::string redactUrl(const std::string& url) {
    const auto scheme = url.find("://");
    const auto at = url.find('@');
    if (scheme == std::string::npos || at == std::string::npos || at < scheme) return url;
    const auto colon = url.find(':', scheme + 3);
    if (colon == std::string::npos || colon > at) return url;
    return url.substr(0, colon + 1) + "***" + url.substr(at);
}

}  // namespace cctv
