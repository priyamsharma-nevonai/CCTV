// cctv_cam: opens a local webcam at its full resolution and serves it as an MJPEG stream on
// this PC only (http://127.0.0.1:<port>/video).
//
// Why: the pipeline opens a webcam by index at the driver default of 640x480. Read through
// this relay as a URL camera, the same webcam arrives at 1280x720 (or whatever it supports),
// which doubles the distance at which a face has enough pixels to be recognised - without
// touching the pipeline's reader.
//
//   cctv_cam [index] [--width 1280] [--height 720] [--port 8090] [--quality 92]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <winsock2.h>
#include <ws2tcpip.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace {

struct Latest {
    std::mutex m;
    std::condition_variable cv;
    std::shared_ptr<const std::vector<uchar>> jpg;
    std::uint64_t seq = 0;
};

bool sendAll(SOCKET s, const char* p, std::size_t n) {
    while (n > 0) {
        const int k = send(s, p, int(std::min<std::size_t>(n, 1 << 20)), 0);
        if (k <= 0) return false;
        p += k;
        n -= std::size_t(k);
    }
    return true;
}

void serveClient(SOCKET s, Latest& latest, const std::atomic<bool>& stop) {
    char req[2048];
    recv(s, req, sizeof(req), 0);  // the request itself does not matter: one stream only
    const std::string head = "HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n"
                             "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
    bool ok = sendAll(s, head.data(), head.size());
    std::uint64_t seen = 0;
    while (ok && !stop) {
        std::shared_ptr<const std::vector<uchar>> jpg;
        {
            std::unique_lock lk(latest.m);
            if (!latest.cv.wait_for(lk, std::chrono::seconds(2), [&] { return latest.seq != seen; })) continue;
            seen = latest.seq;
            jpg = latest.jpg;
        }
        const std::string part = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + std::to_string(jpg->size()) + "\r\n\r\n";
        ok = sendAll(s, part.data(), part.size()) && sendAll(s, reinterpret_cast<const char*>(jpg->data()), jpg->size()) &&
             sendAll(s, "\r\n", 2);
    }
    closesocket(s);
}

}  // namespace

int main(int argc, char** argv) {
    int index = 0, width = 1280, height = 720, port = 8090, quality = 92;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--width" && i + 1 < argc) width = std::stoi(argv[++i]);
            else if (a == "--height" && i + 1 < argc) height = std::stoi(argv[++i]);
            else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
            else if (a == "--quality" && i + 1 < argc) quality = std::stoi(argv[++i]);
            else if (a == "--help" || a == "-h") {
                std::cout << "usage: cctv_cam [index] [--width 1280] [--height 720] [--port 8090] [--quality 92]\n";
                return 0;
            } else index = std::stoi(a);
        }
    } catch (const std::exception&) {
        std::cerr << "cctv_cam: bad argument\n";
        return 1;
    }

    cv::VideoCapture cap;
    if (!cap.open(index, cv::CAP_DSHOW) && !cap.open(index, cv::CAP_ANY)) {
        std::cerr << "cctv_cam: cannot open webcam " << index << " (is another program using it?)\n";
        return 1;
    }
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));  // needed for HD at full frame rate
    cap.set(cv::CAP_PROP_FRAME_WIDTH, width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, height);
    cv::Mat frame;
    if (!cap.read(frame) || frame.empty()) {
        std::cerr << "cctv_cam: webcam " << index << " gives no picture\n";
        return 1;
    }

    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "cctv_cam: network start failed\n";
        return 1;
    }
    const SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // this PC only: the picture never leaves the machine
    if (srv == INVALID_SOCKET || bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(srv, 4) != 0) {
        std::cerr << "cctv_cam: port " << port << " is busy (is cctv_cam already running?)\n";
        return 1;
    }
    std::cout << "cctv_cam: webcam " << index << " at " << frame.cols << "x" << frame.rows << " -> http://127.0.0.1:" << port
              << "/video   (Ctrl+C to stop)" << std::endl;

    Latest latest;
    std::atomic<bool> stop{false};
    std::thread([&] {
        for (;;) {
            const SOCKET c = accept(srv, nullptr, nullptr);
            if (c == INVALID_SOCKET) break;
            const int one = 1;
            setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
            std::thread(serveClient, c, std::ref(latest), std::cref(stop)).detach();
        }
    }).detach();

    const std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, quality};
    int failures = 0;
    for (;;) {
        if (!cap.read(frame) || frame.empty()) {
            if (++failures > 50) {
                std::cerr << "cctv_cam: webcam stopped giving pictures\n";
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        failures = 0;
        auto jpg = std::make_shared<std::vector<uchar>>();
        cv::imencode(".jpg", frame, *jpg, params);
        {
            std::lock_guard lk(latest.m);
            latest.jpg = std::move(jpg);
            ++latest.seq;
        }
        latest.cv.notify_all();
    }
    stop = true;
    closesocket(srv);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    return 1;
}
