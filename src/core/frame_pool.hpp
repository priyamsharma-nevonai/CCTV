#pragma once
// Recycles cv::Mat pixel buffers so steady-state decoding does zero large allocations.
//
// acquire() hands out a shared_ptr<cv::Mat> whose deleter returns the Mat to the pool.
// cv::VideoCapture::retrieve() and cv::resize() reuse a Mat's buffer when the size and
// type already match, so after the first few frames every camera cycles through the
// same handful of buffers. The pool outliving check (weak_ptr) makes it safe to destroy
// the pool while frames are still in flight.

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>

namespace cctv {

class FramePool : public std::enable_shared_from_this<FramePool> {
public:
    static std::shared_ptr<FramePool> create(std::size_t maxFree) {
        return std::shared_ptr<FramePool>(new FramePool(maxFree));
    }

    std::shared_ptr<cv::Mat> acquire() {
        std::unique_ptr<cv::Mat> m;
        {
            std::lock_guard lk(m_);
            if (!free_.empty()) {
                m = std::move(free_.back());
                free_.pop_back();
            }
        }
        if (!m) {
            m = std::make_unique<cv::Mat>();
            allocated_.fetch_add(1, std::memory_order_relaxed);
        }
        outstanding_.fetch_add(1, std::memory_order_relaxed);
        std::weak_ptr<FramePool> weak = weak_from_this();
        return std::shared_ptr<cv::Mat>(m.release(), [weak](cv::Mat* p) {
            std::unique_ptr<cv::Mat> owned(p);
            if (auto pool = weak.lock()) pool->release(std::move(owned));
        });
    }

    std::size_t freeCount() const { std::lock_guard lk(m_); return free_.size(); }
    std::size_t allocated() const { return allocated_.load(std::memory_order_relaxed); }
    std::size_t outstanding() const { return outstanding_.load(std::memory_order_relaxed); }

private:
    explicit FramePool(std::size_t maxFree) : maxFree_(maxFree) { free_.reserve(maxFree); }

    void release(std::unique_ptr<cv::Mat> m) {
        outstanding_.fetch_sub(1, std::memory_order_relaxed);
        // If another owner still aliases this buffer (refcount > 1) we must not reuse it:
        // detach by releasing our reference; the other owner keeps the pixels alive.
        if (m->u && m->u->refcount > 1) m->release();
        std::lock_guard lk(m_);
        if (free_.size() < maxFree_) free_.push_back(std::move(m));
        // else: unique_ptr frees it here -> pool never holds more than maxFree idle buffers
    }

    mutable std::mutex m_;
    std::vector<std::unique_ptr<cv::Mat>> free_;
    std::size_t maxFree_;
    std::atomic<std::size_t> allocated_{0};
    std::atomic<std::size_t> outstanding_{0};
};

}  // namespace cctv
