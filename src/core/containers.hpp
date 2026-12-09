#pragma once
// Small fixed-capacity / bounded containers used on the hot path.
// All of them bound memory: nothing in the pipeline can grow without limit
// when inference is slower than the cameras.

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>

namespace cctv {

// Fixed-capacity ring buffer (no heap). Oldest element is overwritten when full.
template <typename T, std::size_t N>
class RingBuffer {
public:
    void push(const T& v) {
        data_[(head_ + size_) % N] = v;
        if (size_ < N) ++size_;
        else head_ = (head_ + 1) % N;
    }
    void clear() { head_ = size_ = 0; }
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    static constexpr std::size_t capacity() { return N; }
    // 0 = oldest, size()-1 = newest
    const T& operator[](std::size_t i) const { return data_[(head_ + i) % N]; }
    const T& front() const { return (*this)[0]; }
    const T& back() const { return (*this)[size_ - 1]; }

private:
    std::array<T, N> data_{};
    std::size_t head_ = 0, size_ = 0;
};

// Wakes the inference thread when any camera publishes a frame.
class Notifier {
public:
    void notify() {
        { std::lock_guard lk(m_); ++seq_; }
        cv_.notify_one();
    }
    // Waits until notify() was called since `seen`, or timeout. Returns the new sequence.
    std::uint64_t waitFor(std::uint64_t seen, std::chrono::milliseconds timeout) {
        std::unique_lock lk(m_);
        cv_.wait_for(lk, timeout, [&] { return seq_ != seen; });
        return seq_;
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::uint64_t seq_ = 0;
};

// Single-slot mailbox: the writer overwrites, the reader takes the newest value.
// This is how cameras hand frames to inference: if inference falls behind, old frames
// are dropped (and their pooled buffers recycled) instead of queuing up latency and RAM.
template <typename T>
class LatestSlot {
public:
    explicit LatestSlot(Notifier* n = nullptr) : notifier_(n) {}

    void put(T v) {
        {
            std::lock_guard lk(m_);
            if (value_) ++dropped_;
            value_ = std::move(v);
        }
        if (notifier_) notifier_->notify();
    }
    std::optional<T> tryTake() {
        std::lock_guard lk(m_);
        std::optional<T> out;
        out.swap(value_);
        return out;
    }
    std::uint64_t dropped() const {
        std::lock_guard lk(m_);
        return dropped_;
    }

private:
    mutable std::mutex m_;
    std::optional<T> value_;
    std::uint64_t dropped_ = 0;
    Notifier* notifier_;
};

// Bounded MPSC/MPMC queue with drop-oldest overflow policy.
template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t capacity) : cap_(capacity ? capacity : 1) {}

    // Returns false if an old item had to be dropped to make room.
    bool push(T v) {
        bool dropped = false;
        {
            std::lock_guard lk(m_);
            if (closed_) return false;
            if (q_.size() >= cap_) {
                q_.pop_front();
                ++dropped_;
                dropped = true;
            }
            q_.push_back(std::move(v));
        }
        cv_.notify_one();
        return !dropped;
    }

    std::optional<T> pop(std::chrono::milliseconds timeout) {
        std::unique_lock lk(m_);
        if (!cv_.wait_for(lk, timeout, [&] { return !q_.empty() || closed_; })) return std::nullopt;
        if (q_.empty()) return std::nullopt;
        T v = std::move(q_.front());
        q_.pop_front();
        return v;
    }

    void close() {
        { std::lock_guard lk(m_); closed_ = true; }
        cv_.notify_all();
    }
    std::size_t size() const { std::lock_guard lk(m_); return q_.size(); }
    std::uint64_t dropped() const { std::lock_guard lk(m_); return dropped_; }

private:
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<T> q_;
    std::size_t cap_;
    std::uint64_t dropped_ = 0;
    bool closed_ = false;
};

}  // namespace cctv
