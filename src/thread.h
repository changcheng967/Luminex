#pragma once

// =====================================================================================================================
// The search thread
// =====================================================================================================================

// A thread for the search, started with a stack of SEARCH_THREAD_STACK bytes whatever the platform's default
// for secondary threads is (1 MiB on Windows, 512 KiB on macOS). A search thread's entry holds a Position by
// value (about 220 KB: the state stack and the game history) and every search frame holds 4 KiB move lists;
// with 512 KiB the first search overflows. The size is a reservation: pages are committed only as the search
// touches them. If the stack cannot be had, the job runs on a default thread rather than not at all.

#include <cstddef>
#include <functional>
#include <memory>
#include <thread>
#ifndef _WIN32
#include <pthread.h>
#endif

namespace luminex {

inline constexpr std::size_t SEARCH_THREAD_STACK = std::size_t(32) * 1024 * 1024;

class SearchThread {
public:
    SearchThread() = default;
    explicit SearchThread(std::function<void()> job) { start(std::move(job)); }
    SearchThread(const SearchThread&) = delete;
    SearchThread& operator=(const SearchThread&) = delete;
    SearchThread(SearchThread&& other) noexcept { take(other); }
    SearchThread& operator=(SearchThread&& other) noexcept {
        if (this != &other) { join(); take(other); }
        return *this;
    }
    ~SearchThread() { join(); }

    bool joinable() const { return running_ || fallback_.joinable(); }

    // join() and start() are in search.cpp, the one file that includes windows.h: its macros (small, near, far,
    // interface, ERROR, ...) would collide with names in the others.
    void join();

private:
    using Job = std::function<void()>;

    static void run(void* job) {
        std::unique_ptr<Job> owned(static_cast<Job*>(job));
        (*owned)();
    }

    void start(Job job);

    void take(SearchThread& other) {
#ifdef _WIN32
        handle_ = other.handle_;
        other.handle_ = nullptr;
#else
        thread_ = other.thread_;
#endif
        running_ = other.running_;
        other.running_ = false;
        fallback_ = std::move(other.fallback_);
    }

#ifdef _WIN32
    void* handle_ = nullptr;   // a HANDLE
#else
    pthread_t thread_{};
#endif
    bool running_ = false;
    std::thread fallback_;
};

} // namespace luminex
