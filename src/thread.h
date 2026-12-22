#pragma once

// =====================================================================================================================
// The search thread
// =====================================================================================================================

// A thread for the searches, one after another. It starts with the first and waits for the next, because what a search
// keeps for its thread is large: the network's lanes for every ply of a game, the attack rows and the king cache come to
// 19 MB. A thread for each search would allocate and clear them before every move.
//
// Its stack has SEARCH_THREAD_STACK bytes whatever the platform's default for secondary threads is (1 MiB on Windows,
// 512 KiB on macOS), since every search frame holds 4 KiB move lists: with 512 KiB the first search overflows. The size is
// a reservation, and pages are committed only as the search touches them. If the stack cannot be had, the jobs run on a
// default thread rather than not at all.

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#ifndef _WIN32
#include <pthread.h>
#endif

namespace luminex {

inline constexpr std::size_t SEARCH_THREAD_STACK = std::size_t(32) * 1024 * 1024;

// One thread gives the jobs and waits for them
class SearchThread {
public:
    SearchThread() = default;
    SearchThread(const SearchThread&) = delete;
    SearchThread& operator=(const SearchThread&) = delete;
    ~SearchThread();   // after the job in progress

    void run(std::function<void()> job);   // starts it and returns, after the end of the job before
    void wait();                           // returns once no job runs

private:
    // In thread.cpp, the one file that includes windows.h for them: its macros (small, near, far, interface, ERROR,
    // ...) would collide with names in the others
    void start();
    void loop();

    std::mutex mutex_;                  // guards the next three
    std::condition_variable changed_;
    std::function<void()> job_;
    bool busy_ = false;                 // from run() until the job has ended
    bool quit_ = false;
    bool started_ = false;
#ifdef _WIN32
    void* handle_ = nullptr;   // a HANDLE
#else
    pthread_t thread_{};
#endif
    std::thread fallback_;
};

} // namespace luminex
