#include "luminex.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#endif

namespace luminex {

void SearchThread::run(std::function<void()> job) {
    wait();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        job_ = std::move(job);
        busy_ = true;
    }
    if (started_)
        changed_.notify_all();
    else
        start();
}

void SearchThread::wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return !busy_; });
}

// What the thread does all its life: a job, then the wait for the next
void SearchThread::loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        changed_.wait(lock, [this] { return busy_ || quit_; });
        if (!busy_) return;
        std::function<void()> job = std::move(job_);
        lock.unlock();
        job();
        job = nullptr;   // what the job held is gone before its end is known
        lock.lock();
        busy_ = false;
        changed_.notify_all();
    }
}

void SearchThread::start() {
#ifdef _WIN32
    handle_ = reinterpret_cast<HANDLE>(_beginthreadex(
        nullptr, unsigned(SEARCH_THREAD_STACK),
        [](void* self) -> unsigned { static_cast<SearchThread*>(self)->loop(); return 0; },
        this, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr));
    started_ = handle_ != nullptr;
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, SEARCH_THREAD_STACK);
    started_ = pthread_create(&thread_, &attr,
                              [](void* self) -> void* { static_cast<SearchThread*>(self)->loop(); return nullptr; }, this) == 0;
    pthread_attr_destroy(&attr);
#endif
    if (!started_) {
        fallback_ = std::thread([this] { loop(); });
        started_ = true;
    }
}

SearchThread::~SearchThread() {
    if (!started_) return;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    changed_.notify_all();
    if (fallback_.joinable()) {
        fallback_.join();
        return;
    }
#ifdef _WIN32
    WaitForSingleObject(handle_, INFINITE);
    CloseHandle(handle_);
#else
    pthread_join(thread_, nullptr);
#endif
}

} // namespace luminex
