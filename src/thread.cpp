#include "luminex.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#endif

namespace luminex {

// The search thread's start and join (thread.h has the class).
void SearchThread::join() {
    if (fallback_.joinable()) fallback_.join();
    if (!running_) return;
#ifdef _WIN32
    WaitForSingleObject(handle_, INFINITE);
    CloseHandle(handle_);
    handle_ = nullptr;
#else
    pthread_join(thread_, nullptr);
#endif
    running_ = false;
}

void SearchThread::start(Job job) {
    Job* owned = new Job(std::move(job));
#ifdef _WIN32
    handle_ = reinterpret_cast<HANDLE>(_beginthreadex(
        nullptr, unsigned(SEARCH_THREAD_STACK),
        [](void* p) -> unsigned { run(p); return 0; },
        owned, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr));
    running_ = handle_ != nullptr;
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, SEARCH_THREAD_STACK);
    running_ = pthread_create(&thread_, &attr, [](void* p) -> void* { run(p); return nullptr; }, owned) == 0;
    pthread_attr_destroy(&attr);
#endif
    if (!running_) fallback_ = std::thread([owned] { run(owned); });
}

} // namespace luminex
