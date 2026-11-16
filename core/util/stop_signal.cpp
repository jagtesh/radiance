#include "util/stop_signal.h"

#include "rad_internal.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <unistd.h>

namespace rad::stopsig {

namespace {

/* Where the stop is: serving or draining; saving; the save over (teardown). */
enum : int { kRunning = 0, kSaving = 1, kSaved = 2 };

std::atomic<bool> g_signalled{false};
std::atomic<int>  g_count{0};        /* signals received */
std::atomic<int>  g_ignored{0};      /* of those, repeats not acted on */
std::atomic<int>  g_phase{kRunning};

/* Async-signal-safe: lock-free atomics, signal(), raise().
 *
 * The first signal asks for the stop. A repeat is a second stop cause, not an order to die
 * (audit 2026-11-16 §3.1: radiance manager's overlapping stops killed an engine in the middle of
 * its exit save, and the hot conversations were lost):
 *   - while saving: ignored, whatever the signal. The save is bounded (SaveScope) instead.
 *   - SIGTERM while still draining: ignored too. Dying there saves nothing at all; an engine that
 *     will not drain is ended by its supervisor's SIGKILL (worker-stop-timeout-s), or by hand.
 *   - SIGINT outside the save (an operator's second Ctrl-C), and any signal once the save is over:
 *     the default disposition, at once. */
void on_signal(int sig) {
    g_signalled.store(true, std::memory_order_relaxed);
    if (g_count.fetch_add(1, std::memory_order_relaxed) == 0) return;
    const int phase = g_phase.load(std::memory_order_relaxed);
    if (phase == kSaving || (sig == SIGTERM && phase == kRunning)) {
        g_ignored.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    ::signal(sig, SIG_DFL);
    ::raise(sig);
}

}  /* namespace */

void install() {
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;        /* stays installed: a repeat is decided in the handler */
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
}

bool signalled() { return g_signalled.load(std::memory_order_relaxed); }
void request() { g_signalled.store(true, std::memory_order_relaxed); }
int ignored() { return g_ignored.load(std::memory_order_relaxed); }

struct SaveScope::Impl {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    std::thread watchdog;
    std::string what;
    int ignored_before = 0;
};

SaveScope::SaveScope(int64_t hard_ms, const char* what) : impl_(new Impl) {
    impl_->what = what ? what : "the save at exit";
    impl_->ignored_before = ignored();
    g_phase.store(kSaving, std::memory_order_relaxed);
    if (hard_ms <= 0) return;
    Impl* im = impl_;
    im->watchdog = std::thread([im, hard_ms] {
        std::unique_lock<std::mutex> lk(im->mu);
        if (im->cv.wait_for(lk, std::chrono::milliseconds(hard_ms), [im] { return im->done; })) return;
        /* Past its bound with repeated stops ignored: end here. What was written has no header
         * (a save's header goes last, a file is still under its temporary name), so the next
         * start refuses it; the supervisor sees status 75, not a signal. No destructor runs: the
         * save's own threads may be the ones that hang. */
        char msg[256];
        const int n = std::snprintf(msg, sizeof msg,
                                    "E stopping: %s ran past its bound of %lld ms; abandoned (what it wrote is not a "
                                    "complete save and will not be adopted), exiting %d\n",
                                    im->what.c_str(), (long long)hard_ms, kSaveTimeoutExit);
        if (n > 0) (void)!::write(2, msg, (size_t)std::min<int>(n, (int)sizeof msg - 1));
        ::_exit(kSaveTimeoutExit);
    });
}

SaveScope::~SaveScope() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->done = true;
    }
    impl_->cv.notify_all();
    if (impl_->watchdog.joinable()) impl_->watchdog.join();
    g_phase.store(kSaved, std::memory_order_relaxed);
    const int n = ignored() - impl_->ignored_before;
    if (n > 0) RAD_INFO("stopping: %d repeated stop signal(s) arrived during %s and were ignored", n, impl_->what.c_str());
    delete impl_;
}

}  /* namespace rad::stopsig */
