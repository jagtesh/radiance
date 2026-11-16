#include "util/stop_signal.h"

#include <atomic>
#include <csignal>

namespace rad::stopsig {

namespace {
std::atomic<bool> g_signalled{false};
void on_signal(int) { g_signalled.store(true, std::memory_order_relaxed); }
}  /* namespace */

void install() {
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESETHAND;      /* a second one takes the default disposition and kills */
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
}

bool signalled() { return g_signalled.load(std::memory_order_relaxed); }
void request() { g_signalled.store(true, std::memory_order_relaxed); }
int ignored() { return 0; }

struct SaveScope::Impl {};
SaveScope::SaveScope(int64_t, const char*) {}
SaveScope::~SaveScope() {}

}  /* namespace rad::stopsig */
