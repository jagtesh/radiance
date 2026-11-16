/* stop_signal.h -- the engine's clean stop: SIGINT and SIGTERM, and the save at exit they must not
 * interrupt.
 *
 * The first signal (or request()) asks for the stop: the server drains, the step loop ends, the
 * idle KV is saved for the next start (mempress/kvsave.h), the engine is torn down. The handler
 * only stores to lock-free atomics; a watcher thread does the work.
 *
 * Kept apart from the engine so the signal behaviour is tested with real signals on a real
 * process without a model (tests/stop_signal_test.cpp). */
#pragma once
#include <cstdint>

namespace rad::stopsig {

/* Installs the handlers for SIGINT and SIGTERM. */
void install();
/* A stop was asked for, by a signal or by request(). */
bool signalled();
/* The same stop without a signal (an accepted exit order). */
void request();
/* Signals that arrived after the first and were not acted on. */
int ignored();

/* The save at exit runs inside one of these. */
class SaveScope {
public:
    /* `hard_ms` > 0 bounds the save; 0: unbounded. `what` names it in the log. */
    explicit SaveScope(int64_t hard_ms, const char* what = "the KV save at exit");
    ~SaveScope();
    SaveScope(const SaveScope&) = delete;
    SaveScope& operator=(const SaveScope&) = delete;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/* The exit status of a save that ran past its bound (EX_TEMPFAIL). */
constexpr int kSaveTimeoutExit = 75;

}  /* namespace rad::stopsig */
