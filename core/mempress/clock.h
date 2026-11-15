/* clock.h -- the manager's one clock (docs/MEMORY_PRESSURE.md §8.1).
 *
 * CLOCK_BOOTTIME is the same in every process on the machine and keeps counting across suspend, so
 * recency stamps from different engines compare directly. Engine stamps taken with rad_mono_ns()
 * (CLOCK_MONOTONIC) are converted with an offset captured once. Policy code never reads the clock:
 * callers pass `now` in, so plans are pure functions of their inputs. */
#pragma once
#include <cstdint>
#include <ctime>

namespace rad::mp {

inline uint64_t now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_BOOTTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

inline uint64_t mono_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* BOOTTIME minus MONOTONIC: add to a CLOCK_MONOTONIC stamp to get mp time. The two clocks differ
 * only by time spent suspended, so an offset taken at agent start stays valid until a suspend. */
inline int64_t boot_minus_mono_ns() {
    const uint64_t a = mono_ns();
    const uint64_t b = now_ns();
    const uint64_t c = mono_ns();
    return (int64_t)b - (int64_t)(a + (c - a) / 2);
}

inline uint64_t from_mono(uint64_t mono, int64_t offset) { return (uint64_t)((int64_t)mono + offset); }

}  /* namespace rad::mp */
