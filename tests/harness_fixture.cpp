/* The cases harness_test runs through the harness's command line. Not a test of its own: several
 * cases fail on purpose, and harness_test selects them by name. */
#include "rad_test.h"

#include <cstdio>
#include <fstream>
#include <stdexcept>

TEST(fails_a_check) { CHECK(1 + 1 == 3); }

TEST(throws_an_exception) {
    CHECK(true);
    throw std::runtime_error("boom");
}

TEST(passes_one) { CHECK(true); }

TEST(passes_two) { CHECK_EQ(2, 2); }

TEST(skips) { SKIP("no widget on this machine"); }

TEST(needs_an_artifact) {
    NEED_ARTIFACT("/nonexistent/radtest/libwidget.so");
    CHECK(true);
}

/* Prints the directory on stdout, so the caller can look for it after the binary exits. */
TEST(writes_a_temp_file) {
    std::ofstream(radtest::tmp_path("data.txt")) << "payload\n";
    std::printf("tmpdir=%s\n", radtest::tmpdir().c_str());
    std::fflush(stdout);
    CHECK(access(radtest::tmp_path("data.txt").c_str(), R_OK) == 0);
}

/* Spins until the process has spent 0.11 s of CPU, so the time and the CPU budget are certain to
 * be crossed on any machine. */
TEST(burns_cpu) {
    const double until = radtest::cpu_seconds() + 0.11;
    volatile unsigned x = 0;
    while (radtest::cpu_seconds() < until) x = x + 1;
    CHECK(true);
}

/* A fixed amount of work, whatever the machine's speed or load: its CPU time is what a budget is
 * set against. x6 is the same code doing six times the work: a real slowdown. Prints its CPU. */
static void fixed_work(int times) {
    static unsigned char buf[256 << 10];
    const double c0 = radtest::cpu_seconds();
    unsigned long long h = 1469598103934665603ull;
    for (int t = 0; t < times; ++t)
        for (int round = 0; round < 700; ++round)
            for (size_t i = 0; i < sizeof buf; ++i) {
                buf[i] = (unsigned char)(buf[i] * 31 + (unsigned char)h);
                h = (h ^ buf[i]) * 1099511628211ull;
            }
    std::printf("cpu=%.4f h=%llx\n", radtest::cpu_seconds() - c0, h);
    std::fflush(stdout);
    CHECK(h != 0);
}
TEST(fixed_work) { fixed_work(1); }
TEST(fixed_work_x6) { fixed_work(6); }

TEST(reports_the_level) {
    std::printf("level=%d scaled=%d\n", radtest::level(), radtest::scaled(10, 20));
    std::fflush(stdout);
    CHECK(true);
}

TEST(perf_a_timed_case) { CHECK(true); }

RAD_TEST_MAIN()
