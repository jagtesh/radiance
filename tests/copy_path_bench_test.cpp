/* copy_path_bench_test.cpp -- the engine's own host->card copy paths, measured (docs/MANAGER.md §7.2:
 * restoring parked layers from the manager's RAM pool).
 *
 * Skipped unless RAD_COPY_BENCH=1 and a card is visible: it allocates 1 GiB on the card and 2 GiB
 * of host memory. Run by hand, beside nothing that needs the card:
 *   RAD_COPY_BENCH=1 ROCR_VISIBLE_DEVICES=0 build/tests/copy_path_bench_test
 * Paths: rad_memcpy_async (the AQL blit; a link copy is one workgroup), rad_memcpy_list_async (the
 * card's SDMA engine), each from pool-like memfd chunks pinned with rad_dev_map_file (shmem, 4 KiB
 * pages here) and from the engine's own pinned host memory (private, huge pages advised). */
#include "device/device.h"
#include "rad_core.h"
#include "rad_test.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

double secs() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  /* namespace */

TEST(copy_paths_from_host_to_the_card) {
    const char* on = std::getenv("RAD_COPY_BENCH");
    if (!on || std::string(on) != "1" || rad_dev_count() < 1) {
        radtest::skip("RAD_COPY_BENCH=1 and a card are needed");
        return;
    }
    REQUIRE(rad_dev_set(0) == RAD_OK);
    const int64_t GiB = 1ll << 30, chunk = 256ll << 20, total = 1 * GiB;
    void* dev = rad_dev_alloc(total, RAD_MEM_DEVICE);
    REQUIRE(dev != nullptr);
    RadStream s = nullptr;
    REQUIRE(rad_stream_create(&s, 0) == RAD_OK);
    /* Pool-like chunks: memfds pre-faulted with fallocate, pinned with rad_dev_map_file. */
    std::vector<int> fds;
    std::vector<char*> maps;
    for (int64_t k = 0; k < total / chunk; ++k) {
        const int fd = ::memfd_create("bench", MFD_CLOEXEC);
        REQUIRE(fd >= 0 && ::fallocate(fd, 0, 0, chunk) == 0);
        char* p = (char*)rad_dev_map_file(fd, 0, chunk);
        REQUIRE(p != nullptr);
        fds.push_back(fd);
        maps.push_back(p);
    }
    const double tp0 = secs();
    for (char* p : maps) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
    maps.clear();
    for (int fd : fds) {
        char* p = (char*)rad_dev_map_file(fd, 0, chunk);
        REQUIRE(p != nullptr);
        maps.push_back(p);
    }
    std::printf("    pinning pre-faulted memfd chunks (rad_dev_map_file):           %6.2f s/GiB\n", (secs() - tp0) / ((double)total / GiB));
    const double ta0 = secs();
    char* own = (char*)rad_dev_alloc(total, RAD_MEM_HOST_PINNED);
    REQUIRE(own != nullptr);
    std::printf("    allocating and pinning private memory (RAD_MEM_HOST_PINNED):  %6.2f s/GiB\n", (secs() - ta0) / ((double)total / GiB));
    auto run = [&](const char* what, auto&& submit) {
        double best = 1e9;
        for (int rep = 0; rep < 4; ++rep) {
            const double t0 = secs();
            submit();
            REQUIRE(rad_stream_sync(s) == RAD_OK);
            best = std::min(best, secs() - t0);
        }
        std::printf("    %-58s %6.1f GiB/s\n", what, (double)total / GiB / best);
        CHECK(best > 0);
    };
    for (int64_t piece : { 4ll << 20, 64ll << 20, 256ll << 20 }) {
        char label[96];
        std::snprintf(label, sizeof label, "memfd chunks, blit (rad_memcpy_async), %lld MiB calls", (long long)(piece >> 20));
        run(label, [&] {
            for (int64_t o = 0; o < total; o += piece)
                REQUIRE(rad_memcpy_async((char*)dev + o, maps[(size_t)(o / chunk)] + o % chunk, piece, s) == RAD_OK);
        });
    }
    run("memfd chunks, SDMA list (rad_memcpy_list_async)", [&] {
        std::vector<RadCopySeg> segs;
        for (int64_t k = 0; k < total / chunk; ++k) segs.push_back({ maps[(size_t)k], (char*)dev + k * chunk, chunk });
        REQUIRE(rad_memcpy_list_async(segs.data(), (int)segs.size(), 0, s) == RAD_OK);
    });
    run("engine pinned (huge pages advised), blit, 256 MiB calls", [&] {
        for (int64_t o = 0; o < total; o += chunk) REQUIRE(rad_memcpy_async((char*)dev + o, own + o, chunk, s) == RAD_OK);
    });
    run("engine pinned (huge pages advised), SDMA list", [&] {
        std::vector<RadCopySeg> segs;
        for (int64_t k = 0; k < total / chunk; ++k) segs.push_back({ own + k * chunk, (char*)dev + k * chunk, chunk });
        REQUIRE(rad_memcpy_list_async(segs.data(), (int)segs.size(), 0, s) == RAD_OK);
    });
    /* The blit's link kernel and the SDMA list at once, half each. */
    run("memfd chunks, blit half + SDMA half together", [&] {
        std::vector<RadCopySeg> segs;
        for (int64_t k = 0; k < total / chunk; ++k) {
            if (k % 2) segs.push_back({ maps[(size_t)k], (char*)dev + k * chunk, chunk });
            else REQUIRE(rad_memcpy_async((char*)dev + k * chunk, maps[(size_t)k], chunk, s) == RAD_OK);
        }
        REQUIRE(rad_memcpy_list_async(segs.data(), (int)segs.size(), 0, s) == RAD_OK);
    });
    /* On two streams: the SDMA list on one, the blit on the other, at once. */
    RadStream s2 = nullptr;
    REQUIRE(rad_stream_create(&s2, 0) == RAD_OK);
    for (int split : { 2, 3, 4 }) {
        char label[96];
        std::snprintf(label, sizeof label, "memfd chunks, SDMA 1/%d + blit (stream 2) together", split);
        run(label, [&] {
            std::vector<RadCopySeg> segs;
            for (int64_t k = 0; k < total / chunk; ++k) {
                if (k % split == 0) segs.push_back({ maps[(size_t)k], (char*)dev + k * chunk, chunk });
                else REQUIRE(rad_memcpy_async((char*)dev + k * chunk, maps[(size_t)k], chunk, s2) == RAD_OK);
            }
            REQUIRE(rad_memcpy_list_async(segs.data(), (int)segs.size(), 0, s) == RAD_OK);
            REQUIRE(rad_stream_sync(s2) == RAD_OK);
        });
    }
    rad_stream_destroy(s2);
    for (char* p : maps) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
    for (int fd : fds) ::close(fd);
    rad_dev_free(own, RAD_MEM_HOST_PINNED);
    rad_dev_free(dev, RAD_MEM_DEVICE);
    rad_stream_destroy(s);
}

RAD_TEST_MAIN()
