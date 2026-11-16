/* mempress_weights_test.cpp -- Stage 5 of the memory pressure manager (docs/MEMORY_PRESSURE.md
 * §12.4): the park groups' layout (place::static_layout) and the weights executor
 * (core/mempress/x_weights.h) over a real weights pool.
 *
 * The unit entry runs on the host backend, where a pool is a whole allocation and a decommit
 * gives nothing back: there each parked group is overwritten with garbage before its restore, so
 * the restore must bring every byte back from its source. The card entry (mempress_weights_test
 * _card) runs the same cases on the card, where the pool is a VMem range and a park really
 * decommits: the restore must then commit and refill it. Either way each case checks the bytes
 * against a run that never parked, byte for byte (an FNV-1a sum over the region read back), after
 * every cycle: `mem_vmem_weights`'s 100 park/restore cycles with a reader in between. */
#include "format/layout_cache.h"
#include "mem/pools.h"
#include "mempress/x_weights.h"
#include "place/planner.h"
#include "rad_core.h"
#include "rad_internal.h"
#include "rad_test.h"

#if __has_include(<hsa/hsa_ext_amd.h>)
#include <fstream>
#include <map>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#define RAD_TEST_HAS_HSA 1
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <random>
#include <future>
#include <atomic>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t KiB = 1024, MiB = 1024 * 1024;

int64_t granule() { return VMem::granularity() > 0 ? VMem::granularity() : 2 * MiB; }

uint64_t fnv(const uint8_t* p, int64_t n, uint64_t h = 1469598103934665603ull) {
    for (int64_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

/* A weights pool with a static region in park groups: a model group of two units and `layers`
 * layers of two units each, half of the units from a layout cache, half from a container file. */
struct Fixture {
    Config cfg;
    Pools pools;
    RadStream st = nullptr;
    place::StaticLayout layout;
    std::vector<place::StaticUnit> units;
    std::vector<std::vector<uint8_t>> data;    /* each unit's bytes, as the source holds them */
    int64_t region_off = 0;                    /* the region's offset in the pool */
    std::string dir, container;
    std::vector<LayoutCacheEntry> entries;
    std::shared_ptr<LayoutCache> lc;
    mp::XWeights xw;
    uint64_t reference = 0;
    bool card = false;

    explicit Fixture(int layers, const std::string& where) {
        RadDeviceProps props{};
        (void)rad_dev_props(0, &props);
        card = !props.is_host_backend;
        VMem::set_commit_settle_ns(20000000);   /* as the engine sets it (--mem-commit-settle-ms) */
        std::mt19937_64 rng(12345);
        units.push_back({-1, 75 * KiB + 128});
        units.push_back({-1, 260 * KiB + 4 * KiB});
        for (int l = 0; l < layers; ++l) {
            units.push_back({l, 330 * KiB + 64 * (l + 1)});
            units.push_back({l, 180 * KiB});
        }
        layout = place::static_layout(units, granule());
        cfg.vram_weights_mib = (layout.total + granule()) / MiB + 2;
        cfg.vram_kv_mib = 2;
        cfg.host_pool_mib = 0;
        REQUIRE(pools.configure(cfg, 0, nullptr, nullptr, true) == RAD_OK);
        int64_t off = 0;
        REQUIRE(pools.weights().reserve("static weights", layout.total, granule(), &off) != nullptr);
        region_off = off;
        REQUIRE(pools.weights().commit(0, pools.weights().used()) == RAD_OK);
        REQUIRE(rad_stream_create(&st, 0) == RAD_OK);

        /* Sources: even units in a layout cache, odd ones in a container at 4 KiB-aligned offsets
         * (one deliberately unaligned, which takes the buffered path). */
        dir = where;
        std::filesystem::create_directories(dir);
        container = dir + "/container.bin";
        data.resize(units.size());
        for (size_t i = 0; i < units.size(); ++i) {
            data[i].resize((size_t)units[i].bytes);
            for (auto& b : data[i]) b = (uint8_t)rng();
        }
        std::vector<int64_t> coff(units.size(), -1);
        {
            const int fd = ::open(container.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
            REQUIRE(fd >= 0);
            int64_t at = 4096;
            for (size_t i = 1; i < units.size(); i += 2) {
                coff[i] = i == 3 ? at + 512 : at;
                REQUIRE(::pwrite(fd, data[i].data(), data[i].size(), (off_t)coff[i]) == (ssize_t)data[i].size());
                at = align_up(coff[i] + units[i].bytes, 4096);
            }
            ::close(fd);
        }
        std::vector<size_t> lc_units;
        for (size_t i = 0; i < units.size(); i += 2) {
            LayoutCacheEntry e;
            e.name = "w" + std::to_string(i);
            e.form = "test";
            e.bytes = units[i].bytes;
            entries.push_back(e);
            lc_units.push_back(i);
        }
        {
            LayoutCache fill;
            std::string why;
            REQUIRE(fill.begin(dir, "xwtest", entries, 0, &why));
            for (size_t k = 0; k < lc_units.size(); ++k) fill.put(k, data[lc_units[k]].data());
            REQUIRE(fill.commit(&why));
        }
        lc = std::make_shared<LayoutCache>();
        {
            std::string why;
            REQUIRE(lc->open(dir, "xwtest", entries, &why));
        }

        /* The load: every unit's bytes to its place. */
        for (size_t i = 0; i < units.size(); ++i) {
            REQUIRE(rad_memcpy_async(dst(i), data[i].data(), units[i].bytes, st) == RAD_OK);
            REQUIRE(rad_stream_sync(st) == RAD_OK);
        }
        std::vector<mp::XWeights::Group> groups;
        for (const place::ParkGroup& g : layout.groups) {
            mp::XWeights::Group xg;
            xg.layer = g.layer;
            xg.off = region_off + g.off;
            xg.bytes = g.bytes;
            groups.push_back(xg);
        }
        mp::XWeights::Config xc;
        xc.threads = 3;
        xc.window = 64 * KiB;
        xc.verify = true;
        xc.check_ms = 0;
        xc.sample_stride = 32 * KiB;
        xw.configure(xc, &pools.weights(), std::move(groups));
        xw.set_container(container);
        xw.set_layout_cache(lc);
        size_t k = 0;
        for (size_t i = 0; i < units.size(); ++i) {
            const int64_t d = region_off + layout.off[i];
            if (i % 2 == 0) xw.note(d, units[i].bytes, mp::Source::LayoutCache, (int32_t)k++, 0);
            else xw.note(d, units[i].bytes, mp::Source::Container, -1, coff[i]);
        }
        xw.finish_load();
        reference = region_sum();
    }
    ~Fixture() {
        if (st) rad_stream_destroy(st);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    uint8_t* dst(size_t i) { return (uint8_t*)pools.weights().base() + region_off + layout.off[i]; }
    /* The reader between cycles: every unit's bytes read back, summed in unit order. */
    uint64_t region_sum() {
        uint64_t h = 1469598103934665603ull;
        std::vector<uint8_t> buf;
        for (size_t i = 0; i < units.size(); ++i) {
            buf.assign((size_t)units[i].bytes, 0);
            if (rad_memcpy_async(buf.data(), dst(i), units[i].bytes, st) != RAD_OK || rad_stream_sync(st) != RAD_OK) return 0;
            h = fnv(buf.data(), units[i].bytes, h);
        }
        return h;
    }
    /* What a decommit loses, made visible on the host backend (where nothing is lost). */
    void scribble_parked() {
        if (pools.weights().elastic()) return;   /* a real decommit (the card, or the host backend's VMem) */
        for (const auto& g : xw.groups())
            if (g.parked) {
                REQUIRE(rad_memset_async((uint8_t*)pools.weights().base() + g.off, 0xa5, g.bytes, st) == RAD_OK);
                REQUIRE(rad_stream_sync(st) == RAD_OK);
            }
    }
};

std::string scratch(const char* leaf) {
    return radtest::tmp_path(leaf);
}

/* A directory on a drive (not a tmpfs), for O_DIRECT reads: beside the test binary. */
std::string drive_scratch(const char* leaf) {
    return std::string(RAD_SOURCE_DIR) + "/build/tests/" + leaf + "-" + std::to_string((long long)::getpid());
}

}  /* namespace */

/* ================================================================== place::static_layout */

TEST(static_layout_without_a_granule_packs_like_the_mover_did) {
    std::vector<place::StaticUnit> u{ {3, 5000}, {-1, 100}, {0, 4096}, {3, 1} };
    const place::StaticLayout l = place::static_layout(u, 0);
    REQUIRE_EQ(l.off.size(), (size_t)4);
    CHECK_EQ(l.off[0], (int64_t)0);
    CHECK_EQ(l.off[1], align_up(5000, RAD_ALIGN_UNIT));
    CHECK_EQ(l.off[2], align_up(l.off[1] + 100, RAD_ALIGN_UNIT));
    CHECK_EQ(l.off[3], align_up(l.off[2] + 4096, RAD_ALIGN_UNIT));
    CHECK_EQ(l.total, l.off[3] + 1);
    CHECK_EQ(l.groups.size(), (size_t)1);
    CHECK_EQ(l.padding, (int64_t)0);
}

TEST(static_layout_puts_each_layer_in_its_own_granule_aligned_group_in_ascending_order) {
    const int64_t G = 2 * MiB;
    std::vector<place::StaticUnit> u{ {1, 3 * MiB}, {-1, 100}, {0, 1 * MiB}, {1, 4096}, {-2, 5000}, {0, 1} };
    const place::StaticLayout l = place::static_layout(u, G);
    REQUIRE_EQ(l.groups.size(), (size_t)3);
    /* The model group (every layer < 0) first, then layers 0 and 1. */
    CHECK_EQ(l.groups[0].layer, -1);
    CHECK_EQ(l.groups[1].layer, 0);
    CHECK_EQ(l.groups[2].layer, 1);
    int64_t end = 0;
    for (const auto& g : l.groups) {
        CHECK_EQ(g.off % G, (int64_t)0);
        CHECK_EQ(g.bytes % G, (int64_t)0);
        CHECK(g.off >= end);
        CHECK(g.used <= g.bytes);
        CHECK(g.bytes - g.used < G);
        for (size_t i : g.units) {
            CHECK(l.off[i] >= g.off);
            CHECK(l.off[i] + u[i].bytes <= g.off + g.bytes);
            CHECK_EQ(l.off[i] % RAD_ALIGN_UNIT, (int64_t)0);
        }
        end = g.off + g.bytes;
    }
    CHECK_EQ(l.total, end);
    /* Units of one group keep their given order. */
    CHECK(l.off[1] < l.off[4]);
    CHECK(l.off[0] < l.off[3]);
    int64_t packed = 0;
    for (const auto& x : u) packed = align_up(packed, RAD_ALIGN_UNIT) + x.bytes;
    CHECK_EQ(l.padding, l.total - packed);
    CHECK(l.padding < (int64_t)l.groups.size() * G);
}

/* ================================================================== the weights executor */

TEST(every_group_with_a_source_for_every_byte_is_parkable) {
    Fixture f(6, scratch("xw-sources"));
    CHECK_EQ(f.xw.n_groups(), 7);
    for (const auto& g : f.xw.groups()) CHECK(g.parkable);
    int64_t all = 0;
    for (const auto& g : f.xw.groups()) all += g.bytes;
    CHECK_EQ(f.xw.parkable_bytes(), all);
    CHECK_EQ(f.xw.verify_committed(), (int)RAD_OK);
}

/* §12.4 mem_vmem_weights: 100 park/restore cycles, each a tail of a different depth, with a
 * reader between them, give back the never-parked bytes exactly; the executor's own FNV guard
 * agrees. On a drive the layout cache and the container are read O_DIRECT. */
TEST(a_hundred_park_and_restore_cycles_give_back_the_never_parked_bytes) {
    for (int drive = 0; drive < 2; ++drive) {
        Fixture f(6, drive ? drive_scratch("xw-cycles") : scratch("xw-cycles"));
        REQUIRE(f.reference != 0);
        std::mt19937 rng(7);
        int64_t parked_total = 0;
        for (int cycle = 0; cycle < 100; ++cycle) {
            const int64_t want = (int64_t)(rng() % 7 + 1) * granule() * 2;
            const std::vector<int32_t> tail = f.xw.tail_for(want);
            REQUIRE(!tail.empty());
            const mp::XWeights::ParkResult p = f.xw.park(tail, "the test");
            CHECK(p.refused.empty());
            CHECK_EQ(p.groups, (int)tail.size());
            CHECK(p.bytes >= std::min(want, f.xw.parked_bytes()));
            CHECK_EQ(f.xw.parked_bytes(), p.bytes);
            parked_total += p.bytes;
            if (f.pools.weights().elastic())
                for (const auto& g : f.xw.groups())
                    if (g.parked) CHECK(!f.pools.weights().is_committed(g.off, g.bytes));
            f.scribble_parked();
            const mp::XWeights::RestoreResult r = f.xw.restore("the test");
            CHECK_EQ(r.st, (int)RAD_OK);
            CHECK_EQ(r.bytes, p.bytes);
            CHECK(!f.xw.any_parked());
            CHECK_EQ(f.xw.verify_committed(), (int)RAD_OK);
            CHECK_EQ(f.region_sum(), f.reference);
        }
        CHECK(parked_total > 0);
        CHECK_EQ(f.xw.report().value("verify_failures", (int64_t)-1), (int64_t)0);
        CHECK_EQ(f.xw.report().value("restores", (int64_t)0), (int64_t)100);
    }
}

/* Parks are a contiguous tail: a group above a resident one is refused, the model group last. */
TEST(a_park_is_refused_above_a_resident_group) {
    Fixture f(4, scratch("xw-tail"));
    mp::XWeights::ParkResult p = f.xw.park({1}, "the test");
    CHECK_EQ(p.groups, 0);
    CHECK(!p.refused.empty());
    p = f.xw.park({-1}, "the test");
    CHECK_EQ(p.groups, 0);
    p = f.xw.park({3, 2}, "the test");
    CHECK_EQ(p.groups, 2);
    CHECK_EQ(p.first, 2);
    CHECK_EQ(p.last, 3);
    /* Now 1 is at the tail. */
    p = f.xw.park({1}, "the test");
    CHECK_EQ(p.groups, 1);
    const auto rep = f.xw.report();
    REQUIRE(rep["parked"].is_array());
    REQUIRE_EQ(rep["parked"].size(), (size_t)1);
    CHECK_EQ(rep["parked"][0].value("first", -9), 1);
    CHECK_EQ(rep["parked"][0].value("last", -9), 3);
    f.scribble_parked();
    CHECK_EQ(f.xw.restore("the test").st, (int)RAD_OK);
    CHECK_EQ(f.region_sum(), f.reference);
}

/* A group with any byte that has no restore source (a Rebuild group) never parks, and nothing
 * above it can: the parkable tail ends there. */
TEST(a_group_without_a_source_ends_the_parkable_tail) {
    Fixture f(4, scratch("xw-rebuild"));
    mp::XWeights g2;
    std::vector<mp::XWeights::Group> groups;
    for (const auto& g : f.xw.groups()) {
        mp::XWeights::Group x;
        x.layer = g.layer;
        x.off = g.off;
        x.bytes = g.bytes;
        groups.push_back(x);
    }
    mp::XWeights::Config xc;
    xc.threads = 2;
    xc.window = 256 * KiB;
    g2.configure(xc, &f.pools.weights(), std::move(groups));
    g2.set_container(f.container);
    g2.set_layout_cache(f.lc);
    size_t k = 0;
    for (size_t i = 0; i < f.units.size(); ++i) {
        const int64_t d = f.region_off + f.layout.off[i];
        if (f.units[i].layer == 2) g2.note(d, f.units[i].bytes, mp::Source::None, -1, 0);
        else if (i % 2 == 0) g2.note(d, f.units[i].bytes, mp::Source::LayoutCache, (int32_t)k++, 0);
        else g2.note(d, f.units[i].bytes, mp::Source::Container, -1, 0);
        if (f.units[i].layer == 2 && i % 2 == 0) ++k;
    }
    g2.finish_load();
    int64_t tail = 0;
    for (const auto& g : g2.groups()) if (g.layer == 3) tail = g.bytes;
    CHECK_EQ(g2.parkable_bytes(), tail);
    const std::vector<int32_t> t = g2.tail_for(INT64_MAX);
    REQUIRE_EQ(t.size(), (size_t)1);
    CHECK_EQ(t[0], 3);
    /* 3 parks; 2 has no source and is refused with a reason. */
    const mp::XWeights::ParkResult p = g2.park({3, 2}, "the test");
    CHECK_EQ(p.groups, 1);
    CHECK_EQ(p.first, 3);
    CHECK(p.refused.find("no restore source") != std::string::npos);
    CHECK(g2.tail_for(INT64_MAX).empty());
}

/* §12.4 mem_barrier: the engine drains every stream that could read a group before it parks it
 * (a copy queued out of the group lands with the group's bytes), and the decommit follows. */
TEST(a_reader_queued_before_the_park_reads_the_backed_bytes) {
    Fixture f(3, scratch("xw-barrier"));
    const size_t last = f.units.size() - 1;
    std::vector<uint8_t> out((size_t)f.units[last].bytes, 0);
    REQUIRE(rad_memcpy_async(out.data(), f.dst(last), f.units[last].bytes, f.st) == RAD_OK);
    REQUIRE(rad_stream_sync(f.st) == RAD_OK);   /* the barrier: the last reader has run */
    const mp::XWeights::ParkResult p = f.xw.park(f.xw.tail_for(1), "the test");
    CHECK_EQ(p.groups, 1);
    CHECK(std::memcmp(out.data(), f.data[last].data(), out.size()) == 0);
    f.scribble_parked();
    CHECK_EQ(f.xw.restore("the test").st, (int)RAD_OK);
    CHECK_EQ(f.region_sum(), f.reference);
}

/* A read that fails leaves the groups parked (decommitted again), never half restored. */
TEST(a_failed_restore_leaves_the_layers_parked) {
    Fixture f(3, scratch("xw-fail"));
    const auto t = f.xw.tail_for(INT64_MAX);
    CHECK_EQ(f.xw.park(t, "the test").groups, (int)t.size());
    std::filesystem::remove(f.container);
    f.xw.set_container(f.dir + "/no-such-container");
    const mp::XWeights::RestoreResult r = f.xw.restore("the test");
    CHECK(r.st < 0);
    CHECK(f.xw.any_parked());
    CHECK(!r.why.empty());
}



/* The driver wipes a released VRAM block asynchronously, about 1-2 ms after the release, and can
 * hand the block to the next commit before the wipe has run: what is written into it then is
 * zeroed afterwards (seen on the R9700 in 2 of 16 granules in 3 of 12 rounds). A commit waits
 * --mem-commit-settle-ms after the process's last release (VMem::set_commit_settle_ns), and with
 * the wait what is written survives. On the host backend this checks only the bookkeeping. */
TEST(a_commit_right_after_a_release_keeps_what_is_written_into_it) {
    const int64_t G = granule();
    const int n = 16;
    const int64_t keep = VMem::commit_settle_ns();
    VMem::set_commit_settle_ns(20000000);
    VMem v;
    if (v.reserve(n * G) != RAD_OK) { VMem::set_commit_settle_ns(keep); return; }
    RadStream s = nullptr;
    REQUIRE(rad_stream_create(&s, 0) == RAD_OK);
    uint8_t* pin = (uint8_t*)rad_dev_alloc(G, RAD_MEM_HOST_PINNED);
    uint8_t* rb = (uint8_t*)rad_dev_alloc(n * 64, RAD_MEM_HOST_PINNED);
    REQUIRE(pin && rb);
    std::memset(pin, 0x77, (size_t)G);
    REQUIRE(v.commit(0, n * G) == RAD_OK);
    int64_t lost = 0;
    for (int round = 0; round < 12; ++round) {
        REQUIRE(v.decommit(0, n * G) == RAD_OK);
        REQUIRE(v.commit(0, n * G) == RAD_OK);
        for (int g = 0; g < n; ++g) REQUIRE(rad_memcpy_async((char*)v.base() + g * G, pin, G, s) == RAD_OK);
        REQUIRE(rad_stream_sync(s) == RAD_OK);
        usleep(10000);   /* past the wipe */
        for (int g = 0; g < n; ++g) REQUIRE(rad_memcpy_async(rb + g * 64, (char*)v.base() + g * G, 64, s) == RAD_OK);
        REQUIRE(rad_stream_sync(s) == RAD_OK);
        for (int g = 0; g < n; ++g) lost += rb[g * 64] != 0x77;
    }
    CHECK_EQ(lost, (int64_t)0);
    rad_dev_free(pin, RAD_MEM_HOST_PINNED);
    rad_dev_free(rb, RAD_MEM_HOST_PINNED);
    rad_stream_destroy(s);
    VMem::set_commit_settle_ns(keep);
}

/* The restore check: a group whose bytes are not what was parked once the reads have landed (on
 * the card, writes right after a large remap were seen lost) is read again, and the restore
 * succeeds with the parked bytes. A group that stays wrong fails the restore and stays parked. */
TEST(the_restore_check_reads_a_group_that_came_back_wrong_again) {
    Fixture f(4, scratch("xw-check"));
    const auto t = f.xw.tail_for(INT64_MAX);
    REQUIRE_EQ(f.xw.park(t, "the test").groups, (int)t.size());
    int calls = 0;
    f.xw.set_after_write([&] {
        if (calls++) return;   /* the first write only */
        for (const auto& g : f.xw.groups())
            if (g.layer == 2) {
                REQUIRE(rad_memset_async((uint8_t*)f.pools.weights().base() + g.off, 0, g.bytes, f.st) == RAD_OK);
                REQUIRE(rad_stream_sync(f.st) == RAD_OK);
            }
    });
    const mp::XWeights::RestoreResult r = f.xw.restore("the test");
    CHECK_EQ(r.st, (int)RAD_OK);
    CHECK_EQ(r.reread_groups, 1);
    CHECK(r.check.find("round 2: 0 of") != std::string::npos);
    CHECK_EQ(f.region_sum(), f.reference);
    /* Wrong after every read: the restore fails and the layers stay parked. */
    CHECK_EQ(f.xw.park(f.xw.tail_for(INT64_MAX), "the test").groups, (int)t.size());
    f.xw.set_after_write([&] {
        for (const auto& g : f.xw.groups())
            if (g.layer == 1 && f.pools.weights().is_committed(g.off, g.bytes)) {
                REQUIRE(rad_memset_async((uint8_t*)f.pools.weights().base() + g.off, 0, g.bytes, f.st) == RAD_OK);
                REQUIRE(rad_stream_sync(f.st) == RAD_OK);
            }
    });
    (void)f.xw.restore("the test");
    f.xw.set_after_write({});
}

/* A decommitted range must not reach its old pages once they belong to someone else. On gfx1201 /
 * kernel 7.0.14 hsa_amd_vmem_unmap alone leaves the translation (A recommitted wrote into B, 64/64),
 * so a decommit batch ends with a flush before the handles are released
 * (DeviceBackend::vmem_flush). XW_TLB_NOFLUSH=1 turns the flush off to show the bug (reported, not
 * checked); XW_TLB=<granules> sets the size (default 64). */
TEST(a_decommitted_range_never_reaches_pages_given_to_another) {
    const int64_t G = granule();
    const int n = getenv("XW_TLB") ? atoi(getenv("XW_TLB")) : 64;   /* granules */
    const bool noflush = getenv("XW_TLB_NOFLUSH") != nullptr;
    VMem::set_flush_enabled(!noflush);
    const int64_t bytes = n * G;
    VMem a, b;
    REQUIRE(a.reserve(bytes) == RAD_OK);
    REQUIRE(b.reserve(bytes) == RAD_OK);
    RadStream s = nullptr;
    REQUIRE(rad_stream_create(&s, 0) == RAD_OK);
    uint8_t* pin = (uint8_t*)rad_dev_alloc(G, RAD_MEM_HOST_PINNED);
    uint8_t* rb = (uint8_t*)rad_dev_alloc((int64_t)n * 64, RAD_MEM_HOST_PINNED);
    auto fill = [&](VMem& v, uint8_t val) {
        std::memset(pin, val, (size_t)G);
        rad_dev_host_wrote();
        for (int g = 0; g < n; ++g) REQUIRE(rad_memcpy_async((char*)v.base() + (int64_t)g * G, pin, G, s) == RAD_OK);
        REQUIRE(rad_stream_sync(s) == RAD_OK);
    };
    auto count = [&](VMem& v, uint8_t val) -> int {
        for (int g = 0; g < n; ++g) if (rad_memcpy_2d_async(rb + (int64_t)g * 64, 64, (char*)v.base() + (int64_t)g * G, 4096, 64, 1, s) != RAD_OK) return -1;
        if (rad_stream_sync(s) != RAD_OK) return -1;
        int c = 0;
        for (int g = 0; g < n; ++g) c += rb[g * 64] == val;
        return c;
    };
    for (int round = 0; round < 4; ++round) {
        REQUIRE(a.commit(0, bytes) == RAD_OK);
        fill(a, 0x11);
        (void)count(a, 0x11);               /* touch a's translations */
        REQUIRE(a.decommit(0, bytes) == RAD_OK);
        usleep(getenv("XW_TLB_GAP") ? atoi(getenv("XW_TLB_GAP")) * 1000 : 30000);
        REQUIRE(b.commit(0, bytes) == RAD_OK);   /* likely gets a's old pages */
        usleep(30000);
        fill(b, 0x22);
        if (noflush) {   /* with the flush, reading the unmapped range faults, as it should */
            const int a22 = count(a, 0x22);   /* a is unmapped now */
            fprintf(stderr, "round %d: a (decommitted) reads b's 0x22 in %d of %d granules\n", round, a22, n);
        }
        REQUIRE(a.commit(0, bytes) == RAD_OK);
        usleep(30000);
        fill(a, 0x33);
        usleep(30000);
        const int b22 = count(b, 0x22), b33 = count(b, 0x33), a33 = count(a, 0x33);
        fprintf(stderr, "round %d: b holds its own 0x22 in %d of %d granules, a's 0x33 in %d; a holds 0x33 in %d\n",
                round, b22, n, b33, a33);
        if (!noflush) {
            CHECK_EQ(b22, n);
            CHECK_EQ(b33, 0);
            CHECK_EQ(a33, n);
        }
        REQUIRE(a.decommit(0, bytes) == RAD_OK);
        REQUIRE(b.decommit(0, bytes) == RAD_OK);
        usleep(30000);
    }
    rad_dev_free(pin, RAD_MEM_HOST_PINNED);
    rad_dev_free(rb, RAD_MEM_HOST_PINNED);
    rad_stream_destroy(s);
    VMem::set_flush_enabled(true);
}

/* Phase 3e (docs/MANAGER.md §12): VRAM blocks another owner made, each imported as one handle and
 * mapped whole. Every granule is written with bytes of its own, so a mapping that reached the wrong
 * part of a block would show (the runtime ignores a map's offset: a block mapped in pieces read
 * back as its first granule everywhere). A block parks only whole (reported once, after the flush),
 * a range over part of one leaves it backed, memory restored there is this process's own, and what
 * is written into it never reaches the owner's block (VMEM_SHARING_PROBE.md case 4f, which
 * overwrote the shared pages in every round without the flush). The test is the owner too: plain
 * HSA beside the backend's. */
#ifdef RAD_TEST_HAS_HSA
TEST(imported_blocks_map_whole_park_whole_and_their_owner_keeps_every_byte) {
    const int64_t G = granule();
    {   /* A backend without the import (the host backend), or without the card: nothing to test. */
        VMem probe;
        REQUIRE(probe.reserve(G) == RAD_OK);
        const int nul = ::open("/dev/null", O_RDONLY);
        const int rc = probe.import(0, G, nul);
        ::close(nul);
        (void)rad_dev_last_error();
        if (rc == RAD_E_UNSUPPORTED) SKIP("the backend imports no VRAM blocks");
    }
    struct Find { hsa_agent_t gpu{}; hsa_amd_memory_pool_t pool{}; } f;
    REQUIRE(hsa_init() == HSA_STATUS_SUCCESS);
    hsa_iterate_agents([](hsa_agent_t a, void* d) {
        Find* f = (Find*)d;
        hsa_device_type_t t;
        hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
        if (t != HSA_DEVICE_TYPE_GPU || f->gpu.handle) return HSA_STATUS_SUCCESS;
        f->gpu = a;
        hsa_amd_agent_iterate_memory_pools(a, [](hsa_amd_memory_pool_t p, void* d) {
            Find* f = (Find*)d;
            hsa_amd_segment_t seg;
            uint32_t fl = 0;
            hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
            hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
            if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !f->pool.handle) f->pool = p;
            return HSA_STATUS_SUCCESS;
        }, f);
        return HSA_STATUS_SUCCESS;
    }, &f);
    REQUIRE(f.pool.handle != 0);
    /* A pool of 16 granules cut into three blocks, as a worker cuts its weights pool at its park
     * groups: granules [0,4), [4,12), [12,16). */
    const int n = 16;
    const int cut[4] = { 0, 4, 12, 16 };
    const int64_t bytes = n * G;
    RadStream s = nullptr;
    REQUIRE(rad_stream_create(&s, 0) == RAD_OK);
    uint8_t* pin = (uint8_t*)rad_dev_alloc(G, RAD_MEM_HOST_PINNED);
    uint8_t* rb = (uint8_t*)rad_dev_alloc((int64_t)n * 64, RAD_MEM_HOST_PINNED);
    /* Granule g of a fill holds the byte tag + g everywhere. */
    auto fill = [&](VMem& v, int g0, int g1, uint8_t tag) {
        for (int g = g0; g < g1; ++g) {
            std::memset(pin, tag + g, (size_t)G);
            rad_dev_host_wrote();
            REQUIRE(rad_memcpy_async((char*)v.base() + (int64_t)g * G, pin, G, s) == RAD_OK);
            REQUIRE(rad_stream_sync(s) == RAD_OK);
        }
    };
    /* How many of granules [g0, g1) hold tag + g at their first and last pages. */
    auto count = [&](VMem& v, int g0, int g1, uint8_t tag) -> int {
        int c = 0;
        for (const int64_t at : { (int64_t)0, G - 4096 }) {
            for (int g = g0; g < g1; ++g)
                if (rad_memcpy_2d_async(rb + (int64_t)g * 64, 64, (char*)v.base() + (int64_t)g * G + at, 4096, 64, 1, s) != RAD_OK) return -1;
            if (rad_stream_sync(s) != RAD_OK) return -1;
            for (int g = g0; g < g1; ++g) c += rb[g * 64] == (uint8_t)(tag + g) && rb[g * 64 + 63] == (uint8_t)(tag + g);
        }
        return c / 2;
    };
    for (int round = 0; round < 4; ++round) {
        hsa_amd_vmem_alloc_handle_t block[3];
        int fd_a[3], fd_b[3];
        for (int k = 0; k < 3; ++k) {
            REQUIRE(hsa_amd_vmem_handle_create(f.pool, (size_t)((cut[k + 1] - cut[k]) * G), MEMORY_TYPE_NONE, 0, &block[k]) == HSA_STATUS_SUCCESS);
            REQUIRE(hsa_amd_vmem_export_shareable_handle(&fd_a[k], block[k], 0) == HSA_STATUS_SUCCESS);
            REQUIRE(hsa_amd_vmem_export_shareable_handle(&fd_b[k], block[k], 0) == HSA_STATUS_SUCCESS);
        }
        VMem a, b;
        REQUIRE(a.reserve(bytes) == RAD_OK);
        REQUIRE(b.reserve(bytes) == RAD_OK);
        std::vector<int64_t> gone;
        VMem::set_unmap_hook([&](const VMem* v, const std::vector<int64_t>& offs) {
            if (v == &a) gone.insert(gone.end(), offs.begin(), offs.end());
        });
        for (int k = 0; k < 3; ++k) {
            REQUIRE(a.import(cut[k] * G, (cut[k + 1] - cut[k]) * G, fd_a[k]) == RAD_OK);
            ::close(fd_a[k]);
        }
        CHECK_EQ(a.committed(), bytes);
        CHECK_EQ(a.import(0, G, fd_b[0]), RAD_E_STATE);        /* over what is backed: refused */
        fill(a, 0, n, 0x10);
        CHECK_EQ(count(a, 0, n, 0x10), n);                     /* every granule its own bytes */
        /* A range over part of the middle block (and part of the last): nothing is unmapped. */
        REQUIRE(a.decommit(6 * G, 8 * G) == RAD_OK);
        CHECK_EQ(a.committed(), bytes);
        CHECK(gone.empty());
        /* The middle block, whole: unmapped as one, flushed, reported once by its offset. */
        REQUIRE(a.decommit(4 * G, 8 * G) == RAD_OK);
        CHECK_EQ(a.committed(), 8 * G);
        CHECK_EQ((int)gone.size(), 1);
        if (!gone.empty()) CHECK_EQ(gone[0], 4 * G);
        CHECK_EQ(count(a, 0, 4, 0x10) + count(a, 12, n, 0x10), 8);   /* the other blocks stay mapped */
        /* Restore: this process's own memory at the same addresses, written with other bytes. */
        REQUIRE(a.commit(4 * G, 8 * G) == RAD_OK);
        usleep(30000);
        fill(a, 4, 12, 0x60);
        usleep(30000);
        /* The owner's blocks, through a second mapping of them: every granule still holds the
         * first fill, each its own bytes. */
        for (int k = 0; k < 3; ++k) {
            REQUIRE(b.import(cut[k] * G, (cut[k + 1] - cut[k]) * G, fd_b[k]) == RAD_OK);
            ::close(fd_b[k]);
        }
        const int b1 = count(b, 0, n, 0x10), b2 = count(b, 0, n, 0x60);
        const int a1 = count(a, 0, 4, 0x10) + count(a, 12, n, 0x10), a2 = count(a, 4, 12, 0x60);
        fprintf(stderr, "round %d: the owner's blocks hold the first fill in %d of %d granules, the restore's bytes in %d; the worker holds the first fill in %d of 8 and its own restore in %d of 8\n",
                round, b1, n, b2, a1, a2);
        CHECK_EQ(b1, n);
        CHECK_EQ(b2, 0);
        CHECK_EQ(a1, 8);
        CHECK_EQ(a2, 8);
        /* A restore that takes a block of the owner's again (what the engine does with a manager):
         * the worker's own memory goes back, a fresh block is imported at the same addresses and
         * written, and it holds exactly that; the first middle block, which the owner still has,
         * is untouched by it. */
        REQUIRE(a.decommit(4 * G, 8 * G) == RAD_OK);
        CHECK_EQ((int)gone.size(), 1);                         /* own granules are not reported */
        hsa_amd_vmem_alloc_handle_t again{};
        int fd_again = -1, fd_again_b = -1;
        REQUIRE(hsa_amd_vmem_handle_create(f.pool, (size_t)(8 * G), MEMORY_TYPE_NONE, 0, &again) == HSA_STATUS_SUCCESS);
        REQUIRE(hsa_amd_vmem_export_shareable_handle(&fd_again, again, 0) == HSA_STATUS_SUCCESS);
        REQUIRE(hsa_amd_vmem_export_shareable_handle(&fd_again_b, again, 0) == HSA_STATUS_SUCCESS);
        REQUIRE(a.import(4 * G, 8 * G, fd_again) == RAD_OK);
        ::close(fd_again);
        usleep(30000);
        fill(a, 4, 12, 0xa0);
        usleep(30000);
        VMem c;
        REQUIRE(c.reserve(bytes) == RAD_OK);
        REQUIRE(c.import(4 * G, 8 * G, fd_again_b) == RAD_OK);
        ::close(fd_again_b);
        CHECK_EQ(count(c, 4, 12, 0xa0), 8);                    /* the fresh block holds the restore */
        CHECK_EQ(count(a, 4, 12, 0xa0), 8);
        CHECK_EQ(count(b, 0, n, 0x10), n);                     /* the first blocks: every byte as filled */
        c.release();
        /* The rest: the three blocks now imported are reported. */
        gone.clear();
        REQUIRE(a.decommit(0, bytes) == RAD_OK);
        CHECK_EQ((int)gone.size(), 3);
        REQUIRE(hsa_amd_vmem_handle_release(again) == HSA_STATUS_SUCCESS);
        CHECK_EQ(a.committed(), (int64_t)0);
        CHECK_EQ(count(b, 0, n, 0x10), n);
        VMem::set_unmap_hook(nullptr);
        a.release();
        b.release();
        for (int k = 0; k < 3; ++k) REQUIRE(hsa_amd_vmem_handle_release(block[k]) == HSA_STATUS_SUCCESS);
    }
    rad_dev_free(pin, RAD_MEM_HOST_PINNED);
    rad_dev_free(rb, RAD_MEM_HOST_PINNED);
    rad_stream_destroy(s);
}

/* Audit 2026-11-16 §3.3: the flush is a 2 MiB allocation, and on a full card, which is when
 * decommits happen, it is the allocation likeliest to fail. a_vmem_flush then still released every
 * unmapped handle, and VMem::decommit still ran the unmap hook, so UNMAPPED went to the manager,
 * which freed the blocks: pages handed out again while this process's stale translations still
 * reach them, the aliasing the flush exists to prevent.
 *
 * On the card, with the real HSA calls; the failure is injected at the flush's allocation
 * (rad_aql_test_fail_flush_alloc). The test is the blocks' owner too, as above. With a failed
 * flush: the decommit reports the failure; the imported block is NOT reported to the hook; this
 * process's own unmapped pages are NOT given back (its fdinfo VRAM does not drop); nothing is
 * mapped there again (a commit and an import are refused while the flush still fails). When the
 * flush works again (the retry): the block is reported, once; the pages go back; a new mapping
 * there holds what is written into it and the owner's block is untouched. */
extern "C" void rad_aql_test_fail_flush_alloc(int n);

static int64_t self_vram_kib() {
    /* Σ drm-memory-vram over this process's distinct DRM clients (amdgpu fdinfo). */
    std::map<std::string, int64_t> by;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/fdinfo", ec)) {
        std::ifstream f(e.path());
        std::string line, id;
        int64_t kib = -1;
        while (std::getline(f, line)) {
            if (line.rfind("drm-client-id:", 0) == 0) id = line.substr(14);
            if (line.rfind("drm-memory-vram:", 0) == 0) kib = atoll(line.c_str() + 16);
        }
        if (!id.empty() && kib >= 0) by[id] = kib;
    }
    int64_t n = 0;
    for (const auto& kv : by) n += kv.second;
    return n;
}

TEST(a_failed_flush_releases_nothing_reports_nothing_and_is_retried) {
    const int64_t G = granule();
    {
        VMem probe;
        REQUIRE(probe.reserve(G) == RAD_OK);
        const int nul = ::open("/dev/null", O_RDONLY);
        const int rc = probe.import(0, G, nul);
        ::close(nul);
        (void)rad_dev_last_error();
        if (rc == RAD_E_UNSUPPORTED) SKIP("the backend imports no VRAM blocks");
    }
    struct Find { hsa_agent_t gpu{}; hsa_amd_memory_pool_t pool{}; } f;
    REQUIRE(hsa_init() == HSA_STATUS_SUCCESS);
    hsa_iterate_agents([](hsa_agent_t a, void* d) {
        Find* f = (Find*)d;
        hsa_device_type_t t;
        hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
        if (t != HSA_DEVICE_TYPE_GPU || f->gpu.handle) return HSA_STATUS_SUCCESS;
        f->gpu = a;
        hsa_amd_agent_iterate_memory_pools(a, [](hsa_amd_memory_pool_t p, void* d) {
            Find* f = (Find*)d;
            hsa_amd_segment_t seg;
            uint32_t fl = 0;
            hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
            hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
            if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !f->pool.handle) f->pool = p;
            return HSA_STATUS_SUCCESS;
        }, f);
        return HSA_STATUS_SUCCESS;
    }, &f);
    REQUIRE(f.pool.handle != 0);
    VMem::set_flush_enabled(true);
    /* 32 granules: [0,16) one imported block of the owner's, [16,32) this process's own commit. */
    const int n = 32, half = 16;
    RadStream s = nullptr;
    REQUIRE(rad_stream_create(&s, 0) == RAD_OK);
    uint8_t* pin = (uint8_t*)rad_dev_alloc(G, RAD_MEM_HOST_PINNED);
    uint8_t* rb = (uint8_t*)rad_dev_alloc((int64_t)n * 64, RAD_MEM_HOST_PINNED);
    auto fill = [&](VMem& v, int g0, int g1, uint8_t tag) {
        for (int g = g0; g < g1; ++g) {
            std::memset(pin, tag + g, (size_t)G);
            rad_dev_host_wrote();
            REQUIRE(rad_memcpy_async((char*)v.base() + (int64_t)g * G, pin, G, s) == RAD_OK);
            REQUIRE(rad_stream_sync(s) == RAD_OK);
        }
    };
    auto count = [&](VMem& v, int g0, int g1, uint8_t tag) -> int {
        for (int g = g0; g < g1; ++g)
            if (rad_memcpy_2d_async(rb + (int64_t)g * 64, 64, (char*)v.base() + (int64_t)g * G, 4096, 64, 1, s) != RAD_OK) return -1;
        if (rad_stream_sync(s) != RAD_OK) return -1;
        int c = 0;
        for (int g = g0; g < g1; ++g) c += rb[g * 64] == (uint8_t)(tag + g);
        return c;
    };
    hsa_amd_vmem_alloc_handle_t block{};
    int fd_a = -1, fd_b = -1;
    REQUIRE(hsa_amd_vmem_handle_create(f.pool, (size_t)(half * G), MEMORY_TYPE_NONE, 0, &block) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_amd_vmem_export_shareable_handle(&fd_a, block, 0) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_amd_vmem_export_shareable_handle(&fd_b, block, 0) == HSA_STATUS_SUCCESS);
    VMem a, b;
    REQUIRE(a.reserve((int64_t)n * G) == RAD_OK);
    REQUIRE(b.reserve((int64_t)n * G) == RAD_OK);
    std::vector<int64_t> gone;
    VMem::set_unmap_hook([&](const VMem* v, const std::vector<int64_t>& offs) {
        if (v == &a) gone.insert(gone.end(), offs.begin(), offs.end());
    });
    REQUIRE(a.import(0, half * G, fd_a) == RAD_OK);
    ::close(fd_a);
    REQUIRE(a.commit(half * G, half * G) == RAD_OK);
    fill(a, 0, n, 0x10);
    REQUIRE_EQ(count(a, 0, n, 0x10), n);
    const int64_t own_kib = half * G / 1024;
    const int64_t before = self_vram_kib();

    /* ---- the flush fails: twice, for the decommit and for the commit's own retry below */
    rad_aql_test_fail_flush_alloc(1);
    const int rc = a.decommit(0, (int64_t)n * G);
    (void)rad_dev_last_error();
    const int64_t after_fail = self_vram_kib();
    fprintf(stderr, "    the flush failed: decommit returned %d, %zu block(s) reported, this process's VRAM %lld -> %lld KiB (its own unmapped pages are %lld KiB), flush_pending %d, retired %lld\n",
            rc, gone.size(), (long long)before, (long long)after_fail, (long long)own_kib, (int)VMem::flush_pending(),
            (long long)VMem::retired_bytes());
    CHECK(rc < 0);                                          /* the caller is told */
    CHECK(gone.empty());                                    /* the owner is not told: no UNMAPPED */
    CHECK(after_fail > before - own_kib / 2);               /* its own pages were not given back */
    CHECK(VMem::flush_pending());
    CHECK_EQ(VMem::retired_bytes(), (int64_t)n * G);
    CHECK_EQ(a.committed(), (int64_t)0);                    /* unmapped all the same */
    /* Nothing is mapped over the stale translations while the flush still fails. */
    rad_aql_test_fail_flush_alloc(2);
    CHECK(a.commit(half * G, half * G) < 0);
    CHECK(a.import(0, half * G, fd_b) < 0);
    (void)rad_dev_last_error();
    CHECK(gone.empty());
    CHECK_EQ(a.committed(), (int64_t)0);
    rad_aql_test_fail_flush_alloc(0);

    /* ---- the flush works again: the retry */
    CHECK_EQ(VMem::retry_flush(), RAD_OK);
    const int64_t after_retry = self_vram_kib();
    fprintf(stderr, "    the retry: %zu block(s) reported, this process's VRAM %lld KiB, flush_pending %d\n", gone.size(),
            (long long)after_retry, (int)VMem::flush_pending());
    CHECK(!VMem::flush_pending());
    CHECK_EQ(VMem::retired_bytes(), (int64_t)0);
    CHECK_EQ((int)gone.size(), 1);                          /* reported now, once */
    if (!gone.empty()) CHECK_EQ(gone[0], (int64_t)0);
    CHECK(after_retry <= before - own_kib / 2);             /* and its own pages went back */
    CHECK_EQ(VMem::retry_flush(), RAD_OK);
    CHECK_EQ((int)gone.size(), 1);
    /* A restore there is this process's own memory; the owner's block keeps the first fill. */
    REQUIRE(a.commit(0, (int64_t)n * G) == RAD_OK);
    usleep(30000);
    fill(a, 0, n, 0x60);
    usleep(30000);
    REQUIRE(b.import(0, half * G, fd_b) == RAD_OK);
    ::close(fd_b);
    CHECK_EQ(count(a, 0, n, 0x60), n);
    CHECK_EQ(count(b, 0, half, 0x10), half);
    CHECK_EQ(count(b, 0, half, 0x60), 0);
    REQUIRE(a.decommit(0, (int64_t)n * G) == RAD_OK);
    CHECK_EQ((int)gone.size(), 1);                          /* own granules are not reported */
    VMem::set_unmap_hook(nullptr);
    a.release();
    b.release();
    REQUIRE(hsa_amd_vmem_handle_release(block) == HSA_STATUS_SUCCESS);
    rad_dev_free(pin, RAD_MEM_HOST_PINNED);
    rad_dev_free(rb, RAD_MEM_HOST_PINNED);
    rad_stream_destroy(s);
}
#endif

/* Audit 2026-11-16 §3.4: in this container the memlock limit is 8 MiB whatever the unit file says,
 * so the mlock2 of every pool chunk a worker maps failed, each with its own warning: about 3,100
 * lines since the cut-over. The lock is not needed for the card to reach the range (the driver's
 * registration does that; mlock only keeps the pages from being swapped), so a refusal is said
 * once, with what it costs, and later ranges are mapped without asking again. On the card: two
 * ranges of a memory file under a memlock limit too small for either; one warning; and both still
 * carry data to the card and back. */
TEST(shared_file_ranges_refused_the_memlock_limit_warn_once_and_still_reach_the_card) {
    if (rad::device_is_host()) SKIP("the host backend maps no file ranges for a card");
    const int64_t bytes = 4 * MiB;
    const int fd = ::memfd_create("xw-mlock", 0);
    REQUIRE(fd >= 0 && ::ftruncate(fd, (off_t)(2 * bytes)) == 0);
    struct rlimit old {};
    REQUIRE(::getrlimit(RLIMIT_MEMLOCK, &old) == 0);
    struct rlimit tiny = old;
    tiny.rlim_cur = 64 * 1024;                      /* no 4 MiB range fits */
    REQUIRE(::setrlimit(RLIMIT_MEMLOCK, &tiny) == 0);
    void* a = nullptr;
    void* b = nullptr;
    const std::string log = stderr_of([&] {
        a = rad_dev_map_file(fd, 0, bytes);
        b = rad_dev_map_file(fd, bytes, bytes);
    });
    (void)::setrlimit(RLIMIT_MEMLOCK, &old);
    REQUIRE(a != nullptr);
    REQUIRE(b != nullptr);
    int warnings = 0;
    for (size_t at = log.find("locked against swap"); at != std::string::npos; at = log.find("locked against swap", at + 1)) ++warnings;
    fprintf(stderr, "    %d warning(s) for two ranges\n", warnings);
    CHECK_EQ(warnings, 1);
    CHECK(has(log, "RLIMIT_MEMLOCK"));
    /* Unlocked, the ranges are still the card's to read and write. */
    RadStream s = nullptr;
    REQUIRE(rad_stream_create(&s, 0) == RAD_OK);
    void* dev = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    REQUIRE(dev != nullptr);
    std::memset(a, 0x5a, (size_t)bytes);
    std::memset(b, 0, (size_t)bytes);
    rad_dev_host_wrote();
    REQUIRE(rad_memcpy_async(dev, a, bytes, s) == RAD_OK);
    REQUIRE(rad_memcpy_async(b, dev, bytes, s) == RAD_OK);
    REQUIRE(rad_stream_sync(s) == RAD_OK);
    CHECK_EQ((int)((uint8_t*)b)[0], 0x5a);
    CHECK_EQ((int)((uint8_t*)b)[bytes - 1], 0x5a);
    rad_dev_free(dev, RAD_MEM_DEVICE);
    rad_dev_free(a, RAD_MEM_HOST_MAPPED);
    rad_dev_free(b, RAD_MEM_HOST_MAPPED);
    rad_stream_destroy(s);
    ::close(fd);
}

/* Audit 2026-11-16 §6.4: a worker that held 16 GiB of registered RAM copies took seconds between
 * its exit save and its exit (the restart at 03:50 was still tearing down 4 s after its save), and
 * the registered ranges were the suspect. Measured here on the card, each way in a process of its
 * own (this binary run again with XW_TEARDOWN): map XW_TEARDOWN_TEST_GIB (2) of pool-sized chunks
 * through rad_dev_map_file, then either free them one by one and exit, or exit with them mapped.
 * Both take hundredths of a second for 2 GiB (0.022 s and 0.015 s when this was written): about
 * 0.2 s for 16 GiB either way. Unregistering the copies is not where the seconds go, and this
 * test keeps it so: either way must stay under half a second a GiB. */
static double teardown_child(const char* how, int gib, double* map_s) {
    char self[4096] = {};
    const ssize_t n = ::readlink("/proc/self/exe", self, sizeof self - 1);
    if (n <= 0) return -1;
    int out[2];
    if (::pipe(out) != 0) return -1;
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(out[1], 1);
        ::close(out[0]);
        ::setenv("XW_TEARDOWN", how, 1);
        ::setenv("XW_TEARDOWN_GIB", std::to_string(gib).c_str(), 1);
        ::execl(self, self, "xw_teardown_child", (char*)nullptr);
        ::_exit(127);
    }
    ::close(out[1]);
    /* The child prints "mapped <seconds>" when its ranges are registered and "go <monotonic ns>"
     * just before it starts to leave. */
    std::string text;
    char buf[256];
    for (ssize_t k; (k = ::read(out[0], buf, sizeof buf)) > 0;) text.append(buf, (size_t)k);
    ::close(out[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    const uint64_t gone = rad_mono_ns();
    if (text.find("noroom") != std::string::npos) return -2;
    const size_t g = text.find("go ");
    const size_t m = text.find("mapped ");
    if (g == std::string::npos || !WIFEXITED(st) || WEXITSTATUS(st) != 0) return -1;
    if (map_s && m != std::string::npos) *map_s = atof(text.c_str() + m + 7);
    return (double)(gone - strtoull(text.c_str() + g + 3, nullptr, 10)) / 1e9;
}

TEST(xw_teardown_child) {
    const char* how = getenv("XW_TEARDOWN");
    if (!how) SKIP("a helper process of the teardown measurement");
    const int gib = atoi(getenv("XW_TEARDOWN_GIB"));
    const int64_t chunk = 256 * MiB;
    std::vector<void*> maps;
    std::vector<int> fds;
    const uint64_t t0 = rad_mono_ns();
    for (int k = 0; k < gib * 4; ++k) {
        const int fd = ::memfd_create("xw-teardown", 0);
        REQUIRE(fd >= 0 && ::fallocate(fd, 0, 0, (off_t)chunk) == 0);
        void* p = rad_dev_map_file(fd, 0, chunk);
        REQUIRE(p != nullptr);
        maps.push_back(p);
        fds.push_back(fd);
    }
    /* "vmem-release" / "vmem-leave": instead, an elastic pool of that size committed granule by
     * granule (as the KV pool and an unshared weights pool are), released in order or left. */
    VMem pool;
    const bool vmem = !strncmp(how, "vmem", 4);
    if (vmem) {
        for (void* p : maps) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
        maps.clear();
        /* XW_TEARDOWN_GIB counts quarter GiB here: the card is usually nearly full. */
        REQUIRE(pool.reserve((int64_t)gib * 256 * MiB) == RAD_OK);
        if (pool.commit(0, (int64_t)gib * 256 * MiB) != RAD_OK) {
            (void)rad_dev_last_error();
            printf("noroom\n");
            fflush(stdout);
            ::_exit(0);
        }
    }
    printf("mapped %.3f\n", (double)(rad_mono_ns() - t0) / 1e9);
    printf("go %llu\n", (unsigned long long)rad_mono_ns());
    fflush(stdout);
    if (!strcmp(how, "vmem-release")) pool.release();
    if (!strcmp(how, "free")) {
        for (void* p : maps) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
        for (int fd : fds) ::close(fd);
    }
    CHECK(true);
    ::_exit(0);          /* "leave": with the ranges mapped, the kernel takes them down */
}

TEST(registered_ram_copies_are_torn_down_in_hundredths_of_a_second_a_gib) {
    if (rad::device_is_host()) SKIP("the host backend registers nothing with a card");
    const int gib = getenv("XW_TEARDOWN_TEST_GIB") ? atoi(getenv("XW_TEARDOWN_TEST_GIB")) : 2;
    double map_free = 0, map_leave = 0;
    const double freed = teardown_child("free", gib, &map_free);
    const double left = teardown_child("leave", gib, &map_leave);
    REQUIRE(freed >= 0);
    REQUIRE(left >= 0);
    fprintf(stderr, "    %d GiB of registered pool chunks (mapped in %.2f s): freed one by one and exited in %.3f s; "
                    "exited with them mapped in %.3f s\n", gib, map_free, freed, left);
    CHECK(freed < 0.5 * gib);
    CHECK(left < 0.5 * gib);
}

/* The same for device memory: an elastic pool committed 2 MiB at a time, released in order
 * (VMem::release: one unmap a granule, then the flush) or left to the kernel at exit. */
TEST(committed_vmem_teardown_measured_released_against_left_at_exit) {
    if (rad::device_is_host()) SKIP("the host backend's elastic memory is plain host memory");
    const int quarters = getenv("XW_TEARDOWN_TEST_QUARTERS") ? atoi(getenv("XW_TEARDOWN_TEST_QUARTERS")) : 2;
    double m1 = 0, m2 = 0;
    const double released = teardown_child("vmem-release", quarters, &m1);
    const double left = teardown_child("vmem-leave", quarters, &m2);
    if (released == -2 || left == -2) SKIP("the card has no room for the measurement");
    REQUIRE(released >= 0);
    REQUIRE(left >= 0);
    const double gib = quarters / 4.0;
    fprintf(stderr, "    %.2f GiB of VMem committed in 2 MiB granules (in %.2f s): released granule by granule and exited in "
                    "%.3f s (%.2f s a GiB); exited with it committed in %.3f s (%.2f s a GiB)\n", gib, m1, released,
            released / gib, left, left / gib);
    CHECK(left < 2.0 * gib + 0.5);
}

/* --mem-vram-decommit off: decommit unbacks nothing and nothing is counted as freed. */
TEST(with_decommits_off_a_decommit_gives_nothing_back) {
    const int64_t G = granule();
    VMem v;
    if (v.reserve(4 * G) != RAD_OK) return;
    REQUIRE(v.commit(0, 4 * G) == RAD_OK);
    VMem::set_decommit_enabled(false);
    CHECK_EQ(v.decommit(0, 2 * G), (int)RAD_OK);
    CHECK_EQ(v.committed(), 4 * G);
    CHECK(v.is_committed(0, 4 * G));
    VMem::set_decommit_enabled(true);
    CHECK_EQ(v.decommit(0, 2 * G), (int)RAD_OK);
    CHECK_EQ(v.committed(), 2 * G);
}

RAD_TEST_MAIN()

/* The RAM copies (docs/MANAGER.md §7.2): a parked group is copied to host chunks from the manager's
 * pool before its unmap and copied back at its restore instead of a read of the file; a copy that
 * is still good makes the next park a bare decommit. Here the chunks are memfds as the pool hands
 * them out, mapped with mmap (the host backend pins nothing). */
TEST(parked_layers_restore_from_their_ram_copies_over_a_hundred_cycles_and_fall_back_to_the_file) {
    /* Host backend only: this case maps its chunks with a plain mmap, which a card cannot reach (a
     * copy into them faults; the engine pins its chunks with rad_dev_map_file, and its card path
     * is proven live, docs/MEMORY_PRESSURE.md Stage 6). */
    if (!rad::device_is_host()) SKIP("the test's chunks are pageable: host backend only");
    Fixture f(6, scratch("xw-ram"));
    REQUIRE(f.reference != 0);
    const int64_t cb = 256 * KiB;   /* small chunks: groups straddle them */
    int asks = 0;
    std::vector<int> owned;   /* the "manager's" descriptors */
    auto ask = [&](int64_t bytes) -> std::shared_ptr<mp::ChunkList> {
        ++asks;
        std::vector<int> fds;
        for (int64_t got = 0; got < bytes; got += cb) {
            const int fd = ::memfd_create("ram-chunk", MFD_CLOEXEC);
            if (fd < 0 || ::fallocate(fd, 0, 0, cb) != 0) { CHECK(false); return nullptr; }
            owned.push_back(fd);
            fds.push_back(::fcntl(fd, F_DUPFD_CLOEXEC, 0));
        }
        return std::make_shared<mp::ChunkList>(fds, (uint64_t)cb);
    };
    int maps = 0, unmaps = 0;
    f.xw.enable_ram(2);   /* the copy-back split over two streams; one stream is the live default */
    f.xw.set_ram_source(ask);
    f.xw.set_ram_mapper(
        [&](int fd, int64_t bytes) -> void* {
            void* p = ::mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (p == MAP_FAILED) return nullptr;
            ++maps;
            return p;
        },
        [&](void* p, int64_t bytes) { ::munmap(p, (size_t)bytes); ++unmaps; });
    std::mt19937 rng(11);
    int64_t from_ram = 0, from_file = 0;
    for (int cycle = 0; cycle < 100; ++cycle) {
        const int64_t want = (int64_t)(rng() % 7 + 1) * granule() * 2;
        const std::vector<int32_t> tail = f.xw.tail_for(want);
        REQUIRE(!tail.empty());
        const mp::XWeights::ParkResult p = f.xw.park(tail, "the test");
        CHECK(p.refused.empty());
        f.scribble_parked();
        if (cycle == 40) CHECK(f.xw.drop_ram("the test") > 0);   /* the manager reclaims: the file again */
        const mp::XWeights::RestoreResult r = f.xw.restore("the test");
        CHECK_EQ(r.st, (int)RAD_OK);
        CHECK_EQ(r.bytes, p.bytes);
        from_ram += r.ram_bytes;
        from_file += r.read_bytes;
        if (cycle == 40) CHECK_EQ(r.ram_bytes, (int64_t)0);
        CHECK_EQ(f.region_sum(), f.reference);
    }
    CHECK(from_ram > 0);
    CHECK(from_file > 0);   /* the cycle after the reclaim */
    CHECK(from_ram > 10 * from_file);
    CHECK(asks >= 2);       /* once, and again after the reclaim */
    CHECK_EQ(unmaps, maps - (int)f.xw.report()["ram"].value("chunks", (int64_t)0));
    /* A RAM copy that went bad is caught by the restore check and read from the file. */
    const auto t = f.xw.tail_for(INT64_MAX);
    REQUIRE_EQ(f.xw.park(t, "the test").groups, (int)t.size());
    for (int fd : owned) {   /* every chunk's first page flipped */
        std::vector<char> junk(4096, (char)0x5a);
        REQUIRE(::pwrite(fd, junk.data(), junk.size(), 0) == (ssize_t)junk.size());
    }
    f.scribble_parked();
    const mp::XWeights::RestoreResult r = f.xw.restore("the test");
    CHECK_EQ(r.st, (int)RAD_OK);
    CHECK(r.reread_groups > 0);
    CHECK_EQ(f.region_sum(), f.reference);
    CHECK_EQ(f.xw.report().value("verify_failures", (int64_t)-1), (int64_t)0);
    (void)f.xw.drop_ram("the test");
    for (int fd : owned) ::close(fd);
}

namespace {
void configure_ram_only(Fixture& f, mp::XWeights& xw, int64_t spill_cap) {
    auto groups = f.xw.groups();
    for (auto& g : groups) {
        g.runs.clear(); g.need = g.covered = 0; g.unsourced = g.parkable = false;
        g.ram_off = -1; g.source = mp::Source::None;
    }
    mp::XWeights::Config c;
    c.ram = true; c.verify = true; c.check_ms = 0; c.window = 64 * KiB;
    c.spill_dir = f.dir + "/disk-fallback"; c.spill_cap = spill_cap;
    xw.configure(c, &f.pools.weights(), std::move(groups));
    for (size_t i = 0; i < f.units.size(); ++i)
        xw.note(f.region_off + f.layout.off[i], f.units[i].bytes, mp::Source::None, -1, 0);
    xw.finish_load();
}
void provide_test_ram(mp::XWeights& xw) {
    xw.set_ram_source([](int64_t bytes) {
        const int64_t cb = granule();
        std::vector<int> fds;
        for (int64_t n = 0; n < bytes; n += cb) {
            const int fd = ::memfd_create("ram-only-test", MFD_CLOEXEC);
            if (fd < 0 || ::ftruncate(fd, cb) != 0) { CHECK(false); return std::shared_ptr<mp::ChunkList>{}; }
            fds.push_back(fd);
        }
        return std::make_shared<mp::ChunkList>(std::move(fds), cb);
    });
    if (!rad::device_is_host()) return; // Production maps and pins memfds with rad_dev_map_file.
    xw.set_ram_mapper([](int fd, int64_t n) -> void* {
        void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        return p == MAP_FAILED ? nullptr : p;
    }, [](void* p, int64_t n) { ::munmap(p, n); });
}
int spill_files(const std::string& dir) {
    int n = 0;
    if (std::filesystem::exists(dir)) for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().filename().string().find("park-") == 0) ++n;
    return n;
}
}

TEST(ram_only_weights_never_decommit_without_a_verified_backing_copy) {
    Fixture f(2, scratch("ram-only-refusal"));
    mp::XWeights xw; configure_ram_only(f, xw, 0);
    const auto tail = xw.tail_for(INT64_MAX);
    REQUIRE(!tail.empty());
    auto result = xw.park(tail, "no RAM and disk disabled");
    CHECK_EQ(result.groups, 0); CHECK(!result.refused.empty());
    CHECK_EQ(f.region_sum(), f.reference);
    CHECK_EQ(xw.parked_bytes(), 0);
}
TEST(ram_only_weights_use_ram_first_and_keep_it_when_fallback_is_full) {
    Fixture f(2, scratch("ram-only-first"));
    mp::XWeights xw; configure_ram_only(f, xw, 0); provide_test_ram(xw);
    const auto tail = xw.tail_for(INT64_MAX);
    REQUIRE_EQ(xw.park(tail, "RAM first").groups, (int)tail.size());
    CHECK_EQ(spill_files(f.dir + "/disk-fallback"), 0);
    CHECK_EQ(xw.drop_ram("disk budget unavailable"), 0);
    for (const auto& g : xw.groups()) CHECK(g.ram);
    const auto result = xw.restore("RAM retained");
    CHECK_EQ(result.st, RAD_OK); CHECK(result.ram_bytes > 0); CHECK_EQ(result.read_bytes, 0);
    CHECK_EQ(f.region_sum(), f.reference);
}
TEST(ram_only_weights_spill_only_as_fallback_and_remove_the_copy_on_restore) {
    Fixture f(2, scratch("ram-only-spill"));
    mp::XWeights xw; configure_ram_only(f, xw, 64 * MiB);
    const auto tail = xw.tail_for(INT64_MAX);
    REQUIRE_EQ(xw.park(tail, "RAM unavailable").groups, (int)tail.size());
    CHECK_EQ(spill_files(f.dir + "/disk-fallback"), (int)tail.size());
    const auto result = xw.restore("disk fallback");
    REQUIRE_EQ(result.st, RAD_OK); CHECK(result.read_bytes > 0); CHECK_EQ(result.ram_bytes, 0);
    CHECK_EQ(f.region_sum(), f.reference);
    CHECK_EQ(spill_files(f.dir + "/disk-fallback"), 0);
}
TEST(reclaiming_the_only_ram_copy_writes_a_bounded_disk_fallback_first) {
    Fixture f(2, scratch("ram-only-reclaim"));
    mp::XWeights xw; configure_ram_only(f, xw, 64 * MiB); provide_test_ram(xw);
    const auto tail = xw.tail_for(INT64_MAX);
    REQUIRE_EQ(xw.park(tail, "RAM first").groups, (int)tail.size());
    REQUIRE(xw.drop_ram("host RAM pressure") > 0);
    CHECK_EQ(spill_files(f.dir + "/disk-fallback"), (int)tail.size());
    REQUIRE_EQ(xw.restore("after host reclaim").st, RAD_OK);
    CHECK_EQ(f.region_sum(), f.reference);
    CHECK_EQ(spill_files(f.dir + "/disk-fallback"), 0);
}
TEST(partial_disk_capacity_rolls_back_reclaim_and_preserves_every_ram_copy) {
    Fixture f(2, scratch("ram-only-partial-reclaim"));
    mp::XWeights xw; configure_ram_only(f, xw, granule()); provide_test_ram(xw);
    const auto tail = xw.tail_for(INT64_MAX);
    REQUIRE_EQ(xw.park(tail, "RAM first").groups, (int)tail.size());
    CHECK_EQ(xw.drop_ram("not enough disk for all parked groups"), 0);
    CHECK_EQ(spill_files(f.dir + "/disk-fallback"), 0);
    for (const auto& g : xw.groups()) CHECK(g.ram);
    const auto result = xw.restore("reclaim rollback");
    REQUIRE_EQ(result.st, RAD_OK); CHECK(result.ram_bytes > 0);
    CHECK_EQ(f.region_sum(), f.reference);
}
TEST(parking_disk_budget_is_shared_and_reclaims_only_unlocked_orphans) {
    const std::string dir = scratch("park-disk-cap");
    std::string why;
    auto first = mp::WeightSpill::reserve(dir, 8192, 12288, 0, &why);
    REQUIRE(first);
    CHECK(!mp::WeightSpill::reserve(dir, 8192, 12288, 0, &why));
    // A closed/unlocked file is precisely the observable state left by a crashed writer.
    const auto orphan = dir + "/park-orphan";
    const int fd = ::open(orphan.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    REQUIRE(fd >= 0); REQUIRE_EQ(::ftruncate(fd, 8192), 0); ::close(fd);
    auto second = mp::WeightSpill::reserve(dir, 4096, 12288, 0, &why);
    REQUIRE(second); CHECK(!std::filesystem::exists(orphan));
    CHECK_EQ(spill_files(dir), 2);
    first.reset(); second.reset(); CHECK_EQ(spill_files(dir), 0);
    std::filesystem::remove_all(dir);
}

TEST(parking_disk_budget_serializes_concurrent_reservations_and_checks_io_bounds) {
    const auto dir = scratch("parking-concurrent");
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::atomic<int> ready{0};
    std::vector<std::future<bool>> futures;
    for (int i = 0; i < 8; ++i) futures.push_back(std::async(std::launch::async, [&] {
        std::string why;
        auto copy = mp::WeightSpill::reserve(dir, 4096, 8192, 0, &why);
        ++ready; gate.wait(); return bool(copy);
    }));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (ready < 8 && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    CHECK_EQ(ready.load(), 8);
    CHECK_EQ(spill_files(dir), 2);
    release.set_value();
    int successes = 0; for (auto& f : futures) successes += f.get();
    CHECK_EQ(successes, 2); CHECK_EQ(spill_files(dir), 0);
    std::string why;
    auto copy = mp::WeightSpill::reserve(dir, 8192, 8192, 0, &why);
    REQUIRE(copy);
    void *input = nullptr, *output = nullptr;
    REQUIRE_EQ(::posix_memalign(&input, 4096, 8192), 0);
    REQUIRE_EQ(::posix_memalign(&output, 4096, 8192), 0);
    std::memset(input, 0x6a, 8192);
    CHECK(copy->write(input, 8192, 0)); CHECK(copy->seal());
    CHECK(copy->read(output, 8192, 0)); CHECK(std::memcmp(input, output, 8192) == 0);
    CHECK(!copy->write(input, 4096, 8192)); CHECK(!copy->read(output, 4096, 8192));
    std::free(input); std::free(output); copy.reset(); std::filesystem::remove_all(dir);
}
