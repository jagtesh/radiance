/* mempress_host_test.cpp -- Stage 3 of the memory pressure manager (docs/MEMORY_PRESSURE.md §12.3):
 * the elastic host store (core/mempress/hoststore.h). Segments pinned on demand, runs that stay
 * inside a segment, the cap and the room function, rung H1 (free segments of every class given
 * back before a refusal), idle segments unpinned after --mem-store-idle-ms, and the accounting
 * /admin/mem reports. A fake pin backend counts every pin; no device. The KV executor's tests are
 * in mem_test (park and restore through IdleTiers/TierExec, elastic chunks). */
#include "mempress/hoststore.h"
#include "rad_core.h"
#include "rad_test.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t KiB = 1024;

/* A pin backend that counts and remembers every allocation. */
struct Backend {
    std::map<void*, int64_t> live;
    int64_t pins = 0, unpins = 0;
    uint64_t now = 1;
    mp::HostStore::Options opts(int64_t segment, int64_t cap = -1, int64_t idle_ms = 5000) {
        mp::HostStore::Options o;
        o.segment_bytes = segment;
        o.cap_bytes = cap;
        o.idle_ms = idle_ms;
        o.pin = [this](const char*, int64_t bytes) -> void* {
            void* p = std::malloc((size_t)bytes);
            live[p] = bytes;
            ++pins;
            return p;
        };
        o.unpin = [this](void* p) { live.erase(p); std::free(p); ++unpins; };
        o.now = [this] { return now; };
        return o;
    }
    int64_t bytes() const {
        int64_t b = 0;
        for (const auto& kv : live) b += kv.second;
        return b;
    }
};

}  /* namespace */

TEST(segments_are_pinned_as_slots_are_taken_and_a_run_stays_in_its_segment) {
    Backend be;
    mp::HostStore st(be.opts(4 * KiB));
    auto p = st.open("kv_entry", KiB);
    REQUIRE(p != nullptr);
    CHECK_EQ(p->slots_per_segment(), 4);
    CHECK_EQ(be.pins, 0);                       /* nothing up front */
    int32_t got = 0;
    CHECK_EQ(p->alloc_run(6, &got), 0);
    CHECK_EQ(got, 4);                           /* the run ends with its segment */
    CHECK_EQ(p->alloc_run(2, &got), 4);
    CHECK_EQ(got, 2);
    CHECK_EQ(be.pins, 2);
    CHECK_EQ(p->pinned_bytes(), 8 * KiB);
    CHECK_EQ(p->used_bytes(), 6 * KiB);
    /* Inside a segment slots are adjacent; across one they need not be. */
    CHECK((char*)p->at(5) == (char*)p->at(4) + KiB);
    CHECK((char*)p->at(3) == (char*)p->at(0) + 3 * KiB);
    std::memset(p->at(5), 0x5a, KiB);
    CHECK(p->in_use(5));
    CHECK(!p->in_use(6));
    CHECK(p->at(9) == nullptr);                 /* no such segment */
    p->free(5);
    p->free(5);                                 /* a double free is ignored */
    CHECK_EQ(p->used_slots(), 5);
    const mp::HostStore::Stats s = st.stats();
    CHECK_EQ(s.pinned_bytes, 8 * KiB);
    CHECK_EQ(s.used_bytes, 5 * KiB);
    CHECK_EQ(s.segments, 2);
    REQUIRE_EQ(s.classes.size(), 1u);
    CHECK_EQ(s.classes[0].name, std::string("kv_entry"));
}

TEST(a_slot_larger_than_a_segment_gets_a_segment_of_its_own_size) {
    Backend be;
    mp::HostStore st(be.opts(4 * KiB));
    auto p = st.open("snapshot", 6 * KiB);
    CHECK_EQ(p->slots_per_segment(), 1);
    CHECK_EQ(p->segment_bytes(), 6 * KiB);
    CHECK_EQ(p->alloc(), 0);
    CHECK_EQ(p->alloc(), 1);
    CHECK_EQ(be.bytes(), 12 * KiB);
}

TEST(the_cap_refuses_and_frees_of_every_class_are_given_back_first) {
    Backend be;
    mp::HostStore st(be.opts(4 * KiB, /*cap=*/8 * KiB));
    auto a = st.open("kv_entry", KiB);
    auto b = st.open("snapshot", 2 * KiB);
    CHECK_EQ(a->capacity(), 8);
    for (int i = 0; i < 8; ++i) CHECK_EQ(a->alloc(), i);
    CHECK(a->full());
    CHECK_EQ(a->alloc(), -1);
    CHECK_EQ(a->refusals(), 1);
    CHECK_EQ(b->capacity(), 0);
    CHECK_EQ(b->alloc(), -1);
    /* A wholly free segment of the other class is given back to make room (H1). */
    for (int i = 4; i < 8; ++i) a->free(i);
    CHECK_EQ(b->capacity(), 2);                 /* counts the segment a pin would trim */
    CHECK_EQ(b->alloc(), 0);
    CHECK_EQ(a->pinned_bytes(), 4 * KiB);
    CHECK_EQ(st.stats().trims, 1);
    CHECK_EQ(st.pinned_bytes(), 8 * KiB);
    CHECK(be.bytes() <= 8 * KiB);
}

TEST(the_room_function_bounds_what_is_pinned) {
    Backend be;
    int64_t room = 5 * KiB;
    mp::HostStore::Options o = be.opts(4 * KiB);
    o.room = [&room] { return room; };
    mp::HostStore st(std::move(o));
    auto p = st.open("kv_entry", KiB);
    CHECK_EQ(p->capacity(), 4);
    for (int i = 0; i < 4; ++i) CHECK_EQ(p->alloc(), i);
    room = 1 * KiB;                             /* the host's free memory fell */
    CHECK_EQ(p->alloc(), -1);
    room = 64 * KiB;
    CHECK_EQ(p->alloc(), 4);
}

TEST(an_idle_segment_is_unpinned_after_the_idle_time_and_its_index_reused) {
    Backend be;
    mp::HostStore st(be.opts(2 * KiB, -1, /*idle_ms=*/10));
    auto p = st.open("kv_entry", KiB);
    for (int i = 0; i < 6; ++i) CHECK_EQ(p->alloc(), i);
    CHECK_EQ(be.pins, 3);
    p->free(2);
    p->free(3);                                 /* segment 1 wholly free */
    be.now += 9 * 1000000ull;
    CHECK_EQ(st.tick(), 0);
    be.now += 2 * 1000000ull;
    CHECK_EQ(st.tick(), 1);
    CHECK_EQ(be.unpins, 1);
    CHECK_EQ(p->pinned_bytes(), 4 * KiB);
    CHECK(p->at(2) == nullptr);
    CHECK(p->at(4) != nullptr);                 /* the others keep their ids */
    /* A slot used again before the idle time keeps its segment. */
    p->free(5);
    be.now += 5 * 1000000ull;
    CHECK_EQ(p->alloc(), 5);
    be.now += 50 * 1000000ull;
    CHECK_EQ(st.tick(), 0);
    /* The next segment reuses the free index. */
    int32_t got = 0;
    CHECK_EQ(p->alloc_run(2, &got), 2);
    CHECK_EQ(got, 2);
    CHECK_EQ(be.pins, 4);
    /* trim_idle gives back every wholly free segment at once. */
    p->free(2);
    p->free(3);
    CHECK_EQ(st.trim_idle(), 2 * KiB);
}

TEST(a_pool_destroyed_unpins_its_segments_and_the_store_forgets_it) {
    Backend be;
    mp::HostStore st(be.opts(4 * KiB));
    {
        auto p = st.open("kv_entry", KiB);
        for (int i = 0; i < 6; ++i) (void)p->alloc();
        CHECK_EQ(be.pins, 2);
    }
    CHECK_EQ(be.unpins, 2);
    CHECK_EQ(st.pinned_bytes(), 0);
    CHECK(st.stats().classes.empty());
    CHECK(st.open("none", 0) == nullptr);
}

TEST(a_failed_pin_is_a_refusal_not_a_crash) {
    Backend be;
    mp::HostStore::Options o = be.opts(4 * KiB);
    o.pin = [](const char*, int64_t) -> void* { return nullptr; };
    mp::HostStore st(std::move(o));
    auto p = st.open("kv_entry", KiB);
    int32_t got = 7;
    CHECK_EQ(p->alloc_run(3, &got), -1);
    CHECK_EQ(got, 0);
    CHECK_EQ(p->refusals(), 1);
    CHECK_EQ(st.stats().refusals, 1);
}

RAD_TEST_MAIN()
