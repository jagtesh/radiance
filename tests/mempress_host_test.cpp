/* mempress_host_test.cpp -- Stage 3 of the memory pressure manager (docs/MEMORY_PRESSURE.md §12.3):
 * the elastic host store (core/mempress/hoststore.h). Segments pinned on demand, runs that stay
 * inside a segment, the cap and the room function, rung H1 (free segments of every class given
 * back before a refusal), idle segments unpinned after --mem-store-idle-ms, and the accounting
 * /admin/mem reports. A fake pin backend counts every pin; no device. The KV executor's tests are
 * in mem_test (park and restore through IdleTiers/TierExec, elastic chunks). */
#include "mempress/hoststore.h"
#include "mempress/kvsave.h"
#include "rad_core.h"
#include "rad_internal.h"
#include "rad_test.h"

#include <sstream>
#include <fstream>
#include <sys/mman.h>
#include <sys/resource.h>
#include <csignal>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <thread>
#include <unordered_set>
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

TEST(control_reader_reclaim_returns_when_the_allocator_holds_the_store_lock) {
    int64_t reclaimed = -1;
    mp::HostStore* store = nullptr;
    mp::HostStore::Options opts;
    opts.segment_bytes = 4 * KiB;
    opts.pin = [&](const char*, int64_t) -> void* {
        std::thread reply_reader([&] { reclaimed = store->try_trim_idle(); });
        reply_reader.join();
        return nullptr;
    };
    mp::HostStore host(std::move(opts));
    store = &host;
    auto slots = host.open("kv_entry", KiB);
    CHECK_EQ(slots->alloc(), -1);
    CHECK_EQ(reclaimed, 0);
}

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


/* ================================================================== the KV save file (kvsave.h)
 *
 * The format alone, no cache: records written and read back with their checksums, every way a
 * file is refused (another model, other weights, another layout, a torn write, a damaged
 * header), a damaged record caught at read, and the housekeeping of a save directory. */
namespace {

std::string kv_dir() {
    char t[] = "/dev/shm/radiance-kvsave-host-XXXXXX";
    const char* d = mkdtemp(t);
    return d ? d : "";
}

mp::SaveIdentity kv_id() {
    mp::SaveIdentity id;
    id.served = "swift.v2";
    id.lineage = "0123456789abcdef";
    id.layout = "v1 arch=test kv=fp8";
    id.entry_bytes = 5000;          /* not a page multiple: padding is exercised */
    id.block_tokens = 16;
    id.snapshot_bytes = 9000;
    return id;
}

std::vector<char> blob(int64_t n, int seed) {
    std::vector<char> v((size_t)n);
    for (int64_t i = 0; i < n; ++i) v[(size_t)i] = (char)((i * 131 + seed * 7919) ^ (i >> 7));
    return v;
}

/* Writes `ne` entries and `ns` snapshots; returns the file. */
std::string write_save(const std::string& dir, const mp::SaveIdentity& id, int ne, int ns,
                       const std::string& name = "swift_v2.1.100.rkv") {
    mp::SaveWriter w;
    std::string why;
    if (!w.open(dir, name, false, &why)) return "";
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    for (int i = 0; i < ne; ++i) {
        mp::SavedEntryMeta m;
        const std::vector<char> b = blob(id.entry_bytes, i);
        if (!w.add(b.data(), (uint64_t)b.size(), &m.off, &m.sum)) return "";
        m.key = BlockHash{ (uint64_t)i + 1, 77 };
        if (i > 0) m.parent = BlockHash{ (uint64_t)i, 77 };
        m.depth = (uint32_t)i;
        m.age_ns = 1000ull * (uint64_t)i;
        m.bytes = (uint64_t)b.size();
        for (int t = 0; t < id.block_tokens; ++t) m.tokens.push_back(i * 100 + t);
        em.push_back(m);
    }
    for (int i = 0; i < ns; ++i) {
        mp::SavedSnapMeta q;
        const std::vector<char> b = blob(id.snapshot_bytes, 1000 + i);
        if (!w.add(b.data(), (uint64_t)b.size(), &q.off, &q.sum)) return "";
        q.key = BlockHash{ (uint64_t)i + 1, 77 };
        q.pos = 16 * (i + 1);
        q.bytes = (uint64_t)b.size();
        sm.push_back(q);
    }
    if (!w.finish(id, em, sm, &why)) return "";
    return w.path();
}

}  /* namespace */

TEST(kv_save_records_come_back_with_their_tokens_links_and_checksums) {
    const std::string dir = kv_dir();
    REQUIRE(!dir.empty());
    const mp::SaveIdentity id = kv_id();
    const std::string path = write_save(dir, id, 5, 2);
    REQUIRE(!path.empty());
    CHECK(!std::filesystem::exists(path + ".tmp"));
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = true;
    std::string why;
    auto f = mp::SavedFile::open(path, id, &em, &sm, &mismatch, &why);
    REQUIRE(f != nullptr);
    CHECK(!mismatch);
    CHECK(f->shm());
    REQUIRE_EQ(em.size(), 5u);
    REQUIRE_EQ(sm.size(), 2u);
    for (int i = 0; i < 5; ++i) {
        CHECK(em[(size_t)i].key == (BlockHash{ (uint64_t)i + 1, 77 }));
        CHECK_EQ(em[(size_t)i].parent.valid(), i > 0);
        CHECK_EQ(em[(size_t)i].tokens[3], i * 100 + 3);
        CHECK_EQ((int64_t)(em[(size_t)i].off % 4096), (int64_t)0);
        std::vector<char> got((size_t)id.entry_bytes);
        CHECK(f->read(em[(size_t)i].off, em[(size_t)i].bytes, em[(size_t)i].sum, got.data(), &why));
        CHECK(got == blob(id.entry_bytes, i));
    }
    std::vector<char> s1((size_t)id.snapshot_bytes);
    CHECK(f->read(sm[1].off, sm[1].bytes, sm[1].sum, s1.data(), &why));
    CHECK(s1 == blob(id.snapshot_bytes, 1001));
    CHECK_EQ(sm[1].pos, (int64_t)32);
    /* A loaded record's pages go back (tmpfs), and the file still reads elsewhere. */
    struct stat a {}, b {};
    REQUIRE_EQ(::stat(path.c_str(), &a), 0);
    f->release(em[0].off, em[0].bytes);
    REQUIRE_EQ(::stat(path.c_str(), &b), 0);
    CHECK(b.st_blocks < a.st_blocks);
    CHECK_EQ(b.st_size, a.st_size);
    std::vector<char> got((size_t)id.entry_bytes);
    CHECK(f->read(em[4].off, em[4].bytes, em[4].sum, got.data(), &why));
    std::filesystem::remove_all(dir);
}

/* Audit 2026-11-16 §3.1 (C32): a process adopts a save, loads the hot conversations from it (each
 * loaded record's pages are released), and ends without a complete save of its own (killed in its
 * exit save). The next start is handed the same save again. It used to list every record as
 * adopted; each hit then failed its checksum ("reason=corrupt"). Now the records the dead process
 * loaded, and the entries below them on their chains, are left out when the save is opened, and
 * counted: what is left is adopted for what it is. Through the manager's chunks and a tmpfs file. */
TEST(kv_save_a_save_its_reader_consumed_and_never_replaced_is_not_adopted_as_complete) {
    const mp::SaveIdentity id = kv_id();
    for (int via_chunks = 0; via_chunks < 2; ++via_chunks) {
        /* Two conversations: A = entries 0,1,2 (a chain), B = entries 3,4 (a chain); snapshots on
         * A's and B's first blocks. */
        const std::string dir = kv_dir();
        REQUIRE(!dir.empty());
        const uint64_t cb = 64 << 10;
        std::vector<int> fds;
        for (int i = 0; i < 4; ++i) {
            fds.push_back(::memfd_create("kvsave-test", 0));
            REQUIRE(fds.back() >= 0 && ::ftruncate(fds.back(), (off_t)cb) == 0);
        }
        auto chunks = [&] {
            std::vector<int> d;
            for (int fd : fds) d.push_back(::dup(fd));
            return std::make_shared<mp::ChunkList>(d, cb);
        };
        std::string path;
        {
            mp::SaveWriter w;
            std::string why;
            REQUIRE(via_chunks ? w.open_chunks(chunks(), "test chunks", &why) : w.open(dir, "swift_v2.1.100.rkv", false, &why));
            std::vector<mp::SavedEntryMeta> em;
            std::vector<mp::SavedSnapMeta> sm;
            std::vector<std::vector<char>> keep;
            for (int i = 0; i < 5; ++i) {
                mp::SavedEntryMeta m;
                keep.push_back(blob(id.entry_bytes, i));
                REQUIRE(w.add(keep.back().data(), (uint64_t)keep.back().size(), &m.off, &m.sum));
                m.key = BlockHash{ (uint64_t)i + 1, 77 };
                if (i != 0 && i != 3) m.parent = BlockHash{ (uint64_t)i, 77 };
                m.depth = (uint32_t)(i < 3 ? i : i - 3);
                m.bytes = (uint64_t)keep.back().size();
                for (int t = 0; t < id.block_tokens; ++t) m.tokens.push_back(i * 100 + t);
                em.push_back(m);
            }
            for (int i : { 0, 3 }) {
                mp::SavedSnapMeta q;
                keep.push_back(blob(id.snapshot_bytes, 1000 + i));
                REQUIRE(w.add(keep.back().data(), (uint64_t)keep.back().size(), &q.off, &q.sum));
                q.key = BlockHash{ (uint64_t)i + 1, 77 };
                q.pos = 16;
                q.bytes = (uint64_t)keep.back().size();
                sm.push_back(q);
            }
            REQUIRE(w.finish(id, em, sm, &why));
            path = w.path();
        }
        auto open = [&](std::vector<mp::SavedEntryMeta>* em, std::vector<mp::SavedSnapMeta>* sm) {
            bool mismatch = false;
            std::string why;
            return via_chunks ? mp::SavedFile::open_chunks(chunks(), "test chunks", id, em, sm, &mismatch, &why)
                              : mp::SavedFile::open(path, id, em, sm, &mismatch, &why);
        };
        /* The first reader: adopts everything, loads conversation A's first two blocks and A's
         * snapshot (a turn on A), and dies. */
        {
            std::vector<mp::SavedEntryMeta> em;
            std::vector<mp::SavedSnapMeta> sm;
            auto f = open(&em, &sm);
            REQUIRE(f != nullptr);
            REQUIRE_EQ(em.size(), 5u);
            REQUIRE_EQ(sm.size(), 2u);
            CHECK_EQ(f->consumed_entries(), (int64_t)0);
            std::vector<char> got((size_t)std::max(id.entry_bytes, id.snapshot_bytes));
            std::string why;
            for (int i : { 0, 1 }) {
                REQUIRE(f->read(em[(size_t)i].off, em[(size_t)i].bytes, em[(size_t)i].sum, got.data(), &why));
                f->release(em[(size_t)i].off, em[(size_t)i].bytes);
            }
            REQUIRE(f->read(sm[0].off, sm[0].bytes, sm[0].sum, got.data(), &why));
            f->release(sm[0].off, sm[0].bytes);
        }
        /* The next start, handed the same save. */
        std::vector<mp::SavedEntryMeta> em;
        std::vector<mp::SavedSnapMeta> sm;
        auto f = open(&em, &sm);
        REQUIRE(f != nullptr);
        /* A's loaded blocks are gone, and A's third block with them (its chain is broken); B is whole. */
        CHECK_EQ(em.size(), 2u);
        CHECK_EQ(f->consumed_entries(), (int64_t)3);
        CHECK_EQ(sm.size(), 1u);
        CHECK_EQ(f->consumed_snaps(), (int64_t)1);
        std::string why;
        int whole = 0;
        for (const auto& e : em) {
            CHECK(e.key.hi >= 4);
            std::vector<char> got((size_t)id.entry_bytes);
            if (f->read(e.off, e.bytes, e.sum, got.data(), &why) && got == blob(id.entry_bytes, (int)e.key.hi - 1)) ++whole;
        }
        /* Everything listed reads back whole: nothing adopted fails its checksum later. */
        CHECK_EQ(whole, (int)em.size());
        if (!sm.empty()) CHECK(sm[0].key == (BlockHash{ 4, 77 }));
        for (int fd : fds) ::close(fd);
        std::filesystem::remove_all(dir);
    }
}

/* Live 2026-11-16 13:12: a 3.86 GiB save of 3390 entries in /dev/shm took 42.9 s to adopt (69 s
 * for 5.13 GiB earlier). The check for records an earlier reader loaded (above) asked
 * lseek(SEEK_HOLE) from every record's offset; on a fully written tmpfs file that walks the page
 * cache to the end of the file each time, so the check was quadratic in the file's pages. Here a
 * save of 16384 entries (256 conversations of 64) in a 128 MiB tmpfs file, with three records
 * punched out as a reader leaves them (and one with a hole inside it): the open must take well under a second (it took seconds),
 * and must still leave out exactly the punched records and every entry below them on their
 * chains, a punched snapshot, and nothing else. */
TEST(kv_save_opening_a_large_tmpfs_save_is_linear_in_its_records) {
    mp::SaveIdentity id = kv_id();
    id.entry_bytes = 8192;
    const int conv = 256, len = 64, ne = conv * len, ns = 8;
    const std::string dir = kv_dir();
    REQUIRE(!dir.empty());
    std::string path;
    std::vector<mp::SavedEntryMeta> wrote;
    std::vector<mp::SavedSnapMeta> wrote_s;
    {
        mp::SaveWriter w;
        std::string why;
        REQUIRE(w.open(dir, "swift_v2.1.100.rkv", false, &why));
        std::vector<char> b((size_t)id.entry_bytes);
        for (int i = 0; i < ne; ++i) {
            mp::SavedEntryMeta m;
            std::memset(b.data(), i & 0xff, b.size());
            REQUIRE(w.add(b.data(), (uint64_t)b.size(), &m.off, &m.sum));
            m.key = BlockHash{ (uint64_t)i + 1, 99 };
            if (i % len != 0) m.parent = BlockHash{ (uint64_t)i, 99 };
            m.depth = (uint32_t)(i % len);
            m.bytes = (uint64_t)b.size();
            for (int t = 0; t < id.block_tokens; ++t) m.tokens.push_back(i * 100 + t);
            wrote.push_back(m);
        }
        std::vector<char> s((size_t)id.snapshot_bytes, 5);
        for (int i = 0; i < ns; ++i) {
            mp::SavedSnapMeta q;
            REQUIRE(w.add(s.data(), (uint64_t)s.size(), &q.off, &q.sum));
            q.key = BlockHash{ (uint64_t)(i * len) + 1, 99 };
            q.pos = 16;
            q.bytes = (uint64_t)s.size();
            wrote_s.push_back(q);
        }
        REQUIRE(w.finish(id, wrote, wrote_s, &why));
        path = w.path();
    }
    /* An earlier reader loaded three records: conversation 10's block 5, conversation 100's first
     * block, the last conversation's last block; and snapshot 3. */
    {
        const int fd = ::open(path.c_str(), O_RDWR);
        REQUIRE(fd >= 0);
        auto punch = [&](uint64_t off, uint64_t n) {
            REQUIRE_EQ(::fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)off,
                                   (off_t)((n + 4095) / 4096 * 4096)), 0);
        };
        for (int i : { 10 * len + 5, 100 * len, ne - 1 }) punch(wrote[(size_t)i].off, wrote[(size_t)i].bytes);
        punch(wrote_s[3].off, wrote_s[3].bytes);
        /* And conversation 200's first record lost only its second page: a hole inside a record
         * counts as much as one at its start. */
        punch(wrote[(size_t)(200 * len)].off + 4096, 4096);
        ::close(fd);
    }
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = false;
    std::string why;
    const uint64_t t0 = rad_mono_ns();
    auto f = mp::SavedFile::open(path, id, &em, &sm, &mismatch, &why);
    const double ms = (double)(rad_mono_ns() - t0) / 1e6;
    REQUIRE(f != nullptr);
    std::printf("    opened %d entries (%lld MiB) in %.1f ms\n", ne, (long long)((int64_t)ne * id.entry_bytes >> 20), ms);
    CHECK(ms < 1000.0);
    /* 59 of conversation 10 (blocks 5..63), all 64 of conversations 100 and 200, 1 of the last. */
    CHECK_EQ(f->consumed_entries(), (int64_t)(59 + 64 + 64 + 1));
    CHECK_EQ(em.size(), (size_t)(ne - 188));
    CHECK_EQ(f->consumed_snaps(), (int64_t)1);
    CHECK_EQ(sm.size(), (size_t)(ns - 1));
    std::unordered_set<uint64_t> listed;
    for (const auto& e : em) listed.insert(e.key.hi - 1);
    for (int i = 0; i < ne; ++i) {
        const int c = i / len, k = i % len;
        const bool gone = (c == 10 && k >= 5) || c == 100 || c == 200 || i == ne - 1;
        if (listed.count((uint64_t)i) == (size_t)gone) { CHECK(!"entry kept/dropped wrongly"); break; }
    }
    /* What is listed reads back: a sample across the file. */
    std::vector<char> got((size_t)id.entry_bytes);
    for (size_t j = 0; j < em.size(); j += 997) CHECK(f->read(em[j].off, em[j].bytes, em[j].sum, got.data(), &why));
    f.reset();
    std::filesystem::remove_all(dir);
}

/* Audit 2026-11-16 §3.8: the save identity named the KV dtype and little else of what decides a
 * KV entry's numbers. --attn-prefill-fp8 (lossy prefill attention), the decode modes (how many
 * rows a verify step carries, the draft tree, the n-gram cascade, the coupling), the state dtype,
 * the tensor-parallel wire, the calibration and the kernel libraries all change what is computed
 * for the same tokens; a reload that changed one restarted the worker, which then adopted KV
 * computed under the old setting. Each of them must change the identity, and a save written under
 * one value must be refused under the other. */
TEST(kv_save_identity_names_every_option_that_changes_kv_contents_and_refuses_a_mismatch) {
    struct Opt { const char* flag; const char* a; const char* b; };
    const Opt opts[] = {
        { "--attn-prefill-fp8", "off", "both" },
        { "--attn-prefill-fp8", "qk", "pv" },
        { "--kv-cache-dtype", "bf16", "fp8" },
        { "--state-cache-dtype", "f32", "f16" },
        { "--num-speculative-tokens", "7", "15" },
        { "--num-speculative-tokens", "0", "7" },
        { "--draft-tree", "on", "off" },
        { "--draft-coupling", "on", "off" },
        { "--draft-ngram-first", "on", "off" },
        { "--draft-short-from", "4", "8" },
        { "--tp-wire", "exact", "wht6" },
        { "--tp-wire-min-kb", "64", "256" },
        { "--tp-attn-split", "heads", "rows" },
        { "--kernels", "libr4d,spechub", "libr4d" },
        { "--kernels", "libr4d", "libavx" },
        { "--prefill-span", "1", "4" },
        { "--weight-prefetch", "on", "off" },
        { "--resize-fma", "on", "off" },
    };
    auto parse = [](const Opt& o, const char* v, Config* c) {
        std::vector<std::string> args{ "radiance", "--no-config", "--model", "/m/x.rad", o.flag, v };
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        return config_parse((int)argv.size(), argv.data(), c);
    };
    const std::string dir = kv_dir();
    REQUIRE(!dir.empty());
    int same = 0;
    for (const Opt& o : opts) {
        Config ca, cb;
        REQUIRE_EQ(parse(o, o.a, &ca), RAD_OK);
        REQUIRE_EQ(parse(o, o.b, &cb), RAD_OK);
        const std::string ka = mp::kv_numerics_key(ca), kb = mp::kv_numerics_key(cb);
        if (ka == kb) {
            ++same;
            fprintf(stderr, "    %s %s and %s give the same identity: a save made under one is adopted under the other\n", o.flag, o.a, o.b);
            continue;
        }
        /* The whole way: a save written under A is refused by an engine running B. */
        mp::SaveIdentity ia = kv_id(), ib = kv_id();
        ia.layout = "v1 arch=test " + ka;
        ib.layout = "v1 arch=test " + kb;
        const std::string path = write_save(dir, ia, 2, 0);
        REQUIRE(!path.empty());
        std::vector<mp::SavedEntryMeta> em;
        std::vector<mp::SavedSnapMeta> sm;
        bool mismatch = false;
        std::string why;
        CHECK(mp::SavedFile::open(path, ib, &em, &sm, &mismatch, &why) == nullptr);
        CHECK(mismatch);
        CHECK(has(why, "another KV layout"));
        mismatch = false;
        CHECK(mp::SavedFile::open(path, ia, &em, &sm, &mismatch, &why) != nullptr);
        ::unlink(path.c_str());
    }
    CHECK_EQ(same, 0);
    /* Guard: an option that does not change KV contents does not change the identity (a save
     * survives a change of the port or a sampler default). */
    Config c1, c2;
    REQUIRE_EQ(parse({ "--port", "", "" }, "8001", &c1), RAD_OK);
    REQUIRE_EQ(parse({ "--port", "", "" }, "8002", &c2), RAD_OK);
    CHECK(mp::kv_numerics_key(c1) == mp::kv_numerics_key(c2));
    std::filesystem::remove_all(dir);
}

/* Guard (a source check, not the proof): the engine's identity is built from kv_numerics_key. */
TEST(kv_save_the_engines_identity_is_built_from_the_numerics_key) {
    std::ifstream f(std::string(RAD_SOURCE_DIR) + "/core/engine_mem.cpp");
    std::stringstream ss;
    ss << f.rdbuf();
    CHECK(has(ss.str(), "mp::kv_numerics_key(cfg_)"));
}

TEST(kv_save_of_another_model_weights_or_layout_is_refused_as_a_mismatch) {
    const std::string dir = kv_dir();
    REQUIRE(!dir.empty());
    const std::string path = write_save(dir, kv_id(), 3, 1);
    REQUIRE(!path.empty());
    for (int which = 0; which < 5; ++which) {
        mp::SaveIdentity want = kv_id();
        if (which == 0) want.served = "swift";
        if (which == 1) want.lineage = "fedcba9876543210";
        if (which == 2) want.layout += " block=32";
        if (which == 3) want.entry_bytes = 5004;
        if (which == 4) want.snapshot_bytes = 0;
        std::vector<mp::SavedEntryMeta> em;
        std::vector<mp::SavedSnapMeta> sm;
        bool mismatch = false;
        std::string why;
        CHECK(mp::SavedFile::open(path, want, &em, &sm, &mismatch, &why) == nullptr);
        CHECK(mismatch);
        CHECK(!why.empty());
    }
    std::filesystem::remove_all(dir);
}

TEST(kv_save_torn_or_damaged_files_are_refused_and_a_damaged_record_fails_its_read) {
    const std::string dir = kv_dir();
    REQUIRE(!dir.empty());
    const mp::SaveIdentity id = kv_id();
    const std::string path = write_save(dir, id, 4, 1);
    REQUIRE(!path.empty());
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = false;
    std::string why;
    auto f = mp::SavedFile::open(path, id, &em, &sm, &mismatch, &why);
    REQUIRE(f != nullptr);
    /* One byte of the third record. */
    const int fd = ::open(path.c_str(), O_RDWR);
    REQUIRE(fd >= 0);
    char c = 0;
    REQUIRE_EQ(::pread(fd, &c, 1, (off_t)em[2].off + 4999), (ssize_t)1);
    c ^= 1;
    REQUIRE_EQ(::pwrite(fd, &c, 1, (off_t)em[2].off + 4999), (ssize_t)1);
    std::vector<char> got((size_t)id.entry_bytes);
    CHECK(!f->read(em[2].off, em[2].bytes, em[2].sum, got.data(), &why));
    CHECK(why.find("checksum") != std::string::npos);
    CHECK(f->read(em[1].off, em[1].bytes, em[1].sum, got.data(), &why));
    /* A damaged header. */
    REQUIRE_EQ(::pread(fd, &c, 1, 300), (ssize_t)1);
    c ^= 4;
    REQUIRE_EQ(::pwrite(fd, &c, 1, 300), (ssize_t)1);
    CHECK(mp::SavedFile::open(path, id, &em, &sm, &mismatch, &why) == nullptr);
    CHECK(mismatch);
    ::close(fd);
    /* A torn write: the index is past the end. */
    const std::string p2 = write_save(dir, id, 4, 1, "swift_v2.1.200.rkv");
    REQUIRE(!p2.empty());
    REQUIRE_EQ(::truncate(p2.c_str(), 4096 * 3), 0);
    CHECK(mp::SavedFile::open(p2, id, &em, &sm, &mismatch, &why) == nullptr);
    CHECK(mismatch);
    std::filesystem::remove_all(dir);
}

TEST(kv_save_directories_list_a_models_saves_newest_first_and_prune_stale_ones) {
    const std::string dir = kv_dir();
    REQUIRE(!dir.empty());
    const mp::SaveIdentity id = kv_id();
    CHECK(mp::kvsave_prefix("swift.v2") == "swift_v2.");
    REQUIRE(!write_save(dir, id, 1, 0, "swift_v2.10.100.rkv").empty());
    REQUIRE(!write_save(dir, id, 1, 0, "swift_v2.11.300.rkv").empty());
    REQUIRE(!write_save(dir, id, 1, 0, "swift_v2.12.200.rkv").empty());
    REQUIRE(!write_save(dir, id, 1, 0, "swift_v2_b.13.900.rkv").empty());   /* another model */
    const std::vector<std::string> mine = mp::kvsave_files(dir, "swift.v2");
    REQUIRE_EQ(mine.size(), 3u);
    CHECK(mine[0] == dir + "/swift_v2.11.300.rkv");
    CHECK(mine[2] == dir + "/swift_v2.10.100.rkv");
    CHECK(mp::kvsave_dir_bytes(dir) > 4 * 3 * 4096);
    /* A writer that is gone left a temporary file; one that is alive (this process) keeps it. */
    const std::string dead = dir + "/swift_v2.999999999.5.rkv.tmp";
    const std::string live = dir + "/swift_v2." + std::to_string(::getpid()) + ".6.rkv.tmp";
    for (const std::string& p : { dead, live }) { const int fd = ::creat(p.c_str(), 0644); REQUIRE(fd >= 0); ::close(fd); }
    CHECK_EQ(mp::kvsave_prune(dir, 0), 1);
    CHECK(!std::filesystem::exists(dead));
    CHECK(std::filesystem::exists(live));
    /* An old save goes past the age limit. */
    const std::string old = mine[2];
    struct timespec ts[2] = { { 1000, 0 }, { 1000, 0 } };
    REQUIRE_EQ(::utimensat(AT_FDCWD, old.c_str(), ts, 0), 0);
    CHECK_EQ(mp::kvsave_prune(dir, 3600), 1);
    CHECK(!std::filesystem::exists(old));
    CHECK_EQ(mp::kvsave_files(dir, "swift.v2").size(), 2u);
    std::filesystem::remove_all(dir);
}

TEST(kv_save_checksum_sees_one_flipped_bit_anywhere) {
    std::vector<char> b = blob(4096 + 13, 3);
    const uint64_t h = mp::kvsave_sum(b.data(), b.size());
    for (size_t at : { (size_t)0, (size_t)7, (size_t)31, (size_t)32, (size_t)2049, b.size() - 1 })
        for (int bit : { 0, 7 }) {
            b[at] ^= (char)(1 << bit);
            CHECK(mp::kvsave_sum(b.data(), b.size()) != h);
            b[at] ^= (char)(1 << bit);
        }
    CHECK_EQ(mp::kvsave_sum(b.data(), b.size()), h);
    CHECK(mp::kvsave_sum(b.data(), b.size() - 1) != h);
}

/* Scenario S9 (docs/MEMORY_PRESSURE.md §12.5), the save's side: the directory a save goes to has no
 * room (here: writes past 256 KiB are refused, as a full filesystem refuses them). The save fails
 * as a whole and says so; nothing is left that a later start would adopt (no final file, no
 * temporary one), and the process goes on. */
TEST(s9_a_save_into_a_directory_with_no_room_fails_whole_and_leaves_nothing_to_adopt) {
    const std::string dir = kv_dir();
    REQUIRE(!dir.empty());
    const mp::SaveIdentity id = kv_id();
    struct rlimit old{};
    REQUIRE_EQ(::getrlimit(RLIMIT_FSIZE, &old), 0);
    const auto old_sig = std::signal(SIGXFSZ, SIG_IGN);
    struct rlimit small = old;
    small.rlim_cur = 256 * 1024;
    REQUIRE_EQ(::setrlimit(RLIMIT_FSIZE, &small), 0);
    std::string path;
    (void)stderr_of([&] { path = write_save(dir, id, 400, 4, "swift_v2.9.900.rkv"); });   /* ~2 MiB of records */
    REQUIRE_EQ(::setrlimit(RLIMIT_FSIZE, &old), 0);
    std::signal(SIGXFSZ, old_sig);
    CHECK(path.empty());                                  /* the save failed, and said so */
    int left = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().filename().string().find("swift_v2.9.900") != std::string::npos) {
            ++left;
            std::fprintf(stderr, "    left behind: %s (%lld bytes)\n", e.path().c_str(), (long long)e.file_size());
        }
    CHECK_EQ(left, 0);
    /* With room again the same save succeeds: nothing of the failed one is in its way. */
    const std::string ok = write_save(dir, id, 3, 1, "swift_v2.9.900.rkv");
    CHECK(!ok.empty());
}

RAD_TEST_MAIN()
