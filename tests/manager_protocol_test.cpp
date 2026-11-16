/* manager_protocol_test.cpp -- the engine's side of the contract with radiance manager
 * (core/manager_protocol.h, docs/MANAGER.md §2.1), and the hot cache's memory-file save and
 * adoption (core/mempress/kvsave.*, docs/MANAGER.md §7).
 *
 * The manager's side (manager/src/protocol.rs) parses the same header and reads
 * tests/data/kvsave/hotcache-v2.rkv, the golden save this test checks the engine still reads. To
 * write it again after a format change (and bump RAD_MANAGER_PROTOCOL_VERSION):
 *   RAD_KVSAVE_WRITE_GOLDEN=tests/data/kvsave/hotcache-v2.rkv build/tests/manager_protocol_test golden
 */
#include "manager_protocol.h"
#include "mempress/kvsave.h"
#include "mempress/storepool.h"
#include "rad_core.h"
#include "rad_test.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <deque>
#include <cstdlib>
#include <map>
#include <memory>
#include <cstring>
#include <string>
#include <vector>

using namespace rad;

namespace {

mp::SaveIdentity id_of(const std::string& served) {
    mp::SaveIdentity id;
    id.served = served;
    id.lineage = "0123456789abcdef";
    id.layout = "v1 arch=test kv=fp8";
    id.entry_bytes = 5000;          /* not a page multiple: the padding stays a hole */
    id.block_tokens = 16;
    id.snapshot_bytes = 9000;
    return id;
}

std::vector<char> blob(int64_t n, int seed) {
    std::vector<char> v((size_t)n);
    for (int64_t i = 0; i < n; ++i) v[(size_t)i] = (char)((i * 131 + seed * 7919) ^ (i >> 7));
    return v;
}

/* `ne` entries in one chain and `ns` snapshots, through `w` (already open). The records stay alive
 * until finish(): into chunks a writer thread reads them after add() returns. */
bool fill(mp::SaveWriter& w, const mp::SaveIdentity& id, int ne, int ns) {
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    std::deque<std::vector<char>> keep;
    for (int i = 0; i < ne; ++i) {
        mp::SavedEntryMeta m;
        const std::vector<char>& b = keep.emplace_back(blob(id.entry_bytes, i));
        if (!w.add(b.data(), (uint64_t)b.size(), &m.off, &m.sum)) return false;
        m.key = BlockHash{ (uint64_t)i + 1, 77 };
        if (i > 0) m.parent = BlockHash{ (uint64_t)i, 77 };
        m.depth = (uint32_t)i;
        m.bytes = (uint64_t)b.size();
        for (int t = 0; t < id.block_tokens; ++t) m.tokens.push_back(i * 100 + t);
        em.push_back(m);
    }
    for (int i = 0; i < ns; ++i) {
        mp::SavedSnapMeta q;
        const std::vector<char>& b = keep.emplace_back(blob(id.snapshot_bytes, 1000 + i));
        if (!w.add(b.data(), (uint64_t)b.size(), &q.off, &q.sum)) return false;
        q.key = BlockHash{ (uint64_t)i + 1, 77 };
        q.pos = 16 * (i + 1);
        q.bytes = (uint64_t)b.size();
        sm.push_back(q);
    }
    std::string why;
    return w.finish(id, em, sm, &why);
}

int64_t blocks(int fd) {
    struct stat st {};
    return ::fstat(fd, &st) == 0 ? (int64_t)st.st_blocks : -1;
}

int64_t size_of(int fd) {
    struct stat st {};
    return ::fstat(fd, &st) == 0 ? (int64_t)st.st_size : -1;
}

}  /* namespace */

TEST(protocol_checksum_vectors_match_the_header) {
    unsigned char b[1000];
    for (int i = 0; i < 1000; ++i) b[i] = (unsigned char)(i * 7 + 3);
    CHECK_EQ(mp::kvsave_sum(b, 1000), (uint64_t)RAD_KVSAVE_SUM_VECTOR_1000);
    CHECK_EQ(mp::kvsave_sum(b, 0), (uint64_t)RAD_KVSAVE_SUM_VECTOR_0);
    CHECK_EQ(mp::kvsave_sum(b, 37), (uint64_t)RAD_KVSAVE_SUM_VECTOR_37);
}

TEST(protocol_every_worker_flag_the_manager_writes_is_an_engine_option) {
    struct { const char* flag; const char* value; } flags[] = {
        { RAD_MANAGER_FLAG_SERVED, "m" },     { RAD_MANAGER_FLAG_HOST, "127.0.0.1" },
        { RAD_MANAGER_FLAG_PORT, "18600" },   { RAD_MANAGER_FLAG_HOT_CACHE, "on" },
        { RAD_MANAGER_FLAG_ADOPT_CHUNKS, "3" }, { RAD_MANAGER_FLAG_CHUNK_MIB, "256" },
        { RAD_MANAGER_FLAG_VRAM_RESERVE, "256" },
    };
    for (const auto& f : flags) {
        Config c;
        std::vector<std::string> a = { "radiance", "--no-config", "--model", "x", f.flag, f.value };
        std::vector<char*> argv;
        for (std::string& s : a) argv.push_back(s.data());
        CHECK_EQ(config_parse((int)argv.size(), argv.data(), &c), 0);
    }
    Config c;
    std::vector<std::string> a = { "radiance", "--no-config", "--model", "x", RAD_MANAGER_FLAG_HOT_CACHE, "on",
                                   RAD_MANAGER_FLAG_ADOPT_CHUNKS, "3", RAD_MANAGER_FLAG_CHUNK_MIB, "64" };
    std::vector<char*> argv;
    for (std::string& s : a) argv.push_back(s.data());
    REQUIRE_EQ(config_parse((int)argv.size(), argv.data(), &c), 0);
    CHECK(c.mem_kv_hot_cache);
    CHECK_EQ(c.mem_kv_adopt_chunks, (int64_t)3);
    CHECK_EQ(c.mem_kv_chunk_mib, (int64_t)64);
}

/* `n` pre-faulted memory files of `bytes` each, as the manager's pool hands them out. */
std::vector<int> pool(int n, uint64_t bytes) {
    std::vector<int> fds;
    for (int k = 0; k < n; ++k) {
        const int fd = ::memfd_create("pool-chunk", MFD_CLOEXEC);
        if (fd < 0 || ::fallocate(fd, 0, 0, (off_t)bytes) != 0) return {};
        fds.push_back(fd);
    }
    return fds;
}

std::shared_ptr<mp::ChunkList> dup_list(const std::vector<int>& fds, uint64_t bytes) {
    std::vector<int> d;
    for (int fd : fds) d.push_back(::fcntl(fd, F_DUPFD_CLOEXEC, 0));
    return std::make_shared<mp::ChunkList>(d, bytes);
}

TEST(hot_cache_a_save_across_chunks_is_adopted_from_them_and_loaded_records_give_pages_back) {
    const mp::SaveIdentity id = id_of("radiance-swift");
    /* 16 KiB chunks: records (5000 bytes padded to 8192, snapshots to 12288) straddle chunk ends. */
    const uint64_t cb = 16 << 10;
    const std::vector<int> fds = pool(8, cb);
    REQUIRE_EQ(fds.size(), 8u);
    /* A later save into reused chunks: zero the old header first, so a torn save never shows it. */
    {
        mp::SaveWriter w;
        std::string why;
        REQUIRE(w.open_chunks(dup_list(fds, cb), "test pool", &why));
        CHECK(w.to_chunks());
        REQUIRE(fill(w, id, 5, 2));
    }
    char magic[8] = {};
    REQUIRE_EQ(::pread(fds[0], magic, 8, 0), (ssize_t)8);
    CHECK(std::memcmp(magic, RAD_KVSAVE_MAGIC, 8) == 0);

    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = true;
    std::string why;
    auto f = mp::SavedFile::open_chunks(dup_list(fds, cb), "adopt", id, &em, &sm, &mismatch, &why);
    REQUIRE(f != nullptr);
    CHECK(!mismatch);
    REQUIRE_EQ(em.size(), 5u);
    REQUIRE_EQ(sm.size(), 2u);
    for (int i = 0; i < 5; ++i) {
        std::vector<char> got((size_t)id.entry_bytes);
        CHECK(f->read(em[(size_t)i].off, em[(size_t)i].bytes, em[(size_t)i].sum, got.data(), &why));
        CHECK(got == blob(id.entry_bytes, i));
    }
    std::vector<char> s1((size_t)id.snapshot_bytes);
    CHECK(f->read(sm[1].off, sm[1].bytes, sm[1].sum, s1.data(), &why));
    CHECK(s1 == blob(id.snapshot_bytes, 1001));
    /* A loaded record's pages go back from the chunk(s) it lies in, and it reads as a hole. */
    int64_t before = 0, after = 0;
    for (int fd : fds) before += blocks(fd);
    f->release(em[1].off, em[1].bytes);
    for (int fd : fds) after += blocks(fd);
    CHECK(after < before);
    std::vector<char> got((size_t)id.entry_bytes);
    CHECK(!f->read(em[1].off, em[1].bytes, em[1].sum, got.data(), &why));
    CHECK(f->read(em[4].off, em[4].bytes, em[4].sum, got.data(), &why));

    /* An aborted save into the same chunks leaves no header behind. */
    {
        mp::SaveWriter w;
        REQUIRE(w.open_chunks(dup_list(fds, cb), "again", &why));
        const std::vector<char> b = blob(id.entry_bytes, 0);
        uint64_t off = 0, sum = 0;
        REQUIRE(w.add(b.data(), b.size(), &off, &sum));
        w.abort();
    }
    CHECK(mp::SavedFile::open_chunks(dup_list(fds, cb), "aborted", id, &em, &sm, &mismatch, &why) == nullptr);
    CHECK(mismatch);
    for (int fd : fds) ::close(fd);
}

TEST(hot_cache_the_writer_thread_keeps_records_in_order_and_drain_frees_the_source) {
    /* 200 records through one reused buffer (as the save's bounce buffer is), draining before each
     * reuse; the checksum is computed on the caller while the previous record is written. */
    mp::SaveIdentity id = id_of("radiance-swift");
    id.snapshot_bytes = 0;
    const uint64_t cb = 1 << 20;
    const std::vector<int> fds = pool(4, cb);
    std::string why;
    std::vector<char> buf((size_t)id.entry_bytes);
    std::vector<mp::SavedEntryMeta> em;
    {
        mp::SaveWriter w;
        REQUIRE(w.open_chunks(dup_list(fds, cb), "drain", &why));
        for (int i = 0; i < 200; ++i) {
            REQUIRE(w.drain());
            const std::vector<char> b = blob(id.entry_bytes, i);
            std::memcpy(buf.data(), b.data(), b.size());
            mp::SavedEntryMeta m;
            REQUIRE(w.add(buf.data(), buf.size(), &m.off, &m.sum));
            m.key = BlockHash{ (uint64_t)i + 1, 9 };
            if (i > 0) m.parent = BlockHash{ (uint64_t)i, 9 };
            m.depth = (uint32_t)i;
            m.bytes = buf.size();
            for (int t = 0; t < id.block_tokens; ++t) m.tokens.push_back(t);
            em.push_back(m);
        }
        REQUIRE(w.finish(id, em, {}, &why));
        CHECK(w.timing().sum_ns > 0);
        CHECK(w.timing().write_ns > 0);
    }
    std::vector<mp::SavedEntryMeta> got;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = true;
    auto f = mp::SavedFile::open_chunks(dup_list(fds, cb), "drain", id, &got, &sm, &mismatch, &why);
    REQUIRE(f != nullptr);
    REQUIRE_EQ(got.size(), 200u);
    std::vector<char> r((size_t)id.entry_bytes);
    for (int i = 0; i < 200; i += 37) {
        CHECK(f->read(got[(size_t)i].off, got[(size_t)i].bytes, got[(size_t)i].sum, r.data(), &why));
        CHECK(r == blob(id.entry_bytes, i));
    }
    for (int fd : fds) ::close(fd);
}

TEST(hot_cache_a_save_that_outgrows_its_chunks_fails_cleanly_and_another_model_is_a_mismatch) {
    const mp::SaveIdentity id = id_of("radiance-swift");
    const uint64_t cb = 16 << 10;
    const std::vector<int> small = pool(2, cb);   /* 32 KiB: the header and two records at most */
    std::string why;
    {
        mp::SaveWriter w;
        REQUIRE(w.open_chunks(dup_list(small, cb), "small", &why));
        CHECK(!fill(w, id, 6, 0));   /* add() refuses past the capacity */
    }
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = false;
    CHECK(mp::SavedFile::open_chunks(dup_list(small, cb), "small", id, &em, &sm, &mismatch, &why) == nullptr);
    const std::vector<int> other = pool(4, cb);
    {
        mp::SaveWriter w;
        REQUIRE(w.open_chunks(dup_list(other, cb), "other", &why));
        REQUIRE(fill(w, id_of("kroma"), 2, 0));
    }
    CHECK(mp::SavedFile::open_chunks(dup_list(other, cb), "other", id, &em, &sm, &mismatch, &why) == nullptr);
    CHECK(mismatch);
    CHECK(mp::SavedFile::open_chunks(nullptr, "none", id, &em, &sm, &mismatch, &why) == nullptr);
    for (int fd : small) ::close(fd);
    for (int fd : other) ::close(fd);
}

TEST(hot_cache_golden_save_the_manager_reads_still_opens) {
    const mp::SaveIdentity id = id_of("radiance-swift");
    const char* write_to = std::getenv("RAD_KVSAVE_WRITE_GOLDEN");
    const std::string golden = std::string(RAD_SOURCE_DIR) + "/tests/data/kvsave/hotcache-v2.rkv";
    if (write_to && *write_to) {
        /* Through 16 KiB chunks, then laid end to end: what the manager persists. */
        const uint64_t cb = 16 << 10;
        const std::vector<int> fds = pool(4, cb);
        REQUIRE_EQ(fds.size(), 4u);
        mp::SaveWriter w;
        std::string why;
        REQUIRE(w.open_chunks(dup_list(fds, cb), write_to, &why));
        REQUIRE(fill(w, id, 3, 1));
        const uint64_t used = w.size();
        const int out = ::open(write_to, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        REQUIRE(out >= 0);
        std::vector<char> buf(cb);
        for (uint64_t off = 0; off < used; off += cb) {
            REQUIRE_EQ(::pread(fds[off / cb], buf.data(), cb, 0), (ssize_t)cb);
            REQUIRE_EQ(::pwrite(out, buf.data(), std::min<uint64_t>(cb, used - off), (off_t)off),
                       (ssize_t)std::min<uint64_t>(cb, used - off));
        }
        ::close(out);
        for (int fd : fds) ::close(fd);
    }
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = true;
    std::string why;
    auto f = mp::SavedFile::open(golden, id, &em, &sm, &mismatch, &why);
    REQUIRE(f != nullptr);
    CHECK_EQ(em.size(), 3u);
    CHECK_EQ(sm.size(), 1u);
    std::vector<char> got((size_t)id.entry_bytes);
    CHECK(f->read(em[2].off, em[2].bytes, em[2].sum, got.data(), &why));
    CHECK(got == blob(id.entry_bytes, 2));
}


/* Phase 3d: host-store segments are slices of pool chunks, one chunk an ask; a chunk wholly free
 * goes back (GIVE) at once; a segment larger than a chunk, or one the manager has no room for, is
 * refused (the caller pins it the ordinary way). */
TEST(store_pool_slices_chunks_and_hands_a_free_one_back) {
    const int64_t C = 8ll << 20;
    int asks = 0, room = 2;
    std::vector<ino_t> given;
    rad::mp::StorePool::Ops ops;
    ops.ask = [&](int64_t bytes) -> std::shared_ptr<rad::mp::ChunkList> {
        ++asks;
        if (bytes > C || room <= 0) return nullptr;
        --room;
        const int fd = ::memfd_create("store-test", MFD_CLOEXEC);
        if (fd < 0 || ::ftruncate(fd, C) != 0) return nullptr;
        return std::make_shared<rad::mp::ChunkList>(std::vector<int>{ fd }, (uint64_t)C);
    };
    ops.give = [&](int fd) { struct stat st {}; ::fstat(fd, &st); given.push_back(st.st_ino); ++room; return true; };
    ops.map = [](int fd, int64_t off, int64_t bytes) -> void* {
        void* p = ::mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, off);
        return p == MAP_FAILED ? nullptr : p;
    };
    std::map<void*, int64_t> lens;
    ops.unmap = [](void* p) { (void)p; };   /* the test unmaps below with the length it knows */
    rad::mp::StorePool sp(ops);
    /* Four 2 MiB slices fill one chunk; the fifth takes a second. */
    std::vector<void*> a;
    for (int k = 0; k < 5; ++k) {
        void* p = sp.pin(2ll << 20);
        REQUIRE(p != nullptr);
        std::memset(p, k + 1, 2 << 20);
        a.push_back(p);
    }
    CHECK_EQ(sp.chunks(), (int64_t)2);
    CHECK_EQ(asks, 2);
    CHECK_EQ(sp.mapped_bytes(), (int64_t)(10ll << 20));
    /* Larger than a chunk: refused without an ask. */
    CHECK(sp.pin(C + 1) == nullptr);
    /* No room: refused. */
    for (int k = 0; k < 3; ++k) CHECK(sp.pin(2ll << 20) != nullptr);   /* the second chunk fills */
    CHECK(sp.pin(2ll << 20) == nullptr);
    /* Freeing the first chunk's four slices hands it back once, after the last. */
    for (int k = 0; k < 3; ++k) CHECK(sp.unpin(a[(size_t)k]));
    CHECK(given.empty());
    CHECK(sp.unpin(a[3]));
    CHECK_EQ(given.size(), (size_t)1);
    CHECK_EQ(sp.chunks(), (int64_t)1);
    /* The room it gave back is asked for again by the next segment; a pointer it never gave is
     * not its own. */
    CHECK(sp.pin(2ll << 20) != nullptr);
    int x = 0;
    CHECK(!sp.unpin(&x));
    for (void* p : a) ::munmap(p, 2 << 20);
}

RAD_TEST_MAIN()
