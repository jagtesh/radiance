/* manager_protocol_test.cpp -- the engine's side of the contract with radiance manager
 * (core/manager_protocol.h, docs/MANAGER.md §2.1), and the hot cache's memory-file save and
 * adoption (core/mempress/kvsave.*, docs/MANAGER.md §7).
 *
 * The manager's side (manager/src/protocol.rs) parses the same header and reads
 * tests/data/kvsave/hotcache-v1.rkv, the golden save this test checks the engine still reads. To
 * write it again after a format change (and bump RAD_MANAGER_PROTOCOL_VERSION):
 *   RAD_KVSAVE_WRITE_GOLDEN=tests/data/kvsave/hotcache-v1.rkv build/tests/manager_protocol_test golden
 */
#include "manager_protocol.h"
#include "mempress/kvsave.h"
#include "rad_core.h"
#include "rad_test.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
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

/* `ne` entries in one chain and `ns` snapshots, through `w` (already open). */
bool fill(mp::SaveWriter& w, const mp::SaveIdentity& id, int ne, int ns) {
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    for (int i = 0; i < ne; ++i) {
        mp::SavedEntryMeta m;
        const std::vector<char> b = blob(id.entry_bytes, i);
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
        const std::vector<char> b = blob(id.snapshot_bytes, 1000 + i);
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
        { RAD_MANAGER_FLAG_PORT, "18600" },   { RAD_MANAGER_FLAG_SAVE_FD, "4" },
        { RAD_MANAGER_FLAG_ADOPT_FD, "3" },   { RAD_MANAGER_FLAG_SAVE_FD_CAP_MIB, "1024" },
    };
    for (const auto& f : flags) {
        Config c;
        std::vector<std::string> a = { "radiance", "--no-config", "--model", "x", f.flag, f.value };
        std::vector<char*> argv;
        for (std::string& s : a) argv.push_back(s.data());
        CHECK_EQ(config_parse((int)argv.size(), argv.data(), &c), 0);
    }
    Config c;
    std::vector<std::string> a = { "radiance", "--no-config", "--model", "x", RAD_MANAGER_FLAG_SAVE_FD, "4",
                                   RAD_MANAGER_FLAG_ADOPT_FD, "3", RAD_MANAGER_FLAG_SAVE_FD_CAP_MIB, "64" };
    std::vector<char*> argv;
    for (std::string& s : a) argv.push_back(s.data());
    REQUIRE_EQ(config_parse((int)argv.size(), argv.data(), &c), 0);
    CHECK_EQ(c.mem_kv_save_fd, (int64_t)4);
    CHECK_EQ(c.mem_kv_adopt_fd, (int64_t)3);
    CHECK_EQ(c.mem_kv_save_fd_cap_mib, (int64_t)64);
}

TEST(hot_cache_a_save_into_a_memory_file_is_adopted_from_it_and_loaded_records_give_pages_back) {
    const mp::SaveIdentity id = id_of("radiance-swift");
    const int save_fd = ::memfd_create("hot-cache-test", MFD_CLOEXEC);
    REQUIRE(save_fd >= 0);
    {
        mp::SaveWriter w;
        std::string why;
        REQUIRE(w.open_fd(save_fd, "test hot cache", &why));
        CHECK(w.to_fd());
        REQUIRE(fill(w, id, 5, 2));
    }
    /* The writer closed only its duplicate; the manager's descriptor holds the save. */
    REQUIRE(size_of(save_fd) > 4096);
    char magic[8] = {};
    REQUIRE_EQ(::pread(save_fd, magic, 8, 0), (ssize_t)8);
    CHECK(std::memcmp(magic, RAD_KVSAVE_MAGIC, 8) == 0);

    /* The next worker adopts it from the inherited descriptor. */
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = true;
    std::string why;
    auto f = mp::SavedFile::open_fd(save_fd, "adopt", id, &em, &sm, &mismatch, &why);
    REQUIRE(f != nullptr);
    CHECK(!mismatch);
    CHECK(f->shm());   /* a memory file is tmpfs: loaded records can be punched out */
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
    const int64_t before = blocks(save_fd);
    f->release(em[0].off, em[0].bytes);
    CHECK(blocks(save_fd) < before);
    /* A released record reads back as a hole and fails its checksum: what a worker that crashed
     * after loading leaves for the next one, which re-prefills from there. */
    std::vector<char> got((size_t)id.entry_bytes);
    CHECK(!f->read(em[0].off, em[0].bytes, em[0].sum, got.data(), &why));
    CHECK(f->read(em[4].off, em[4].bytes, em[4].sum, got.data(), &why));
    f->unlink_now();   /* nothing to unlink: a no-op */
    f.reset();
    CHECK(size_of(save_fd) > 4096);   /* still the manager's */
    ::close(save_fd);
}

TEST(hot_cache_an_empty_or_torn_memory_file_is_refused_and_another_model_is_a_mismatch) {
    const mp::SaveIdentity id = id_of("radiance-swift");
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = false;
    std::string why;
    const int empty = ::memfd_create("empty", MFD_CLOEXEC);
    REQUIRE(empty >= 0);
    CHECK(mp::SavedFile::open_fd(empty, "empty", id, &em, &sm, &mismatch, &why) == nullptr);
    CHECK_EQ(why, std::string("shorter than a header"));

    /* An aborted save leaves the file empty, never a header. */
    const int torn = ::memfd_create("torn", MFD_CLOEXEC);
    REQUIRE(torn >= 0);
    {
        mp::SaveWriter w;
        REQUIRE(w.open_fd(torn, "torn", &why));
        const std::vector<char> b = blob(id.entry_bytes, 0);
        uint64_t off = 0, sum = 0;
        REQUIRE(w.add(b.data(), b.size(), &off, &sum));
        w.abort();
    }
    CHECK_EQ(size_of(torn), (int64_t)0);

    const int other = ::memfd_create("other", MFD_CLOEXEC);
    REQUIRE(other >= 0);
    {
        mp::SaveWriter w;
        REQUIRE(w.open_fd(other, "other", &why));
        REQUIRE(fill(w, id_of("kroma"), 2, 0));
    }
    CHECK(mp::SavedFile::open_fd(other, "other", id, &em, &sm, &mismatch, &why) == nullptr);
    CHECK(mismatch);
    CHECK(size_of(other) > 0);   /* reported, never deleted: the manager owns it */
    CHECK(mp::SavedFile::open_fd(-1, "none", id, &em, &sm, &mismatch, &why) == nullptr);
    ::close(empty);
    ::close(torn);
    ::close(other);
}

TEST(hot_cache_golden_save_the_manager_reads_still_opens) {
    const mp::SaveIdentity id = id_of("radiance-swift");
    const char* write_to = std::getenv("RAD_KVSAVE_WRITE_GOLDEN");
    const std::string golden = std::string(RAD_SOURCE_DIR) + "/tests/data/kvsave/hotcache-v1.rkv";
    if (write_to && *write_to) {
        const int fd = ::open(write_to, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        REQUIRE(fd >= 0);
        mp::SaveWriter w;
        std::string why;
        REQUIRE(w.open_fd(fd, write_to, &why));
        REQUIRE(fill(w, id, 3, 1));
        ::close(fd);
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

RAD_TEST_MAIN()
