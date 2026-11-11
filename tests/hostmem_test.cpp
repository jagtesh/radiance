/* hostmem_test.cpp -- the memory cgroup limits bring-up reads before locking a table into host
 * memory (core/engine_hostmem.h), against cgroup files written into a temporary tree.
 *
 * A misread limit either refuses a copy that fits or locks one that does not, and under Docker's
 * --memory the second ends in the OOM killer partway through loading.
 */
#include "rad_test.h"

#include "engine_hostmem.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace rad;

namespace {

struct TmpTree {
    std::string root;
    TmpTree() {
        std::string t = radtest::tmp_path("tree.XXXXXX");
        root = mkdtemp(t.data()) ? t : "";
    }
    void put(const std::string& rel, const std::string& text) const {
        std::filesystem::create_directories(std::filesystem::path(root + rel).parent_path());
        std::ofstream(root + rel) << text;
    }
};

constexpr int64_t GiB = (int64_t)1 << 30;

}  /* namespace */

/* v2: the limit less the memory reclaim cannot give back, which is the usage less its file pages.
 * "max" is no limit, and so is a missing file. */
TEST(a_v2_cgroups_room_is_its_limit_less_unreclaimable_usage) {
    TmpTree t;
    REQUIRE(!t.root.empty());
    t.put("/a/memory.max", "8589934592\n");
    t.put("/a/memory.current", "3221225472\n");
    t.put("/a/memory.stat", "anon 1073741824\nfile 1073741824\nkernel 4096\n");
    int64_t room = -1;
    CHECK(cgroup_room(t.root + "/a", true, &room));
    CHECK_EQ(room, 8 * GiB - (3 * GiB - 1 * GiB));

    t.put("/b/memory.max", "max\n");
    t.put("/b/memory.current", "1024\n");
    CHECK(!cgroup_room(t.root + "/b", true, &room));
    CHECK(!cgroup_room(t.root + "/missing", true, &room));

    /* Usage past the limit leaves no room rather than a negative one. */
    t.put("/c/memory.max", "1073741824\n");
    t.put("/c/memory.current", "2147483648\n");
    CHECK(cgroup_room(t.root + "/c", true, &room));
    CHECK_EQ(room, (int64_t)0);
}

/* v1: the same from usage_in_bytes less total_cache (cache when there is no total_cache), and
 * the near-INT64_MAX value v1 reports for no limit is no limit. */
TEST(a_v1_cgroups_room_reads_its_cache_and_its_no_limit_sentinel) {
    TmpTree t;
    REQUIRE(!t.root.empty());
    t.put("/a/memory.limit_in_bytes", "4294967296\n");
    t.put("/a/memory.usage_in_bytes", "2147483648\n");
    t.put("/a/memory.stat", "cache 536870912\nrss 1073741824\ntotal_cache 1073741824\n");
    int64_t room = -1;
    CHECK(cgroup_room(t.root + "/a", false, &room));
    CHECK_EQ(room, 4 * GiB - (2 * GiB - 1 * GiB));

    t.put("/b/memory.limit_in_bytes", "4294967296\n");
    t.put("/b/memory.usage_in_bytes", "2147483648\n");
    t.put("/b/memory.stat", "cache 536870912\nrss 1073741824\n");
    CHECK(cgroup_room(t.root + "/b", false, &room));
    CHECK_EQ(room, 4 * GiB - (2 * GiB - GiB / 2));

    t.put("/c/memory.limit_in_bytes", "9223372036854771712\n");
    t.put("/c/memory.usage_in_bytes", "1024\n");
    CHECK(!cgroup_room(t.root + "/c", false, &room));
}

/* Every level from the process's own cgroup up to the root is a limit of its own: each one with
 * a limit is visited, leaf first, a level without one is passed over, and the walk stops when
 * asked. */
TEST(the_cgroup_walk_visits_every_limited_level_up_to_the_root) {
    TmpTree t;
    REQUIRE(!t.root.empty());
    t.put("/memory.max", "max\n");                       /* the root: no limit */
    t.put("/memory.current", "1\n");
    t.put("/docker/memory.max", "4294967296\n");
    t.put("/docker/memory.current", "1073741824\n");
    t.put("/docker/memory.stat", "file 0\n");
    t.put("/docker/ctr/memory.max", "max\n");            /* the container's own: none */
    t.put("/docker/ctr/memory.current", "1\n");
    t.put("/docker/ctr/app/memory.max", "17179869184\n");
    t.put("/docker/ctr/app/memory.current", "0\n");
    std::vector<std::pair<std::string, int64_t>> seen;
    cgroup_levels(t.root, "/docker/ctr/app", true, [&](const std::string& dir, int64_t room) {
        seen.emplace_back(dir, room);
        return true;
    });
    REQUIRE_EQ(seen.size(), (size_t)2);
    CHECK_EQ(seen[0].first, t.root + "/docker/ctr/app");
    CHECK_EQ(seen[0].second, 16 * GiB);
    CHECK_EQ(seen[1].first, t.root + "/docker");
    CHECK_EQ(seen[1].second, 3 * GiB);

    int visits = 0;
    cgroup_levels(t.root, "/docker/ctr/app", true, [&](const std::string&, int64_t) {
        ++visits;
        return false;
    });
    CHECK_EQ(visits, 1);

    /* The root itself, named "/". */
    seen.clear();
    t.put("/memory.max", "2147483648\n");
    cgroup_levels(t.root, "/", true, [&](const std::string& dir, int64_t room) {
        seen.emplace_back(dir, room);
        return true;
    });
    REQUIRE_EQ(seen.size(), (size_t)1);
    CHECK_EQ(seen[0].first, t.root);
}

TEST(image_startup_ram_uses_memavailable_and_the_tightest_ancestor_without_cache_credit) {
    TmpTree t;
    REQUIRE(!t.root.empty());
    t.put("/proc/meminfo", "MemFree: 512 kB\nMemAvailable: 33554432 kB\n");
    t.put("/proc/self/cgroup", "0::/ancestor/leaf\n");
    t.put("/proc/self/mountinfo", "1 0 0:30 / " + t.root + "/cgroup ro - cgroup2 none rw\n");
    t.put("/cgroup/memory.max", "max\n");
    t.put("/cgroup/ancestor/leaf/memory.max", "max\n");
    t.put("/cgroup/ancestor/memory.max", "17179869184\n");
    t.put("/cgroup/ancestor/memory.current", "12884901888\n");
    t.put("/cgroup/ancestor/memory.stat", "file 8589934592\n");
    CHECK_EQ(available_host_ram(t.root + "/proc", t.root + "/cgroup"), 4 * GiB);
    t.put("/proc/meminfo", "MemAvailable: 1048576 kB\n");
    CHECK_EQ(available_host_ram(t.root + "/proc", t.root + "/cgroup"), GiB);
    t.put("/cgroup/ancestor/memory.current", "17179869185\n");
    CHECK_EQ(available_host_ram(t.root + "/proc", t.root + "/cgroup"), 0);
    t.put("/proc/meminfo", "MemFree: 512 kB\n");
    CHECK_EQ(available_host_ram(t.root + "/proc", t.root + "/cgroup"), -1);
}

TEST(image_startup_ram_resolves_cgroup_v2_subtree_mounts_and_namespaces) {
    TmpTree t;
    REQUIRE(!t.root.empty());
    const std::string proc = t.root + "/proc";
    const std::string mount = t.root + "/cgroup";
    t.put("/proc/meminfo", "MemAvailable: 33554432 kB\n");
    t.put("/proc/self/mountinfo", "1 0 0:30 /pod\\040group " + mount + " ro - cgroup2 none rw\n");
    t.put("/cgroup/memory.max", "8589934592\n");
    t.put("/cgroup/memory.current", "3221225472\n");
    t.put("/cgroup/worker/memory.max", "4294967296\n");
    t.put("/cgroup/worker/memory.current", "1073741824\n");
    t.put("/proc/self/cgroup", "0::/pod group/worker\n");
    CHECK_EQ(available_host_ram(proc, mount), 3 * GiB);
    t.put("/proc/self/cgroup", "0::/worker\n");
    CHECK_EQ(available_host_ram(proc, mount), 3 * GiB);
    t.put("/proc/self/cgroup", "0::/\n");
    CHECK_EQ(available_host_ram(proc, mount), 5 * GiB);
    t.put("/proc/self/cgroup", "0::/../outside\n");
    CHECK_EQ(available_host_ram(proc, mount), -1);
    t.put("/proc/self/cgroup", "4:memory:/worker\n");
    CHECK_EQ(available_host_ram(proc, mount), -1);
}

RAD_TEST_MAIN()
