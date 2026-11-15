/* mempress_probe_test.cpp -- measured supply (core/mempress/probe.h) against fake sysfs, /proc
 * fdinfo, meminfo and cgroup v2 trees (docs/MEMORY_PRESSURE.md §12.1), and the GpuLease wrappers
 * that now delegate to it. No device. */
#include "mem/gpu_lease.h"
#include "mempress/probe.h"
#include "rad_test.h"

#include <filesystem>
#include <fstream>

using namespace rad;
namespace fs = std::filesystem;

namespace {

constexpr int64_t MiB = 1024 * 1024, GiB = 1024 * MiB;

struct Tree {
    fs::path root;
    Tree() {
        std::string t = (fs::temp_directory_path() / "rad-probe-XXXXXX").string();
        if (!mkdtemp(t.data())) throw std::runtime_error("cannot make " + t);
        root = t;
        fs::create_directories(root / "sys/0000:03:00.0");
        fs::create_directories(root / "proc");
        fs::create_directories(root / "cgroup");
    }
    ~Tree() { std::error_code ec; fs::remove_all(root, ec); }
    void write(const fs::path& rel, const std::string& text) {
        fs::create_directories((root / rel).parent_path());
        std::ofstream(root / rel) << text;
    }
    void card(int64_t total, int64_t used) {
        write("sys/0000:03:00.0/mem_info_vram_total", std::to_string(total) + "\n");
        write("sys/0000:03:00.0/mem_info_vram_used", std::to_string(used) + "\n");
    }
    void process(int64_t pid, const std::string& start, const std::string& comm = "radi ance (x)") {
        write("proc/" + std::to_string(pid) + "/stat",
              std::to_string(pid) + " (" + comm + ") S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 " + start + " 0 0\n");
        fs::create_directories(root / "proc" / std::to_string(pid) / "fdinfo");
    }
    void fd(int64_t pid, int fdn, const std::string& pdev, const std::string& client, int64_t resident_kib, int64_t shared_kib) {
        write("proc/" + std::to_string(pid) + "/fdinfo/" + std::to_string(fdn),
              "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\ndrm-pdev:\t" + pdev + "\ndrm-client-id:\t" + client +
                  "\ndrm-resident-vram:\t" + std::to_string(resident_kib) + " KiB\ndrm-shared-vram:\t" +
                  std::to_string(shared_kib) + " KiB\n");
    }
    mp::Roots roots() const {
        mp::Roots r;
        r.device = (root / "sys/0000:03:00.0").string();
        r.proc = (root / "proc").string();
        r.cgroup = (root / "cgroup").string();
        return r;
    }
    std::string proc() const { return (root / "proc").string(); }
};

}  /* namespace */

TEST(vram_from_sysfs_and_fdinfo_counting_each_client_once) {
    Tree t;
    t.card(32 * GiB, 30 * GiB);
    t.process(100, "5000");
    t.process(200, "6000");
    t.process(300, "7000");
    /* pid 100: one client through two descriptors, 20 GiB resident of which 14 GiB shared (VMem). */
    t.fd(100, 5, "0000:03:00.0", "41", 20 * 1024 * 1024, 14 * 1024 * 1024);
    t.fd(100, 6, "0000:03:00.0", "41", 20 * 1024 * 1024, 14 * 1024 * 1024);
    /* pid 200 sees the same client 41 (an inherited descriptor) and has its own, client 42. */
    t.fd(200, 3, "0000:03:00.0", "41", 20 * 1024 * 1024, 14 * 1024 * 1024);
    t.fd(200, 4, "0000:03:00.0", "42", 2 * 1024 * 1024, 0);
    /* pid 300 is on another card, and a non-DRM descriptor. */
    t.fd(300, 3, "0000:04:00.0", "43", 8 * 1024 * 1024, 0);
    t.write("proc/300/fdinfo/9", "pos:\t0\nflags:\t0\n");
    const mp::VramFacts v = mp::probe_vram(t.roots());
    CHECK_EQ(v.total, 32 * GiB);
    CHECK_EQ(v.used, 30 * GiB);
    CHECK_EQ(v.free, 2 * GiB);
    /* VMem pools show as shared (Stage 0), so the attribution counts shared memory too. */
    CHECK_EQ(v.resident_clients, 20 * GiB + 2 * GiB);
    CHECK_EQ(v.private_clients, 6 * GiB + 2 * GiB);               /* (20 - 14) + 2 */
    const auto rows = mp::resident_clients("0000:03:00.0", t.proc(), nullptr);
    REQUIRE_EQ(rows.size(), (size_t)2);
    CHECK_EQ(rows[0].client_id, std::string("41"));
    CHECK_EQ(rows[0].pid, (int64_t)100);                          /* the first process to show it */
    CHECK_EQ(rows[0].resident, 20 * GiB);
    CHECK_EQ(rows[0].shared, 14 * GiB);
    CHECK_EQ(rows[0].bytes, 6 * GiB);
    const std::vector<int64_t> only200{200};
    CHECK_EQ(mp::resident_bytes("0000:03:00.0", t.proc(), &only200), 8 * GiB);
    CHECK_EQ(mp::resident_total_bytes("0000:03:00.0", t.proc(), &only200), 22 * GiB);
    const std::vector<int64_t> gone{999};
    CHECK_EQ(mp::resident_bytes("0000:03:00.0", t.proc(), &gone), 0);
    CHECK_EQ(mp::unaccounted_vram(30 * GiB, 28 * GiB), 2 * GiB);
    CHECK_EQ(mp::unaccounted_vram(30 * GiB, 31 * GiB), 0);
}

TEST(vram_facts_are_minus_one_when_sysfs_is_missing_or_inconsistent) {
    Tree t;
    mp::VramFacts v = mp::probe_vram(t.roots());
    CHECK_EQ(v.total, -1);
    CHECK_EQ(v.free, -1);
    t.card(8 * GiB, 9 * GiB);                                     /* used > total */
    v = mp::probe_vram(t.roots());
    CHECK_EQ(v.used, -1);
    CHECK_EQ(v.free, -1);
}

TEST(process_identity_survives_odd_comm_and_tells_a_reused_pid) {
    Tree t;
    t.process(321, "424242", "a) b (c");
    CHECK_EQ(mp::process_identity(321, t.proc()), std::string("424242"));
    CHECK_EQ(mp::process_identity(322, t.proc()), std::string());
    t.write("proc/323/stat", "323 (short) S 1 2\n");
    CHECK_EQ(mp::process_identity(323, t.proc()), std::string());
    /* GpuLease's statics are the same functions now. */
    CHECK_EQ(GpuLease::process_identity(321, t.proc()), std::string("424242"));
    t.fd(321, 3, "0000:03:00.0", "9", 1024 * 1024, 256 * 1024);
    const std::vector<int64_t> p{321};
    CHECK_EQ(GpuLease::resident_bytes("0000:03:00.0", t.proc(), &p), 768 * MiB);
    CHECK_EQ(GpuLease::resident_bytes("0000:03:00.0", t.proc(), &p), mp::resident_bytes("0000:03:00.0", t.proc(), &p));
}

TEST(host_facts_from_meminfo_and_every_cgroup_level) {
    Tree t;
    t.write("proc/meminfo", "MemTotal:       65000000 kB\nMemFree:  1000 kB\nMemAvailable:   27000000 kB\n"
                            "SwapTotal:       8000000 kB\nSwapFree:          4000 kB\n");
    /* No cgroup file: MemAvailable alone. */
    mp::HostFacts h = mp::probe_host(t.roots(), 0);
    CHECK_EQ(h.mem_total, 65000000LL * 1024);
    CHECK_EQ(h.mem_available, 27000000LL * 1024);
    CHECK_EQ(h.swap_total, 8000000LL * 1024);
    CHECK_EQ(h.swap_free, 4000LL * 1024);
    CHECK_EQ(h.cgroup_room, -1);
    CHECK_EQ(h.available, h.mem_available);
    /* cgroup v2 at /lxc/payload/svc: the leaf has no limit, its parent a 20 GiB limit with 18 GiB
     * used, the grandparent 40 GiB with 10 GiB used, the root "max". The parent is the tightest. */
    t.write("proc/77/cgroup", "0::/lxc/payload/svc\n");
    t.write("cgroup/lxc/payload/svc/memory.max", "max\n");
    t.write("cgroup/lxc/payload/svc/memory.current", "5368709120\n");
    t.write("cgroup/lxc/payload/memory.max", std::to_string(20 * GiB) + "\n");
    t.write("cgroup/lxc/payload/memory.current", std::to_string(18 * GiB) + "\n");
    t.write("cgroup/lxc/memory.max", std::to_string(40 * GiB) + "\n");
    t.write("cgroup/lxc/memory.current", std::to_string(10 * GiB) + "\n");
    h = mp::probe_host(t.roots(), 77);
    CHECK_EQ(h.cgroup_room, 2 * GiB);
    CHECK_EQ(h.available, 2 * GiB);
    /* Over its limit: room 0, never negative. */
    t.write("cgroup/lxc/payload/memory.current", std::to_string(21 * GiB) + "\n");
    CHECK_EQ(mp::probe_host(t.roots(), 77).available, 0);
    /* A v1-only process (no "0::" line): no cgroup room. */
    t.write("proc/78/cgroup", "4:memory:/foo\n");
    CHECK_EQ(mp::probe_host(t.roots(), 78).cgroup_room, -1);
    /* No meminfo at all: unknown. */
    std::error_code ec;
    fs::remove(t.root / "proc/meminfo", ec);
    CHECK_EQ(mp::probe_host(t.roots(), 78).available, -1);
}

TEST(memory_values_parse_with_units) {
    CHECK_EQ(mp::parse_memory("123 kB"), 123 * 1024);
    CHECK_EQ(mp::parse_memory("5 KiB"), 5 * 1024);
    CHECK_EQ(mp::parse_memory("7 MiB"), 7 * MiB);
    CHECK_EQ(mp::parse_memory("2 GiB"), 2 * GiB);
    CHECK_EQ(mp::parse_memory("4096"), 4096);
    CHECK_EQ(mp::parse_memory(""), 0);
    CHECK_EQ(mp::parse_memory("x"), 0);
}

TEST(filesystem_facts_and_tmpfs_detection) {
    const mp::FsFacts here = mp::probe_fs(radtest::tmpdir());
    CHECK(here.total > 0);
    CHECK(here.free >= 0 && here.free <= here.total);
    const mp::FsFacts none = mp::probe_fs(radtest::tmp_path("does/not/exist"));
    CHECK_EQ(none.total, -1);
    CHECK(!none.tmpfs);
    if (fs::exists("/dev/shm")) {
        const mp::FsFacts shm = mp::probe_fs("/dev/shm");
        CHECK(shm.tmpfs);
    }
}

RAD_TEST_MAIN()
