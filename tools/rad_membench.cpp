/* rad-membench -- Stage 0 measurements for the memory pressure manager (docs/MEMORY_PRESSURE.md
 * §13). Every subcommand prints one JSON object per result line on stdout, so
 * scripts/mem-footprint.py can collect them into runtime/llama-swap/mem/calib.json.
 *
 *   rad-membench info
 *   rad-membench bw     [--sizes 2M,64M,1G,8G] [--par 1,4] [--reps N]   H2D and D2H, pinned host
 *   rad-membench vmem   [--size 1G] [--reps N]           H2D into a VMem range vs a plain allocation
 *   rad-membench commit [--size 4G] [--pieces 1,16]      commit and decommit latency per GiB
 *   rad-membench xproc  [--size 512M] [--trials 5] [--mode commit|credit]
 *                       a decommit here, a commit (or the sysfs credit) seen from another process
 *   rad-membench pin    [--sizes 64M,1G]                 pin and unpin latency
 *   rad-membench file   --path P [--bytes N] [--offset N] [--direct 0|1] [--threads T] [--copy 0|1]
 *                       file -> pinned windows -> VRAM, as the restore reader would do it
 *   rad-membench write  --dir D [--bytes N] [--direct 0|1]     spill-dir write bandwidth
 *
 * Like tools/vmemprobe.cpp this talks to HIP directly, with no engine: copies are hipMemcpyAsync
 * (the engine's AQL backend uses its own blit kernels, so treat these as the link's figures) and
 * virtual memory is HIP's hipMemCreate/hipMemMap (the engine maps through hsa_amd_vmem_*, the
 * same ROCr calls underneath).
 *
 * The device footprint of a run is about 2x the largest size asked for. Beside a serving engine
 * keep sizes at 512M or less (docs/MEMORY_PRESSURE_STAGE0.md). */
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

namespace {

constexpr int64_t KiB = 1024, MiB = KiB * 1024, GiB = MiB * 1024;

std::map<std::string, std::string> g_opt;
int g_dev = 0;
std::string g_sysfs = "/sys/bus/pci/devices/0000:03:00.0";

int64_t boot_ns() {
    timespec ts{};
    clock_gettime(CLOCK_BOOTTIME, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}
double secs_since(int64_t t0) { return (boot_ns() - t0) / 1e9; }

int64_t parse_bytes(const std::string& s) {
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    const std::string u = end ? end : "";
    if (u == "K" || u == "k") return (int64_t)(v * KiB);
    if (u == "M" || u == "m") return (int64_t)(v * MiB);
    if (u == "G" || u == "g") return (int64_t)(v * GiB);
    return (int64_t)v;
}
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream in(s);
    for (std::string t; std::getline(in, t, ',');) if (!t.empty()) out.push_back(t);
    return out;
}
std::string opt(const std::string& k, const std::string& d) { auto it = g_opt.find(k); return it == g_opt.end() ? d : it->second; }
int64_t opt_bytes(const std::string& k, const std::string& d) { return parse_bytes(opt(k, d)); }
int opt_int(const std::string& k, int d) { auto it = g_opt.find(k); return it == g_opt.end() ? d : std::atoi(it->second.c_str()); }

void check(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "rad-membench: %s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}

int64_t sysfs_used() {
    std::ifstream f(g_sysfs + "/mem_info_vram_used");
    int64_t v = -1;
    f >> v;
    return v;
}
int64_t hip_free() { size_t fr = 0, tot = 0; (void)hipMemGetInfo(&fr, &tot); return (int64_t)fr; }

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/* ------------------------------------------------------------------ virtual memory (HIP) */

hipMemAllocationProp g_prop{};
hipMemAccessDesc g_desc{};
size_t g_gran = 0;

void vm_init() {
    g_prop.type = hipMemAllocationTypePinned;
    g_prop.location.type = hipMemLocationTypeDevice;
    g_prop.location.id = g_dev;
    g_desc.location = g_prop.location;
    g_desc.flags = hipMemAccessFlagsProtReadWrite;
    (void)hipMemGetAllocationGranularity(&g_gran, &g_prop, hipMemAllocationGranularityRecommended);
    if (!g_gran) g_gran = 2 * MiB;
    g_gran = std::max<size_t>(g_gran, 2 * MiB);
}
int64_t round_gran(int64_t b) { return (b + (int64_t)g_gran - 1) / (int64_t)g_gran * (int64_t)g_gran; }

/* One mapped piece; the handle is released right after the map, as VMem does (the mapping keeps
 * the pages). */
bool vm_map(void* addr, int64_t bytes) {
    hipMemGenericAllocationHandle_t h{};
    if (hipMemCreate(&h, (size_t)bytes, &g_prop, 0) != hipSuccess) { (void)hipGetLastError(); return false; }
    if (hipMemMap(addr, (size_t)bytes, 0, h, 0) != hipSuccess) { (void)hipMemRelease(h); (void)hipGetLastError(); return false; }
    (void)hipMemRelease(h);
    if (hipMemSetAccess(addr, (size_t)bytes, &g_desc, 1) != hipSuccess) {
        (void)hipMemUnmap(addr, (size_t)bytes); (void)hipGetLastError(); return false;
    }
    return true;
}
void vm_unmap(void* addr, int64_t bytes) { (void)hipMemUnmap(addr, (size_t)bytes); }

/* ------------------------------------------------------------------ bandwidth */

/* Copy `bytes` H2D (or D2H) split across `par` streams; seconds, measured on the host around
 * the launches and a device-wide sync. Host source is one pinned buffer of at most 1 GiB, reused
 * for larger transfers (consecutive device offsets). */
double copy_once(char* dev, char* host, int64_t host_bytes, int64_t bytes, int par, bool h2d,
                 std::vector<hipStream_t>& streams) {
    const int64_t piece = std::min<int64_t>(host_bytes, std::max<int64_t>(bytes / par, 4096));
    check(hipDeviceSynchronize(), "sync");
    const auto t0 = std::chrono::steady_clock::now();
    int64_t off = 0;
    int s = 0;
    while (off < bytes) {
        const int64_t n = std::min(piece, bytes - off);
        char* h = host + (off % host_bytes);
        if (h + n > host + host_bytes) h = host;
        if (h2d) check(hipMemcpyAsync(dev + off, h, (size_t)n, hipMemcpyHostToDevice, streams[s % par]), "h2d");
        else     check(hipMemcpyAsync(h, dev + off, (size_t)n, hipMemcpyDeviceToHost, streams[s % par]), "d2h");
        off += n;
        ++s;
    }
    check(hipDeviceSynchronize(), "sync");
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int cmd_bw() {
    const auto sizes = split(opt("sizes", "2M,64M,1G,8G"));
    const auto pars = split(opt("par", "1,4"));
    int64_t maxb = 0;
    for (auto& s : sizes) maxb = std::max(maxb, parse_bytes(s));
    const int64_t host_bytes = std::min<int64_t>(maxb, GiB);
    char* host = nullptr;
    char* dev = nullptr;
    check(hipHostMalloc((void**)&host, (size_t)host_bytes, hipHostMallocDefault), "pinned host buffer");
    std::memset(host, 0x5a, (size_t)host_bytes);
    check(hipMalloc((void**)&dev, (size_t)maxb), "device buffer");
    std::vector<hipStream_t> streams(4);
    for (auto& s : streams) check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "stream");
    for (const auto& ss : sizes) {
        const int64_t b = parse_bytes(ss);
        const int reps = opt_int("reps", b <= 64 * MiB ? 30 : (b <= GiB ? 7 : 3));
        for (const auto& ps : pars) {
            const int par = std::atoi(ps.c_str());
            for (int dir = 0; dir < 2; ++dir) {
                std::vector<double> t;
                (void)copy_once(dev, host, host_bytes, b, par, dir == 0, streams);   /* warm */
                for (int r = 0; r < reps; ++r) t.push_back(copy_once(dev, host, host_bytes, b, par, dir == 0, streams));
                const double med = median(t);
                std::printf("{\"test\":\"bw\",\"dir\":\"%s\",\"bytes\":%lld,\"par\":%d,\"reps\":%d,"
                            "\"median_s\":%.6f,\"gib_s\":%.3f,\"best_gib_s\":%.3f}\n",
                            dir == 0 ? "h2d" : "d2h", (long long)b, par, reps, med, b / med / GiB,
                            b / *std::min_element(t.begin(), t.end()) / GiB);
                std::fflush(stdout);
            }
        }
    }
    for (auto& s : streams) (void)hipStreamDestroy(s);
    (void)hipFree(dev);
    (void)hipHostFree(host);
    return 0;
}

/* H2D into a VMem-mapped range vs into a hipMalloc buffer, same size, alternating. */
int cmd_vmem() {
    vm_init();
    const int64_t b = round_gran(opt_bytes("size", "1G"));
    const int reps = opt_int("reps", 7);
    const int64_t host_bytes = std::min<int64_t>(b, GiB);
    char* host = nullptr;
    check(hipHostMalloc((void**)&host, (size_t)host_bytes, hipHostMallocDefault), "pinned host buffer");
    std::memset(host, 0x33, (size_t)host_bytes);
    void* va = nullptr;
    check(hipMemAddressReserve(&va, (size_t)b, g_gran, nullptr, 0), "reserve");
    if (!vm_map(va, b)) { std::fprintf(stderr, "vmem map of %lld failed\n", (long long)b); return 1; }
    char* plain = nullptr;
    check(hipMalloc((void**)&plain, (size_t)b), "plain buffer");
    std::vector<hipStream_t> streams(1);
    check(hipStreamCreateWithFlags(&streams[0], hipStreamNonBlocking), "stream");
    std::vector<double> tv, tp, dv, dp;
    for (int r = 0; r < reps + 1; ++r) {
        const double a = copy_once((char*)va, host, host_bytes, b, 1, true, streams);
        const double c = copy_once(plain, host, host_bytes, b, 1, true, streams);
        const double d = copy_once((char*)va, host, host_bytes, b, 1, false, streams);
        const double e = copy_once(plain, host, host_bytes, b, 1, false, streams);
        if (r == 0) continue;
        tv.push_back(a); tp.push_back(c); dv.push_back(d); dp.push_back(e);
    }
    std::printf("{\"test\":\"vmem_h2d\",\"bytes\":%lld,\"granule\":%zu,\"reps\":%d,\"vmem_gib_s\":%.3f,"
                "\"plain_gib_s\":%.3f,\"vmem_d2h_gib_s\":%.3f,\"plain_d2h_gib_s\":%.3f}\n",
                (long long)b, g_gran, reps, b / median(tv) / GiB, b / median(tp) / GiB,
                b / median(dv) / GiB, b / median(dp) / GiB);
    (void)hipFree(plain);
    vm_unmap(va, b);
    (void)hipMemAddressFree(va, (size_t)b);
    (void)hipHostFree(host);
    return 0;
}

/* Commit and decommit latency: the range mapped in `pieces` equal pieces (1 = one handle, as one
 * VMem::commit of an unbacked gap does; 16+ = per layer group). Reported per GiB. */
int cmd_commit() {
    vm_init();
    const int64_t b = round_gran(opt_bytes("size", "4G"));
    const int reps = opt_int("reps", 5);
    const int gap_ms = opt_int("gap-ms", 250);
    void* va = nullptr;
    check(hipMemAddressReserve(&va, (size_t)b, g_gran, nullptr, 0), "reserve");
    for (const auto& ps : split(opt("pieces", "1,16"))) {
        const int pieces = std::max(1, std::atoi(ps.c_str()));
        const int64_t piece = round_gran(b / pieces);
        std::vector<double> tc, td, tt;
        for (int r = 0; r < reps; ++r) {
            int64_t t0 = boot_ns();
            int64_t off = 0;
            bool ok = true;
            for (; off < b; off += piece) if (!vm_map((char*)va + off, std::min(piece, b - off))) { ok = false; break; }
            if (!ok) { std::fprintf(stderr, "commit failed at %lld\n", (long long)off); for (int64_t o = 0; o < off; o += piece) vm_unmap((char*)va + o, std::min(piece, b - o)); return 1; }
            tc.push_back(secs_since(t0));
            /* First touch: a memset, so a lazily backed driver would show its cost here. */
            t0 = boot_ns();
            check(hipMemsetD8((hipDeviceptr_t)va, 0, (size_t)b), "touch");
            check(hipDeviceSynchronize(), "sync");
            tt.push_back(secs_since(t0));
            t0 = boot_ns();
            for (off = 0; off < b; off += piece) vm_unmap((char*)va + off, std::min(piece, b - off));
            td.push_back(secs_since(t0));
            /* A gap lets the driver retire the freed pages (sysfs credit takes about 10 ms), so the
             * next commit is a cold one; back to back, HIP recommits a same-size range far faster. */
            std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
        }
        const double gib = (double)b / GiB;
        std::printf("{\"test\":\"commit\",\"bytes\":%lld,\"pieces\":%d,\"reps\":%d,\"gap_ms\":%d,\"commit_us_per_gib\":%.1f,"
                    "\"decommit_us_per_gib\":%.1f,\"first_touch_memset_us_per_gib\":%.1f,\"commit_max_us_per_gib\":%.1f}\n",
                    (long long)b, pieces, reps, gap_ms, median(tc) * 1e6 / gib, median(td) * 1e6 / gib, median(tt) * 1e6 / gib,
                    *std::max_element(tc.begin(), tc.end()) * 1e6 / gib);
        std::fflush(stdout);
    }
    (void)hipMemAddressFree(va, (size_t)b);
    return 0;
}

/* ------------------------------------------------------------------ cross-process credit */

/* Child: fill the card until a commit of `size` cannot fit, report ready, wait for the parent's
 * decommit time, then retry the commit until it succeeds. Prints the time to success. */
int cmd_xproc_child() {
    vm_init();
    const int64_t b = round_gran(opt_bytes("size", "512M"));
    const bool commit_mode = opt("mode", "commit") == "commit";
    std::vector<void*> fill;
    /* Fill the card down to about b/2 free, so the commit can only succeed on memory the parent
     * released. With --fill 0 nothing is filled (beside a serving engine). */
    for (;;) {
        const int64_t fr = hip_free();
        const int64_t step = std::min<int64_t>(256 * MiB, fr - b / 2);
        if (step < 16 * MiB) break;
        void* p = nullptr;
        if (hipMalloc(&p, (size_t)step) != hipSuccess) { (void)hipGetLastError(); break; }
        (void)hipMemsetD8((hipDeviceptr_t)p, 0, (size_t)step);
        fill.push_back(p);
    }
    (void)hipDeviceSynchronize();
    void* va = nullptr;
    check(hipMemAddressReserve(&va, (size_t)b, g_gran, nullptr, 0), "reserve");
    const bool fits_before = commit_mode && vm_map(va, b);
    if (fits_before) vm_unmap(va, b);
    std::printf("ready %lld %d\n", (long long)hip_free(), fits_before ? 1 : 0);
    std::fflush(stdout);
    long long t0 = 0;
    if (std::scanf("%lld", &t0) != 1) return 1;
    const int64_t used0 = sysfs_used();
    int64_t t_commit = -1, t_credit = -1, t_hipfree = -1;
    int tries = 0;
    const int64_t deadline = t0 + 10LL * 1000000000;
    while (boot_ns() < deadline && (t_commit < 0 || (!commit_mode && (t_credit < 0 || t_hipfree < 0)))) {
        if (commit_mode && t_commit < 0) {
            ++tries;
            if (vm_map(va, b)) t_commit = boot_ns();
        }
        if (!commit_mode) {
            if (t_credit < 0 && sysfs_used() <= used0 - b * 9 / 10) t_credit = boot_ns();
            if (t_hipfree < 0 && hip_free() >= b + b / 4) t_hipfree = boot_ns();
            if (t_credit >= 0 && t_hipfree >= 0) break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    std::printf("done %lld %lld %lld %d\n", t_commit < 0 ? -1LL : (long long)(t_commit - t0),
                t_credit < 0 ? -1LL : (long long)(t_credit - t0), t_hipfree < 0 ? -1LL : (long long)(t_hipfree - t0), tries);
    std::fflush(stdout);
    if (t_commit >= 0) vm_unmap(va, b);
    (void)hipMemAddressFree(va, (size_t)b);
    for (void* p : fill) (void)hipFree(p);
    return 0;
}

int cmd_xproc(const char* self) {
    vm_init();
    const int64_t b = round_gran(opt_bytes("size", "512M"));
    const int trials = opt_int("trials", 5);
    const std::string mode = opt("mode", "commit");
    for (int t = 0; t < trials; ++t) {
        void* va = nullptr;
        check(hipMemAddressReserve(&va, (size_t)b, g_gran, nullptr, 0), "reserve");
        if (!vm_map(va, b)) { std::fprintf(stderr, "parent commit of %lld failed\n", (long long)b); return 1; }
        check(hipMemsetD8((hipDeviceptr_t)va, 0, (size_t)b), "touch");
        check(hipDeviceSynchronize(), "sync");
        int to_child[2], from_child[2];
        if (pipe(to_child) || pipe(from_child)) return 1;
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, to_child[0], 0);
        posix_spawn_file_actions_adddup2(&fa, from_child[1], 1);
        posix_spawn_file_actions_addclose(&fa, to_child[1]);
        posix_spawn_file_actions_addclose(&fa, from_child[0]);
        const std::string size_arg = std::to_string(b), mode_arg = mode, dev_arg = std::to_string(g_dev),
                          fill_arg = opt("fill", "1");
        const char* argv[] = { self, "xproc-child", "--size", size_arg.c_str(), "--mode", mode_arg.c_str(),
                               "--device", dev_arg.c_str(), "--sysfs", g_sysfs.c_str(),
                               "--fill", fill_arg.c_str(), nullptr };
        pid_t pid = 0;
        if (posix_spawn(&pid, self, &fa, nullptr, (char* const*)argv, environ) != 0) { std::perror("spawn"); return 1; }
        posix_spawn_file_actions_destroy(&fa);
        close(to_child[0]);
        close(from_child[1]);
        FILE* in = fdopen(from_child[0], "r");
        FILE* out = fdopen(to_child[1], "w");
        long long child_free = 0;
        int fits_before = 0;
        if (std::fscanf(in, " ready %lld %d", &child_free, &fits_before) != 2) { std::fprintf(stderr, "child did not get ready\n"); return 1; }
        const int64_t used_before = sysfs_used();
        const int64_t t0 = boot_ns();
        vm_unmap(va, b);
        (void)hipMemAddressFree(va, (size_t)b);
        const int64_t t_local = boot_ns() - t0;
        std::fprintf(out, "%lld\n", (long long)t0);
        std::fflush(out);
        /* The parent watches sysfs too, from the decommit on. */
        int64_t t_sysfs = -1;
        const int64_t deadline = t0 + 10LL * 1000000000;
        while (t_sysfs < 0 && boot_ns() < deadline) {
            if (sysfs_used() <= used_before - b * 9 / 10) t_sysfs = boot_ns() - t0;
            else std::this_thread::sleep_for(std::chrono::microseconds(100));
            if (mode == "commit" && t_sysfs < 0 && boot_ns() - t0 > 2000000000LL) break;   /* the child's commit hides the drop */
        }
        long long t_commit = -1, t_credit = -1, t_hipfree = -1;
        int tries = 0;
        if (std::fscanf(in, " done %lld %lld %lld %d", &t_commit, &t_credit, &t_hipfree, &tries) != 4)
            std::fprintf(stderr, "child gave no result\n");
        int status = 0;
        waitpid(pid, &status, 0);
        fclose(in);
        fclose(out);
        std::printf("{\"test\":\"xproc\",\"mode\":\"%s\",\"bytes\":%lld,\"trial\":%d,\"child_free_before\":%lld,"
                    "\"child_commit_fit_before\":%d,\"decommit_us\":%.1f,\"commit_ok_ms\":%.3f,\"commit_tries\":%d,"
                    "\"child_sysfs_credit_ms\":%.3f,\"child_hipfree_credit_ms\":%.3f,\"parent_sysfs_credit_ms\":%.3f}\n",
                    mode.c_str(), (long long)b, t, child_free, fits_before, t_local / 1e3,
                    t_commit < 0 ? -1.0 : t_commit / 1e6, tries, t_credit < 0 ? -1.0 : t_credit / 1e6,
                    t_hipfree < 0 ? -1.0 : t_hipfree / 1e6, t_sysfs < 0 ? -1.0 : t_sysfs / 1e6);
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    return 0;
}

/* ------------------------------------------------------------------ pinning */

int cmd_pin() {
    for (const auto& ss : split(opt("sizes", "64M,1G"))) {
        const int64_t b = parse_bytes(ss);
        const int reps = opt_int("reps", 5);
        std::vector<double> ta, tf, tr, tu;
        for (int r = 0; r < reps; ++r) {
            void* p = nullptr;
            int64_t t0 = boot_ns();
            check(hipHostMalloc(&p, (size_t)b, hipHostMallocDefault), "hipHostMalloc");
            ta.push_back(secs_since(t0));
            std::memset(p, 1, (size_t)b);
            t0 = boot_ns();
            (void)hipHostFree(p);
            tf.push_back(secs_since(t0));
            /* Register already-faulted pageable memory: the HostStore's "pin on demand" path. */
            void* q = std::aligned_alloc(2 * MiB, (size_t)b);
            std::memset(q, 1, (size_t)b);
            t0 = boot_ns();
            check(hipHostRegister(q, (size_t)b, hipHostRegisterDefault), "hipHostRegister");
            tr.push_back(secs_since(t0));
            t0 = boot_ns();
            (void)hipHostUnregister(q);
            tu.push_back(secs_since(t0));
            std::free(q);
        }
        std::printf("{\"test\":\"pin\",\"bytes\":%lld,\"reps\":%d,\"hostmalloc_ms\":%.3f,\"hostfree_ms\":%.3f,"
                    "\"register_ms\":%.3f,\"unregister_ms\":%.3f}\n",
                    (long long)b, reps, median(ta) * 1e3, median(tf) * 1e3, median(tr) * 1e3, median(tu) * 1e3);
        std::fflush(stdout);
    }
    return 0;
}

/* ------------------------------------------------------------------ files */

/* T reader threads, each with 2 pinned windows and a stream; window i goes to thread i % T. Each
 * window is read with pread into pinned memory, then copied to a 512 MiB device ring. */
int cmd_file() {
    const std::string path = opt("path", "");
    if (path.empty()) { std::fprintf(stderr, "file: --path is required\n"); return 2; }
    const bool direct = opt_int("direct", 1) != 0;
    const bool copy = opt_int("copy", 1) != 0;
    const int T = std::max(1, opt_int("threads", 4));
    const int64_t win = opt_bytes("window", "64M");
    const int64_t offset = opt_bytes("offset", "0") / (4 * KiB) * (4 * KiB);
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) { std::perror(path.c_str()); return 1; }
    int64_t bytes = std::min<int64_t>(opt_bytes("bytes", "4G"), st.st_size - offset);
    bytes = bytes / win * win;
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
    if (fd < 0) {
        std::printf("{\"test\":\"file\",\"path\":\"%s\",\"direct\":%d,\"error\":\"open: %s\"}\n", path.c_str(), direct, std::strerror(errno));
        return 0;
    }
    const int64_t ring = 512 * MiB;
    char* dev = nullptr;
    if (copy) check(hipMalloc((void**)&dev, (size_t)ring), "device ring");
    std::atomic<int64_t> next{0};
    std::atomic<bool> failed{false};
    std::string err;
    const int64_t nwin = bytes / win;
    /* Windows, events and streams are made and faulted in before the clock starts: pinning costs
     * about 14 ms per 64 MiB (rad-membench pin), which is setup, not bandwidth. */
    struct Lane { char* w[2] = { nullptr, nullptr }; hipEvent_t ev[2]{}; hipStream_t s{}; };
    std::vector<Lane> lanes((size_t)T);
    for (Lane& L : lanes)
        for (int k = 0; k < 2; ++k) {
            if (copy) {
                check(hipHostMalloc((void**)&L.w[k], (size_t)win, hipHostMallocDefault), "window");
                check(hipEventCreateWithFlags(&L.ev[k], hipEventDisableTiming), "event");
            } else {
                L.w[k] = (char*)std::aligned_alloc(2 * MiB, (size_t)win);
            }
            std::memset(L.w[k], 0, (size_t)win);
            if (copy && k == 0) check(hipStreamCreateWithFlags(&L.s, hipStreamNonBlocking), "stream");
        }
    const int64_t t0 = boot_ns();
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t) th.emplace_back([&, t] {
        (void)hipSetDevice(g_dev);
        Lane& L = lanes[(size_t)t];
        bool used[2] = { false, false };
        int k = 0;
        for (;;) {
            const int64_t i = next.fetch_add(1);
            if (i >= nwin || failed) break;
            if (copy && used[k]) check(hipEventSynchronize(L.ev[k]), "window wait");
            int64_t got = 0;
            while (got < win) {
                const ssize_t n = pread(fd, L.w[k] + got, (size_t)(win - got), offset + i * win + got);
                if (n <= 0) { failed = true; err = n < 0 ? std::strerror(errno) : "short read"; break; }
                got += n;
            }
            if (failed) break;
            if (copy) {
                check(hipMemcpyAsync(dev + (i * win) % ring, L.w[k], (size_t)win, hipMemcpyHostToDevice, L.s), "h2d");
                check(hipEventRecord(L.ev[k], L.s), "record");
                used[k] = true;
            }
            k ^= 1;
        }
        if (copy) (void)hipStreamSynchronize(L.s);
    });
    for (auto& x : th) x.join();
    const double sec = secs_since(t0);
    close(fd);
    for (Lane& L : lanes)
        for (int k = 0; k < 2; ++k) {
            if (copy) { (void)hipEventDestroy(L.ev[k]); (void)hipHostFree(L.w[k]); if (k == 0) (void)hipStreamDestroy(L.s); }
            else std::free(L.w[k]);
        }
    if (dev) (void)hipFree(dev);
    if (failed) {
        std::printf("{\"test\":\"file\",\"path\":\"%s\",\"direct\":%d,\"error\":\"%s\"}\n", path.c_str(), direct, err.c_str());
        return 0;
    }
    std::printf("{\"test\":\"file\",\"path\":\"%s\",\"direct\":%d,\"copy\":%d,\"threads\":%d,\"window\":%lld,"
                "\"offset\":%lld,\"bytes\":%lld,\"seconds\":%.3f,\"gib_s\":%.3f}\n",
                path.c_str(), direct, copy, T, (long long)win, (long long)offset, (long long)bytes, sec, bytes / sec / GiB);
    return 0;
}

int cmd_write() {
    const std::string dir = opt("dir", "");
    if (dir.empty()) { std::fprintf(stderr, "write: --dir is required\n"); return 2; }
    const bool direct = opt_int("direct", 1) != 0;
    const int64_t bytes = opt_bytes("bytes", "2G");
    const int64_t chunk = opt_bytes("chunk", "64M");
    const std::string path = dir + "/membench-" + std::to_string(getpid()) + ".spill";
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | (direct ? O_DIRECT : 0), 0600);
    if (fd < 0) {
        std::printf("{\"test\":\"write\",\"dir\":\"%s\",\"direct\":%d,\"error\":\"open: %s\"}\n", dir.c_str(), direct, std::strerror(errno));
        return 0;
    }
    char* buf = (char*)std::aligned_alloc(2 * MiB, (size_t)chunk);
    {   /* Random bytes, so a compressing filesystem (ZFS lz4) cannot shrink the writes. */
        uint64_t x = 0x9e3779b97f4a7c15ull ^ (uint64_t)getpid();
        for (int64_t i = 0; i + 8 <= chunk; i += 8) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            std::memcpy(buf + i, &x, 8);
        }
    }
    std::string err;
    const int64_t t0 = boot_ns();
    int64_t off = 0;
    for (; off < bytes; off += chunk) {
        for (int64_t j = 0; j < chunk; j += 4096) buf[j] = (char)(off >> 20);   /* every block distinct */
        const ssize_t n = pwrite(fd, buf, (size_t)chunk, off);
        if (n != chunk) { err = n < 0 ? std::strerror(errno) : "short write"; break; }
    }
    const double t_write = secs_since(t0);
    if (err.empty() && fdatasync(fd) != 0) err = std::strerror(errno);
    const double t_sync = secs_since(t0);
    close(fd);
    unlink(path.c_str());
    std::free(buf);
    if (!err.empty()) {
        std::printf("{\"test\":\"write\",\"dir\":\"%s\",\"direct\":%d,\"bytes_written\":%lld,\"error\":\"%s\"}\n",
                    dir.c_str(), direct, (long long)off, err.c_str());
        return 0;
    }
    std::printf("{\"test\":\"write\",\"dir\":\"%s\",\"direct\":%d,\"bytes\":%lld,\"write_s\":%.3f,\"with_sync_s\":%.3f,"
                "\"gib_s\":%.3f}\n", dir.c_str(), direct, (long long)bytes, t_write, t_sync, bytes / t_sync / GiB);
    return 0;
}

int cmd_info() {
    vm_init();
    hipDeviceProp_t p{};
    (void)hipGetDeviceProperties(&p, g_dev);
    std::printf("{\"test\":\"info\",\"device\":\"%s\",\"arch\":\"%s\",\"vram_total\":%zu,\"hip_free\":%lld,"
                "\"sysfs_used\":%lld,\"vmem_granularity\":%zu,\"pcie_bus\":%d}\n",
                p.name, p.gcnArchName, p.totalGlobalMem, (long long)hip_free(), (long long)sysfs_used(), g_gran, p.pciBusID);
    return 0;
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: rad-membench info|bw|vmem|commit|xproc|pin|file|write [--key value ...]\n");
        return 2;
    }
    const std::string cmd = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        if (std::strncmp(argv[i], "--", 2) != 0) { std::fprintf(stderr, "bad argument %s\n", argv[i]); return 2; }
        g_opt[argv[i] + 2] = argv[i + 1];
    }
    g_dev = opt_int("device", 0);
    g_sysfs = opt("sysfs", g_sysfs);
    if (cmd == "write") return cmd_write();      /* no device needed */
    if (cmd == "file" && opt_int("copy", 1) == 0) return cmd_file();
    if (hipSetDevice(g_dev) != hipSuccess) { std::fprintf(stderr, "no device %d\n", g_dev); return 1; }
    if (cmd == "info") return cmd_info();
    if (cmd == "bw") return cmd_bw();
    if (cmd == "vmem") return cmd_vmem();
    if (cmd == "commit") return cmd_commit();
    if (cmd == "xproc") {
        char self[4096];
        const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
        if (n <= 0) return 1;
        self[n] = 0;
        return cmd_xproc(self);
    }
    if (cmd == "xproc-child") return cmd_xproc_child();
    if (cmd == "pin") return cmd_pin();
    if (cmd == "file") return cmd_file();
    std::fprintf(stderr, "unknown subcommand %s\n", cmd.c_str());
    return 2;
}
