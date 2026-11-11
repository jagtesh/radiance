/* loadbench: how fast do model weights reach the GPU from host RAM, and how fast from disk?
 *
 * Independent of the engine: it links only libamdhip64 and moves the raw bytes of a weight file
 * (any container: .rad, .safetensors, .gguf) to device memory. One run measures one mode and
 * prints one JSON line.
 *
 *   RAM -> GPU (the file is loaded into host memory first, untimed; the upload is timed)
 *     ram-pinned       host copy in hipHostMalloc (page-locked) memory
 *     ram-pageable     host copy in ordinary anonymous memory (THP advised)
 *     ram-pagecache    the file mmap'd and faulted in, uploaded straight from the mapping
 *
 *   disk -> GPU (timed from the first read to the last byte on the device)
 *     disk-direct      O_DIRECT preads into a ring of pinned windows, uploaded as they land
 *     disk-buffered    the same without O_DIRECT
 *   Both drop the file from the page cache first; "resident" in the output is the fraction still
 *   cached when the clock started (0 = a cold read). ZFS's ARC is not under this tool's control.
 *
 *   disk -> RAM only (no HIP at all; splits the disk rate out of the two above)
 *     disk-direct-nogpu, disk-buffered-nogpu
 *
 * The device destination is a buffer the size of the file when VRAM allows, else a ring of
 * chunk-sized slots that is overwritten ("dev":"ring"): the transfer rate is the same, but nothing
 * the size of the model is allocated.
 */
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef LOADBENCH_NO_HIP
#include <hip/hip_runtime.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

[[noreturn]] void die(const char* what, const std::string& detail = "") {
    std::fprintf(stderr, "loadbench: %s%s%s\n", what, detail.empty() ? "" : ": ", detail.c_str());
    std::exit(1);
}

#ifndef LOADBENCH_NO_HIP
void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) die(what, hipGetErrorString(e));
}
#endif

/* Read [off, off+n) into buf. With O_DIRECT the length is rounded up to a block (buf has room). */
bool read_chunk(int fd, bool direct, char* buf, int64_t off, int64_t n) {
    const int64_t want = direct ? (n + 4095) & ~(int64_t)4095 : n;
    int64_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, buf + got, (size_t)(want - got), (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) break;
        got += r;
    }
    return got >= n;
}

struct Opt {
    std::string file, mode;
    int64_t chunk_mib = 32;
    int threads = 4;
    int windows = 8;
    int64_t dev_mib = -1;   /* -1: the whole file if it fits, else a ring */
    int64_t limit_mib = 0;  /* 0: the whole file */
};

struct Item {
    int64_t idx;
    char* win;
};

struct Pipe {
    std::mutex m;
    std::condition_variable cv;
    std::vector<char*> free_windows;
    std::deque<Item> done;
    int readers_left = 0;
    bool failed = false;
};

/* Fraction of the file's pages in the page cache, after asking the kernel to drop them when
 * `evict`. A disk mode that starts with pages resident is measuring RAM, so every run reports it. */
double page_cache_resident(const std::string& path, int64_t size, bool evict) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("open", path);
    if (evict) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    double frac = -1;
    void* p = ::mmap(nullptr, (size_t)size, PROT_READ, MAP_SHARED, fd, 0);
    if (p != MAP_FAILED) {
        std::vector<unsigned char> vec((size_t)((size + 4095) / 4096));
        if (::mincore(p, (size_t)size, vec.data()) == 0) {
            int64_t in = 0;
            for (unsigned char v : vec) in += v & 1;
            frac = (double)in / (double)vec.size();
        }
        ::munmap(p, (size_t)size);
    }
    ::close(fd);
    return frac;
}

/* Load the whole file into host memory with `threads` readers (the untimed preload). */
void preload(const std::string& path, char* host, int64_t size, int64_t chunk, int threads) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("open", path);
    const int64_t n_chunks = (size + chunk - 1) / chunk;
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&] {
            for (;;) {
                const int64_t i = next.fetch_add(1);
                if (i >= n_chunks) return;
                const int64_t off = i * chunk, n = std::min(chunk, size - off);
                if (!read_chunk(fd, false, host + off, off, n)) bad = true;
            }
        });
    for (auto& t : pool) t.join();
    ::close(fd);
    if (bad) die("preload read failed", path);
}

}  // namespace

int main(int argc, char** argv) {
    Opt o;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for", a);
            return argv[++i];
        };
        if (a == "--file") o.file = val();
        else if (a == "--mode") o.mode = val();
        else if (a == "--chunk-mib") o.chunk_mib = std::atoll(val().c_str());
        else if (a == "--threads") o.threads = std::atoi(val().c_str());
        else if (a == "--windows") o.windows = std::atoi(val().c_str());
        else if (a == "--dev-mib") o.dev_mib = std::atoll(val().c_str());
        else if (a == "--limit-mib") o.limit_mib = std::atoll(val().c_str());
        else die("unknown argument", a);
    }
    if (o.file.empty() || o.mode.empty())
        die("usage: loadbench --file F --mode M [--chunk-mib 32] [--threads 4] [--windows 8] "
            "[--dev-mib N] [--limit-mib N]");

    const bool is_ram = o.mode.rfind("ram-", 0) == 0;
    const bool is_disk = o.mode.rfind("disk-", 0) == 0;
    const bool direct = o.mode.rfind("disk-direct", 0) == 0;
    const bool nogpu = o.mode.size() > 6 && o.mode.compare(o.mode.size() - 6, 6, "-nogpu") == 0;
    const bool known = o.mode == "ram-pinned" || o.mode == "ram-pageable" ||
                       o.mode == "ram-pagecache" || o.mode == "disk-direct" ||
                       o.mode == "disk-buffered" || o.mode == "disk-direct-nogpu" ||
                       o.mode == "disk-buffered-nogpu";
    if (!known) die("unknown mode", o.mode);
    if (o.chunk_mib < 1 || o.threads < 1) die("chunk-mib and threads must be positive");
    if (o.windows < o.threads + 1) o.windows = o.threads + 1;

    struct stat st {};
    if (::stat(o.file.c_str(), &st) != 0) die("stat", o.file);
    int64_t size = st.st_size;
    if (o.limit_mib > 0) size = std::min(size, o.limit_mib << 20);
    const int64_t chunk = o.chunk_mib << 20;
    const int64_t n_chunks = (size + chunk - 1) / chunk;

    const auto t_setup = Clock::now();
    char* dev = nullptr;
    int64_t dev_bytes = 0, n_slots = 0;
    bool full = false;
    std::string gpu_name = "none";
#ifdef LOADBENCH_NO_HIP
    if (!nogpu) die("built without HIP: only the -nogpu modes are available");
#else
    if (!nogpu) {
        hip_ok(hipInit(0), "hipInit");
        hip_ok(hipSetDevice(0), "hipSetDevice");
        hipDeviceProp_t prop{};
        hip_ok(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
        gpu_name = prop.name;
        size_t vfree = 0, vtotal = 0;
        hip_ok(hipMemGetInfo(&vfree, &vtotal), "hipMemGetInfo");
        if (o.dev_mib < 0) full = (int64_t)vfree >= size + ((int64_t)1 << 30);
        if (full) {
            dev_bytes = n_chunks * chunk;
        } else {
            const int64_t cap = o.dev_mib > 0 ? o.dev_mib << 20 : (int64_t)256 << 20;
            n_slots = std::max<int64_t>(1, cap / chunk);
            dev_bytes = n_slots * chunk;
        }
        void* d = nullptr;
        hip_ok(hipMalloc(&d, (size_t)dev_bytes), "hipMalloc");
        dev = (char*)d;
    }
#endif
    auto dst = [&](int64_t idx) { return dev + (full ? idx : idx % n_slots) * chunk; };

    auto host_alloc = [&](int64_t n, bool pinned) -> char* {
        void* p = nullptr;
#ifndef LOADBENCH_NO_HIP
        if (pinned && !nogpu) {
            hip_ok(hipHostMalloc(&p, (size_t)n, hipHostMallocDefault), "hipHostMalloc");
            return (char*)p;
        }
#endif
        (void)pinned;
        p = ::mmap(nullptr, (size_t)n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) die("mmap anonymous");
        ::madvise(p, (size_t)n, MADV_HUGEPAGE);
        return (char*)p;
    };

    /* One small copy before anything is timed: the runtime's first transfer pays for its own
     * one-time setup, which is not what any mode here measures. */
#ifndef LOADBENCH_NO_HIP
    if (!nogpu) {
        std::vector<char> warm((size_t)1 << 20, 1);
        hip_ok(hipMemcpy(dev, warm.data(), warm.size(), hipMemcpyHostToDevice), "warm copy");
        hip_ok(hipDeviceSynchronize(), "sync");
    }
#endif

    double preload_s = 0, secs = 0, read_busy = 0, upload_busy = 0, resident = -1;
    int64_t last_idx = -1;
    char* host = nullptr;
    int map_fd = -1;

    if (is_ram) {
        const auto tp = Clock::now();
        if (o.mode == "ram-pagecache") {
            map_fd = ::open(o.file.c_str(), O_RDONLY);
            if (map_fd < 0) die("open", o.file);
            void* p = ::mmap(nullptr, (size_t)size, PROT_READ, MAP_SHARED, map_fd, 0);
            if (p == MAP_FAILED) die("mmap file");
            host = (char*)p;
            std::atomic<uint64_t> sink{0};
            std::vector<std::thread> pool;
            for (int t = 0; t < o.threads; t++)
                pool.emplace_back([&, t] {
                    uint64_t s = 0;
                    for (int64_t off = (int64_t)t * 4096; off < size; off += 4096 * (int64_t)o.threads)
                        s += (unsigned char)host[off];
                    sink += s;
                });
            for (auto& t : pool) t.join();
            resident = page_cache_resident(o.file, size, false);
        } else {
            host = host_alloc(n_chunks * chunk, o.mode == "ram-pinned");
            preload(o.file, host, size, chunk, std::max(o.threads, 4));
        }
        preload_s = since(tp);
    }
    const double setup_s = since(t_setup) - preload_s;

#ifndef LOADBENCH_NO_HIP
    if (is_ram) {
        const auto t0 = Clock::now();
        for (int64_t i = 0; i < n_chunks; i++) {
            const int64_t off = i * chunk, n = std::min(chunk, size - off);
            hip_ok(hipMemcpy(dst(i), host + off, (size_t)n, hipMemcpyHostToDevice), "hipMemcpy");
            last_idx = i;
        }
        hip_ok(hipDeviceSynchronize(), "sync");
        secs = since(t0);
        upload_busy = secs;
    }
#endif

    if (is_disk) {
        resident = page_cache_resident(o.file, size, true);
        /* Windows are allocated before the clock starts: a server keeps its staging ring. */
        Pipe pipe;
        for (int w = 0; w < o.windows; w++) pipe.free_windows.push_back(host_alloc(chunk, true));
        pipe.readers_left = o.threads;
        std::atomic<int64_t> next{0};
        std::atomic<int64_t> read_ns{0};

        const auto t0 = Clock::now();
        const int fd = ::open(o.file.c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
        if (fd < 0) die(direct ? "open O_DIRECT" : "open", o.file + ": " + std::strerror(errno));
        std::vector<std::thread> readers;
        for (int t = 0; t < o.threads; t++)
            readers.emplace_back([&] {
                for (;;) {
                    const int64_t i = next.fetch_add(1);
                    if (i >= n_chunks) break;
                    char* win = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(pipe.m);
                        pipe.cv.wait(lk, [&] { return !pipe.free_windows.empty() || pipe.failed; });
                        if (pipe.failed) break;
                        win = pipe.free_windows.back();
                        pipe.free_windows.pop_back();
                    }
                    const int64_t off = i * chunk, n = std::min(chunk, size - off);
                    const auto tr = Clock::now();
                    const bool ok = read_chunk(fd, direct, win, off, n);
                    read_ns += (int64_t)(since(tr) * 1e9);
                    std::lock_guard<std::mutex> lk(pipe.m);
                    if (!ok) pipe.failed = true;
                    else pipe.done.push_back({i, win});
                    pipe.cv.notify_all();
                    if (!ok) break;
                }
                std::lock_guard<std::mutex> lk(pipe.m);
                pipe.readers_left--;
                pipe.cv.notify_all();
            });

        for (;;) {
            Item it{};
            {
                std::unique_lock<std::mutex> lk(pipe.m);
                pipe.cv.wait(lk, [&] { return !pipe.done.empty() || pipe.readers_left == 0; });
                if (pipe.done.empty()) break;
                it = pipe.done.front();
                pipe.done.pop_front();
            }
#ifndef LOADBENCH_NO_HIP
            if (!nogpu) {
                const int64_t n = std::min(chunk, size - it.idx * chunk);
                const auto tu = Clock::now();
                hip_ok(hipMemcpy(dst(it.idx), it.win, (size_t)n, hipMemcpyHostToDevice), "hipMemcpy");
                upload_busy += since(tu);
                last_idx = it.idx;
            }
#endif
            std::lock_guard<std::mutex> lk(pipe.m);
            pipe.free_windows.push_back(it.win);
            pipe.cv.notify_all();
        }
        for (auto& t : readers) t.join();
#ifndef LOADBENCH_NO_HIP
        if (!nogpu) hip_ok(hipDeviceSynchronize(), "sync");
#endif
        secs = since(t0);
        ::close(fd);
        if (pipe.failed) die("read failed", o.file + ": " + std::strerror(errno));
        read_busy = (double)read_ns.load() / 1e9;
    }

    /* Leave the page cache as a disk mode needs to find it. */
    if (o.mode == "ram-pagecache") {
        ::munmap(host, (size_t)size);
        ::close(map_fd);
        page_cache_resident(o.file, size, true);
    }

    /* Read chunks back from the device and compare them with the file. */
    std::string verify = "skipped";
#ifndef LOADBENCH_NO_HIP
    if (!nogpu && last_idx >= 0) {
        std::vector<int64_t> check{last_idx};
        if (full) {
            check.push_back(0);
            check.push_back(n_chunks / 2);
        }
        std::vector<char> a((size_t)chunk), b((size_t)chunk);
        const int fd = ::open(o.file.c_str(), O_RDONLY);
        verify = "ok";
        for (int64_t i : check) {
            const int64_t off = i * chunk, n = std::min(chunk, size - off);
            hip_ok(hipMemcpy(a.data(), dst(i), (size_t)n, hipMemcpyDeviceToHost), "readback");
            if (fd < 0 || !read_chunk(fd, false, b.data(), off, n) ||
                std::memcmp(a.data(), b.data(), (size_t)n) != 0)
                verify = "MISMATCH";
        }
        if (fd >= 0) ::close(fd);
    }
#endif

    const double gib = (double)size / (double)((int64_t)1 << 30);
    std::printf("{\"mode\":\"%s\",\"file\":\"%s\",\"gib\":%.3f,\"secs\":%.4f,\"gib_s\":%.3f,"
                "\"chunk_mib\":%lld,\"threads\":%d,\"windows\":%d,\"dev\":\"%s\",\"dev_mib\":%lld,"
                "\"read_busy_s\":%.4f,\"upload_busy_s\":%.4f,\"preload_s\":%.3f,\"setup_s\":%.3f,"
                "\"resident\":%.3f,\"verify\":\"%s\",\"gpu\":\"%s\"}\n",
                o.mode.c_str(), o.file.c_str(), gib, secs, secs > 0 ? gib / secs : 0.0,
                (long long)o.chunk_mib, o.threads, o.windows,
                nogpu ? "none" : full ? "full" : "ring", (long long)(dev_bytes >> 20), read_busy,
                upload_busy, preload_s, setup_s, resident, verify.c_str(), gpu_name.c_str());
    return verify == "MISMATCH" ? 2 : 0;
}
