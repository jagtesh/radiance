// vmem_share_probe.hip -- can one process own VRAM and hand it to others? (docs/VMEM_SHARING_PROBE.md)
//
// The process you start is M, the "manager": it uses plain HSA only (no HIP call), creates physical
// handles (hsa_amd_vmem_handle_create), exports them as dma-buf fds
// (hsa_amd_vmem_export_shareable_handle) and passes the fds over a unix socket (SCM_RIGHTS) to
// workers, which are this binary fork+exec'd with --worker. A worker imports the fds
// (hsa_amd_vmem_import_shareable_handle), reserves VA, maps, sets access, and reads and writes the
// memory with HIP shader kernels. M drives the workers with one-line text commands and reads the
// accounting itself (sysfs mem_info_vram_used, /proc/<pid>/fdinfo, VmRSS).
//
// Tests (one per run; every HSA/HIP return code is checked):
//   basic      import, map, write, read back (2 MiB handles, and one handle for the whole range)
//   survive    W fills; W exits (normally, then by SIGKILL); a new worker imports: data intact?
//              import+map time per GiB for several handle sizes
//   share      two workers map the same handles at once; each sees the other's writes
//   release    M releases its handles while W maps them (refcount); sysfs after W unmaps;
//              then the aliasing check across processes, with and without the 2 MiB flush
//   remap      W swaps shared handle X for Y at the same VA (M keeps X): do W's writes reach X?
//   account    sysfs, fdinfo of M and of the workers, as handles are created, exported, mapped
//   ctx        M's own cost: RSS and fdinfo VRAM before/after hsa_init, after a handle
//   interop    the alternative: hsa_amd_portable_export_dmabuf of a pool allocation in M,
//              hsa_amd_interop_map_buffer in W
//
// Build (by hand; not a production target):
//   hipcc -O2 --offload-arch=gfx1201 -I/opt/rocm/core-10.0/include tools/vmem_share_probe.hip \
//     -L/opt/rocm/core-10.0/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/core-10.0/lib -o /tmp/vmem_share_probe
// Run (the card is shared with production: hold the deploy lock):
//   flock /tmp/radiance-deploy.lock /tmp/vmem_share_probe TEST [args]
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <set>
#include <signal.h>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define SK(x) do { hsa_status_t _s = (x); if (_s != HSA_STATUS_SUCCESS) { const char* _m = "?"; hsa_status_string(_s, &_m); \
    fprintf(stderr, "[%d] %s:%d %s -> %s (%d)\n", getpid(), __FILE__, __LINE__, #x, _m, (int)_s); exit(2); } } while (0)
#define HK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { fprintf(stderr, "[%d] %s -> %s\n", getpid(), #x, hipGetErrorString(_e)); exit(2); } } while (0)

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const size_t MiB = 1u << 20, G2 = 2u << 20;

/* ---------------- HSA agents (both roles) ---------------- */
static hsa_agent_t gpu{};
static hsa_amd_memory_pool_t vram{};
static hsa_status_t pools(hsa_amd_memory_pool_t p, void*) {
    hsa_amd_segment_t seg; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    uint32_t fl = 0; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
    if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !vram.handle) vram = p;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t agents(hsa_agent_t a, void*) {
    hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU && !gpu.handle) { gpu = a; hsa_amd_agent_iterate_memory_pools(a, pools, nullptr); }
    return HSA_STATUS_SUCCESS;
}
static void hsa_up() { SK(hsa_init()); SK(hsa_iterate_agents(agents, nullptr)); if (!vram.handle) { fprintf(stderr, "no VRAM pool\n"); exit(2); } }
/* The Stage 5 workaround: a fresh 2 MiB ordinary buffer, mapped and freed, flushes stale translations. */
static void flush_by_map() {
    void* t = nullptr;
    SK(hsa_amd_memory_pool_allocate(vram, G2, 0, &t));
    SK(hsa_amd_agents_allow_access(1, &gpu, nullptr, t));
    SK(hsa_amd_memory_pool_free(t));
}

/* ---------------- socket messages with fds ---------------- */
static void send_msg(int s, const std::string& txt, const int* fds = nullptr, int nfd = 0) {
    struct msghdr m{}; struct iovec io{ (void*)txt.data(), txt.size() };
    m.msg_iov = &io; m.msg_iovlen = 1;
    std::vector<char> cbuf(CMSG_SPACE(sizeof(int) * (nfd ? nfd : 1)));
    if (nfd) {
        m.msg_control = cbuf.data(); m.msg_controllen = CMSG_SPACE(sizeof(int) * nfd);
        struct cmsghdr* c = CMSG_FIRSTHDR(&m);
        c->cmsg_level = SOL_SOCKET; c->cmsg_type = SCM_RIGHTS; c->cmsg_len = CMSG_LEN(sizeof(int) * nfd);
        memcpy(CMSG_DATA(c), fds, sizeof(int) * nfd);
    }
    if (sendmsg(s, &m, 0) < 0) { perror("sendmsg"); exit(2); }
}
static std::string recv_msg(int s, std::vector<int>* fds = nullptr) {
    char buf[4096]; struct msghdr m{}; struct iovec io{ buf, sizeof buf - 1 };
    m.msg_iov = &io; m.msg_iovlen = 1;
    std::vector<char> cbuf(CMSG_SPACE(sizeof(int) * 253));
    m.msg_control = cbuf.data(); m.msg_controllen = cbuf.size();
    ssize_t n = recvmsg(s, &m, MSG_CMSG_CLOEXEC);
    if (n <= 0) return "";
    buf[n] = 0;
    for (struct cmsghdr* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c))
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
            int k = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
            for (int i = 0; i < k; ++i) { int fd; memcpy(&fd, CMSG_DATA(c) + i * sizeof(int), sizeof fd); if (fds) fds->push_back(fd); else close(fd); }
        }
    return buf;
}

/* ================= worker ================= */
__global__ void kfill(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = seed ^ (uint32_t)(i * 2654435761u);
}
__global__ void kcheck(const uint32_t* p, size_t n, uint32_t seed, unsigned long long* bad) {
    unsigned long long b = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b += p[i] != (seed ^ (uint32_t)(i * 2654435761u));
    if (b) atomicAdd(bad, b);
}
__global__ void kfillc(uint32_t* p, size_t stride_words, int ng, uint32_t v) {   // first 64 KiB of each granule
    for (int g = blockIdx.x; g < ng; g += gridDim.x) for (int i = threadIdx.x; i < 16384; i += blockDim.x) p[(size_t)g * stride_words + i] = v;
}
__global__ void kpeekc(const uint32_t* p, size_t stride_words, int ng, uint32_t* out) {
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < ng; g += gridDim.x * blockDim.x) out[g] = p[(size_t)g * stride_words];
}

struct Worker {
    int s;
    hipStream_t st;
    unsigned long long* dbad; unsigned long long* hbad;
    uint32_t* hout;
    void* va = nullptr; size_t va_bytes = 0;
    size_t each = 0; std::vector<hsa_amd_vmem_alloc_handle_t> h;
    bool mapped = false;
    void* interop = nullptr; size_t interop_bytes = 0;
    void reply(const char* fmt, ...) {
        char b[2048]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
        send_msg(s, b);
    }
    uint32_t* base() { return (uint32_t*)(interop ? interop : va); }
    size_t bytes() { return interop ? interop_bytes : h.size() * each; }
    void ensure_va(size_t total) {
        if (va && va_bytes == total) return;
        if (va) SK(hsa_amd_vmem_address_free(va, va_bytes));
        SK(hsa_amd_vmem_address_reserve(&va, total, 0, 0)); va_bytes = total;
    }
    double map_all() {
        double t = now_ms();
        hsa_amd_memory_access_desc_t acc{ HSA_ACCESS_PERMISSION_RW, gpu };
        for (size_t i = 0; i < h.size(); ++i) SK(hsa_amd_vmem_map((char*)va + i * each, each, 0, h[i], 0));
        double t1 = now_ms();
        for (size_t i = 0; i < h.size(); ++i) SK(hsa_amd_vmem_set_access((char*)va + i * each, each, &acc, 1));
        mapped = true;
        return (now_ms() - t1) * 1000 + (t1 - t);   // not used: see callers
    }
    void run() {
        for (;;) {
            std::vector<int> fds;
            std::string c = recv_msg(s, &fds);
            if (c.empty()) exit(0);
            char op[32] = {}; unsigned long long a = 0, b = 0; sscanf(c.c_str(), "%31s %llu %llu", op, &a, &b);
            std::string o = op;
            if (o == "import") {             // import <count> <bytes_each>; fds follow in batches
                size_t count = a; each = b;
                while (fds.size() < count) { std::string more = recv_msg(s, &fds); if (more.empty()) exit(3); }
                h.assign(count, {});
                double t0 = now_ms();
                for (size_t i = 0; i < count; ++i) SK(hsa_amd_vmem_import_shareable_handle(fds[i], &h[i]));
                double t1 = now_ms();
                for (int fd : fds) close(fd);   // the imported handle holds its own reference
                ensure_va(count * each);
                double t2 = now_ms();
                hsa_amd_memory_access_desc_t acc{ HSA_ACCESS_PERMISSION_RW, gpu };
                for (size_t i = 0; i < count; ++i) SK(hsa_amd_vmem_map((char*)va + i * each, each, 0, h[i], 0));
                double t3 = now_ms();
                for (size_t i = 0; i < count; ++i) SK(hsa_amd_vmem_set_access((char*)va + i * each, each, &acc, 1));
                double t4 = now_ms();
                mapped = true;
                reply("ok import_ms=%.3f reserve_ms=%.3f map_ms=%.3f access_ms=%.3f total_ms=%.3f", t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0);
            } else if (o == "create") {      // create <count> <bytes_each>: own handles (a third process)
                size_t count = a; each = b; h.assign(count, {});
                for (size_t i = 0; i < count; ++i) SK(hsa_amd_vmem_handle_create(vram, each, MEMORY_TYPE_NONE, 0, &h[i]));
                ensure_va(count * each);
                hsa_amd_memory_access_desc_t acc{ HSA_ACCESS_PERMISSION_RW, gpu };
                for (size_t i = 0; i < count; ++i) { SK(hsa_amd_vmem_map((char*)va + i * each, each, 0, h[i], 0)); SK(hsa_amd_vmem_set_access((char*)va + i * each, each, &acc, 1)); }
                mapped = true;
                reply("ok va=%p", va);
            } else if (o == "interop") {     // interop: one fd from hsa_amd_portable_export_dmabuf
                if (fds.size() != 1) { reply("err fds=%zu", fds.size()); continue; }
                size_t sz = 0; void* p = nullptr;
                double t0 = now_ms();
                hsa_status_t r = hsa_amd_interop_map_buffer(1, &gpu, fds[0], 0, &sz, &p, nullptr, nullptr);
                double t1 = now_ms();
                close(fds[0]);
                if (r != HSA_STATUS_SUCCESS) { const char* m = "?"; hsa_status_string(r, &m); reply("err interop_map_buffer %d %s", (int)r, m); continue; }
                interop = p; interop_bytes = sz;
                reply("ok interop size=%zu ptr=%p map_ms=%.3f", sz, p, t1 - t0);
            } else if (o == "interop_unmap") {
                SK(hsa_amd_interop_unmap_buffer(interop)); interop = nullptr; reply("ok");
            } else if (o == "fill") {
                double t0 = now_ms();
                kfill<<<2048, 256, 0, st>>>(base(), bytes() / 4, (uint32_t)a); HK(hipGetLastError()); HK(hipStreamSynchronize(st));
                reply("ok fill_ms=%.3f", now_ms() - t0);
            } else if (o == "check") {
                *hbad = 0; HK(hipMemcpyAsync(dbad, hbad, 8, hipMemcpyHostToDevice, st));
                double t0 = now_ms();
                kcheck<<<2048, 256, 0, st>>>(base(), bytes() / 4, (uint32_t)a, dbad); HK(hipGetLastError());
                HK(hipMemcpyAsync(hbad, dbad, 8, hipMemcpyDeviceToHost, st)); HK(hipStreamSynchronize(st));
                reply("ok bad=%llu of=%zu check_ms=%.3f", *hbad, bytes() / 4, now_ms() - t0);
            } else if (o == "fillc") {
                int ng = (int)(bytes() / G2);
                kfillc<<<64, 256, 0, st>>>(base(), G2 / 4, ng, (uint32_t)a); HK(hipGetLastError()); HK(hipStreamSynchronize(st));
                reply("ok");
            } else if (o == "peekc") {       // granules whose first word is a
                int ng = (int)(bytes() / G2);
                kpeekc<<<4, 256, 0, st>>>(base(), G2 / 4, ng, hout); HK(hipGetLastError()); HK(hipStreamSynchronize(st));
                int k = 0; for (int g = 0; g < ng; ++g) k += hout[g] == (uint32_t)a;
                reply("ok match=%d of=%d", k, ng);
            } else if (o == "unmap") {       // unmap <flush> <release>: every mapping; keep the VA
                double t0 = now_ms();
                for (size_t i = 0; i < h.size(); ++i) SK(hsa_amd_vmem_unmap((char*)va + i * each, each));
                if (a) flush_by_map();
                if (b) { for (auto& x : h) SK(hsa_amd_vmem_handle_release(x)); h.clear(); }
                mapped = false;
                reply("ok unmap_ms=%.3f", now_ms() - t0);
            } else if (o == "release") {     // the handles, after an unmap without release
                for (auto& x : h) SK(hsa_amd_vmem_handle_release(x)); h.clear(); reply("ok");
            } else if (o == "flush") {
                flush_by_map(); reply("ok");
            } else if (o == "exit") {
                reply("ok bye"); exit(0);
            } else reply("err unknown %s", op);
        }
    }
};

static int worker_main(int s) {
    Worker w; w.s = s;
    HK(hipSetDevice(0));
    HK(hipStreamCreate(&w.st));
    HK(hipMalloc((void**)&w.dbad, 8));
    HK(hipHostMalloc((void**)&w.hbad, 8, hipHostMallocDefault));
    HK(hipHostMalloc((void**)&w.hout, 4096 * 4, hipHostMallocMapped));
    hsa_up();
    w.reply("ready");
    w.run();
    return 0;
}

/* ================= manager (M) ================= */
static std::string self_exe;
struct Child { pid_t pid = 0; int s = -1; };
static Child spawn() {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sv)) { perror("socketpair"); exit(2); }
    pid_t p = fork();
    if (p == 0) {
        int fd = dup(sv[1]);   // without CLOEXEC: the only fd the worker inherits on purpose
        std::string a = std::to_string(fd);
        execl(self_exe.c_str(), self_exe.c_str(), "--worker", a.c_str(), (char*)nullptr);
        _exit(127);
    }
    close(sv[1]);
    Child c{ p, sv[0] };
    std::string r = recv_msg(c.s);
    if (r != "ready") { fprintf(stderr, "worker %d did not start: '%s'\n", p, r.c_str()); exit(2); }
    return c;
}
static std::string cmd(Child& c, const std::string& line) {
    send_msg(c.s, line);
    std::string r = recv_msg(c.s);
    if (r.rfind("ok", 0) != 0) { printf("  [w%d] %s -> FAILED: '%s'\n", c.pid, line.c_str(), r.c_str()); }
    return r;
}
static int reap(Child& c, bool kill9) {
    if (kill9) kill(c.pid, SIGKILL); else { send_msg(c.s, "exit"); recv_msg(c.s); }
    int st = 0; waitpid(c.pid, &st, 0); close(c.s);
    return WIFSIGNALED(st) ? -WTERMSIG(st) : WEXITSTATUS(st);
}
static double field(const std::string& r, const char* key) {
    size_t p = r.find(std::string(key) + "=");
    return p == std::string::npos ? -1 : atof(r.c_str() + p + strlen(key) + 1);
}

/* sysfs and fdinfo */
static std::string sysfs_dir;
static long long sysfs_used() {
    if (sysfs_dir.empty()) {
        for (int i = 0; i < 16; ++i) {
            std::string d = "/sys/class/drm/card" + std::to_string(i) + "/device/";
            FILE* f = fopen((d + "vendor").c_str(), "r"); if (!f) continue;
            char v[32] = {}; fgets(v, sizeof v, f); fclose(f);
            if (strstr(v, "0x1002") && access((d + "mem_info_vram_used").c_str(), R_OK) == 0) { sysfs_dir = d; break; }
        }
    }
    FILE* f = fopen((sysfs_dir + "mem_info_vram_used").c_str(), "r"); if (!f) return -1;
    long long v = -1; fscanf(f, "%lld", &v); fclose(f); return v;
}
struct Fdinfo { long long vram = 0, resident = 0, shared = 0, gtt = 0; int clients = 0; };
static Fdinfo fdinfo(pid_t pid) {
    Fdinfo r; std::set<std::string> seen;
    std::string d = "/proc/" + std::to_string(pid) + "/fdinfo";
    DIR* dir = opendir(d.c_str()); if (!dir) return r;
    while (struct dirent* e = readdir(dir)) {
        if (e->d_name[0] == '.') continue;
        FILE* f = fopen((d + "/" + e->d_name).c_str(), "r"); if (!f) continue;
        char line[256]; std::map<std::string, long long> kv; std::string client, drv;
        while (fgets(line, sizeof line, f)) {
            char k[128]; char v[128];
            if (sscanf(line, "%127[^:]: %127[^\n]", k, v) != 2) continue;
            if (!strcmp(k, "drm-driver")) drv = v;
            else if (!strcmp(k, "drm-client-id")) client = v;
            else { long long n = 0; char unit[16] = ""; if (sscanf(v, "%lld %15s", &n, unit) >= 1) { if (!strcmp(unit, "KiB")) n <<= 10; else if (!strcmp(unit, "MiB")) n <<= 20; kv[k] = n; } }
        }
        fclose(f);
        if (drv != "amdgpu" || client.empty() || !seen.insert(client).second) continue;
        r.clients++;
        r.vram += kv.count("drm-total-vram") ? kv["drm-total-vram"] : kv["drm-memory-vram"];
        r.resident += kv["drm-resident-vram"]; r.shared += kv["drm-shared-vram"]; r.gtt += kv.count("drm-total-gtt") ? kv["drm-total-gtt"] : kv["drm-memory-gtt"];
    }
    closedir(dir);
    return r;
}
static long long rss_kb(pid_t pid) {
    FILE* f = fopen(("/proc/" + std::to_string(pid) + "/status").c_str(), "r"); if (!f) return -1;
    char line[256]; long long v = -1;
    while (fgets(line, sizeof line, f)) if (!strncmp(line, "VmRSS:", 6)) sscanf(line + 6, "%lld", &v);
    fclose(f); return v;
}
static std::string mib(long long b) { char s[32]; snprintf(s, sizeof s, "%.1f MiB", b / (double)MiB); return s; }
static std::string fdi(pid_t p) {
    Fdinfo f = fdinfo(p); char s[256];
    snprintf(s, sizeof s, "total %s resident %s shared %s (clients %d) rss %lld MiB", mib(f.vram).c_str(), mib(f.resident).c_str(), mib(f.shared).c_str(), f.clients, rss_kb(p) / 1024);
    return s;
}

/* M's handles */
struct Set { size_t each = 0; std::vector<hsa_amd_vmem_alloc_handle_t> h; std::vector<int> fds; };
static Set make_set(size_t count, size_t each) {
    Set s; s.each = each; s.h.resize(count);
    for (auto& x : s.h) SK(hsa_amd_vmem_handle_create(vram, each, MEMORY_TYPE_NONE, 0, &x));
    return s;
}
static double export_set(Set& s) {     // fresh fds (CLOEXEC, so a worker gets them only via SCM_RIGHTS)
    double t0 = now_ms();
    s.fds.assign(s.h.size(), -1);
    for (size_t i = 0; i < s.h.size(); ++i) { SK(hsa_amd_vmem_export_shareable_handle(&s.fds[i], s.h[i], 0)); fcntl(s.fds[i], F_SETFD, FD_CLOEXEC); }
    return now_ms() - t0;
}
static void close_fds(Set& s) { for (int fd : s.fds) close(fd); s.fds.clear(); }
static void release_set(Set& s) { close_fds(s); for (auto& x : s.h) SK(hsa_amd_vmem_handle_release(x)); s.h.clear(); }
/* export (if needed), send, import+map in the worker; M closes its fds afterwards unless keep */
static std::string give(Child& c, Set& s, bool keep_fds = false) {
    if (s.fds.empty()) export_set(s);
    send_msg(c.s, "import " + std::to_string(s.h.size()) + " " + std::to_string(s.each));
    for (size_t i = 0; i < s.fds.size(); i += 200) send_msg(c.s, "fds", &s.fds[i], (int)std::min<size_t>(200, s.fds.size() - i));
    std::string r = recv_msg(c.s);
    if (r.rfind("ok", 0) != 0) printf("  [w%d] import -> FAILED: '%s'\n", c.pid, r.c_str());
    if (!keep_fds) close_fds(s);
    return r;
}
static void settle() { usleep(300000); }

/* ---------------- tests ---------------- */
static int t_basic() {
    printf("== basic: M creates and exports, W imports, maps, writes with a kernel, reads back\n");
    struct { size_t count, each; } cfg[] = { { 32, G2 }, { 1, 64 * MiB } };
    for (auto& k : cfg) {
        Set s = make_set(k.count, k.each);
        double ex = export_set(s);
        Child w = spawn();
        std::string r = give(w, s);
        std::string f = cmd(w, "fill 1234"), ck = cmd(w, "check 1234");
        printf("  %zu x %zu MiB: export %.3f ms; W %s; fill %s; check %s\n", k.count, k.each / MiB, ex, r.c_str(), f.c_str(), ck.c_str());
        printf("  RESULT basic %zux%zuMiB %s\n", k.count, k.each / MiB, field(ck, "bad") == 0 ? "PASS" : "FAIL");
        reap(w, false); release_set(s);
    }
    return 0;
}

static int t_survive(size_t total_mib) {
    printf("== survive: W fills and exits (normally / SIGKILL); M holds the handles; W2 imports: intact? (%zu MiB)\n", total_mib);
    size_t eachs[] = { G2, 64 * MiB, total_mib * MiB };
    for (size_t each : eachs) {
        size_t count = total_mib * MiB / each;
        long long u0 = sysfs_used();
        Set s = make_set(count, each);
        long long u1 = sysfs_used();
        Child w1 = spawn();
        std::string r1 = give(w1, s);
        cmd(w1, "fill 1"); std::string c1 = cmd(w1, "check 1");
        int e1 = reap(w1, false);
        Child w2 = spawn();
        std::string r2 = give(w2, s);
        std::string c2 = cmd(w2, "check 1");
        cmd(w2, "fill 2");
        int e2 = reap(w2, true);
        settle();
        long long u2 = sysfs_used();
        Child w3 = spawn();
        std::string r3 = give(w3, s);
        std::string c3 = cmd(w3, "check 2");
        reap(w3, false);
        double gib = total_mib / 1024.0;
        printf("  %zu x %zu MiB: sysfs +%s on create; after W2 killed %s vs created\n", count, each / MiB, mib(u1 - u0).c_str(), mib(u2 - u1).c_str());
        printf("    W1 import: %s | own check %s | exit %d\n", r1.c_str(), c1.c_str(), e1);
        printf("    W2 import: %s | W1's data %s | exit %d (SIGKILL)\n", r2.c_str(), c2.c_str(), e2);
        printf("    W3 import: %s | W2's data %s\n", r3.c_str(), c3.c_str());
        printf("  RESULT survive each=%zuMiB normal-exit %s sigkill %s; import+map per GiB: %.2f / %.2f / %.2f ms (import %.2f map %.2f access %.2f)\n", each / MiB,
               field(c2, "bad") == 0 ? "PASS" : "FAIL", field(c3, "bad") == 0 ? "PASS" : "FAIL",
               field(r1, "total_ms") / gib, field(r2, "total_ms") / gib, field(r3, "total_ms") / gib,
               field(r3, "import_ms") / gib, field(r3, "map_ms") / gib, field(r3, "access_ms") / gib);
        release_set(s);
    }
    return 0;
}

static int t_share() {
    printf("== share: two workers map the same handles at once\n");
    Set s = make_set(128, G2);   // 256 MiB
    export_set(s);
    Child a = spawn(), b = spawn();
    give(a, s, true); give(b, s, true); close_fds(s);
    cmd(a, "fill 11");
    std::string bc = cmd(b, "check 11");
    cmd(b, "fill 22");
    std::string ac = cmd(a, "check 22");
    // both reading at once: send both checks before reading either reply
    send_msg(a.s, "check 22"); send_msg(b.s, "check 22");
    std::string ra = recv_msg(a.s), rb = recv_msg(b.s);
    printf("  B reads A's write: %s\n  A reads B's write: %s\n  concurrent reads: A %s | B %s\n", bc.c_str(), ac.c_str(), ra.c_str(), rb.c_str());
    printf("  M fdinfo %s\n  A fdinfo %s\n  B fdinfo %s\n", fdi(getpid()).c_str(), fdi(a.pid).c_str(), fdi(b.pid).c_str());
    bool ok = field(bc, "bad") == 0 && field(ac, "bad") == 0 && field(ra, "bad") == 0 && field(rb, "bad") == 0;
    printf("  RESULT share %s\n", ok ? "PASS" : "FAIL");
    reap(a, false); reap(b, false); release_set(s);
    return 0;
}

/* release: refcount, sysfs, and the cross-process aliasing check.
 * order m_first: M releases while W maps (W is the last holder; W's unmap frees the pages)
 * order w_first: W unmaps first, then M releases (M frees the pages; W never had them freed under it)
 * flush: none | w (W flushes after its unmap) | m (M flushes after its release) */
static int t_release(int ng, int rounds) {
    printf("== release: refcount, sysfs, aliasing (%d x 2 MiB, %d rounds per case)\n", ng, rounds);
    // part 1: refcount
    {
        Set s = make_set(ng, G2);
        Child w = spawn();
        give(w, s);
        cmd(w, "fill 5");
        settle();
        long long u0 = sysfs_used();
        release_set(s);   // M lets go of handles and fds while W maps
        settle();
        long long u1 = sysfs_used();
        std::string c = cmd(w, "check 5");
        cmd(w, "fill 6"); std::string c2 = cmd(w, "check 6");
        printf("  M released while W maps: sysfs %+.1f MiB; W's data %s; W rewrites %s\n", (u1 - u0) / (double)MiB, c.c_str(), c2.c_str());
        printf("  W fdinfo %s\n", fdi(w.pid).c_str());
        cmd(w, "unmap 1 1");
        settle();
        long long u2 = sysfs_used();
        printf("  after W unmaps and releases: sysfs %+.1f MiB vs W mapped (expect -%.0f MiB)\n", (u2 - u1) / (double)MiB, ng * 2.0);
        printf("  W fdinfo %s\n", fdi(w.pid).c_str());
        const long long freed = u1 - u2, want = (long long)ng * (long long)G2;
        printf("  RESULT refcount %s, freed-on-last-unmap %s\n", field(c, "bad") == 0 && field(c2, "bad") == 0 ? "PASS" : "FAIL",
               freed > want * 3 / 4 && freed < want * 5 / 4 ? "PASS" : "UNCLEAR (Swift moves sysfs)");
        reap(w, false);
    }
    // part 2: aliasing
    const char* orders[] = { "w_own", "m_first", "w_first" };
    const char* flushes[] = { "none", "w", "m" };
    for (const char* ord : orders) for (const char* fl : flushes) {
        if (strcmp(ord, "w_first") && !strcmp(fl, "m")) continue;   // M frees nothing in these orders
        int worst = 0, total = 0;
        for (int r = 0; r < rounds; ++r) {
            Set s;
            Child w = spawn();
            Child p = spawn();   // started before the release, so its own context does not take the freed pages
            if (!strcmp(ord, "w_own")) cmd(w, "create " + std::to_string(ng) + " " + std::to_string(G2));   // control: no sharing
            else { s = make_set(ng, G2); give(w, s); }
            cmd(w, "fillc 287454020");   // 0x11223344
            bool wflush = !strcmp(fl, "w");
            if (!strcmp(ord, "w_own")) {
                cmd(w, wflush ? "unmap 1 1" : "unmap 0 1");
            } else if (!strcmp(ord, "m_first")) {
                release_set(s);
                cmd(w, wflush ? "unmap 1 1" : "unmap 0 1");     // W's release frees the pages
            } else {
                cmd(w, wflush ? "unmap 1 1" : "unmap 0 1");
                release_set(s);                                  // M's release frees the pages
                if (!strcmp(fl, "m")) flush_by_map();
            }
            // the third process takes fresh pages
            cmd(p, "create " + std::to_string(ng) + " " + std::to_string(G2));
            cmd(p, "fillc 572662306");   // 0x22222222
            // W maps new pages (its own) at its old VA and writes through it
            cmd(w, "create " + std::to_string(ng) + " " + std::to_string(G2));
            cmd(w, "fillc 858993459");   // 0x33333333
            std::string pk = cmd(p, "peekc 858993459");
            int al = (int)field(pk, "match");
            total += al; if (al > worst) worst = al;
            reap(p, false); reap(w, false);
        }
        printf("  RESULT alias order=%s flush=%s: worst %d/%d granules, total %d over %d rounds\n", ord, fl, worst, ng, total, rounds);
        fflush(stdout);
    }
    return 0;
}

/* remap: W unmaps shared handle X (M keeps it) and maps another shared handle Y at the same VA.
 * Without a flush, do W's writes to Y land in X, which other workers still use? */
static int t_remap(int ng, int rounds) {
    printf("== remap: W swaps shared X for shared Y at the same VA; X intact for others? (%d x 2 MiB, %d rounds)\n", ng, rounds);
    for (int fl = 0; fl < 2; ++fl) {
        long long worst = 0; int hit = 0;
        for (int r = 0; r < rounds; ++r) {
            Set x = make_set(ng, G2), y = make_set(ng, G2);
            Child w = spawn(), w2 = spawn();
            give(w, x, true);
            cmd(w, "fill 5");
            cmd(w, fl ? "unmap 1 1" : "unmap 0 1");
            give(w, y);                       // same count and size: W reuses its VA
            cmd(w, "fill 9");
            give(w2, x);
            std::string c = cmd(w2, "check 5");
            long long bad = (long long)field(c, "bad");
            if (bad > worst) worst = bad; hit += bad > 0;
            reap(w, false); reap(w2, false); release_set(x); release_set(y);
        }
        printf("  RESULT remap flush=%s: X corrupted in %d/%d rounds, worst %lld of %d words\n", fl ? "w" : "none", hit, rounds, worst, ng * (int)(G2 / 4));
        fflush(stdout);
    }
    return 0;
}

static int t_account() {
    printf("== account: sysfs and fdinfo as M creates, exports, and workers map (512 MiB as 256 x 2 MiB)\n");
    long long u0 = sysfs_used();
    printf("  M after hsa_init: %s\n", fdi(getpid()).c_str());
    Set s = make_set(256, G2);
    long long u1 = sysfs_used();
    printf("  M created 512 MiB: sysfs %+.1f MiB; M %s\n", (u1 - u0) / (double)MiB, fdi(getpid()).c_str());
    export_set(s);
    printf("  M exported: M %s\n", fdi(getpid()).c_str());
    Child a = spawn();
    long long ua0 = sysfs_used();
    printf("  W1 started (HIP init, no maps): W1 %s\n", fdi(a.pid).c_str());
    give(a, s, true);
    long long ua1 = sysfs_used();
    printf("  W1 mapped: sysfs %+.1f MiB; M %s\n             W1 %s\n", (ua1 - ua0) / (double)MiB, fdi(getpid()).c_str(), fdi(a.pid).c_str());
    Child b = spawn();
    long long ub0 = sysfs_used();
    give(b, s, true); close_fds(s);
    long long ub1 = sysfs_used();
    printf("  W2 mapped too: sysfs %+.1f MiB; M %s\n             W1 %s\n             W2 %s\n", (ub1 - ub0) / (double)MiB, fdi(getpid()).c_str(), fdi(a.pid).c_str(), fdi(b.pid).c_str());
    printf("  M closed its fds: M %s\n", fdi(getpid()).c_str());
    reap(a, true); reap(b, false); settle();
    long long u2 = sysfs_used();
    printf("  workers gone: sysfs %+.1f MiB vs after create; M %s\n", (u2 - u1) / (double)MiB, fdi(getpid()).c_str());
    release_set(s); settle();
    long long u3 = sysfs_used();
    printf("  M released: sysfs %+.1f MiB vs start; M %s\n", (u3 - u0) / (double)MiB, fdi(getpid()).c_str());
    return 0;
}

static int t_interop() {
    printf("== interop: hsa_amd_portable_export_dmabuf (pool allocation) + hsa_amd_interop_map_buffer\n");
    void* p = nullptr; size_t sz = 64 * MiB;
    SK(hsa_amd_memory_pool_allocate(vram, sz, 0, &p));
    int fd = -1; uint64_t off = 0;
    hsa_status_t r = hsa_amd_portable_export_dmabuf(p, sz, &fd, &off);
    if (r != HSA_STATUS_SUCCESS) { const char* m; hsa_status_string(r, &m); printf("  export failed: %s\n  RESULT interop FAIL\n", m); return 0; }
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    Child w = spawn();
    send_msg(w.s, "interop", &fd, 1);
    std::string im = recv_msg(w.s);
    printf("  W: %s (offset %llu)\n", im.c_str(), (unsigned long long)off);
    if (im.rfind("ok", 0) != 0) { printf("  RESULT interop FAIL\n"); reap(w, false); close(fd); return 0; }
    cmd(w, "fill 77"); std::string c1 = cmd(w, "check 77");
    close(fd); SK(hsa_amd_memory_pool_free(p));   // M lets go while W maps
    settle();
    std::string c2 = cmd(w, "check 77");
    printf("  W check %s; after M freed its allocation and fd: %s\n  W fdinfo %s\n", c1.c_str(), c2.c_str(), fdi(w.pid).c_str());
    printf("  RESULT interop map %s, survives M's free %s\n", field(c1, "bad") == 0 ? "PASS" : "FAIL", field(c2, "bad") == 0 ? "PASS" : "FAIL");
    cmd(w, "interop_unmap");
    reap(w, false);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 3 && !strcmp(argv[1], "--worker")) return worker_main(atoi(argv[2]));
    if (argc < 2) { printf("usage: %s basic|survive [MiB]|share|release [granules] [rounds]|account|ctx|interop\n", argv[0]); return 1; }
    char buf[4096]; ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1); buf[n > 0 ? n : 0] = 0; self_exe = buf;
    signal(SIGPIPE, SIG_IGN);
    std::string t = argv[1];
    if (t == "ctx") {   // M's own cost; this process makes no HIP call
        sysfs_used();
        long long u0 = sysfs_used();
        printf("== ctx: M's own cost\n  before hsa_init: %s\n", fdi(getpid()).c_str());
        double t0 = now_ms(); hsa_up(); double t1 = now_ms();
        long long u1 = sysfs_used();
        printf("  after hsa_init (%.0f ms): sysfs %+.1f MiB; %s\n", t1 - t0, (u1 - u0) / (double)MiB, fdi(getpid()).c_str());
        Set s = make_set(1, G2); export_set(s);
        printf("  holding one 2 MiB handle, exported: %s\n", fdi(getpid()).c_str());
        Set big = make_set(256, G2); export_set(big);
        printf("  holding 257 handles (514 MiB), exported: %s\n", fdi(getpid()).c_str());
        release_set(big); release_set(s);
        return 0;
    }
    hsa_up();
    sysfs_used();
    printf("sysfs %s; vram used %s\n", sysfs_dir.c_str(), mib(sysfs_used()).c_str());
    if (t == "basic") return t_basic();
    if (t == "survive") return t_survive(argc > 2 ? atoi(argv[2]) : 1024);
    if (t == "share") return t_share();
    if (t == "release") return t_release(argc > 2 ? atoi(argv[2]) : 64, argc > 3 ? atoi(argv[3]) : 5);
    if (t == "remap") return t_remap(argc > 2 ? atoi(argv[2]) : 64, argc > 3 ? atoi(argv[3]) : 5);
    if (t == "account") return t_account();
    if (t == "interop") return t_interop();
    printf("unknown test %s\n", t.c_str());
    return 1;
}
