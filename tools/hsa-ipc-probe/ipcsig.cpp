// Do HSA IPC signals work across processes on this card, and how fast against a socket ack?
// Parent P (the "engine") and child C (the "manager"), each with its own hsa_init. Plain HSA.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <string>
#include <vector>
static hsa_agent_t gpu{}; static hsa_amd_memory_pool_t vram{};
static hsa_status_t pools(hsa_amd_memory_pool_t p, void*) {
    hsa_amd_segment_t seg; uint32_t fl = 0;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
    if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !vram.handle) vram = p;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t agents(hsa_agent_t a, void*) {
    hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU && !gpu.handle) { gpu = a; hsa_amd_agent_iterate_memory_pools(a, pools, nullptr); }
    return HSA_STATUS_SUCCESS;
}
static uint64_t now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec; }
#define SK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { fprintf(stderr, "%s: %s -> 0x%x\n", who, #x, (unsigned)s_); exit(9); } } while (0)
static const char* who = "?";
static void wr(int s, const void* p, size_t n) { if (write(s, p, n) != (ssize_t)n) exit(8); }
static void rd(int s, void* p, size_t n) { size_t g = 0; while (g < n) { ssize_t r = read(s, (char*)p + g, n - g); if (r <= 0) exit(7); g += r; } }
static std::string vramfd() {   // this process's drm-memory-vram from fdinfo, summed over distinct clients
    long kib = 0; char path[64];
    for (int fd = 0; fd < 256; ++fd) {
        snprintf(path, sizeof path, "/proc/self/fdinfo/%d", fd);
        FILE* f = fopen(path, "r"); if (!f) continue;
        char line[256]; long v = -1; bool amd = false;
        while (fgets(line, sizeof line, f)) { if (strstr(line, "drm-driver:") && strstr(line, "amdgpu")) amd = true; if (sscanf(line, "drm-memory-vram: %ld", &v) == 1) {} }
        fclose(f);
        if (amd && v > kib) kib = v;
    }
    char b[64]; snprintf(b, sizeof b, "%.1f MiB", kib / 1024.0); return b;
}
static void stats(const char* name, std::vector<double>& us) {
    std::sort(us.begin(), us.end());
    printf("  %-58s median %7.1f us   p90 %7.1f   max %8.1f   (n=%zu)\n", name, us[us.size() / 2], us[us.size() * 9 / 10], us.back(), us.size());
}
static void up() { SK(hsa_init()); hsa_iterate_agents(agents, nullptr); if (!vram.handle) exit(3); }

static int child(int s) {
    who = "C"; up();
    hsa_amd_ipc_signal_t hb, hd;
    rd(s, &hb, sizeof hb); rd(s, &hd, sizeof hd);
    hsa_signal_t barrier, done;
    SK(hsa_amd_ipc_signal_attach(&hb, &barrier));
    SK(hsa_amd_ipc_signal_attach(&hd, &done));
    printf("C: attached both IPC signals; VRAM by fdinfo %s\n", vramfd().c_str());
    char c = 'k'; wr(s, &c, 1);
    for (;;) {
        char op; rd(s, &op, 1);
        if (op == 'q') break;
        if (op == 'b' || op == 'a') {          // wait on the IPC signal (blocked / active), report wake time
            hsa_signal_wait_scacquire(barrier, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, op == 'b' ? HSA_WAIT_STATE_BLOCKED : HSA_WAIT_STATE_ACTIVE);
            uint64_t t = now_ns(); wr(s, &t, sizeof t);
        } else if (op == 's') {                // the socket: wake on a byte
            char x; rd(s, &x, 1); uint64_t t = now_ns(); wr(s, &t, sizeof t);
        } else if (op == 'r') {                // C releases `done` (P waits on it): the completion direction
            uint64_t t = now_ns(); hsa_signal_store_screlease(done, 0); wr(s, &t, sizeof t);
        } else if (op == 'Q') {                // a queue of C's own, and a barrier-AND packet on the attached signal
            std::string v0 = vramfd();
            hsa_queue_t* q = nullptr;
            SK(hsa_queue_create(gpu, 1024, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &q));
            printf("C: a queue costs: VRAM %s -> %s\n", v0.c_str(), vramfd().c_str());
            hsa_signal_t comp; SK(hsa_signal_create(1, 0, nullptr, &comp));
            std::vector<double> us;
            for (int i = 0; i < 200; ++i) {
                hsa_signal_store_relaxed(comp, 1);
                char go = 'g'; wr(s, &go, 1);          // P sets barrier = 1 and answers
                rd(s, &go, 1);
                uint64_t idx = hsa_queue_add_write_index_relaxed(q, 1);
                hsa_barrier_and_packet_t* pk = (hsa_barrier_and_packet_t*)q->base_address + (idx & (q->size - 1));
                memset((char*)pk + 2, 0, sizeof *pk - 2);
                pk->dep_signal[0] = barrier; pk->completion_signal = comp;
                uint16_t hdr = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER);
                __atomic_store_n(&pk->header, hdr, __ATOMIC_RELEASE);
                hsa_signal_store_relaxed(q->doorbell_signal, idx);
                // It must not complete while the barrier is 1.
                hsa_signal_value_t early = hsa_signal_wait_scacquire(comp, HSA_SIGNAL_CONDITION_EQ, 0, 2000, HSA_WAIT_STATE_BLOCKED);
                if (early == 0) { printf("C: the barrier packet completed BEFORE the release (round %d)\n", i); break; }
                go = 'r'; wr(s, &go, 1);               // P releases now, sends its time
                uint64_t t0; rd(s, &t0, sizeof t0);
                hsa_signal_value_t v = hsa_signal_wait_scacquire(comp, HSA_SIGNAL_CONDITION_EQ, 0, 2000000, HSA_WAIT_STATE_ACTIVE);
                uint64_t t1 = now_ns();
                if (v != 0) { printf("C: the barrier packet did not complete within 2 s of the release (round %d)\n", i); break; }
                us.push_back((t1 - t0) / 1000.0);
            }
            if (!us.empty()) stats("P releases -> C's barrier-AND packet completes (GPU side)", us);
            char e = 'e'; wr(s, &e, 1);
            // A copy that depends on the IPC signal, completing onto the other IPC signal.
            void* dev = nullptr; SK(hsa_amd_memory_pool_allocate(vram, 2u << 20, 0, &dev));
            SK(hsa_amd_agents_allow_access(1, &gpu, nullptr, dev));
            hsa_agent_t cpu{}; hsa_iterate_agents([](hsa_agent_t a, void* d) { hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t); if (t == HSA_DEVICE_TYPE_CPU) *(hsa_agent_t*)d = a; return HSA_STATUS_SUCCESS; }, &cpu);
            void* host = aligned_alloc(4096, 2u << 20); memset(host, 0x5a, 2u << 20);
            void* locked = nullptr; SK(hsa_amd_memory_lock(host, 2u << 20, &gpu, 1, &locked));
            char go = 'c'; wr(s, &go, 1); rd(s, &go, 1);   // P: barrier = 1, done = 1
            std::string v1 = vramfd();
            hsa_status_t st = hsa_amd_memory_async_copy(dev, gpu, locked, cpu, 2u << 20, 1, &barrier, done);
            printf("C: async copy with the IPC barrier as dependency and the IPC `done` as completion: 0x%x; VRAM %s -> %s\n", (unsigned)st, v1.c_str(), vramfd().c_str());
            go = st == HSA_STATUS_SUCCESS ? 'y' : 'n'; wr(s, &go, 1);
            rd(s, &go, 1);
            hsa_amd_memory_unlock(host); hsa_amd_memory_pool_free(dev); hsa_queue_destroy(q);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 2 && !strcmp(argv[1], "--child")) return child(atoi(argv[2]));
    int sv[2]; socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    pid_t pid = fork();
    if (pid == 0) { close(sv[0]); char b[16]; snprintf(b, sizeof b, "%d", sv[1]); execl("/proc/self/exe", argv[0], "--child", b, (char*)nullptr); _exit(1); }
    close(sv[1]); int s = sv[0];
    who = "P"; up();
    hsa_signal_t barrier, done;
    SK(hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_IPC, &barrier));
    SK(hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_IPC, &done));
    hsa_amd_ipc_signal_t hb, hd;
    SK(hsa_amd_ipc_signal_create(barrier, &hb)); SK(hsa_amd_ipc_signal_create(done, &hd));
    wr(s, &hb, sizeof hb); wr(s, &hd, sizeof hd);
    char c; rd(s, &c, 1);
    printf("P: IPC signals created and attached in the other process\n");
    const int N = 2000;
    for (char mode : { 'b', 'a' }) {
        std::vector<double> us;
        for (int i = 0; i < N; ++i) {
            hsa_signal_store_screlease(barrier, 1);
            wr(s, &mode, 1); usleep(mode == 'b' ? 300 : 50);      // let it get into its wait
            uint64_t t0 = now_ns(); hsa_signal_store_screlease(barrier, 0);
            uint64_t t1; rd(s, &t1, sizeof t1); us.push_back(((double)t1 - (double)t0) / 1000.0);
        }
        stats(mode == 'b' ? "IPC signal, waiter blocked (HSA_WAIT_STATE_BLOCKED)" : "IPC signal, waiter spinning (HSA_WAIT_STATE_ACTIVE)", us);
    }
    { std::vector<double> us;
      for (int i = 0; i < N; ++i) { char m = 's'; wr(s, &m, 1); usleep(300); uint64_t t0 = now_ns(); wr(s, &m, 1); uint64_t t1; rd(s, &t1, sizeof t1); us.push_back(((double)t1 - (double)t0) / 1000.0); }
      stats("unix socket byte, reader blocked in read()", us); }
    { std::vector<double> us;     // the other direction: C releases, P waits
      for (int i = 0; i < N; ++i) { hsa_signal_store_screlease(done, 1); char m = 'r'; wr(s, &m, 1);
        hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED); uint64_t t1 = now_ns();
        uint64_t t0; rd(s, &t0, sizeof t0); us.push_back(((double)t1 - (double)t0) / 1000.0); }
      stats("IPC signal the other way (C releases, P blocked)", us); }
    char m = 'Q'; wr(s, &m, 1);
    for (;;) { rd(s, &c, 1); if (c == 'e') break; if (c == 'g') { hsa_signal_store_screlease(barrier, 1); wr(s, &c, 1); } else if (c == 'r') { uint64_t t0 = now_ns(); hsa_signal_store_screlease(barrier, 0); wr(s, &t0, sizeof t0); } }
    rd(s, &c, 1);   // 'c'
    hsa_signal_store_screlease(barrier, 1); hsa_signal_store_screlease(done, 1); wr(s, &c, 1);
    rd(s, &c, 1);
    if (c == 'y') {
        hsa_signal_value_t v = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_EQ, 0, 500000, HSA_WAIT_STATE_BLOCKED);
        printf("P: 0.5 s with the barrier held: the copy %s\n", v == 0 ? "COMPLETED (the dependency was not honoured)" : "has not completed (the dependency holds)");
        uint64_t t0 = now_ns(); hsa_signal_store_screlease(barrier, 0);
        v = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_EQ, 0, 5000000, HSA_WAIT_STATE_BLOCKED);
        printf("P: barrier released: the manager-side copy's completion %s in P after %.1f us (2 MiB copy included)\n", v == 0 ? "arrived" : "DID NOT ARRIVE", (now_ns() - t0) / 1000.0);
    }
    wr(s, &c, 1); m = 'q'; wr(s, &m, 1);
    int stt; waitpid(pid, &stt, 0);
    printf("child exit %d\n", WIFEXITED(stt) ? WEXITSTATUS(stt) : -WTERMSIG(stt));
    return 0;
}
