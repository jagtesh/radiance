// dual_gemm.cpp - r4d_gemm_bf16_nt_tiled in two libr4d builds side by side: are the bytes the same,
// and which is faster. Calls the exported launcher of each.
//
// Build: clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/core-10.0/include dual_gemm.cpp \
//          -o dual_gemm -L/opt/rocm/core-10.0/lib -lamdhip64 -ldl -Wl,-rpath,/opt/rocm/core-10.0/lib
// Run:   ./dual_gemm OLD.so NEW.so [time]
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef int (*GemmFn)(long a, long w, long c, int M, int K, int N, int SK, int tile, long stream);

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %d at %s:%d\n", (int)e_, __FILE__, __LINE__); std::exit(1); } } while (0)

static GemmFn load(const char* p) {
    void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::printf("dlopen %s: %s\n", p, dlerror()); std::exit(1); }
    GemmFn f = (GemmFn)dlsym(h, "r4d_gemm_bf16_nt_tiled");
    if (!f) { std::printf("no r4d_gemm_bf16_nt_tiled in %s\n", p); std::exit(1); }
    return f;
}
static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: %s OLD.so NEW.so [time]\n", argv[0]); return 2; }
    GemmFn fo = load(argv[1]), fn = load(argv[2]);
    const size_t AE = (size_t)4096 * 8192, WE = (size_t)8192 * 8192, CE = (size_t)4096 * 8192;
    uint16_t *dA, *dW, *dC1, *dC2;
    CK(hipMalloc(&dA, AE * 2)); CK(hipMalloc(&dW, WE * 2 * 2));   // room for weight rotation
    CK(hipMalloc(&dC1, CE * 2)); CK(hipMalloc(&dC2, CE * 2));
    {
        uint64_t z = 0x2545F4914F6CDD1Dull;
        auto r = [&] { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return (float)((int)(z % 2001) - 1000) / 1000.f; };
        std::vector<uint16_t> h(WE * 2);
        for (auto& v : h) v = bf(r());
        CK(hipMemcpy(dW, h.data(), h.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(dA, h.data(), AE * 2, hipMemcpyHostToDevice));
    }
    struct S { int M, N, K, SK, tile; };
    const S cs[] = {
        { 1024, 4096, 4096, 1, 1 }, { 1024, 4096, 4096, 1, 2 }, { 1000, 4096, 4096, 1, 1 },
        { 77, 512, 2560, 1, 2 }, { 200, 520, 2560, 1, 1 }, { 333, 136, 1024, 1, 2 },
        { 1024, 4100, 4096, 1, 1 }, { 129, 1027, 512, 1, 2 }, { 2048, 2560, 2560, 2, 1 },
        { 513, 1280, 5120, 4, 1 }, { 96, 248, 5120, 5, 2 }, { 4096, 8192, 1024, 1, 1 },
        { 300, 4104, 2048, 1, 1 }, { 65, 16, 64, 1, 2 }, { 65, 8, 64, 1, 1 },
    };
    std::vector<uint16_t> h1(CE), h2(CE);
    int bad = 0;
    for (const S& c : cs) {
        const size_t ce = (size_t)c.M * c.N;
        CK(hipMemset(dC1, 0x5a, ce * 2)); CK(hipMemset(dC2, 0x5a, ce * 2));
        const int ro = fo((long)dA, (long)dW, (long)dC1, c.M, c.K, c.N, c.SK, c.tile, 0);
        const int rn = fn((long)dA, (long)dW, (long)dC2, c.M, c.K, c.N, c.SK, c.tile, 0);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(h1.data(), dC1, ce * 2, hipMemcpyDeviceToHost));
        CK(hipMemcpy(h2.data(), dC2, ce * 2, hipMemcpyDeviceToHost));
        const bool same = ro == rn && !std::memcmp(h1.data(), h2.data(), ce * 2);
        if (!same) ++bad;
        std::printf("  M=%5d N=%5d K=%5d SK=%d tile=%d  rc %d/%d  %s\n", c.M, c.N, c.K, c.SK, c.tile, ro, rn,
                    same ? "bytes match" : "BYTES DIFFER");
    }
    std::printf("bytes: %d of %zu cases differ\n", bad, sizeof cs / sizeof cs[0]);
    if (argc <= 3) return bad != 0;

    // Timing: tile chosen as the row chooses it (128 x 128 from 32 blocks), weights rotated past the
    // last-level cache as bf16_perf does.
    const S ts[] = {
        { 1024, 4096, 4096, 1, 1 }, { 2048, 4096, 4096, 1, 1 }, { 512, 4096, 4096, 1, 1 },
        { 2048, 2560, 2560, 1, 1 }, { 384, 2560, 2560, 1, 1 }, { 1024, 1280, 5120, 1, 1 },
        { 4096, 8192, 1024, 1, 1 }, { 256, 512, 2560, 1, 2 }, { 2048, 5120, 5120, 1, 1 },
    };
    std::printf("\n%-24s %10s %10s %8s\n", "M x N x K", "old us", "new us", "new/old");
    for (const S& c : ts) {
        const size_t wb = (size_t)c.N * c.K * 2;
        const int copies = (int)std::max<size_t>(2, std::min<size_t>(WE * 4 / wb, (256u << 20) / wb + 1));
        const int iters = std::max(60, copies * 2);
        double t[2];
        for (int v = 0; v < 2; ++v) {
            GemmFn f = v ? fn : fo;
            double best = 1e30;
            for (int r = 0; r < 3; ++r) {
                for (int i = 0; i < iters; ++i) f((long)dA, (long)(dW + (size_t)(i % copies) * (wb / 2)), (long)dC1, c.M, c.K, c.N, c.SK, c.tile, 0);
                hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
                CK(hipEventRecord(a, 0));
                for (int i = 0; i < iters; ++i) f((long)dA, (long)(dW + (size_t)(i % copies) * (wb / 2)), (long)dC1, c.M, c.K, c.N, c.SK, c.tile, 0);
                CK(hipEventRecord(b, 0)); CK(hipEventSynchronize(b));
                float ms; CK(hipEventElapsedTime(&ms, a, b));
                best = std::min(best, ms * 1000.0 / iters);
                CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
            }
            t[v] = best;
        }
        char l[40]; std::snprintf(l, sizeof l, "%d x %d x %d", c.M, c.N, c.K);
        std::printf("%-24s %10.1f %10.1f %8.3f\n", l, t[0], t[1], t[1] / t[0]);
    }
    return bad != 0;
}
