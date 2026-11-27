// dual_rmsnorm.cpp - rmsnorm in two libr4d builds side by side: are the bytes the same, and which
// is faster. Calls the exported r4d_rmsnorm_mult_bf16 of each.
//
// Build: clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/core-10.0/include dual_rmsnorm.cpp \
//          -o dual_rmsnorm -L/opt/rocm/core-10.0/lib -lamdhip64 -ldl -Wl,-rpath,/opt/rocm/core-10.0/lib
// Run:   ./dual_rmsnorm OLD.so NEW.so
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef int (*RmsFn)(long x, long w, long y, int M, int n, float eps, float wadd, float mult,
                     int w_f32, int x_ld, int y_ld, long stream);

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %d at %s:%d\n", (int)e_, __FILE__, __LINE__); std::exit(1); } } while (0)

static RmsFn load(const char* p) {
    void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::printf("dlopen %s: %s\n", p, dlerror()); std::exit(1); }
    RmsFn f = (RmsFn)dlsym(h, "r4d_rmsnorm_mult_bf16");
    if (!f) { std::printf("no r4d_rmsnorm_mult_bf16 in %s\n", p); std::exit(1); }
    return f;
}

static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }

static double time_us(RmsFn f, long x, long w, long y, int M, int n, int wf, int xld, int yld, int iters) {
    for (int i = 0; i < iters; ++i) f(x, w, y, M, n, 1e-6f, 0.f, 1.f, wf, xld, yld, 0);
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    double best = 1e30;
    for (int r = 0; r < 3; ++r) {
        CK(hipEventRecord(a, 0));
        for (int i = 0; i < iters; ++i) f(x, w, y, M, n, 1e-6f, 0.f, 1.f, wf, xld, yld, 0);
        CK(hipEventRecord(b, 0)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b));
        if (ms * 1000.0 / iters < best) best = ms * 1000.0 / iters;
    }
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    return best;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: %s OLD.so NEW.so [time]\n", argv[0]); return 2; }
    RmsFn fo = load(argv[1]), fn = load(argv[2]);
    const bool timing = argc > 3;
    const size_t maxe = (size_t)4096 * 20496 + 64;  // also >= 16384 x 256
    uint16_t *dx, *dyo, *dyn; void* dw;
    CK(hipMalloc(&dx, maxe * 2)); CK(hipMalloc(&dyo, maxe * 2)); CK(hipMalloc(&dyn, maxe * 2));
    CK(hipMalloc(&dw, 20496 * 4 + 64));
    std::vector<uint16_t> hx(maxe);
    uint64_t z = 0x9E3779B97F4A7C15ull;
    auto rnd = [&] { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return z; };
    for (auto& v : hx) {   // wide dynamic range: magnitudes 2^-20 .. 2^8, both signs
        const float m = std::ldexp(1.0f + (float)(rnd() % 1024) / 1024.f, (int)(rnd() % 29) - 20);
        v = bf(rnd() & 1 ? -m : m);
    }
    CK(hipMemcpy(dx, hx.data(), maxe * 2, hipMemcpyHostToDevice));
    std::vector<float> hwf(20496 + 16);
    for (auto& v : hwf) v = 0.5f + (float)(rnd() % 1000) / 1000.f;
    std::vector<uint16_t> hy1(maxe), hy2(maxe);

    const int ns[] = { 8, 128, 256, 1000, 1024, 2048, 2560, 4096, 5120, 5376, 8192, 16384, 20480 };
    const int Ms[] = { 1, 3, 32, 33, 64, 121, 512, 1024, 2048 };
    int bad = 0, cases = 0;
    for (int n : ns)
        for (int M : Ms) {
            if ((size_t)M * (n + 8) > maxe - 64) continue;
            for (int wf = 0; wf < 2; ++wf)
                for (int pad = 0; pad < 3; ++pad) {   // 0: dense rows, 1: ld + 8 (aligned), 2: ld + 3 (not)
                    const int ld = n + (pad == 1 ? 8 : pad == 2 ? 3 : 0);
                    if (wf) CK(hipMemcpy(dw, hwf.data(), n * 4, hipMemcpyHostToDevice));
                    else {
                        std::vector<uint16_t> g(n);
                        for (int i = 0; i < n; ++i) g[i] = bf(hwf[i]);
                        CK(hipMemcpy(dw, g.data(), n * 2, hipMemcpyHostToDevice));
                    }
                    for (int variant = 0; variant < 2; ++variant) {   // plain, and wadd + mult
                        const float wadd = variant ? 1.0f : 0.f, mult = variant ? 0.5f : 1.f;
                        CK(hipMemset(dyo, 0x5a, (size_t)M * ld * 2)); CK(hipMemset(dyn, 0x5a, (size_t)M * ld * 2));
                        const int ro = fo((long)dx, (long)dw, (long)dyo, M, n, 1e-6f, wadd, mult, wf, ld, ld, 0);
                        const int rn = fn((long)dx, (long)dw, (long)dyn, M, n, 1e-6f, wadd, mult, wf, ld, ld, 0);
                        CK(hipDeviceSynchronize());
                        CK(hipMemcpy(hy1.data(), dyo, (size_t)M * ld * 2, hipMemcpyDeviceToHost));
                        CK(hipMemcpy(hy2.data(), dyn, (size_t)M * ld * 2, hipMemcpyDeviceToHost));
                        ++cases;
                        if (ro != rn || std::memcmp(hy1.data(), hy2.data(), (size_t)M * ld * 2)) {
                            size_t first = 0;
                            while (first < (size_t)M * ld && hy1[first] == hy2[first]) ++first;
                            if (bad < 20) std::printf("  DIFF n=%d M=%d wf=%d ld=%d wadd=%g rc %d/%d first at %zu (%04x vs %04x)\n",
                                                      n, M, wf, ld, wadd, ro, rn, first, hy1[first], hy2[first]);
                            ++bad;
                        }
                    }
                }
        }
    std::printf("bytes: %d of %d cases differ\n", bad, cases);
    if (!timing) return bad != 0;
    std::printf("\n%-12s %10s %10s %8s\n", "M x n", "old us", "new us", "new/old");
    const int tM[] = { 1, 1, 1, 1, 1, 1, 8, 32, 32, 64, 128, 1024, 1024, 2048, 4096, 4096, 4096, 16384, 16384 };
    const int tn[] = { 4096, 5120, 256, 2048, 2560, 8192, 4096, 4096, 5120, 4096, 5120, 4096, 5120, 5120, 256, 128, 512, 128, 256 };
    for (int i = 0; i < (int)(sizeof tM / sizeof tM[0]); ++i) {
        const int M = tM[i], n = tn[i];
        const int it = M <= 64 ? 2000 : 500;
        const double a = time_us(fo, (long)dx, (long)dw, (long)dyo, M, n, 1, n, n, it);
        const double b = time_us(fn, (long)dx, (long)dw, (long)dyn, M, n, 1, n, n, it);
        char lbl[32]; std::snprintf(lbl, sizeof lbl, "%d x %d", M, n);
        std::printf("%-12s %10.2f %10.2f %8.2f\n", lbl, a, b, b / a);
    }
    return bad != 0;
}
