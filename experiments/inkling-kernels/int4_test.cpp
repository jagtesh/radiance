// gemm_int4 against a host reference, and its time beside the bf16 gemm_nt it replaces.
//   hipcc --offload-arch=gfx1201 -O2 -Iabi experiments/inkling-kernels/int4_test.cpp -x none \
//       build/radiance_home/kernels/libr4d.so -Wl,-rpath,$PWD/build/radiance_home/kernels -o int4_test
#include "rad_abi.h"
#include "rad_plugin.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <random>
#include <vector>
extern "C" int r4d_rad_gemm_int4(const RadArgs*, RadStream);
extern "C" int64_t r4d_rad_gemm_int4_scratch(const RadArgs*);
extern "C" int r4d_rad_gemm_bf16_m16(const RadArgs*, RadStream);
static void check(hipError_t x) { if (x) { puts(hipGetErrorString(x)); exit(1); } }
static void* dev(size_t n) { void* p; check(hipMalloc(&p, n)); return p; }
static RadTensor tensor(void* p, int dt, std::initializer_list<long> ds) {
    RadTensor t{}; t.rank = ds.size(); t.dtype = dt; t.data = p;
    long l = 1; int i = t.rank;
    for (auto it = std::rbegin(ds); it != std::rend(ds); ++it) { --i; t.shape[i] = *it; t.stride[i] = l; l *= *it; }
    return t;
}
static float us(RadArgs& a, int (*fn)(const RadArgs*, RadStream), int it) {
    hipEvent_t e0, e1; check(hipEventCreate(&e0)); check(hipEventCreate(&e1));
    std::vector<float> s;
    for (int t = 0; t < 5; ++t) {
        if (fn(&a, nullptr)) { puts("launch failed"); exit(2); }
        check(hipEventRecord(e0));
        for (int i = 0; i < it; ++i) fn(&a, nullptr);
        check(hipEventRecord(e1)); check(hipEventSynchronize(e1));
        float ms; check(hipEventElapsedTime(&ms, e0, e1)); s.push_back(ms * 1000 / it);
    }
    std::sort(s.begin(), s.end()); return s[2];
}
static bool one(int M, int N, int K, bool verify) {
    std::mt19937 rng(M * 7919 + N + K);
    std::vector<uint16_t> x((size_t)M * K), wb((size_t)N * K);
    std::vector<uint8_t> w4((size_t)N * K / 2); std::vector<int8_t> we((size_t)N * K / 32), wq((size_t)N * K);
    for (auto& v : x) v = rad_f32_to_bf16(((int)(rng() % 2001) - 1000) * 0.003f);
    for (auto& v : we) v = -(int)(rng() % 5) - 2;
    for (size_t i = 0; i < wq.size(); ++i) wq[i] = (int)(rng() % 15) - 7;
    for (size_t i = 0; i < w4.size(); ++i) w4[i] = (wq[2 * i] & 15) | ((wq[2 * i + 1] & 15) << 4);
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = rad_f32_to_bf16(wq[i] * std::ldexp(1.0f, we[i / 32]));
    void *dx = dev(x.size() * 2), *dw = dev(w4.size()), *de = dev(we.size()), *dy = dev((size_t)M * N * 2),
         *dwb = dev(wb.size() * 2), *dy2 = dev((size_t)M * N * 2);
    check(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    check(hipMemcpy(dw, w4.data(), w4.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(de, we.data(), we.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dwb, wb.data(), wb.size() * 2, hipMemcpyHostToDevice));
    RadTensor ts[4] = {tensor(dx, RAD_BF16, {M, K}), tensor(dw, RAD_BF16, {N, K / 4}),
                       tensor(de, RAD_BF16, {N, K / 64}), tensor(dy, RAD_BF16, {M, N})};
    RadParam pp[] = {RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K), RAD_STR("dtype", "bf16")};
    RadArgs a{}; a.t = ts; a.n_t = 4; a.p = pp; a.n_p = 4;
    a.scratch_bytes = r4d_rad_gemm_int4_scratch(&a); a.scratch = dev(a.scratch_bytes);
    if (int rc = r4d_rad_gemm_int4(&a, nullptr)) { printf("gemm_int4 failed (%d)\n", rc); return false; }
    check(hipDeviceSynchronize());
    bool ok = true;
    if (verify) {
        std::vector<uint16_t> y((size_t)M * N);
        check(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost));
        double worst = 0; long bad = 0;
        for (int m = 0; m < M; ++m) {
            std::vector<int> aq(K); std::vector<float> as(K / 32);
            for (int g = 0; g < K / 32; ++g) {
                float mx = 0;
                for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(rad_bf16_to_f32(x[(size_t)m * K + g * 32 + i])));
                const float s = mx > 0 ? mx / 7.0f : 1.0f, inv = 1.0f / s; as[g] = s;
                for (int i = 0; i < 32; ++i)
                    aq[g * 32 + i] = (int)std::fmin(std::fmax(std::rint(rad_bf16_to_f32(x[(size_t)m * K + g * 32 + i]) * inv), -7.0f), 7.0f);
            }
            for (int n = 0; n < N; ++n) {
                double ref = 0;
                for (int g = 0; g < K / 32; ++g) {
                    int sum = 0;
                    for (int i = 0; i < 32; ++i) sum += aq[g * 32 + i] * wq[(size_t)n * K + g * 32 + i];
                    ref += (double)sum * as[g] * std::ldexp(1.0, we[(size_t)n * (K / 32) + g]);
                }
                const double got = rad_bf16_to_f32(y[(size_t)m * N + n]), err = std::fabs(got - ref);
                worst = std::max(worst, err / (std::fabs(ref) + 1.0));
                if (err > 0.02 * (std::fabs(ref) + 1.0)) ++bad;
            }
        }
        ok = bad == 0;
        printf("M %3d N %5d K %5d: %s, worst relative error %.4f, %ld of %ld off\n", M, N, K, ok ? "matches" : "DIFFERS", worst, bad, (long)M * N);
    } else {
        RadTensor t2[3] = {tensor(dx, RAD_BF16, {M, K}), tensor(dwb, RAD_BF16, {N, K}), tensor(dy2, RAD_BF16, {M, N})};
        RadArgs b{}; b.t = t2; b.n_t = 3; b.p = pp; b.n_p = 4;
        printf("M %3d N %5d K %5d: int4 %7.1f us, bf16 gemm_nt %7.1f us\n", M, N, K, us(a, r4d_rad_gemm_int4, 20), us(b, r4d_rad_gemm_bf16_m16, 20));
    }
    for (void* p : {dx, dw, de, dy, dwb, dy2, a.scratch}) check(hipFree(p));
    return ok;
}
int main() {
    bool ok = one(1, 100, 256, true) & one(5, 200, 2304, true) & one(8, 3072, 2304, true) & one(19, 130, 3072, true) & one(8, 2304, 9216, true);
    if (!ok) return 1;
    for (int M : {1, 8}) { one(M, 9216, 2304, false); one(M, 2304, 9216, false); one(M, 3072, 2304, false); }
    return 0;
}
