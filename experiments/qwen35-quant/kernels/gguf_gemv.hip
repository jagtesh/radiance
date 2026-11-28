// gguf_gemv.hip -- prototype: the single-stream decode GEMV y[N] = dequant(W)[N,K] . x[K] for every
// GGUF block type Unsloth's Qwen3.5-4B files hold (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS), reading the
// blocks as stored, bf16 x, f32 math, bf16 y. Each type checked against ggml's dequantize_row_<type>
// on the host and timed with the weight rotated past the last-level cache.
//
// One wave a row (R rows a block); lane l takes the row's 32-element groups l, l+32, ...: it decodes
// that group's codes and scale (and min) from its super-block and adds its dot with x.
//
// Build: clang++ -x hip -O3 -std=c++17 --offload-arch=gfx1201 -ffp-contract=off gguf_gemv.hip -o gguf_gemv
// Run:   ./gguf_gemv TYPE N K [iters]     TYPE: q4_K q5_K q6_K q8_0 iq4_xs | all
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %d at %s:%d\n", (int)e_, __FILE__, __LINE__); std::exit(1); } } while (0)

enum T { Q4K, Q5K, Q6K, Q80, IQ4XS };
// elements a block, bytes a block
__host__ __device__ constexpr int QB(T t) { return t == Q80 ? 32 : 256; }
__host__ __device__ constexpr int BB(T t) { return t == Q4K ? 144 : t == Q5K ? 176 : t == Q6K ? 210 : t == Q80 ? 34 : 136; }

__constant__ int8_t kIQ4[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
static const int8_t hIQ4[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) { uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
__host__ __device__ __forceinline__ void scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
__device__ __forceinline__ float h2f_d(const uint8_t* p) { return __half2float(*(const __half*)p); }

// The dot of group g (32 elements) of a super-block with x[0..31].
template <T t> __device__ __forceinline__ float group_dot(const uint8_t* blk, int g, const uint16_t* x) {
    float xs[32];
    {
        const uint4* xv = (const uint4*)x;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = xv[i];
            const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) { xs[8 * i + 2 * k] = bf2f((uint16_t)w[k]); xs[8 * i + 2 * k + 1] = bf2f((uint16_t)(w[k] >> 16)); }
        }
    }
    if constexpr (t == Q4K || t == Q5K) {
        const float d = h2f_d(blk), dmin = h2f_d(blk + 2);
        int sc, m; scale_min(g, blk + 4, sc, m);
        const int chunk = g >> 1, hi = g & 1;
        const uint8_t* qs = blk + (t == Q4K ? 16 : 48) + 32 * chunk;
        float qd = 0.f, s = 0.f;
        uint32_t qh = 0;
        const uint4 a = *(const uint4*)qs, b = *(const uint4*)(qs + 16);
        const uint32_t q[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        uint32_t h[8] = {};
        if constexpr (t == Q5K) {
            const uint4 c = *(const uint4*)(blk + 16), e = *(const uint4*)(blk + 32);
            const uint32_t hh[8] = { c.x, c.y, c.z, c.w, e.x, e.y, e.z, e.w };
#pragma unroll
            for (int i = 0; i < 8; ++i) h[i] = hh[i];
            qh = 1u << g;     // bit g of qh[l] for element l of group g (u1/u2 shifting by 2 a chunk)
        }
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const uint32_t byte = (q[l >> 2] >> (8 * (l & 3))) & 0xFF;
            uint32_t v = hi ? (byte >> 4) : (byte & 0xF);
            if constexpr (t == Q5K) { const uint32_t hb = (h[l >> 2] >> (8 * (l & 3))) & 0xFF; v += (hb & qh) ? 16 : 0; }
            qd += (float)v * xs[l]; s += xs[l];
        }
        return d * (float)sc * qd - dmin * (float)m * s;
    } else if constexpr (t == Q6K) {
        // group g of 32: half n = g/4 (128 each), within it quarter qq = g%4 selects (ql offset, shift)
        const int n = g >> 2, qq = g & 3;
        const uint8_t* ql = blk + 64 * n + (qq & 1) * 32;
        const uint8_t* qh = blk + 128 + 32 * n;
        const int8_t* sc = (const int8_t*)(blk + 192) + 8 * n + 2 * qq;
        const float d = h2f_d(blk + 208);
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int lo = (qq >> 1) ? (ql[l] >> 4) : (ql[l] & 0xF);
            const int hb = (qh[l] >> (2 * qq)) & 3;
            const float v = (float)((lo | (hb << 4)) - 32);
            if (l < 16) a0 += v * xs[l]; else a1 += v * xs[l];
        }
        return d * ((float)sc[0] * a0 + (float)sc[1] * a1);
    } else if constexpr (t == Q80) {
        const float d = h2f_d(blk);
        const int8_t* q = (const int8_t*)(blk + 2);
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 32; ++l) a += (float)q[l] * xs[l];
        return d * a;
    } else {  // IQ4_XS
        const float d = h2f_d(blk);
        const uint16_t sh = *(const uint16_t*)(blk + 2);
        const int ls = ((blk[4 + g / 2] >> (4 * (g & 1))) & 0xF) | (((sh >> (2 * g)) & 3) << 4);
        const uint8_t* qs = blk + 8 + 16 * g;
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) a += (float)kIQ4[qs[j] & 0xF] * xs[j] + (float)kIQ4[qs[j] >> 4] * xs[j + 16];
        return d * (float)(ls - 32) * a;
    }
}

template <T t, int R>
__global__ __launch_bounds__(32 * R) void gemv(const uint8_t* __restrict__ W, const uint16_t* __restrict__ x,
                                               uint16_t* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * R + (threadIdx.x >> 5);
    if (row >= N) return;
    constexpr int GPB = QB(t) / 32;           // groups a block
    const int nb = K / QB(t), ng = K / 32;
    const uint8_t* wr = W + (size_t)row * nb * BB(t);
    float acc = 0.f;
    for (int g = lane; g < ng; g += 32)
        acc += group_dot<t>(wr + (size_t)(g / GPB) * BB(t), g % GPB, x + 32 * g);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
    if (lane == 0) y[row] = f2bf(acc);
}

// ---- host: ggml's dequantize_row_<type>
static float h2f(const uint8_t* p) { _Float16 f; std::memcpy(&f, p, 2); return (float)f; }
static void put_h(uint8_t* p, float v) { _Float16 f = (_Float16)v; std::memcpy(p, &f, 2); }
static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static float fbf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static void deq(T t, const uint8_t* b, float* y) {
    if (t == Q4K || t == Q5K) {
        const float d = h2f(b), mn = h2f(b + 2);
        const uint8_t* qh = b + 16; const uint8_t* q = b + (t == Q4K ? 16 : 48);
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            int sc, m; scale_min(is, b + 4, sc, m); const float d1 = d * sc, m1 = mn * m;
            scale_min(is + 1, b + 4, sc, m); const float d2 = d * sc, m2 = mn * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((q[l] & 0xF) + (t == Q5K && (qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((q[l] >> 4) + (t == Q5K && (qh[l] & u2) ? 16 : 0)) - m2;
            q += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    } else if (t == Q6K) {
        const float d = h2f(b + 208);
        const uint8_t* ql = b; const uint8_t* qh = b + 128; const int8_t* sc = (const int8_t*)(b + 192);
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    } else if (t == Q80) {
        const float d = h2f(b);
        for (int l = 0; l < 32; ++l) y[l] = d * (int8_t)b[2 + l];
    } else {
        const float d = h2f(b); uint16_t sh; std::memcpy(&sh, b + 2, 2);
        const uint8_t* qs = b + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) { y[j] = dl * hIQ4[qs[j] & 0xF]; y[j + 16] = dl * hIQ4[qs[j] >> 4]; }
            y += 32; qs += 16;
        }
    }
}

template <T t> static void launch(int R, const uint8_t* w, const uint16_t* x, uint16_t* y, int N, int K) {
    const dim3 g((N + R - 1) / R), b(32 * R);
    if (R == 1) hipLaunchKernelGGL((gemv<t, 1>), g, b, 0, 0, w, x, y, N, K);
    else if (R == 2) hipLaunchKernelGGL((gemv<t, 2>), g, b, 0, 0, w, x, y, N, K);
    else if (R == 4) hipLaunchKernelGGL((gemv<t, 4>), g, b, 0, 0, w, x, y, N, K);
    else hipLaunchKernelGGL((gemv<t, 8>), g, b, 0, 0, w, x, y, N, K);
}

template <T t> static void run(const char* name, int N, int K, int iters0) {
    if (K % QB(t)) { std::printf("%s: K must be a multiple of %d\n", name, QB(t)); return; }
    const size_t nb = (size_t)N * (K / QB(t)), wb = nb * BB(t);
    const int copies = (int)std::max<size_t>(2, ((size_t)256 << 20) / wb + 1), iters = std::max(iters0, copies * 2);
    std::vector<uint8_t> hw(wb);
    uint64_t z = 0x9E3779B97F4A7C15ull ^ (uint64_t)t;
    auto rnd = [&] { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return z; };
    for (auto& v : hw) v = (uint8_t)rnd();
    for (size_t b = 0; b < nb; ++b) {     // sane f16 super-scales
        uint8_t* p = &hw[b * BB(t)];
        const float d = 0.0005f + (rnd() % 1000) * 1e-6f;
        if (t == Q6K) put_h(p + 208, d * 0.1f); else put_h(p, t == Q80 ? d * 4 : d);
        if (t == Q4K || t == Q5K) put_h(p + 2, 0.0002f + (rnd() % 1000) * 1e-6f);
    }
    std::vector<uint16_t> hx(K);
    for (auto& v : hx) v = bf((float)((int)(rnd() % 2001) - 1000) / 1000.f);
    std::vector<float> wrow(K), ref(N);
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < K / QB(t); ++b) deq(t, &hw[((size_t)n * (K / QB(t)) + b) * BB(t)], &wrow[(size_t)b * QB(t)]);
        double s = 0; for (int k = 0; k < K; ++k) s += (double)wrow[k] * fbf(hx[k]); ref[n] = (float)s;
    }
    uint8_t* dw; uint16_t *dx, *dy;
    CK(hipMalloc(&dw, wb * copies)); CK(hipMalloc(&dx, K * 2)); CK(hipMalloc(&dy, N * 2));
    for (int c = 0; c < copies; ++c) CK(hipMemcpy(dw + (size_t)c * wb, hw.data(), wb, hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, hx.data(), K * 2, hipMemcpyHostToDevice));
    std::printf("%-6s N=%5d K=%5d  %6.2f MiB (%.3f bits/weight)", name, N, K, wb / 1048576.0, wb * 8.0 / ((double)N * K));
    double bestall = 1e30; int bestR = 0; double err = 0;
    for (int R : { 1, 2, 4, 8 }) {
        launch<t>(R, dw, dx, dy, N, K);
        CK(hipDeviceSynchronize());
        std::vector<uint16_t> hy(N); CK(hipMemcpy(hy.data(), dy, N * 2, hipMemcpyDeviceToHost));
        double refmax = 0, mr = 0;
        for (int n = 0; n < N; ++n) refmax = std::max(refmax, (double)std::fabs(ref[n]));
        for (int n = 0; n < N; ++n) mr = std::max(mr, std::fabs(fbf(hy[n]) - ref[n]) / refmax);
        err = std::max(err, mr);
        double best = 1e30;
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < iters; ++i) launch<t>(R, dw + (size_t)(i % copies) * wb, dx, dy, N, K);
            hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
            CK(hipEventRecord(a, 0));
            for (int i = 0; i < iters; ++i) launch<t>(R, dw + (size_t)(i % copies) * wb, dx, dy, N, K);
            CK(hipEventRecord(b, 0)); CK(hipEventSynchronize(b));
            float ms; CK(hipEventElapsedTime(&ms, a, b)); best = std::min(best, ms * 1000.0 / iters);
            CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
        }
        if (best < bestall) { bestall = best; bestR = R; }
    }
    std::printf("  best %7.2f us %6.1f GB/s (R=%d)  max rel err %.2e\n", bestall, wb / bestall / 1e3, bestR, err);
    CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dy));
}

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("usage: %s TYPE|all N K [iters]\n", argv[0]); return 2; }
    const std::string ty = argv[1];
    const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), it = argc > 4 ? std::atoi(argv[4]) : 200;
    if (ty == "q4_K" || ty == "all") run<Q4K>("q4_K", N, K, it);
    if (ty == "q5_K" || ty == "all") run<Q5K>("q5_K", N, K, it);
    if (ty == "q6_K" || ty == "all") run<Q6K>("q6_K", N, K, it);
    if (ty == "q8_0" || ty == "all") run<Q80>("q8_0", N, K, it);
    if (ty == "iq4_xs" || ty == "all") run<IQ4XS>("iq4_xs", N, K, it);
    return 0;
}
