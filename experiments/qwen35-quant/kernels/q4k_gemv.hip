// q4k_gemv.hip -- prototype: y[N] = dequant(W_q4k)[N,K] . x[K] on gfx1201, the GGUF Q4_K block
// layout read as stored (llama.cpp's block_q4_K: f16 d, f16 dmin, scales[12], qs[128] per 256 of K,
// rows of K/256 blocks), bf16 x, f32 math, bf16 y. The single-stream decode GEMV, timed against the
// DRAM roofline and checked against a host dequantisation (ggml's dequantize_row_q4_K).
//
// One wave a row; lane l takes block (it*4 + l/8), 16-byte slice c = l%8 of its qs: bytes
// [32j + 16h, +16) with j = c/2, h = c%2 hold elements 16h..16h+15 of sub-block 2j (low nibbles) and
// of sub-block 2j+1 (high nibbles). The lane decodes those two sub-blocks' 6-bit scale and min
// (ggml's get_scale_min_k4) and adds d*sc*sum(q*x) - dmin*m*sum(x) for each.
//
// Build: clang++ -x hip -O3 -std=c++17 --offload-arch=gfx1201 -ffp-contract=off q4k_gemv.hip -o q4k_gemv
// Run:   ./q4k_gemv N K [iters]
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %d at %s:%d\n", (int)e_, __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int QK_K = 256, BLK = 144;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
// ggml's get_scale_min_k4
__device__ __forceinline__ void scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <int ROWS_PER_BLOCK>
__global__ __launch_bounds__(32 * ROWS_PER_BLOCK) void q4k_gemv(const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * ROWS_PER_BLOCK + (threadIdx.x >> 5);
    if (row >= N) return;
    const int nb = K / QK_K;
    const uint8_t* wr = W + (size_t)row * nb * BLK;
    const int c = lane & 7, j = c >> 1, h = c & 1;
    float acc = 0.f;
    for (int b = lane >> 3; b < nb; b += 4) {
        const uint8_t* blk = wr + (size_t)b * BLK;
        const float d = __half2float(*(const __half*)blk), dmin = __half2float(*(const __half*)(blk + 2));
        int s0, m0, s1, m1;
        scale_min(2 * j, blk + 4, s0, m0);
        scale_min(2 * j + 1, blk + 4, s1, m1);
        const uint4 q = *(const uint4*)(blk + 16 + 32 * j + 16 * h);
        const uint16_t* xa = x + b * QK_K + 64 * j + 16 * h;       // sub-block 2j, elements 16h..
        const uint16_t* xb = xa + 32;                               // sub-block 2j+1
        const uint4 xa0 = *(const uint4*)xa, xa1 = *(const uint4*)(xa + 8);
        const uint4 xb0 = *(const uint4*)xb, xb1 = *(const uint4*)(xb + 8);
        const uint32_t qw[4] = { q.x, q.y, q.z, q.w };
        const uint32_t av[8] = { xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w };
        const uint32_t bv[8] = { xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w };
        float qa = 0.f, sa = 0.f, qb = 0.f, sb = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const uint32_t byte = (qw[e >> 2] >> (8 * (e & 3))) & 0xFF;
            const float xa_e = bf2f((uint16_t)(av[e >> 1] >> (16 * (e & 1))));
            const float xb_e = bf2f((uint16_t)(bv[e >> 1] >> (16 * (e & 1))));
            qa += (float)(byte & 0xF) * xa_e; sa += xa_e;
            qb += (float)(byte >> 4) * xb_e;  sb += xb_e;
        }
        acc += d * (float)s0 * qa - dmin * (float)m0 * sa + d * (float)s1 * qb - dmin * (float)m1 * sb;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
    if (lane == 0) y[row] = f2bf(acc);
}

// ---- host
static float h2f(uint16_t h) { _Float16 f; std::memcpy(&f, &h, 2); return (float)f; }
static uint16_t f2h(float v) { _Float16 f = (_Float16)v; uint16_t h; std::memcpy(&h, &f, 2); return h; }
static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static float fbf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static void hscale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// ggml dequantize_row_q4_K
static void deq(const uint8_t* blk, float* y) {
    const float d = h2f(*(const uint16_t*)blk), mn = h2f(*(const uint16_t*)(blk + 2));
    const uint8_t* q = blk + 16;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
        int sc, m;
        hscale_min(is, blk + 4, sc, m); const float d1 = d * sc, m1 = mn * m;
        hscale_min(is + 1, blk + 4, sc, m); const float d2 = d * sc, m2 = mn * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32; is += 2;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: %s N K [iters]\n", argv[0]); return 2; }
    const int N = std::atoi(argv[1]), K = std::atoi(argv[2]);
    const int iters0 = argc > 3 ? std::atoi(argv[3]) : 200;
    if (K % QK_K) { std::printf("K must be a multiple of 256\n"); return 2; }
    const size_t wb = (size_t)N * (K / QK_K) * BLK;
    const int copies = (int)std::max<size_t>(2, ((size_t)256 << 20) / wb + 1);
    const int iters = std::max(iters0, copies * 2);
    std::vector<uint8_t> hw(wb);
    uint64_t z = 0x9E3779B97F4A7C15ull;
    auto rnd = [&] { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return z; };
    for (size_t i = 0; i < wb; ++i) hw[i] = (uint8_t)rnd();
    for (size_t b = 0; b < wb / BLK; ++b) {     // sane super-scales: d, dmin ~ 1e-3
        *(uint16_t*)&hw[b * BLK] = f2h(0.0005f + (rnd() % 1000) * 1e-6f);
        *(uint16_t*)&hw[b * BLK + 2] = f2h(0.0002f + (rnd() % 1000) * 1e-6f);
    }
    std::vector<uint16_t> hx(K);
    for (int k = 0; k < K; ++k) hx[k] = bf((float)((int)(rnd() % 2001) - 1000) / 1000.f);
    // reference
    std::vector<float> wrow(K), ref(N);
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < K / QK_K; ++b) deq(&hw[((size_t)n * (K / QK_K) + b) * BLK], &wrow[(size_t)b * QK_K]);
        double s = 0; for (int k = 0; k < K; ++k) s += (double)wrow[k] * fbf(hx[k]);
        ref[n] = (float)s;
    }
    uint8_t* dw; uint16_t *dx, *dy;
    CK(hipMalloc(&dw, wb * copies)); CK(hipMalloc(&dx, K * 2)); CK(hipMalloc(&dy, N * 2));
    for (int c = 0; c < copies; ++c) CK(hipMemcpy(dw + (size_t)c * wb, hw.data(), wb, hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, hx.data(), K * 2, hipMemcpyHostToDevice));
    auto launch = [&](int rpb, const uint8_t* w) {
        const dim3 g((N + rpb - 1) / rpb), bl(32 * rpb);
        if (rpb == 1) hipLaunchKernelGGL(q4k_gemv<1>, g, bl, 0, 0, w, dx, dy, N, K);
        else if (rpb == 2) hipLaunchKernelGGL(q4k_gemv<2>, g, bl, 0, 0, w, dx, dy, N, K);
        else if (rpb == 4) hipLaunchKernelGGL(q4k_gemv<4>, g, bl, 0, 0, w, dx, dy, N, K);
        else hipLaunchKernelGGL(q4k_gemv<8>, g, bl, 0, 0, w, dx, dy, N, K);
    };
    std::printf("Q4_K GEMV N=%d K=%d  %.2f MiB weight (%.3f bits/weight), %d copies, %d iters\n", N, K,
                wb / 1048576.0, wb * 8.0 / ((double)N * K), copies, iters);
    for (int rpb : { 1, 2, 4, 8 }) {
        launch(rpb, dw);
        CK(hipDeviceSynchronize());
        std::vector<uint16_t> hy(N);
        CK(hipMemcpy(hy.data(), dy, N * 2, hipMemcpyDeviceToHost));
        double maxrel = 0, refmax = 0;
        for (int n = 0; n < N; ++n) refmax = std::max(refmax, (double)std::fabs(ref[n]));
        for (int n = 0; n < N; ++n) maxrel = std::max(maxrel, std::fabs(fbf(hy[n]) - ref[n]) / refmax);
        double best = 1e30;
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < iters; ++i) launch(rpb, dw + (size_t)(i % copies) * wb);
            hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
            CK(hipEventRecord(a, 0));
            for (int i = 0; i < iters; ++i) launch(rpb, dw + (size_t)(i % copies) * wb);
            CK(hipEventRecord(b, 0)); CK(hipEventSynchronize(b));
            float ms; CK(hipEventElapsedTime(&ms, a, b));
            best = std::min(best, ms * 1000.0 / iters);
        }
        std::printf("  rows/block %d: %8.2f us  %7.1f GB/s  max rel err %.2e\n", rpb, best, wb / best / 1e3, maxrel);
    }
    return 0;
}
