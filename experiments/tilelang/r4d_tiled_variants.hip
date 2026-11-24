// r4d_tiled_variants.hip - libr4d's gemm_bf16_nt_tiled with the choices TileLang's autotuner made
// carried over one at a time, standalone (nothing in build/ is touched).
//
// The kernel body is libr4d/r4d_gemm_bf16_nt_tiled.hip's non-split form, with three things made
// parameters:
//   WM x WN   waves over M and N (libr4d: 2 x 4 = 256 threads; TileLang's best: 2 x 2 = 128)
//   TM x TN   WMMA tiles a wave (libr4d: 4 x 2; TileLang: 4 x 4), so BM = WM*TM*16, BN = WN*TN*16
//   PRE       1: the next K tile waits in registers (libr4d); 0: global -> LDS directly (TileLang)
//   (offsets) a base and a stride a thread, where libr4d keeps an array (see the kernel)
//   RAST      block order: 0 libr4d's groups of eight row bands, 1 TileLang's panels of ten
//   CST       0: each lane stores its eight results as 2-byte writes down a column (libr4d);
//             1: results go through LDS and leave as 16-byte row chunks (TileLang)
//
// Build:  clang++ -x hip -O3 -std=gnu++17 --offload-arch=gfx1201 -ffp-contract=off \
//           -I../../libr4d -I../../abi -I../../build/rad_include r4d_tiled_variants.hip -o r4d_tiled_variants
// Run:    ./r4d_tiled_variants N K M [iters] [rand]     (bf16_perf's data and rotation; `rand`
//         fills random operands instead)
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define BT_BK 64
#define BT_PITCH (BT_BK + 8)

template <int WM, int WN, int TM, int TN, bool PRE, bool CST, bool RAST>
__global__ void tiled_kernel(const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
                             unsigned short* __restrict__ C, int M, int K, int N) {
  constexpr int NT = 32 * WM * WN;
  constexpr int BM = WM * TM * 16, BN = WN * TN * 16;
  constexpr int CPR = BT_BK / 8;
  constexpr int AL = BM * CPR / NT, WL = BN * CPR / NT;
  static_assert(AL >= 1 && WL >= 1 && BM * CPR % NT == 0 && BN * CPR % NT == 0, "whole chunks");
  static_assert(!CST || BM * BN <= (BM + BN) * BT_PITCH, "the result tile fits the staging LDS");
  __shared__ __attribute__((aligned(16))) unsigned short lds[(BM + BN) * BT_PITCH];
  unsigned short* sA = lds;
  unsigned short* sW = lds + BM * BT_PITCH;

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave / WN, wn = wave % WN;
  int m0, n0;
  if constexpr (RAST) {
    // TileLang's rasterization2DRow<10>: panels of ten block rows, snaking in x.
    constexpr unsigned P = 10;
    const unsigned gx = gridDim.x, gy = gridDim.y, lin = blockIdx.x + blockIdx.y * gx;
    const unsigned block_id = lin / (P * gx), in_panel = lin % (P * gx);
    const unsigned ph = block_id < gy / P ? P : gy % P;
    const unsigned bx = (block_id & 1) ? gx - in_panel / ph - 1 : in_panel / ph;
    const unsigned by = block_id * P + in_panel % ph;
    m0 = (int)by * BM; n0 = (int)bx * BN;
  } else {
    constexpr unsigned kGroupM = 8;
    const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned first = lin / per * kGroupM, r = lin % per;
    const unsigned gm = min(gridDim.y - first, kGroupM);
    m0 = (int)(first + r % gm) * BM; n0 = (int)(r / gm) * BN;
  }

  // Chunk c = tid + NT i is row tid / CPR + (NT / CPR) i: one base and a constant stride, not an
  // array a thread (the arrays put the 4 x 4 block into scratch). Whole tiles only: no clamp.
  constexpr int RS = NT / CPR;
  const int r0 = tid / CPR, e0 = (tid % CPR) * 8;
  const unsigned abase = (unsigned)(m0 + r0) * (unsigned)K + (unsigned)e0;
  const unsigned wbase = (unsigned)(n0 + r0) * (unsigned)K + (unsigned)e0;
  unsigned short* const adst0 = sA + r0 * BT_PITCH + e0;
  unsigned short* const wdst0 = sW + r0 * BT_PITCH + e0;
#define aoff(i) (abase + (unsigned)((i) * RS) * (unsigned)K)
#define woff(i) (wbase + (unsigned)((i) * RS) * (unsigned)K)
#define adst(i) (adst0 + (i) * RS * BT_PITCH)
#define wdst(i) (wdst0 + (i) * RS * BT_PITCH)
  const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * BT_PITCH + 4 * (lane >> 4);
  const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * BT_PITCH + 4 * (lane >> 4);

  v8f acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = (v8f)(0.f);

  r4d_u32x4 ra[PRE ? AL : 1], rw[PRE ? WL : 1];
  if constexpr (PRE) {
#pragma unroll
    for (int i = 0; i < AL; ++i) ra[i] = *(const r4d_u32x4*)(A + aoff(i));
#pragma unroll
    for (int i = 0; i < WL; ++i) rw[i] = *(const r4d_u32x4*)(W + woff(i));
  }
  const int nk = K / BT_BK;
  for (int kt = 0; kt < nk; ++kt) {
    __syncthreads();
    if constexpr (PRE) {
#pragma unroll
      for (int i = 0; i < AL; ++i) *(r4d_u32x4*)adst(i) = ra[i];
#pragma unroll
      for (int i = 0; i < WL; ++i) *(r4d_u32x4*)wdst(i) = rw[i];
    } else {
      const unsigned k0 = (unsigned)kt * BT_BK;
#pragma unroll
      for (int i = 0; i < AL; ++i) *(r4d_u32x4*)adst(i) = *(const r4d_u32x4*)(A + aoff(i) + k0);
#pragma unroll
      for (int i = 0; i < WL; ++i) *(r4d_u32x4*)wdst(i) = *(const r4d_u32x4*)(W + woff(i) + k0);
    }
    __syncthreads();
    if constexpr (PRE) {
      if (kt + 1 < nk) {
        const unsigned k1 = (unsigned)(kt + 1) * BT_BK;
#pragma unroll
        for (int i = 0; i < AL; ++i) ra[i] = *(const r4d_u32x4*)(A + aoff(i) + k1);
#pragma unroll
        for (int i = 0; i < WL; ++i) rw[i] = *(const r4d_u32x4*)(W + woff(i) + k1);
      }
    }
#pragma unroll
    for (int s = 0; s < BT_BK / 16; ++s) {
      v8bf af[TM], bf[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * BT_PITCH + s * 16);
#pragma unroll
      for (int j = 0; j < TN; ++j) bf[j] = fragP(fw + j * 16 * BT_PITCH + s * 16);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
      __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);
      __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);
    }
  }

  if constexpr (CST) {
    // Results through LDS as a BM x BN bf16 tile, then out as 16-byte row chunks.
    __syncthreads();
    __hip_bfloat16* sC = (__hip_bfloat16*)lds;
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int n = (wn * TN + j) * 16 + (lane & 15);
        const int mb = (wm * TM + i) * 16 + 8 * (lane >> 4);
#pragma unroll
        for (int e = 0; e < 8; ++e) sC[(mb + e) * BN + n] = (__hip_bfloat16)(0.f + acc[i][j][e]);
      }
    __syncthreads();
    constexpr int CC = BN / 8;                    // 16-byte chunks a result row
#pragma unroll
    for (int i = 0; i < BM * CC / NT; ++i) {
      const int c = tid + NT * i, rr = c / CC, e = (c % CC) * 8;
      const int m = m0 + rr, n = n0 + e;
      if (m < M && n + 8 <= N)
        *(r4d_u32x4*)(C + (size_t)m * N + n) = *(const r4d_u32x4*)((unsigned short*)lds + rr * BN + e);
    }
  } else {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
        const int mb = m0 + (wm * TM + i) * 16 + 8 * (lane >> 4);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float v = 0.f;
          v += acc[i][j][e];
          const int m = mb + e;
          if (n < N && m < M) ((__hip_bfloat16*)C)[(size_t)m * N + n] = (__hip_bfloat16)v;
        }
      }
  }
}

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP error %d at %s\n", (int)e_, #x); std::exit(1); } } while (0)

static uint16_t to_bf16(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

struct Variant { const char* name; int bm, bn, threads; void (*launch)(const unsigned short*, const unsigned short*, unsigned short*, int, int, int); };

template <int WM, int WN, int TM, int TN, bool PRE, bool CST, bool RAST>
static void launch(const unsigned short* A, const unsigned short* W, unsigned short* C, int M, int K, int N) {
  const int bm = WM * TM * 16, bn = WN * TN * 16;
  hipLaunchKernelGGL((tiled_kernel<WM, WN, TM, TN, PRE, CST, RAST>), dim3((N + bn - 1) / bn, (M + bm - 1) / bm),
                     dim3(32 * WM * WN), 0, 0, A, W, C, M, K, N);
}

int main(int argc, char** argv) {
  if (argc < 4) { std::printf("usage: %s N K M [iters] [rand]\n", argv[0]); return 2; }
  const int N = std::atoi(argv[1]), K = std::atoi(argv[2]), M = std::atoi(argv[3]);
  int iters = argc > 4 ? std::atoi(argv[4]) : 100;
  const bool rnd = argc > 5 && !std::strcmp(argv[5], "rand");
  const size_t wbytes = (size_t)N * K * 2;
  const int copies = (int)std::max<size_t>(2, ((size_t)256 << 20) / wbytes + 1);
  iters = std::max(iters, copies * 2);
  unsigned short *dW, *dA, *dC, *dR;
  CK(hipMalloc(&dW, wbytes * copies)); CK(hipMalloc(&dA, (size_t)M * K * 2));
  CK(hipMalloc(&dC, (size_t)M * N * 2)); CK(hipMalloc(&dR, (size_t)M * N * 2));
  {
    std::vector<uint16_t> w(wbytes / 2), a((size_t)M * K);
    uint64_t z = 0x2545F4914F6CDD1Dull;
    auto r = [&] { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return (float)((int)(z % 2001) - 1000) / 1000.f; };
    for (size_t i = 0; i < w.size(); ++i) w[i] = to_bf16(rnd ? r() : (float)((int)(i % 17) - 8) * 0.125f);
    for (size_t i = 0; i < a.size(); ++i) a[i] = to_bf16(rnd ? r() : (float)((int)(i % 13) - 6) * 0.25f);
    for (int c = 0; c < copies; ++c) CK(hipMemcpy((char*)dW + (size_t)c * wbytes, w.data(), wbytes, hipMemcpyHostToDevice));
    CK(hipMemcpy(dA, a.data(), a.size() * 2, hipMemcpyHostToDevice));
  }
  const Variant vs[] = {
    { "8 waves 4x2, prefetch, column stores (libr4d's choices)", 128, 128, 256, launch<2, 4, 4, 2, true, false, false> },
    { "  + row-chunk stores through LDS",                      128, 128, 256, launch<2, 4, 4, 2, true, true, false> },
    { "  + no register prefetch",                              128, 128, 256, launch<2, 4, 4, 2, false, false, false> },
    { "  + TileLang's block order",                            128, 128, 256, launch<2, 4, 4, 2, true, false, true> },
    { "  + all three",                                         128, 128, 256, launch<2, 4, 4, 2, false, true, true> },
    { "4 waves 4x4 (TileLang's block), prefetch, column stores", 128, 128, 128, launch<2, 2, 4, 4, true, false, false> },
    { "  + row-chunk stores through LDS",                      128, 128, 128, launch<2, 2, 4, 4, true, true, false> },
    { "  + no register prefetch",                              128, 128, 128, launch<2, 2, 4, 4, false, false, false> },
    { "  + no prefetch, row-chunk stores",                     128, 128, 128, launch<2, 2, 4, 4, false, true, false> },
    { "  + all three (TileLang's best, in libr4d's body)",     128, 128, 128, launch<2, 2, 4, 4, false, true, true> },
  };
  std::printf("bf16 GEMM N=%d K=%d M=%d  %d copies, %d iters, %s operands\n", N, K, M, copies, iters,
              rnd ? "random" : "bf16_perf's patterned");
  std::vector<uint16_t> ref((size_t)M * N), got((size_t)M * N);
  const double flop = 2.0 * M * N * K;
  for (size_t v = 0; v < sizeof vs / sizeof vs[0]; ++v) {
    unsigned short* out = v == 0 ? dR : dC;
    vs[v].launch(dA, dW, out, M, K, N);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(v == 0 ? ref.data() : got.data(), out, ref.size() * 2, hipMemcpyDeviceToHost));
    const bool same = v == 0 || !std::memcmp(ref.data(), got.data(), ref.size() * 2);
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      hipEvent_t e0, e1;
      CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
      for (int i = 0; i < iters; ++i) vs[v].launch(dA, dW + (size_t)(i % copies) * (wbytes / 2), dC, M, K, N);
      CK(hipEventRecord(e0, 0));
      for (int i = 0; i < iters; ++i) vs[v].launch(dA, dW + (size_t)(i % copies) * (wbytes / 2), dC, M, K, N);
      CK(hipEventRecord(e1, 0));
      CK(hipEventSynchronize(e1));
      float ms = 0;
      CK(hipEventElapsedTime(&ms, e0, e1));
      best = std::min(best, (double)ms * 1000.0 / iters);
      CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
    }
    std::printf("  %-58s %7.1f us %7.1f TFLOP/s  %s\n", vs[v].name, best, flop / best / 1e6,
                same ? "bits match" : "BITS DIFFER");
  }
  return 0;
}
