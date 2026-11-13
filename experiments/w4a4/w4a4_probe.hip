// w4a4_probe.hip - throughput and layout probe for a 4-bit x 4-bit GEMM on gfx1201
// (v_wmma_i32_16x16x32_iu4). Experiment only: not part of libr4d, no production path.
//
//   C[M,N] (i32) = A[M,K] (int4) @ W[N,K]^T (int4)
//
// Both operands are stored in fragment order, so the inner loop is loads and matrix
// instructions only. A fragment is 16 rows x 32 k = 256 bytes; lane l holds row l % 16 and the
// sixteen nibbles k = 16 * (l / 16) .. +15, low nibble first.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

#define WMMA4(a, b, c) __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, true, b, c, false)

// One instruction on caller-supplied fragments, raw accumulator out: the layout check.
__global__ void k_single(const v2i* a, const v2i* b, v8i* c) {
  const int l = threadIdx.x;
  c[l] = WMMA4(a[l], b[l], (v8i)(0));
}

// TM x TN output fragments per wave, operands straight from global.
// 16-bit store of the scaled sum, the width of the production bf16 output.
template <int TM, int TN>
__global__ void k_gemm16(const v2i* __restrict__ at, const v2i* __restrict__ wt,
                         unsigned short* __restrict__ c, int ks, int nfrag_n, float scale) {
  const int l = threadIdx.x;
  const long mb = (long)blockIdx.y * TM, nb = (long)blockIdx.x * TN;
  v8i acc[TM][TN];
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) acc[i][j] = (v8i)(0);
  const v2i* ap[TM];
  const v2i* wp[TN];
  for (int i = 0; i < TM; ++i) ap[i] = at + (mb + i) * (long)ks * 32 + l;
  for (int j = 0; j < TN; ++j) wp[j] = wt + (nb + j) * (long)ks * 32 + l;
  for (int s = 0; s < ks; ++s) {
    v2i af[TM], wf[TN];
    for (int i = 0; i < TM; ++i) af[i] = ap[i][(long)s * 32];
    for (int j = 0; j < TN; ++j) wf[j] = wp[j][(long)s * 32];
    for (int i = 0; i < TM; ++i)
      for (int j = 0; j < TN; ++j) acc[i][j] = WMMA4(af[i], wf[j], acc[i][j]);
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) {
      const long col = (nb + j) * 16 + (l & 15);
      const long row = (mb + i) * 16 + 8 * (l >> 4);
      for (int e = 0; e < 8; ++e) {
        const float f = (float)acc[i][j][e] * scale;
        c[(row + e) * ((long)nfrag_n * 16) + col] = (unsigned short)(__builtin_bit_cast(unsigned, f) >> 16);
      }
    }
}

// Registers only: the same instruction count with the operand loads hoisted out of the loop.
// The matrix-instruction rate this launch shape reaches with no memory traffic.
template <int TM, int TN>
__global__ void k_peak(const v2i* __restrict__ at, const v2i* __restrict__ wt, int* __restrict__ c,
                       int ks, int nfrag_n) {
  const int l = threadIdx.x;
  const long mb = (long)blockIdx.y * TM, nb = (long)blockIdx.x * TN;
  v8i acc[TM][TN];
  v2i af[TM], wf[TN];
  for (int i = 0; i < TM; ++i) af[i] = at[(mb + i) * (long)ks * 32 + l];
  for (int j = 0; j < TN; ++j) wf[j] = wt[(nb + j) * (long)ks * 32 + l];
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) acc[i][j] = (v8i)(0);
  for (int s = 0; s < ks; ++s) {
    for (int i = 0; i < TM; ++i)
      for (int j = 0; j < TN; ++j) acc[i][j] = WMMA4(af[i], wf[j], acc[i][j]);
    __asm__ volatile("" ::: "memory");
  }
  int sum = 0;
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j)
      for (int e = 0; e < 8; ++e) sum += acc[i][j][e];
  c[(mb * 16 + (l >> 4)) * ((long)nfrag_n * 16) + nb * 16 + (l & 15)] = sum;
}

template <int TM, int TN>
__global__ void k_gemm(const v2i* __restrict__ at, const v2i* __restrict__ wt, int* __restrict__ c,
                       int ks, int nfrag_n) {
  const int l = threadIdx.x;
  const long mb = (long)blockIdx.y * TM, nb = (long)blockIdx.x * TN;
  v8i acc[TM][TN];
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) acc[i][j] = (v8i)(0);
  const v2i* ap[TM];
  const v2i* wp[TN];
  for (int i = 0; i < TM; ++i) ap[i] = at + (mb + i) * (long)ks * 32 + l;
  for (int j = 0; j < TN; ++j) wp[j] = wt + (nb + j) * (long)ks * 32 + l;
  for (int s = 0; s < ks; ++s) {
    v2i af[TM], wf[TN];
    for (int i = 0; i < TM; ++i) af[i] = ap[i][(long)s * 32];
    for (int j = 0; j < TN; ++j) wf[j] = wp[j][(long)s * 32];
    for (int i = 0; i < TM; ++i)
      for (int j = 0; j < TN; ++j) acc[i][j] = WMMA4(af[i], wf[j], acc[i][j]);
  }
  // Accumulator: lane l holds column l % 16, rows 8 * (l / 16) .. +7.
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) {
      const long col = (nb + j) * 16 + (l & 15);
      const long row = (mb + i) * 16 + 8 * (l >> 4);
      for (int e = 0; e < 8; ++e) c[(row + e) * ((long)nfrag_n * 16) + col] = acc[i][j][e];
    }
}

// Shared-weight form: a block of WM waves (rows) shares one TN-wide weight slab through LDS.
template <int WM, int TM, int TN, int SL>
__global__ void k_gemm_lds(const v2i* __restrict__ at, const v2i* __restrict__ wt,
                           int* __restrict__ c, int ks, int nfrag_n) {
  __shared__ v2i sw[SL * TN * 32];
  const int tid = threadIdx.x, l = tid & 31, w = tid >> 5;
  const long mb = ((long)blockIdx.y * WM + w) * TM, nb = (long)blockIdx.x * TN;
  v8i acc[TM][TN];
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) acc[i][j] = (v8i)(0);
  for (int s0 = 0; s0 < ks; s0 += SL) {
    // SL * TN fragments of 32 v2i, loaded by the block's WM * 32 threads.
    for (int x = tid; x < SL * TN * 32; x += WM * 32) {
      const int j = x / (SL * 32), r = x % (SL * 32);
      sw[x] = wt[(nb + j) * (long)ks * 32 + (long)s0 * 32 + r];
    }
    __syncthreads();
    for (int s = 0; s < SL; ++s) {
      v2i af[TM], wf[TN];
      for (int i = 0; i < TM; ++i) af[i] = at[(mb + i) * (long)ks * 32 + (long)(s0 + s) * 32 + l];
      for (int j = 0; j < TN; ++j) wf[j] = sw[(j * SL + s) * 32 + l];
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] = WMMA4(af[i], wf[j], acc[i][j]);
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) {
      const long col = (nb + j) * 16 + (l & 15);
      const long row = (mb + i) * 16 + 8 * (l >> 4);
      for (int e = 0; e < 8; ++e) c[(row + e) * ((long)nfrag_n * 16) + col] = acc[i][j][e];
    }
}

static int nib(const std::vector<int8_t>& v, long i) { return v[(size_t)i]; }

// Row-major int4 matrix [R, K] -> fragment order.
static std::vector<uint8_t> to_frag(const std::vector<int8_t>& m, long R, long K) {
  std::vector<uint8_t> o((size_t)(R / 16) * (K / 32) * 256, 0);
  for (long r = 0; r < R; ++r)
    for (long k = 0; k < K; ++k) {
      const long f = (r / 16) * (K / 32) + k / 32, kk = k % 32;
      const long lane = (r % 16) + 16 * (kk / 16), n = kk % 16;
      const size_t byte = (size_t)f * 256 + (size_t)lane * 8 + (size_t)(n / 2);
      o[byte] |= (uint8_t)((nib(m, r * K + k) & 15) << (4 * (n & 1)));
    }
  return o;
}

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("hip error %d at %s:%d\n", (int)e_, __FILE__, __LINE__); std::exit(1); } } while (0)

template <class F> static double time_ms(F&& launch, int iters) {
  launch(); CK(hipDeviceSynchronize());
  double best = 1e30;
  for (int rep = 0; rep < 5; ++rep) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) launch();
    CK(hipDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    if (ms < best) best = ms;
  }
  return best;
}

int main(int argc, char** argv) {
  const long N = argc > 1 ? std::atol(argv[1]) : 24576, K = argc > 2 ? std::atol(argv[2]) : 4096,
             M = argc > 3 ? std::atol(argv[3]) : 4096;
  const int iters = argc > 4 ? std::atoi(argv[4]) : 5;
  if (N % 256 || M % 256 || K % 128) { std::printf("need N,M %% 256 and K %% 128\n"); return 1; }
  std::vector<int8_t> a((size_t)M * K), w((size_t)N * K);
  uint32_t s = 12345;
  auto rnd = [&]() { s = s * 1664525u + 1013904223u; return (int8_t)((int)((s >> 20) & 15) - 8); };
  for (auto& x : a) x = rnd();
  for (auto& x : w) x = rnd();
  const auto af = to_frag(a, M, K), wf = to_frag(w, N, K);
  void *da, *dw, *dc;
  CK(hipMalloc(&da, af.size())); CK(hipMalloc(&dw, wf.size())); CK(hipMalloc(&dc, (size_t)M * N * 4));
  CK(hipMemcpy(da, af.data(), af.size(), hipMemcpyHostToDevice));
  CK(hipMemcpy(dw, wf.data(), wf.size(), hipMemcpyHostToDevice));
  const int ks = (int)(K / 32), nfn = (int)(N / 16);
  std::vector<int> hc((size_t)M * N);
  auto check = [&](const char* name) {
    CK(hipMemcpy(hc.data(), dc, hc.size() * 4, hipMemcpyDeviceToHost));
    long bad = 0, seen = 0;
    uint32_t q = 777;
    for (int t = 0; t < 4000; ++t) {
      q = q * 1664525u + 1013904223u; const long r = (q >> 8) % M;
      q = q * 1664525u + 1013904223u; const long n = (q >> 8) % N;
      long ref = 0;
      for (long k = 0; k < K; ++k) ref += (long)a[(size_t)(r * K + k)] * w[(size_t)(n * K + k)];
      ++seen; if (ref != hc[(size_t)(r * N + n)]) ++bad;
    }
    std::printf("  %-22s check: %ld / %ld sampled outputs differ from the host\n", name, bad, seen);
  };
  const double flop = 2.0 * (double)M * (double)N * (double)K;
  auto report = [&](const char* name, double ms) {
    std::printf("  %-22s %9.1f us   %6.0f TOP/s\n", name, ms * 1e3, flop / (ms * 1e-3) / 1e12);
  };
  std::printf("int4 x int4 GEMM, M=%ld N=%ld K=%ld\n", M, N, K);
  {
    auto L = [&]() { hipLaunchKernelGGL((k_gemm<4, 4>), dim3((unsigned)(N / 64), (unsigned)(M / 64)), dim3(32), 0, 0,
                                        (const v2i*)da, (const v2i*)dw, (int*)dc, ks, nfn); };
    std::memset(hc.data(), 0, hc.size() * 4);
    report("global 4x4", time_ms(L, iters)); check("global 4x4");
  }
  {
    auto L = [&]() { hipLaunchKernelGGL((k_gemm_lds<4, 4, 4, 4>), dim3((unsigned)(N / 64), (unsigned)(M / 256)), dim3(128), 0, 0,
                                        (const v2i*)da, (const v2i*)dw, (int*)dc, ks, nfn); };
    report("lds 4w 4x4 slab4", time_ms(L, iters)); check("lds 4w 4x4 slab4");
  }
  {
    auto L = [&]() { hipLaunchKernelGGL((k_gemm_lds<8, 4, 4, 4>), dim3((unsigned)(N / 64), (unsigned)(M / 512)), dim3(256), 0, 0,
                                        (const v2i*)da, (const v2i*)dw, (int*)dc, ks, nfn); };
    if (M % 512 == 0) { report("lds 8w 4x4 slab4", time_ms(L, iters)); check("lds 8w 4x4 slab4"); }
  }
  #define V16(TM_, TN_) { auto L = [&]() { hipLaunchKernelGGL((k_gemm16<TM_, TN_>), dim3((unsigned)(N / (16 * TN_)), (unsigned)(M / (16 * TM_))), dim3(32), 0, 0, \
        (const v2i*)da, (const v2i*)dw, (unsigned short*)dc, ks, nfn, 0.01f); }; \
      if (N % (16 * TN_) == 0 && M % (16 * TM_) == 0) report("global " #TM_ "x" #TN_ " 16-bit out", time_ms(L, iters)); }
  { auto L = [&]() { hipLaunchKernelGGL((k_peak<4, 4>), dim3((unsigned)(N / 64), (unsigned)(M / 64)), dim3(32), 0, 0,
        (const v2i*)da, (const v2i*)dw, (int*)dc, ks, nfn); };
    report("registers only 4x4", time_ms(L, iters)); }
  V16(4, 4) V16(2, 8) V16(8, 2) V16(4, 6) V16(6, 4) V16(4, 8) V16(8, 4) V16(2, 4) V16(4, 2)
  return 0;
}
