// Standalone microbenchmark & exactness harness for decomposing INT8 WMMA into
// 16x16x32 INT4 WMMA on gfx1201 (Radeon AI PRO R9700) for Swift IQ4R-L-V4's
// dominant 5-bit trellis kernel: iqr_m16_kernel<FormT<6, 5, 0, 16, 0, 3>, 4, false, 1>.
//
// Build:
//   /opt/rocm/core-10.0/lib/llvm/bin/clang++ -x hip -O3 -DNDEBUG -std=gnu++20 \
//     --offload-arch=gfx1201 -I/opt/radiance/libr4d \
//     /opt/radiance/experiments/swift-iq4r/bench_iqr_int4.hip \
//     -o /tmp/bench_iqr_int4

#include "r4d_common.h"
#include "r4d_fp8_wmma.h"
#include "r4d_iqr.h"
#include "r4d_iqr_dec.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace r4d_fp8;
using namespace r4d_iqr;
using namespace r4d_iqr_dev;

#define HIP_CHECK(expr)                                                                 \
    do {                                                                                \
        hipError_t _e = (expr);                                                         \
        if (_e != hipSuccess) {                                                         \
            fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e,                    \
                    hipGetErrorString(_e), __FILE__, __LINE__);                         \
            exit(1);                                                                    \
        }                                                                               \
    } while (0)

constexpr uint32_t kWave = 32, kBlock = 128;
constexpr int kRbBias = 0x4B400000;
constexpr float kRbBiasF = 12582912.0f;
constexpr uint32_t kRbFlush = 8;

using F5 = FormT<kTrellisMad, 5, 0, 16, 0, kRowF32>;

// ---- INT4 16x16x32 WMMA helpers (gfx1201) --------------------------------------------------

template <bool A_SIGNED, bool B_SIGNED>
__device__ __forceinline__ i8v mma_iu4x32(i2v a, i2v b, i8v c) {
    return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(A_SIGNED, a, B_SIGNED, b, c, false);
}

// Split two dwords of 4 signed INT8 bytes each (8 bytes total: d0=[b3,b2,b1,b0], d1=[b7,b6,b5,b4])
// into one dword of 8 unsigned low nibbles [0..15] and one dword of 8 signed high nibbles [-8..7].
// Nibble slot ordering is identical for both outputs:
//   nib 0=b0, nib 1=b4, nib 2=b1, nib 3=b5, nib 4=b2, nib 5=b6, nib 6=b3, nib 7=b7.
// Applying this identically to A (weights) and B (activations) aligns all 16 nibble slots of a
// lane's 32-K WMMA fragment.
__device__ __forceinline__ void split_nibbles(uint32_t d0, uint32_t d1,
                                              uint32_t& lo_dw, uint32_t& hi_dw) {
    const uint32_t l0 = d0 & 0x0F0F0F0Fu;
    const uint32_t l1 = d1 & 0x0F0F0F0Fu;
    lo_dw = l0 | (l1 << 4);
    hi_dw = ((d0 >> 4) & 0x0F0F0F0Fu) | (d1 & 0xF0F0F0F0u);
}

// Split a pair of consecutive 16-K INT8 fragments (4 dwords = 16 signed INT8 bytes)
// into one 32-K INT4 low-nibble fragment and one 32-K INT4 high-nibble fragment.
__device__ __forceinline__ void split_frag_pair(i2v f0, i2v f1, i2v& lo, i2v& hi) {
    uint32_t lo0, hi0, lo1, hi1;
    split_nibbles((uint32_t)f0[0], (uint32_t)f0[1], lo0, hi0);
    split_nibbles((uint32_t)f1[0], (uint32_t)f1[1], lo1, hi1);
    lo[0] = (int)lo0;
    lo[1] = (int)lo1;
    hi[0] = (int)hi0;
    hi[1] = (int)hi1;
}

// ---- Part 1: Exhaustive 16x16x128 INT8 vs 4-term INT4 exactness test kernel -----------------

__global__ void test_exact_16x16x128_kernel(const int8_t* A, const int8_t* B,
                                            int32_t* out_i8, int32_t* out_i4) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = frag_c(lane);
    const uint32_t k0 = frag_k0(lane);

    i2v af[8], bf[8];
#pragma unroll
    for (uint32_t ks = 0; ks < 8; ++ks) {
        const uint2 av = *(const uint2*)(A + (size_t)row * 128u + ks * 16u + k0);
        const uint2 bv = *(const uint2*)(B + (size_t)row * 128u + ks * 16u + k0);
        af[ks][0] = (int)av.x; af[ks][1] = (int)av.y;
        bf[ks][0] = (int)bv.x; bf[ks][1] = (int)bv.y;
    }

    // Reference: 8x v_wmma_i32_16x16x16_iu8
    f8v raw8 = acc_zero();
#pragma unroll
    for (uint32_t ks = 0; ks < 8; ++ks) raw8 = mma_i8(af[ks], bf[ks], raw8);

    // Exact 4-term decomposition: 4x4 v_wmma_i32_16x16x32_iu4
    i8v acc_ll = (i8v)(0);
    i8v acc_hl = (i8v)(0);
    i8v acc_hh = (i8v)(0);
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
        i2v alo, ahi, blo, bhi;
        split_frag_pair(af[2 * s], af[2 * s + 1], alo, ahi);
        split_frag_pair(bf[2 * s], bf[2 * s + 1], blo, bhi);
        acc_ll = mma_iu4x32<false, false>(alo, blo, acc_ll);
        acc_hl = mma_iu4x32<true,  false>(ahi, blo, acc_hl);
        acc_hl = mma_iu4x32<false, true >(alo, bhi, acc_hl);
        acc_hh = mma_iu4x32<true,  true >(ahi, bhi, acc_hh);
    }

    const i8v raw8_i = __builtin_bit_cast(i8v, raw8);
    const uint32_t col = frag_c(lane);
    const uint32_t r0 = acc_row(lane, 0);
#pragma unroll
    for (uint32_t t = 0; t < 8; ++t) {
        const int32_t v8 = raw8_i[t];
        const int32_t v4 = acc_ll[t] + (acc_hl[t] << 4) + (acc_hh[t] << 8);
        out_i8[(r0 + t) * 16u + col] = v8;
        out_i4[(r0 + t) * 16u + col] = v4;
    }
}

// ---- Pre-split kernel for activations X [M, K] -> X_lo [M, K/2], X_hi [M, K/2] --------------
// Matches iqr_m16_kernel's exact fragment read pattern so each lane reads 4 uint2s of X_lo
// and 4 uint2s of X_hi per 128-K block (same 64 B total as reading 8 uint2s of X).
// Layout: for each token m and each 128-K block kb, 4 steps s=0..3, 2 halves h=0..1:
//   X_lo[m, kb, s, h] = uint2(lo0, lo1) where (d0,d1) is bytes [kb*128 + 32*s + 8*h .. +7]
//                                       and   (d2,d3) is bytes [kb*128 + 32*s + 16 + 8*h .. +7].
__global__ void presplit_x_kernel(const int8_t* __restrict__ X,
                                  uint2* __restrict__ X_lo,
                                  uint2* __restrict__ X_hi,
                                  uint32_t M, uint32_t nkb, uint32_t x_ld) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = M * nkb * 8u; // 4 steps * 2 halves
    if (idx >= total) return;
    const uint32_t h = idx & 1u;
    const uint32_t s = (idx >> 1) & 3u;
    const uint32_t kb = (idx >> 3) % nkb;
    const uint32_t m = (idx >> 3) / nkb;

    const int8_t* base = X + (size_t)m * x_ld + kb * kBlock + s * 32u + h * 8u;
    const uint2 v0 = *(const uint2*)(base);
    const uint2 v1 = *(const uint2*)(base + 16u);
    uint32_t lo0, hi0, lo1, hi1;
    split_nibbles(v0.x, v0.y, lo0, hi0);
    split_nibbles(v1.x, v1.y, lo1, hi1);

    const size_t out_i = ((size_t)m * nkb + kb) * 8u + s * 2u + h;
    X_lo[out_i] = make_uint2(lo0, lo1);
    X_hi[out_i] = make_uint2(hi0, hi1);
}

// ---- Part 2: Production baseline iqr_m16_kernel & INT4 decomposition variants ---------------
// Modes:
//   0 = Baseline INT8 (exact production iqr_m16_kernel<F5, 4, false, 1>)
//   1 = Exact 4-term INT4 (in-kernel split of both W and X)
//   2 = Exact 4-term INT4 (pre-split X_lo/X_hi, in-kernel split of W)
//   3 = 3-term INT4 (pre-split X; drops ll -> 12 WMMAs/128-K)
//   4 = 2-term INT4 (pre-split X; 1 operand fits INT4 -> 8 WMMAs/128-K)
//   5 = 1-term INT4 (pre-split X; both operands fit INT4 -> 4 WMMAs/128-K)
//   6 = Ablation: full fetch + trellis decode + LDS transpose, NO WMMA
//   7 = Ablation: raw fetch only (weights + X), NO decode / LDS / WMMA

template <int MODE, uint32_t KW = 4>
__global__ __launch_bounds__(KW * kWave) R4D_WAVES(6)
void bench_iqr_m16_kernel(Ctx c0,
                          const int8_t* __restrict__ X,
                          const uint2* __restrict__ X_lo,
                          const uint2* __restrict__ X_hi,
                          const float* __restrict__ XS,
                          uint16_t* __restrict__ Y,
                          uint32_t N, uint32_t M, uint32_t x_ld, uint32_t xs_ld) {
    using F = F5;
    using D = Dec<F>;
    constexpr uint32_t NW = KW;
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[NW * kTrBytes];
    auto red = [&](uint32_t w) { return (float*)(s_tr + w * kTrBytes); };

    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    Ctx c = c0;
    c.tab = s_tab;
    uint8_t* const tr = s_tr + wave * kTrBytes;
    D::stage(s_tab, c, tid, NW * kWave);
    __syncthreads();

    const uint32_t rt = blockIdx.x, row0 = rt * 16u;
    const uint32_t tok = min(frag_c(lane), M - 1u);
    const uint32_t half = lane >> 4;
    const int8_t* xrow = X + (size_t)tok * x_ld + frag_k0(lane);

    f8v out = acc_zero();
    float corr = 0.0f;
    uint32_t nflush = 0;

    auto bload8 = [&](uint32_t kb, i2v (&b)[8], bool live) {
#pragma unroll
        for (uint32_t ks = 0; ks < 8; ++ks) {
            const uint2 v = live ? *(const uint2*)(xrow + kb * kBlock + ks * kK)
                                 : make_uint2(0u, 0u);
            b[ks][0] = (int)v.x;
            b[ks][1] = (int)v.y;
        }
    };
    auto bload4 = [&](uint32_t kb, i2v (&blo)[4], i2v (&bhi)[4], bool live) {
        const size_t base = ((size_t)tok * c.nkb + kb) * 8u + half;
#pragma unroll
        for (uint32_t s = 0; s < 4; ++s) {
            const uint2 vl = live ? X_lo[base + s * 2u] : make_uint2(0u, 0u);
            const uint2 vh = live ? X_hi[base + s * 2u] : make_uint2(0u, 0u);
            blo[s][0] = (int)vl.x; blo[s][1] = (int)vl.y;
            bhi[s][0] = (int)vh.x; bhi[s][1] = (int)vh.y;
        }
    };

    typename D::Raw cur = D::fetch(c, rt, wave, lane, wave < c.nkb), nxt;
    i2v bc[8], bn[8];
    i2v bc_lo[4], bc_hi[4], bn_lo[4], bn_hi[4];
    if constexpr (MODE == 0 || MODE == 1 || MODE == 6 || MODE == 7) {
        bload8(wave, bc, wave < c.nkb);
    } else {
        bload4(wave, bc_lo, bc_hi, wave < c.nkb);
    }

    uint32_t sink = 0;
    for (uint32_t kb = wave; kb < c.nkb; kb += KW) {
        if (kb + KW < c.nkb) {
            nxt = D::fetch(c, rt, kb + KW, lane, true);
            if constexpr (MODE == 0 || MODE == 1 || MODE == 6 || MODE == 7) {
                bload8(kb + KW, bn, true);
            } else {
                bload4(kb + KW, bn_lo, bn_hi, true);
            }
        }

        if constexpr (MODE == 7) {
            // Raw fetch-only ablation: keep cur and bc live without decode/LDS/WMMA.
            uint32_t acc_s = 0;
#pragma unroll
            for (uint32_t i = 0; i < D::ND; ++i) acc_s ^= cur.d[i];
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) acc_s ^= cur.p[e];
#pragma unroll
            for (uint32_t ks = 0; ks < 8; ++ks) acc_s ^= (uint32_t)bc[ks][0] ^ (uint32_t)bc[ks][1];
            sink += acc_s;
        } else {
            uint32_t w[16];
            D::rows(cur, c, 1.0f, w);
            Stage8 a8[2];
            frag(w, tr, lane, a8);

            const float sbw = fold_f32<F>(c, row0, kb);
            const float as = XS[(size_t)tok * xs_ld + kb];
            const float sb = sbw * as;

            if constexpr (MODE == 6) {
                // No-WMMA ablation: consume a8 and bc lightly so compiler keeps decode+frag live.
                uint32_t acc_s = a8[0].v.x ^ a8[0].v.y ^ a8[0].v.z ^ a8[0].v.w
                               ^ a8[0].w.x ^ a8[0].w.y ^ a8[0].w.z ^ a8[0].w.w
                               ^ a8[1].v.x ^ a8[1].v.y ^ a8[1].v.z ^ a8[1].v.w
                               ^ a8[1].w.x ^ a8[1].w.y ^ a8[1].w.z ^ a8[1].w.w;
#pragma unroll
                for (uint32_t ks = 0; ks < 8; ++ks) acc_s ^= (uint32_t)bc[ks][0] ^ (uint32_t)bc[ks][1];
                sink += acc_s;
            } else if constexpr (MODE == 0) {
                // Baseline INT8 WMMA (exact production inner loop)
                f8v raw = __builtin_bit_cast(f8v, (i8v)(kRbBias));
#pragma unroll
                for (uint32_t ks = 0; ks < 8; ++ks)
                    raw = mma_i8(frag_of(a8[ks / 4u], ks % 4u), bc[ks], raw);
                corr += sb;
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) out[t] = __builtin_fmaf(raw[t], sb, out[t]);
            } else if constexpr (MODE == 1) {
                // Exact 4-term INT4 (in-kernel split of both W and X)
                i8v acc_ll = (i8v)(kRbBias);
                i8v acc_hl = (i8v)(0);
                i8v acc_hh = (i8v)(0);
#pragma unroll
                for (uint32_t s = 0; s < 4; ++s) {
                    i2v alo, ahi, blo, bhi;
                    split_frag_pair(frag_of(a8[s / 2u], (s & 1u) * 2u),
                                    frag_of(a8[s / 2u], (s & 1u) * 2u + 1u), alo, ahi);
                    split_frag_pair(bc[2u * s], bc[2u * s + 1u], blo, bhi);
                    acc_ll = mma_iu4x32<false, false>(alo, blo, acc_ll);
                    acc_hl = mma_iu4x32<true,  false>(ahi, blo, acc_hl);
                    acc_hl = mma_iu4x32<false, true >(alo, bhi, acc_hl);
                    acc_hh = mma_iu4x32<true,  true >(ahi, bhi, acc_hh);
                }
                corr += sb;
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) {
                    const int32_t sum = acc_ll[t] + (acc_hl[t] << 4) + (acc_hh[t] << 8);
                    out[t] = __builtin_fmaf(__builtin_bit_cast(float, sum), sb, out[t]);
                }
            } else if constexpr (MODE == 2) {
                // Exact 4-term INT4 (pre-split X, in-kernel split of W)
                i8v acc_ll = (i8v)(kRbBias);
                i8v acc_hl = (i8v)(0);
                i8v acc_hh = (i8v)(0);
#pragma unroll
                for (uint32_t s = 0; s < 4; ++s) {
                    i2v alo, ahi;
                    split_frag_pair(frag_of(a8[s / 2u], (s & 1u) * 2u),
                                    frag_of(a8[s / 2u], (s & 1u) * 2u + 1u), alo, ahi);
                    acc_ll = mma_iu4x32<false, false>(alo, bc_lo[s], acc_ll);
                    acc_hl = mma_iu4x32<true,  false>(ahi, bc_lo[s], acc_hl);
                    acc_hl = mma_iu4x32<false, true >(alo, bc_hi[s], acc_hl);
                    acc_hh = mma_iu4x32<true,  true >(ahi, bc_hi[s], acc_hh);
                }
                corr += sb;
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) {
                    const int32_t sum = acc_ll[t] + (acc_hl[t] << 4) + (acc_hh[t] << 8);
                    out[t] = __builtin_fmaf(__builtin_bit_cast(float, sum), sb, out[t]);
                }
            } else if constexpr (MODE == 3) {
                // Pruned 3-term INT4 (drops ll -> 12 WMMAs/128-K)
                i8v acc_hl = (i8v)(0);
                i8v acc_hh = (i8v)(0);
#pragma unroll
                for (uint32_t s = 0; s < 4; ++s) {
                    i2v alo, ahi;
                    split_frag_pair(frag_of(a8[s / 2u], (s & 1u) * 2u),
                                    frag_of(a8[s / 2u], (s & 1u) * 2u + 1u), alo, ahi);
                    acc_hl = mma_iu4x32<true,  false>(ahi, bc_lo[s], acc_hl);
                    acc_hl = mma_iu4x32<false, true >(alo, bc_hi[s], acc_hl);
                    acc_hh = mma_iu4x32<true,  true >(ahi, bc_hi[s], acc_hh);
                }
                corr += sb;
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) {
                    const int32_t sum = kRbBias + (acc_hl[t] << 4) + (acc_hh[t] << 8);
                    out[t] = __builtin_fmaf(__builtin_bit_cast(float, sum), sb, out[t]);
                }
            } else if constexpr (MODE == 4) {
                // Pruned 2-term INT4 (e.g. W fits signed INT4 -> 8 WMMAs/128-K)
                i8v acc_lo = (i8v)(kRbBias);
                i8v acc_hi = (i8v)(0);
#pragma unroll
                for (uint32_t s = 0; s < 4; ++s) {
                    i2v alo, ahi;
                    split_frag_pair(frag_of(a8[s / 2u], (s & 1u) * 2u),
                                    frag_of(a8[s / 2u], (s & 1u) * 2u + 1u), alo, ahi);
                    acc_lo = mma_iu4x32<true, false>(alo, bc_lo[s], acc_lo);
                    acc_hi = mma_iu4x32<true, true >(alo, bc_hi[s], acc_hi);
                }
                corr += sb;
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) {
                    const int32_t sum = acc_lo[t] + (acc_hi[t] << 4);
                    out[t] = __builtin_fmaf(__builtin_bit_cast(float, sum), sb, out[t]);
                }
            } else if constexpr (MODE == 5) {
                // Pruned 1-term INT4 (both fit INT4 -> 4 WMMAs/128-K)
                i8v acc_s = (i8v)(kRbBias);
#pragma unroll
                for (uint32_t s = 0; s < 4; ++s) {
                    i2v alo, ahi;
                    split_frag_pair(frag_of(a8[s / 2u], (s & 1u) * 2u),
                                    frag_of(a8[s / 2u], (s & 1u) * 2u + 1u), alo, ahi);
                    acc_s = mma_iu4x32<true, true>(alo, bc_lo[s], acc_s);
                }
                corr += sb;
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) {
                    const int32_t sum = acc_s[t];
                    out[t] = __builtin_fmaf(__builtin_bit_cast(float, sum), sb, out[t]);
                }
            }

            if constexpr (MODE <= 5) {
                if (++nflush == kRbFlush) {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) out[t] = __builtin_fmaf(-kRbBiasF, corr, out[t]);
                    corr = 0.0f;
                    nflush = 0;
                }
            }
        }

        cur = nxt;
        if constexpr (MODE == 0 || MODE == 1 || MODE == 6 || MODE == 7) {
#pragma unroll
            for (uint32_t ks = 0; ks < 8; ++ks) bc[ks] = bn[ks];
        } else {
#pragma unroll
            for (uint32_t s = 0; s < 4; ++s) { bc_lo[s] = bn_lo[s]; bc_hi[s] = bn_hi[s]; }
        }
    }

    if constexpr (MODE == 6 || MODE == 7) {
        out[0] = (float)sink;
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (uint32_t t = 0; t < 8; ++t)
        red(wave)[t * kWave + lane] = __builtin_fmaf(-kRbBiasF, corr, out[t]);
    __syncthreads();

    if (wave == 0) {
        const uint32_t r0 = row0 + acc_row(lane, 0);
        float rs[8];
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) rs[t] = row_scale<F>(c, r0 + t);
        const uint32_t col = frag_c(lane);
        float v[8];
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
            float a = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) a += red(w)[t * kWave + lane];
            v[t] = a * rs[t];
        }
        if (col < M)
            *(uint4*)(Y + (size_t)col * N + r0) =
                make_uint4(bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]),
                           bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]));
    }
}

// ---- Part 3: Isolated WMMA throughput benchmark (iu8 vs iu4x32 4/3/2/1-term) ----------------

template <int TERMS>
__global__ __launch_bounds__(128) R4D_WAVES(6)
void pure_wmma_kernel(const uint2* __restrict__ seed, int32_t* __restrict__ out, int iters) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint2 s0 = seed[tid & 255u];
    const uint2 s1 = seed[(tid + 37u) & 255u];
    i2v a0{ (int)s0.x, (int)s0.y };
    i2v b0{ (int)s1.x, (int)s1.y };
    i2v a1{ (int)(s0.x ^ 0x5A5A5A5Au), (int)(s0.y ^ 0xA5A5A5A5u) };
    i2v b1{ (int)(s1.x ^ 0x3C3C3C3Cu), (int)(s1.y ^ 0xC3C3C3C3u) };

    if constexpr (TERMS == 0) {
        // 8x v_wmma_i32_16x16x16_iu8 per 128-K block
        f8v c = acc_zero();
        for (int it = 0; it < iters; ++it) {
#pragma unroll
            for (int k = 0; k < 8; ++k) c = mma_i8(k & 1 ? a1 : a0, k & 1 ? b1 : b0, c);
        }
        out[tid] = __builtin_bit_cast(int32_t, c[0]);
    } else {
        // 4 steps of 32-K per 128-K block, TERMS iu4x32 WMMAs per step
        i8v c0 = (i8v)(0), c1 = (i8v)(0), c2 = (i8v)(0);
        for (int it = 0; it < iters; ++it) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if constexpr (TERMS >= 1) c0 = mma_iu4x32<true, true>(a0, b0, c0);
                if constexpr (TERMS >= 2) c1 = mma_iu4x32<true, false>(a0, b1, c1);
                if constexpr (TERMS >= 3) c1 = mma_iu4x32<false, true>(a1, b0, c1);
                if constexpr (TERMS >= 4) c2 = mma_iu4x32<false, false>(a1, b1, c2);
            }
        }
        out[tid] = c0[0] + (c1[0] << 4) + (c2[0] << 8);
    }
}

// ---- Host harness --------------------------------------------------------------------------

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static void run_exhaustive_exactness() {
    printf("=== Part 1: Exhaustive signed INT8xINT8 -> 4x INT4 WMMA exactness ===\n");
    std::vector<int8_t> hA(16 * 128), hB(16 * 128);
    int8_t *dA, *dB;
    int32_t *dO8, *dO4;
    HIP_CHECK(hipMalloc(&dA, hA.size()));
    HIP_CHECK(hipMalloc(&dB, hB.size()));
    HIP_CHECK(hipMalloc(&dO8, 16 * 16 * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&dO4, 16 * 16 * sizeof(int32_t)));
    std::vector<int32_t> hO8(256), hO4(256);

    // 1a. Exhaustively cover all 256 x 256 signed byte pairs:
    // Put each (a, b) pair isolated at k=0 (rest 0) across 256 launches of 16x16 tiles.
    uint64_t total_pairs = 0, pair_err = 0;
    for (int ab = 0; ab < 256; ab += 16) {
        for (int bb = 0; bb < 256; bb += 16) {
            std::fill(hA.begin(), hA.end(), 0);
            std::fill(hB.begin(), hB.end(), 0);
            for (int r = 0; r < 16; ++r) {
                hA[r * 128 + 0] = (int8_t)(ab + r - 128);
                hB[r * 128 + 0] = (int8_t)(bb + r - 128);
            }
            HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));
            hipLaunchKernelGGL(test_exact_16x16x128_kernel, dim3(1), dim3(32), 0, 0, dA, dB, dO8, dO4);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipMemcpy(hO8.data(), dO8, 256 * sizeof(int32_t), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(hO4.data(), dO4, 256 * sizeof(int32_t), hipMemcpyDeviceToHost));
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    int32_t ref = (int32_t)(int8_t)(ab + r - 128) * (int32_t)(int8_t)(bb + c - 128);
                    if (hO8[r * 16 + c] != ref || hO4[r * 16 + c] != ref) {
                        if (pair_err < 10)
                            printf("  MISMATCH a=%d b=%d: ref=%d i8=%d i4=%d\n",
                                   (int)(int8_t)(ab + r - 128), (int)(int8_t)(bb + c - 128),
                                   ref, hO8[r * 16 + c], hO4[r * 16 + c]);
                        ++pair_err;
                    }
                    ++total_pairs;
                }
            }
        }
    }

    // 1b. Randomized dense 16x16x128 blocks + extrema (-128, -127, -1, 0, 1, 127)
    uint32_t rng = 0x12345678u;
    uint64_t rand_err = 0;
    for (int trial = 0; trial < 32; ++trial) {
        for (size_t i = 0; i < hA.size(); ++i) {
            if (trial == 0) { hA[i] = -128; hB[i] = -128; }
            else if (trial == 1) { hA[i] = -128; hB[i] = 127; }
            else if (trial == 2) { hA[i] = 127; hB[i] = 127; }
            else {
                hA[i] = (int8_t)(xorshift32(rng) & 0xFFu);
                hB[i] = (int8_t)(xorshift32(rng) & 0xFFu);
            }
        }
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));
        hipLaunchKernelGGL(test_exact_16x16x128_kernel, dim3(1), dim3(32), 0, 0, dA, dB, dO8, dO4);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hO8.data(), dO8, 256 * sizeof(int32_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hO4.data(), dO4, 256 * sizeof(int32_t), hipMemcpyDeviceToHost));
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                int32_t ref = 0;
                for (int k = 0; k < 128; ++k)
                    ref += (int32_t)hA[r * 128 + k] * (int32_t)hB[c * 128 + k];
                if (hO8[r * 16 + c] != ref || hO4[r * 16 + c] != ref) ++rand_err;
            }
        }
    }
    printf("  Exhaustive pairs: %llu / 65536 checked, errors = %llu\n",
           (unsigned long long)total_pairs, (unsigned long long)pair_err);
    printf("  Dense 16x16x128 (32 trials incl. -128/-128, -128/127, 127/127): errors = %llu\n\n",
           (unsigned long long)rand_err);
    HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB));
    HIP_CHECK(hipFree(dO8)); HIP_CHECK(hipFree(dO4));
    if (pair_err || rand_err) { fprintf(stderr, "EXACTNESS FAILED!\n"); exit(1); }
}

static void run_pure_wmma_bench() {
    printf("=== Part 2: Isolated WMMA throughput (128-K block equivalent, 64*4 blocks) ===\n");
    const int nblocks = 64 * 16;
    const int iters = 2000;
    uint2* dSeed;
    int32_t* dOut;
    std::vector<uint2> hSeed(256);
    uint32_t rng = 0xCAFEBABEu;
    for (int i = 0; i < 256; ++i) hSeed[i] = make_uint2(xorshift32(rng), xorshift32(rng));
    HIP_CHECK(hipMalloc(&dSeed, 256 * sizeof(uint2)));
    HIP_CHECK(hipMalloc(&dOut, nblocks * 128 * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(dSeed, hSeed.data(), 256 * sizeof(uint2), hipMemcpyHostToDevice));

    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));

    auto meas = [&](const char* name, auto launch_fn) -> float {
        launch_fn();
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipEventRecord(e0));
        for (int r = 0; r < 5; ++r) launch_fn();
        HIP_CHECK(hipEventRecord(e1));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        ms /= 5.0f;
        // Effective INT8-equivalent TOPS = nblocks * 4 waves * iters * (2 * 16 * 16 * 128)
        double ops = (double)nblocks * 4.0 * iters * (2.0 * 16.0 * 16.0 * 128.0);
        double tops = ops / (ms * 1e-3) / 1e12;
        printf("  %-34s  %7.3f ms   %6.1f INT8-eq TOPS\n", name, ms, tops);
        return ms;
    };

    float t0 = meas("iu8  16x16x16 (8 WMMA / 128K)", [&]() {
        hipLaunchKernelGGL((pure_wmma_kernel<0>), dim3(nblocks), dim3(128), 0, 0, dSeed, dOut, iters);
    });
    float t4 = meas("iu4  16x16x32 4-term (16 WMMA)", [&]() {
        hipLaunchKernelGGL((pure_wmma_kernel<4>), dim3(nblocks), dim3(128), 0, 0, dSeed, dOut, iters);
    });
    float t3 = meas("iu4  16x16x32 3-term (12 WMMA)", [&]() {
        hipLaunchKernelGGL((pure_wmma_kernel<3>), dim3(nblocks), dim3(128), 0, 0, dSeed, dOut, iters);
    });
    float t2 = meas("iu4  16x16x32 2-term ( 8 WMMA)", [&]() {
        hipLaunchKernelGGL((pure_wmma_kernel<2>), dim3(nblocks), dim3(128), 0, 0, dSeed, dOut, iters);
    });
    float t1 = meas("iu4  16x16x32 1-term ( 4 WMMA)", [&]() {
        hipLaunchKernelGGL((pure_wmma_kernel<1>), dim3(nblocks), dim3(128), 0, 0, dSeed, dOut, iters);
    });
    printf("  Ratios vs iu8: 4-term=%.2fx  3-term=%.2fx  2-term=%.2fx  1-term=%.2fx\n\n",
           t4 / t0, t3 / t0, t2 / t0, t1 / t0);

    HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1));
    HIP_CHECK(hipFree(dSeed)); HIP_CHECK(hipFree(dOut));
}

struct Shape {
    const char* name;
    uint32_t N, K, M;
};

static void bench_shape(const Shape& sh) {
    const Form f{ kTrellisMad, 5, 0, 16, 0, kRowF32, 8, 0 }; // run=256 rows (16 tiles)
    const uint32_t nkb = sh.K / kBlock;
    const int64_t wb = weight_bytes(f, sh.N, sh.K);
    const int64_t sb = scale_bytes(f, sh.N, sh.K);
    const double codes_mb = (double)codes_bytes(f, sh.N, sh.K) / 1e6;

    // Allocate cold ring (>= 320 MB total weights) so every timed iteration reads from DRAM.
    const int n_slots = std::max(3, (int)((320LL * 1024 * 1024 + wb - 1) / wb));
    printf("=== Shape %-12s  N=%5u K=%5u M=%2u  (W=%.1f MB, %d cold ring slots) ===\n",
           sh.name, sh.N, sh.K, sh.M, codes_mb, n_slots);

    std::vector<uint8_t> hW(wb), hS(sb);
    uint32_t rng = 0x9E3779B9u ^ sh.N ^ sh.K;
    uint32_t* wp = (uint32_t*)hW.data();
    for (int64_t i = 0; i < wb / 4; ++i) wp[i] = xorshift32(rng);
    // Valid TrellisMad constants (A, B) at aux_off
    uint32_t* ab = (uint32_t*)(hW.data() + aux_off(f, sh.N, sh.K));
    ab[0] = 0x009E3779u; // < 2^24 so __umul24 is exact
    ab[1] = 0x13579BDFu;
    float* rsc = (float*)hS.data();
    for (uint32_t i = 0; i < sh.N; ++i) rsc[i] = 0.002f + 0.001f * (float)(i & 15u);
    float* cfc = (float*)(hS.data() + cf_off(f, sh.N, sh.K));
    for (uint32_t i = 0; i < nkb; ++i) cfc[i] = 0.8f + 0.05f * (float)(i & 7u);

    std::vector<int8_t> hX(sh.M * sh.K);
    for (size_t i = 0; i < hX.size(); ++i) hX[i] = (int8_t)((int)(xorshift32(rng) % 255u) - 127);
    std::vector<float> hXS(sh.M * nkb);
    for (size_t i = 0; i < hXS.size(); ++i) hXS[i] = 0.01f + 0.002f * (float)(i & 7u);

    uint8_t *dW, *dS;
    int8_t* dX;
    uint2 *dXlo, *dXhi;
    float* dXS;
    uint16_t *dY_ref, *dY_tst;
    HIP_CHECK(hipMalloc(&dW, (size_t)wb * n_slots));
    HIP_CHECK(hipMalloc(&dS, (size_t)sb * n_slots));
    for (int s = 0; s < n_slots; ++s) {
        HIP_CHECK(hipMemcpy(dW + (size_t)s * wb, hW.data(), wb, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dS + (size_t)s * sb, hS.data(), sb, hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipMalloc(&dX, hX.size()));
    HIP_CHECK(hipMalloc(&dXlo, (size_t)sh.M * nkb * 8u * sizeof(uint2)));
    HIP_CHECK(hipMalloc(&dXhi, (size_t)sh.M * nkb * 8u * sizeof(uint2)));
    HIP_CHECK(hipMalloc(&dXS, hXS.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dY_ref, (size_t)sh.M * sh.N * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&dY_tst, (size_t)sh.M * sh.N * sizeof(uint16_t)));
    HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dXS, hXS.data(), hXS.size() * sizeof(float), hipMemcpyHostToDevice));

    // Pre-split X
    const uint32_t x_items = sh.M * nkb * 8u;
    hipLaunchKernelGGL(presplit_x_kernel, dim3((x_items + 255u) / 256u), dim3(256), 0, 0,
                       dX, dXlo, dXhi, sh.M, nkb, sh.K);
    HIP_CHECK(hipDeviceSynchronize());

    auto make_ctx = [&](int slot) {
        Ctx c;
        c.W = dW + (size_t)slot * wb;
        c.S = dS + (size_t)slot * sb;
        c.tab = nullptr;
        c.N = sh.N;
        c.nkb = nkb;
        c.run_tiles = 16u;
        return c;
    };

    const dim3 grid(sh.N / 16u);
    const dim3 block(4u * kWave);

    // Verify bit-for-bit parity against MODE 0
    hipLaunchKernelGGL((bench_iqr_m16_kernel<0>), grid, block, 0, 0,
                       make_ctx(0), dX, dXlo, dXhi, dXS, dY_ref, sh.N, sh.M, sh.K, nkb);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> hRef(sh.M * sh.N), hTst(sh.M * sh.N);
    HIP_CHECK(hipMemcpy(hRef.data(), dY_ref, hRef.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    auto verify_mode = [&](const char* label, auto launch_slot) {
        HIP_CHECK(hipMemset(dY_tst, 0, hTst.size() * sizeof(uint16_t)));
        launch_slot(0, dY_tst);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hTst.data(), dY_tst, hTst.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < hRef.size(); ++i) if (hRef[i] != hTst[i]) ++diff;
        printf("  Verify %-28s: %zu / %zu differing bf16 outputs (%s)\n",
               label, diff, hRef.size(), diff == 0 ? "BIT-EXACT" : "MISMATCH");
        if (diff != 0) { fprintf(stderr, "BIT-EXACT CHECK FAILED for %s!\n", label); exit(1); }
    };

    verify_mode("iu4_4term_split_wx", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<1>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });
    verify_mode("iu4_4term_presplit_x", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<2>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });

    // Benchmark timing (cold weights across ring)
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));

    // Warm up GPU clocks thoroughly before timing any variant (hipMemcpy leaves sclk low).
    for (int i = 0; i < 300; ++i) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<0>), grid, block, 0, 0,
                           make_ctx(i % n_slots), dX, dXlo, dXhi, dXS, dY_tst, sh.N, sh.M, sh.K, nkb);
    }
    HIP_CHECK(hipDeviceSynchronize());

    const int warmup = 15;
    const int reps = 40;
    float base_us = 0.0f;

    auto time_variant = [&](const char* name, auto launch_slot, bool is_base = false) {
        for (int i = 0; i < warmup; ++i) launch_slot(i % n_slots, dY_tst);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> samples;
        samples.reserve(reps);
        for (int i = 0; i < reps; ++i) {
            HIP_CHECK(hipEventRecord(e0));
            launch_slot(i % n_slots, dY_tst);
            HIP_CHECK(hipEventRecord(e1));
            HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            samples.push_back(ms * 1000.0f);
        }
        std::sort(samples.begin(), samples.end());
        float med_us = samples[reps / 2];
        if (is_base) base_us = med_us;
        double gbs = (double)codes_bytes(f, sh.N, sh.K) / (med_us * 1e-6) / 1e9;
        printf("  %-30s  %7.2f us  (%6.1f GB/s)  %6.2fx vs base\n",
               name, med_us, gbs, med_us / base_us);
    };

    time_variant("0. baseline_iu8 (8 WMMA)", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<0>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    }, true);
    time_variant("1. iu4_4term_split_wx (16)", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<1>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });
    time_variant("2. iu4_4term_presplit_x (16)", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<2>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });
    time_variant("3. iu4_3term_presplit_x (12)", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<3>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });
    time_variant("4. iu4_2term_presplit_x ( 8)", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<4>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });
    time_variant("5. iu4_1term_presplit_x ( 4)", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<5>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });
    time_variant("6. ablation_no_wmma (dec+LDS)", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<6>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });
    time_variant("7. ablation_fetch_only (DRAM)", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<7>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });
    time_variant("0b. baseline_iu8 (rerun check)", [&](int s, uint16_t* Y) {
        hipLaunchKernelGGL((bench_iqr_m16_kernel<0>), grid, block, 0, 0,
                           make_ctx(s), dX, dXlo, dXhi, dXS, Y, sh.N, sh.M, sh.K, nkb);
    });

    // Also measure presplit_x_kernel overhead
    {
        for (int i = 0; i < warmup; ++i)
            hipLaunchKernelGGL(presplit_x_kernel, dim3((x_items + 255u) / 256u), dim3(256), 0, 0,
                               dX, dXlo, dXhi, sh.M, nkb, sh.K);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> samples;
        for (int i = 0; i < reps; ++i) {
            HIP_CHECK(hipEventRecord(e0));
            hipLaunchKernelGGL(presplit_x_kernel, dim3((x_items + 255u) / 256u), dim3(256), 0, 0,
                               dX, dXlo, dXhi, sh.M, nkb, sh.K);
            HIP_CHECK(hipEventRecord(e1));
            HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            samples.push_back(ms * 1000.0f);
        }
        std::sort(samples.begin(), samples.end());
        printf("  %-30s  %7.2f us\n\n", "presplit_x_kernel overhead", samples[reps / 2]);
    }

    HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1));
    HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS));
    HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dXlo)); HIP_CHECK(hipFree(dXhi));
    HIP_CHECK(hipFree(dXS)); HIP_CHECK(hipFree(dY_ref)); HIP_CHECK(hipFree(dY_tst));
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("Device 0: %s (%s), %d CUs\n\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    run_exhaustive_exactness();
    run_pure_wmma_bench();

    const Shape shapes[] = {
        { "ffn_gate_up", 34816,  5120, 16 },
        { "ffn_down",     5120, 17408, 16 },
        { "ssm_inz",     16384,  5120, 16 },
        { "ssm_out",      5120,  6144, 16 },
        { "gate_up_m8",  34816,  5120,  8 },
    };
    for (const auto& sh : shapes) bench_shape(sh);
    return 0;
}
