// r4d_gemm_gguf.hip -- GGUF block types on gfx1201: gemm_nt_gguf (a GEMV for decode, a tiled
// GEMM for prefill) and embed_lookup_gguf, over llama.cpp's own block layout (r4d_gguf.h).
//
// Activations are bf16 and the arithmetic is f32 on dequantised weights, with no activation
// quantiser: llama.cpp's MMVQ/MMQ quantise the activation to q8_1 first, so these results are at
// least as close to the dequantised model as llama.cpp's.
//
// GEMV (M <= 8). One wave a row, R rows a block; lane l takes the row's 32-value groups l, l+32,
// ...: it decodes the group's 32 weights to f32 once and adds their dot with each of the M rows of
// x. The prototype (experiments/qwen35-quant/kernels/gguf_gemv.hip) streams 420-570 GB/s at
// Qwen3.5-4B's shapes for all five types.
//
// Tiled (M > 8). 128 x 128 output tiles, eight waves of 4 x 2 bf16 WMMA tiles, K in steps of 64:
// the activation tile is staged in LDS as in r4d_gemm_bf16_nt_tiled, and the weight tile is
// decoded into LDS as bf16, one 32-value group a thread. Each bf16 weight is the f32 dequantised
// value rounded once; the f32 accumulation is the WMMA's.
//
// embed_lookup_gguf: a token's row decoded group by group into bf16 (the tied Q6_K table of the
// small Qwen3.5s is both the embedding and the head).
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"
#include "r4d_gguf.h"
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace {

__constant__ int8_t kIQ4NL[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

__device__ __forceinline__ float gg_bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t gg_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float gg_h2f(const uint8_t* p) { return __half2float(*(const __half*)p); }
__device__ __forceinline__ void gg_scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Column `t` of the weight reads column a_col(t) of A. Identity unless the weight's K is in
// llama.cpp's tiled value-head order (its Qwen3.5 / Qwen3-Next converter reorders the delta net's
// value heads from grouped-by-key-head to tiled, out_proj's input columns included, and those 128
// columns sit inside 256-wide blocks, so the weight cannot be put back): then A, written in the
// grouped order every other kernel uses, is read through the same permutation. nk key heads, vpk
// value heads a key head, hd columns a head; nk = 0 is the identity.
struct ColMap {
    int nk = 0, vpk = 1, hd = 1;
    __device__ __forceinline__ int operator()(int t) const {
        if (nk == 0) return t;
        const int h = t / hd, c = t - h * hd;
        return ((h % nk) * vpk + h / nk) * hd + c;
    }
};

// The 32 values of group g of a super-block (or block, for q8_0), dequantised to f32.
template <int T>
__device__ __forceinline__ void gg_group(const uint8_t* blk, int g, float (&w)[32]) {
    if constexpr (T == R4D_GGUF_Q4_K || T == R4D_GGUF_Q5_K) {
        const float d = gg_h2f(blk), dmin = gg_h2f(blk + 2);
        int sc, m;
        gg_scale_min(g, blk + 4, sc, m);
        const float ds = d * (float)sc, dm = dmin * (float)m;
        const int chunk = g >> 1, hi = g & 1;
        const uint8_t* qs = blk + (T == R4D_GGUF_Q4_K ? 16 : 48) + 32 * chunk;
        const uint4 a = *(const uint4*)qs, b = *(const uint4*)(qs + 16);
        const uint32_t q[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        uint32_t h[8] = {};
        if constexpr (T == R4D_GGUF_Q5_K) {
            const uint4 c = *(const uint4*)(blk + 16), e = *(const uint4*)(blk + 32);
            h[0] = c.x; h[1] = c.y; h[2] = c.z; h[3] = c.w; h[4] = e.x; h[5] = e.y; h[6] = e.z; h[7] = e.w;
        }
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const uint32_t byte = (q[l >> 2] >> (8 * (l & 3))) & 0xFF;
            uint32_t v = hi ? (byte >> 4) : (byte & 0xF);
            if constexpr (T == R4D_GGUF_Q5_K)
                v += ((h[l >> 2] >> (8 * (l & 3))) >> g) & 1u ? 16u : 0u;
            w[l] = ds * (float)v - dm;
        }
    } else if constexpr (T == R4D_GGUF_Q6_K) {
        const int n = g >> 2, qq = g & 3;
        const uint8_t* ql = blk + 64 * n + (qq & 1) * 32;
        const uint8_t* qh = blk + 128 + 32 * n;
        const int8_t* sc = (const int8_t*)(blk + 192) + 8 * n + 2 * qq;
        const float d = gg_h2f(blk + 208);
        const float s0 = d * (float)sc[0], s1 = d * (float)sc[1];
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int lo = (qq >> 1) ? (ql[l] >> 4) : (ql[l] & 0xF);
            const int hb = (qh[l] >> (2 * qq)) & 3;
            w[l] = (l < 16 ? s0 : s1) * (float)((lo | (hb << 4)) - 32);
        }
    } else if constexpr (T == R4D_GGUF_Q8_0) {
        const float d = gg_h2f(blk);
        const int8_t* q = (const int8_t*)(blk + 2);
#pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = d * (float)q[l];
    } else {  // IQ4_XS
        const float d = gg_h2f(blk);
        const uint16_t sh = *(const uint16_t*)(blk + 2);
        const int ls = ((blk[4 + g / 2] >> (4 * (g & 1))) & 0xF) | (((sh >> (2 * g)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t* qs = blk + 8 + 16 * g;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            w[j] = dl * (float)kIQ4NL[qs[j] & 0xF];
            w[j + 16] = dl * (float)kIQ4NL[qs[j] >> 4];
        }
    }
}

// y[m][n] = sum_k x[m][k] w[n][k], M <= MT rows of x.
template <int T, int MT, int R, bool F32OUT>
__global__ __launch_bounds__(32 * R) void gguf_gemv_kernel(const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ X, void* __restrict__ Y, int M, int N, int K, int ldx, int ldy,
        ColMap cm) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * R + (threadIdx.x >> 5);
    if (row >= N) return;
    constexpr int QB = r4d_gguf_qb(T), BB = r4d_gguf_bb(T), GPB = QB / 32;
    const int nb = K / QB, ng = K / 32;
    const uint8_t* wr = W + (size_t)row * nb * BB;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    for (int g = lane; g < ng; g += 32) {
        float w[32];
        gg_group<T>(wr + (size_t)(g / GPB) * BB, g % GPB, w);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= M) break;
            const uint4* xv = (const uint4*)(X + (size_t)m * ldx + cm(32 * g));
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 v = xv[i];
                const uint32_t u[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    s += w[8 * i + 2 * k] * gg_bf2f((uint16_t)u[k]);
                    s += w[8 * i + 2 * k + 1] * gg_bf2f((uint16_t)(u[k] >> 16));
                }
            }
            acc[m] += s;
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0 && m < M) {
            if constexpr (F32OUT) ((float*)Y)[(size_t)m * ldy + row] = v;
            else ((uint16_t*)Y)[(size_t)m * ldy + row] = gg_f2bf(v);
        }
    }
}


// ---------------------------------------------------------------- skinny WMMA (M <= 64, K-quants)
//
// One wave per 16 weight rows and per K slice (split-K over SK waves of a block, reduced in LDS);
// 16 x 16 x 16 bf16 WMMAs over MT 16-token tiles. The B fragment holds the weight's integer codes
// EXACTLY: a code v <= 127 becomes bf16(128 + v) by one v_perm (0x43 as the high byte), and the
// scale is applied per scale group to that group's own accumulator,
//     sum_k w x = ds * (sum (128+v) x - off * sum x) - dm * sum x,
// with sum x from a second WMMA against a fragment of ones. No weight is rounded; the products are
// exact and the sums f32. off = 128 (q4_K, q5_K: codes 0..31) or 160 (q6_K: codes 0..63 less 32).
//
// The K order inside a super-block is permuted so that each lane reads contiguous code bytes and
// uses all their bits; the A fragment reads x in the same order (any permutation is a valid
// reduction order as long as A and B agree: element e of lane half h is one k on both sides).
//   q4_K / q5_K: step s (16 a super-block), chunk c = s >> 2 (64 values), nibble hn = (s >> 1) & 1,
//     k = 64c + 32hn + 16h + 8(s & 1) + e   -- a lane's 16 bytes of the chunk give its 4 steps;
//     a scale group (32 values) is two consecutive steps.
//   q6_K: step s = 8 n2 + 2 j + u, k = 128 n2 + 32 j + 16 u + 8 h + e   -- one step per scale (16).
template <int T> struct Sk;
template <> struct Sk<R4D_GGUF_Q4_K> { static constexpr int SU = 2, OFF = 128; };
template <> struct Sk<R4D_GGUF_Q5_K> { static constexpr int SU = 2, OFF = 128; };
template <> struct Sk<R4D_GGUF_Q6_K> { static constexpr int SU = 1, OFF = 160; };
// q8_0 and iq4_xs: the code itself as bf16, exactly (|v| < 256), so no offset and no second op.
//   q8_0: step s = 2 g + sub of block g (8 a 256): k = 32 g + 16 sub + 8 h + j, a signed byte each.
//   iq4_xs: step s = 2 ib + sub: k = 32 ib + 16 sub + 8 h + j, nibble `sub` of byte 8 h + j of the
//     sub-block's 16, through kvalues_iq4nl: the bf16 of each level sits in two 16-byte tables, one
//     byte a level, each read by two v_perm (eight entries each) and a select on the code's bit 3.
template <> struct Sk<R4D_GGUF_Q8_0> { static constexpr int SU = 2, OFF = 0; };
template <> struct Sk<R4D_GGUF_IQ4_XS> { static constexpr int SU = 2, OFF = 0; };
constexpr uint32_t kIq4L[4] = { 0x82A6D0FEu, 0x20B00C44u, 0x18C85080u, 0xE2B28A54u };
constexpr uint32_t kIq4H[4] = { 0xC2C2C2C2u, 0xC1C1C2C2u, 0x4241413Fu, 0x42424242u };
// four signed bytes -> their bf16 values, two dwords (values 0,1 and 2,3)
__device__ __forceinline__ void gg_i8x4_bf(uint32_t w, uint32_t& o0, uint32_t& o1) {
    const uint32_t u = w ^ 0x80808080u;
    const float f0 = (float)(u & 0xFFu) - 128.f, f1 = (float)((u >> 8) & 0xFFu) - 128.f;
    const float f2 = (float)((u >> 16) & 0xFFu) - 128.f, f3 = (float)(u >> 24) - 128.f;
    o0 = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
    o1 = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
}
// four iq4 codes (a byte each, 0..15) -> the bf16 of their levels
__device__ __forceinline__ void gg_iq4x4_bf(uint32_t nb, uint32_t& o0, uint32_t& o1) {
    const uint32_t m = ((nb >> 3) & 0x01010101u) * 255u;          // 0xFF where the code is 8..15
    const uint32_t s2 = nb ^ 0x08080808u;
    const uint32_t la = __builtin_amdgcn_perm(kIq4L[1], kIq4L[0], nb), lb = __builtin_amdgcn_perm(kIq4L[3], kIq4L[2], s2);
    const uint32_t ha = __builtin_amdgcn_perm(kIq4H[1], kIq4H[0], nb), hb = __builtin_amdgcn_perm(kIq4H[3], kIq4H[2], s2);
    const uint32_t lo = (lb & m) | (la & ~m), hi = (hb & m) | (ha & ~m);
    o0 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    o1 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
}

__device__ __forceinline__ void mg8(uint32_t a, uint32_t b, v8bf& f) {
    union { uint32_t w[4]; v8bf v; } u;
    u.w[0] = __builtin_amdgcn_perm(0x43434343u, a, 0x04010400u);
    u.w[1] = __builtin_amdgcn_perm(0x43434343u, a, 0x04030402u);
    u.w[2] = __builtin_amdgcn_perm(0x43434343u, b, 0x04010400u);
    u.w[3] = __builtin_amdgcn_perm(0x43434343u, b, 0x04030402u);
    f = u.v;
}

// One super-block's bytes as one lane needs them. (Loading a super-block ahead of its use was
// measured: no gain, the kernel is not latency-bound, and it cost registers.)
struct __attribute__((packed)) GgU64 { uint64_t v; };
__device__ __forceinline__ uint64_t ld64u(const uint8_t* p) { return ((const GgU64*)p)->v; }

template <int T> struct SkBlk;
template <> struct SkBlk<R4D_GGUF_Q4_K> { uint4 hd; uint4 q[4]; };
template <> struct SkBlk<R4D_GGUF_Q5_K> { uint4 hd; uint4 qh; uint4 q[4]; };
template <> struct SkBlk<R4D_GGUF_Q6_K> { uint64_t L[2][4]; uint64_t H[2][2]; uint64_t S[2]; uint32_t d; };
template <> struct SkBlk<R4D_GGUF_Q8_0> { uint64_t q[8][2]; uint32_t d[8]; };
template <> struct SkBlk<R4D_GGUF_IQ4_XS> { uint64_t hd; uint64_t q[8]; };

template <int T>
__device__ __forceinline__ SkBlk<T> sk_load(const uint8_t* blk, int h) {
    SkBlk<T> b;
    if constexpr (T == R4D_GGUF_Q4_K) {
        b.hd = *(const uint4*)blk;                       // d, dmin, scales[12]
#pragma unroll
        for (int c = 0; c < 4; ++c) b.q[c] = *(const uint4*)(blk + 16 + 16 * h + 32 * c);
    } else if constexpr (T == R4D_GGUF_Q5_K) {
        b.hd = *(const uint4*)blk;
        b.qh = *(const uint4*)(blk + 16 + 16 * h);
#pragma unroll
        for (int c = 0; c < 4; ++c) b.q[c] = *(const uint4*)(blk + 48 + 16 * h + 32 * c);
    } else if constexpr (T == R4D_GGUF_Q8_0) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {                 // 34-byte blocks: 2-byte aligned
            const uint8_t* p = blk + 34 * g;
            b.d[g] = *(const uint16_t*)p;
            b.q[g][0] = ld64u(p + 2 + 8 * h);
            b.q[g][1] = ld64u(p + 18 + 8 * h);
        }
    } else if constexpr (T == R4D_GGUF_IQ4_XS) {
        b.hd = ld64u(blk);                            // d, scales_h, scales_l[4]
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) b.q[ib] = ld64u(blk + 8 + 16 * ib + 8 * h);
    } else {
        // super-blocks are 210 bytes: only 2-byte aligned, and the device takes unaligned loads
#pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
#pragma unroll
            for (int i = 0; i < 4; ++i) b.L[n2][i] = ld64u(blk + 64 * n2 + 8 * h + 16 * i);
#pragma unroll
            for (int u = 0; u < 2; ++u) b.H[n2][u] = ld64u(blk + 128 + 32 * n2 + 8 * h + 16 * u);
        }
        b.S[0] = ld64u(blk + 192);
        b.S[1] = ld64u(blk + 200);
        b.d = *(const uint16_t*)(blk + 208);
    }
    return b;
}

template <int T, int MT, bool F32OUT, bool MAPPED>
__global__ __launch_bounds__(512) void gguf_skinny_kernel(const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ X, void* __restrict__ Y, int M, int N, int K, int ldx, int ldy,
        ColMap cm, int SK) {
    constexpr int BB = r4d_gguf_bb(T) * (256 / r4d_gguf_qb(T));   // bytes a 256 of K
    constexpr float OFF = (float)Sk<T>::OFF;
    __shared__ float red[16 / MT][32 * 8 * MT];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int h = lane >> 4, li = lane & 15;
    const int n0 = blockIdx.x * 16;
    const int n = n0 + li < N ? n0 + li : N - 1;
    const int nsb = K / 256;
    const uint8_t* wr = W + (size_t)n * nsb * BB;
    // A rows: this lane's token row in each tile (clamped; rows past M are discarded at the end)
    const uint16_t* xr[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = 16 * t + li < M ? 16 * t + li : M - 1;
        xr[t] = X + (size_t)m * ldx;
    }
    v8bf ones;
    {
        union { uint32_t w[4]; v8bf v; } u;
        u.w[0] = u.w[1] = u.w[2] = u.w[3] = 0x3F803F80u;
        ones = u.v;
    }
    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = (v8f)(0.f);
    // x's column for a k: `xo` is the column of the k's 64-chunk start (the identity, or through
    // the head map, whose heads are whole 64-chunks: one division a chunk, none unmapped), `o` the
    // offset inside the chunk.
    auto afrag = [&](int t, int xo, int o) -> v8bf {
        union { uint4 q; v8bf v; } u;
        u.q = *(const uint4*)(xr[t] + xo + o);
        return u.v;
    };

    for (int sb = wave; sb < nsb; sb += SK) {
        {
            const SkBlk<T> cur = sk_load<T>(wr + (size_t)sb * BB, h);
            const int kb = sb * 256;
            int xo[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if constexpr (MAPPED) xo[c] = cm(kb + 64 * c);
                else xo[c] = kb + 64 * c;
            }
            if constexpr (T == R4D_GGUF_Q4_K || T == R4D_GGUF_Q5_K) {
                const float d = __half2float(__ushort_as_half((uint16_t)cur.hd.x));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(cur.hd.x >> 16)));
                const uint32_t sw[3] = { cur.hd.y, cur.hd.z, cur.hd.w };
                const uint8_t* scb = (const uint8_t*)sw;
                uint32_t qhw[4] = {};
                if constexpr (T == R4D_GGUF_Q5_K) {
                    qhw[0] = cur.qh.x; qhw[1] = cur.qh.y; qhw[2] = cur.qh.z; qhw[3] = cur.qh.w;
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t qw[4] = { cur.q[c].x, cur.q[c].y, cur.q[c].z, cur.q[c].w };
#pragma unroll
                    for (int hn = 0; hn < 2; ++hn) {
                        const int g = 2 * c + hn;
                        int sc, mn;
                        gg_scale_min(g, scb, sc, mn);
                        const float ds = d * (float)sc, dm = dmin * (float)mn;
                        v8bf bfrag[2];
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            uint32_t a = qw[2 * half], b = qw[2 * half + 1];
                            a = hn ? (a >> 4) & 0x0F0F0F0Fu : a & 0x0F0F0F0Fu;
                            b = hn ? (b >> 4) & 0x0F0F0F0Fu : b & 0x0F0F0F0Fu;
                            if constexpr (T == R4D_GGUF_Q5_K) {
                                a |= ((qhw[2 * half] >> g) & 0x01010101u) << 4;
                                b |= ((qhw[2 * half + 1] >> g) & 0x01010101u) << 4;
                            }
                            mg8(a, b, bfrag[half]);
                        }
                        const float nco = -(OFF * ds + dm);
#pragma unroll
                        for (int t = 0; t < MT; ++t) {
                            v8f cq = (v8f)(0.f), cs = (v8f)(0.f);
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const v8bf af = afrag(t, xo[c], 32 * hn + 16 * h + 8 * half);
                                cq = mma(af, bfrag[half], cq);
                                cs = mma(af, ones, cs);
                            }
#pragma unroll
                            for (int e = 0; e < 8; ++e)
                                acc[t][e] = __builtin_fmaf(nco, cs[e], __builtin_fmaf(ds, cq[e], acc[t][e]));
                        }
                    }
                }
            } else if constexpr (T == R4D_GGUF_Q6_K) {
                const float d = __half2float(__ushort_as_half((uint16_t)cur.d));
#pragma unroll
                for (int n2 = 0; n2 < 2; ++n2)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const uint64_t l64 = cur.L[n2][(j & 1) * 2 + u];   // ql: +32 (j&1) + 16 u
                            const uint64_t h64 = cur.H[n2][u];
                            const int sh = 4 * (j >> 1);
                            uint32_t a = ((uint32_t)l64 >> sh) & 0x0F0F0F0Fu;
                            uint32_t b = ((uint32_t)(l64 >> 32) >> sh) & 0x0F0F0F0Fu;
                            a |= (((uint32_t)h64 >> (2 * j)) & 0x03030303u) << 4;
                            b |= (((uint32_t)(h64 >> 32) >> (2 * j)) & 0x03030303u) << 4;
                            v8bf bfrag;
                            mg8(a, b, bfrag);
                            const int si = 8 * n2 + 2 * j + u;
                            const float ds = d * (float)(int8_t)(cur.S[si >> 3] >> (8 * (si & 7)));
                            const float nco = -OFF * ds;
#pragma unroll
                            for (int t = 0; t < MT; ++t) {
                                const v8bf af = afrag(t, xo[2 * n2 + (j >> 1)], 32 * (j & 1) + 16 * u + 8 * h);
                                const v8f cq = mma(af, bfrag, (v8f)(0.f));
                                const v8f cs = mma(af, ones, (v8f)(0.f));
#pragma unroll
                                for (int e = 0; e < 8; ++e)
                                    acc[t][e] = __builtin_fmaf(nco, cs[e], __builtin_fmaf(ds, cq[e], acc[t][e]));
                            }
                        }
            } else {  // q8_0, iq4_xs: eight 32-value groups, one scale each, the code exact
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    v8bf bfrag[2];
                    float ds;
                    if constexpr (T == R4D_GGUF_Q8_0) {
                        ds = __half2float(__ushort_as_half((uint16_t)cur.d[g]));
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            union { uint32_t w[4]; v8bf v; } u;
                            gg_i8x4_bf((uint32_t)cur.q[g][sub], u.w[0], u.w[1]);
                            gg_i8x4_bf((uint32_t)(cur.q[g][sub] >> 32), u.w[2], u.w[3]);
                            bfrag[sub] = u.v;
                        }
                    } else {
                        const uint32_t sh = (uint32_t)(cur.hd >> 16) & 0xFFFFu;
                        const uint32_t sl = (uint32_t)(cur.hd >> (32 + 8 * (g / 2))) & 0xFFu;
                        const int ls = (int)(((sl >> (4 * (g % 2))) & 0xFu) | (((sh >> (2 * g)) & 3u) << 4));
                        ds = __half2float(__ushort_as_half((uint16_t)cur.hd)) * (float)(ls - 32);
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            union { uint32_t w[4]; v8bf v; } u;
                            gg_iq4x4_bf(((uint32_t)cur.q[g] >> (4 * sub)) & 0x0F0F0F0Fu, u.w[0], u.w[1]);
                            gg_iq4x4_bf(((uint32_t)(cur.q[g] >> 32) >> (4 * sub)) & 0x0F0F0F0Fu, u.w[2], u.w[3]);
                            bfrag[sub] = u.v;
                        }
                    }
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        v8f cq = (v8f)(0.f);
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub)
                            cq = mma(afrag(t, xo[g >> 1], 32 * (g & 1) + 16 * sub + 8 * h), bfrag[sub], cq);
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[t][e] = __builtin_fmaf(ds, cq[e], acc[t][e]);
                    }
                }
            }
        }
    }
    // split-K reduction: every wave's partials into LDS, wave 0 sums in wave order
    if (SK > 1) {
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) red[wave][(t * 8 + e) * 32 + lane] = acc[t][e];
        __syncthreads();
        if (wave) return;
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = 0.f;
                for (int w = 0; w < SK; ++w) v += red[w][(t * 8 + e) * 32 + lane];
                acc[t][e] = v;
            }
    }
    const int nn = n0 + li;
    if (nn >= N) return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = 16 * t + 8 * h + e;
            if (m < M) {
                if constexpr (F32OUT) ((float*)Y)[(size_t)m * ldy + nn] = acc[t][e];
                else ((uint16_t*)Y)[(size_t)m * ldy + nn] = gg_f2bf(acc[t][e]);
            }
        }
}

// SK: enough waves to fill the card (about `waves` of them), at most 16 / MT a block (the
// reduction buffer) and one super-block each. R4D_GGUF_SK / R4D_GGUF_WAVES override, for tuning.
template <int T, bool F32OUT>
void skinny_launch(const uint8_t* W, const uint16_t* A, void* Y, int M, int N, int K, int lda,
                   int ldy, ColMap cm, hipStream_t st) {
    static const int env_sk = getenv("R4D_GGUF_SK") ? atoi(getenv("R4D_GGUF_SK")) : 0;
    static const int env_wv = getenv("R4D_GGUF_WAVES") ? atoi(getenv("R4D_GGUF_WAVES")) : 2048;
    const int mt = M <= 16 ? 1 : M <= 32 ? 2 : 4;
    const int nt = (N + 15) / 16, nsb = K / 256;
    int sk = env_sk > 0 ? env_sk : (env_wv + nt - 1) / nt;
    if (sk > 16 / mt) sk = 16 / mt;
    if (sk > nsb) sk = nsb;
    if (sk < 1) sk = 1;
    const dim3 grid(nt), block(32 * sk);
#define SKL(MT_, MP_) hipLaunchKernelGGL((gguf_skinny_kernel<T, MT_, F32OUT, MP_>), grid, block, 0, st, W, A, \
                                         Y, M, N, K, lda, ldy, cm, sk)
    if (cm.nk) {
        if (mt == 1) SKL(1, true); else if (mt == 2) SKL(2, true); else SKL(4, true);
    } else {
        if (mt == 1) SKL(1, false); else if (mt == 2) SKL(2, false); else SKL(4, false);
    }
#undef SKL
}


// ---------------------------------------------------------------- dot2 GEMV (M <= 2, K-quants)
//
// The skinny kernel's two bf16 WMMAs a step (16 clocks each, serial with VALU) hold it near
// 430 GB/s on q4_K where the stream alone reaches 600; at one or two rows the matrix op is
// mostly wasted. Here the same exact codes, bf16(128 + v) by v_perm, meet x in v_dot2_f32_bf16:
// one wave a weight row, eight lanes a super-block, a lane's 32 codes against 32 values of each
// row of x, and the same dot against ones for the group's sum of x. About 1.75 instructions a
// weight at one row.
//   q4_K / q5_K: lane j of a super-block takes bytes [16 (j & 1), +16) of chunk c = j >> 1: 16
//     values of group 2c (low nibbles) and 16 of group 2c + 1 (high), k = 64c (+32) + 16 (j & 1) + i.
//   q6_K: lane j takes l = 8 (j & 3) .. +8 of half n2 = j >> 2: eight values of each of its four
//     quarters q (one scale each), k = 128 n2 + 32 q + l.
typedef __bf16 gg_bf2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float gg_dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(gg_bf2, a), __builtin_bit_cast(gg_bf2, b), c, false);
}
__device__ __forceinline__ uint32_t gg_mlo(uint32_t w) { return __builtin_amdgcn_perm(0x43434343u, w, 0x04010400u); }
__device__ __forceinline__ uint32_t gg_mhi(uint32_t w) { return __builtin_amdgcn_perm(0x43434343u, w, 0x04030402u); }

template <int T, int MT, int R, bool F32OUT, bool MAPPED>
__global__ __launch_bounds__(32 * R) void gguf_dot_kernel(const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ X, void* __restrict__ Y, int M, int N, int K, int ldx, int ldy,
        ColMap cm) {
    constexpr int BB = r4d_gguf_bb(T) * (256 / r4d_gguf_qb(T));   // bytes a 256 of K
    constexpr float OFF = (float)Sk<T>::OFF;
    constexpr uint32_t ONE2 = 0x3F803F80u;
    const int lane = threadIdx.x & 31, row = blockIdx.x * R + (threadIdx.x >> 5);
    if (row >= N) return;
    const int nsb = K / 256, j = lane & 7;
    const uint8_t* wr = W + (size_t)row * nsb * BB;
    const uint16_t* xr[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) xr[m] = X + (size_t)(m < M ? m : M - 1) * ldx;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    for (int sb = lane >> 3; sb < nsb; sb += 4) {
        const uint8_t* blk = wr + (size_t)sb * BB;
        const int kb = sb * 256;
        if constexpr (T == R4D_GGUF_Q4_K || T == R4D_GGUF_Q5_K) {
            const int c = j >> 1, hb = j & 1;
            const uint4 hd = *(const uint4*)blk;
            const uint4 q = *(const uint4*)(blk + (T == R4D_GGUF_Q4_K ? 16 : 48) + 32 * c + 16 * hb);
            const float d = __half2float(__ushort_as_half((uint16_t)hd.x));
            const float dmin = __half2float(__ushort_as_half((uint16_t)(hd.x >> 16)));
            const uint32_t sw[3] = { hd.y, hd.z, hd.w };
            int sc0, mn0, sc1, mn1;
            gg_scale_min(2 * c, (const uint8_t*)sw, sc0, mn0);
            gg_scale_min(2 * c + 1, (const uint8_t*)sw, sc1, mn1);
            const float ds0 = d * (float)sc0, ds1 = d * (float)sc1;
            const float nc0 = -(OFF * ds0 + dmin * (float)mn0), nc1 = -(OFF * ds1 + dmin * (float)mn1);
            const uint32_t qw[4] = { q.x, q.y, q.z, q.w };
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { lo[i] = qw[i] & 0x0F0F0F0Fu; hi[i] = (qw[i] >> 4) & 0x0F0F0F0Fu; }
            if constexpr (T == R4D_GGUF_Q5_K) {
                const uint4 qh = *(const uint4*)(blk + 16 + 16 * hb);
                const uint32_t hw[4] = { qh.x, qh.y, qh.z, qh.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lo[i] |= ((hw[i] >> (2 * c)) & 0x01010101u) << 4;
                    hi[i] |= ((hw[i] >> (2 * c + 1)) & 0x01010101u) << 4;
                }
            }
            uint32_t wl[8], wh[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wl[2 * i] = gg_mlo(lo[i]); wl[2 * i + 1] = gg_mhi(lo[i]);
                wh[2 * i] = gg_mlo(hi[i]); wh[2 * i + 1] = gg_mhi(hi[i]);
            }
            int xo = kb + 64 * c;
            if constexpr (MAPPED) xo = cm(xo);
            xo += 16 * hb;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4* xp = (const uint4*)(xr[m] + xo);
                const uint4 a0 = xp[0], a1 = xp[1], b0 = xp[4], b1 = xp[5];   // low group, high group (+32)
                const uint32_t xa[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
                const uint32_t xb[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
                float s0 = 0.f, t0 = 0.f, s1 = 0.f, t1 = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s0 = gg_dot2(wl[i], xa[i], s0); t0 = gg_dot2(xa[i], ONE2, t0);
                    s1 = gg_dot2(wh[i], xb[i], s1); t1 = gg_dot2(xb[i], ONE2, t1);
                }
                acc[m] = __builtin_fmaf(nc0, t0, __builtin_fmaf(ds0, s0, acc[m]));
                acc[m] = __builtin_fmaf(nc1, t1, __builtin_fmaf(ds1, s1, acc[m]));
            }
        } else if constexpr (T == R4D_GGUF_Q6_K) {
            const int n2 = j >> 2, l = 8 * (j & 3);
            const uint64_t la = ld64u(blk + 64 * n2 + l), lb = ld64u(blk + 64 * n2 + 32 + l);
            const uint64_t qh = ld64u(blk + 128 + 32 * n2 + l);
            const uint64_t ss = ld64u(blk + 192 + 8 * n2);
            const float d = __half2float(__ushort_as_half(*(const uint16_t*)(blk + 208)));
            const uint32_t L[2][2] = { { (uint32_t)la, (uint32_t)(la >> 32) }, { (uint32_t)lb, (uint32_t)(lb >> 32) } };
            const uint32_t H[2] = { (uint32_t)qh, (uint32_t)(qh >> 32) };
            const int su = (j & 3) >> 1;                       // the 16-value scale inside a quarter
            uint32_t wq[4][4];
            float ds[4];
#pragma unroll
            for (int qd = 0; qd < 4; ++qd) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t v = ((L[qd & 1][i] >> (4 * (qd >> 1))) & 0x0F0F0F0Fu) |
                                       (((H[i] >> (2 * qd)) & 0x03030303u) << 4);
                    wq[qd][2 * i] = gg_mlo(v); wq[qd][2 * i + 1] = gg_mhi(v);
                }
                ds[qd] = d * (float)(int8_t)(ss >> (8 * (2 * qd + su)));
            }
            int xo[2];
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                xo[cc] = kb + 128 * n2 + 64 * cc;
                if constexpr (MAPPED) xo[cc] = cm(xo[cc]);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int qd = 0; qd < 4; ++qd) {
                    const uint4 a = *(const uint4*)(xr[m] + xo[qd >> 1] + 32 * (qd & 1) + l);
                    const uint32_t xa[4] = { a.x, a.y, a.z, a.w };
                    float s0 = 0.f, t0 = 0.f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) { s0 = gg_dot2(wq[qd][i], xa[i], s0); t0 = gg_dot2(xa[i], ONE2, t0); }
                    acc[m] = __builtin_fmaf(ds[qd], __builtin_fmaf(-OFF, t0, s0), acc[m]);
                }
        } else {  // q8_0, iq4_xs: lane j takes group j of the 256: 32 exact codes, one scale
            uint32_t wv[16];
            float ds;
            if constexpr (T == R4D_GGUF_Q8_0) {
                const uint8_t* p = blk + 34 * j;
                ds = __half2float(__ushort_as_half(*(const uint16_t*)p));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint64_t q = ld64u(p + 2 + 8 * i);
                    gg_i8x4_bf((uint32_t)q, wv[4 * i], wv[4 * i + 1]);
                    gg_i8x4_bf((uint32_t)(q >> 32), wv[4 * i + 2], wv[4 * i + 3]);
                }
            } else {
                const uint64_t hd = ld64u(blk);
                const uint32_t sh = (uint32_t)(hd >> 16) & 0xFFFFu;
                const uint32_t sl = (uint32_t)(hd >> (32 + 8 * (j >> 1))) & 0xFFu;
                const int ls = (int)(((sl >> (4 * (j & 1))) & 0xFu) | (((sh >> (2 * j)) & 3u) << 4));
                ds = __half2float(__ushort_as_half((uint16_t)hd)) * (float)(ls - 32);
                const uint64_t q0 = ld64u(blk + 8 + 16 * j), q1 = ld64u(blk + 16 + 16 * j);
                const uint32_t qw[4] = { (uint32_t)q0, (uint32_t)(q0 >> 32), (uint32_t)q1, (uint32_t)(q1 >> 32) };
#pragma unroll
                for (int i = 0; i < 4; ++i) {      // low nibbles: values 4i..4i+3; high: 16 + 4i..
                    gg_iq4x4_bf(qw[i] & 0x0F0F0F0Fu, wv[2 * i], wv[2 * i + 1]);
                    gg_iq4x4_bf((qw[i] >> 4) & 0x0F0F0F0Fu, wv[8 + 2 * i], wv[8 + 2 * i + 1]);
                }
            }
            int xo = kb + 64 * (j >> 1);
            if constexpr (MAPPED) xo = cm(xo);
            xo += 32 * (j & 1);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4* xp = (const uint4*)(xr[m] + xo);
                float s0 = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 a = xp[i];
                    s0 = gg_dot2(wv[4 * i], a.x, s0); s0 = gg_dot2(wv[4 * i + 1], a.y, s0);
                    s0 = gg_dot2(wv[4 * i + 2], a.z, s0); s0 = gg_dot2(wv[4 * i + 3], a.w, s0);
                }
                acc[m] = __builtin_fmaf(ds, s0, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0 && m < M) {
            if constexpr (F32OUT) ((float*)Y)[(size_t)m * ldy + row] = v;
            else ((uint16_t*)Y)[(size_t)m * ldy + row] = gg_f2bf(v);
        }
    }
}

template <int T, bool F32OUT>
void dot_launch(const uint8_t* W, const uint16_t* A, void* Y, int M, int N, int K, int lda, int ldy,
                ColMap cm, hipStream_t st) {
    constexpr int R = 4;
    const dim3 grid((N + R - 1) / R), block(32 * R);
#define DL(MT_, MP_) hipLaunchKernelGGL((gguf_dot_kernel<T, MT_, R, F32OUT, MP_>), grid, block, 0, st, W, A, Y, \
                                        M, N, K, lda, ldy, cm)
    if (cm.nk) {
        if (M == 1) DL(1, true); else if (M == 2) DL(2, true); else DL(4, true);
    } else {
        if (M == 1) DL(1, false); else if (M == 2) DL(2, false); else DL(4, false);
    }
#undef DL
}

// The tiled GEMM: r4d_gemm_bf16_nt_tiled's body (128 x 128 block, 2 x 4 waves of 4 x 2 WMMA tiles,
// K in steps of 64, both tiles staged in LDS from registers filled a step ahead, blocks ordered in
// groups of eight activation bands so a weight tile is shared by the blocks in flight) with the
// weight tile decoded: a thread owns one 32-value group of one row a step, and decodes the step
// after the current one into registers behind the WMMAs. Measured without the step-ahead loads on
// the bf16 body this follows: 45% slower (experiments/tilelang). Loading the next step's encoded
// bytes before the WMMAs, to bring the lines in, was measured: no gain. Timed with no decode at
// all this body does 117 TFLOP/s at 2048 x 18432 x 2560 (the bf16 WMMA's sustained rate is 170).

// Group g of a block as 32 bf16 values (16 dwords), word-wise: four codes masked at once, a byte
// convert and one FMA a value, round-half-away into the high half (f2bf2). About four
// instructions a weight where the per-value form (gg_group) compiles to twelve; q8_0 and iq4_xs
// take that form.
__device__ __forceinline__ void gg_pack4(uint32_t v, float s, float c, uint32_t& o0, uint32_t& o1) {
    const float f0 = __builtin_fmaf(s, (float)(v & 0xFFu), c), f1 = __builtin_fmaf(s, (float)((v >> 8) & 0xFFu), c);
    const float f2 = __builtin_fmaf(s, (float)((v >> 16) & 0xFFu), c), f3 = __builtin_fmaf(s, (float)(v >> 24), c);
    o0 = f2bf2(f0, f1);
    o1 = f2bf2(f2, f3);
}

template <int T>
__device__ __forceinline__ void gg_group_bf(const uint8_t* blk, int g, r4d_u32x4* rw) {
    uint32_t o[16];
    if constexpr (T == R4D_GGUF_Q4_K || T == R4D_GGUF_Q5_K) {
        const uint4 hd = *(const uint4*)blk;
        const float d = __half2float(__ushort_as_half((uint16_t)hd.x));
        const float dmin = __half2float(__ushort_as_half((uint16_t)(hd.x >> 16)));
        const uint32_t sw[3] = { hd.y, hd.z, hd.w };
        int sc, mn;
        gg_scale_min(g, (const uint8_t*)sw, sc, mn);
        const float ds = d * (float)sc, ndm = -dmin * (float)mn;
        const uint4* qp = (const uint4*)(blk + (T == R4D_GGUF_Q4_K ? 16 : 48) + 32 * (g >> 1));
        const uint4 q0 = qp[0], q1 = qp[1];
        const uint32_t qw[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
        uint32_t hw[8] = {};
        if constexpr (T == R4D_GGUF_Q5_K) {
            const uint4 h0 = *(const uint4*)(blk + 16), h1 = *(const uint4*)(blk + 32);
            hw[0] = h0.x; hw[1] = h0.y; hw[2] = h0.z; hw[3] = h0.w;
            hw[4] = h1.x; hw[5] = h1.y; hw[6] = h1.z; hw[7] = h1.w;
        }
        const int sh = 4 * (g & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t v = (qw[i] >> sh) & 0x0F0F0F0Fu;
            if constexpr (T == R4D_GGUF_Q5_K) v |= ((hw[i] >> g) & 0x01010101u) << 4;
            gg_pack4(v, ds, ndm, o[2 * i], o[2 * i + 1]);
        }
    } else if constexpr (T == R4D_GGUF_Q6_K) {
        const int n = g >> 2, qq = g & 3;
        const uint8_t* ql = blk + 64 * n + (qq & 1) * 32;
        const uint8_t* qh = blk + 128 + 32 * n;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*)(blk + 208)));
        const uint32_t ss = *(const uint16_t*)(blk + 192 + 8 * n + 2 * qq);
        const float s0 = d * (float)(int8_t)ss, s1 = d * (float)(int8_t)(ss >> 8);
        const float c0 = -32.f * s0, c1 = -32.f * s1;
        const int sh = 4 * (qq >> 1), hs = 2 * qq;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint64_t l64 = ld64u(ql + 8 * i), h64 = ld64u(qh + 8 * i);
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t lw = (uint32_t)(l64 >> (32 * w)), hw = (uint32_t)(h64 >> (32 * w));
                const uint32_t v = ((lw >> sh) & 0x0F0F0F0Fu) | (((hw >> hs) & 0x03030303u) << 4);
                gg_pack4(v, i < 2 ? s0 : s1, i < 2 ? c0 : c1, o[4 * i + 2 * w], o[4 * i + 2 * w + 1]);
            }
        }
    } else {
        float w[32];
        gg_group<T>(blk, g, w);
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = f2bf2(w[2 * i], w[2 * i + 1]);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) rw[c] = r4d_u32x4{ o[4 * c], o[4 * c + 1], o[4 * c + 2], o[4 * c + 3] };
}

// WM x WN waves a block of TM x TN WMMA tiles each: BM = 16 TM WM activation rows, BN = 16 TN WN
// weight rows. The weight tile is 2 BN thread-tasks a step (the first 2 BN threads'), so the
// decode's share of a step falls as the tile is shared by more activation rows; a 4 x 4 tile a wave
// reads 8 fragments for 16 WMMAs where 4 x 2 reads 6 for 8 (LDS moves 64 bytes a clock a unit, and
// the 128 x 128 body spends as many clocks there as on its WMMAs). Reading the A fragments from
// global memory instead was measured: 70 to 79 TFLOP/s against 93 to 100.
template <int T, bool F32OUT, bool MAPPED, int TM, int TN, int WM, int WN, int BK>
__global__ __launch_bounds__(32 * WM * WN) void gguf_tiled_kernel(const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ A, void* __restrict__ Y, int M, int N, int K, int lda, int ldy,
        ColMap cm) {
    constexpr int NT = 32 * WM * WN, BM = WM * TM * 16, BN = WN * TN * 16;
    constexpr int CPR = BK / 8, NG = BK / 32, PITCH = BK + 8;   // chunks a row, groups a step
    constexpr int AL = BM * CPR / NT;               // 16-byte activation chunks a thread
    static_assert(BM * CPR % NT == 0 && NG * BN <= NT, "whole chunks a thread; a decode task a thread at most");
    __shared__ __attribute__((aligned(16))) unsigned short sAW[(BM + BN) * PITCH];
    unsigned short* const sA = sAW;
    unsigned short* const sW = sAW + BM * PITCH;
    constexpr int QB = r4d_gguf_qb(T), BB = r4d_gguf_bb(T), GPB = QB / 32;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / WN, wn = wave % WN;
    // block order: groups of activation bands, M fastest inside a group (see the bf16 body)
    constexpr unsigned kGroupM = 1024 / BM;
    const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned first = lin / per * kGroupM, rr = lin % per;
    const unsigned gm = min(gridDim.y - first, kGroupM);
    const int m0 = (int)(first + rr % gm) * BM, n0 = (int)(rr / gm) * BN;
    const int nb = K / QB, nk = K / BK;

    // activation staging: chunk c = tid + NT i is row c / CPR, elements (c % CPR) * 8
    const uint16_t* arow[AL];
    unsigned short* adst[AL];
    int ae[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + NT * i, r = c / CPR;
        ae[i] = (c % CPR) * 8;
        const int gr = m0 + r < M ? m0 + r : M - 1;
        arow[i] = A + (size_t)gr * lda;
        adst[i] = sA + r * PITCH + ae[i];
    }
    // weight staging: thread t < NG BN decodes row t / NG, group t % NG of the step's NG
    const bool wdo = tid < NG * BN;
    const int wrow = wdo ? tid / NG : 0, wgi = tid % NG;
    const int gn = n0 + wrow < N ? n0 + wrow : N - 1;
    const uint8_t* wbase = W + (size_t)gn * nb * BB;
    unsigned short* const wdst = sW + wrow * PITCH + 32 * wgi;

    const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * PITCH + 4 * (lane >> 4);
    const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * PITCH + 4 * (lane >> 4);

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int jn = 0; jn < TN; ++jn) acc[i][jn] = (v8f)(0.f);

    auto aload = [&](int kt, r4d_u32x4* ra) {
        int xo = kt * BK;
        if constexpr (MAPPED) xo = cm(xo & ~63) + (xo & 63);   // a head is whole 64-chunks
#pragma unroll
        for (int i = 0; i < AL; ++i) ra[i] = *(const r4d_u32x4*)(arow[i] + xo + ae[i]);
    };
    auto wdecode = [&](int kt, r4d_u32x4* rw) {
        const int g = NG * kt + wgi;
        gg_group_bf<T>(wbase + (size_t)(g / GPB) * BB, g % GPB, rw);
    };

    r4d_u32x4 ra[AL], rw[4];
    aload(0, ra);
    if (wdo) wdecode(0, rw);
    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();                              // the previous tile's fragments are all read
#pragma unroll
        for (int i = 0; i < AL; ++i) *(r4d_u32x4*)adst[i] = ra[i];
        if (wdo) {
#pragma unroll
            for (int c = 0; c < 4; ++c) *(r4d_u32x4*)(wdst + 8 * c) = rw[c];
        }
        __syncthreads();
        const bool more = kt + 1 < nk;
        if (more) aload(kt + 1, ra);
#pragma unroll
        for (int st = 0; st < BK / 16; ++st) {
            if constexpr (TN > 2) {
                // one A fragment live at a time: 16 accumulators leave no room for all eight
                v8bf bf[TN];
#pragma unroll
                for (int jn = 0; jn < TN; ++jn) bf[jn] = fragP(fw + jn * 16 * PITCH + st * 16);
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const v8bf af = fragP(fa + i * 16 * PITCH + st * 16);
#pragma unroll
                    for (int jn = 0; jn < TN; ++jn) acc[i][jn] = mma(af, bf[jn], acc[i][jn]);
                }
            } else {
                v8bf af[TM], bf[TN];
#pragma unroll
                for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * PITCH + st * 16);
#pragma unroll
                for (int jn = 0; jn < TN; ++jn) bf[jn] = fragP(fw + jn * 16 * PITCH + st * 16);
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int jn = 0; jn < TN; ++jn) acc[i][jn] = mma(af[i], bf[jn], acc[i][jn]);
                __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);    /* DS reads */
                __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);    /* WMMA */
            }
        }
        if (more && wdo) wdecode(kt + 1, rw);
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int jn = 0; jn < TN; ++jn) {
            const int n = n0 + (wn * TN + jn) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16 + 8 * (lane >> 4);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + e;
                if (n < N && m < M) {
                    if constexpr (F32OUT) ((float*)Y)[(size_t)m * ldy + n] = acc[i][jn][e];
                    else ((uint16_t*)Y)[(size_t)m * ldy + n] = gg_f2bf(acc[i][jn][e]);
                }
            }
        }
}

// A token's row of the table, decoded: one block per token, a thread per group.
template <int T>
__global__ __launch_bounds__(256) void gguf_embed_kernel(const int32_t* __restrict__ tok,
        const uint8_t* __restrict__ W, uint16_t* __restrict__ X, int n_embd, int n_vocab, int voff,
        int ldx) {
    constexpr int QB = r4d_gguf_qb(T), BB = r4d_gguf_bb(T), GPB = QB / 32;
    const int m = blockIdx.x;
    const int id = tok[m] - voff;
    uint16_t* xr = X + (size_t)m * ldx;
    const int ng = n_embd / 32;
    if (id < 0 || id >= n_vocab) {
        for (int i = threadIdx.x; i < n_embd; i += 256) xr[i] = 0;
        return;
    }
    const uint8_t* wr = W + (size_t)id * (n_embd / QB) * BB;
    for (int g = threadIdx.x; g < ng; g += 256) {
        float w[32];
        gg_group<T>(wr + (size_t)(g / GPB) * BB, g % GPB, w);
#pragma unroll
        for (int l = 0; l < 32; ++l) xr[32 * g + l] = gg_f2bf(w[l]);
    }
}

template <int T>
int gemm_launch(const uint8_t* W, const uint16_t* A, void* Y, bool f32, int M, int N, int K, int lda,
                int ldy, ColMap cm, hipStream_t st) {
    constexpr int R = 4;
    constexpr bool kq = true;   // every type has the exact-code kernels (K a multiple of 256)
    if (kq && M <= 64 && K % 256 == 0 && (cm.nk == 0 || cm.hd % 64 == 0) && !getenv("R4D_GGUF_NO_SKINNY")) {
        static const int dot_max = getenv("R4D_GGUF_DOT_MAX") ? atoi(getenv("R4D_GGUF_DOT_MAX")) : 2;
        if constexpr (kq) {
            if (M <= dot_max) {
                if (f32) dot_launch<T, true>(W, A, Y, M, N, K, lda, ldy, cm, st);
                else dot_launch<T, false>(W, A, Y, M, N, K, lda, ldy, cm, st);
            } else {
                if (f32) skinny_launch<T, true>(W, A, Y, M, N, K, lda, ldy, cm, st);
                else skinny_launch<T, false>(W, A, Y, M, N, K, lda, ldy, cm, st);
            }
        }
    } else if (M <= 8) {
        const dim3 grid((N + R - 1) / R), block(32 * R);
#define GV(MT)                                                                                     \
        do {                                                                                       \
            if (f32) hipLaunchKernelGGL((gguf_gemv_kernel<T, MT, R, true>), grid, block, 0, st, W, A, \
                                        Y, M, N, K, lda, ldy, cm);                                 \
            else hipLaunchKernelGGL((gguf_gemv_kernel<T, MT, R, false>), grid, block, 0, st, W, A, Y, \
                                    M, N, K, lda, ldy, cm);                                        \
        } while (0)
        if (M == 1) GV(1);
        else if (M <= 2) GV(2);
        else if (M <= 4) GV(4);
        else GV(8);
#undef GV
    } else {
        // block shape, R4D_GGUF_TILE: 0 = 2 x 4 waves of 4 x 2 tiles (128 x 128), 3 = 4 x 2 waves of
        // 4 x 4 tiles (256 x 128), 4 = 2 x 2 waves of 2 x 2 (64 x 64); K steps of 64. Measured and
        // not kept: K steps of 32 (shape 3: 89 TFLOP/s against 103, the barriers cost more than the
        // decode they amortise), and with them a 512 x 128 block (93; at 64 its tiles pass the 64 KiB
        // of LDS a block may hold).
        // Default: 3 once its grid is 96 blocks (it needs the card full: at 2560 weight rows and
        // 1024 activation rows, 80 blocks, it does 86 TFLOP/s where shape 0 does 90; at 2048 rows
        // 104 against 93), else 0. 1 and 2 were measured and lose to one of those everywhere.
        static const int env_shape = getenv("R4D_GGUF_TILE") ? atoi(getenv("R4D_GGUF_TILE")) : -1;
        // 4 below 41 blocks of 128 x 128 (2560 weight rows at 128 or 256 activation rows: 43 and
        // 62 TFLOP/s against 37 and 56); it loses everywhere else.
        const long long g3 = ((N + 127ll) / 128) * ((M + 255ll) / 256);
        const long long g0 = ((N + 127ll) / 128) * ((M + 127ll) / 128);
        const int shape = env_shape >= 0 ? env_shape : g3 >= 96 ? 3 : g0 <= 40 ? 4 : 0;
#define TL(F_, MP_, TM_, TN_, WM_, WN_, BK_)                                                     \
        hipLaunchKernelGGL((gguf_tiled_kernel<T, F_, MP_, TM_, TN_, WM_, WN_, BK_>),                 \
        dim3((N + 16 * TN_ * WN_ - 1) / (16 * TN_ * WN_), (M + 16 * TM_ * WM_ - 1) / (16 * TM_ * WM_)), \
        dim3(32 * WM_ * WN_), 0, st, W, A, Y, M, N, K, lda, ldy, cm)
#define TS(TM_, TN_, WM_, WN_, BK_) do {                                                         \
            if (cm.nk) { if (f32) TL(true, true, TM_, TN_, WM_, WN_, BK_); else TL(false, true, TM_, TN_, WM_, WN_, BK_); } \
            else { if (f32) TL(true, false, TM_, TN_, WM_, WN_, BK_); else TL(false, false, TM_, TN_, WM_, WN_, BK_); }     \
        } while (0)
        if (shape == 3) TS(4, 4, 4, 2, 64);
        else if (shape == 4) TS(2, 2, 2, 2, 64);
        else TS(4, 2, 2, 4, 64);
#undef TS
#undef TL
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

}  // namespace

// The weight operand is the stored blocks. The engine hands it as the logical [N][K] view of its
// layout (whose bytes the layout hook sized: q8_0's 8.5 bits a weight are more bytes than N * K
// elements); a caller with a flat byte tensor must hold the blocks' bytes.
static bool gg_weight_fits(const RadTensor* w, long long N, long long K, int t) {
    if (w->rank == 2 && w->shape[0] == N && w->shape[1] == K) return true;
    return r4d_numel(w) >= N * r4d_gguf_row_bytes(t, K);
}

// ============================================================== the plugin ABI entry points

enum { GG_A = 0, GG_B, GG_Y };

extern "C" int r4d_rad_gemm_gguf(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, GG_A);
    const RadTensor* w = r4d_opt(a, GG_B);
    const RadTensor* y = r4d_opt(a, GG_Y);
    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    const int t = r4d_gguf_type(r4d_gets(a, "dtype"));
    if (t < 0) return R4D_NO(RAD_E_DTYPE);
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    if (N <= 0 || K <= 0 || K % r4d_gguf_qb(t) || K % 64) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long lda = r4d_rows_pitch(x, K, &M), ldy = r4d_rows_pitch(y, N, &My);
    if (lda < 0 || ldy < 0 || lda % 8) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);
    if (!gg_weight_fits(w, N, K, t)) return R4D_NO(RAD_E_SHAPE);
    ColMap cm;
    cm.nk = (int)r4d_geti_or(a, "a_heads_k", 0);
    if (cm.nk) {
        cm.vpk = (int)r4d_geti_or(a, "a_heads_vpk", 1);
        cm.hd = (int)r4d_geti_or(a, "a_head_dim", 0);
        if (cm.vpk < 1 || cm.hd <= 0 || cm.hd % 64 || (long long)cm.nk * cm.vpk * cm.hd != K)
            return R4D_NO(RAD_E_SHAPE);
    }
    const uint8_t* W = (const uint8_t*)r4d_addr(w);
    const uint16_t* A = (const uint16_t*)r4d_addr(x);
    void* Y = (void*)r4d_addr(y);
    const bool f32 = y->dtype == RAD_F32;
    hipStream_t st = (hipStream_t)(uintptr_t)s;
    int rc = -1;
    switch (t) {
        case R4D_GGUF_Q4_K:   rc = gemm_launch<R4D_GGUF_Q4_K>(W, A, Y, f32, (int)M, (int)N, (int)K, (int)lda, (int)ldy, cm, st); break;
        case R4D_GGUF_Q5_K:   rc = gemm_launch<R4D_GGUF_Q5_K>(W, A, Y, f32, (int)M, (int)N, (int)K, (int)lda, (int)ldy, cm, st); break;
        case R4D_GGUF_Q6_K:   rc = gemm_launch<R4D_GGUF_Q6_K>(W, A, Y, f32, (int)M, (int)N, (int)K, (int)lda, (int)ldy, cm, st); break;
        case R4D_GGUF_Q8_0:   rc = gemm_launch<R4D_GGUF_Q8_0>(W, A, Y, f32, (int)M, (int)N, (int)K, (int)lda, (int)ldy, cm, st); break;
        case R4D_GGUF_IQ4_XS: rc = gemm_launch<R4D_GGUF_IQ4_XS>(W, A, Y, f32, (int)M, (int)N, (int)K, (int)lda, (int)ldy, cm, st); break;
    }
    return rc == 0 ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

enum { GE_TOK = 0, GE_W, GE_X };

extern "C" int r4d_rad_embed_gguf(const RadArgs* a, RadStream s) {
    const RadTensor* tok = r4d_opt(a, GE_TOK);
    const RadTensor* w = r4d_opt(a, GE_W);
    const RadTensor* x = r4d_opt(a, GE_X);
    if (!tok || !w || !x) return R4D_NO(RAD_E_INVAL);
    if (tok->dtype != RAD_I32 || x->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const int t = r4d_gguf_type(r4d_gets(a, "dtype"));
    if (t < 0) return R4D_NO(RAD_E_DTYPE);
    const long long n_embd = r4d_geti_or(a, "n_embd", 0), n_vocab = r4d_geti_or(a, "n_vocab", 0);
    const long long voff = r4d_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0 || n_embd % r4d_gguf_qb(t) || voff < 0) return R4D_NO(RAD_E_SHAPE);
    if (!gg_weight_fits(w, n_vocab, n_embd, t)) return R4D_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long ldx = r4d_rows_pitch(x, n_embd, &M);
    if (ldx < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || r4d_numel(tok) < M) return R4D_NO(RAD_E_SHAPE);
    hipStream_t st = (hipStream_t)(uintptr_t)s;
    const int32_t* T = (const int32_t*)r4d_addr(tok);
    const uint8_t* W = (const uint8_t*)r4d_addr(w);
    uint16_t* X = (uint16_t*)r4d_addr(x);
#define EL(TY) hipLaunchKernelGGL((gguf_embed_kernel<TY>), dim3((uint32_t)M), dim3(256), 0, st, T, W, X, \
                                  (int)n_embd, (int)n_vocab, (int)voff, (int)ldx)
    switch (t) {
        case R4D_GGUF_Q4_K: EL(R4D_GGUF_Q4_K); break;
        case R4D_GGUF_Q5_K: EL(R4D_GGUF_Q5_K); break;
        case R4D_GGUF_Q6_K: EL(R4D_GGUF_Q6_K); break;
        case R4D_GGUF_Q8_0: EL(R4D_GGUF_Q8_0); break;
        case R4D_GGUF_IQ4_XS: EL(R4D_GGUF_IQ4_XS); break;
    }
#undef EL
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}
