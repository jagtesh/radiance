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

// The tiled GEMM: r4d_gemm_bf16_nt_tiled's 128 x 128 block (2 x 4 waves of 4 x 2 WMMA tiles) with
// the weight tile decoded into LDS.
constexpr int GT_BK = 64, GT_PITCH = GT_BK + 8, GT_TM = 4, GT_TN = 2, GT_BM = 128, GT_BN = 128;

template <int T, bool F32OUT>
__global__ __launch_bounds__(256) void gguf_tiled_kernel(const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ A, void* __restrict__ Y, int M, int N, int K, int lda, int ldy,
        ColMap cm) {
    __shared__ __attribute__((aligned(16))) unsigned short sA[GT_BM * GT_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[GT_BN * GT_PITCH];
    constexpr int QB = r4d_gguf_qb(T), BB = r4d_gguf_bb(T), GPB = QB / 32;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / 4, wn = wave % 4;
    const int m0 = blockIdx.y * GT_BM, n0 = blockIdx.x * GT_BN;
    const int nb = K / QB;

    v8f acc[GT_TM][GT_TN];
#pragma unroll
    for (int i = 0; i < GT_TM; ++i)
#pragma unroll
        for (int j = 0; j < GT_TN; ++j) acc[i][j] = (v8f)(0.f);
    const unsigned short* fa = sA + (wm * GT_TM * 16 + (lane & 15)) * GT_PITCH + 4 * (lane >> 4);
    const unsigned short* fw = sW + (wn * GT_TN * 16 + (lane & 15)) * GT_PITCH + 4 * (lane >> 4);

    // weight staging: thread t decodes row (t >> 1), group (t & 1) of the step's two groups
    const int wrow = tid >> 1, wgi = tid & 1;
    const int gn = n0 + wrow < N ? n0 + wrow : N - 1;
    const uint8_t* wbase = W + (size_t)gn * nb * BB;

    for (int k0 = 0; k0 < K; k0 += GT_BK) {
        __syncthreads();
        // activation: 128 rows x 64 = 1024 16-byte chunks, four a thread
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + 256 * i, r = c >> 3, e = (c & 7) * 8;
            const int gr = m0 + r < M ? m0 + r : M - 1;
            *(r4d_u32x4*)(sA + r * GT_PITCH + e) = *(const r4d_u32x4*)(A + (size_t)gr * lda + cm(k0 + e));
        }
        {
            const int g = (k0 >> 5) + wgi;
            float w[32];
            gg_group<T>(wbase + (size_t)(g / GPB) * BB, g % GPB, w);
            unsigned short* dst = sW + wrow * GT_PITCH + 32 * wgi;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t o[4];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    o[k] = (uint32_t)gg_f2bf(w[8 * c + 2 * k]) | ((uint32_t)gg_f2bf(w[8 * c + 2 * k + 1]) << 16);
                *(r4d_u32x4*)(dst + 8 * c) = r4d_u32x4{ o[0], o[1], o[2], o[3] };
            }
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < GT_BK / 16; ++s) {
            v8bf af[GT_TM], bf[GT_TN];
#pragma unroll
            for (int i = 0; i < GT_TM; ++i) af[i] = fragP(fa + i * 16 * GT_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < GT_TN; ++j) bf[j] = fragP(fw + j * 16 * GT_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < GT_TM; ++i)
#pragma unroll
                for (int j = 0; j < GT_TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < GT_TM; ++i)
#pragma unroll
        for (int j = 0; j < GT_TN; ++j) {
            const int n = n0 + (wn * GT_TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * GT_TM + i) * 16 + 8 * (lane >> 4);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + e;
                if (n < N && m < M) {
                    if constexpr (F32OUT) ((float*)Y)[(size_t)m * ldy + n] = acc[i][j][e];
                    else ((uint16_t*)Y)[(size_t)m * ldy + n] = gg_f2bf(acc[i][j][e]);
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
    if (M <= 8) {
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
        const dim3 grid((N + GT_BN - 1) / GT_BN, (M + GT_BM - 1) / GT_BM), block(256);
        if (f32) hipLaunchKernelGGL((gguf_tiled_kernel<T, true>), grid, block, 0, st, W, A, Y, M, N, K, lda, ldy, cm);
        else hipLaunchKernelGGL((gguf_tiled_kernel<T, false>), grid, block, 0, st, W, A, Y, M, N, K, lda, ldy, cm);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

}  // namespace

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
    if (r4d_numel(w) < N * r4d_gguf_row_bytes(t, K)) return R4D_NO(RAD_E_SHAPE);
    ColMap cm;
    cm.nk = (int)r4d_geti_or(a, "a_heads_k", 0);
    if (cm.nk) {
        cm.vpk = (int)r4d_geti_or(a, "a_heads_vpk", 1);
        cm.hd = (int)r4d_geti_or(a, "a_head_dim", 0);
        if (cm.vpk < 1 || cm.hd <= 0 || cm.hd % 32 || (long long)cm.nk * cm.vpk * cm.hd != K)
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
    if (r4d_numel(w) < n_vocab * r4d_gguf_row_bytes(t, n_embd)) return R4D_NO(RAD_E_SHAPE);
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
