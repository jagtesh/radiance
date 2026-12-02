/* lq_paro_gpu.hip -- ParoQuant's transform fit and AutoRound's descent on the card (lq_gpu.h,
 * paro_gpu and autoround_gpu).
 *
 * Both spend their time in D . H: stage one in R x K x K products a step (R the sampled rows),
 * AutoRound in N x K x K a step, which on the host is hours for a 27B trunk. Here every step runs on
 * the card: the products are rocBLAS f32 GEMMs, and the rest of a step (the transform and its
 * inverse, the fake quantisation, the backward pass through the rotations, Adam, AutoRound's
 * forward, sign step and best-row bookkeeping) are kernels doing the host loop's arithmetic in the
 * host's order, in f32 without contraction. The tables, the best parameters and the transformed
 * weight come back to the host, which writes the planes with its own code (lq_paro.cpp,
 * lq_autoround.cpp), so the stored encoding is the one the host path writes.
 *
 * Not bit for bit: the GEMMs sum in rocBLAS's order, not mat_hess's, and cosf/sinf are the
 * device's. Both descents follow the sign of gradients built from those sums, so a gradient near
 * zero can step the other way and the trajectories part; the result is a different local optimum
 * of equal quality, not a different method (quant_paro_gpu_test bounds the output error against
 * the host's). Given its inputs a run is repeatable: every sum here is in a fixed order.
 *
 * Stage one's grids: integer codes (symmetric or with a zero) or float codes of up to 8 bits, one
 * scale level, scale blocks of one row, rule absmax or mx. Others (a codebook, a second level,
 * rule=search, 16- and 32-bit codes) answer RAD_E_UNSUPPORTED and the host fits them. AutoRound's
 * grids are its own (autoround_refusal).
 *
 * One call at a time per process, on the first card named: a call holds a few GB (the weight, its
 * Hessian, and AutoRound's state for a block of rows) and saturates the card by itself.
 */
#include "lq_gpu.h"
#include "lq_autoround.h"
#include "lq_common.h"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#pragma clang fp contract(off)

namespace lq {

namespace {

/* ------------------------------------------------------------------ number formats, device side */

__device__ inline uint16_t d_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ inline float d_bf16_to_f32(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

__device__ inline uint16_t d_f32_to_f16(float f) {
    const uint32_t x = __float_as_uint(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t v = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        uint32_t out = v;
        if (rem > half || (rem == half && (v & 1u))) ++out;
        return (uint16_t)(sign | out);
    }
    uint32_t v = ((uint32_t)exp << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (v & 1u))) ++v;
    return (uint16_t)(sign | v);
}
__device__ inline float d_f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) {
        const float v = (float)m * 0x1p-24f;
        return s ? -v : v;
    }
    if (e == 31) return __uint_as_float(s | 0x7F800000u | (m << 13));
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}

__device__ inline uint8_t d_f32_to_e4m3(float f) {
    const uint32_t bits = __float_as_uint(f);
    const uint32_t sign = (bits >> 24) & 0x80u;
    float a = fabsf(f);
    if (!(a > 0.0f)) return (uint8_t)sign;
    if (a > 448.0f) a = 448.0f;
    if (a >= 0x1p-6f) {
        const uint32_t u = __float_as_uint(a);
        int e = (int)((u >> 23) & 0xFFu) - 127;
        uint32_t mm = (u & 0x7FFFFFu) >> 20;
        const uint32_t rem = u & 0xFFFFFu, half = 1u << 19;
        if (rem > half || (rem == half && (mm & 1u))) { if (++mm == 8u) { mm = 0; ++e; } }
        if (e > 8) { e = 8; mm = 7; }
        return (uint8_t)(sign | ((uint32_t)(e + 7) << 3) | mm);
    }
    const float scaled = a * 512.0f;
    uint32_t m = (uint32_t)(scaled + 0.5f);
    if ((float)m - scaled == 0.5f && (m & 1u)) --m;
    if (m > 7u) return (uint8_t)(sign | (1u << 3));
    return (uint8_t)(sign | m);
}
__device__ inline float d_e4m3_to_f32(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    float v;
    if (e == 0) v = (float)m * 0x1p-9f;
    else if (e == 15 && m == 7) v = __uint_as_float(0x7FC00000u);
    else v = ldexpf(1.0f + (float)m * 0.125f, e - 7);
    return (b & 0x80) ? -v : v;
}

__device__ inline float d_round_to(uint32_t dt, float v) {
    switch (dt) {
        case RAD_BF16:   return d_bf16_to_f32(d_f32_to_bf16(v));
        case RAD_F16:    return d_f16_to_f32(d_f32_to_f16(v));
        case RAD_F8E4M3: return d_e4m3_to_f32(d_f32_to_e4m3(v));
        default:         return v;
    }
}
__device__ inline float d_tiny_of(uint32_t dt) {
    switch (dt) {
        case RAD_F16:    return 0x1p-24f;
        case RAD_F8E4M3: return 0x1p-9f;
        case RAD_BF16:   return 0x1p-133f;
        default:         return 0x1p-149f;
    }
}
__device__ inline float d_round_nz(uint32_t dt, float v) {
    float r = d_round_to(dt, v);
    if (r == 0.0f || !isfinite(r)) r = copysignf(d_tiny_of(dt), v == 0.0f ? 1.0f : v);
    return r;
}

__device__ inline int d_round_away(float v) { return (int)(v < 0.0f ? v - 0.5f : v + 0.5f); }
__device__ inline int d_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

__device__ inline int d_e2m1(float v) {
    const float k[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const int sign = (v < 0.0f) ? 8 : 0;
    const float a = v < 0.0f ? -v : v;
    int best = 0;
    float bd = -1.0f;
    for (int i = 0; i < 8; ++i) {
        const float d = a > k[i] ? a - k[i] : k[i] - a;
        if (bd < 0.0f || d < bd || (d == bd && (i & 1) == 0)) { bd = d; best = i; }
    }
    return sign | best;
}

/* ------------------------------------------------------------------ stage one's grid */

/* The grid as the fake quantisation needs it: lq_grid.cpp's non-general path for one-row blocks. */
struct DGrid {
    int is_float = 0, asym = 0, mx = 0, emax = 0, qmin = 0, qmax = 0, ncodes = 0;
    uint32_t codes = 0, scale_dt = 0;
    float fmax = 0.0f;
    int64_t bc = 0;
    const float* fval = nullptr;   /* a float code's values, [ncodes], NaN where not finite */
};

struct DBlock { float s, inv; int zero; };

/* grid_block_scale over one block of one row (resid 1: paroquant takes no transform=). */
__device__ DBlock d_block(const DGrid& g, const float* v, int64_t n) {
    DBlock b{ 1.0f, 1.0f, 0 };
    if (g.asym) {
        float lo = v[0], hi = v[0];
        for (int64_t c = 1; c < n; ++c) {
            if (v[c] < lo) lo = v[c];
            if (v[c] > hi) hi = v[c];
        }
        if (lo > 0.0f) lo = 0.0f;
        if (hi < 0.0f) hi = 0.0f;
        float s = (hi - lo) / (float)g.qmax;
        if (!(s > 0.0f)) s = 1e-12f;
        b.s = d_round_to(g.scale_dt, s);
        b.inv = 1.0f / b.s;
        b.zero = d_clampi((int)(-lo / b.s + 0.5f), 0, g.qmax);
        return b;
    }
    float amax = 0.0f;
    for (int64_t c = 0; c < n; ++c) {
        const float a = v[c] < 0.0f ? -v[c] : v[c];
        if (a > amax) amax = a;
    }
    if (g.mx) {
        int exp = -127;
        if (amax > 0.0f) exp = (int)((__float_as_uint(amax) >> 23) & 0xFFu) - 127 - g.emax;
        const int e8 = d_clampi(exp + 127, 0, 254);
        b.inv = __uint_as_float((uint32_t)d_clampi(254 - e8, 1, 254) << 23);
        b.s = e8 == 0 ? 0x1p-127f : __uint_as_float((uint32_t)e8 << 23);
        return b;
    }
    if (g.is_float) {
        float s = 1.0f;
        if (amax > 0.0f) s = g.scale_dt == RAD_F32 ? amax / g.fmax : amax * (1.0f / g.fmax);
        b.s = d_round_to(g.scale_dt, s);
    } else {
        float s = amax / (float)g.qmax;
        if (!(s > 0.0f)) s = 1e-12f;
        b.s = d_round_to(g.scale_dt, s);
    }
    b.inv = 1.0f / b.s;
    return b;
}

/* grid_decode(grid_code(v)): the value a reader sees. */
__device__ inline float d_fake(const DGrid& g, const DBlock& b, float v) {
    const float x = v * b.inv;
    if (g.is_float) {
        int code;
        if (g.codes == RAD_F8E4M3) code = d_f32_to_e4m3(x);
        else if (g.codes == RAD_FP4E2M1) code = d_e2m1(x);
        else {                                       /* f32_to_small_float */
            code = 0;
            float bd = -1.0f;
            for (int c = 0; c < g.ncodes; ++c) {
                const float y = g.fval[c];
                if (isnan(y)) continue;
                const float d = fabsf(y - x);
                if (bd < 0.0f || d < bd || (d == bd && (c & 1) == 0)) { bd = d; code = c; }
            }
        }
        return g.fval[code] * b.s;
    }
    if (g.asym) return (float)(d_clampi(d_round_away(x) + b.zero, g.qmin, g.qmax) - b.zero) * b.s;
    return (float)d_clampi(d_round_away(x), g.qmin, g.qmax) * b.s;
}

/* The product D . H as its consumers read it (Prod, below): G'[r][k] rs[r] c[k] from the matrix
 * cores, or G itself from sgemm (rs null). */
__device__ inline float g_at(const float* G, const float* rs, const float* cc, int64_t r, int64_t K,
                             int64_t k) {
    return rs ? G[r * K + k] * (rs[r] * cc[k]) : G[r * K + k];
}

/* ------------------------------------------------------------------ the transform */


struct DRot {
    int S;
    int64_t K, gr;
    const int32_t* pairs;   /* [S x K] */
    const float* cs;        /* [S x K/2] cos and sin of the angles */
    const float* sn;
    const float* scale;     /* [K] */
};

__global__ void k_trig(const float* angle, float* cs, float* sn, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    cs[i] = cosf(angle[i]);
    sn[i] = sinf(angle[i]);
}

/* Row i of a step's sample: the next `take` rows from `start`, wrapping, in ascending order (the
 * host's sorted row units, one row a unit). With take 0 the rows are the identity. */
__device__ inline int64_t sample_row(int64_t i, int64_t start, int64_t take, int64_t N) {
    if (take == 0) return i;
    const int64_t nw = start + take > N ? start + take - N : 0;
    return i < nw ? i : start + (i - nw);
}

/* The rotations of one tile of a row in LDS: thread p takes pair p of each stage, a barrier
 * between stages (a stage's pairs are disjoint). `x` is the tile, t0 its first column. */
__device__ inline void lds_forward(float* x, const DRot& t, int64_t t0) {
    const int64_t p = t0 / 2 + threadIdx.x;
    for (int st = 0; st < t.S; ++st) {
        const int32_t a = t.pairs[st * t.K + 2 * p] - (int32_t)t0;
        const int32_t b = t.pairs[st * t.K + 2 * p + 1] - (int32_t)t0;
        const float c = t.cs[st * (t.K / 2) + p], sn = t.sn[st * (t.K / 2) + p];
        const float xa = x[a], xb = x[b];
        x[a] = xa * c + xb * sn;
        x[b] = xb * c - xa * sn;
        __syncthreads();
    }
}
/* Inverse stage s on x0 into x1 (x1 may be x0: a thread reads its own pair before writing it). */
__device__ inline void lds_inverse_stage(const float* x0, float* x1, const DRot& t, int64_t t0, int s) {
    const int64_t p = t0 / 2 + threadIdx.x;
    const int32_t a = t.pairs[s * t.K + 2 * p] - (int32_t)t0;
    const int32_t b = t.pairs[s * t.K + 2 * p + 1] - (int32_t)t0;
    const float c = t.cs[s * (t.K / 2) + p], sn = t.sn[s * (t.K / 2) + p];
    const float ya = x0[a], yb = x0[b];
    x1[a] = c * ya - sn * yb;
    x1[b] = sn * ya + c * yb;
}

/* dst[r] = src[r] . D . G_1 ... G_S over the tile, a block of tile/2 threads per (row, tile);
 * in place is safe. */
__global__ void k_fwd(const float* src, float* dst, DRot t, int64_t tile) {
    extern __shared__ float sm[];
    const int64_t r = blockIdx.x, t0 = (int64_t)blockIdx.y * tile;
    const float* s = src + r * t.K + t0;
    for (int64_t c = threadIdx.x; c < tile; c += blockDim.x) sm[c] = s[c] * t.scale[t0 + c];
    __syncthreads();
    lds_forward(sm, t, t0);
    for (int64_t c = threadIdx.x; c < tile; c += blockDim.x) dst[r * t.K + t0 + c] = sm[c];
}

/* Stage one's forward, a block per (sampled row, tile): v = w . T, E = fake(v) - v, then D =
 * E . T^-1 for the product. E is kept for the backward pass, which redoes the inverse. */
__global__ void k_s1_fwd(const float* w, float* E, float* D, DRot t, DGrid g, int64_t tile,
                         int64_t start, int64_t take, int64_t N) {
    extern __shared__ float sm[];
    const int64_t nbt = tile / g.bc;
    float* x = sm;
    float* bs_s = x + tile;
    float* bs_i = bs_s + nbt;
    int* bs_z = (int*)(bs_i + nbt);
    const int64_t r = blockIdx.x, t0 = (int64_t)blockIdx.y * tile, K = t.K;
    const float* s = w + sample_row(r, start, take, N) * K + t0;
    for (int64_t c = threadIdx.x; c < tile; c += blockDim.x) x[c] = s[c] * t.scale[t0 + c];
    __syncthreads();
    lds_forward(x, t, t0);
    for (int64_t j = threadIdx.x; j < nbt; j += blockDim.x) {
        const DBlock b = d_block(g, x + j * g.bc, g.bc);
        bs_s[j] = b.s;
        bs_i[j] = b.inv;
        bs_z[j] = b.zero;
    }
    __syncthreads();
    for (int64_t c = threadIdx.x; c < tile; c += blockDim.x) {
        const int64_t j = c / g.bc;
        const DBlock b{ bs_s[j], bs_i[j], bs_z[j] };
        const float e = d_fake(g, b, x[c]) - x[c];
        x[c] = e;
        E[r * K + t0 + c] = e;
    }
    __syncthreads();
    for (int k = 1; k <= t.S; ++k) {
        lds_inverse_stage(x, x, t, t0, t.S - k);
        __syncthreads();
    }
    for (int64_t c = threadIdx.x; c < tile; c += blockDim.x) D[r * K + t0 + c] = x[c] / t.scale[t0 + c];
}

/* Stage one's backward pass (lq_paro.cpp's), a block of gr/2 threads per (rotation group, chunk
 * of rows): the inverse redone from E with every stage kept in LDS, then the gradients back
 * through it, each thread owning one pair a stage and two scales, summed over the chunk's rows
 * in row order in double. G is the product as g_at reads it. */
__global__ void k_s1_bwd(const float* E, const float* G, const float* rs, const float* cc,
                         double* partial, int64_t R, int64_t rc, DRot t) {
    extern __shared__ float sm[];
    const int64_t gr = t.gr, K = t.K, g0 = (int64_t)blockIdx.x * gr;
    const int S = t.S;
    float* ys = sm;                                   /* [(S+1) x gr] */
    float* gg = ys + (S + 1) * gr;                    /* [gr] */
    const int tid = threadIdx.x, half = (int)(gr / 2);
    double* accA = (double*)(gg + gr) + tid;          /* [S x half], this thread's at stride half */
    double acc0 = 0.0, acc1 = 0.0;
    for (int s = 0; s < S; ++s) accA[s * half] = 0.0;
    const int64_t r0 = (int64_t)blockIdx.y * rc, r1 = r0 + rc < R ? r0 + rc : R;
    for (int64_t r = r0; r < r1; ++r) {
        for (int64_t c = tid; c < gr; c += half) ys[c] = E[r * K + g0 + c];
        __syncthreads();
        for (int k = 1; k <= S; ++k) {
            lds_inverse_stage(ys + (k - 1) * gr, ys + k * gr, t, g0, S - k);
            __syncthreads();
        }
        for (int e = 0; e < 2; ++e) {
            const int64_t c = tid + e * half;
            const float sc = t.scale[g0 + c];
            const float gk = 2.0f * g_at(G, rs, cc, r, K, g0 + c);
            const float d = ys[S * gr + c] / sc;
            const float v = gk * (-d / sc);
            if (e == 0) acc0 += (double)v; else acc1 += (double)v;
            gg[c] = gk / sc;
        }
        __syncthreads();
        const int64_t q = g0 / 2 + tid;
        for (int k = S; k >= 1; --k) {
            const int s = S - k;
            const float* y1 = ys + k * gr;
            const int32_t a = t.pairs[s * K + 2 * q] - (int32_t)g0, b = t.pairs[s * K + 2 * q + 1] - (int32_t)g0;
            const float c = t.cs[s * (K / 2) + q], sn = t.sn[s * (K / 2) + q];
            const float ga = gg[a], gb = gg[b];
            accA[s * half] += (double)(ga * (-y1[b]) + gb * y1[a]);
            gg[a] = c * ga + sn * gb;
            gg[b] = -sn * ga + c * gb;
            __syncthreads();
        }
    }
    const int64_t P = (int64_t)S * (K / 2) + K;
    double* out = partial + (int64_t)blockIdx.y * P;
    for (int s = 0; s < S; ++s) out[s * (K / 2) + g0 / 2 + tid] = accA[s * half];
    out[(int64_t)S * (K / 2) + g0 + tid] = acc0;
    out[(int64_t)S * (K / 2) + g0 + tid + half] = acc1;
}

/* The chunks' sums in order, then Adam, a thread a parameter. */
__global__ void k_adam(const double* partial, int64_t nch, int64_t P, int64_t nang, double* m,
                       double* v, float* angle, float* scale, double norm, double lt, double c1,
                       double c2) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    double gsum = 0.0;
    for (int64_t c = 0; c < nch; ++c) gsum += partial[c * P + i];
    gsum /= norm;
    m[i] = b1 * m[i] + (1.0 - b1) * gsum;
    v[i] = b2 * v[i] + (1.0 - b2) * gsum * gsum;
    const double upd = lt * (m[i] / c1) / (sqrt(v[i] / c2) + eps);
    if (i < nang) {
        angle[i] = (float)(angle[i] - upd);
    } else {
        float& sc = scale[i - nang];
        sc = fminf(20.0f, fmaxf(0.05f, (float)(sc - upd)));
    }
}

/* Row i of M: e_i . T^-1 over its group's span (lq_paro.cpp's transformed_hessian), a thread a
 * row. Once a weight. */
__global__ void k_build_m(float* M, DRot t) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t.K) return;
    const int64_t gr = t.gr, K = t.K, g0 = (i / gr) * gr;
    float* m = M + i * gr;
    for (int64_t j = 0; j < gr; ++j) m[j] = 0.0f;
    m[i - g0] = 1.0f;
    for (int k = 1; k <= t.S; ++k) {
        const int s = t.S - k;
        for (int64_t p = g0 / 2; p < (g0 + gr) / 2; ++p) {
            const int32_t a = t.pairs[s * K + 2 * p] - (int32_t)g0, b = t.pairs[s * K + 2 * p + 1] - (int32_t)g0;
            const float c = t.cs[s * (K / 2) + p], sn = t.sn[s * (K / 2) + p];
            const float ya = m[a], yb = m[b];
            m[a] = c * ya - sn * yb;
            m[b] = sn * ya + c * yb;
        }
    }
    for (int64_t j = 0; j < gr; ++j) m[j] = m[j] / t.scale[g0 + j];
}

/* A dense diagonal for the imatrix's stand-in. */
__global__ void k_diag(float* H, const float* diag, int64_t K) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K) H[i * K + i] = diag ? diag[i] : 1.0f;
}

/* ------------------------------------------------------------------ the product on the matrix cores */

/* D . H is the time of both stages. With `card_gemm=f16` it runs on the matrix cores. H is
 * equilibrated by its diagonal, H' = C^-1 H C^-1 with c_k a power of two at least sqrt(H_kk), so
 * every entry of H' is within [-1, 1] (H is a Gram) and a low-energy channel keeps f16's relative
 * precision instead of falling into its subnormals; D' = D C, a row at a time scaled by a power of
 * two into [-1, 1]. Both are rounded to f16 and multiplied with f32 sums, and G = D H is read as
 * G'[r][k] rs[r] c[k] wherever it is used. f16x3 splits each operand into a high and a low f16
 * (x = hi + lo, lo the remainder rounded) and sums lo.hi + hi.lo + hi.hi, about 22 bits of each;
 * f32 is rocBLAS's sgemm on H itself. All the scalings are exact. */
enum { kGemmF32 = 0, kGemmF16 = 1, kGemmF16x3 = 2 };

__device__ inline float pow2_at_least(float m) {
    if (!(m > 0.0f) || !isfinite(m)) return 1.0f;
    int e;
    const float f = frexpf(m, &e);                    /* m = f 2^e, f in [0.5, 1) */
    return ldexpf(1.0f, f == 0.5f ? e - 1 : e);
}

/* Per row of D' = D C: its scale rs[r] (a power of two at least its largest magnitude), and
 * D' / rs[r] in f16, hi and (for f16x3) lo. */
__global__ void k_split_rows(const float* D, int64_t K, const float* cc, _Float16* hi, _Float16* lo,
                             float* rs) {
    __shared__ float mx[256];
    const int64_t r = blockIdx.x;
    float m = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += 256) m = fmaxf(m, fabsf(D[r * K + k] * cc[k]));
    mx[threadIdx.x] = m;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h) mx[threadIdx.x] = fmaxf(mx[threadIdx.x], mx[threadIdx.x + h]);
        __syncthreads();
    }
    const float s = pow2_at_least(mx[0]), inv = 1.0f / s;
    if (threadIdx.x == 0) rs[r] = s;
    for (int64_t k = threadIdx.x; k < K; k += 256) {
        const float x = (D[r * K + k] * cc[k]) * inv;
        const _Float16 h = (_Float16)x;
        hi[r * K + k] = h;
        if (lo) lo[r * K + k] = (_Float16)(x - (float)h);
    }
}

/* c_k: a power of two at least sqrt(H_kk) (1 for an empty channel). */
__global__ void k_equil(const float* H, int64_t K, float* cc) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const float d = H[k * K + k];
    cc[k] = d > 0.0f && isfinite(d) ? pow2_at_least(sqrtf(d)) : 1.0f;
}

/* H' = C^-1 H C^-1 in f16, hi and (for f16x3) lo. Entries a diagonal bounds are within [-1, 1];
 * one past it (H not quite a Gram) is clamped to f16's range by the conversion. */
__global__ void k_split_h(const float* H, int64_t K, const float* cc, _Float16* hi, _Float16* lo) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K * K) return;
    const float v = H[i] / cc[i / K] / cc[i % K];
    const _Float16 h = (_Float16)v;
    hi[i] = h;
    if (lo) lo[i] = (_Float16)(v - (float)h);
}


/* out[r] = D_r . (D H)_r in double, a block a row; then keep()'s test against best[r]
 * when `best` is given: flag[r] whether row r improved (or is new). */
__global__ void k_rowloss(const float* D, const float* G, int64_t K, const float* rs,
                          const float* cc, double* out, double* best, uint8_t* flag) {
    __shared__ double part[256];
    const int64_t r = blockIdx.x;
    double s = 0.0;
    for (int64_t k = threadIdx.x; k < K; k += 256)
        s += (double)D[r * K + k] * (double)(rs ? G[r * K + k] * cc[k] : G[r * K + k]);
    part[threadIdx.x] = s;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h) part[threadIdx.x] += part[threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x != 0) return;
    const double l = part[0] * (rs ? (double)rs[r] : 1.0);
    if (out) out[r] = l;
    if (best) {
        const bool take = !(best[r] >= 0.0 && !(l < best[r]));
        flag[r] = take;
        if (take) best[r] = l;
    }
}

/* ------------------------------------------------------------------ AutoRound */

struct DAr {
    int asym, qmin, qmax;
    uint32_t scale_dt;
    int64_t K, bc, nc;
};

/* RowState::block: grid_finish(g, s, lo) for range factors (a, b). */
__device__ inline DBlock d_ar_block(const DAr& g, float lo0, float hi0, float s0, float a, float b) {
    double s;
    float lo = 0.0f;
    if (g.asym) {
        const float hi = hi0 * a;
        lo = lo0 * b;
        s = (double)((hi - lo) / (float)g.qmax);
    } else {
        s = (double)(s0 * a);
    }
    DBlock r;
    r.s = d_round_nz(g.scale_dt, (float)(s != 0.0 ? s : 1e-12));
    r.inv = 1.0f / r.s;
    r.zero = g.asym ? d_clampi((int)(-lo / r.s + 0.5f), 0, g.qmax) : 0;
    return r;
}

__device__ inline int d_code_v(const DAr& g, const DBlock& b, float x, float v, bool* clamped) {
    const int r = d_round_away(x * b.inv + v) + (g.asym ? b.zero : 0);
    *clamped = r < g.qmin || r > g.qmax;
    return d_clampi(r, g.qmin, g.qmax);
}

/* RowState::ends, a thread per (row, block). Once a block of rows. */
__global__ void k_ar_ends(const float* w, int64_t n, DAr g, float* lo0, float* hi0, float* s0) {
    const int64_t id = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n * g.nc) return;
    const int64_t r = id / g.nc, j = id % g.nc;
    const int64_t c0 = j * g.bc, c1 = c0 + g.bc < g.K ? c0 + g.bc : g.K;
    float lo = 0.0f, hi = 0.0f;
    for (int64_t c = c0; c < c1; ++c) {
        const float x = w[r * g.K + c];
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }
    lo0[id] = lo;
    hi0[id] = hi;
    s0[id] = fmaxf(-lo, hi) / (float)g.qmax;
}

/* The first residual D = w_hat - w (V = 0, A = B = 1), a thread a value. */
__global__ void k_ar_forward(const float* w, const float* V, const float* A, const float* B,
                             const float* lo0, const float* hi0, const float* s0, float* D,
                             int64_t n, DAr g) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * g.K) return;
    const int64_t r = i / g.K, c = i % g.K, k = r * g.nc + c / g.bc;
    const DBlock bs = d_ar_block(g, lo0[k], hi0[k], s0[k], A[k], B[k]);
    bool cl = false;
    const int q = d_code_v(g, bs, w[i], V[i], &cl);
    D[i] = (float)(q - (g.asym ? bs.zero : 0)) * bs.s - w[i];
}

__device__ inline float d_sgn(float x) { return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); }

/* 32 lanes take a block: a whole wave on gfx12 (wave32), half of one under wave64. */
constexpr int kLanes = 32;

__device__ inline double lanes_sum(double v) {
    for (int o = kLanes / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, kLanes);
    return v;
}

/* One iteration's tail, 32 lanes per (row, block): keep() (a flagged row's current parameters to
 * best), lq_autoround.cpp's sign step, and the next iteration's residual D under the new
 * parameters. With update 0, keep() alone (after the last iteration). G is read by g_at. */
__global__ void k_ar_step(const float* w, float* V, float* A, float* B, float* bV, float* bA,
                          float* bB, const float* lo0, const float* hi0, const float* s0,
                          const float* G, const float* rs, const float* cc, float* D,
                          const uint8_t* flag, int64_t n, DAr g, float step, int update) {
    const int lane = threadIdx.x % kLanes;
    const int64_t k = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / kLanes;
    if (k >= n * g.nc) return;
    const int64_t r = k / g.nc, j = k % g.nc;
    const int64_t c0 = j * g.bc, c1 = c0 + g.bc < g.K ? c0 + g.bc : g.K;
    float a = A[k], b = B[k];
    const bool fl = flag[r] != 0;
    if (fl && lane == 0) { bA[k] = a; bB[k] = b; }
    const DBlock bs = d_ar_block(g, lo0[k], hi0[k], s0[k], a, b);
    double gs = 0.0;
    for (int64_t c = c0 + lane; c < c1; c += kLanes) {
        const int64_t i = r * g.K + c;
        float v = V[i];
        if (fl) bV[i] = v;
        if (!update) continue;
        bool cl = false;
        const float x = w[i];
        const int q = d_code_v(g, bs, x, v, &cl);
        const float gw = 2.0f * g_at(G, rs, cc, r, g.K, c);
        const float qz = (float)(q - (g.asym ? bs.zero : 0));
        if (!cl) {
            v = fminf(0.5f, fmaxf(-0.5f, v - step * d_sgn(gw * bs.s)));
            gs += (double)gw * (qz - x * bs.inv);
        } else {
            gs += (double)gw * qz;
        }
        V[i] = v;
    }
    if (!update) return;
    gs = lanes_sum(gs);
    if (g.asym) {
        const float da = (float)(gs * hi0[k] / g.qmax);
        const float db = (float)(-gs * lo0[k] / g.qmax);
        a = fminf(1.0f, fmaxf(0.5f, a - step * d_sgn(da)));
        b = fminf(1.0f, fmaxf(0.5f, b - step * d_sgn(db)));
    } else {
        const float da = (float)(gs * s0[k]);
        a = fminf(1.0f, fmaxf(0.5f, a - step * d_sgn(da)));
    }
    if (lane == 0) { A[k] = a; B[k] = b; }
    const DBlock nb = d_ar_block(g, lo0[k], hi0[k], s0[k], a, b);
    for (int64_t c = c0 + lane; c < c1; c += kLanes) {
        const int64_t i = r * g.K + c;
        bool cl = false;
        const int q = d_code_v(g, nb, w[i], V[i], &cl);
        D[i] = (float)(q - (g.asym ? nb.zero : 0)) * nb.s - w[i];
    }
}

__global__ void k_fill(float* p, float v, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}
__global__ void k_fill_d(double* p, double v, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

/* ------------------------------------------------------------------ host side */

constexpr unsigned kT = 256;
inline dim3 grid_of_n(int64_t n) { return dim3((unsigned)((n + kT - 1) / kT)); }

#define LQ_HIP(x)                                                                                 \
    do {                                                                                          \
        const hipError_t e_ = (x);                                                                \
        if (e_ != hipSuccess) {                                                                   \
            *why = std::string(#x) + ": " + hipGetErrorString(e_);                                \
            return RAD_E_DEVICE;                                                                  \
        }                                                                                         \
    } while (0)
#define LQ_BLAS(x)                                                                                \
    do {                                                                                          \
        const rocblas_status s_ = (x);                                                            \
        if (s_ != rocblas_status_success) {                                                       \
            *why = std::string(#x) + ": " + rocblas_status_to_string(s_);                         \
            return RAD_E_DEVICE;                                                                  \
        }                                                                                         \
    } while (0)
#define LQ_LAUNCH(k, n, ...)                                                                      \
    do {                                                                                          \
        hipLaunchKernelGGL(k, grid_of_n(n), dim3(kT), 0, 0, __VA_ARGS__);                         \
        LQ_HIP(hipGetLastError());                                                                \
    } while (0)
#define LQ_LAUNCH_G(k, grid, block, lds, ...)                                                     \
    do {                                                                                          \
        hipLaunchKernelGGL(k, grid, block, lds, 0, __VA_ARGS__);                                  \
        LQ_HIP(hipGetLastError());                                                                \
    } while (0)

/* Device allocations a call makes, freed when it returns. */
struct Pool {
    std::vector<void*> p;
    ~Pool() { for (void* x : p) if (x) (void)hipFree(x); }
    template <class T> int get(T** out, size_t n, std::string* why) {
        *out = nullptr;
        if (n == 0) n = 1;
        LQ_HIP(hipMalloc((void**)out, n * sizeof(T)));
        p.push_back(*out);
        return RAD_OK;
    }
    void drop(void* x) {
        if (!x) return;
        for (auto& y : p)
            if (y == x) { (void)hipFree(y); y = nullptr; }
    }
};
#define LQ_GET(pool, ptr, n)                                                                      \
    do {                                                                                          \
        const int st_ = (pool).get(&(ptr), (size_t)(n), why);                                     \
        if (st_ != RAD_OK) return st_;                                                            \
    } while (0)

/* The card, its rocBLAS handle (made once), and the lock one call at a time holds. */
struct Card {
    std::mutex mu;
    rocblas_handle h = nullptr;
};
Card& the_card() {
    static Card c;
    return c;
}

int enter(std::unique_lock<std::mutex>* lk, rocblas_handle* h, std::string* why) {
    const std::vector<int>& devs = gpu_devices();
    if (devs.empty()) { *why = "no card was named (--gpus)"; return RAD_E_UNSUPPORTED; }
    Card& c = the_card();
    *lk = std::unique_lock<std::mutex>(c.mu);
    LQ_HIP(hipSetDevice(devs.front()));
    if (!c.h) LQ_BLAS(rocblas_create_handle(&c.h));
    *h = c.h;
    return RAD_OK;
}

double secs(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/* The product G = D . H for one H, in the chosen precision, over up to `rows` rows a call; G as
 * g_at reads it with rs and cc (both null for f32). */
struct Prod {
    rocblas_handle h = nullptr;
    int mode = kGemmF16;
    int64_t K = 0;
    const float* H = nullptr;        /* f32 */
    _Float16 *Hh = nullptr, *Hl = nullptr, *Dh = nullptr, *Dl = nullptr;
    float *rs = nullptr, *cc = nullptr;

    /* H (row-major K x K) as the product's right operand; f16 modes equilibrate and split it into
     * pool memory, after which the f32 H is not read again. */
    int set_h(Pool& pool, const float* dH, int64_t k, int64_t rows, std::string* why) {
        K = k;
        H = dH;
        if (mode == kGemmF32) return RAD_OK;
        const int64_t n = K * K;
        if (!Hh) {
            LQ_GET(pool, Hh, n);
            if (mode == kGemmF16x3) LQ_GET(pool, Hl, n);
            LQ_GET(pool, Dh, rows * K);
            if (mode == kGemmF16x3) LQ_GET(pool, Dl, rows * K);
            LQ_GET(pool, rs, rows);
            LQ_GET(pool, cc, K);
        }
        LQ_LAUNCH(k_equil, K, dH, K, cc);
        LQ_LAUNCH(k_split_h, n, dH, K, cc, Hh, Hl);
        return RAD_OK;
    }
    void drop(Pool& pool) {
        for (void* x : { (void*)Hh, (void*)Hl, (void*)Dh, (void*)Dl, (void*)rs, (void*)cc })
            pool.drop(x);
        Hh = Hl = Dh = Dl = nullptr;
        rs = cc = nullptr;
    }
    /* G [R x K] = D [R x K] . H, row-major: column-major G^T = H^T D^T, and H's row-major array
     * read column-major is H^T (H' likewise). */
    int mul(const float* D, int64_t R, float* G, std::string* why) {
        const float one = 1.0f, zero = 0.0f;
        const rocblas_int m = (rocblas_int)K, n = (rocblas_int)R;
        if (mode == kGemmF32) {
            LQ_BLAS(rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, m, n, m, &one,
                                  H, m, D, m, &zero, G, m));
            return RAD_OK;
        }
        hipLaunchKernelGGL(k_split_rows, dim3((unsigned)R), dim3(256), 0, 0, D, K, cc, Dh,
                           mode == kGemmF16x3 ? Dl : nullptr, rs);
        LQ_HIP(hipGetLastError());
        auto ex = [&](const _Float16* a, const _Float16* b, const float* beta) {
            return rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, m, n, m, &one,
                                   a, rocblas_datatype_f16_r, m, b, rocblas_datatype_f16_r, m, beta,
                                   G, rocblas_datatype_f32_r, m, G, rocblas_datatype_f32_r, m,
                                   rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        };
        if (mode == kGemmF16x3) {
            LQ_BLAS(ex(Hh, Dl, &zero));
            LQ_BLAS(ex(Hl, Dh, &one));
            LQ_BLAS(ex(Hh, Dh, &one));
        } else {
            LQ_BLAS(ex(Hh, Dh, &zero));
        }
        return RAD_OK;
    }
};

/* AutoRound on the card over rows [0, N) of d_w (already in the grid's domain) against the
 * product's H, in blocks of up to `chunk` rows; the best parameters to the host. */
int ar_card(Prod& pr, const Grid& gr, const float* d_w, int64_t N, int64_t K, int64_t chunk,
            int iters, double lr, float* bestV, float* bestA, float* bestB, std::string* why) {
    DAr g;
    g.asym = gr.asym;
    g.qmin = gr.qmin;
    g.qmax = gr.qmax;
    g.scale_dt = gr.scale_dt;
    g.K = K;
    g.bc = gr.bc > 0 ? gr.bc : K;
    g.nc = (K + g.bc - 1) / g.bc;
    const int64_t nc = g.nc;
    Pool pool;
    float *V, *bV, *D, *G, *A, *B, *bA, *bB, *lo0, *hi0, *s0;
    double* best;
    uint8_t* flag;
    LQ_GET(pool, V, chunk * K);
    LQ_GET(pool, bV, chunk * K);
    LQ_GET(pool, D, chunk * K);
    LQ_GET(pool, G, chunk * K);
    for (float** p : { &A, &B, &bA, &bB, &lo0, &hi0, &s0 }) LQ_GET(pool, *p, chunk * nc);
    LQ_GET(pool, best, chunk);
    LQ_GET(pool, flag, chunk);
    const int wpb = (int)(kT / kLanes);               /* blocks of the grid a launch block takes */
    for (int64_t r0 = 0; r0 < N; r0 += chunk) {
        const int64_t n = std::min(chunk, N - r0);
        const float* w = d_w + r0 * K;
        const dim3 sg((unsigned)((n * nc + wpb - 1) / wpb));
        LQ_HIP(hipMemset(V, 0, (size_t)(n * K) * sizeof(float)));
        for (float* p : { A, B }) LQ_LAUNCH(k_fill, n * nc, p, 1.0f, n * nc);
        LQ_LAUNCH(k_fill_d, n, best, -1.0, n);
        LQ_LAUNCH(k_ar_ends, n * nc, w, n, g, lo0, hi0, s0);
        LQ_LAUNCH(k_ar_forward, n * K, w, V, A, B, lo0, hi0, s0, D, n, g);
        for (int t = 0; t <= iters; ++t) {
            int st = pr.mul(D, n, G, why);
            if (st != RAD_OK) return st;
            LQ_LAUNCH_G(k_rowloss, dim3((unsigned)n), dim3(256), 0, D, G, K, pr.rs, pr.cc,
                        (double*)nullptr, best, flag);
            const float step = t < iters ? (float)(lr * (1.0 - (double)t / iters)) : 0.0f;
            LQ_LAUNCH_G(k_ar_step, sg, dim3(kT), 0, w, V, A, B, bV, bA, bB, lo0, hi0, s0, G, pr.rs,
                        pr.cc, D, flag, n, g, step, t < iters ? 1 : 0);
        }
        LQ_HIP(hipMemcpy(bestV + r0 * K, bV, (size_t)(n * K) * sizeof(float), hipMemcpyDeviceToHost));
        LQ_HIP(hipMemcpy(bestA + r0 * nc, bA, (size_t)(n * nc) * sizeof(float), hipMemcpyDeviceToHost));
        LQ_HIP(hipMemcpy(bestB + r0 * nc, bB, (size_t)(n * nc) * sizeof(float), hipMemcpyDeviceToHost));
    }
    return RAD_OK;
}

/* AutoRound's rows a block: V, bestV, D, G and the f16 operands, about 20 K bytes a row; up to
 * 1.5 GB of them. */
int64_t ar_chunk(int64_t N, int64_t K) {
    return std::max<int64_t>(64, std::min<int64_t>(N, ((int64_t)1536 << 20) / (20 * K)));
}

/* Whether stage one's fake quantisation runs on the card for `g`; the reason when not. */
std::string paro_grid_refusal(const Grid& g, int64_t K, int64_t gr, int S, int64_t* tile) {
    if (!g.table.empty()) return "a codebook";
    if (g.lv2) return "a second scale level";
    if (g.wide) return "16- and 32-bit codes";
    if (!g.vq.empty() || g.tcq_L) return "a vector or trellis grid";
    if (g.rule == Grid::SEARCH) return "rule=search";
    if (g.rule == Grid::FIXED) return "rule=fixed";
    if (g.br != 1) return "a scale block spanning rows";
    if (g.bc <= 0) return "one scale a row";
    if (g.fwht) return "a transform";
    if (g.is_float && rad_dtype_bits(g.codes) > 8) return "a float code wider than 8 bits";
    if (gr % g.bc != 0 && g.bc % gr != 0) return "scale blocks that do not tile rotation groups";
    *tile = std::max(gr, g.bc);
    if (K % *tile) return "a row that is not whole tiles of the rotation group and scale block";
    if (*tile > 2048) return "a tile wider than 2048";
    if (S > 64) return "more than 64 stages";
    if ((size_t)((S + 2) * gr) * sizeof(float) + (size_t)(S * (gr / 2)) * sizeof(double) > 60000)
        return "stages times rot_group past the LDS";
    return std::string();
}

int gemm_mode(const char* s, std::string* why) {
    const std::string m = s ? s : "f16";
    if (m == "f16") return kGemmF16;
    if (m == "f16x3") return kGemmF16x3;
    if (m == "f32") return kGemmF32;
    *why = "card_gemm= must be f16, f16x3 or f32";
    return -1;
}

}  /* namespace */

int autoround_gpu(const Grid& g, const float* w, int64_t N, int64_t K, const float* H,
                  const float* diag, int iters, double lr, const char* gemm, float* bestV,
                  float* bestA, float* bestB, std::string* why) {
    const std::string no = autoround_refusal(g);
    if (!no.empty()) { *why = no; return RAD_E_UNSUPPORTED; }
    const int mode = gemm_mode(gemm, why);
    if (mode < 0) return RAD_E_INVAL;
    std::unique_lock<std::mutex> lk;
    Prod pr;
    pr.mode = mode;
    int st = enter(&lk, &pr.h, why);
    if (st != RAD_OK) return st;
    Pool pool;
    float *d_w, *d_H;
    LQ_GET(pool, d_w, N * K);
    LQ_GET(pool, d_H, K * K);
    LQ_HIP(hipMemcpy(d_w, w, (size_t)(N * K) * sizeof(float), hipMemcpyHostToDevice));
    if (H) {
        LQ_HIP(hipMemcpy(d_H, H, (size_t)(K * K) * sizeof(float), hipMemcpyHostToDevice));
    } else {
        float* d_diag = nullptr;
        if (diag) {
            LQ_GET(pool, d_diag, K);
            LQ_HIP(hipMemcpy(d_diag, diag, (size_t)K * sizeof(float), hipMemcpyHostToDevice));
        }
        LQ_HIP(hipMemset(d_H, 0, (size_t)(K * K) * sizeof(float)));
        LQ_LAUNCH(k_diag, K, d_H, (const float*)d_diag, K);
    }
    const int64_t chunk = ar_chunk(N, K);
    st = pr.set_h(pool, d_H, K, chunk, why);
    if (st != RAD_OK) return st;
    if (mode != kGemmF32) pool.drop(d_H);
    st = ar_card(pr, g, d_w, N, K, chunk, iters, lr, bestV, bestA, bestB, why);
    if (st != RAD_OK) return st;
    LQ_HIP(hipDeviceSynchronize());
    return RAD_OK;
}

int paro_gpu(const ParoGpuJob& j, std::string* why) {
    const Grid& g = *j.g;
    const int64_t N = j.N, K = j.K, gr = j.gr;
    const int S = j.stages;
    int64_t tile = 0;
    {
        const std::string no = paro_grid_refusal(g, K, gr, S, &tile);
        if (!no.empty()) { *why = "stage one on the card does not take " + no; return RAD_E_UNSUPPORTED; }
        if (j.iters > 0 && !autoround_refusal(g).empty()) {
            *why = "internal: AutoRound asked of a grid it refuses";
            return RAD_E_INVAL;
        }
    }
    const int mode = gemm_mode(j.gemm, why);
    if (mode < 0) return RAD_E_INVAL;
    std::unique_lock<std::mutex> lk;
    Prod pr;
    pr.mode = mode;
    int st = enter(&lk, &pr.h, why);
    if (st != RAD_OK) return st;
    const auto t0 = std::chrono::steady_clock::now();

    DGrid dg;
    dg.is_float = g.is_float;
    dg.asym = g.asym;
    dg.mx = g.rule == Grid::MX;
    dg.emax = g.emax;
    dg.qmin = g.qmin;
    dg.qmax = g.qmax;
    dg.codes = g.codes;
    dg.scale_dt = g.scale_dt;
    dg.fmax = g.fmax;
    dg.bc = g.bc;

    Pool pool;
    const int64_t nang = (int64_t)S * (K / 2), P = nang + K;
    float *d_w, *d_H, *d_scale, *d_angle, *d_cs, *d_sn;
    int32_t* d_pairs;
    LQ_GET(pool, d_w, N * K);
    LQ_GET(pool, d_H, K * K);
    LQ_GET(pool, d_pairs, (int64_t)S * K);
    LQ_GET(pool, d_angle, nang);
    LQ_GET(pool, d_cs, nang);
    LQ_GET(pool, d_sn, nang);
    LQ_GET(pool, d_scale, K);
    if (g.is_float) {
        const int n = 1 << rad_dtype_bits(g.codes);
        std::vector<float> fv((size_t)n);
        for (int c = 0; c < n; ++c) {
            uint8_t b[4] = { (uint8_t)c, 0, 0, 0 };
            const float x = rad_load_f32(b, g.codes, 0);
            fv[(size_t)c] = std::isfinite(x) ? x : NAN;
        }
        float* d_fv;
        LQ_GET(pool, d_fv, n);
        LQ_HIP(hipMemcpy(d_fv, fv.data(), (size_t)n * sizeof(float), hipMemcpyHostToDevice));
        dg.fval = d_fv;
        dg.ncodes = n;
    }
    LQ_HIP(hipMemcpy(d_w, j.w, (size_t)(N * K) * sizeof(float), hipMemcpyHostToDevice));
    if (j.H) {
        LQ_HIP(hipMemcpy(d_H, j.H, (size_t)(K * K) * sizeof(float), hipMemcpyHostToDevice));
    } else {
        float* d_diag = nullptr;
        if (j.diag) {
            LQ_GET(pool, d_diag, K);
            LQ_HIP(hipMemcpy(d_diag, j.diag, (size_t)K * sizeof(float), hipMemcpyHostToDevice));
        }
        LQ_HIP(hipMemset(d_H, 0, (size_t)(K * K) * sizeof(float)));
        LQ_LAUNCH(k_diag, K, d_H, (const float*)d_diag, K);
    }
    LQ_HIP(hipMemcpy(d_pairs, j.pairs, (size_t)(S * K) * sizeof(int32_t), hipMemcpyHostToDevice));
    LQ_HIP(hipMemcpy(d_angle, j.angle, (size_t)nang * sizeof(float), hipMemcpyHostToDevice));
    LQ_HIP(hipMemcpy(d_scale, j.scale, (size_t)K * sizeof(float), hipMemcpyHostToDevice));
    DRot rot{ S, K, gr, d_pairs, d_cs, d_sn, d_scale };
    const int64_t ng = K / gr;

    /* Stage one. */
    if (j.steps > 0) {
        const int64_t take = std::min<int64_t>(N, j.want);
        const int64_t R = take;
        const int64_t rc = 16, nch = (R + rc - 1) / rc;      /* the backward pass's row chunks */
        float *E, *D, *G;
        double *m, *v, *loss, *partial;
        LQ_GET(pool, E, R * K);
        LQ_GET(pool, D, R * K);
        LQ_GET(pool, G, R * K);
        LQ_GET(pool, partial, nch * P);
        LQ_GET(pool, m, P);
        LQ_GET(pool, v, P);
        LQ_GET(pool, loss, R);
        LQ_HIP(hipMemset(m, 0, (size_t)P * sizeof(double)));
        LQ_HIP(hipMemset(v, 0, (size_t)P * sizeof(double)));
        st = pr.set_h(pool, d_H, K, R, why);
        if (st != RAD_OK) return st;
        const double lr = j.lr, lr_min = lr / 20.0, b1 = 0.9, b2 = 0.999;
        double norm = 1.0;
        std::vector<double> hl((size_t)R);
        const size_t lds_f = (size_t)(tile + 3 * (tile / g.bc)) * sizeof(float);
        const size_t lds_b = (size_t)((S + 2) * gr) * sizeof(float) + (size_t)(S * (gr / 2)) * sizeof(double);
        for (int t = 0; t < j.steps; ++t) {
            const int64_t start = (int64_t)(((int64_t)t * take) % N);
            LQ_LAUNCH(k_trig, nang, d_angle, d_cs, d_sn, nang);
            LQ_LAUNCH_G(k_s1_fwd, dim3((unsigned)R, (unsigned)(K / tile)), dim3((unsigned)(tile / 2)),
                        lds_f, d_w, E, D, rot, dg, tile, start, take, N);
            st = pr.mul(D, R, G, why);
            if (st != RAD_OK) return st;
            if (t == 0 || t + 1 == j.steps) {
                LQ_LAUNCH_G(k_rowloss, dim3((unsigned)R), dim3(256), 0, D, G, K, pr.rs, pr.cc, loss,
                            (double*)nullptr, (uint8_t*)nullptr);
                LQ_HIP(hipMemcpy(hl.data(), loss, (size_t)R * sizeof(double), hipMemcpyDeviceToHost));
                double l = 0.0;
                for (double x : hl) l += x;
                if (t == 0) norm = l > 0.0 ? l : 1.0;
                std::fprintf(stderr, "libquant: paroquant: step %d of %d, output error %.6g of the "
                                     "first step's (card)\n", t + 1, j.steps, l / norm);
            }
            LQ_LAUNCH_G(k_s1_bwd, dim3((unsigned)ng, (unsigned)nch), dim3((unsigned)(gr / 2)), lds_b,
                        E, G, pr.rs, pr.cc, partial, R, rc, rot);
            const double lt = lr_min + 0.5 * (lr - lr_min) * (1.0 + std::cos(M_PI * t / j.steps));
            const double c1 = 1.0 - std::pow(b1, t + 1), c2 = 1.0 - std::pow(b2, t + 1);
            LQ_LAUNCH(k_adam, P, partial, nch, P, nang, m, v, d_angle, d_scale, norm, lt, c1, c2);
        }
        pr.drop(pool);
        for (void* x : { (void*)E, (void*)D, (void*)G, (void*)partial }) pool.drop(x);
        LQ_HIP(hipMemcpy(j.angle, d_angle, (size_t)nang * sizeof(float), hipMemcpyDeviceToHost));
        LQ_HIP(hipMemcpy(j.scale, d_scale, (size_t)K * sizeof(float), hipMemcpyDeviceToHost));
    }
    LQ_HIP(hipDeviceSynchronize());
    const double t_fit = secs(t0);

    /* The weight through the fitted transform, in place, and back to the host. */
    LQ_LAUNCH(k_trig, nang, d_angle, d_cs, d_sn, nang);
    LQ_LAUNCH_G(k_fwd, dim3((unsigned)N, (unsigned)ng), dim3((unsigned)(gr / 2)),
                (size_t)gr * sizeof(float), d_w, d_w, rot, gr);
    LQ_HIP(hipMemcpy(j.w, d_w, (size_t)(N * K) * sizeof(float), hipMemcpyDeviceToHost));

    if (j.iters > 0) {
        /* T^-1 H T^-T by rotation group: t1 = M H (block rows), then H = t1 M^T (block columns). */
        const auto t1s = std::chrono::steady_clock::now();
        float *M, *t1;
        LQ_GET(pool, M, K * gr);
        LQ_GET(pool, t1, K * K);
        LQ_LAUNCH(k_build_m, K, M, rot);
        const float one = 1.0f, zero = 0.0f;
        LQ_BLAS(rocblas_sgemm_strided_batched(
            pr.h, rocblas_operation_none, rocblas_operation_none, (rocblas_int)K, (rocblas_int)gr,
            (rocblas_int)gr, &one, d_H, (rocblas_int)K, (rocblas_stride)(gr * K), M,
            (rocblas_int)gr, (rocblas_stride)(gr * gr), &zero, t1, (rocblas_int)K,
            (rocblas_stride)(gr * K), (rocblas_int)ng));
        LQ_BLAS(rocblas_sgemm_strided_batched(
            pr.h, rocblas_operation_transpose, rocblas_operation_none, (rocblas_int)gr,
            (rocblas_int)K, (rocblas_int)gr, &one, M, (rocblas_int)gr, (rocblas_stride)(gr * gr),
            t1, (rocblas_int)K, (rocblas_stride)gr, &zero, d_H, (rocblas_int)K,
            (rocblas_stride)gr, (rocblas_int)ng));
        pool.drop(t1);
        pool.drop(M);
        const int64_t chunk = ar_chunk(N, K);
        st = pr.set_h(pool, d_H, K, chunk, why);
        if (st != RAD_OK) return st;
        if (mode != kGemmF32) pool.drop(d_H);
        LQ_HIP(hipDeviceSynchronize());
        const double t_hv = secs(t1s);
        st = ar_card(pr, g, d_w, N, K, chunk, j.iters, j.ar_lr, j.bestV, j.bestA, j.bestB, why);
        if (st != RAD_OK) return st;
        LQ_HIP(hipDeviceSynchronize());
        const double t_ar = secs(t1s) - t_hv;
        std::fprintf(stderr, "libquant: paroquant: '%s' %lldx%lld on the card: fit %.2f s, "
                             "transformed Hessian %.2f s, AutoRound %.2f s\n", j.name,
                     (long long)N, (long long)K, t_fit, t_hv, t_ar);
    } else {
        std::fprintf(stderr, "libquant: paroquant: '%s' %lldx%lld on the card: fit %.2f s\n",
                     j.name, (long long)N, (long long)K, t_fit);
    }
    return RAD_OK;
}

}  /* namespace lq */
