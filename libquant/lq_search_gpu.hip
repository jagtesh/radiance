/* lq_search_gpu.hip -- rule=search's scale search on the card (lq_gpu.h, search_gpu).
 *
 * rule=search (lq_grid.cpp) judges each first-level block's scale against 43 candidates (21
 * multiples of the absmax scale and each one's least-squares refit) for a symmetric grid, or 36
 * range pairs for an asymmetric one, each a pass over the block's values in double. It is nearly
 * all of an IQ8R recipe's conversion time on the host. Here a block is a thread and the thread does
 * the host's loop: the same candidates, the same f64 divisions, roundings, products and sums in the
 * host's order, without contraction, and the same comparisons, so the scale each block chooses is
 * the host's bit for bit, and so are the planes the host then writes from it (quant_search_gpu_test
 * checks every byte). The rotation (transform=fwhtN) runs here too, in the host's butterfly order,
 * and the rotated rows go back to the host, which forms the second level, the stored scales and
 * the codes from them as it always does.
 *
 * Integer codes only (symmetric or with a zero, not 16- or 32-bit): a codebook or a float code is
 * searched on the host.
 */
#include "lq_gpu.h"
#include "lq_common.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#pragma clang fp contract(off)

namespace lq {

namespace {

__device__ inline uint16_t s_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ inline uint16_t s_f32_to_f16(float f) {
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
__device__ inline float s_f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) {
        const float v = (float)m * 0x1p-24f;
        return s ? -v : v;
    }
    if (e == 31) return __uint_as_float(s | 0x7F800000u | (m << 13));
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}
__device__ inline uint8_t s_f32_to_e4m3(float f) {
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
__device__ inline float s_e4m3_to_f32(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    float v;
    if (e == 0) v = (float)m * 0x1p-9f;
    else if (e == 15 && m == 7) v = __uint_as_float(0x7FC00000u);
    else v = ldexpf(1.0f + (float)m * 0.125f, e - 7);
    return (b & 0x80) ? -v : v;
}
/* lq_common.h's round_to and lq_grid.cpp's round_nz. */
__device__ inline float s_round_to(uint32_t dt, float v) {
    switch (dt) {
        case RAD_BF16:   return __uint_as_float((uint32_t)s_f32_to_bf16(v) << 16);
        case RAD_F16:    return s_f16_to_f32(s_f32_to_f16(v));
        case RAD_F8E4M3: return s_e4m3_to_f32(s_f32_to_e4m3(v));
        default:         return v;
    }
}
__device__ inline float s_round_nz(uint32_t dt, float v) {
    float r = s_round_to(dt, v);
    if (r == 0.0f || !isfinite(r)) {
        const float t = dt == RAD_F16 ? 0x1p-24f : dt == RAD_F8E4M3 ? 0x1p-9f
                      : dt == RAD_BF16 ? 0x1p-133f : 0x1p-149f;
        r = copysignf(t, v == 0.0f ? 1.0f : v);
    }
    return r;
}
__device__ inline int s_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

struct SArgs {
    const float* w;              /* [rows x cols], rotated */
    const float* imp;            /* [cols] or null */
    const double* t2;            /* [blocks] or null: the second level known (the re-search) */
    const double* s_in;          /* [blocks] or null: the starting scale (the re-search's) */
    double* s_out;               /* [blocks] */
    float* lo_out;               /* [blocks], asymmetric */
    float* hi_out;
    int64_t rows, cols, br, bc, nr, nc;
    int asym, lv2, qmin, qmax;
    uint32_t scale_dt;
    float l1max;
};

struct Fit { double err, sxd, sdd; };

/* lq_grid.cpp's block_fit for an integer code: code_at, then the three sums, in the host's order.
 *
 * code_at rounds q = fl64(x / s) half away from zero. The f64 division is most of the cost on this
 * card, and the code it gives is decided almost always by an f32 estimate: qf = x * fl32(1 / s) is
 * within |q| 2^-22 of q (two f32 roundings and the f64 one), under 1e-4 for any |q| that is not
 * clamped anyway, so when qf's fraction is more than 1e-3 from one half, q rounds to the same
 * integer, and when |qf| is past the clamp by more than 1, so is q. Only a value within 1e-3 of a
 * tie takes the division (about one in 500). The sums are the host's f64 products and sums in its
 * order; without an imatrix the host's weight is 1.0, whose products are exact, so they are left
 * out. */
__device__ inline int code_of(const SArgs& a, float xf, double s, float inv_f, float lim, int z) {
    const float qf = xf * inv_f;
    const float aq = fabsf(qf);
    double rq;
    if (aq > lim) {
        rq = qf < 0.0f ? -(double)lim : (double)lim;            /* clamped either way */
    } else {
        const float fr = aq - floorf(aq);
        if (fabsf(fr - 0.5f) > 1e-3f) {
            const float n = floorf(aq + 0.5f);
            rq = qf < 0.0f ? -(double)n : (double)n;
        } else {
            const double q = (double)xf / s;
            rq = q < 0.0 ? ceil(q - 0.5) : floor(q + 0.5);
        }
    }
    const double cc = rq + (a.asym ? z : 0);
    return (int)fmin(fmax(cc, (double)a.qmin), (double)a.qmax);
}

__device__ Fit block_fit(const SArgs& a, int64_t r0, int64_t r1, int64_t c0, int64_t c1, double s,
                         int z) {
    Fit f{ 0.0, 0.0, 0.0 };
    const float inv_f = (float)(1.0 / s);
    /* |q| past this is clamped whatever its rounding: the code range's far end plus the zero, + 2. */
    const float lim = (float)(max(-a.qmin, a.qmax) + (a.asym ? z : 0) + 2);
    const bool fast = isfinite(inv_f) && inv_f != 0.0f;
    for (int64_t r = r0; r < r1; ++r)
        for (int64_t c = c0; c < c1; ++c) {
            const float xf = a.w[r * a.cols + c];
            const double x = xf;
            int code;
            if (fast) {
                code = code_of(a, xf, s, inv_f, lim, z);
            } else {
                const double q = x / s;
                const double rq = q < 0.0 ? ceil(q - 0.5) : floor(q + 0.5);
                const double cc = rq + (a.asym ? z : 0);
                code = (int)fmin(fmax(cc, (double)a.qmin), (double)a.qmax);
            }
            const double d = a.asym ? (double)(code - z) : (double)code;
            const double e = x - s * d;
            if (a.imp) {
                const double wt = (double)a.imp[c];
                f.err += wt * e * e;
                f.sxd += wt * x * d;
                f.sdd += wt * d * d;
            } else {
                f.err += e * e;
                f.sxd += x * d;
                f.sdd += d * d;
            }
        }
    return f;
}

/* search_sym's rd(). */
__device__ inline double rd(const SArgs& a, double s, double t2) {
    if (t2 > 0.0) {
        const double q = fmin(fmax(s / t2, -(double)a.l1max), (double)a.l1max);
        return (double)s_round_nz(a.scale_dt, (float)q) * t2;
    }
    return a.lv2 ? s : (double)s_round_nz(a.scale_dt, (float)s);
}

__global__ void k_search(SArgs a) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= a.nr * a.nc) return;
    const int64_t i = k / a.nc, j = k % a.nc;
    const int64_t r0 = i * a.br, r1 = r0 + a.br < a.rows ? r0 + a.br : a.rows;
    const int64_t c0 = j * a.bc, c1 = c0 + a.bc < a.cols ? c0 + a.bc : a.cols;
    if (a.asym) {
        /* grid_block_scale's general asymmetric path, then search_asym. */
        float lo = 0.0f, hi = 0.0f;
        for (int64_t r = r0; r < r1; ++r)
            for (int64_t c = c0; c < c1; ++c) {
                const float v = a.w[r * a.cols + c];
                lo = fminf(lo, v);
                hi = fmaxf(hi, v);
            }
        if (hi > lo) {
            const float lo0 = lo, hi0 = hi;
            double best_err = -1.0;
            for (int x = 0; x < 6; ++x)
                for (int y = 0; y < 6; ++y) {
                    const float l = lo0 * (1.0f - 0.04f * (float)x), h = hi0 * (1.0f - 0.04f * (float)y);
                    const float s = (h - l) / (float)a.qmax;
                    if (!(s > 0.0f)) continue;
                    const float sr = a.lv2 ? s : s_round_nz(a.scale_dt, s);
                    const int z = s_clampi((int)(-l / sr + 0.5f), 0, a.qmax);
                    const double e = block_fit(a, r0, r1, c0, c1, (double)sr, z).err;
                    if (best_err < 0.0 || e < best_err) { best_err = e; lo = l; hi = h; }
                }
        }
        a.lo_out[k] = lo;
        a.hi_out[k] = hi;
        return;
    }
    double s0;
    if (a.s_in) {
        s0 = a.s_in[k];
    } else {
        float amax = 0.0f;
        for (int64_t r = r0; r < r1; ++r)
            for (int64_t c = c0; c < c1; ++c) {
                const float v = fabsf(a.w[r * a.cols + c]);
                if (v > amax) amax = v;
            }
        s0 = (double)amax / (double)a.qmax;
    }
    const double t2 = a.t2 ? a.t2[k] : 0.0;
    if (s0 == 0.0) { a.s_out[k] = s0; return; }
    double best = rd(a, s0, t2), best_err = block_fit(a, r0, r1, c0, c1, best, 0).err;
    for (int q = -15; q <= 5; ++q) {
        const double s = rd(a, s0 * (1.0 + 0.02 * q), t2);
        const Fit f = block_fit(a, r0, r1, c0, c1, s, 0);
        if (f.err < best_err) { best_err = f.err; best = s; }
        if (f.sdd > 0.0 && f.sxd != 0.0) {
            const double t = rd(a, f.sxd / f.sdd, t2);
            const double e = block_fit(a, r0, r1, c0, c1, t, 0).err;
            if (e < best_err) { best_err = e; best = t; }
        }
    }
    a.s_out[k] = best;
}

/* fwht_inplace over each n-block of a row: lq_common.h's butterflies in its order, a block of n/2
 * threads per (row, n-block) through LDS. */
__global__ void k_fwht(float* w, int64_t cols, int64_t n) {
    extern __shared__ float v[];
    float* x = w + (int64_t)blockIdx.x * cols + (int64_t)blockIdx.y * n;
    for (int64_t c = threadIdx.x; c < n; c += blockDim.x) v[c] = x[c];
    __syncthreads();
    for (int64_t h = 1; h < n; h <<= 1) {
        const int64_t t = threadIdx.x, i = (t / h) * (h << 1), j = i + t % h;
        const float p = v[j], q = v[j + h];
        v[j] = p + q;
        v[j + h] = p - q;
        __syncthreads();
    }
    for (int64_t c = threadIdx.x; c < n; c += blockDim.x) x[c] = v[c];
}

std::string hip_why(const char* what, hipError_t e) {
    return std::string(what) + ": " + hipGetErrorString(e);
}
#define LQ_HIP(x)                                                                                 \
    do {                                                                                          \
        const hipError_t e_ = (x);                                                                \
        if (e_ != hipSuccess) { *why = hip_why(#x, e_); return RAD_E_DEVICE; }                    \
    } while (0)

/* One call at a time on the first card, its buffers kept and grown (a recipe makes thousands of
 * calls, one a band of rows). */
struct Card {
    std::mutex mu;
    float *w = nullptr, *imp = nullptr, *lo = nullptr, *hi = nullptr;
    double *s = nullptr, *t2 = nullptr, *s_in = nullptr;
    size_t w_cap = 0, b_cap = 0, k_cap = 0;

    int fit(size_t nw, size_t nb, size_t nk, std::string* why) {
        if (nw > w_cap) {
            if (w) (void)hipFree(w);
            w = nullptr; w_cap = 0;
            LQ_HIP(hipMalloc((void**)&w, nw * sizeof(float)));
            w_cap = nw;
        }
        if (nb > b_cap) {
            for (void* p : { (void*)lo, (void*)hi, (void*)s, (void*)t2, (void*)s_in }) if (p) (void)hipFree(p);
            lo = hi = nullptr; s = t2 = s_in = nullptr; b_cap = 0;
            LQ_HIP(hipMalloc((void**)&lo, nb * sizeof(float)));
            LQ_HIP(hipMalloc((void**)&hi, nb * sizeof(float)));
            LQ_HIP(hipMalloc((void**)&s, nb * sizeof(double)));
            LQ_HIP(hipMalloc((void**)&t2, nb * sizeof(double)));
            LQ_HIP(hipMalloc((void**)&s_in, nb * sizeof(double)));
            b_cap = nb;
        }
        if (nk > k_cap) {
            if (imp) (void)hipFree(imp);
            imp = nullptr; k_cap = 0;
            LQ_HIP(hipMalloc((void**)&imp, nk * sizeof(float)));
            k_cap = nk;
        }
        return RAD_OK;
    }
};
Card& the_card() {
    static Card c;
    return c;
}

}  /* namespace */

std::string search_gpu_refusal(const Grid& g) {
    if (g.rule != Grid::SEARCH) return "not rule=search";
    if (!g.table.empty()) return "a codebook";
    if (g.is_float) return "a float code";
    if (g.wide) return "16- and 32-bit codes";
    if (!g.vq.empty() || g.tcq_L) return "a vector or trellis grid";
    return std::string();
}

int search_gpu(const Grid& g, float* w, int64_t rows, int64_t cols, const float* imp,
               Searched* out, std::string* why) {
    const std::string no = search_gpu_refusal(g);
    if (!no.empty()) { *why = "the card does not search " + no; return RAD_E_UNSUPPORTED; }
    const std::vector<int>& devs = gpu_devices();
    if (devs.empty()) { *why = "no card was named (--gpus)"; return RAD_E_UNSUPPORTED; }
    if (g.fwht && (cols % g.fwht || g.fwht > 2048 || (g.fwht & (g.fwht - 1)))) {
        *why = "transform= on the card takes a power-of-two order up to 2048 that tiles the row";
        return RAD_E_UNSUPPORTED;
    }
    const int64_t br = g.br > 0 ? g.br : rows, bc = g.bc > 0 ? g.bc : cols;
    const int64_t nr = (rows + br - 1) / br, nc = (cols + bc - 1) / bc, nb = nr * nc;
    Card& cd = the_card();
    auto lock = std::make_shared<std::unique_lock<std::mutex>>(cd.mu);
    LQ_HIP(hipSetDevice(devs.front()));
    int st = cd.fit((size_t)(rows * cols), (size_t)nb, (size_t)cols, why);
    if (st != RAD_OK) return st;
    LQ_HIP(hipMemcpy(cd.w, w, (size_t)(rows * cols) * sizeof(float), hipMemcpyHostToDevice));
    if (g.fwht) {
        hipLaunchKernelGGL(k_fwht, dim3((unsigned)rows, (unsigned)(cols / g.fwht)),
                           dim3((unsigned)(g.fwht / 2)), (size_t)g.fwht * sizeof(float), 0, cd.w,
                           cols, g.fwht);
        LQ_HIP(hipGetLastError());
        LQ_HIP(hipMemcpy(w, cd.w, (size_t)(rows * cols) * sizeof(float), hipMemcpyDeviceToHost));
    }
    /* Importances name columns before a rotation (grid_scales). */
    const float* im = g.fwht ? nullptr : imp;
    if (im) LQ_HIP(hipMemcpy(cd.imp, im, (size_t)cols * sizeof(float), hipMemcpyHostToDevice));
    SArgs a{};
    a.w = cd.w;
    a.imp = im ? cd.imp : nullptr;
    a.s_out = cd.s;
    a.lo_out = cd.lo;
    a.hi_out = cd.hi;
    a.rows = rows;
    a.cols = cols;
    a.br = br;
    a.bc = bc;
    a.nr = nr;
    a.nc = nc;
    a.asym = g.asym;
    a.lv2 = g.lv2;
    a.qmin = g.qmin;
    a.qmax = g.qmax;
    a.scale_dt = g.scale_dt;
    a.l1max = g.l1max;
    constexpr unsigned kT = 64;
    const dim3 grid((unsigned)((nb + kT - 1) / kT));
    hipLaunchKernelGGL(k_search, grid, dim3(kT), 0, 0, a);
    LQ_HIP(hipGetLastError());
    out->n = nb;
    if (g.asym) {
        out->lo.resize((size_t)nb);
        out->hi.resize((size_t)nb);
        LQ_HIP(hipMemcpy(out->lo.data(), cd.lo, (size_t)nb * sizeof(float), hipMemcpyDeviceToHost));
        LQ_HIP(hipMemcpy(out->hi.data(), cd.hi, (size_t)nb * sizeof(float), hipMemcpyDeviceToHost));
    } else {
        out->s.resize((size_t)nb);
        LQ_HIP(hipMemcpy(out->s.data(), cd.s, (size_t)nb * sizeof(double), hipMemcpyDeviceToHost));
    }
    /* The second level's re-search of a float first level (grid_scales) runs on the card as well,
     * against the rotated weight still there: the closure keeps the card's lock until the caller
     * drops `out`. Every other grid needs no second search and the lock goes now. */
    if (g.lv2 && !g.l1_int && !g.asym) {
        out->again = [&cd, a, nb, lock](const std::vector<double>& s_in, const std::vector<double>& t2,
                                         std::vector<double>* s_out, std::string* why) mutable -> int {
            LQ_HIP(hipMemcpy(cd.s_in, s_in.data(), (size_t)nb * sizeof(double), hipMemcpyHostToDevice));
            LQ_HIP(hipMemcpy(cd.t2, t2.data(), (size_t)nb * sizeof(double), hipMemcpyHostToDevice));
            a.s_in = cd.s_in;
            a.t2 = cd.t2;
            hipLaunchKernelGGL(k_search, dim3((unsigned)((nb + 63) / 64)), dim3(64), 0, 0, a);
            LQ_HIP(hipGetLastError());
            s_out->resize((size_t)nb);
            LQ_HIP(hipMemcpy(s_out->data(), cd.s, (size_t)nb * sizeof(double), hipMemcpyDeviceToHost));
            return RAD_OK;
        };
    }
    return RAD_OK;
}

}  /* namespace lq */
