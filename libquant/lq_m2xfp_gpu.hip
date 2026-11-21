/* lq_m2xfp_gpu.hip -- the m2xfp4 scale search on the card (lq_gpu.h, m2xfp_gpu).
 *
 * The host loop (lq_m2xfp.cpp) is the whole of an M2XFP4 recipe's conversion time: every weight
 * is rounded against each of a bias's four subgroup scales, for up to five biases, a group of 32
 * columns at a time. Groups are independent, so a group is one thread here and a call is one
 * launch over the groups of the rows it was handed.
 *
 * The planes are the host's, byte for byte, and they are so without trusting the card's
 * division. The host rounds q = fl(w / sm) to the nearest FP4 magnitude, ties to the even code;
 * sm is c . 2^E with c in {1, 1.25, 1.5, 1.75}, a three-bit mantissa. For a midpoint m between
 * two magnitudes, fl(|w| / sm) >= m exactly when |w| / sm > m - h, h half an ulp below m, and
 * fl(|w| / sm) > m exactly when |w| / sm > m + h' (round to nearest is monotone, and |w| / sm is
 * never the 25-bit value m -+ h itself: times a three-bit odd mantissa that is more than the 24
 * bits |w| has, and times a power of two it has an odd last bit |w| / sm cannot). A tie takes
 * the even code, so the code's magnitude index is the count of midpoints j with
 *
 *     |w| > sm . (m_j + h'_j)   for even j (the tie stays below),
 *     |w| > sm . (m_j - h_j)    for odd j  (the tie goes up),
 *
 * and each product is exact in a double (25 bits times 3). The code's sign bit is the host's
 * `q < 0`, which is false once q underflows to zero: w < 0 and |w| > sm . 2^-150. An infinite
 * w gives the host an infinite distance to every magnitude, whose ties end at index 6.
 *
 * The dequantised value mag . sm is exact in f32 (at most 21 bits, and never below the smallest
 * subnormal), so it is formed in double here; the error is the host's double subtraction,
 * product and sum in the host's order, without contraction. The argmins keep the first
 * candidate through the host's own comparisons.
 */
#include "lq_gpu.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#pragma clang fp contract(off)

namespace lq {

namespace {

struct M2Args {
    const float* w;       /* [rows, C] */
    uint8_t* codes;       /* [rows, ng, 16]: a group's 32 nibbles, column j of it at bits 4j */
    uint8_t* scale;       /* [rows, ng] */
    uint8_t* meta;        /* [rows, ng] */
    int64_t rows, C, ng;
    int lo, hi;           /* the bias sweep */
};

__device__ inline double pow2(int e) {
    const uint64_t u = (uint64_t)(e + 1023) << 52;
    double d;
    __builtin_memcpy(&d, &u, 8);
    return d;
}

__device__ inline int clampi_d(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

/* The host's f32_to_e2m1(w / sm), sm = `b` exactly: the code, sign bit and magnitude index. */
__device__ inline int code_of(float w, double b) {
    /* m_j -+ half an ulp, by the parity of j (see the head of the file). */
    const double t0 = 0.25 + 0x1p-26, t1 = 0.75 - 0x1p-25, t2 = 1.25 + 0x1p-24,
                 t3 = 1.75 - 0x1p-24, t4 = 2.5 + 0x1p-23, t5 = 3.5 - 0x1p-23,
                 t6 = 5.0 + 0x1p-22;
    const double a = __builtin_fabs((double)w);
    int idx = (a > b * t0) + (a > b * t1) + (a > b * t2) + (a > b * t3) + (a > b * t4) +
              (a > b * t5) + (a > b * t6);
    if (a > 0x1.fffffffffffffp+1023) idx = 6;      /* the host's all-infinite distances */
    const int neg = (w < 0.0f) && (a > b * 0x1p-150);
    return (neg ? 8 : 0) | idx;
}

__device__ inline double dequant(int code, double b) {
    const double mag[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const double v = mag[code & 7] * b;
    return (code & 8) ? -v : v;
}

/* lq_m2xfp.cpp's subgroup_sse. */
__device__ inline double subgroup_sse(const float* w, int64_t b0, int64_t b1, double s, int* best) {
    double best_sse = -1.0;
    int best_k = 0;
    for (int k = 0; k < 4; ++k) {
        const double sm = s * (1.0 + 0.25 * (double)k);
        double sse = 0.0;
        for (int64_t i = b0; i < b1; ++i) {
            const double d = dequant(code_of(w[i], sm), sm) - (double)w[i];
            sse += d * d;
        }
        if (best_sse < 0.0 || sse < best_sse) {
            best_sse = sse;
            best_k = k;
        }
    }
    *best = best_k;
    return best_sse;
}

/* lq_m2xfp.cpp's quant_group, a thread a group. */
__global__ void m2xfp_groups(M2Args a) {
    const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= a.rows * a.ng) return;
    const int64_t g = gid % a.ng;
    const float* w = a.w + (gid / a.ng) * a.C;
    const int64_t c0 = g * 32, c1 = c0 + 32 < a.C ? c0 + 32 : a.C;

    float amax = 0.0f;
    for (int64_t c = c0; c < c1; ++c) {
        const float x = w[c] < 0.0f ? -w[c] : w[c];
        if (x > amax) amax = x;
    }
    int e0 = -127;
    if (amax > 0.0f) {
        uint32_t u;
        __builtin_memcpy(&u, &amax, 4);
        e0 = (int)((u >> 23) & 0xFFu) - 127 - 2;
    }

    int best_b = 0, best_k[4] = { 0, 0, 0, 0 };
    double best_err = -1.0;
    for (int b = a.lo; b <= a.hi; ++b) {
        /* rad_e8m0_to_f32: byte e is 2^(e - 127), byte 0 the subnormal 2^-127. */
        const double s = pow2(clampi_d(e0 + b + 127, 0, 254) - 127);
        double err = 0.0;
        int ks[4] = { 0, 0, 0, 0 };
        int sl = 0;
        for (int64_t c = c0; c < c1; c += 8, ++sl)
            err += subgroup_sse(w, c, c + 8 < c1 ? c + 8 : c1, s, &ks[sl]);
        if (best_err < 0.0 || err < best_err) {
            best_err = err;
            best_b = b;
            for (int i = 0; i < 4; ++i) best_k[i] = ks[i];
        }
    }

    const int e8 = clampi_d(e0 + best_b + 127, 0, 254);
    const double s = pow2(e8 - 127);
    uint8_t* out = a.codes + gid * 16;
    uint32_t mb = 0;
    for (int sl = 0; sl < 4; ++sl) {
        const int64_t c = c0 + 8 * sl;
        uint32_t nib = 0;                              /* eight codes, four bytes */
        if (c < c1) {
            mb |= (uint32_t)best_k[sl] << (2 * sl);
            const double sm = s * (1.0 + 0.25 * (double)best_k[sl]);
            for (int64_t j = c; j < c + 8 && j < c1; ++j)
                nib |= (uint32_t)code_of(w[j], sm) << (4 * (int)(j - c));
        }
        out[4 * sl + 0] = (uint8_t)nib;
        out[4 * sl + 1] = (uint8_t)(nib >> 8);
        out[4 * sl + 2] = (uint8_t)(nib >> 16);
        out[4 * sl + 3] = (uint8_t)(nib >> 24);
    }
    a.scale[gid] = (uint8_t)e8;
    a.meta[gid] = (uint8_t)mb;
}

std::string hip_fail(const char* what, hipError_t e) {
    return std::string(what) + ": " + hipGetErrorString(e);
}

#define LQ_HIP(x)                                                                                 \
    do {                                                                                          \
        const hipError_t e_ = (x);                                                                \
        if (e_ != hipSuccess) { *why = hip_fail(#x, e_); return RAD_E_DEVICE; }                   \
    } while (0)

/* Floats a launch: 256 MB of weight on the card and as much pinned beside it. */
constexpr int64_t kChunk = (int64_t)64 << 20;

/* One card's buffers, kept between calls (a recipe makes thousands of small ones) and grown on
 * demand. Every copy goes through pinned memory, as lq_tcq_gpu.hip's do. */
struct Card {
    std::mutex mu;
    float* dw = nullptr;
    uint8_t* dout = nullptr;
    float* hw = nullptr;
    uint8_t* hout = nullptr;
    size_t w_cap = 0, out_cap = 0;

    int fit(size_t floats, size_t out_bytes, std::string* why) {
        if (floats > w_cap) {
            if (dw) (void)hipFree(dw);
            if (hw) (void)hipHostFree(hw);
            dw = nullptr; hw = nullptr; w_cap = 0;
            LQ_HIP(hipMalloc((void**)&dw, floats * sizeof(float)));
            LQ_HIP(hipHostMalloc((void**)&hw, floats * sizeof(float)));
            w_cap = floats;
        }
        if (out_bytes > out_cap) {
            if (dout) (void)hipFree(dout);
            if (hout) (void)hipHostFree(hout);
            dout = nullptr; hout = nullptr; out_cap = 0;
            LQ_HIP(hipMalloc((void**)&dout, out_bytes));
            LQ_HIP(hipHostMalloc((void**)&hout, out_bytes));
            out_cap = out_bytes;
        }
        return RAD_OK;
    }
};

Card& card(int slot) {
    static Card cards[16];
    return cards[slot & 15];
}

}  /* namespace */

int m2xfp_gpu(const float* src, int64_t rows, int64_t C, int adaptive, int wide, uint8_t* codes,
              uint8_t* scale, uint8_t* meta, std::string* why) {
    const std::vector<int>& devs = gpu_devices();
    if (devs.empty()) { *why = "no card was named"; return RAD_E_UNSUPPORTED; }
    if (rows <= 0 || C <= 0) return RAD_OK;
    static std::atomic<unsigned> turn{ 0 };
    const int slot = (int)(turn.fetch_add(1) % devs.size());
    Card& cd = card(slot);
    std::lock_guard<std::mutex> lock(cd.mu);
    LQ_HIP(hipSetDevice(devs[(size_t)slot]));

    const int64_t ng = (C + 31) / 32;
    const int64_t codes_row = (C + 1) / 2;            /* rad_enc_row_bytes(RAD_FP4E2M1, C) */
    const int64_t per = kChunk / C > 0 ? kChunk / C : 1;
    M2Args a{};
    a.C = C;
    a.ng = ng;
    a.lo = adaptive ? (wide ? -2 : -1) : 0;
    a.hi = adaptive ? (wide ? 2 : 1) : 0;
    for (int64_t r0 = 0; r0 < rows; r0 += per) {
        const int64_t n = rows - r0 < per ? rows - r0 : per;
        const size_t floats = (size_t)(n * C), groups = (size_t)(n * ng);
        const int st = cd.fit(floats, groups * 18, why);
        if (st != RAD_OK) return st;
        std::memcpy(cd.hw, src + r0 * C, floats * sizeof(float));
        LQ_HIP(hipMemcpy(cd.dw, cd.hw, floats * sizeof(float), hipMemcpyHostToDevice));
        a.w = cd.dw;
        a.codes = cd.dout;
        a.scale = cd.dout + groups * 16;
        a.meta = cd.dout + groups * 17;
        a.rows = n;
        constexpr unsigned kThreads = 256;
        hipLaunchKernelGGL(m2xfp_groups, dim3((unsigned)((groups + kThreads - 1) / kThreads)),
                           dim3(kThreads), 0, 0, a);
        LQ_HIP(hipGetLastError());
        LQ_HIP(hipMemcpy(cd.hout, cd.dout, groups * 18, hipMemcpyDeviceToHost));
        if (codes_row == ng * 16) {
            std::memcpy(codes + r0 * codes_row, cd.hout, groups * 16);
        } else {
            for (int64_t r = 0; r < n; ++r)
                std::memcpy(codes + (r0 + r) * codes_row, cd.hout + r * ng * 16,
                            (size_t)codes_row);
        }
        std::memcpy(scale + r0 * ng, cd.hout + groups * 16, groups);
        std::memcpy(meta + r0 * ng, cd.hout + groups * 17, groups);
    }
    return RAD_OK;
}

}  /* namespace lq */
