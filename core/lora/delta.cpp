/* delta.cpp -- see delta.h. */
#include "delta.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rad::lora {
namespace {

constexpr float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

/* Compiled for AVX2 + FMA as well and picked at load: both loops below are the whole cost of a
 * delta (tens of GFLOP a weight), and the core's baseline is SSE2. */
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define RAD_DELTA_CLONES __attribute__((target_clones("arch=haswell", "default"), optimize("O3")))
#else
#define RAD_DELTA_CLONES
#endif

/* D[ny, kb] += B[ny, r] A[r, kb] with A's rows `as` apart and D's `ds` apart. The caller keeps
 * A's kb columns of every rank in cache, so this is r axpys of kb a row, four ranks at a time. */
RAD_DELTA_CLONES
void block_mm(const float* B, const float* A, float* D, int64_t ny, int64_t r, int64_t kb,
              int64_t as, int64_t ds) {
    for (int64_t y = 0; y < ny; ++y) {
        const float* b = B + y * r;
        float* __restrict d = D + y * ds;
        int64_t j = 0;
        for (; j + 4 <= r; j += 4) {
            const float x0 = b[j], x1 = b[j + 1], x2 = b[j + 2], x3 = b[j + 3];
            const float* a0 = A + j * as;
            const float* a1 = a0 + as;
            const float* a2 = a1 + as;
            const float* a3 = a2 + as;
            for (int64_t k = 0; k < kb; ++k) d[k] += x0 * a0[k] + x1 * a1[k] + x2 * a2[k] + x3 * a3[k];
        }
        for (; j < r; ++j) {
            const float x = b[j];
            const float* a = A + j * as;
            for (int64_t k = 0; k < kb; ++k) d[k] += x * a[k];
        }
    }
}

/* One block of 32 at the MX exponent and at one above it: the e2m1 index nearest each |v| (ties
 * to the even index, saturating at 6) with the sign in bit 3, and each choice's squared error.
 * Branch-free: the index is the count of thresholds passed, the magnitude a sum of their steps. */
RAD_DELTA_CLONES
void quantise_block(const float* v, float up0, float down0, uint8_t* c0, uint8_t* c1, float* e0,
                    float* e1) {
    const float up1 = up0 * 0.5f, down1 = down0 * 2.0f;
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(v[i]);
        const float m0 = a * up0, m1 = a * up1;
        const int h0 = (m0 > 0.25f) + (m0 >= 0.75f) + (m0 > 1.25f) + (m0 >= 1.75f);
        const int w0 = (m0 > 2.5f) + (m0 >= 3.5f);
        const int t0 = m0 > 5.0f;
        const int h1 = (m1 > 0.25f) + (m1 >= 0.75f) + (m1 > 1.25f) + (m1 >= 1.75f);
        const int w1 = (m1 > 2.5f) + (m1 >= 3.5f);
        const int t1 = m1 > 5.0f;
        const int k0 = h0 + w0 + t0, k1 = h1 + w1 + t1;
        const int neg = v[i] < 0.0f;
        c0[i] = (uint8_t)(k0 | ((neg & (k0 != 0)) << 3));
        c1[i] = (uint8_t)(k1 | ((neg & (k1 != 0)) << 3));
        const float d0 = a - (0.5f * (float)h0 + (float)w0 + 2.0f * (float)t0) * down0;
        const float d1 = a - (0.5f * (float)h1 + (float)w1 + 2.0f * (float)t1) * down1;
        s0 += d0 * d0;
        s1 += d1 * d1;
    }
    *e0 = s0;
    *e1 = s1;
}

}  /* namespace */

void dense_delta(const PackedSite& ps, int64_t N, int64_t K, int64_t R, std::vector<float>* d) {
    d->assign((size_t)(N * K), 0.0f);
    if (ps.empty) return;
    const int64_t r = ps.r_used > 0 && ps.r_used < R ? ps.r_used : R;
    std::vector<float> a((size_t)(r * K)), b((size_t)(N * r));
    for (size_t i = 0; i < a.size(); ++i) a[i] = rad_bf16_to_f32(ps.a[i]);
    for (int64_t y = 0; y < N; ++y) {
        const float s = ps.scale[(size_t)y];
        for (int64_t j = 0; j < r; ++j) b[(size_t)(y * r + j)] = rad_bf16_to_f32(ps.b[(size_t)(y * R + j)]) * s;
    }
    /* Blocked so the kb columns of every rank of A (r kb floats) stay in the second-level cache
     * while every row of B passes over them. */
    const int64_t kb = std::max<int64_t>(64, std::min<int64_t>(K, (int64_t)(256 * 1024) / std::max<int64_t>(1, r) / 8 * 8));
    for (int64_t k0 = 0; k0 < K; k0 += kb)
        block_mm(b.data(), a.data() + k0, d->data() + k0, N, r, std::min(kb, K - k0), K, K);
}

void add_kron(std::vector<float>* d, int64_t K, int64_t y_col, const float* w1, int64_t A,
              int64_t B, const uint16_t* w2, int64_t C, int64_t E, double strength) {
    std::vector<float> w2f((size_t)(C * E));
    for (size_t i = 0; i < w2f.size(); ++i) w2f[i] = rad_bf16_to_f32(w2[i]);
    for (int64_t i = 0; i < A; ++i)
        for (int64_t j = 0; j < B; ++j) {
            const float x = (float)(strength * (double)w1[i * B + j]);
            if (x == 0.0f) continue;
            for (int64_t c = 0; c < C; ++c) {
                float* row = d->data() + (y_col + i * C + c) * K + j * E;
                const float* src = w2f.data() + c * E;
                for (int64_t e = 0; e < E; ++e) row[e] += x * src[e];
            }
        }
}

double mxfp4_encode(const float* d, int64_t N, int64_t K, uint8_t* codes, uint8_t* exps) {
    const int64_t nblk = K / 32;
    double err = 0.0, tot = 0.0;
    for (int64_t n = 0; n < N; ++n) {
        const float* row = d + n * K;
        uint8_t* crow = codes + n * (K / 2);
        for (int64_t blk = 0; blk < nblk; ++blk) {
            const float* v = row + blk * 32;
            float amax = 0.0f, ss = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float a = std::fabs(v[i]);
                amax = a > amax ? a : amax;
                ss += v[i] * v[i];
            }
            tot += ss;
            uint8_t* cb = crow + blk * 16;
            if (!(amax > 0.0f) || !std::isfinite(amax)) {
                exps[n * nblk + blk] = 0;
                std::memset(cb, 0, 16);
                continue;
            }
            int ex = 0;
            std::frexp(amax, &ex);          /* amax = m 2^ex, m in [.5, 1): floor(log2) = ex - 1 */
            int e8 = std::clamp(ex - 1 - 2 + 127, 0, 253);
            uint8_t c0[32], c1[32];
            float e0 = 0.0f, e1 = 0.0f;
            quantise_block(v, std::ldexp(1.0f, 127 - e8), std::ldexp(1.0f, e8 - 127), c0, c1, &e0, &e1);
            const uint8_t* c = c0;
            if (e1 < e0) { c = c1; e0 = e1; ++e8; }
            err += e0;
            exps[n * nblk + blk] = (uint8_t)e8;
            for (int i = 0; i < 16; ++i) cb[i] = (uint8_t)(c[2 * i] | (c[2 * i + 1] << 4));
        }
    }
    return tot > 0.0 ? err / tot : 0.0;
}

void mxfp4_decode(const uint8_t* codes, const uint8_t* exps, int64_t N, int64_t K, float* out) {
    const int64_t nblk = K / 32;
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t byte = codes[n * (K / 2) + k / 2];
            const int c = (k & 1) ? byte >> 4 : byte & 15;
            const float m = kMag[c & 7] * std::ldexp(1.0f, (int)exps[n * nblk + k / 32] - 127);
            out[n * K + k] = (c & 8) ? -m : m;
        }
}

}  /* namespace rad::lora */
