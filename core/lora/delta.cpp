/* delta.cpp -- see delta.h. */
#include "delta.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstring>

namespace rad::lora {
namespace {

constexpr float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

/* The e2m1 index nearest m >= 0, ties to the even index, saturating at 6. */
inline int e2m1_index(float m) {
    if (m <= 0.25f) return 0;
    if (m < 0.75f) return 1;
    if (m <= 1.25f) return 2;
    if (m < 1.75f) return 3;
    if (m <= 2.5f) return 4;
    if (m < 3.5f) return 5;
    if (m <= 5.0f) return 6;
    return 7;
}

/* One block of 32 at exponent byte e8: the codes (sign in bit 3) and the squared error. */
inline double encode_block(const float* v, int e8, uint8_t* idx) {
    const float up = std::ldexp(1.0f, 127 - e8), down = std::ldexp(1.0f, e8 - 127);
    double err = 0.0;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(v[i]);
        const int k = e2m1_index(a * up);
        idx[i] = (uint8_t)(k | (std::signbit(v[i]) && k ? 8 : 0));
        const double e = (double)a - (double)(kMag[k] * down);
        err += e * e;
    }
    return err;
}

}  /* namespace */

void dense_delta(const PackedSite& ps, int64_t N, int64_t K, int64_t R, std::vector<float>* d) {
    d->assign((size_t)(N * K), 0.0f);
    if (ps.empty) return;
    const int64_t r = ps.r_used > 0 && ps.r_used < R ? ps.r_used : R;
    std::vector<float> a((size_t)(r * K));
    for (size_t i = 0; i < a.size(); ++i) a[i] = rad_bf16_to_f32(ps.a[i]);
    for (int64_t y = 0; y < N; ++y) {
        const float s = ps.scale[(size_t)y];
        if (s == 0.0f) continue;
        float* row = d->data() + y * K;
        const uint16_t* b = ps.b.data() + y * R;
        for (int64_t j = 0; j < r; ++j) {
            const float x = rad_bf16_to_f32(b[j]) * s;
            if (x == 0.0f) continue;
            const float* aj = a.data() + j * K;
            for (int64_t k = 0; k < K; ++k) row[k] += x * aj[k];
        }
    }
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
            float amax = 0.0f;
            double ss = 0.0;
            for (int i = 0; i < 32; ++i) {
                const float a = std::fabs(v[i]);
                if (a > amax) amax = a;
                ss += (double)v[i] * v[i];
            }
            tot += ss;
            uint8_t idx[32], alt[32];
            int e8 = 0;
            if (amax > 0.0f && std::isfinite(amax)) {
                int ex = 0;
                std::frexp(amax, &ex);          /* amax = m 2^ex, m in [.5, 1): floor(log2) = ex - 1 */
                e8 = ex - 1 - 2 + 127;
                if (e8 < 0) e8 = 0;
                if (e8 > 254) e8 = 254;
                double e0 = encode_block(v, e8, idx);
                if (e8 < 254) {
                    const double e1 = encode_block(v, e8 + 1, alt);
                    if (e1 < e0) { e0 = e1; ++e8; std::memcpy(idx, alt, 32); }
                }
                err += e0;
            } else {
                std::memset(idx, 0, 32);
            }
            exps[n * nblk + blk] = (uint8_t)e8;
            uint8_t* cb = crow + blk * 16;
            for (int i = 0; i < 16; ++i) cb[i] = (uint8_t)(idx[2 * i] | (idx[2 * i + 1] << 4));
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
