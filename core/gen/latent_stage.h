/* Staged-resolution denoising: moving a clean latent estimate to a larger token grid.
 *
 * A generation may run its opening steps on a smaller canvas (Request::stages). At a stage
 * boundary the driver reads the sampler's clean estimate, resizes it here, and puts it back on
 * the flow interpolation at the next step's sigma with fresh noise:
 *     x = (1 - sigma) * resize(x0) + sigma * noise
 * Resizing the noisy latent instead would smooth its noise and leave it under-noised for the
 * sigma the denoiser is told.
 *
 * Rows are the image generators' packed latent: one row a token, 64 values, value
 * c * 4 + py * 2 + px of token (y, x) is channel c at latent pixel (2y + py, 2x + px).
 */
#pragma once

#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rad::gen {

namespace stage_detail {

/* Keys' cubic convolution, a = -0.5 (Catmull-Rom): the taps and first source index for output
 * `i` of `n_out` over `n_in`, pixel centres aligned. Upscaling only, so the support is 4 taps. */
inline void cubic_taps(int i, int n_in, int n_out, int idx[4], float w[4]) {
    const double src = (i + 0.5) * double(n_in) / n_out - 0.5;
    const int base = int(std::floor(src));
    const double t = src - base;
    auto k = [](double x) {
        x = std::fabs(x);
        if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
        if (x < 2) return ((-0.5 * x + 2.5) * x - 4) * x + 2;
        return 0.0;
    };
    for (int j = 0; j < 4; ++j) {
        idx[j] = std::clamp(base - 1 + j, 0, n_in - 1);
        w[j] = float(k(t + 1 - j));
    }
}

inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

}  // namespace stage_detail

/* `rows` is an [h, w] token grid; the result is its bicubic resize to [nh, nw] tokens, in f32.
 * Empty when a grid is not positive or the target is smaller than the source. */
inline std::vector<float> stage_resize(const uint16_t* rows, int h, int w, int nh, int nw) {
    if (h <= 0 || w <= 0 || nh < h || nw < w) return {};
    const int H = 2 * h, W = 2 * w, NH = 2 * nh, NW = 2 * nw;
    std::vector<int> xi(size_t(NW) * 4), yi(size_t(NH) * 4);
    std::vector<float> xw(size_t(NW) * 4), yw(size_t(NH) * 4);
    for (int x = 0; x < NW; ++x) stage_detail::cubic_taps(x, W, NW, &xi[size_t(x) * 4], &xw[size_t(x) * 4]);
    for (int y = 0; y < NH; ++y) stage_detail::cubic_taps(y, H, NH, &yi[size_t(y) * 4], &yw[size_t(y) * 4]);
    std::vector<float> out(size_t(nh) * nw * 64);
    std::vector<float> plane(size_t(H) * W), wide(size_t(H) * NW);
    for (int c = 0; c < 16; ++c) {
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                plane[size_t(y) * W + x] =
                    rad_bf16_to_f32(rows[(size_t(y / 2) * w + x / 2) * 64 + c * 4 + (y % 2) * 2 + x % 2]);
        for (int y = 0; y < H; ++y) {
            const float* in = &plane[size_t(y) * W];
            float* o = &wide[size_t(y) * NW];
            for (int x = 0; x < NW; ++x) {
                const int* i = &xi[size_t(x) * 4];
                const float* k = &xw[size_t(x) * 4];
                o[x] = in[i[0]] * k[0] + in[i[1]] * k[1] + in[i[2]] * k[2] + in[i[3]] * k[3];
            }
        }
        for (int y = 0; y < NH; ++y) {
            const int* i = &yi[size_t(y) * 4];
            const float* k = &yw[size_t(y) * 4];
            const float* r0 = &wide[size_t(i[0]) * NW];
            const float* r1 = &wide[size_t(i[1]) * NW];
            const float* r2 = &wide[size_t(i[2]) * NW];
            const float* r3 = &wide[size_t(i[3]) * NW];
            for (int x = 0; x < NW; ++x)
                out[(size_t(y / 2) * nw + x / 2) * 64 + c * 4 + (y % 2) * 2 + x % 2] =
                    r0[x] * k[0] + r1[x] * k[1] + r2[x] * k[2] + r3[x] * k[3];
        }
    }
    return out;
}

/* The clean estimate `rows` ([h, w] tokens) as the continuation latent of an [nh, nw] grid at
 * `sigma`: resized, then interpolated towards seeded unit Gaussian noise. */
inline std::vector<uint16_t> stage_continue(const uint16_t* rows, int h, int w, int nh, int nw,
                                            float sigma, uint64_t seed) {
    const std::vector<float> clean = stage_resize(rows, h, w, nh, nw);
    std::vector<uint16_t> out(clean.size());
    uint64_t state = seed ^ UINT64_C(0x5374616765645265);
    const double two_pi = 6.283185307179586;
    for (size_t i = 0; i < clean.size(); i += 2) {
        /* Box-Muller on two 53-bit uniforms; u1 in (0, 1]. */
        const double u1 = (double(stage_detail::splitmix64(state) >> 11) + 1.0) * (1.0 / 9007199254740992.0);
        const double u2 = double(stage_detail::splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
        const double r = std::sqrt(-2.0 * std::log(u1));
        const float n0 = float(r * std::cos(two_pi * u2)), n1 = float(r * std::sin(two_pi * u2));
        out[i] = rad_f32_to_bf16((1.0f - sigma) * clean[i] + sigma * n0);
        if (i + 1 < clean.size()) out[i + 1] = rad_f32_to_bf16((1.0f - sigma) * clean[i + 1] + sigma * n1);
    }
    return out;
}

}  // namespace rad::gen
