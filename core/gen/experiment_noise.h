/* Reproducible Gaussian intervention on a channel-last latent grid.
 * gaussian-grid-v1 draws on a coarse grid, interpolates to latent cell centres,
 * then normalizes the complete field before applying the optional spatial mask. */
#pragma once
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace rad::gen {

struct ExperimentMask {
    double x, y, width, height, feather;
};
struct ExperimentNoise {
    uint64_t seed = 0;
    double strength = 1;
    int grain = 1;
    std::optional<ExperimentMask> mask;
};
inline constexpr char experiment_noise_version[] = "gaussian-grid-v1";

inline bool experiment_noise_field(const ExperimentNoise& n, int width, int height, int channels,
                                   std::vector<float>& field, std::vector<float>& mask) {
    if (width < 1 || height < 1 || channels < 1 || channels > 256 ||
        uint64_t(width) * height > (1u << 24) / uint32_t(channels) ||
        !(n.strength >= 0 && n.strength <= 2) || n.grain < 1 || n.grain > 32) return false;
    if (n.mask) {
        const auto& m = *n.mask;
        if (!(m.x >= 0 && m.y >= 0 && m.width > 0 && m.height > 0 &&
              m.x + m.width <= 1.0000000001 && m.y + m.height <= 1.0000000001 &&
              m.feather >= 0 && m.feather <= 1)) return false;
    }
    const int cw = (width + n.grain - 1) / n.grain, ch = (height + n.grain - 1) / n.grain;
    std::vector<float> coarse(size_t(cw) * ch * channels);
    // SplitMix64 and Box-Muller, independent of the sampler's random stream.
    uint64_t state = n.seed;
    auto uniform = [&] {
        uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return (double((z ^ (z >> 31)) >> 12) + 0.5) * 0x1p-52;
    };
    for (size_t i = 0; i < coarse.size(); i += 2) {
        const double radius = std::sqrt(-2 * std::log(uniform()));
        const double theta = 6.2831853071795864769 * uniform();
        coarse[i] = float(radius * std::cos(theta));
        if (i + 1 < coarse.size()) coarse[i + 1] = float(radius * std::sin(theta));
    }
    mask.resize(size_t(width) * height);
    field.resize(mask.size() * channels);
    double sum = 0, squares = 0;
    for (int y = 0; y < height; ++y) {
        const double v = (y + 0.5) / height;
        const double gy = std::clamp(v * ch - 0.5, 0., double(ch - 1));
        const int y0 = int(gy), y1 = std::min(y0 + 1, ch - 1);
        for (int x = 0; x < width; ++x) {
            const size_t row = size_t(y) * width + x;
            const double u = (x + 0.5) / width;
            const double gx = std::clamp(u * cw - 0.5, 0., double(cw - 1));
            const int x0 = int(gx), x1 = std::min(x0 + 1, cw - 1);
            mask[row] = 1;
            if (n.mask) {
                const auto& m = *n.mask;
                const double edge = std::min({(u-m.x)*width, (m.x+m.width-u)*width,
                                              (v-m.y)*height, (m.y+m.height-v)*height});
                const double fade = m.feather * std::min(m.width*width, m.height*height);
                mask[row] = edge <= 0 ? 0 : fade > 0 ? float(std::min(1., edge/fade)) : 1;
            }
            for (int c = 0; c < channels; ++c) {
                auto at = [&](int i, int j) { return coarse[(size_t(j) * cw + i)*channels+c]; };
                const double a = std::lerp(double(at(x0,y0)), double(at(x1,y0)), gx-x0);
                const double b = std::lerp(double(at(x0,y1)), double(at(x1,y1)), gx-x0);
                const float value = float(std::lerp(a, b, gy-y0));
                field[row*channels+c] = value;
                sum += value;
                squares += double(value)*value;
            }
        }
    }
    const double mean = sum / field.size();
    const double variance = squares / field.size() - mean * mean;
    if (variance > 1e-14) {
        const double scale = 1 / std::sqrt(variance);
        for (float& v : field) v = float((v - mean) * scale);
    }
    return true;
}

inline bool experiment_refinement_noise(std::vector<uint16_t>& latent, int width, int height,
                                        uint64_t seed, int32_t step, float sigma) {
    ExperimentNoise noise;
    noise.seed = seed + uint64_t(step) * UINT64_C(0x9e3779b97f4a7c15);
    std::vector<float> field, mask;
    if (!experiment_noise_field(noise, width, height, 64, field, mask) ||
        latent.size() != field.size()) return false;
    for (size_t i = 0; i < latent.size(); ++i)
        latent[i] = rad_f32_to_bf16(std::lerp(rad_bf16_to_f32(latent[i]), field[i], sigma));
    return true;
}

} // namespace rad::gen
