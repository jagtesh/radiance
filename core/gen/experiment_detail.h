/* Krea2 detail passes run on a padded crop at twice the source token density. */
#pragma once

#include "latent_stage.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad::gen {

struct DetailRect {
    int x = 0, y = 0, width = 0, height = 0;
};

struct ExperimentDetail {
    DetailRect selection, grid;
    int source_width = 0, source_height = 0, display_scale = 0;
    int target = 0, completed = 0;
    uint64_t seed = 0;
    std::vector<uint8_t> mask;
    std::string resume_path;
    std::vector<std::string> layers;
    uint64_t fingerprint = 0;
    std::vector<uint8_t> alpha;
    std::vector<float> anchor, noise;
    std::vector<uint16_t> clean;
};

inline float detail_sigma(int step) {
    // A decreasing schedule with no horizon, so extending a prefix keeps its original sigmas.
    return 0.18f / (1.0f + 0.12f * float(step));
}

inline uint16_t detail_blend(float anchor, uint16_t candidate, uint8_t alpha) {
    if (alpha == 255) return candidate;
    if (alpha == 0) return rad_f32_to_bf16(anchor);
    return rad_f32_to_bf16(std::lerp(anchor, rad_bf16_to_f32(candidate), alpha / 255.0f));
}

inline bool detail_geometry(ExperimentDetail& detail, int width, int height) {
    const int scale = detail.source_width == width && detail.source_height == height ? 1
                    : int64_t(detail.source_width) == 2 * int64_t(width) &&
                      int64_t(detail.source_height) == 2 * int64_t(height) ? 2 : 0;
    const auto& s = detail.selection;
    if (!scale || s.x < 0 || s.y < 0 || s.width <= 0 || s.height <= 0 ||
        int64_t(s.x) + s.width > detail.source_width || int64_t(s.y) + s.height > detail.source_height ||
        (!detail.mask.empty() && detail.mask.size() != size_t(s.width) * s.height)) return false;
    detail.display_scale = scale;
    const int source_token = 16 * scale;
    const int tokens_w = width / 16, tokens_h = height / 16;
    constexpr int padding = 4; // Four source tokens of context on each available side.
    const int x = std::max(0, s.x / source_token - padding);
    const int y = std::max(0, s.y / source_token - padding);
    const int right = std::min(tokens_w, (s.x + s.width - 1) / source_token + 1 + padding);
    const int bottom = std::min(tokens_h, (s.y + s.height - 1) / source_token + 1 + padding);
    detail.grid = {2 * x, 2 * y, 2 * (right - x), 2 * (bottom - y)};
    return true;
}

inline bool detail_alpha(ExperimentDetail& detail) {
    const auto& g = detail.grid;
    const auto& s = detail.selection;
    const int cell = 4 * detail.display_scale;
    detail.alpha.resize(size_t(g.width) * g.height * 4);
    bool selected = false;
    for (int y = 0; y < 2 * g.height; ++y) {
        for (int x = 0; x < 2 * g.width; ++x) {
            const int px = (2 * g.x + x) * cell;
            const int py = (2 * g.y + y) * cell;
            unsigned total = 0;
            for (int iy = std::max(py, s.y); iy < std::min(py + cell, s.y + s.height); ++iy)
                for (int ix = std::max(px, s.x); ix < std::min(px + cell, s.x + s.width); ++ix)
                    total += detail.mask.empty() ? 255 : detail.mask[size_t(iy - s.y) * s.width + ix - s.x];
            const size_t i = (size_t(y / 2) * g.width + x / 2) * 4 + (y % 2) * 2 + x % 2;
            detail.alpha[i] = total ? std::max(1u, (total + cell * cell / 2) / (cell * cell)) : 0;
            selected |= total != 0;
        }
    }
    return selected;
}

}  // namespace rad::gen
