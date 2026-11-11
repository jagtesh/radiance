#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rad::gen::qwen {
// QwenImage21's ComfyUI ModelSamplingFlux (fixed mu=0.69, 10000 entries),
// with the Euler/simple schedule and denoise=1 used by both deployed workflows.
inline std::vector<float> comfy_sigmas(int32_t steps) {
    if (steps < 1 || steps > 200) throw std::invalid_argument("qwen: invalid step count");
    const double stride = 10000.0 / steps;
    const float e = float(std::exp(0.69));
    std::vector<float> s;
    s.reserve(size_t(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        const int k = 10000 - int(double(i) * stride);
        const float t = float(k) / 10000.0f;
        s.push_back((1.0f / (e + (1.0f / t - 1.0f))) * e);
    }
    s.push_back(0.0f);
    return s;
}
}
