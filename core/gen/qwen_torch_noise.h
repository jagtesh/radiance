#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rad::gen {
// Contiguous F32 draw used by the ComfyUI CPU noise generator.
std::vector<float> torch_cpu_noise_bchw(uint64_t seed, size_t count);
}

namespace rad::gen::qwen {
// CPU PyTorch's AVX2/FMA normal_fill for [1,64,H,W] F32, transposed to
// native [H*W,64]. This is a reference-specific helper, not a GPU RNG.
// Refuses unsupported CPUs and invalid geometry rather than changing streams.
std::vector<float> torch_cpu_noise(uint64_t seed, int32_t height, int32_t width);
}
