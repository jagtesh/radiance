#pragma once
#include "krea_aux.h"
#include <cstdint>
#include <vector>

namespace rad::gen::kroma_enhance {
bool valid_geometry(int32_t width, int32_t height);
inline int32_t sample_side(int32_t pixels) { return pixels / 8 * 8; }
// KSampler Euler/simple, denoise=0.25, Krea2's 10000-entry Flux table and mu 1.15.
// `steps` is the requested number of evaluations, not the expanded table length.
std::vector<float> sigmas(int32_t steps);

// Center-crop the decoded RGB source to the VAE's grid and convert to F32 BHWC.
provider::Tensor pixels(const mm::Frame& source);
void require_output_geometry(const mm::Frame& source, const mm::FrameRGBA& output);
mm::FrameRGBA restore_canvas(const mm::Frame& source, mm::FrameRGBA cropped);

// CONST flow initialization, after Wan21 process_in. Both inputs must be in the same
// tensor order and precision. The caller supplies PyTorch-compatible seeded CPU noise.
std::vector<float> initialize(const std::vector<float>& normalized_latent,
                              const std::vector<float>& noise, float sigma);

std::vector<uint16_t> initial_rows(const provider::Tensor& latent, int32_t height, int32_t width,
                                   uint64_t seed, float sigma);
provider::Tensor vae_latent(const uint16_t* normalized_rows, int32_t height, int32_t width);

struct Prepared {
    krea::ConditioningRows conditioning;
    std::vector<uint16_t> state;
};

class Pipeline {
public:
    explicit Pipeline(krea::Settings);
    Prepared prepare(const mm::Frame&, const std::string& prompt, int64_t max_tokens,
                     uint64_t seed, float sigma, const std::atomic<bool>& cancel);
    mm::FrameRGBA decode(const uint16_t* normalized_rows, const mm::Frame& source,
                        const std::atomic<bool>& cancel);
private:
    krea::Encoder encoder_;
    provider::VaeClient vae_;
};
}
