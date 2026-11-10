#pragma once
#include "qwen_adapters.h"
#include "mm/media.h"
#include <optional>

namespace rad::gen::qwen {

// Explicit auxiliary selection. No discovery, Python bridge, or implicit fallback.
struct Settings {
    provider::HttpSettings conditioning;
    RemoteVaeSettings vae;
    int32_t reference_resolution = 512;
    int32_t max_references = 16;
};
Settings parse_settings(const std::string& json);
Settings load_settings(const std::string& path);

struct Canvas { int32_t width = 0, height = 0; };
struct Prepared {
    Message conditioning;
    std::vector<Tensor> reference_latents; // raw VAE BCHW, input order, not model-normalized
    Tensor initial_latent;               // F32 BCHW zeros; noise belongs to the sampler
    Canvas canvas;
};

// Native replacements for qwen_edit's letterboxing and the Qwen image/VAE auxiliary
// stages. Does not load model weights. The pass driver owns denoising and admission.
class AuxiliaryPipeline {
public:
    explicit AuxiliaryPipeline(Settings);
    AuxiliaryPipeline(Settings, std::unique_ptr<ConditioningAdapter>, std::unique_ptr<VaeAdapter>);
    Prepared prepare(const std::string& prompt, const std::string& negative,
                     const std::vector<mm::Frame>& references, std::optional<Canvas> canvas,
                     bool encode_negative, const std::atomic<bool>& cancel);
    // The sampler supplies raw VAE-space latents (normalization already undone).
    mm::FrameRGBA decode(const Tensor&, const std::atomic<bool>& cancel);
private:
    Settings settings_;
    std::unique_ptr<ConditioningAdapter> conditioning_;
    std::unique_ptr<VaeAdapter> vae_;
};

// RGB F32 [1,H,W,3] in [0,1], black letterboxing, PIL Lanczos, Python's
// ties-to-even dimension rounding. Explicit canvas applies to the first reference.
Tensor prepare_reference(const mm::Frame&, Canvas, bool pil_center = false);
Canvas reference_canvas(int32_t width, int32_t height, double resolution);

} // namespace rad::gen::qwen
