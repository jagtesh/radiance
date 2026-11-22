#pragma once
#include "qwen_adapters.h"
#include "gen.h"
#include "mm/media.h"
#include <optional>
#include <map>

namespace rad::gen::qwen {

// Explicit auxiliary selection. No discovery, Python bridge, or implicit fallback.
struct Settings {
    provider::HttpSettings conditioning;
    RemoteVaeSettings vae;
    int32_t reference_resolution = 512;
    int32_t max_references = 16;
    std::map<std::string, std::vector<std::pair<std::string, double>>> lora_profiles;
    std::string default_lora_profile;
    std::pair<std::string, double> identity_required_lora;
    std::string identity_default_lora_profile;
    bool identity_reference_beside = false;
    std::vector<std::pair<std::string, double>> identity_default_loras;
};
Settings parse_settings(const std::string& json);
Settings load_settings(const std::string& path);
// The engine's settings: radiance.conf's image-encoder-url, image-vae-url, image-vae-sha256,
// lora-profile and image-edit-* options. Throws on a bad value.
Settings settings_from_config(const Config& cfg);

struct Canvas { int32_t width = 0, height = 0; };
struct Prepared {
    Message conditioning;
    std::vector<Tensor> reference_latents; // raw VAE BCHW, input order, not model-normalized
    // With the engine's own VAE encoder (encode_locally) the latents are not made here: the
    // prepared pictures, RGB F32 [1,H,W,3] in [0,1], go to the conditioning pass instead.
    std::vector<Tensor> reference_images;
    Tensor initial_latent;               // F32 BCHW zeros; noise belongs to the sampler
    Canvas canvas;
};

struct AuxiliaryRequest {
    std::string prompt, negative;
    std::vector<mm::Frame> references;
    bool size_explicit = false;
    std::optional<bool> identity_reference_beside;
    std::optional<Prepared> prepared;
};

struct ConditioningRows {
    int64_t count = 0, width = 0;
    std::vector<uint16_t> bf16;
    Layout layout;
};
ConditioningRows conditioning_rows(const Prepared&, const char* branch, int64_t max_rows);
// Raw VAE BCHW / BC1HW <-> DiT row-major [H*W,64], without the latent affine.
Canvas latent_canvas(const Tensor&);
std::vector<uint16_t> vae_rows_bf16(const Tensor&);
Tensor vae_bchw_bf16(const uint16_t* rows, int32_t latent_height, int32_t latent_width);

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
    /* The engine encodes reference pictures itself (--image-decode local with an encoder in the
     * container): prepare() hands the prepared pictures back and leaves the VAE service alone. */
    void encode_locally(bool on) { encode_locally_ = on; }
private:
    bool encode_locally_ = false;
    Settings settings_;
    std::unique_ptr<ConditioningAdapter> conditioning_;
    std::unique_ptr<VaeAdapter> vae_;
};

// RGB F32 [1,H,W,3] in [0,1], black letterboxing, PIL Lanczos, Python's
// ties-to-even dimension rounding. Explicit canvas applies to the first reference.
Tensor prepare_reference(const mm::Frame&, Canvas, bool pil_center = false);
Canvas reference_canvas(int32_t width, int32_t height, double resolution);

} // namespace rad::gen::qwen
