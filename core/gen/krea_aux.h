#pragma once
#include "provider_http.h"
#include "mm/media.h"
#include <array>
#include <cstdint>
#include <vector>

namespace rad::gen::krea {
// Mac Krea conditioning is [1, tokens, 12 * 2560] after the encoder has
// removed its system prefix. Radiance's text fusion reads [tokens * 12, 2560].
struct ConditioningRows {
    int64_t tokens = 0;
    std::vector<uint16_t> bf16;
};
ConditioningRows conditioning_rows(const provider::Message&, int64_t max_tokens,
                                    const char* branch = "positive", bool ignore_mask = false);
void rebalance(ConditioningRows&, int32_t options);
// The denoiser packs each 2x2 VAE patch as [channel, y, x] within a row.
// Input is already denormalized; output is raw VAE-space BC1HW BF16.
provider::Tensor unpack_vae_latent(const uint16_t* rows, int32_t height, int32_t width,
                                  int32_t crop_height = 0, int32_t crop_width = 0);
/* `keep_twice`: a picture the decoder made at twice the size stays that size (see krea_aux.cpp). */
mm::FrameRGBA decoded_pixels(const provider::Tensor&, int32_t pixel_height, int32_t pixel_width,
                             bool keep_twice = false);
// Convert raw VAE BCHW or BC1HW back to packed BF16 rows; normalization is
// applied separately by the model before a reference enters the denoiser.
std::vector<uint16_t> pack_vae_latent(const provider::Tensor&);
class Encoder {
public:
    explicit Encoder(provider::HttpSettings settings);
    ConditioningRows encode(const std::string& prompt, int64_t max_tokens,
                            const std::atomic<bool>& cancel);
private:
    provider::HttpClient client_;
};
struct Settings {
    provider::HttpSettings conditioning, vae;
    std::string vae_sha256;
    bool identity_reference_beside = false;
};
class Pipeline {
public:
    explicit Pipeline(Settings);
    virtual ~Pipeline() = default;
    virtual std::array<ConditioningRows, 2> prepare(const std::string& prompt, const std::string& negative,
                                            bool has_negative, int64_t max_tokens,
                                            const std::atomic<bool>& cancel);
    virtual mm::FrameRGBA decode(const uint16_t* denormalized_rows, int32_t height, int32_t width,
                         const std::atomic<bool>& cancel);
private:
    Encoder encoder_;
    provider::VaeClient vae_;
};
}
