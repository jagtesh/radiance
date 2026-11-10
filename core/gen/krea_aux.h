#pragma once
#include "provider_http.h"
#include <cstdint>
#include <vector>

namespace rad::gen::krea {
// Mac Krea conditioning is [1, tokens, 12 * 2560] after the encoder has
// removed its system prefix. Radiance's text fusion reads [tokens * 12, 2560].
struct ConditioningRows {
    int64_t tokens = 0;
    std::vector<uint16_t> bf16;
};
ConditioningRows conditioning_rows(const provider::Message&, int64_t max_tokens);
// The denoiser packs each 2x2 VAE patch as [channel, y, x] within a row.
// Input is already denormalized; output is raw VAE-space BC1HW BF16.
provider::Tensor unpack_vae_latent(const uint16_t* rows, int32_t height, int32_t width);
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
}
