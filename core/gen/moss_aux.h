#pragma once
#include "krea_aux.h"

namespace rad::gen::moss {
/* MOSS-Image's external pipeline, on the Krea text-to-image path of the driver: the encoder's
 * last hidden state, [1, tokens, 4096], as [tokens, 4096] rows for arch/mossimage's `te.taps`,
 * and FLUX.2's VAE over the 128-value packed latent. */
enum { kTextDim = 4096, kLatentChannels = 128 };
krea::ConditioningRows conditioning_rows(const provider::Message&, int64_t max_tokens,
                                         const char* branch = "positive");
/* [tokens, 128] packed rows as the VAE service's [1, 128, height, width] BF16 latent. */
provider::Tensor latent_bchw(const uint16_t* rows, int32_t height, int32_t width);
class Pipeline final : public krea::Pipeline {
public:
    explicit Pipeline(krea::Settings);
    std::array<krea::ConditioningRows, 2> prepare(const std::string& prompt, const std::string& negative,
                                                  bool has_negative, int64_t max_tokens,
                                                  const std::atomic<bool>& cancel) override;
    mm::FrameRGBA decode(const uint16_t* rows, int32_t height, int32_t width,
                         const std::atomic<bool>& cancel) override;
private:
    krea::ConditioningRows encode(const std::string& prompt, int64_t max_tokens,
                                  const std::atomic<bool>& cancel);
    provider::HttpClient encoder_;
    provider::VaeClient vae_;
};
}
