#include "moss_aux.h"
#include "rad_plugin.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rad::gen::moss {
krea::ConditioningRows conditioning_rows(const provider::Message& m, int64_t max_tokens,
                                         const char* branch) {
    auto bad = [] { throw std::invalid_argument("moss: invalid remote conditioning"); };
    const std::string name(branch);
    auto it = m.tensors.find(name + ".cond");
    if (it == m.tensors.end()) bad();
    const auto& t = it->second;
    constexpr uint64_t features = kTextDim;
    if (max_tokens >= 1 && t.shape.size() == 3 && t.shape[1] > uint64_t(max_tokens))
        throw std::invalid_argument("moss: the prompt encodes to " + std::to_string(t.shape[1]) +
                                    " rows; this model takes " + std::to_string(max_tokens));
    if (max_tokens < 1 || t.shape.size() != 3 || t.shape[0] != 1 || !t.shape[1] ||
        t.shape[2] != features) bad();
    const size_t width = t.dtype == "F32" ? 4 : (t.dtype == "BF16" || t.dtype == "F16" ? 2 : 0);
    if (!width || t.data.size() != t.shape[1] * features * width) bad();
    krea::ConditioningRows out;
    out.tokens = int64_t(t.shape[1]);
    out.bf16.resize(size_t(t.shape[1] * features));
    for (size_t i = 0; i < out.bf16.size(); ++i) {
        float v;
        if (width == 4) std::memcpy(&v, t.data.data() + i * width, width);
        else {
            uint16_t bits;
            std::memcpy(&bits, t.data.data() + i * width, width);
            v = t.dtype == "BF16" ? rad_bf16_to_f32(bits) : rad_f16_to_f32(bits);
        }
        if (!std::isfinite(v)) bad();
        out.bf16[i] = rad_f32_to_bf16(v);
        if (!std::isfinite(rad_bf16_to_f32(out.bf16[i]))) bad();
    }
    return out;
}

provider::Tensor latent_bchw(const uint16_t* rows, int32_t height, int32_t width) {
    if (!rows || height < 1 || width < 1 || height > 128 || width > 128)
        throw std::invalid_argument("moss: invalid packed latent geometry");
    const size_t h = size_t(height), w = size_t(width), C = kLatentChannels;
    provider::Tensor out{"BF16", {1, C, h, w}, std::vector<uint8_t>(C * h * w * 2)};
    for (size_t i = 0; i < h * w; ++i)
        for (size_t c = 0; c < C; ++c)
            std::memcpy(out.data.data() + (c * h * w + i) * 2, rows + i * C + c, 2);
    return out;
}

Pipeline::Pipeline(krea::Settings s)
    : krea::Pipeline(s), encoder_(s.conditioning), vae_(s.vae, s.vae_sha256) {}

krea::ConditioningRows Pipeline::encode(const std::string& prompt, int64_t max_tokens,
                                        const std::atomic<bool>& cancel) {
    provider::Message request;
    request.metadata = {{"prompt", prompt}, {"negative_prompt", ""},
                        {"images", nlohmann::json::array()}, {"encode_negative", false}};
    return conditioning_rows(encoder_.call(request, cancel), max_tokens);
}

std::array<krea::ConditioningRows, 2> Pipeline::prepare(const std::string& prompt,
                                                        const std::string& negative,
                                                        bool has_negative, int64_t max_tokens,
                                                        const std::atomic<bool>& cancel) {
    std::array<krea::ConditioningRows, 2> out;
    out[0] = encode(prompt, max_tokens, cancel);
    if (has_negative) out[1] = encode(negative, max_tokens, cancel);
    return out;
}

mm::FrameRGBA Pipeline::decode(const uint16_t* rows, int32_t height, int32_t width,
                               const std::atomic<bool>& cancel) {
    return krea::decoded_pixels(vae_.decode(latent_bchw(rows, height, width), cancel), height * 16,
                                width * 16, false);
}
}
