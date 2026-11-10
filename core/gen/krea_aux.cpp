#include "krea_aux.h"
#include "rad_plugin.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rad::gen::krea {
std::vector<uint16_t> pack_vae_latent(const provider::Tensor& latent) {
    auto bad = [] { throw std::invalid_argument("krea: invalid raw VAE latent"); };
    const auto& shape = latent.shape;
    if ((shape.size() != 4 && shape.size() != 5) || shape[0] != 1 || shape[1] != 16 ||
        (shape.size() == 5 && shape[2] != 1)) bad();
    const size_t h = shape[shape.size()-2], w = shape.back();
    const size_t width = latent.dtype == "F32" ? 4 :
        (latent.dtype == "BF16" || latent.dtype == "F16" ? 2 : 0);
    if (!width || h < 2 || w < 2 || h > 256 || w > 256 || h % 2 || w % 2 ||
        latent.data.size() != 16 * h * w * width) bad();
    std::vector<uint16_t> out(16 * h * w);
    for (size_t c = 0; c < 16; ++c)
        for (size_t y = 0; y < h; ++y)
            for (size_t x = 0; x < w; ++x) {
                const size_t src = (c * h + y) * w + x;
                float v;
                if (width == 4) std::memcpy(&v, latent.data.data() + src * width, width);
                else {
                    uint16_t bits;
                    std::memcpy(&bits, latent.data.data() + src * width, width);
                    v = latent.dtype == "BF16" ? rad_bf16_to_f32(bits) : rad_f16_to_f32(bits);
                }
                if (!std::isfinite(v)) bad();
                const size_t dst = ((y / 2) * (w / 2) + x / 2) * 64 + c * 4 + (y % 2) * 2 + x % 2;
                out[dst] = rad_f32_to_bf16(v);
                if (!std::isfinite(rad_bf16_to_f32(out[dst]))) bad();
            }
    return out;
}

provider::Tensor unpack_vae_latent(const uint16_t* rows, int32_t height, int32_t width) {
    if (!rows || height < 1 || width < 1 || height > 128 || width > 128)
        throw std::invalid_argument("krea: invalid packed VAE latent geometry");
    const size_t h = size_t(height), w = size_t(width), h2 = h * 2, w2 = w * 2;
    provider::Tensor out{"BF16", {1, 16, 1, h2, w2}, std::vector<uint8_t>(16 * h2 * w2 * 2)};
    for (size_t y = 0; y < h2; ++y)
        for (size_t x = 0; x < w2; ++x)
            for (size_t c = 0; c < 16; ++c) {
                const size_t in = ((y / 2) * w + x / 2) * 64 + c * 4 + (y % 2) * 2 + x % 2;
                const size_t dst = (c * h2 + y) * w2 + x;
                std::memcpy(out.data.data() + dst * 2, rows + in, 2);
            }
    return out;
}

Encoder::Encoder(provider::HttpSettings settings) : client_(std::move(settings)) {}

ConditioningRows Encoder::encode(const std::string& prompt, int64_t max_tokens,
                                 const std::atomic<bool>& cancel) {
    provider::Message request;
    request.metadata = {{"prompt", prompt}, {"negative_prompt", ""},
                        {"images", nlohmann::json::array()}, {"keep_vision", true},
                        {"encode_negative", false}};
    return conditioning_rows(client_.call(request, cancel), max_tokens);
}

ConditioningRows conditioning_rows(const provider::Message& m, int64_t max_tokens) {
    auto bad = [] { throw std::invalid_argument("krea: invalid remote conditioning"); };
    auto it = m.tensors.find("positive.cond");
    if (!m.metadata.contains("positive") || !m.metadata.at("positive").is_object() ||
        m.metadata.at("positive").contains("attention_mask") ||
        m.tensors.count("positive.attention_mask") || it == m.tensors.end()) bad();
    const auto& t = it->second;
    constexpr uint64_t features = 12 * 2560;
    if (max_tokens < 1 || t.shape.size() != 3 || t.shape[0] != 1 || !t.shape[1] ||
        t.shape[1] > uint64_t(max_tokens) || t.shape[2] != features) bad();
    const size_t width = t.dtype == "F32" ? 4 : (t.dtype == "BF16" || t.dtype == "F16" ? 2 : 0);
    if (!width || t.shape[1] > (256ull << 20) / (features * width) ||
        t.data.size() != t.shape[1] * features * width) bad();
    ConditioningRows out;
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
}
