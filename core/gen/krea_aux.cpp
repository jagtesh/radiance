#include "krea_aux.h"
#include "rad_plugin.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rad::gen::krea {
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
