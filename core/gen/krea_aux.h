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
class Encoder {
public:
    explicit Encoder(provider::HttpSettings settings);
    ConditioningRows encode(const std::string& prompt, int64_t max_tokens,
                            const std::atomic<bool>& cancel);
private:
    provider::HttpClient client_;
};
}
