#pragma once
#include "provider_http.h"
#include <atomic>
#include <memory>

namespace rad::gen::qwen {
using provider::Tensor;
using provider::Message;
struct ConditioningInput {
    std::string positive, negative;
    std::vector<Tensor> images; // prepared BHWC pixels, input order
    bool encode_negative = true;
    bool reference_latents = false;
};
class ConditioningAdapter {
public:
    virtual ~ConditioningAdapter() = default;
    virtual Message encode(const ConditioningInput&, const std::atomic<bool>&) = 0;
};
class VaeAdapter {
public:
    virtual ~VaeAdapter() = default;
    virtual Tensor encode(const Tensor&, const std::atomic<bool>&) = 0;
    virtual Tensor decode(const Tensor&, const std::atomic<bool>&) = 0;
};
struct RemoteVaeSettings {
    provider::HttpSettings http;
    std::string expected_sha256;
};
std::unique_ptr<ConditioningAdapter> remote_conditioning(provider::HttpSettings);
std::unique_ptr<VaeAdapter> remote_vae(RemoteVaeSettings);
}
