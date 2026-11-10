#include "qwen_adapters.h"
#include <cstring>
#include <stdexcept>

namespace rad::gen::qwen {
namespace {
class RemoteConditioning final : public ConditioningAdapter {
    provider::HttpClient client_;
public:
    explicit RemoteConditioning(provider::HttpSettings s) : client_(std::move(s)) {}
    Message encode(const ConditioningInput& in, const std::atomic<bool>& cancel) override {
        if (in.images.size() > 16) throw std::invalid_argument("qwen: at most 16 references");
        Message request;
        auto records = nlohmann::json::array();
        for (size_t i = 0; i < in.images.size(); ++i) {
            const auto& t = in.images[i];
            if (t.shape.size() != 4 || t.shape[0] != 1 || (t.shape[3] != 3 && t.shape[3] != 4))
                throw std::invalid_argument("qwen: encoder image must be BHWC");
            records.push_back(nullptr);
            request.tensors.emplace("image_"+std::to_string(i),t);
        }
        request.metadata = {{"prompt",in.positive},{"negative_prompt",in.negative},
            {"images",records},{"keep_vision",!in.reference_latents},{"encode_negative",in.encode_negative}};
        auto result = client_.call(request,cancel);
        for (const auto* branch : {"positive","negative"}) {
            if (std::strcmp(branch,"negative") == 0 && !in.encode_negative) continue;
            auto it = result.tensors.find(std::string(branch)+".cond");
            if (!result.metadata.contains(branch) || it == result.tensors.end() ||
                it->second.shape.size() != 3 || it->second.shape[0] != 1 ||
                it->second.shape[2] != 4096)
                throw std::runtime_error("qwen: incompatible conditioning response");
        }
        return result;
    }
};
class RemoteVae final : public VaeAdapter {
    provider::VaeClient client_;
public:
    explicit RemoteVae(RemoteVaeSettings s)
        : client_(std::move(s.http), std::move(s.expected_sha256)) {}
    Tensor encode(const Tensor& t,const std::atomic<bool>& c) override { return client_.encode(t,c); }
    Tensor decode(const Tensor& t,const std::atomic<bool>& c) override { return client_.decode(t,c); }
};
}
std::unique_ptr<ConditioningAdapter> remote_conditioning(provider::HttpSettings s) {
    return std::make_unique<RemoteConditioning>(std::move(s));
}
std::unique_ptr<VaeAdapter> remote_vae(RemoteVaeSettings s) {
    return std::make_unique<RemoteVae>(std::move(s));
}
}
