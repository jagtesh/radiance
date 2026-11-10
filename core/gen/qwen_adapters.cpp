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
    RemoteVaeSettings settings_;
    provider::HttpClient client_;
    Tensor call(const char* op,const Tensor& t,const std::atomic<bool>& cancel) {
        Message request;
        request.metadata = {{"operation",op},{"options",nlohmann::json::object()},
                            {"expected_vae_sha256",settings_.expected_sha256}};
        request.tensors.emplace("input",t);
        auto reply = client_.call(request,cancel);
        if (reply.metadata.value("operation",std::string()) != op ||
            reply.metadata.value("vae_sha256",std::string()) != settings_.expected_sha256 ||
            !reply.tensors.count("output"))
            throw std::runtime_error("qwen VAE: incompatible provider identity or operation response");
        return std::move(reply.tensors.at("output"));
    }
public:
    explicit RemoteVae(RemoteVaeSettings s) : settings_(std::move(s)), client_(settings_.http) {
        if (settings_.expected_sha256.size() != 64 ||
            settings_.expected_sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::invalid_argument("qwen VAE: SHA256 weight identity required");
    }
    Tensor encode(const Tensor& t,const std::atomic<bool>& c) override { return call("encode",t,c); }
    Tensor decode(const Tensor& t,const std::atomic<bool>& c) override { return call("decode",t,c); }
};
}
std::unique_ptr<ConditioningAdapter> remote_conditioning(provider::HttpSettings s) {
    return std::make_unique<RemoteConditioning>(std::move(s));
}
std::unique_ptr<VaeAdapter> remote_vae(RemoteVaeSettings s) {
    return std::make_unique<RemoteVae>(std::move(s));
}
}
