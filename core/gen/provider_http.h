#pragma once
#include "provider_wire.h"
#include <atomic>
#include <memory>

namespace rad::gen::provider {
struct HttpSettings {
    std::string origin; // Explicit http://host:port; direct HTTP, no SSH transport.
    std::string path = "/encode";
    std::string api_key_env; // Optional environment variable containing the Bearer key.
    int64_t connect_ms = 10000, operation_ms = 600000, idle_ms = 600000;
    Limits limits;
};
/* One connection per client, serialized callers; create a bounded pool for concurrency.
 * No replay after failure, redirect, local fallback, or tensor conversion. */
class HttpClient {
public:
    explicit HttpClient(HttpSettings);
    ~HttpClient();
    Message call(const Message&, const std::atomic<bool>& cancel);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// Shared VAE wire protocol, independent of model architecture and latent shape.
class VaeClient {
public:
    VaeClient(HttpSettings, std::string expected_sha256);
    Tensor encode(const Tensor&, const std::atomic<bool>& cancel);
    Tensor decode(const Tensor&, const std::atomic<bool>& cancel);
private:
    Tensor call(const char* operation, const Tensor&, const std::atomic<bool>&);
    std::string expected_sha256_;
    HttpClient client_;
};
}
