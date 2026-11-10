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
}
