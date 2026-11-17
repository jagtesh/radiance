#include "provider_http.h"
#include <cpp-httplib/httplib.h>
#include <chrono>
#include <condition_variable>
#include <thread>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

namespace rad::gen::provider {
struct HttpClient::Impl {
    HttpSettings settings;
    httplib::Client client;
    std::timed_mutex mutex;
    explicit Impl(HttpSettings s) : settings(std::move(s)), client(settings.origin) {
        if (settings.origin.rfind("http://",0) != 0 || !client.is_valid() ||
            settings.path.empty() || settings.path[0] != '/' ||
            settings.connect_ms <= 0 || settings.operation_ms <= 0 || settings.idle_ms <= 0)
            throw std::invalid_argument("provider: invalid HTTP transport configuration");
        client.set_connection_timeout(std::chrono::milliseconds(settings.connect_ms));
        client.set_read_timeout(std::chrono::milliseconds(settings.idle_ms));
        client.set_write_timeout(std::chrono::milliseconds(settings.idle_ms));
        client.set_max_timeout(std::chrono::milliseconds(settings.operation_ms));
        client.set_keep_alive(true);
        client.set_follow_location(false);
        if (!settings.api_key_env.empty()) {
            const char* key = std::getenv(settings.api_key_env.c_str());
            if (!key || !*key || std::string(key).find_first_of("\r\n") != std::string::npos)
                throw std::invalid_argument("provider: API key environment variable is unset, empty or invalid");
            client.set_bearer_token_auth(key);
        }
    }
};
HttpClient::HttpClient(HttpSettings s) : impl_(new Impl(std::move(s))) {}
HttpClient::~HttpClient() = default;
Message HttpClient::call(const Message& m, const std::atomic<bool>& cancel) {
    auto& p = *impl_;
    std::unique_lock<std::timed_mutex> lock(p.mutex,std::defer_lock);
    while (!lock.try_lock_for(std::chrono::milliseconds(10)))
        if (cancel.load()) throw std::runtime_error("provider: cancelled before dispatch");
    if (cancel.load()) throw std::runtime_error("provider: cancelled before dispatch");
    auto payload = pack(m,p.settings.limits);
    std::vector<uint8_t> response;
    bool oversized = false;
    // Interrupt a blocked socket read too, not merely callbacks after the response arrives.
    // The watcher is joined before releasing p.mutex, so it cannot stop the next caller's socket.
    std::mutex cancel_mu;
    std::condition_variable_any cancel_cv;
    std::jthread watch([&](std::stop_token stop) {
        std::unique_lock<std::mutex> lk(cancel_mu);
        while (!stop.stop_requested()) {
            if (cancel.load()) p.client.stop();
            cancel_cv.wait_for(lk, stop, std::chrono::milliseconds(10), [] { return false; });
        }
    });
    auto result = p.client.Post(p.settings.path, httplib::Headers{},payload.size(),
        [&](size_t off, size_t len, httplib::DataSink& sink) {
            if (cancel.load() || off > payload.size() || len > payload.size()-off) return false;
            return sink.write(reinterpret_cast<const char*>(payload.data()+off),len);
        }, "application/octet-stream",
        [&](const char* data,size_t len) {
            if (len > p.settings.limits.payload_bytes-response.size()) { oversized = true; return false; }
            if (cancel.load()) return false;
            response.insert(response.end(),data,data+len);
            return true;
        });
    if (cancel.load()) throw std::runtime_error("provider: cancelled; response discarded");
    if (oversized) throw std::runtime_error("provider: response exceeds payload budget");
    if (!result) throw std::runtime_error("provider: transport failed; operation acceptance unknown; no retry");
    if (result->status != 200) {
        /* What the provider said, when it said it in text: a refusal is no use without its reason. */
        std::string said(response.begin(), response.begin() + std::min<size_t>(response.size(), 300));
        for (char& ch : said) if ((unsigned char)ch < 0x20 || (unsigned char)ch > 0x7e) ch = ' ';
        throw std::runtime_error("provider: HTTP status " + std::to_string(result->status) +
                                 (said.empty() ? "" : ": " + said));
    }
    return unpack(response,p.settings.limits);
}
VaeClient::VaeClient(HttpSettings settings, std::string expected_sha256)
    : expected_sha256_(std::move(expected_sha256)), client_(std::move(settings)) {
    if (expected_sha256_.size() != 64 ||
        expected_sha256_.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::invalid_argument("provider VAE: SHA256 weight identity required");
}
Tensor VaeClient::call(const char* op, const Tensor& input, const std::atomic<bool>& cancel) {
    Message request;
    request.metadata = {{"operation", op}, {"options", nlohmann::json::object()},
                        {"expected_vae_sha256", expected_sha256_}};
    request.tensors.emplace("input", input);
    auto reply = client_.call(request, cancel);
    if (reply.metadata.value("operation", std::string()) != op ||
        reply.metadata.value("vae_sha256", std::string()) != expected_sha256_ ||
        !reply.tensors.count("output"))
        throw std::runtime_error("provider VAE: incompatible identity or operation response");
    return std::move(reply.tensors.at("output"));
}
Tensor VaeClient::encode(const Tensor& input, const std::atomic<bool>& cancel) {
    return call("encode", input, cancel);
}
Tensor VaeClient::decode(const Tensor& input, const std::atomic<bool>& cancel) {
    return call("decode", input, cancel);
}
}
