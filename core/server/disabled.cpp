#include "disabled.h"
#include "rad_core.h"
#include "rad_internal.h"
#include <nlohmann/json.hpp>
#include <atomic>
#include <chrono>
#include <csignal>
#include <thread>

namespace rad::server {
Router disabled_model_routes(const std::string& model, const std::string& reason) {
    using nlohmann::json;
    Router router;
    const std::string message = "Model " + model + " is temporarily unavailable. It has been disabled until fully implemented and validated in the C++ inference harness. " + reason;
    const json entry = {{"id", model}, {"object", "model"}, {"owned_by", "radiance"},
                        {"disabled", true}, {"disabled_reason", message}};
    const auto health = [](const HttpRequest&) {
        return HttpResponse::json_body(200, R"({"status":"ok","model_disabled":true})");
    };
    for (const char* path : {"/health", "/v1/health", "/ping"}) router.get(path, health);
    router.post("/ping", health);
    const auto models = [entry](const HttpRequest&) {
        return HttpResponse::json_body(200, json({{"object", "list"}, {"data", json::array({entry})}}).dump());
    };
    router.get("/v1/models", models);
    router.get("/models", models);
    router.get("/v1/models/*id", [entry, model](const HttpRequest& req) {
        if (req.params.at("id") != model)
            return HttpResponse::json_body(404, R"({"error":{"code":"model_not_found","type":"invalid_request_error","message":"Unknown model"}})");
        return HttpResponse::json_body(200, entry.dump());
    });
    const auto disabled = [model, message](const HttpRequest&) {
        return HttpResponse::json_body(503, json({{"error", {{"code", "model_disabled"},
            {"type", "service_unavailable"}, {"message", message}, {"model", model}}}, {"model", model}}).dump());
    };
    // All remaining API paths refuse before any payload parsing or inference dependency access.
    for (const char* method : {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"})
        router.add(method, "/*path", disabled);
    return router;
}

namespace {
volatile std::sig_atomic_t disabled_signalled = 0;
void disabled_signal(int) { disabled_signalled = 1; }
}

int serve_disabled_model(const Config& cfg) {
    auto router = disabled_model_routes(cfg.served_model_name, cfg.disabled_model_reason);
    HttpTransport transport;
    TransportOptions options;
    options.host = cfg.host; options.port = cfg.port; options.api_key = cfg.api_key;
    options.trusted_proxies = cfg.trusted_proxies;
    options.cors = cfg.cors;
    options.n_threads = idle_workers(cfg.http_threads);
    options.max_threads = options.n_threads;
    options.max_queued = 64;
    options.max_body_bytes = size_t(cfg.http_max_body_mib) << 20;
    options.read_timeout_s = cfg.http_read_timeout_s;
    options.write_timeout_s = cfg.http_write_timeout_s;
    options.keep_alive_timeout_s = cfg.http_keep_alive_timeout_s;
    disabled_signalled = 0;
    struct sigaction action {}, old_int {}, old_term {};
    action.sa_handler = disabled_signal;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, &old_int);
    sigaction(SIGTERM, &action, &old_term);
    std::atomic<bool> watching{true};
    std::thread watcher([&] {
        while (watching.load()) {
            // stop() is effective only after the transport starts accepting connections.
            if (disabled_signalled && transport.port() != 0) { transport.stop(); return; }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    });
    RAD_INFO("disabled model API: %s on %s:%d (%s)", cfg.served_model_name.c_str(),
             cfg.host.c_str(), cfg.port, cfg.disabled_model_reason.c_str());
    const int status = transport.serve(router, options);
    watching.store(false);
    watcher.join();
    sigaction(SIGINT, &old_int, nullptr);
    sigaction(SIGTERM, &old_term, nullptr);
    return status;
}
}
