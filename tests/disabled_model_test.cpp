#include "rad_test.h"
#include "server/disabled.h"
#include <nlohmann/json.hpp>

using namespace rad::server;
using nlohmann::json;

TEST(disabled_api_refuses_all_inference_without_model_dependencies) {
    auto routes = disabled_model_routes("org/model", "native adapter pending");
    for (const char* path : {"/v1/images/generations", "/v1/images/edits", "/v1/images/upscale",
                            "/v1/chat/completions", "/v1/completions", "/v1/responses",
                            "/v1/embeddings", "/v1/messages", "/generate", "/tokenize"}) {
        auto response = routes.call("POST", path, "invalid JSON must still refuse");
        CHECK_EQ(response.status, 503);
        auto body = json::parse(response.body);
        CHECK_EQ(body["error"]["code"].get<std::string>(), std::string("model_disabled"));
        CHECK_EQ(body["error"]["type"].get<std::string>(), std::string("service_unavailable"));
        CHECK_EQ(body["error"]["model"].get<std::string>(), std::string("org/model"));
        CHECK(body["error"]["message"].get<std::string>().find("fully implemented and validated in the C++ inference harness") != std::string::npos);
    }
    CHECK_EQ(routes.call("GET", "/v1/realtime").status, 503);
    CHECK_EQ(routes.call("GET", "/health").status, 200);
    CHECK_EQ(routes.call("GET", "/v1/health").status, 200);
    auto models = json::parse(routes.call("GET", "/v1/models").body);
    CHECK(models["data"][0]["disabled"].get<bool>());
    CHECK_EQ(models["data"][0]["id"].get<std::string>(), std::string("org/model"));
    CHECK_EQ(routes.call("GET", "/v1/models/org/model").status, 200);
    CHECK_EQ(routes.call("GET", "/v1/models/other").status, 404);
}

RAD_TEST_MAIN()
