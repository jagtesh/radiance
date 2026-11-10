#include "rad_test.h"
#include "gen/krea_aux.h"
#include "rad_plugin.h"
#include <cpp-httplib/httplib.h>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

using namespace rad::gen;

TEST(krea_mac_conditioning_preserves_token_and_tap_order) {
    provider::Message m;
    m.metadata = {{"positive", {{"pooled_output", nullptr}}}};
    provider::Tensor t{"F32", {1, 2, 12 * 2560}, std::vector<uint8_t>(2 * 12 * 2560 * 4)};
    for (size_t token = 0; token < 2; ++token)
        for (size_t tap = 0; tap < 12; ++tap) {
            const float tag = float(token * 16 + tap);
            const size_t offset = (token * 12 + tap) * 2560;
            std::memcpy(t.data.data() + offset * 4, &tag, 4);
        }
    m.tensors["positive.cond"] = std::move(t);
    const auto result = krea::conditioning_rows(m, 512);
    CHECK_EQ(result.tokens, 2);
    CHECK_EQ(result.bf16.size(), size_t(2 * 12 * 2560));
    for (size_t token = 0; token < 2; ++token)
        for (size_t tap = 0; tap < 12; ++tap)
            CHECK_EQ(rad_bf16_to_f32(result.bf16[(token * 12 + tap) * 2560]), float(token * 16 + tap));
    m.tensors["positive.cond"] = {"BF16", {1, 2, 12 * 2560}, std::vector<uint8_t>(result.bf16.size() * 2)};
    std::memcpy(m.tensors["positive.cond"].data.data(), result.bf16.data(), result.bf16.size() * 2);
    CHECK(krea::conditioning_rows(m, 512).bf16 == result.bf16);
}

TEST(krea_mac_conditioning_rejects_masks_bad_shape_and_nonfinite_values) {
    provider::Message m;
    m.metadata = {{"positive", nlohmann::json::object()}};
    m.tensors["positive.cond"] = {"F32", {1, 1, 12 * 2560}, std::vector<uint8_t>(12 * 2560 * 4)};
    auto rejects = [&] {
        bool rejected = false;
        try { krea::conditioning_rows(m, 512); } catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
    };
    m.metadata["positive"]["attention_mask"] = true;
    rejects();
    m.metadata["positive"].erase("attention_mask");
    m.tensors["positive.cond"].shape[2]--;
    rejects();
    m.tensors["positive.cond"].shape[2]++;
    m.tensors["positive.cond"].data.pop_back();
    rejects();
    m.tensors["positive.cond"].data.push_back(0);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(m.tensors["positive.cond"].data.data(), &nan, 4);
    rejects();
}

TEST(krea_remote_encoder_transports_prompt_and_taps) {
    if (!std::getenv("RAD_TEST_HTTP_LOOPBACK")) return;
    httplib::Server server;
    std::string prompt;
    server.Post("/encode", [&](const httplib::Request& req, httplib::Response& res) {
        std::vector<uint8_t> bytes(req.body.begin(), req.body.end());
        prompt = provider::unpack(bytes).metadata.at("prompt").get<std::string>();
        provider::Message response;
        response.metadata = {{"positive", nlohmann::json::object()}};
        response.tensors["positive.cond"] = {"BF16", {1, 1, 12 * 2560}, std::vector<uint8_t>(12 * 2560 * 2)};
        const auto packed = provider::pack(response);
        res.set_content(reinterpret_cast<const char*>(packed.data()), packed.size(), "application/octet-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    REQUIRE(port > 0);
    std::thread worker([&] { server.listen_after_bind(); });
    provider::HttpSettings settings;
    settings.origin = "http://127.0.0.1:" + std::to_string(port);
    krea::Encoder encoder(settings);
    std::atomic<bool> cancel{false};
    krea::ConditioningRows result;
    try { result = encoder.encode("a test prompt", 512, cancel); } catch (...) {
        server.stop(); worker.join(); throw;
    }
    server.stop(); worker.join();
    CHECK_EQ(prompt, std::string("a test prompt"));
    CHECK_EQ(result.tokens, 1);
    CHECK_EQ(result.bf16.size(), size_t(12 * 2560));
}

TEST(krea_vae_unpack_preserves_patch_and_channel_order) {
    std::vector<uint16_t> rows(2 * 3 * 64);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = uint16_t(i);
    const auto latent = krea::unpack_vae_latent(rows.data(), 2, 3);
    CHECK(latent.shape == std::vector<uint64_t>({1, 16, 1, 4, 6}));
    auto at = [&](size_t c, size_t y, size_t x) {
        uint16_t value;
        std::memcpy(&value, latent.data.data() + ((c * 4 + y) * 6 + x) * 2, 2);
        return value;
    };
    CHECK_EQ(at(0, 0, 0), 0);
    CHECK_EQ(at(0, 0, 1), 1);
    CHECK_EQ(at(0, 1, 0), 2);
    CHECK_EQ(at(0, 1, 1), 3);
    CHECK_EQ(at(1, 0, 0), 4);
    CHECK_EQ(at(0, 0, 2), 64);
    CHECK_EQ(at(0, 2, 0), 192);
    CHECK_EQ(at(15, 3, 5), 383);
    CHECK(krea::pack_vae_latent(latent) == rows);
    bool rejected = false;
    try { krea::unpack_vae_latent(nullptr, 1, 1); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
    auto bad = latent;
    bad.shape.back() = 5;
    rejected = false;
    try { krea::pack_vae_latent(bad); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

TEST(shared_vae_http_client_checks_operation_and_model_identity) {
    if (!std::getenv("RAD_TEST_HTTP_LOOPBACK")) return;
    httplib::Server server;
    const std::string sha(64, 'a');
    std::atomic<bool> wrong_identity{false};
    std::atomic<bool> requested_identity{true};
    server.Post("/vae", [&](const httplib::Request& req, httplib::Response& res) {
        std::vector<uint8_t> bytes(req.body.begin(), req.body.end());
        auto request = provider::unpack(bytes);
        if (request.metadata.value("expected_vae_sha256", std::string()) != sha) requested_identity = false;
        provider::Message response;
        response.metadata = {{"operation", request.metadata.at("operation")},
                             {"vae_sha256", wrong_identity ? std::string(64, 'b') : sha}};
        response.tensors["output"] = request.tensors.at("input");
        const auto packed = provider::pack(response);
        res.set_content(reinterpret_cast<const char*>(packed.data()), packed.size(), "application/octet-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    REQUIRE(port > 0);
    std::thread worker([&] { server.listen_after_bind(); });
    provider::HttpSettings settings;
    settings.origin = "http://127.0.0.1:" + std::to_string(port);
    settings.path = "/vae";
    provider::VaeClient client(settings, sha);
    std::atomic<bool> cancel{false};
    provider::Tensor input{"BF16", {1, 16, 1, 2, 2}, std::vector<uint8_t>(16 * 2 * 2 * 2)};
    bool matched = false, rejected = false;
    try {
        matched = client.decode(input, cancel).shape == input.shape;
        wrong_identity = true;
        try { client.encode(input, cancel); } catch (const std::runtime_error&) { rejected = true; }
    } catch (...) { server.stop(); worker.join(); throw; }
    server.stop(); worker.join();
    CHECK(matched);
    CHECK(rejected);
    CHECK(requested_identity.load());
}

RAD_TEST_MAIN()
