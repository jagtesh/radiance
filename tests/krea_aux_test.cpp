#include "rad_test.h"
#include "gen/krea_aux.h"
#include "gen/qwen_pipeline.h"
#include "rad_plugin.h"
#include "rad_runtime.h"
#include <cpp-httplib/httplib.h>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

using namespace rad::gen;

TEST(krea_live_http_vae_uses_native_tensor_contract) {
    const char* path = std::getenv("RAD_TEST_KREA_LIVE_VAE_CONFIG");
    if (!path) return;
    auto settings = qwen::load_settings(path);
    provider::VaeClient vae(settings.vae.http, settings.vae.expected_sha256);
    std::atomic<bool> cancel{false};
    provider::Tensor pixels{"F32", {1,64,64,3}, std::vector<uint8_t>(64*64*3*4)};
    const auto latent = vae.encode(pixels, cancel);
    const auto rows = krea::pack_vae_latent(latent);
    CHECK_EQ(rows.size(), size_t(4*4*64));
    const auto decoded = vae.decode(krea::unpack_vae_latent(rows.data(), 4, 4), cancel);
    REQUIRE_EQ(decoded.shape.size(), size_t(4));
    CHECK_EQ(decoded.shape[1], uint64_t(64));
    CHECK_EQ(decoded.shape[2], uint64_t(64));
    CHECK(decoded.shape[3] == 3 || decoded.shape[3] == 4);
}

TEST(mac_live_http_vae_model_identity_and_geometry) {
    const char* sha = std::getenv("RAD_TEST_MAC_VAE_HASH");
    const char* path = std::getenv("RAD_TEST_KREA_LIVE_VAE_CONFIG");
    if (!sha || !path) return;
    auto settings = qwen::load_settings(path);
    provider::VaeClient vae(settings.vae.http, sha);
    std::atomic<bool> cancel{false};
    provider::Tensor pixels{"F32", {1,64,64,3}, std::vector<uint8_t>(64*64*3*4)};
    const auto latent = vae.encode(pixels, cancel);
    CHECK(!latent.data.empty());
    const auto decoded = vae.decode(latent, cancel);
    REQUIRE_EQ(decoded.shape.size(), size_t(4));
    CHECK_EQ(decoded.shape[1], uint64_t(64));
    CHECK_EQ(decoded.shape[2], uint64_t(64));
    CHECK(decoded.shape[3] == 3 || decoded.shape[3] == 4);
}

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

TEST(krea_remote_tap_rebalance_uses_the_native_preset_gains) {
    krea::ConditioningRows base;
    base.tokens = 1;
    base.bf16.assign(12 * 2560, rad_f32_to_bf16(1.0f));
    const float gains[4][4] = {{4,10,20,16}, {0.44109f,1.1027f,2.2055f,1.7644f},
                               {0.28562f,1.0711f,2.1421f,1.7851f},
                               {0.84759f,1.2714f,1.6952f,1.2714f}};
    const size_t taps[4] = {0,7,8,10};
    for (int preset = 0; preset < 4; ++preset) {
        auto rows = base;
        krea::rebalance(rows, RAD_GEN_COND_REBALANCE |
            (preset << RAD_GEN_COND_REBALANCE_PRESET_SHIFT));
        for (size_t i = 0; i < 4; ++i)
            CHECK_EQ(rows.bf16[taps[i] * 2560], rad_f32_to_bf16(gains[preset][i]));
    }
    auto unchanged = base;
    krea::rebalance(unchanged, 0);
    CHECK(unchanged.bf16 == base.bf16);
}

TEST(krea_remote_encoder_transports_prompt_and_taps) {
    if (const char* path = std::getenv("RAD_TEST_KREA_ADAPTER_CONFIG")) {
        const auto deployed = qwen::load_settings(path);
        CHECK_EQ(deployed.conditioning.path, std::string("/encode/krea2"));
        CHECK_EQ(deployed.vae.http.path, std::string("/vae"));
    }
    if (!std::getenv("RAD_TEST_HTTP_LOOPBACK")) return;
    httplib::Server server;
    std::string prompt;
    server.Post("/encode/krea2", [&](const httplib::Request& req, httplib::Response& res) {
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
    settings.path = "/encode/krea2";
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

TEST(krea_text_to_image_auxiliary_pipeline_uses_remote_encoder_and_vae) {
    if (!std::getenv("RAD_TEST_HTTP_LOOPBACK")) return;
    httplib::Server server;
    const std::string sha(64, 'a');
    std::vector<std::string> prompts;
    server.Post("/encode", [&](const httplib::Request& req, httplib::Response& res) {
        const auto request = provider::unpack(std::vector<uint8_t>(req.body.begin(), req.body.end()));
        prompts.push_back(request.metadata.at("prompt").get<std::string>());
        provider::Message response;
        response.metadata = {{"positive", nlohmann::json::object()}};
        response.tensors["positive.cond"] = {"BF16", {1, 1, 12 * 2560}, std::vector<uint8_t>(12 * 2560 * 2)};
        const auto packed = provider::pack(response);
        res.set_content(reinterpret_cast<const char*>(packed.data()), packed.size(), "application/octet-stream");
    });
    server.Post("/vae", [&](const httplib::Request& req, httplib::Response& res) {
        const auto request = provider::unpack(std::vector<uint8_t>(req.body.begin(), req.body.end()));
        provider::Message response;
        response.metadata = {{"operation", "decode"}, {"vae_sha256", sha}};
        const auto& shape = request.tensors.at("input").shape;
        const uint64_t h = shape[shape.size()-2] * 8, w = shape.back() * 8;
        response.tensors["output"] = {"F32", {1, h, w, 3}, std::vector<uint8_t>(size_t(h*w*3*4))};
        const float pixel = 0.5f;
        for (size_t i = 0; i < size_t(h*w*3); ++i)
            std::memcpy(response.tensors["output"].data.data() + i*4, &pixel, 4);
        const auto packed = provider::pack(response);
        res.set_content(reinterpret_cast<const char*>(packed.data()), packed.size(), "application/octet-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    REQUIRE(port > 0);
    std::thread worker([&] { server.listen_after_bind(); });
    krea::Settings settings;
    settings.conditioning.origin = settings.vae.origin = "http://127.0.0.1:" + std::to_string(port);
    settings.vae.path = "/vae";
    settings.vae_sha256 = sha;
    krea::Pipeline pipeline(std::move(settings));
    std::atomic<bool> cancel{false};
    std::array<krea::ConditioningRows, 2> condition;
    rad::mm::FrameRGBA pixels;
    try {
        condition = pipeline.prepare("positive", "negative", true, 512, cancel);
        const std::vector<uint16_t> rows(2 * 3 * 64);
        pixels = pipeline.decode(rows.data(), 2, 3, cancel);
    } catch (...) { server.stop(); worker.join(); throw; }
    server.stop(); worker.join();
    CHECK(prompts == std::vector<std::string>({"positive", "negative"}));
    CHECK_EQ(condition[0].tokens, 1);
    CHECK_EQ(condition[1].tokens, 1);
    CHECK_EQ(pixels.w, 48);
    CHECK_EQ(pixels.h, 32);
    CHECK_EQ(pixels.rgba[0], 127);
    CHECK_EQ(pixels.rgba[3], 255);
}

TEST(krea_decoded_pixels_brings_a_twice_sized_picture_to_the_requested_size) {
    /* A decoder with 2x upscaling built in answers at twice the latent's 8x size. */
    auto filled = [](uint64_t h, uint64_t w, float value) {
        provider::Tensor t{"F32", {1, h, w, 3}, std::vector<uint8_t>(size_t(h*w*3*4))};
        for (size_t i = 0; i < size_t(h*w*3); ++i) std::memcpy(t.data.data() + i*4, &value, 4);
        return t;
    };
    const auto same = krea::decoded_pixels(filled(32, 48, 0.5f), 32, 48);
    CHECK_EQ(same.w, 48); CHECK_EQ(same.h, 32); CHECK_EQ(same.rgba[0], 127);
    const auto twice = krea::decoded_pixels(filled(64, 96, 0.5f), 32, 48);
    CHECK_EQ(twice.w, 48); CHECK_EQ(twice.h, 32);
    CHECK_EQ(twice.rgba.size(), size_t(48 * 32 * 4));
    CHECK_EQ(twice.rgba[0], 127); CHECK_EQ(twice.rgba[3], 255);
    CHECK_EQ(twice.rgba[twice.rgba.size() - 4], 127);
    const auto kept = krea::decoded_pixels(filled(64, 96, 0.5f), 32, 48, true);
    CHECK_EQ(kept.w, 96); CHECK_EQ(kept.h, 64); CHECK_EQ(kept.rgba.size(), size_t(96 * 64 * 4));
    bool refused = false;
    try { krea::decoded_pixels(filled(96, 144, 0.5f), 32, 48); } catch (const std::runtime_error&) { refused = true; }
    CHECK(refused);
    refused = false;
    try { krea::decoded_pixels(filled(64, 48, 0.5f), 32, 48); } catch (const std::runtime_error&) { refused = true; }
    CHECK(refused);
}

RAD_TEST_MAIN()
