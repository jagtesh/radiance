#include "server_fakes.h"
#include "gen/esrgan_adapter.h"
#include "mm/media.h"

using namespace rad;
using namespace rad::server;

TEST(esrgan_edit_only_http_preserves_rgba_and_uses_fixed_geometry) {
    if (!mm::decoder_available()) return;
    gen::esrgan::Adapter adapter([](const mm::FrameRGBA& input, const std::atomic<bool>&,
                                    mm::FrameRGBA* output, std::string*) {
        output->w = input.w * 4; output->h = input.h * 4;
        output->rgba.resize(size_t(output->w) * output->h * 4);
        for (int y = 0; y < output->h; ++y)
            for (int x = 0; x < output->w; ++x)
                std::copy_n(input.rgba.data() + (size_t(y / 4) * input.w + x / 4) * 4, 4,
                            output->rgba.data() + (size_t(y) * output->w + x) * 4);
        return RAD_OK;
    });
    Fixture f(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        d.upscale = &adapter; d.tok = nullptr; d.sched = nullptr;
        o.image_model = true; o.queue_depth = 1;
    }});
    std::vector<uint8_t> bytes;
    std::string why;
    const uint8_t rgba[] = {10, 20, 30, 40, 50, 60, 70, 200};
    REQUIRE_EQ(mm::encode_image(rgba, 2, 1, 4, "png", 0, &bytes, &why), RAD_OK);
    const std::string url = "data:image/png;base64," + base64_encode(bytes.data(), bytes.size());
    json body = {{"image", url}};
    auto response = f.post("/v1/images/edits", body.dump());
    REQUIRE_EQ(response.status, 200);
    const json result = json::parse(response.body);
    CHECK_EQ(result["size"].get<std::string>(), std::string("8x4"));
    REQUIRE(base64_decode(result["data"][0]["b64_json"].get<std::string>(), &bytes));
    mm::FrameRGBA decoded;
    REQUIRE_EQ(mm::decode_image_rgba(bytes.data(), bytes.size(), 100, &decoded, &why), RAD_OK);
    CHECK_EQ(decoded.w, 8); CHECK_EQ(decoded.h, 4);
    CHECK_EQ(decoded.rgba[3], 40); CHECK_EQ(decoded.rgba[4 * 4 + 3], 200);
    CHECK_EQ(f.post("/v1/images/generations", "{}").status, 501);
    auto caps = json::parse(f.get("/v1/models").body)["data"][0]["capabilities"];
    CHECK(caps.value("image_edit", false));
    CHECK(!caps.value("image_generation", true));
    for (const auto& field : {"steps", "num_inference_steps", "width", "stream"}) {
        json rejected = body; rejected[field] = 1;
        auto r = f.post("/v1/images/edits", rejected.dump());
        CHECK_EQ(r.status, 400);
        CHECK_EQ(json::parse(r.body)["error"]["param"].get<std::string>(), std::string(field));
    }
    json rejected = body; rejected["size"] = "8x4";
    CHECK_EQ(f.post("/v1/images/edits", rejected.dump()).status, 400);
    rejected = body; rejected["image"] = json::array({url, url});
    CHECK_EQ(f.post("/v1/images/edits", rejected.dump()).status, 400);
}

RAD_TEST_MAIN()
