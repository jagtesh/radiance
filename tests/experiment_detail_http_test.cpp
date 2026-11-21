#include "server_fakes.h"
#include "manager_protocol.h"
#include "gen/experiment.h"

TEST(detail_transport_checks_geometry_alpha_and_staged_boundary) {
    if (!mm::decoder_available()) return;
    struct DetailImages : FakeImageGen {
        bool supports_experiment(int) const override { return true; }

        int prepare_experiment(gen::Request& r, std::string*) const override {
            const auto& d = *r.experiment->detail;
            CHECK_EQ(d.target, 4);
            CHECK_EQ(d.mask.size(), size_t(9));
            CHECK_EQ(d.mask[4], uint8_t(128));
            CHECK_EQ(d.resume_path, std::string("/stage/previous/checkpoint.bin"));
            CHECK(d.layers == std::vector<std::string>{"/stage/lower/checkpoint.bin"});
            return RAD_OK;
        }

        int submit(std::unique_ptr<gen::Request> r, std::string*) override {
            r->admission_hold.reset();
            r->ticket->finish(RAD_OK);
            auto& out = r->experiment->result;
            out.step = 4;
            out.steps = 4;
            out.denoiser_evaluations = 1;
            out.detail_tile.w = out.detail_tile.h = 3;
            out.detail_tile.ch = 4;
            out.detail_tile.px.assign(3 * 3 * 4, 255);
            got.push_back(std::move(r));
            return RAD_OK;
        }
    } generator;
    Fixture f(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        d.images = &generator;
        o.image_model = true;
    }});
    const std::vector<uint8_t> alpha{255, 255, 255, 255, 128, 255, 255, 255, 255};
    json body = {
        {"schema_version", RAD_MANAGER_EXPERIMENT_SCHEMA}, {"action", "detail"},
        {"settings", {{"prompt", "detail"}, {"seed", 7}, {"size", "64x64"}}},
        {"checkpoint_b64", "AAA="}, {"checkpoint_stage_path", "/stage/current/checkpoint.bin"},
        {"detail", {{"x", 7}, {"y", 9}, {"width", 3}, {"height", 3}, {"step", 4},
                    {"source_width", 64}, {"source_height", 64},
                    {"mask_b64", base64_encode(alpha.data(), alpha.size())},
                    {"resume_path", "/stage/previous/checkpoint.bin"},
                    {"layers", json::array({"/stage/lower/checkpoint.bin"})}}},
    };
    auto post = [&](const json& data) { return f.post(RAD_MANAGER_ROUTE_IMAGE_EXPERIMENT, data.dump()); };
    auto invalid = body;
    invalid.erase("checkpoint_stage_path");
    CHECK_EQ(post(invalid).status, 400);
    invalid = body;
    invalid["detail"]["mask_b64"] = "AAAA";
    CHECK_EQ(post(invalid).status, 400);
    invalid = body;
    invalid["detail"]["x"] = UINT64_MAX;
    CHECK_EQ(post(invalid).status, 400);
    CHECK(generator.got.empty());

    const auto response = post(body);
    REQUIRE_EQ(response.status, 200);
    const auto result = json::parse(response.body);
    CHECK_EQ(result["x"], 7);
    CHECK_EQ(result["y"], 9);
    CHECK_EQ(result["width"], 3);
    CHECK_EQ(result["height"], 3);
    CHECK_EQ(result["step"], 4);
    CHECK_EQ(result["denoiser_evaluations"], 1);
    CHECK(result["tile_b64"].is_string());
}

RAD_TEST_MAIN()
