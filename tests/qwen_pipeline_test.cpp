#include "rad_test.h"
#include "gen/qwen_pipeline.h"
#include <cstring>
#include <stdexcept>

using namespace rad::gen::qwen;
using json = nlohmann::json;
namespace {
template<class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::exception&) { rejected = true; }
    CHECK(rejected);
}
json config() {
    return {{"schema_version", 1}, {"adapters", {
        {"conditioning", {{"provider", "remote"}, {"origin", "http://127.0.0.1:8203"}, {"path", "/encode"}}},
        {"vae", {{"provider", "remote"}, {"origin", "http://127.0.0.1:8203"},
                 {"path", "/vae"}, {"expected_sha256", std::string(64, 'a')}}}}}};
}
float get(const Tensor& t, size_t index) {
    float v;
    std::memcpy(&v, t.data.data() + index * 4, 4);
    return v;
}
struct Encoder final : ConditioningAdapter {
    ConditioningInput got;
    int calls = 0;
    Message encode(const ConditioningInput& in, const std::atomic<bool>&) override {
        ++calls;
        got = in;
        Message m;
        m.metadata = {{"positive", {{"marker", 1}}}};
        return m;
    }
};
struct Vae final : VaeAdapter {
    std::vector<Tensor> inputs;
    int decodes = 0;
    bool wrong_shape = false;
    Tensor encode(const Tensor& t, const std::atomic<bool>&) override {
        inputs.push_back(t);
        const uint64_t h = t.shape[1] / 16, w = t.shape[2] / 16;
        return {"F32", {1, wrong_shape ? 16ull : 64ull, h, w}, std::vector<uint8_t>(64*h*w*4)};
    }
    Tensor decode(const Tensor& t, const std::atomic<bool>&) override {
        ++decodes;
        const uint64_t h = t.shape[2] * 16, w = t.shape[3] * 16;
        Tensor out{"F32", {1, h, w, 3}, std::vector<uint8_t>(h*w*3*4)};
        const float pixel[3] = {-0.5f, 0.5f, 1.5f};
        for (size_t i = 0; i < h*w; ++i) std::memcpy(out.data.data() + i*12, pixel, 12);
        return out;
    }
};
struct Pipeline {
    Encoder* encoder;
    Vae* vae;
    AuxiliaryPipeline pipeline;
    Pipeline() : Pipeline(parse_settings(config().dump())) {}
    explicit Pipeline(Settings s) : encoder(new Encoder), vae(new Vae),
        pipeline(std::move(s), std::unique_ptr<Encoder>(encoder), std::unique_ptr<Vae>(vae)) {}
};
}

TEST(qwen_adapter_configuration_is_explicit_bounded_and_rejects_fallback) {
    auto j = config();
    j["transport"] = {{"connect_ms", 123}, {"payload_bytes", 2000000}, {"header_bytes", 10000}};
    j["reference_images"] = {{"resolution", 768}, {"max_count", 4}};
    const auto s = parse_settings(j.dump());
    CHECK_EQ(s.conditioning.connect_ms, 123);
    CHECK_EQ(s.vae.http.connect_ms, 123);
    CHECK_EQ(s.reference_resolution, 768);
    CHECK_EQ(s.max_references, 4);
    CHECK_EQ(s.vae.expected_sha256, std::string(64, 'a'));
    for (const json& v : {json(0), json(true), json(1.5), json(uint64_t(-1))}) {
        auto bad = config(); bad["schema_version"] = v;
        rejects([&] { parse_settings(bad.dump()); });
    }
    for (const char* origin : {"https://host", "http://user@host", "http://host/encode", "http://host?x", "http://"}) {
        auto bad = config(); bad["adapters"]["conditioning"]["origin"] = origin;
        rejects([&] { parse_settings(bad.dump()); });
    }
    j = config(); j["adapters"]["vae"]["provider"] = "python";
    rejects([&] { parse_settings(j.dump()); });
    j = config(); j["adapters"]["vae"]["expected_sha256"] = "wrong";
    rejects([&] { parse_settings(j.dump()); });
    j = config(); j["adapters"]["conditioning"]["fallback"] = "local";
    rejects([&] { parse_settings(j.dump()); });
    rejects([&] { parse_settings("{\"schema_version\":1,\"schema_version\":1}"); });
    rejects([&] { parse_settings(std::string(65537, ' ')); });
    rejects([&] { load_settings("/does-not-exist/qwen-adapters.json"); });
    if (const char* path = std::getenv("RAD_TEST_QWEN_ADAPTER_CONFIG")) {
        const auto deployed = load_settings(path);
        CHECK_EQ(deployed.conditioning.path, std::string("/encode"));
        CHECK_EQ(deployed.vae.http.path, std::string("/vae"));
        CHECK_EQ(deployed.max_references, 16);
    }
}

TEST(qwen_reference_grid_and_letterbox_match_python_geometry) {
    const auto c = reference_canvas(100, 50, 512);
    CHECK_EQ(c.width, 736);
    CHECK_EQ(c.height, 352);
    // Three black rows split differently by ImageOps.pad (round-even center)
    // and the secondary reference helper (floor center).
    rad::mm::Frame rgb{32, 29, std::vector<uint8_t>(32*29*3, 255)};
    const auto secondary = prepare_reference(rgb, {32, 32});
    const auto explicit_canvas = prepare_reference(rgb, {32, 32}, true);
    CHECK_EQ(get(secondary, 32*3), 1.0f);
    CHECK_EQ(get(explicit_canvas, 32*3), 0.0f);
    CHECK_EQ(get(explicit_canvas, 2*32*3), 1.0f);
    CHECK_EQ(get(secondary, 30*32*3), 0.0f);
    CHECK_EQ(get(explicit_canvas, 30*32*3), 1.0f);
    rejects([&] { prepare_reference(rgb, {33, 32}); });
    rgb.rgb.pop_back();
    rejects([&] { prepare_reference(rgb, {32, 32}); });
}

TEST(qwen_native_preparation_preserves_reference_order_and_explicit_canvas) {
    Pipeline p;
    std::atomic<bool> cancel{false};
    std::vector<rad::mm::Frame> refs{{64, 32, std::vector<uint8_t>(64*32*3, 255)},
                                   {32, 64, std::vector<uint8_t>(32*64*3, 64)}};
    const auto prepared = p.pipeline.prepare("positive", "negative", refs, Canvas{64, 64}, false, cancel);
    CHECK_EQ(prepared.canvas.width, 64);
    CHECK_EQ(prepared.canvas.height, 64);
    CHECK(prepared.initial_latent.shape == std::vector<uint64_t>({1, 64, 4, 4}));
    CHECK_EQ(get(prepared.initial_latent, 0), 0.0f);
    REQUIRE(prepared.reference_latents.size() == 2);
    REQUIRE(p.vae->inputs.size() == 2);
    CHECK(p.vae->inputs[0].shape == std::vector<uint64_t>({1, 64, 64, 3}));
    CHECK(p.vae->inputs[1].shape == std::vector<uint64_t>({1, 96, 32, 3}));
    CHECK_EQ(get(p.vae->inputs[0], 32*64*3), 1.0f);
    CHECK_EQ(get(p.vae->inputs[1], 48*32*3 + 16*3), 64.0f/255.0f);
    CHECK_EQ(p.encoder->got.positive, std::string("positive"));
    CHECK_EQ(p.encoder->got.negative, std::string("negative"));
    CHECK(!p.encoder->got.encode_negative);
    CHECK(p.encoder->got.reference_latents);
    CHECK_EQ(p.encoder->got.images.size(), size_t(2));
}

TEST(qwen_native_auxiliary_validation_and_cancellation_precede_dispatch) {
    std::atomic<bool> cancel{true};
    Pipeline p;
    rejects([&] { p.pipeline.prepare("x", "", {}, std::nullopt, false, cancel); });
    CHECK_EQ(p.encoder->calls, 0);
    cancel = false;
    rejects([&] { p.pipeline.prepare("x", "", {}, Canvas{63,64}, false, cancel); });
    std::vector<rad::mm::Frame> refs(17, {32,32,std::vector<uint8_t>(32*32*3)});
    rejects([&] { p.pipeline.prepare("x", "", refs, std::nullopt, false, cancel); });
    refs.resize(2); refs[1].rgb.clear();
    rejects([&] { p.pipeline.prepare("x", "", refs, std::nullopt, false, cancel); });
    CHECK(p.vae->inputs.empty());
    CHECK_EQ(p.encoder->calls, 0);
    refs.resize(1); p.vae->wrong_shape = true;
    rejects([&] { p.pipeline.prepare("x", "", refs, Canvas{32,32}, false, cancel); });
    CHECK_EQ(p.encoder->calls, 0);
}

TEST(qwen_native_decode_preserves_clipping_truncation_and_rgb_alpha) {
    Pipeline p;
    std::atomic<bool> cancel{false};
    auto request = p.pipeline.prepare("x", "", {}, Canvas{32, 32}, true, cancel);
    CHECK(!p.encoder->got.reference_latents);
    CHECK(p.encoder->got.encode_negative);
    auto out = p.pipeline.decode(request.initial_latent, cancel);
    CHECK_EQ(out.w, 32);
    CHECK_EQ(out.h, 32);
    CHECK_EQ(out.rgba[0], 0);
    CHECK_EQ(out.rgba[1], 127);
    CHECK_EQ(out.rgba[2], 255);
    CHECK_EQ(out.rgba[3], 255);
    cancel = true;
    rejects([&] { p.pipeline.decode(request.initial_latent, cancel); });
    CHECK_EQ(p.vae->decodes, 1);
    cancel = false;
    request.initial_latent.data.pop_back();
    rejects([&] { p.pipeline.decode(request.initial_latent, cancel); });
    CHECK_EQ(p.vae->decodes, 1);
}
RAD_TEST_MAIN()
