#include "rad_test.h"
#include "gen/qwen_pipeline.h"
#include "gen/lora_profiles.h"
#include "rad_plugin.h"
#include <cpp-httplib/httplib.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <future>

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
    j["transport"]["api_key_env"] = "RAD_TEST_REMOTE_KEY";
    const auto authenticated = parse_settings(j.dump());
    CHECK_EQ(authenticated.conditioning.api_key_env, std::string("RAD_TEST_REMOTE_KEY"));
    CHECK_EQ(authenticated.vae.http.api_key_env, std::string("RAD_TEST_REMOTE_KEY"));
    j["transport"]["api_key_env"] = "INVALID-NAME";
    rejects([&] { parse_settings(j.dump()); });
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
        CHECK_EQ(deployed.conditioning.path, std::string("/encode/qwen_image"));
        CHECK_EQ(deployed.vae.http.path, std::string("/vae"));
        CHECK_EQ(deployed.max_references, 16);
    }
}

TEST(krea_v2_mode_profile_and_reference_placement_are_validated) {
    auto j=config();
    j["lora_profiles"]={{"edit", {{{"name","identity_v2"},{"weight",1.0}}}}};
    j["identity_edit"]={{"required_lora",{{"name","identity_v2"},{"weight",1.0}}},
                         {"default_lora_profile","edit"},{"reference_position","beside"}};
    auto settings=parse_settings(j.dump());
    CHECK(settings.identity_reference_beside);
    CHECK_EQ(settings.identity_default_lora_profile,std::string("edit"));
    j["identity_edit"]["reference_position"]="aligned";
    CHECK(!parse_settings(j.dump()).identity_reference_beside);
    j["identity_edit"]["reference_position"]="guess";
    rejects([&]{parse_settings(j.dump());});
    j["identity_edit"]["reference_position"]="aligned";
    j["identity_edit"]["default_lora_profile"]="missing";
    rejects([&]{parse_settings(j.dump());});
}

TEST(named_lora_profiles_preserve_defaults_and_explicit_base) {
    auto j=config();
    j["lora_profiles"]={{"default", {{{"name","style"},{"weight",.8}}}}, {"base",json::array()}};
    j["default_lora_profile"]="default";
    auto settings=parse_settings(j.dump());
    CHECK_EQ(settings.default_lora_profile,std::string("default"));
    CHECK_EQ(settings.lora_profiles.at("default").size(),size_t(1));
    CHECK(settings.lora_profiles.at("base").empty());
    j["default_lora_profile"]="missing";rejects([&]{parse_settings(j.dump());});
    j["default_lora_profile"]="default";
    j["lora_profiles"]["default"].push_back(j["lora_profiles"]["default"][0]);
    rejects([&]{parse_settings(j.dump());});
}

TEST(lora_profile_files_preserve_existing_stacks_and_validate_before_conversion) {
    const auto dir = std::filesystem::path(radtest::tmp_path("profile-files"));
    std::filesystem::create_directories(dir / "aux");
    std::filesystem::create_directories(dir / "profiles");
    const auto profile_path = dir / "profiles" / "krea2.json";
    const auto aux_path = dir / "aux" / "adapters.json";
    auto write = [](const auto& path, const std::string& text) {
        std::ofstream file(path, std::ios::binary); file << text;
    };
    const json profiles = {
        {"default", {{{"filename", "OpenKrea2_epoch_10.safetensors"}, {"strength", 1.3}},
                     {{"filename", "krea2_identity_edit_v2.safetensors"}, {"strength", 1}},
                     {{"filename", "realism_engine_krea2_v3.1.safetensors"}, {"strength", .8}}}},
        {"base", json::array()},
        {"style", {{{"filename", "nested/darkbrush.safetensors"}, {"strength", -.5}}}}
    };
    auto j = config();
    j["lora_profiles_file"] = "../profiles/krea2.json";
    j["default_lora_profile"] = "default";
    auto load = [&] { write(aux_path, j.dump()); return load_settings(aux_path.string()); };
    write(profile_path, profiles.dump());
    const auto settings = load();
    CHECK_EQ(settings.default_lora_profile, std::string("default"));
    CHECK_EQ(settings.lora_profiles.at("default").size(), size_t(3));
    CHECK_EQ(settings.lora_profiles.at("default")[0].first, std::string("OpenKrea2_epoch_10"));
    CHECK_EQ(settings.lora_profiles.at("default")[0].second, 1.3);
    CHECK_EQ(settings.lora_profiles.at("default")[2].first, std::string("realism_engine_krea2_v3.1"));
    CHECK(settings.lora_profiles.at("base").empty());
    CHECK_EQ(settings.lora_profiles.at("style")[0].first, std::string("nested/darkbrush"));
    CHECK_EQ(settings.lora_profiles.at("style")[0].second, -.5);
    j["lora_profiles_file"] = profile_path.string();
    CHECK_EQ(load().lora_profiles.size(), size_t(3));
    j["lora_profiles"] = json::object(); rejects([&] { load(); }); j.erase("lora_profiles");
    j["default_lora_profile"] = "missing"; rejects([&] { load(); }); j["default_lora_profile"] = "default";
    j["lora_profiles_file"] = "missing.json"; rejects([&] { load(); }); j["lora_profiles_file"] = profile_path.string();
    for (const std::string& text : {
        std::string("{\"default\":[],\"default\":[]}"),
        std::string("{\"default\":[{\"filename\":\"a.safetensors\",\"filename\":\"b.safetensors\",\"strength\":1}]}"),
        std::string(65537, ' '), std::string("{}")}) {
        write(profile_path, text); rejects([&] { load(); });
    }
    for (const auto& filename : {"/absolute.safetensors", "../escape.safetensors", "nested/../escape.safetensors", "style.bin", ".safetensors"}) {
        auto invalid = profiles; invalid["default"][0]["filename"] = filename;
        write(profile_path, invalid.dump()); rejects([&] { load(); });
    }
    for (const json& strength : {json(true), json(0), json(17), json("1")}) {
        auto invalid = profiles; invalid["default"][0]["strength"] = strength;
        write(profile_path, invalid.dump()); rejects([&] { load(); });
    }
    auto invalid = profiles; invalid["default"].push_back(invalid["default"][0]);
    write(profile_path, invalid.dump()); rejects([&] { load(); });
    invalid = profiles; invalid["default"] = json::array();
    for (int i = 0; i < 16; ++i) invalid["default"].push_back({{"filename", std::to_string(i)+".safetensors"}, {"strength", 1}});
    write(profile_path, invalid.dump()); rejects([&] { load(); });
    invalid = profiles;
    for (int i = 0; i < 33; ++i) invalid[std::to_string(i)] = json::array();
    write(profile_path, invalid.dump()); rejects([&] { load(); });
    write(profile_path, profiles.dump());
    j["identity_edit"] = {{"required_lora", {{"name", "krea2_identity_edit_v2"}, {"weight", .5}}}};
    rejects([&] { load(); });
}

/* A profiles file edited while the engine runs is served without a restart (gen/lora_profiles.h):
 * a new profile appears, one that fails its check or does not parse is refused with the last good
 * set kept, and the default profile must stay. */
TEST(lora_profiles_are_re_read_when_their_file_changes) {
    const auto dir = std::filesystem::path(radtest::tmp_path("profile-live"));
    std::filesystem::create_directories(dir / "aux");
    const auto profile_path = dir / "krea2.json";
    const auto aux_path = dir / "aux" / "adapters.json";
    int gen = 0;
    auto write = [&](const auto& path, const std::string& text) {
        { std::ofstream file(path, std::ios::binary); file << text; }
        /* A distinct modification time even within one clock tick. */
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now() + std::chrono::seconds(++gen));
    };
    auto j = config();
    j["lora_profiles_file"] = "../krea2.json";
    j["default_lora_profile"] = "default";
    write(aux_path, j.dump());
    CHECK_EQ(lora_profiles_file(aux_path.string()), (dir / "aux" / "../krea2.json").string());
    write(profile_path, json({{"default", {{{"filename", "a.safetensors"}, {"strength", 1}}}}}).dump());
    std::string missing;   /* the check refuses a stack naming this adapter */
    rad::gen::LoraProfileSource src(
        aux_path.string(), load_settings(aux_path.string()).lora_profiles, "default",
        [&](const rad::gen::LoraStacks& s) -> std::string {
            for (const auto& [name, stack] : s)
                for (const auto& a : stack)
                    if (a.first == missing) return "no " + missing;
            return {};
        },
        std::chrono::milliseconds(0));
    CHECK_EQ(src.current()->size(), size_t(1));
    CHECK(src.current() == src.current());   /* unchanged files: the same set */
    // A new profile: served.
    write(profile_path, json({{"default", {{{"filename", "a.safetensors"}, {"strength", 1}}}},
                              {"xara", {{{"filename", "x.safetensors"}, {"strength", .8}}}}}).dump());
    const auto two = src.current();
    REQUIRE_EQ(two->size(), size_t(2));
    CHECK_EQ(two->at("xara")[0].first, std::string("x"));
    CHECK_EQ(two->at("xara")[0].second, .8);
    // One the check refuses: the last good set stays.
    missing = "y";
    write(profile_path, json({{"default", {{{"filename", "a.safetensors"}, {"strength", 1}}}},
                              {"yara", {{{"filename", "y.safetensors"}, {"strength", 1}}}}}).dump());
    CHECK(src.current() == two);
    // Without the default profile, or not JSON at all: the same.
    write(profile_path, json({{"xara", {{{"filename", "x.safetensors"}, {"strength", 1}}}}}).dump());
    CHECK(src.current() == two);
    write(profile_path, "{ not json");
    CHECK(src.current() == two);
    // Fixed again: served.
    write(profile_path, json({{"default", {{{"filename", "a.safetensors"}, {"strength", 1}}}},
                              {"zara", {{{"filename", "z.safetensors"}, {"strength", 1}}}}}).dump());
    CHECK(src.current()->count("zara") == 1);
    CHECK(src.current()->count("xara") == 0);
}

TEST(identity_lora_configuration_is_bounded_and_rejects_conflicts) {
    auto j = config();
    j["identity_edit"] = {{"required_lora", {{"name", "identity"}, {"weight", 1.0}}},
                          {"default_loras", {{{"name", "style"}, {"weight", 0.8}},
                                             {{"name", "identity"}, {"weight", 1.0}}}}};
    auto s = parse_settings(j.dump());
    CHECK_EQ(s.identity_required_lora.first, std::string("identity"));
    CHECK_EQ(s.identity_default_loras.size(), size_t(2));
    j["identity_edit"]["default_loras"][1]["weight"] = 0;
    rejects([&] { parse_settings(j.dump()); });
    j["identity_edit"]["default_loras"][1]["weight"] = 0.5;
    rejects([&] { parse_settings(j.dump()); });
    j["identity_edit"].erase("required_lora");
    rejects([&] { parse_settings(j.dump()); });
}

TEST(qwen_live_http_auxiliaries_use_native_tensor_contract) {
    const char* path = std::getenv("RAD_TEST_QWEN_LIVE_CONFIG");
    if (!path) return;
    AuxiliaryPipeline pipeline(load_settings(path));
    std::atomic<bool> cancel{false};
    std::vector<rad::mm::Frame> refs{{64, 64, std::vector<uint8_t>(64*64*3, 127)}};
    const auto prepared = pipeline.prepare("Describe this image", "", refs, Canvas{64, 64}, false, cancel);
    REQUIRE(prepared.reference_latents.size() == 1);
    const auto canvas = latent_canvas(prepared.reference_latents[0]);
    CHECK_EQ(canvas.width, 4);
    CHECK_EQ(canvas.height, 4);
    const auto conditioning = conditioning_rows(prepared, "positive", 65536);
    CHECK(conditioning.count > 0);
    const auto rows = vae_rows_bf16(prepared.reference_latents[0]);
    const auto decoded = pipeline.decode(vae_bchw_bf16(rows.data(), 4, 4), cancel);
    CHECK_EQ(decoded.w, 64);
    CHECK_EQ(decoded.h, 64);
    CHECK_EQ(decoded.rgba.size(), size_t(64*64*4));
}

TEST(qwen_live_http_vae_uses_native_tensor_contract) {
    const char* path = std::getenv("RAD_TEST_QWEN_LIVE_VAE_CONFIG");
    if (!path) return;
    auto settings = load_settings(path);
    rad::gen::provider::VaeClient vae(settings.vae.http, settings.vae.expected_sha256);
    std::atomic<bool> cancel{false};
    Tensor pixels{"F32", {1,64,64,3}, std::vector<uint8_t>(64*64*3*4)};
    const auto latent = vae.encode(pixels, cancel);
    const auto canvas = latent_canvas(latent);
    CHECK_EQ(canvas.width, 64);
    CHECK_EQ(canvas.height, 64);
    const auto rows = vae_rows_bf16(latent);
    const auto decoded = vae.decode(vae_bchw_bf16(rows.data(), 4, 4), cancel);
    CHECK(decoded.shape == std::vector<uint64_t>({1,64,64,4}));
}

TEST(qwen_http_bearer_key_is_taken_from_the_named_environment) {
    auto j = config();
    j["transport"] = {{"api_key_env", "RAD_TEST_REMOTE_AUX_KEY"}};
    auto s = parse_settings(j.dump());
    unsetenv("RAD_TEST_REMOTE_AUX_KEY");
    rejects([&] { rad::gen::provider::HttpClient c(s.conditioning); });
    setenv("RAD_TEST_REMOTE_AUX_KEY", "fixture\r\ninvalid", 1);
    rejects([&] { rad::gen::provider::HttpClient c(s.conditioning); });
    setenv("RAD_TEST_REMOTE_AUX_KEY", "fixture-key", 1);
    rad::gen::provider::HttpClient c(s.conditioning);
    unsetenv("RAD_TEST_REMOTE_AUX_KEY");
}

TEST(qwen_http_client_sends_bearer_credentials) {
    if (!std::getenv("RAD_TEST_HTTP_LOOPBACK")) return;
    httplib::Server server;
    std::string authorization;
    bool has_expectation = false;
    server.Post("/encode/qwen_image", [&](const httplib::Request& req, httplib::Response& res) {
        authorization = req.get_header_value("Authorization");
        has_expectation = req.has_header("Expect");
        auto payload = rad::gen::provider::pack({});
        res.set_content(reinterpret_cast<const char*>(payload.data()), payload.size(), "application/octet-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    REQUIRE(port > 0);
    std::thread worker([&] { server.listen_after_bind(); });
    setenv("RAD_TEST_REMOTE_AUX_KEY", "fixture-key", 1);
    rad::gen::provider::HttpSettings settings;
    settings.origin = "http://127.0.0.1:" + std::to_string(port);
    settings.path = "/encode/qwen_image";
    settings.api_key_env = "RAD_TEST_REMOTE_AUX_KEY";
    rad::gen::provider::HttpClient client(settings);
    std::atomic<bool> cancel{false};
    rad::gen::provider::Message request;
    request.tensors["large"] = {"U8", {2048}, std::vector<uint8_t>(2048)};
    try { client.call(request, cancel); } catch (...) {
        server.stop(); worker.join(); unsetenv("RAD_TEST_REMOTE_AUX_KEY"); throw;
    }
    server.stop(); worker.join(); unsetenv("RAD_TEST_REMOTE_AUX_KEY");
    CHECK_EQ(authorization, std::string("Bearer fixture-key"));
    CHECK(!has_expectation);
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

TEST(qwen_native_preparation_accepts_1024_output_and_two_aspect_preserved_references) {
    Pipeline p;
    std::atomic<bool> cancel{false};
    const std::vector<rad::mm::Frame> refs{
        {64,32,std::vector<uint8_t>(64*32*3,255)},
        {32,64,std::vector<uint8_t>(32*64*3,64)}};
    const auto prepared = p.pipeline.prepare("combine both images", "", refs,
                                             Canvas{1024,1024}, false, cancel);
    CHECK_EQ(prepared.canvas.width, 1024);
    CHECK_EQ(prepared.canvas.height, 1024);
    CHECK(prepared.initial_latent.shape == std::vector<uint64_t>({1,64,64,64}));
    REQUIRE(prepared.reference_latents.size() == 2);
    REQUIRE(p.vae->inputs.size() == 2);
    const auto& first = p.vae->inputs[0];
    CHECK(first.shape == std::vector<uint64_t>({1,1024,1024,3}));
    // Uniform 16x scaling puts the wide image in the middle half of its output canvas.
    CHECK_EQ(get(first, 255*1024*3), 0.0f);
    CHECK_EQ(get(first, 256*1024*3), 1.0f);
    CHECK_EQ(get(first, 767*1024*3), 1.0f);
    CHECK_EQ(get(first, 768*1024*3), 0.0f);
    const auto second_canvas = reference_canvas(32,64,1024);
    CHECK(p.vae->inputs[1].shape == std::vector<uint64_t>(
        {1,uint64_t(second_canvas.height),uint64_t(second_canvas.width),3}));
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

TEST(qwen_external_conditioning_uses_remote_rows_and_image_insertion_metadata) {
    Prepared p;
    p.conditioning.metadata = {{"positive", {{"image_slots", {1}}}}};
    Tensor t{"F32", {1,3,4096}, std::vector<uint8_t>(3*4096*4)};
    const float tag = 0.5f;
    std::memcpy(t.data.data()+4096*4,&tag,4);
    p.conditioning.tensors["positive.cond"] = t;
    p.reference_latents.push_back({"F32", {1,64,2,2}, std::vector<uint8_t>(64*4*4)});
    const auto branch = conditioning_rows(p,"positive",16);
    CHECK_EQ(branch.count,int64_t(3));
    CHECK_EQ(branch.width,int64_t(4096));
    CHECK(branch.layout.seg == std::vector<int32_t>({0,1,5,7}));
    CHECK_EQ(rad_bf16_to_f32(branch.bf16[4096]),0.5f);
    rejects([&] { conditioning_rows(p,"negative",16); });
    rejects([&] { conditioning_rows(p,"positive",6); });
    p.conditioning.metadata["positive"]["image_slots"] = {4};
    rejects([&] { conditioning_rows(p,"positive",16); });
    p.conditioning.metadata["positive"]["image_slots"] = {1};
    p.conditioning.tensors["positive.attention_mask"] = {"BOOL",{1,3},{1,0,1}};
    rejects([&] { conditioning_rows(p,"positive",16); });
}

TEST(qwen_vae_layout_conversion_preserves_every_channel_and_spatial_row) {
    Tensor t{"F32",{1,64,2,4},std::vector<uint8_t>(64*8*4)};
    for (size_t i = 0; i < 64*8; ++i) {
        const float v = float(i)/128;
        std::memcpy(t.data.data()+i*4,&v,4);
    }
    const auto rows = vae_rows_bf16(t);
    REQUIRE(rows.size() == 64*8);
    for (size_t c = 0; c < 64; ++c)
        for (size_t r = 0; r < 8; ++r)
            CHECK_EQ(rows[r*64+c],rad_f32_to_bf16(float(c*8+r)/128));
    const auto bchw = vae_bchw_bf16(rows.data(),2,4);
    CHECK(bchw.shape == std::vector<uint64_t>({1,64,1,2,4}));
    for (size_t i = 0; i < 64*8; ++i) {
        uint16_t v;
        std::memcpy(&v,bchw.data.data()+i*2,2);
        CHECK_EQ(v,rad_f32_to_bf16(float(i)/128));
    }
    rejects([&] { vae_bchw_bf16(nullptr,2,4); });
    CHECK(vae_rows_bf16(bchw) == rows);
    auto invalid = bchw;
    invalid.shape[2] = 2;
    rejects([&] { vae_rows_bf16(invalid); });
    t.shape[1] = 16;
    rejects([&] { vae_rows_bf16(t); });
}
RAD_TEST_MAIN()

TEST(remote_image_operation_cancels_before_response_and_connection_can_be_reused) {
    if (!std::getenv("RAD_TEST_HTTP_LOOPBACK")) return;
    httplib::Server server;
    std::promise<void> entered, release;
    auto unblock = release.get_future().share();
    std::atomic<int> requests{0};
    server.Post("/encode", [&](const httplib::Request&, httplib::Response& res) {
        if (++requests == 1) { entered.set_value(); unblock.wait(); }
        auto payload = rad::gen::provider::pack({});
        res.set_content(reinterpret_cast<const char*>(payload.data()),payload.size(),"application/octet-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1"); REQUIRE(port > 0);
    std::thread serving([&] { server.listen_after_bind(); });
    rad::gen::provider::HttpSettings settings;
    settings.origin = "http://127.0.0.1:"+std::to_string(port);
    rad::gen::provider::HttpClient client(settings);
    std::atomic<bool> cancel{false};
    auto operation = std::async(std::launch::async, [&] {
        try { client.call({},cancel); return false; } catch (const std::exception&) { return true; }
    });
    const bool dispatched = entered.get_future().wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    const auto start = std::chrono::steady_clock::now(); cancel = true;
    const bool stopped = operation.wait_for(std::chrono::milliseconds(500)) == std::future_status::ready;
    double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    bool reused = false;
    if (stopped) {
        try { std::atomic<bool> fresh{false}; client.call({},fresh); reused = true; } catch (...) {}
    }
    release.set_value(); server.stop(); serving.join();
    CHECK(dispatched); CHECK(stopped); CHECK(operation.get()); CHECK(reused);
    std::fprintf(stderr,"remote cancel observed in %.3f ms; second request before first server operation released: %s\n",ms,reused?"yes":"no");
}
