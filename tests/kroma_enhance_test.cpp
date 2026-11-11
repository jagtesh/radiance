#include "rad_test.h"
#include "gen/driver.h"
#include "gen/kroma_enhance.h"
#include "rad_plugin.h"
#include "rad_runtime.h"
#include <cpp-httplib/httplib.h>
#include <cstring>
#include <thread>

using namespace rad::gen;
using namespace rad::gen::kroma_enhance;
namespace {
constexpr int32_t image_h = 27, image_w = 45;
constexpr int32_t crop_h = 24, crop_w = 40;
constexpr int32_t crop_top = 1, crop_left = 2;
constexpr int32_t latent_h = crop_h / 8, latent_w = crop_w / 8;
constexpr uint64_t seed = 123456789;
constexpr uint64_t initial_f32_hash = 0x1d42e94e7d29b03cull;
constexpr size_t image_rows = ((latent_h + 1) / 2) * ((latent_w + 1) / 2);

provider::Tensor raw_fixture(const std::string& dtype, bool zero = false) {
    constexpr size_t count = 16 * latent_h * latent_w;
    const size_t element = dtype == "F32" ? 4 : 2;
    provider::Tensor out{dtype, {1, 16, 1, latent_h, latent_w}, std::vector<uint8_t>(count * element)};
    for (size_t i = 0; !zero && i < count; ++i) {
        const float value = float(int(i % 29) - 14) / 9.0f;
        if (element == 4) {
            std::memcpy(out.data.data() + i * element, &value, element);
        } else {
            const uint16_t bits = dtype == "BF16" ? rad_f32_to_bf16(value) : rad_f32_to_f16(value);
            std::memcpy(out.data.data() + i * element, &bits, element);
        }
    }
    return out;
}

uint64_t packed_hash(const uint16_t* values, size_t count) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < count; ++i) hash = (hash ^ values[i]) * 0x100000001b3ull;
    return hash;
}

float tensor_value(const provider::Tensor& tensor, size_t index) {
    float value;
    std::memcpy(&value, tensor.data.data() + index * sizeof(value), sizeof(value));
    return value;
}
}

template <class F> bool throws(F f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

TEST(kroma_schedule_truncates_expanded_simple_schedule) {
    const auto s = sigmas(12);
    REQUIRE_EQ(s.size(), size_t(13));
    // PyTorch CPU ModelSamplingFlux(mu=1.15), simple schedule 48,
    // last 13 entries, obtained from the installed ComfyUI runtime.
    const float expected[] = {0.5128440856933594f, 0.48429667949676514f,
        0.4539813697338104f, 0.4215686619281769f, 0.38717612624168396f,
        0.35043519735336304f, 0.31090107560157776f, 0.26866525411605835f,
        0.22321593761444092f, 0.17392660677433014f, 0.1208229809999466f,
        0.06315743923187256f};
    for (int i = 0; i < 12; ++i) {
        CHECK_EQ(s[size_t(i)], expected[i]);
        if (i) CHECK(s[size_t(i)] < s[size_t(i-1)]);
    }
    CHECK_EQ(s.back(), 0.0f);
    CHECK_EQ(sigmas(1).size(), size_t(2));
    CHECK_EQ(sigmas(100).size(), size_t(101));
    CHECK(throws([] { sigmas(0); }));
    CHECK(throws([] { sigmas(101); }));
}

TEST(kroma_pixels_and_geometry) {
    CHECK(valid_geometry(40, 24));
    CHECK(valid_geometry(41, 24));
    CHECK(!valid_geometry(7, 24));
    CHECK(!valid_geometry(2048, 2048));
    rad::mm::Frame frame{8, 8, std::vector<uint8_t>(8 * 8 * 3)};
    frame.rgb[2] = 255;
    auto t = pixels(frame);
    CHECK_EQ(t.shape[1], uint64_t(8));
    CHECK_EQ(t.shape[2], uint64_t(8));
    float v; std::memcpy(&v, t.data.data() + 2 * sizeof(float), sizeof(v));
    CHECK_EQ(v, 1.0f);
    require_output_geometry(frame, rad::mm::FrameRGBA{8, 8, std::vector<uint8_t>(8 * 8 * 4)});
    CHECK(throws([&] { require_output_geometry(frame, rad::mm::FrameRGBA{7, 8, std::vector<uint8_t>(7 * 8 * 4)}); }));
    frame.rgb.pop_back();
    CHECK(throws([&] { pixels(frame); }));
}

TEST(kroma_odd_source_canvas_preserves_border_around_center_crop) {
    rad::mm::Frame source{image_w, image_h, std::vector<uint8_t>(image_w * image_h * 3)};
    for (int32_t y = 0; y < image_h; ++y)
        for (int32_t x = 0; x < image_w; ++x) {
            const size_t i = (size_t(y) * image_w + x) * 3;
            source.rgb[i] = uint8_t(x);
            source.rgb[i + 1] = uint8_t(y);
            source.rgb[i + 2] = 127;
        }
    const auto input = pixels(source);
    REQUIRE(input.shape == std::vector<uint64_t>({1, crop_h, crop_w, 3}));
    REQUIRE_EQ(input.data.size(), size_t(crop_h * crop_w * 3 * sizeof(float)));
    CHECK_EQ(tensor_value(input, 0), float(crop_left) / 255.0f);
    CHECK_EQ(tensor_value(input, 1), float(crop_top) / 255.0f);
    CHECK_EQ(tensor_value(input, (crop_h * crop_w - 1) * 3), float(crop_left + crop_w - 1) / 255.0f);
    rad::mm::FrameRGBA crop{crop_w, crop_h, std::vector<uint8_t>(crop_w * crop_h * 4, 255)};
    const auto output = restore_canvas(source, std::move(crop));
    REQUIRE_EQ(output.w, image_w);
    REQUIRE_EQ(output.h, image_h);
    REQUIRE_EQ(output.rgba.size(), size_t(image_w * image_h * 4));
    for (int32_t y = 0; y < image_h; ++y)
        for (int32_t x = 0; x < image_w; ++x) {
            const size_t rgb = (size_t(y) * image_w + x) * 3;
            const size_t rgba = (size_t(y) * image_w + x) * 4;
            const bool inside = y >= crop_top && y < crop_top + crop_h &&
                                x >= crop_left && x < crop_left + crop_w;
            for (size_t c = 0; c < 3; ++c)
                CHECK_EQ(output.rgba[rgba + c], inside ? uint8_t(255) : source.rgb[rgb + c]);
            CHECK_EQ(output.rgba[rgba + 3], 255);
        }
}

TEST(kroma_flow_initialization) {
    auto x = initialize({2.0f, -1.0f}, {0.0f, 3.0f}, 0.25f);
    CHECK_NEAR(x[0], 1.5f, 1e-7f);
    CHECK_NEAR(x[1], 0.0f, 1e-7f);
    CHECK(throws([] { initialize({1.0f}, {}, 0.25f); }));
    CHECK(throws([] { initialize({1.0f}, {0.0f}, 1.1f); }));
}

TEST(kroma_wan21_initialization_matches_pytorch_on_odd_latent_grid) {
    const float sigma = sigmas(12).front();
    // PyTorch CPU: arange % 29 fixture in the returned VAE dtype, seeded randn
    // in that dtype, then F32 Wan21.process_in and CONST noise scaling. Circular
    // 2x2 patch packing and BF16 conversion give the native first-step inputs.
    const auto f32 = initial_rows(raw_fixture("F32"), image_h, image_w, seed, sigma);
    CHECK_EQ(f32.size(), image_rows * 64);
    CHECK_EQ(packed_hash(f32.data(), f32.size()), initial_f32_hash);
    const auto bf16 = initial_rows(raw_fixture("BF16"), image_h, image_w, seed, sigma);
    CHECK_EQ(packed_hash(bf16.data(), bf16.size()), 0xa2dbcfea2cc8ff45ull);
    const auto f16 = initial_rows(raw_fixture("F16"), image_h, image_w, seed, sigma);
    CHECK_EQ(packed_hash(f16.data(), f16.size()), 0xdc8e33f46a714d91ull);
    const auto zero = initial_rows(raw_fixture("F32", true), image_h, image_w, seed, sigma);
    CHECK_EQ(packed_hash(zero.data(), zero.size()), 0x3f89efdcd805aa97ull);
    const auto decoded = vae_latent(f32.data(), image_h, image_w);
    CHECK(decoded.dtype == "F32");
    CHECK(decoded.shape == std::vector<uint64_t>({1, 16, 1, latent_h, latent_w}));
    CHECK_EQ(tensor_value(decoded, 0), -0.7641098499298096f);
    CHECK_EQ(tensor_value(decoded, 3), 0.074107825756073f);
    CHECK_EQ(tensor_value(decoded, 5), -2.116757869720459f);
}

TEST(kroma_driver_encodes_source_initializes_first_step_and_decodes_exact_canvas) {
    if (!std::getenv("RAD_TEST_HTTP_LOOPBACK")) return;
    const std::string sha(64, 'a');
    std::atomic<int> encoded{0}, conditioned{0}, decoded{0};
    std::atomic<bool> hold_conditioning{false}, conditioning_pending{false};
    httplib::Server server;
    auto reply_wire = [](httplib::Response& response, const provider::Message& message) {
        const auto wire = provider::pack(message);
        response.set_content(reinterpret_cast<const char*>(wire.data()), wire.size(),
                             "application/octet-stream");
    };
    server.Post("/vae", [&](const httplib::Request& request, httplib::Response& response) {
        const auto call = provider::unpack({request.body.begin(), request.body.end()});
        const std::string op = call.metadata.at("operation");
        const auto& input = call.tensors.at("input");
        provider::Message reply;
        reply.metadata = {{"operation", op}, {"vae_sha256", sha}};
        if (op == "encode") {
            if (input.dtype == "F32" && input.shape == std::vector<uint64_t>({1, crop_h, crop_w, 3}) &&
                tensor_value(input, 0) == 193.0f / 255.0f &&
                tensor_value(input, (crop_h * crop_w - 1) * 3) == 221.0f / 255.0f &&
                call.metadata.at("expected_vae_sha256") == sha)
                ++encoded;
            reply.tensors["output"] = raw_fixture("F32");
        } else {
            if (op == "decode" && input.dtype == "F32" &&
                input.shape == std::vector<uint64_t>({1, 16, 1, latent_h, latent_w}) &&
                tensor_value(input, 0) == -0.7571f && tensor_value(input, latent_h * latent_w) == -0.7089f &&
                call.metadata.at("expected_vae_sha256") == sha)
                ++decoded;
            reply.tensors["output"] = {"F32", {1, crop_h, crop_w, 3},
                                       std::vector<uint8_t>(crop_h * crop_w * 3 * sizeof(float))};
        }
        reply_wire(response, reply);
    });
    server.Post("/encode/krea2", [&](const httplib::Request& request, httplib::Response& response) {
        const auto call = provider::unpack({request.body.begin(), request.body.end()});
        if (call.metadata.at("prompt") == "add detail" && call.metadata.at("encode_negative") == false &&
            call.metadata.at("keep_vision") == true && call.tensors.empty())
            ++conditioned;
        if (hold_conditioning.load()) {
            conditioning_pending = true;
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (hold_conditioning.load() && std::chrono::steady_clock::now() < limit)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        provider::Message reply;
        reply.metadata = {{"positive", nlohmann::json::object()}};
        reply.tensors["positive.cond"] = {"BF16", {1, 2, 12 * 2560},
                                         std::vector<uint8_t>(2 * 12 * 2560 * 2)};
        reply_wire(response, reply);
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    REQUIRE(port > 0);
    std::thread worker([&] { server.listen_after_bind(); });
    struct Join {
        httplib::Server& server;
        std::thread& worker;
        ~Join() { server.stop(); worker.join(); }
    } join{server, worker};

    rad::Program program;
    program.ctx.max_tok = 32;
    program.ctx.max_seqs = 2;
    auto& d = program.generator;
    d.name = "kroma-enhance";
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.latent_scale = d.size_multiple = 16;
    d.pixel_channels = 3;
    d.latent_channels = 64;
    d.slot_rows = 1;
    d.max_refs = 1;
    d.ref_area = 1;
    d.max_tokens = 16;
    d.max_lanes = 2;
    d.cond_rows = 8;
    d.rope_hw_scale = 1.0;
    d.default_steps = 12;
    program.kv_groups.resize(1);
    program.buffers.resize(1);
    const auto buffer = [&](const char* name, int64_t rows, int64_t cols) {
        rad::BufferInfo info;
        info.name = name;
        info.decl.dtype = RAD_BF16;
        info.decl.rank = 2;
        info.decl.kind = RAD_BUF_PERSIST;
        info.decl.shape[0] = rows;
        info.decl.shape[1] = cols;
        info.bytes = rows * cols * 2;
        program.buffers.push_back(info);
    };
    buffer("te.taps", 8 * 12, 2560);
    buffer("lat_state", 32, 64);
    buffer("lat_preview", 32, 64);
    struct TestStream {
        RadStream handle = nullptr;
        ~TestStream() { if (handle) rad_stream_destroy(handle); }
    } stream;
    REQUIRE_EQ(rad_stream_create(&stream.handle, 0), RAD_OK);
    Driver driver;
    REQUIRE_EQ(driver.init(program, nullptr, {{0, stream.handle}}), RAD_OK);
    krea::Settings settings;
    settings.conditioning.origin = settings.vae.origin = "http://127.0.0.1:" + std::to_string(port);
    settings.conditioning.path = "/encode/krea2";
    settings.vae.path = "/vae";
    settings.vae_sha256 = sha;
    settings.conditioning.operation_ms = settings.vae.operation_ms = 5000;
    REQUIRE_EQ(driver.enable_kroma_enhance(program, std::make_unique<Pipeline>(settings)), RAD_OK);

    auto make_request = [] {
        auto out = std::make_unique<Request>();
        out->width = image_w;
        out->height = image_h;
        out->sampler = RAD_GEN_SAMPLER_EULER;
        out->scheduler = RAD_GEN_SCHED_SIMPLE;
        out->seed = seed;
        out->auxiliary = std::make_shared<qwen::AuxiliaryRequest>();
        out->auxiliary->prompt = "add detail";
        out->auxiliary->references.push_back({image_w, image_h,
            std::vector<uint8_t>(image_w * image_h * 3, 127)});
        auto& rgb = out->auxiliary->references.front().rgb;
        rgb[(crop_top * image_w + crop_left) * 3] = 193;
        rgb[((crop_top + crop_h - 1) * image_w + crop_left + crop_w - 1) * 3] = 221;
        out->ticket = std::make_shared<Ticket>();
        return out;
    };
    std::string why;
    auto invalid = make_request();
    invalid->width += 8;
    REQUIRE_EQ(driver.submit(std::move(invalid), &why), RAD_E_INVAL);
    CHECK(why.find("source canvas") != std::string::npos);
    auto request = make_request();
    auto ticket = request->ticket;
    REQUIRE_EQ(driver.submit(std::move(request), &why), RAD_OK);

    const auto schedule = sigmas(12);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    int conditions = 0, steps = 0, decodes = 0, images = 0;
    Image result;
    bool timed_out = false;
    while (!ticket->finished() && std::chrono::steady_clock::now() < until) {
        const RadBatch* batch = driver.next(0);
        if (!batch) {
            if (ticket->next(&result, 0, &timed_out)) ++images;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        REQUIRE_EQ(rad_stream_sync(stream.handle), RAD_OK);
        const auto& g = *batch->gen_b;
        if (batch->gen == RAD_GEN_PASS_COND) {
            ++conditions;
            CHECK_EQ(g.rows, 2);
            REQUIRE_EQ(driver.uploads().size(), size_t(1));
            CHECK_EQ(driver.uploads().front().buf, rad_buf(1));
        } else if (batch->gen == RAD_GEN_PASS_DENOISE) {
            REQUIRE(steps < 12);
            CHECK_EQ(g.n_img, int64_t(image_rows));
            CHECK_EQ(g.n_mode_h[1], 0);
            CHECK_EQ(g.sigma[0], schedule[size_t(steps)]);
            CHECK_EQ(g.sigma_next[0], schedule[size_t(steps) + 1]);
            CHECK_EQ(g.pair[0], -1);
            if (steps == 0) {
                REQUIRE_EQ(driver.uploads().size(), size_t(1));
                const auto& upload = driver.uploads().front();
                CHECK_EQ(upload.buf, rad_buf(2));
                CHECK_EQ(upload.offset, 0);
                REQUIRE_EQ(upload.bytes, int64_t(image_rows * 64 * sizeof(uint16_t)));
                CHECK_EQ(packed_hash(static_cast<const uint16_t*>(upload.host), image_rows * 64),
                         initial_f32_hash);
            } else {
                CHECK(driver.uploads().empty());
            }
            ++steps;
        } else if (batch->gen == RAD_GEN_PASS_DECODE) {
            ++decodes;
            CHECK_EQ(g.dec_height, image_h);
            CHECK_EQ(g.dec_width, image_w);
            REQUIRE_EQ(driver.readbacks().size(), size_t(1));
            const auto& readback = driver.readbacks().front();
            CHECK_EQ(readback.buf, rad_buf(2));
            CHECK_EQ(readback.offset, 0);
            REQUIRE_EQ(readback.bytes, int64_t(image_rows * 64 * sizeof(uint16_t)));
            std::memset(readback.host, 0, size_t(readback.bytes));
        }
        CHECK_OK(driver.done());
    }
    REQUIRE(ticket->finished());
    CHECK_EQ(ticket->status(), RAD_OK);
    CHECK_EQ(conditions, 1);
    CHECK_EQ(steps, 12);
    CHECK_EQ(decodes, 1);
    CHECK_EQ(images, 1);
    CHECK_EQ(encoded.load(), 1);
    CHECK_EQ(conditioned.load(), 1);
    CHECK_EQ(decoded.load(), 1);
    CHECK_EQ(result.w, image_w);
    CHECK_EQ(result.h, image_h);
    CHECK_EQ(result.ch, 4);
    REQUIRE_EQ(result.px.size(), size_t(image_w * image_h * 4));
    for (int32_t y = 0; y < image_h; ++y)
        for (int32_t x = 0; x < image_w; ++x) {
            const size_t i = (size_t(y) * image_w + x) * 4;
            const bool inside = y >= crop_top && y < crop_top + crop_h &&
                                x >= crop_left && x < crop_left + crop_w;
            for (size_t c = 0; c < 3; ++c) CHECK_EQ(int(result.px[i + c]), inside ? 0 : 127);
            CHECK_EQ(int(result.px[i + 3]), 255);
        }

    hold_conditioning = true;
    auto pending = make_request();
    auto pending_ticket = pending->ticket;
    REQUIRE_EQ(driver.submit(std::move(pending), &why), RAD_OK);
    const auto pending_limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!conditioning_pending.load() && std::chrono::steady_clock::now() < pending_limit) {
        CHECK(driver.next(0) == nullptr);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(conditioning_pending.load());
    driver.shutdown("test shutdown", RAD_E_STATE);
    CHECK(pending_ticket->cancel.load());
    CHECK(pending_ticket->finished());
    CHECK_EQ(pending_ticket->status(), RAD_E_STATE);
    hold_conditioning = false;
}

RAD_TEST_MAIN()
