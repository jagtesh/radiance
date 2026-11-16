#include "rad_test.h"
#include "gen/driver.h"
#include "gen/krea_edit.h"
#include "rad_plugin.h"
#include <cpp-httplib/httplib.h>
#include <cstring>
#include <thread>

using namespace rad::gen;

TEST(krea_identity_fit_matches_pixel_grid_rules) {
    const auto near = krea::reference_fit({1000, 1000}, {840, 872});
    CHECK_EQ(near.width, 840);
    CHECK_EQ(near.height, 872);
    CHECK_EQ(near.crop_width, 963);
    CHECK_EQ(near.crop_height, 1000);
    CHECK_EQ(near.x, 18);
    CHECK_EQ(near.y, 0);

    const auto wide = krea::reference_fit({1000, 500}, {840, 1256});
    CHECK_EQ(wide.width, 832);
    CHECK_EQ(wide.height, 416);
    CHECK_EQ(wide.crop_width, 990);
    CHECK_EQ(wide.crop_height, 495);
    CHECK_EQ(wide.x, 5);
    CHECK_EQ(wide.y, 2);
}

TEST(krea_identity_grounded_prompt_keeps_vision_for_both_branches) {
    rad::mm::Frame frame{1536, 4, std::vector<uint8_t>(1536 * 4 * 3)};
    for (int y = 0; y < frame.h; ++y) {
        for (int x = 0; x < frame.w; ++x)
            frame.rgb[(size_t(y) * frame.w + x) * 3] = uint8_t((x % 2) * 255);
    }
    const auto request = krea::grounded_request(frame, "make the sign blue");
    const std::string positive = request.metadata.at("prompt");
    const std::string negative = request.metadata.at("negative_prompt");
    CHECK(positive.find("<|vision_start|><|image_pad|><|vision_end|>make the sign blue") != std::string::npos);
    CHECK(negative.find("<|vision_end|><|im_end|>") != std::string::npos);
    CHECK(request.metadata.at("encode_negative") == false);
    CHECK(request.metadata.at("keep_vision") == true);
    CHECK(request.metadata.at("images") == nlohmann::json::array({nullptr}));
    const auto& image = request.tensors.at("image_0");
    CHECK_EQ(image.dtype, std::string("F32"));
    CHECK(image.shape == std::vector<uint64_t>({1, 2, 768, 3}));
    float red;
    std::memcpy(&red, image.data.data(), sizeof(red));
    CHECK_EQ(red, 0.5f);
}

TEST(krea_two_picture_edit_grounds_both_and_boosts_only_the_person) {
    rad::mm::Frame scene{64, 32, std::vector<uint8_t>(64 * 32 * 3, 10)};
    rad::mm::Frame person{32, 48, std::vector<uint8_t>(32 * 48 * 3, 200)};
    const auto request = krea::grounded_request({&scene, &person}, "place this person at the table");
    const std::string positive = request.metadata.at("prompt");
    const std::string negative = request.metadata.at("negative_prompt");
    const std::string two = "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>";
    CHECK(positive.find(two + "place this person at the table<|im_end|>") != std::string::npos);
    CHECK(negative.find(two + "<|im_end|>") != std::string::npos);
    CHECK(request.metadata.at("images") == nlohmann::json::array({nullptr, nullptr}));
    CHECK(request.tensors.at("image_0").shape == std::vector<uint64_t>({1, 32, 64, 3}));
    CHECK(request.tensors.at("image_1").shape == std::vector<uint64_t>({1, 48, 32, 3}));
    bool refused = false;
    try { krea::grounded_request(std::vector<const rad::mm::Frame*>{&scene, &person, &scene}, "x"); }
    catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);

    /* Two references in one run: the scene's rows at frame 1, the person's at frame 2, and the
     * boost on the person's rows alone. */
    rad::gen::provider::Tensor la{"F32", {1, 16, 4, 6}, std::vector<uint8_t>(16 * 4 * 6 * 4)};
    rad::gen::provider::Tensor lb{"F32", {1, 16, 4, 4}, std::vector<uint8_t>(16 * 4 * 4 * 4)};
    auto a = krea::identity_reference(la, {48, 32}, {48, 32}, 1);
    auto b = krea::identity_reference(lb, {32, 32}, {48, 32}, 2);
    const size_t na = a.rows.size() / 64, nb = b.rows.size() / 64;
    CHECK_EQ(na, (size_t)6);
    CHECK_EQ(nb, (size_t)4);
    CHECK_EQ(a.boost_rows, (int64_t)na);
    std::vector<krea::IdentityReference> refs;
    refs.push_back(std::move(a));
    refs.push_back(std::move(b));
    const auto joined = krea::join_references(std::move(refs));
    const size_t n = joined.rows.size() / 64;
    REQUIRE_EQ(n, na + nb);
    CHECK_EQ(joined.boost_rows, (int64_t)nb);
    for (size_t i = 0; i < n; ++i) CHECK_EQ(joined.rope[i], i < na ? 1.0f : 2.0f);
    /* The person's narrower grid is centred in the target's: columns offset by half a token. */
    CHECK_EQ(joined.rope[2 * n + na], 0.5f);
    CHECK_EQ(joined.rope[2 * n], 0.0f);
}

TEST(krea_identity_reference_uses_wan_affine_patch_order_and_replicate_padding) {
    provider::Tensor tensor{"F32", {1, 16, 1, 2, 3}, std::vector<uint8_t>(16 * 2 * 3 * 4)};
    for (size_t i = 0; i < 6; ++i) {
        const float v = -0.7571f + 2.8184f * float(i);
        std::memcpy(tensor.data.data() + i * sizeof(v), &v, sizeof(v));
    }
    const auto ref = krea::identity_reference(tensor, {24, 16}, {40, 32});
    CHECK_EQ(ref.width, 2);
    CHECK_EQ(ref.height, 1);
    CHECK(ref.rope == std::vector<float>({1.0f, 1.0f, 0.5f, 0.5f, 0.5f, 1.5f, 0.0f, 0.0f}));
    const std::vector<float> packed = {0.0f, 1.0f, 3.0f, 4.0f, 2.0f, 2.0f, 5.0f, 5.0f};
    for (size_t i = 0; i < packed.size(); ++i)
        CHECK_EQ(rad_bf16_to_f32(ref.rows[(i / 4) * 64 + i % 4]), packed[i]);
    CHECK_EQ(rad_bf16_to_f32(ref.rows[4]), rad_bf16_to_f32(rad_f32_to_bf16(0.7089f / 1.4541f)));
    CHECK_EQ(krea::identity_ref_boost, 2.0f);
    CHECK_EQ(krea::identity_ref_boost_a, 1.0f);
}

TEST(krea_v2_reference_placement_changes_layout_without_changing_identity_tokens) {
    provider::Tensor tensor{"F32", {1, 16, 4, 4}, std::vector<uint8_t>(16 * 4 * 4 * 4)};
    const auto aligned = krea::identity_reference(tensor, {32, 32}, {48, 48}, 2, false);
    const auto beside = krea::identity_reference(tensor, {32, 32}, {48, 48}, 2, true);
    CHECK(aligned.rows == beside.rows);
    const size_t n = beside.rows.size() / 64;
    CHECK_EQ(n, size_t(4));
    for (size_t i = 0; i < n; ++i) {
        CHECK_EQ(beside.rope[i], 2.0f);
        CHECK_EQ(beside.rope[n+i], aligned.rope[n+i]);
        CHECK_EQ(beside.rope[2*n+i], float(3 + i % 2));
        CHECK_EQ(aligned.rope[2*n+i], float(.5 + i % 2));
    }
}

TEST(krea_identity_driver_joins_reference_before_target_and_crops_the_vae_input) {
    if (!std::getenv("RAD_TEST_HTTP_LOOPBACK")) return;
    const std::string sha(64, 'a');
    std::atomic<bool> encode_contract{false}, decode_contract{false}, grounding_contract{false};
    httplib::Server server;
    auto respond = [](httplib::Response& response, const provider::Message& message) {
        const auto wire = provider::pack(message);
        response.set_content(reinterpret_cast<const char*>(wire.data()), wire.size(),
                             "application/octet-stream");
    };
    server.Post("/vae", [&](const httplib::Request& req, httplib::Response& response) {
        const auto call = provider::unpack(std::vector<uint8_t>(req.body.begin(), req.body.end()));
        const std::string op = call.metadata.at("operation");
        const auto& input = call.tensors.at("input");
        provider::Message reply;
        reply.metadata = {{"operation", op}, {"vae_sha256", sha}};
        if (op == "encode") {
            encode_contract = input.dtype == "F32" && input.shape == std::vector<uint64_t>({1,32,64,3})
                && call.metadata.at("expected_vae_sha256") == sha;
            reply.tensors["output"] = {"F32", {1,16,1,4,8}, std::vector<uint8_t>(16 * 4 * 8 * 4)};
        } else {
            decode_contract = input.dtype == "BF16" &&
                input.shape == std::vector<uint64_t>({1,16,1,9,9});
            reply.tensors["output"] = {"F32", {1,72,72,3}, std::vector<uint8_t>(72 * 72 * 3 * 4)};
        }
        respond(response, reply);
    });
    server.Post("/encode/krea2", [&](const httplib::Request& req, httplib::Response& response) {
        const auto call = provider::unpack(std::vector<uint8_t>(req.body.begin(), req.body.end()));
        grounding_contract = call.metadata.at("prompt").get<std::string>().find("same face") != std::string::npos
            && call.metadata.at("encode_negative") == false && call.metadata.at("keep_vision") == true
            && call.tensors.at("image_0").shape == std::vector<uint64_t>({1,32,64,3});
        provider::Message reply;
        reply.metadata = {{"positive", nlohmann::json::object()}, {"negative", nlohmann::json::object()}};
        for (const auto* branch : {"positive.cond", "negative.cond"})
            reply.tensors[branch] = {"BF16", {1,2,12 * 2560}, std::vector<uint8_t>(2 * 12 * 2560 * 2)};
        respond(response, reply);
    });

    rad::Program prog;
    prog.ctx.max_tok = 128;
    prog.ctx.max_seqs = 2;
    auto& d = prog.generator;
    d.name = "krea-2-turbo";
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.latent_scale = d.size_multiple = 16;
    d.pixel_channels = 3;
    d.latent_channels = 64;
    d.slot_rows = 1;
    d.max_refs = 1;
    d.ref_area = 1;
    d.max_tokens = 64;
    d.max_lanes = 2;
    d.cond_rows = 16;
    d.rope_hw_scale = 1.0;
    d.default_steps = 10;
    d.dyn_shift = d.shift_exp = 1;
    d.base_shift = d.max_shift = 1.15;
    d.base_seq = 256; d.max_seq = 6400;
    d.sigma_grid = 10000;
    prog.kv_groups.resize(1);
    prog.buffers.resize(1);
    const auto buffer = [&](const char* name, int64_t rows, int64_t cols) {
        rad::BufferInfo info;
        info.name = name;
        info.decl.dtype = RAD_BF16;
        info.decl.rank = 2;
        info.decl.kind = RAD_BUF_PERSIST;
        info.decl.shape[0] = rows;
        info.decl.shape[1] = cols;
        info.bytes = rows * cols * 2;
        prog.buffers.push_back(info);
    };
    buffer("te.taps", 16 * 12, 2560);
    buffer("vdec.lat2", 64, 64);
    buffer("dit.ref_input", 32, 64); // Pass staging may be smaller than the model's 64-row ceiling.
    buffer("lat_state", 128, 64);
    struct TestStream {
        RadStream handle = nullptr;
        ~TestStream() { if (handle) rad_stream_destroy(handle); }
    } stream;
    REQUIRE_EQ(rad_stream_create(&stream.handle, 0), RAD_OK);
    Driver driver;
    REQUIRE_EQ(driver.init(prog, nullptr, {Driver::RankIO{0, stream.handle}}), RAD_OK);
    const int port = server.bind_to_any_port("127.0.0.1");
    REQUIRE(port > 0);
    std::thread worker([&] { server.listen_after_bind(); });
    struct Join {
        httplib::Server& server;
        std::thread& worker;
        ~Join() { server.stop(); worker.join(); }
    } join{server, worker};
    krea::Settings settings;
    settings.conditioning.origin = settings.vae.origin = "http://127.0.0.1:" + std::to_string(port);
    settings.conditioning.path = "/encode/krea2";
    settings.vae.path = "/vae";
    settings.vae_sha256 = sha;
    settings.conditioning.operation_ms = settings.vae.operation_ms = 5000;
    REQUIRE_EQ(driver.enable_krea_auxiliary(prog, {}, std::make_unique<krea::EditPipeline>(settings)), RAD_OK);

    auto req = std::make_unique<Request>();
    req->width = req->height = 72;
    req->n = 1;
    req->steps = 1;
    req->cfg = 1.0f;
    req->auxiliary = std::make_shared<qwen::AuxiliaryRequest>();
    req->auxiliary->prompt = "keep the same face";
    req->auxiliary->references.push_back({64, 32, std::vector<uint8_t>(64 * 32 * 3, 127)});
    req->ticket = std::make_shared<Ticket>();
    auto ticket = req->ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(req), &why), RAD_OK);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    int cond = 0, denoise = 0, decode = 0, images = 0;
    while (!ticket->finished() && std::chrono::steady_clock::now() < until) {
        const RadBatch* batch = driver.next(0);
        if (batch) REQUIRE_EQ(rad_stream_sync(stream.handle), RAD_OK);
        if (batch && batch->gen == RAD_GEN_PASS_COND) {
            ++cond;
            CHECK_EQ(batch->gen_b->rows, 2);
            REQUIRE_EQ(driver.uploads().size(), size_t(1));
            CHECK_EQ(driver.uploads().front().buf, rad_buf(1));
        }
        if (batch && batch->gen == RAD_GEN_PASS_DENOISE) {
            ++denoise;
            const auto& g = *batch->gen_b;
            CHECK_EQ(batch->n_tok, 35);
            CHECK_EQ(g.n_img, 25);
            CHECK_EQ(g.n_mode_h[1], 8);
            CHECK_EQ(g.mode_cu[1], 2);
            CHECK_EQ(g.mode_cu[2], 10);
            CHECK_EQ(g.src[2], -26);
            CHECK_EQ(g.src[10], -1);
            CHECK_EQ(g.img_rows[0], 10);
            CHECK_EQ(g.rope_f[2], 1.0f);
            CHECK_EQ(g.rope_f[batch->n_tok + 2], 1.5f);
            CHECK_EQ(g.rope_f[2 * batch->n_tok + 2], 0.5f);
            CHECK_EQ(g.rope_f[10], 0.0f);
            CHECK_EQ(g.sigma[0], 1.0f);
            CHECK_EQ(g.sigma_next[0], 0.0f);
            REQUIRE_EQ(driver.uploads().size(), size_t(2));
            CHECK_EQ(driver.uploads()[0].buf, rad_buf(3));
            CHECK_EQ(driver.uploads()[0].bytes, 8 * 64 * 2);
            CHECK_EQ(driver.uploads()[1].buf, rad_buf(4));
            CHECK_EQ(driver.uploads()[1].bytes, 25 * 64 * 2);
        }
        if (batch && batch->gen == RAD_GEN_PASS_DECODE) {
            ++decode;
            const auto& readback = driver.readbacks().front();
            std::memset(readback.host, 0, size_t(readback.bytes));
        }
        if (batch) CHECK_OK(driver.done());
        Image image;
        bool timed_out = false;
        if (ticket->next(&image, 0, &timed_out)) {
            ++images;
            CHECK_EQ(image.w, 72);
            CHECK_EQ(image.h, 72);
        }
        if (!batch) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(ticket->finished());
    CHECK_EQ(ticket->status(), RAD_OK);
    CHECK_EQ(cond, 1);
    CHECK_EQ(denoise, 1);
    CHECK_EQ(decode, 1);
    CHECK_EQ(images, 1);
    CHECK(encode_contract.load());
    CHECK(decode_contract.load());
    CHECK(grounding_contract.load());
}

RAD_TEST_MAIN()
