/* tests/images_test.cpp -- OpenAI's images API over an image generator (core/server/images.cpp).
 *
 * The generator is faked (server_fakes.h: FakeImageGen finishes every request on submit), so
 * these pin what the server owns: which requests are refused and under which field, the request
 * it hands the generator (sizes rounded to the model's multiple, steps from `quality`, a seed a
 * JavaScript client can read back), the usage split between text and pictures, the background an
 * `auto` resolves to, failures mapped to 400 or 500 in both the body and a stream, multipart
 * uploads, and the stream's events. Cases that encode or decode a picture need the media decoder
 * and skip without it.
 */
#include "server_fakes.h"
#include "manager_protocol.h"
#include "gen/experiment.h"

#include "gen/qwen_pipeline.h"
#include "mm/media.h"

namespace {

struct Images {
    FakeImageGen img;
    std::unique_ptr<Fixture> f;
    Images() {
        f.reset(new Fixture(Fixture::Tweak{ [this](ServerOptions& o, Deps& d) {
            d.images = &img;
            o.image_model = true;
        } }));
    }
    HttpResponse post(const char* path, const json& body) { return f->post(path, body.dump()); }
    json gen(const json& body, int status = 200) {
        HttpResponse r = post("/v1/images/generations", body);
        CHECK_EQ(r.status, status);
        return json::parse(r.body, nullptr, false);
    }
    const gen::Request& last() const { return *img.got.back(); }
};

TEST(image_http_capacity_refuses_explicit_and_default_oversize_before_submit) {
    Images s;
    s.img.inf.max_tokens = 4096;
    s.img.inf.latent_scale = 8;
    s.img.inf.default_width = 1024;
    s.img.inf.default_height = 1024;
    for (const json& body : {json{{"prompt", "bounded"}, {"size", "1024x1024"}},
                             json{{"prompt", "bounded"}}}) {
        const auto reply = s.post("/v1/images/generations", body);
        CHECK_EQ(reply.status, 400);
        CHECK_EQ(str_at(json::parse(reply.body)["error"], "param"), std::string("size"));
        CHECK(s.img.got.empty());
    }
    CHECK_EQ(s.post("/v1/images/generations",
                    {{"prompt", "bounded"}, {"size", "512x512"}}).status, 200);
    CHECK_EQ(s.img.got.size(), size_t(1));
}

TEST(experimental_flow_validates_the_canvas_and_finite_bf16_before_submit) {
    Images s;
    s.img.inf.external_auxiliary = true;
    auto request = [&](const json& flow) {
        return s.post("/v1/images/generations", {{"prompt","research"}, {"size","64x64"},
                                                {"experimental_flow",flow}});
    };
    std::vector<uint8_t> bytes(4 * 4 * 64 * 2);
    for (const auto& flow : {json{{"direction","unknown"},{"bf16_le",""}},
                             json{{"direction","invert"},{"bf16_le","AAAA"}},
                             json{{"direction","replay"}}}) {
        CHECK_EQ(request(flow).status, 400);
    }
    bytes.back() = 0x7f; bytes[bytes.size()-2] = 0x80;
    CHECK_EQ(request({{"direction","invert"},{"bf16_le",base64_encode(bytes.data(),bytes.size())}}).status,400);
    CHECK(s.img.got.empty());
    bytes.back() = 0;
    CHECK_EQ(request({{"direction","replay"},{"bf16_le",base64_encode(bytes.data(),bytes.size())}}).status,200);
    CHECK(s.last().advance && s.last().advance->direction == gen::FlowDirection::Replay);
    CHECK_EQ(s.last().advance->input.size(),size_t(4*4*64));
    CHECK_EQ(s.last().advance->input.back(),uint16_t(0x80));
}

TEST(related_variation_arguments_are_validated_before_submission) {
    Images s;
    for (const auto& body : {json{{"prompt","x"},{"variations",0}},
        json{{"prompt","x"},{"variations",5}}, json{{"prompt","x"},{"variations",2.5}},
        json{{"prompt","x"},{"branch_at_percent",50}},
        json{{"prompt","x"},{"variations",2},{"branch_at_percent",100}},
        json{{"prompt","x"},{"variations",2},{"branch_at_percent",0}},
        json{{"prompt","x"},{"variations",2},{"branch_at_percent","75"}},
        json{{"prompt","x"},{"variations",2},{"n",2}}}) {
        CHECK_EQ(s.post("/v1/images/generations",body).status,400);
        CHECK(s.img.got.empty());
    }
}

TEST(worker_experiments_restore_a_boundary_with_current_loras) {
    if (!mm::decoder_available()) return;
    struct ExperimentImages : FakeImageGen {
        bool supports_experiment(int) const override { return true; }
        int prepare_experiment(gen::Request& r, std::string* why) const override {
            auto& job = *r.experiment;
            if (job.action != gen::ExperimentAction::Initial && job.checkpoint.size() != 2 &&
                !gen::experiment_checkpoint_shape(job.checkpoint)) {
                *why = "invalid test checkpoint";
                return RAD_E_STATE;
            }
            return RAD_OK;
        }
        int submit(std::unique_ptr<gen::Request> r, std::string*) override {
            auto& job = *r->experiment;
            auto& result = job.result;
            result.steps = 2;
            result.step = job.checkpoint.empty() ? 0 : 1 + job.checkpoint[job.checkpoint.size() == 2 ? 0 : 8];
            result.preview_kind = result.step == 0 ? gen::PreviewKind::InitialNoise :
                                  result.step == 1 ? gen::PreviewKind::CleanEstimate : gen::PreviewKind::FinalImage;
            result.checkpoint = {uint8_t(result.step), 0};
            result.preview.w = r->width;
            result.preview.h = r->height;
            result.preview.px.assign(size_t(r->width) * r->height * 4, 255);
            r->ticket->finish(RAD_OK);
            r->admission_hold.reset();
            got.push_back(std::move(r));
            return RAD_OK;
        }
    } image;
    std::vector<std::pair<std::string, double>> acquired_loras;
    int acquisitions = 0;
    Fixture fixture(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        d.images = &image;
        o.image_model = true;
        o.gen_lora_acquire = [&](const std::vector<std::pair<std::string, double>>& loras,
                                 int32_t*, std::shared_ptr<void>*, std::string*, std::string*) {
            acquired_loras = loras;
            ++acquisitions;
            return RAD_OK;
        };
    }});
    json command = {{"action", "initial"}, {"schema_version", RAD_MANAGER_EXPERIMENT_SCHEMA},
                    {"settings", {{"prompt", "ceramic teapot"}, {"seed", 7}}}};
    auto run = [&](int status) {
        auto response = fixture.post(RAD_MANAGER_ROUTE_IMAGE_EXPERIMENT, command.dump());
        CHECK_EQ(response.status, status);
        return json::parse(response.body);
    };
    const json initial = run(200);
    REQUIRE(initial.contains("checkpoint_b64"));
    CHECK_EQ(initial["step"].get<int>(), 0);
    CHECK_EQ(image.got.size(), size_t(1));
    CHECK_EQ(image.got.back()->experiment->opening_steps, 2);
    for (const json& value : {json(3), json(5.0), json("5"), json(nullptr), json(UINT64_MAX)}) {
        command["opening_steps"] = value;
        CHECK_EQ(run(400)["error"]["param"], "opening_steps");
    }
    CHECK_EQ(image.got.size(), size_t(1));
    command["opening_steps"] = 6;
    command["action"] = "advance";
    command["checkpoint_b64"] = initial["checkpoint_b64"];
    command["asset_identity"] = "build-a";
    const json step = run(200);
    REQUIRE(step.contains("checkpoint_b64"));
    CHECK_EQ(step["step"].get<int>(), 1);
    CHECK_EQ(step["preview_kind"].get<std::string>(), std::string("clean_estimate"));
    REQUIRE(image.got.size() == 2);
    CHECK_EQ(image.got.back()->experiment->opening_steps, 6);
    CHECK_EQ(image.got.back()->experiment->checkpoint.front(), uint8_t(0));

    command["checkpoint_b64"] = step["checkpoint_b64"];
    command["asset_identity"] = "build-b";
    command["checkpoint_adapters"] = nullptr;
    command["pinned_adapters"] = "stale metadata";
    CHECK_EQ(acquisitions, 0);
    command["settings"]["loras"] = json::array({{{"name", "style"}, {"weight", 0.6}},
                                                {{"name", "detail"}, {"weight", 0.25}}});
    command["settings"]["prompt"] = "glass teapot";
    command["settings"]["seed"] = 9;
    const json final = run(200);
    REQUIRE(final.contains("step"));
    CHECK_EQ(final["step"].get<int>(), 2);
    CHECK_EQ(final["preview_kind"].get<std::string>(), std::string("final"));
    REQUIRE(image.got.size() == 3);
    CHECK_EQ(image.got.back()->experiment->checkpoint.front(), uint8_t(1));
    CHECK_EQ(image.got.back()->seed, uint64_t(9));
    CHECK_EQ(acquisitions, 1);
    REQUIRE_EQ(acquired_loras.size(), size_t(2));
    CHECK_EQ(acquired_loras[0].first, std::string("style"));
    CHECK_EQ(acquired_loras[0].second, 0.6);
    CHECK_EQ(acquired_loras[1].first, std::string("detail"));
    CHECK_EQ(acquired_loras[1].second, 0.25);

    // With omitted size and steps, a continuation uses the saved canvas and base step count.
    const std::string metadata = R"({"width":64,"height":128,"steps":10})";
    std::vector<uint8_t> saved(24, 0);
    const std::string magic = "RADEXP01";
    std::copy(magic.begin(), magic.end(), saved.begin());
    saved[8] = 1;
    saved[20] = uint8_t(metadata.size());
    saved.insert(saved.end(), metadata.begin(), metadata.end());
    command["checkpoint_b64"] = base64_encode(saved.data(), saved.size());
    command["settings"].erase("loras");
    image.inf.default_width = 256;
    image.inf.default_height = 256;
    image.inf.default_steps = 15;
    run(200);
    CHECK_EQ(image.got.back()->width, 64);
    CHECK_EQ(image.got.back()->height, 128);
    CHECK_EQ(image.got.back()->steps, 6);

    // A fixed schedule continues to own its step count.
    image.inf.fixed_schedule = true;
    image.inf.fixed_steps = 6;
    run(200);
    CHECK_EQ(image.got.back()->width, 64);
    CHECK_EQ(image.got.back()->height, 128);
    CHECK_EQ(image.got.back()->steps, 0);
}

/* A PNG of w x h with every pixel `rgba`. */
std::string png(int32_t w, int32_t h, uint8_t alpha_left, uint8_t alpha_right) {
    std::vector<uint8_t> px((size_t)w * h * 4, 200);
    for (int32_t y = 0; y < h; ++y)
        for (int32_t x = 0; x < w; ++x) px[((size_t)y * w + x) * 4 + 3] = x < w / 2 ? alpha_left : alpha_right;
    std::vector<uint8_t> file;
    std::string why;
    if (mm::encode_image(px.data(), w, h, 4, "png", 0, &file, &why) < 0) return std::string();
    return std::string(file.begin(), file.end());
}

std::string data_url(const std::string& bytes) {
    return "data:image/png;base64," + base64_encode(bytes.data(), bytes.size());
}

}  /* namespace */

/* ================================================================== refusals */

/* A request this deployment cannot serve is a 400 naming the field it is about, before anything
 * is queued: unknown fields, a missing or non-string prompt, n outside 1..lanes, url output (no
 * picture is stored), a transparent jpeg, previews without a stream, a step count on a model with
 * its own schedule, half a size (naming the half that is missing), a malformed or oversized size,
 * guidance without a negative prompt, and pictures sent to the endpoint that takes none. */
TEST(an_images_request_that_cannot_be_served_names_its_field) {
    Images s;
    s.img.inf.fixed_schedule = true;
    s.img.inf.fixed_steps = 8;
    struct Case { json body; const char* param; };
    const Case cases[] = {
        { { { "prompt", "x" }, { "wobble", 1 } }, "wobble" },
        { json::object(), "prompt" },
        { { { "prompt", 5 } }, "prompt" },
        { { { "prompt", "x" }, { "n", 0 } }, "n" },
        { { { "prompt", "x" }, { "n", 5 } }, "n" },
        { { { "prompt", "x" }, { "response_format", "url" } }, "response_format" },
        { { { "prompt", "x" }, { "output_format", "jpeg" }, { "background", "transparent" } }, "background" },
        { { { "prompt", "x" }, { "partial_images", 2 } }, "partial_images" },
        { { { "prompt", "x" }, { "num_inference_steps", 20 } }, "num_inference_steps" },
        { { { "prompt", "x" }, { "width", 256 } }, "height" },
        { { { "prompt", "x" }, { "height", 256 } }, "width" },
        { { { "prompt", "x" }, { "size", "12x" } }, "size" },
        { { { "prompt", "x" }, { "size", "512x512junk" } }, "size" },
        { { { "prompt", "x" }, { "size", "999999999999999999999x512" } }, "size" },
        { { { "prompt", "x" }, { "size", "2048x2048" } }, "size" },
        { { { "prompt", "x" }, { "true_cfg_scale", 4.0 } }, "true_cfg_scale" },
        { { { "prompt", "x" }, { "image", "data:image/png;base64,AAAA" } }, "image" },
    };
    for (const Case& c : cases) {
        const json e = s.gen(c.body, 400);
        CHECK_EQ(str_at(e["error"], "param"), std::string(c.param));
        if (str_at(e["error"], "param") != c.param) fprintf(stderr, "    %s\n", c.body.dump().c_str());
    }
    CHECK(s.gen({ { "prompt", "x" }, { "response_format", "url" } }, 400)["error"]["supported"] ==
          json::array({ "b64_json" }));
    CHECK(s.img.got.empty());
    /* An edit needs a picture; a model that reads none takes no edit at all. */
    CHECK_EQ(str_at(json::parse(s.post("/v1/images/edits", { { "prompt", "x" } }).body)["error"], "param"),
             std::string("image"));
    s.img.inf.max_refs = 0;
    CHECK_EQ(s.post("/v1/images/edits", { { "prompt", "x" } }).status, 501);
}

/* An image model generates no text, so the text endpoints point at the images endpoints, and its
 * model entry says what it does: image generation and editing, no grammar, no video. */
TEST(an_image_model_names_the_images_endpoints_and_its_capabilities) {
    Images s;
    HttpResponse r = s.f->post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}]})");
    CHECK_EQ(r.status, 501);
    CHECK(has(r.body, "/v1/images/generations"));
    CHECK_EQ(s.f->post("/v1/completions", R"({"prompt":"x"})").status, 501);
    const json caps = json::parse(s.f->get("/v1/models").body)["data"][0]["capabilities"];
    CHECK(caps.value("image_generation", false));
    CHECK(caps.value("image_edit", false));
    CHECK(!caps.value("grammar", true));
    CHECK(!caps.value("video", true));
}

/* ================================================================== the request handed over */

/* What reaches the generator: sides rounded down to the model's multiple, steps from `quality`
 * (half the default for low, three quarters for medium) unless named, the seed given or a fresh
 * one under 2^53 (returned for reuse, and JavaScript reads JSON numbers as doubles), and each
 * image's seed counting up from it. */
TEST(the_generator_gets_rounded_sizes_quality_steps_and_a_readable_seed) {
    if (!mm::decoder_available()) return;
    Images s;
    const json a = s.gen({ { "prompt", "x" }, { "size", "300x200" }, { "quality", "low" },
                           { "seed", 5 }, { "n", 2 } });
    CHECK_EQ(s.last().width, 288);
    CHECK_EQ(s.last().height, 192);
    CHECK_EQ(s.last().steps, 10);
    CHECK_EQ(s.last().seed, (uint64_t)5);
    CHECK_EQ(a.value("size", ""), std::string("288x192"));
    REQUIRE(a["data"].size() == 2);
    CHECK_EQ(a["data"][1]["seed"].get<uint64_t>(), (uint64_t)6);
    std::vector<uint8_t> file;
    REQUIRE(base64_decode(a["data"][0]["b64_json"].get<std::string>(), &file));
    CHECK(file.size() > 8 && file[1] == 'P' && file[2] == 'N' && file[3] == 'G');

    s.gen({ { "prompt", "x" }, { "quality", "medium" } });
    CHECK_EQ(s.last().steps, 15);
    CHECK_EQ(s.last().width, 256);
    CHECK_EQ(s.last().height, 128);
    s.gen({ { "prompt", "x" }, { "quality", "low" }, { "num_inference_steps", 7 } });
    CHECK_EQ(s.last().steps, 7);
    for (const json& seed : { json(nullptr), json(-1) }) {
        json body = { { "prompt", "x" } };
        if (!seed.is_null()) body["seed"] = seed;
        const json r = s.gen(body);
        CHECK(s.last().seed < ((uint64_t)1 << 53));
        CHECK(r["data"][0]["seed"].get<uint64_t>() < ((uint64_t)1 << 53));
    }
}

TEST(llama_swap_steps_alias_preserves_sampling_and_rejects_conflicts) {
    if (!mm::decoder_available()) return;
    Images s;
    s.gen({{"prompt", "x"}, {"steps", 7}, {"quality", "low"}});
    CHECK_EQ(s.last().steps, 7);
    s.gen({{"prompt", "x"}, {"steps", 8}, {"num_inference_steps", 8}});
    CHECK_EQ(s.last().steps, 8);
    s.gen({{"prompt", "x"}, {"steps", 9}, {"num_inference_steps", nullptr}});
    CHECK_EQ(s.last().steps, 9);
    const size_t submitted = s.img.got.size();
    for (const json& value : {json(0), json(101), json(-1), json(true), json(1.5), json("7")}) {
        auto e = s.gen({{"prompt", "x"}, {"steps", value}}, 400);
        CHECK_EQ(str_at(e["error"], "param"), std::string("steps"));
    }
    auto e = s.gen({{"prompt", "x"}, {"steps", 7}, {"num_inference_steps", 8}}, 400);
    CHECK_EQ(str_at(e["error"], "param"), std::string("steps"));
    s.img.inf.fixed_schedule = true;
    s.img.inf.fixed_steps = 8;
    e = s.gen({{"prompt", "x"}, {"steps", 7}}, 400);
    CHECK_EQ(str_at(e["error"], "param"), std::string("steps"));
    CHECK_EQ(s.img.got.size(), submitted);
    s.gen({{"prompt", "x"}, {"steps", 8}});
    CHECK_EQ(s.last().steps, 0); // The driver uses the model's fixed schedule.
}

TEST(llama_swap_multipart_steps_reaches_native_image_driver) {
    if (!mm::decoder_available()) return;
    Images s;
    const std::string pic = png(40, 20, 255, 255);
    REQUIRE(!pic.empty());
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/images/edits";
    q.form = {FormPart{"prompt", "", "", "a cat"},
              FormPart{"steps", "", "", "7"},
              FormPart{"image", "a.png", "image/png", pic}};
    auto reply = s.f->srv->router().dispatch(q);
    CHECK_EQ(reply.status, 200);
    REQUIRE(!s.img.got.empty());
    CHECK_EQ(s.last().steps, 7);
    const size_t submitted = s.img.got.size();
    q.form.push_back(FormPart{"steps", "", "", "8"});
    auto duplicate = s.f->srv->router().dispatch(q);
    CHECK_EQ(duplicate.status, 400);
    CHECK_EQ(str_at(json::parse(duplicate.body)["error"], "param"), std::string("steps"));
    CHECK_EQ(s.img.got.size(), submitted);
}

TEST(native_image_multipart_rejects_duplicate_masks_and_scalar_fields_before_submit) {
    Images s;
    for (const char* field : {"mask", "prompt", "seed", "model"}) {
        HttpRequest q;
        q.method = "POST";
        q.path = "/v1/images/edits";
        q.form = {FormPart{field, "", "", "first"},
                  FormPart{field, "", "", "second"}};
        const auto reply = s.f->srv->router().dispatch(q);
        CHECK_EQ(reply.status, 400);
        CHECK_EQ(str_at(json::parse(reply.body)["error"], "param"), std::string(field));
        CHECK(s.img.got.empty());
    }
}

TEST(external_qwen_http_preserves_raw_ordered_references_and_canvas_contract) {
    if (!mm::decoder_available()) return;
    Images s;
    s.img.inf.external_auxiliary = true;
    s.img.inf.max_tokens = 9216;
    const std::string first = png(80, 40, 0, 255);
    const std::string second = png(40, 80, 255, 255);
    REQUIRE(!first.empty() && !second.empty());
    json body = {{"prompt", "edit"}, {"images", json::array({data_url(first), data_url(second)})}};
    auto reply = s.post("/v1/images/edits", body);
    REQUIRE(reply.status == 200);
    REQUIRE(s.last().auxiliary);
    const auto& a = *s.last().auxiliary;
    CHECK(!a.size_explicit);
    CHECK_EQ(s.last().width, 736);
    CHECK_EQ(s.last().height, 352);
    REQUIRE(a.references.size() == 2);
    CHECK_EQ(a.references[0].w, 80);
    CHECK_EQ(a.references[0].h, 40);
    CHECK_EQ(a.references[1].w, 40);
    CHECK_EQ(a.references[1].h, 80);
    // Two pictures give an opaque result, so the transparent one is flattened on white: what
    // lies under its transparent pixels (200 here) is not the picture's background.
    CHECK_EQ(a.references[0].rgb[0], (uint8_t)255);
    CHECK(s.img.frames.empty());
    body["size"] = "512x256";
    REQUIRE(s.post("/v1/images/edits", body).status == 200);
    CHECK(s.last().auxiliary->size_explicit);
    CHECK_EQ(s.last().width, 512);
    CHECK_EQ(s.last().height, 256);
    const size_t submitted = s.img.got.size();
    for (const char* size : {"511x256", "32x256", "1568x64", "1536x1568"}) {
        body["size"] = size;
        auto bad = s.post("/v1/images/edits", body);
        CHECK_EQ(bad.status, 400);
        CHECK_EQ(str_at(json::parse(bad.body)["error"], "param"), std::string("size"));
    }
    body["size"] = "512x256";
    body["mask"] = data_url(first);
    auto masked = s.post("/v1/images/edits", body);
    CHECK_EQ(masked.status, 400);
    CHECK_EQ(str_at(json::parse(masked.body)["error"], "param"), std::string("mask"));
    CHECK_EQ(s.img.got.size(), submitted);
}

TEST(external_krea_http_is_text_only_and_uses_normal_canvas_rounding) {
    if (!mm::decoder_available()) return;
    Images s;
    s.img.inf.external_auxiliary = true;
    s.img.inf.external_krea = true;
    s.gen({{"prompt", "paint"}, {"size", "300x200"}});
    REQUIRE(s.last().auxiliary);
    CHECK_EQ(s.last().width, 288);
    CHECK_EQ(s.last().height, 192);
    CHECK(s.last().auxiliary->size_explicit);
    CHECK(s.last().auxiliary->references.empty());
    const size_t submitted = s.img.got.size();
    const auto reply = s.post("/v1/images/edits", {{"prompt", "edit"}, {"image", data_url(png(64, 64, 255, 255))}});
    CHECK_EQ(reply.status, 501);
    CHECK_EQ(s.img.got.size(), submitted);
}

/* Stage 6b: one process, several pipelines. `mode` names one (its info decides the request:
 * defaults, pictures, multiple) and reaches the generator as gen::Request::mode; without it an
 * edit takes the first mode that reads pictures and a generation the first. An unknown mode is
 * refused by field, as is any mode a single-pipeline model does not name. */
TEST(the_mode_field_picks_the_pipeline_and_an_edit_defaults_to_one_with_pictures) {
    if (!mm::decoder_available()) return;
    Images s;
    ImageGenInfo gen = s.img.inf, edit = s.img.inf;
    gen.mode = "generate";
    gen.mode_index = 0;
    gen.max_refs = 0;
    edit.mode = "edit2";
    edit.mode_index = 1;
    edit.default_width = 512;
    s.img.inf = gen;
    s.img.mode_infos = { gen, edit };
    s.gen({{"prompt", "paint"}});
    CHECK_EQ(s.last().mode, 0);
    CHECK_EQ(s.last().width, 256);
    s.gen({{"prompt", "paint"}, {"mode", "edit2"}});
    CHECK_EQ(s.last().mode, 1);
    CHECK_EQ(s.last().width, 512);
    const auto e = s.post("/v1/images/edits", {{"prompt", "edit"}, {"image", data_url(png(64, 64, 255, 255))}});
    CHECK_EQ(e.status, 200);
    CHECK_EQ(s.last().mode, 1);
    const auto g = s.post("/v1/images/edits", {{"prompt", "edit"}, {"mode", "generate"},
                                               {"image", data_url(png(64, 64, 255, 255))}});
    CHECK_EQ(g.status, 501);   /* the generation mode reads no pictures */
    json bad = s.gen({{"prompt", "paint"}, {"mode", "nope"}}, 400);
    CHECK_EQ(str_at(bad["error"], "param"), std::string("mode"));
    s.img.mode_infos.clear();
    json one = s.gen({{"prompt", "paint"}, {"mode", "edit2"}}, 400);
    CHECK_EQ(str_at(one["error"], "param"), std::string("mode"));
    s.gen({{"prompt", "paint"}, {"mode", "generate"}});   /* its own mode is accepted */
    CHECK_EQ(s.last().mode, 0);
}

TEST(identity_edit_requires_and_composes_its_adapter) {
    if (!mm::decoder_available()) return;
    FakeImageGen img;
    img.inf.external_auxiliary = img.inf.external_krea = true;
    img.inf.name = "krea2-edit";
    img.inf.max_refs = 1;
    img.inf.default_cfg = 1;
    img.inf.identity_required_lora = {"identity", 1.0};
    img.inf.identity_default_loras = {{"style", 0.8}, {"identity", 1.0}};
    std::vector<std::pair<std::string, double>> acquired;
    Fixture f(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        d.images = &img; o.image_model = true;
        o.gen_lora_acquire = [&](const auto& uses, int32_t* slot, std::shared_ptr<void>*,
                                  std::string*, std::string*) {
            acquired = uses; *slot = 0; return RAD_OK;
        };
    }});
    json body = {{"prompt", "edit"}, {"image", data_url(png(64, 64, 255, 255))},
                 {"width", 64}, {"height", 64}};
    CHECK_EQ(f.post("/v1/images/edits", body.dump()).status, 200);
    CHECK(acquired == img.inf.identity_default_loras);
    body["loras"] = json::array({{{"name", "identity"}, {"weight", 0.5}}});
    CHECK_EQ(f.post("/v1/images/edits", body.dump()).status, 400);
    body["loras"] = json::array();
    CHECK_EQ(f.post("/v1/images/edits", body.dump()).status, 200);
    CHECK((acquired == std::vector<std::pair<std::string, double>>({{"identity", 1.0}})));
    body.erase("loras");
    img.inf.lora_profiles={{"default",{{"style",.8},{"identity",1.0}}},{"base",{}}};
    img.inf.default_lora_profile="default";
    body["lora_profile"]="base";
    CHECK_EQ(f.post("/v1/images/edits",body.dump()).status,200);
    CHECK((acquired == std::vector<std::pair<std::string,double>>({{"identity",1.0}})));
    body["lora_profile"]="default";
    CHECK_EQ(f.post("/v1/images/edits",body.dump()).status,200);
    CHECK(acquired == img.inf.lora_profiles.at("default"));
    body["loras"]=json::array();
    CHECK_EQ(f.post("/v1/images/edits",body.dump()).status,400);
    body.erase("loras");body["lora_profile"]="unknown";
    CHECK_EQ(f.post("/v1/images/edits",body.dump()).status,400);
    body.erase("lora_profile");
    img.inf.identity_required_lora = {};
    const auto unavailable = f.post("/v1/images/edits", body.dump());
    CHECK_EQ(unavailable.status, 503);
    CHECK_EQ(str_at(json::parse(unavailable.body)["error"], "type"), std::string("server_error"));
}

/* Usage counts the pictures' token runs as image tokens, once in each branch that carries them:
 * twice with guidance (the negative prompt is a second conditioning). An edit's pictures are
 * resized to the model's reference area at their own aspect before the encoder sees them. */
TEST(usage_counts_each_pictures_tokens_in_every_branch) {
    if (!mm::decoder_available()) return;
    Images s;
    const std::string pic = png(40, 20, 255, 255);
    REQUIRE(!pic.empty());
    const json plain = json::parse(s.post("/v1/images/edits",
        { { "prompt", "x" }, { "image", data_url(pic) } }).body);
    const json& u = plain["usage"];
    CHECK_EQ(u["input_tokens_details"].value("image_tokens", (int64_t)-1), (int64_t)3);
    CHECK_EQ(u["input_tokens_details"].value("text_tokens", (int64_t)-1),
             u.value("input_tokens", (int64_t)0) - 3);
    REQUIRE(!s.img.frames.empty());
    CHECK(s.img.frames.back() == std::make_pair(96, 32));
    CHECK_EQ(plain.value("size", ""), std::string("256x128"));
    const json guided = json::parse(s.post("/v1/images/edits",
        { { "prompt", "x" }, { "image", data_url(pic) }, { "negative_prompt", "" },
          { "true_cfg_scale", 4.0 } }).body);
    CHECK_EQ(guided["usage"]["input_tokens_details"].value("image_tokens", (int64_t)-1), (int64_t)6);
    CHECK(s.last().has_neg);
}

/* A model that reads its prompt through a second tokenizer gets the user's prompt as that tokenizer
 * encodes it, in each branch, and a prompt longer than it reads is refused under `prompt`. A
 * prompt shorter than the model's minimum after the fixed prefix is padded with its padding token
 * (an empty prompt is one, and is not turned into " " first). */
TEST(a_second_tokenizer_and_a_minimum_prompt_reach_the_generator) {
    Images s;
    s.img.inf.aux_tokens = true;
    s.img.inf.aux_max_tokens = 4;
    s.img.inf.min_tokens = 2;
    s.img.inf.pad_token = 9;
    s.gen({ { "prompt", "ab" }, { "negative_prompt", "c" }, { "true_cfg_scale", 4.0 } });
    REQUIRE(!s.img.got.empty());
    CHECK(s.last().pos.aux == std::vector<int32_t>({ 100 + 'a', 100 + 'b', 1 }));
    CHECK(s.last().neg.aux == std::vector<int32_t>({ 100 + 'c', 1 }));
    /* "c" is one token after the prefix, padded to two. */
    const gen::Branch& n = s.last().neg;
    REQUIRE((int64_t)n.tokens.size() - n.n_drop == 2);
    CHECK_EQ(n.tokens[(size_t)n.n_drop], (int32_t)'c');
    CHECK_EQ(n.tokens.back(), (int32_t)9);
    s.gen({ { "prompt", "" } });
    const gen::Branch& p = s.last().pos;
    REQUIRE((int64_t)p.tokens.size() - p.n_drop == 2);
    CHECK_EQ(p.tokens[(size_t)p.n_drop], (int32_t)9);
    CHECK(p.aux == std::vector<int32_t>({ 1 }));
    /* An empty negative prompt stays empty for such a model: all padding. */
    s.gen({ { "prompt", "x" }, { "negative_prompt", "" }, { "true_cfg_scale", 4.0 } });
    const gen::Branch& e = s.last().neg;
    REQUIRE((int64_t)e.tokens.size() - e.n_drop == 2);
    CHECK_EQ(e.tokens[(size_t)e.n_drop], (int32_t)9);
    CHECK(e.aux == std::vector<int32_t>({ 1 }));
    const json longp = s.gen({ { "prompt", "abcd" } }, 400);
    CHECK_EQ(str_at(longp["error"], "param"), std::string("prompt"));
}

/* A discrete-time model takes `sampler` and `scheduler` by ComfyUI's names, defaulting to its
 * own, and refuses one it does not serve; a flow-matching model refuses both. A prompt read in
 * windows reaches the generator cut into runs between their markers, each padded to the window,
 * after the template's fixed prefix, and a prompt that fills its last window exactly takes no
 * empty one after it. */
TEST(a_discrete_model_takes_its_sampler_and_reads_the_prompt_in_windows) {
    Images s;
    const json flow = s.gen({ { "prompt", "x" }, { "sampler", "euler" } }, 400);
    CHECK_EQ(str_at(flow["error"], "param"), std::string("sampler"));
    s.img.inf.samplers = (1u << RAD_GEN_SAMPLER_EULER) | (1u << RAD_GEN_SAMPLER_DPMPP_2M);
    s.img.inf.default_sampler = RAD_GEN_SAMPLER_EULER;
    s.img.inf.default_scheduler = RAD_GEN_SCHED_NORMAL;
    s.img.inf.chunk_tokens = 4;
    s.img.inf.chunk_bos = 2;
    s.img.inf.chunk_eos = 3;
    s.img.inf.chunk_pad = 9;
    s.gen({ { "prompt", "abcdefghij" } });
    REQUIRE(!s.img.got.empty());
    CHECK_EQ(s.last().sampler, (int32_t)RAD_GEN_SAMPLER_EULER);
    CHECK_EQ(s.last().scheduler, (int32_t)RAD_GEN_SCHED_NORMAL);
    const std::vector<int32_t> want = { '<', 's', '>', 2, 'a', 'b', 'c', 'd', 3,
                                        2, 'e', 'f', 'g', 'h', 3, 2, 'i', 'j', 3, 9, 9 };
    CHECK(s.last().pos.tokens == want);
    CHECK_EQ(s.last().pos.n_drop, (int32_t)3);
    s.gen({ { "prompt", "x" }, { "sampler", "dpmpp_2m" }, { "scheduler", "karras" } });
    CHECK_EQ(s.last().sampler, (int32_t)RAD_GEN_SAMPLER_DPMPP_2M);
    CHECK_EQ(s.last().scheduler, (int32_t)RAD_GEN_SCHED_KARRAS);
    /* A prompt that fills a window takes no second one. */
    s.gen({ { "prompt", "abcd" } });
    const std::vector<int32_t> one = { '<', 's', '>', 2, 'a', 'b', 'c', 'd', 3 };
    CHECK(s.last().pos.tokens == one);
    const json bad = s.gen({ { "prompt", "x" }, { "sampler", "euler_ancestral" } }, 400);
    CHECK_EQ(str_at(bad["error"], "param"), std::string("sampler"));
    CHECK(bad["error"]["supported"] == json::array({ "euler", "dpmpp_2m" }));
    const json badk = s.gen({ { "prompt", "x" }, { "scheduler", "ddim_uniform" } }, 400);
    CHECK_EQ(str_at(badk["error"], "param"), std::string("scheduler"));
}

TEST(krea_dual_sampler_is_explicit_and_validates_the_handoff) {
    Images s;
    s.gen({{"prompt", "x"}, {"sampler", "euler_dpmpp_2m"}}, 400);
    s.img.inf.external_krea = true;
    s.img.inf.default_steps = 8;
    s.gen({{"prompt", "x"}, {"sampler", "euler_dpmpp_2m"}});
    CHECK_EQ(s.last().sampler_switch_step, 4);
    CHECK_EQ(s.last().sampler, (int32_t)RAD_GEN_SAMPLER_EULER);
    s.gen({{"prompt", "x"}, {"steps", 12}, {"sampler", "euler_dpmpp_2m"}, {"sampler_switch_step", 7}});
    CHECK_EQ(s.last().sampler_switch_step, 7);
    for (const json& bad : {json(0), json(6), json(8), json(2.5), json("4")})
        s.gen({{"prompt", "x"}, {"steps", 8}, {"sampler", "euler_dpmpp_2m"}, {"sampler_switch_step", bad}}, 400);
    s.gen({{"prompt", "x"}, {"sampler_switch_step", 4}}, 400);
    s.gen({{"prompt", "x"}, {"sampler", "euler_dpmpp_2m"}, {"scheduler", "simple"}}, 400);
    s.gen({{"prompt", "x"}});
    CHECK_EQ(s.last().sampler_switch_step, 0);
}

/* `rebalance` is a boolean, JSON or form ("true", "1", "false", "0"). `true` reaches the generator
 * as RAD_GEN_COND_REBALANCE only on a model that declares it, and is a 400 naming the field on
 * one that does not; `false` is accepted by every model. */
TEST(rebalance_reaches_a_model_that_declares_it_and_is_refused_by_one_that_does_not) {
    Images s;
    const json no = s.gen({ { "prompt", "x" }, { "rebalance", true } }, 400);
    CHECK_EQ(str_at(no["error"], "param"), std::string("rebalance"));
    CHECK(s.img.got.empty());
    s.gen({ { "prompt", "x" }, { "rebalance", false } });
    REQUIRE(!s.img.got.empty());
    CHECK_EQ(s.last().cond_opts, (int32_t)0);
    s.img.inf.cond_opts = RAD_GEN_COND_REBALANCE;
    for (const json& bad : { json("yes"), json(1), json::array() }) {
        const json e = s.gen({ { "prompt", "x" }, { "rebalance", bad } }, 400);
        CHECK_EQ(str_at(e["error"], "param"), std::string("rebalance"));
    }
    s.gen({ { "prompt", "x" }, { "rebalance", true } });
    CHECK_EQ(s.last().cond_opts, (int32_t)RAD_GEN_COND_REBALANCE);
    s.gen({ { "prompt", "x" } });
    CHECK_EQ(s.last().cond_opts, (int32_t)0);
    s.gen({ { "prompt", "x" }, { "rebalance", nullptr } });
    CHECK_EQ(s.last().cond_opts, (int32_t)0);
    /* The form's text values. */
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/images/generations";
    q.form = { FormPart{ "prompt", "", "", "a cat" }, FormPart{ "rebalance", "", "", "1" } };
    CHECK_EQ(s.f->srv->router().dispatch(q).status, 200);
    CHECK_EQ(s.last().cond_opts, (int32_t)RAD_GEN_COND_REBALANCE);
    q.form[1].data = "false";
    CHECK_EQ(s.f->srv->router().dispatch(q).status, 200);
    CHECK_EQ(s.last().cond_opts, (int32_t)0);
    q.form[1].data = "on";
    CHECK_EQ(s.f->srv->router().dispatch(q).status, 400);
}

/* `rebalance` also names a preset: "legacy" is `true`, "balanced", "detail" and "subtle" set
 * RAD_GEN_COND_REBALANCE with the preset's row in RAD_GEN_COND_REBALANCE_PRESET, in JSON and in a
 * form. A model whose rebalance declares no presets takes `true` and "legacy" and refuses the
 * others with a 400 naming the field; an unknown name is a 400 everywhere. */
TEST(rebalance_presets_reach_a_model_that_declares_them) {
    Images s;
    const int32_t R = RAD_GEN_COND_REBALANCE, sh = RAD_GEN_COND_REBALANCE_PRESET_SHIFT;
    s.img.inf.cond_opts = RAD_GEN_COND_REBALANCE;
    s.gen({ { "prompt", "x" }, { "rebalance", "legacy" } });
    CHECK_EQ(s.last().cond_opts, R);
    for (const char* p : { "balanced", "detail", "subtle" }) {
        const json e = s.gen({ { "prompt", "x" }, { "rebalance", p } }, 400);
        CHECK_EQ(str_at(e["error"], "param"), std::string("rebalance"));
    }
    s.img.inf.cond_opts = RAD_GEN_COND_REBALANCE | RAD_GEN_COND_REBALANCE_PRESET;
    const struct { const char* name; int32_t opts; } kWant[] = {
        { "legacy", R }, { "balanced", R | 1 << sh }, { "detail", R | 2 << sh }, { "subtle", R | 3 << sh },
    };
    for (const auto& w : kWant) {
        s.gen({ { "prompt", "x" }, { "rebalance", w.name } });
        CHECK_EQ(s.last().cond_opts, w.opts);
    }
    s.gen({ { "prompt", "x" }, { "rebalance", true } });
    CHECK_EQ(s.last().cond_opts, R);
    for (const json& bad : { json("Balanced"), json("strong"), json("") }) {
        const json e = s.gen({ { "prompt", "x" }, { "rebalance", bad } }, 400);
        CHECK_EQ(str_at(e["error"], "param"), std::string("rebalance"));
    }
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/images/generations";
    q.form = { FormPart{ "prompt", "", "", "a cat" }, FormPart{ "rebalance", "", "", "detail" } };
    CHECK_EQ(s.f->srv->router().dispatch(q).status, 200);
    CHECK_EQ(s.last().cond_opts, R | 2 << sh);
    q.form[1].data = "nope";
    CHECK_EQ(s.f->srv->router().dispatch(q).status, 400);
}

/* `background: auto` keeps an edited picture's transparency and is opaque otherwise; a mask must
 * be the first picture's size. */
/* A model whose card states guidance as cond + s (cond - uncond) and guides by default (Krea 2):
 * a request naming nothing is guided at the card's scale with the model's own empty negative
 * prompt, handed on as s + 1; `guidance_scale` is the same field as `true_cfg_scale`, 0 turns it
 * off, and naming both is refused. An RGB model refuses a transparent background. */
TEST(guidance_follows_the_model_cards_terms_and_its_default_negative) {
    Images s;
    s.img.inf.cfg_original = true;
    s.img.inf.default_cfg = 4.5;
    s.img.inf.has_default_negative = true;
    s.img.inf.default_negative = "";
    s.img.inf.pixel_channels = 3;
    s.gen({ { "prompt", "a fox" } });
    REQUIRE(!s.img.got.empty());
    CHECK(s.last().has_neg);
    CHECK_EQ(s.last().cfg, 5.5f);
    s.gen({ { "prompt", "a fox" }, { "guidance_scale", 2.0 } });
    CHECK(s.last().has_neg);
    CHECK_EQ(s.last().cfg, 3.0f);
    s.gen({ { "prompt", "a fox" }, { "guidance_scale", 0.0 } });
    CHECK(!s.last().has_neg);
    const json both = s.gen({ { "prompt", "x" }, { "guidance_scale", 2.0 }, { "true_cfg_scale", 2.0 } },
                            400);
    CHECK_EQ(str_at(both["error"], "param"), std::string("guidance_scale"));
    const json alpha = s.gen({ { "prompt", "x" }, { "background", "transparent" } }, 400);
    CHECK_EQ(str_at(alpha["error"], "param"), std::string("background"));
}

TEST(an_auto_background_follows_the_pictures_alpha) {
    if (!mm::decoder_available()) return;
    Images s;
    const std::string opaque = png(40, 20, 255, 255), half = png(40, 20, 0, 255);
    REQUIRE(!opaque.empty() && !half.empty());
    auto edit = [&](const std::string& pic) {
        return json::parse(s.post("/v1/images/edits", { { "prompt", "x" }, { "image", data_url(pic) } }).body);
    };
    CHECK_EQ(edit(opaque).value("background", ""), std::string("opaque"));
    CHECK_EQ(edit(half).value("background", ""), std::string("transparent"));
    CHECK_EQ(s.gen({ { "prompt", "x" } }).value("background", ""), std::string("opaque"));
    const json m = json::parse(s.post("/v1/images/edits",
        { { "prompt", "x" }, { "image", data_url(opaque) }, { "mask", data_url(png(10, 10, 0, 0)) } }).body);
    CHECK_EQ(str_at(m["error"], "param"), std::string("mask"));
}

/* ================================================================== failures */

/* The generator's refusal at submit is the client's 400 when it says the request can never run
 * (RAD_E_INVAL) and a 503 otherwise; a request that failed while running is a 500 carrying the
 * generator's reason, or a 400 for its admission refusal. A stream ends in an error event of the
 * same type. A prompt the model's template does not open with its fixed turn is the server's
 * failure, a 500 typed as one. */
TEST(a_generators_failure_is_a_400_or_a_500_streamed_or_not) {
    if (!mm::decoder_available()) return;
    Images s;
    s.img.submit_status = RAD_E_INVAL;
    s.img.submit_why = "too long for the cache";
    CHECK(has(s.gen({ { "prompt", "x" } }, 400)["error"].value("message", ""), "too long"));
    s.img.submit_status = RAD_E_IO;
    s.gen({ { "prompt", "x" } }, 503);
    s.img.submit_status = RAD_OK;
    CHECK_EQ(s.f->srv->in_flight(), (int64_t)0);

    for (int st : { RAD_E_INVAL, RAD_E_IO }) {
        s.img.finish_status = st;
        s.img.finish_why = "the decoder ran out of memory";
        const json e = s.gen({ { "prompt", "x" } }, st == RAD_E_INVAL ? 400 : 500)["error"];
        CHECK_EQ(e.value("message", ""), s.img.finish_why);
        CHECK_EQ(e.value("type", ""), std::string(st == RAD_E_INVAL ? "invalid_request_error"
                                                                    : "server_error"));
        HttpResponse r = s.post("/v1/images/generations", { { "prompt", "x" }, { "stream", true } });
        CHECK_EQ(r.status, 200);
        const std::vector<json> ev = sse_events(drain(r));
        REQUIRE(!ev.empty());
        CHECK_EQ(ev.back().value("type", ""), std::string("error"));
        CHECK_EQ(ev.back()["error"].value("type", ""), e.value("type", ""));
    }
    s.img.finish_status = RAD_OK;
    CHECK_EQ(s.f->srv->in_flight(), (int64_t)0);

    s.img.inf.drop_prefix = "<not the template's turn>";
    const json e = s.gen({ { "prompt", "x" } }, 500)["error"];
    CHECK_EQ(e.value("type", ""), std::string("internal_server_error"));
}

/* ================================================================== the wire forms */

/* An upload as multipart form-data: fields arrive as text (n as "2") and pictures as `image[]`
 * parts. */
TEST(a_multipart_edit_reads_text_fields_and_picture_parts) {
    if (!mm::decoder_available()) return;
    Images s;
    const std::string pic = png(40, 20, 255, 255);
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/images/edits";
    q.form = { FormPart{ "prompt", "", "", "a cat" }, FormPart{ "n", "", "", "2" },
               FormPart{ "image[]", "a.png", "image/png", pic },
               FormPart{ "image[]", "b.png", "image/png", pic } };
    HttpResponse r = s.f->srv->router().dispatch(q);
    CHECK_EQ(r.status, 200);
    CHECK_EQ(json::parse(r.body)["data"].size(), (size_t)2);
    CHECK_EQ(s.last().n, 2);
    CHECK_EQ(s.last().refs.size(), (size_t)2);
    q.form[1].data = "two";
    CHECK_EQ(s.f->srv->router().dispatch(q).status, 400);
}

TEST(edit_reference_aliases_preserve_every_image_and_enforce_model_capacity) {
    if (!mm::decoder_available()) return;
    for (const char* key : {"image", "image[]", "images", "images[]"}) {
        Images s;
        const std::string pic = png(40,20,255,255);
        HttpRequest q; q.method="POST"; q.path="/v1/images/edits";
        q.form = {FormPart{"prompt","","","combine"}, FormPart{key,"a.png","image/png",pic},
                  FormPart{key,"b.png","image/png",pic}};
        CHECK_EQ(s.f->srv->router().dispatch(q).status,200);
        CHECK_EQ(s.last().refs.size(),(size_t)2);
        s.img.inf.max_refs=1;
        CHECK_EQ(s.f->srv->router().dispatch(q).status,400);
    }
}

/* A stream sends each preview as a partial_image event numbered from 0, then the image as
 * `completed` with its usage, per image. */
TEST(a_streamed_generation_sends_previews_then_the_image) {
    if (!mm::decoder_available()) return;
    Images s;
    HttpResponse r = s.post("/v1/images/generations",
                            { { "prompt", "x" }, { "stream", true }, { "partial_images", 2 } });
    CHECK_EQ(r.status, 200);
    const std::vector<json> ev = sse_events(drain(r));
    REQUIRE(ev.size() == 3);
    CHECK_EQ(ev[0].value("type", ""), std::string("image_generation.partial_image"));
    CHECK_EQ(ev[0].value("partial_image_index", -1), 0);
    CHECK_EQ(ev[1].value("partial_image_index", -1), 1);
    CHECK_EQ(ev[2].value("type", ""), std::string("image_generation.completed"));
    CHECK(ev[2].contains("usage"));
    CHECK(!ev[2].contains("partial_image_index"));
    CHECK_EQ(s.f->srv->in_flight(), (int64_t)0);
}

TEST(disconnected_image_stream_holds_admission_until_the_driver_retires) {
    FakeImageGen img;
    img.defer_retirement = true;
    Fixture f(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        d.images = &img;
        o.image_model = true;
        o.queue_depth = 1;
        o.admission_policy = rad::AdmissionPolicy::Reject;
    }});
    const char* route = "/v1/images/generations";
    const char* request = R"({"prompt":"test","stream":true})";
    HttpResponse response = f.post(route, request);
    REQUIRE_EQ(response.status, 200);
    REQUIRE(bool(response.on_close));
    REQUIRE_EQ(img.got.size(), size_t(1));
    CHECK_EQ(f.srv->in_flight(), 1);
    response.on_close(false);
    CHECK(img.got.back()->ticket->cancel.load());
    img.got.back()->ticket->finish(RAD_E_CANCELLED);
    CHECK_EQ(f.post(route, request).status, 429);
    CHECK_EQ(f.srv->in_flight(), 1);

    img.got.clear();
    CHECK_EQ(f.srv->in_flight(), 0);
    response = f.post(route, request);
    REQUIRE_EQ(response.status, 200);
    img.got.back()->ticket->finish(RAD_OK);
    std::string chunk;
    CHECK(!response.next(chunk));
    response.on_close(true);
    CHECK(!img.got.back()->ticket->cancel.load());
    CHECK_EQ(f.srv->in_flight(), 1);
    f.srv.reset();
    img.got.clear();
}

TEST(disconnected_blocking_image_holds_admission_until_the_driver_retires) {
    Images s;
    bool closed = false;
    s.img.defer_retirement = true;
    s.img.on_submit = [&] { closed = true; };
    HttpRequest request;
    request.method = "POST";
    request.path = "/v1/images/generations";
    request.body = R"({"prompt":"test"})";
    request.closed = [&] { return closed; };
    CHECK_EQ(s.f->srv->router().dispatch(std::move(request)).status, 499);
    REQUIRE_EQ(s.img.got.size(), size_t(1));
    CHECK(s.img.got.back()->ticket->cancel.load());
    CHECK_EQ(s.f->srv->in_flight(), 1);
    s.img.got.clear();
    CHECK_EQ(s.f->srv->in_flight(), 0);
}

TEST(refused_or_throwing_image_submission_releases_admission) {
    Images s;
    s.img.submit_status = RAD_E_FULL;
    CHECK_EQ(s.post("/v1/images/generations", {{"prompt", "test"}}).status, 503);
    CHECK_EQ(s.f->srv->in_flight(), 0);
    s.img.on_submit = [] { throw std::runtime_error("synthetic submit failure"); };
    bool threw = false;
    try {
        s.post("/v1/images/generations", {{"prompt", "test"}});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    CHECK_EQ(s.f->srv->in_flight(), 0);
}

RAD_TEST_MAIN()
