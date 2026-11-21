/* images.cpp -- OpenAI's images API over an image generator (core/gen): /v1/images/generations
 * and /v1/images/edits.
 *
 * Request: the prompt goes into the model's own template (ImageGenInfo), including the fixed
 * system turn the generator drops; a transparent background is requested in the model's trained
 * wording. Each edit picture is resized to the model's reference area at its own aspect (PIL's
 * premultiplied Lanczos, as diffusers does) and read twice: as RGBA by the generator's encoder,
 * and composited on white by the conditioning network's. With a mask, the first picture is
 * repainted where the mask is transparent; the rest is restored exactly after decoding.
 *
 * Extensions, under vLLM-Omni's names: `seed`, `negative_prompt` with `true_cfg_scale`
 * (guidance, in the model card's terms; `guidance_scale` is the same field under diffusers' name),
 * `num_inference_steps`, and `width` / `height` instead of `size`. A fixed-schedule (distilled)
 * model accepts only its own step count. A model whose card guides by default does so with its
 * own negative prompt unless the request names one or turns guidance off.
 *
 * Refused: `response_format: url`, since no image is stored to serve later; only b64_json.
 *
 * Streaming follows OpenAI: `image_generation.partial_image` (`image_edit.partial_image`) events
 * for the `partial_images` previews (each step's decoded estimate of the final latent), and one
 * `.completed` event per image.
 */
#include "gen/lora_profiles.h"
#include "server.h"
#include "loras.h"
#include "oai.h"

#include "gen/gen.h"
#include "manager_protocol.h"
#include "gen/experiment.h"
#include "gen/esrgan_adapter.h"
#include "../../arch/esrgan/esrgan.h"
#include "gen/kroma_enhance.h"
#include "gen/qwen_pipeline.h"
#include "mm/imaging.h"
#include "mm/media.h"
#include "mm/processor.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <limits>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstring>
#include <ctime>
#include <random>

namespace rad {
namespace server {

namespace {

/* The largest picture a request may upload, before any resize. */
constexpr int64_t kMaxSourcePixels = (int64_t)1 << 26;

/* Below this alpha a pixel counts as transparent, both in a mask and when deciding whether a
 * picture has transparency. A threshold, not 255, because a decoder's alpha on an opaque picture is
 * not exactly 255, so this model's own output stays opaque when edited. */
constexpr uint8_t kTransparentBelow = 128;

struct ImgReq {
    bool        edit = false;
    std::string prompt, negative;
    bool        has_neg = false;
    double      cfg = 1.0;
    int32_t     w = 0, h = 0, n = 1, steps = 0, previews = 0;
    int32_t     sampler = 0, scheduler = 0, sampler_switch_step = 0;
    int32_t     variations = 1;
    float       branch_at_percent = 50.0f;
    bool        seed_given = false;
    uint64_t    seed = 0;
    std::string background = "auto", format = "png", quality = "auto";
    int32_t     compression = -1;
    bool        stream = false;
    int32_t     rebalance = 0;   /* RadGenBatch::cond_opts: RAD_GEN_COND_REBALANCE and its preset */
    std::vector<mm::FrameRGBA> images;
    bool        has_mask = false;
    mm::FrameRGBA mask;
};

/* A multipart field's text as the JSON value the same field takes in a JSON body. */
json form_value(const std::string& key, const std::string& v) {
    static const char* ints[] = { "n", "seed", "steps", "num_inference_steps", "partial_images",
                                  "output_compression", "width", "height", "sampler_switch_step", "variations" };
    for (const char* k : ints)
        if (key == k) {
            char* e = nullptr;
            const long long x = std::strtoll(v.c_str(), &e, 10);
            if (e && *e == 0 && !v.empty()) return json(x);
            return json(v);
        }
    if (key == "true_cfg_scale" || key == "guidance_scale" || key == "branch_at_percent") {
        char* e = nullptr;
        const double x = std::strtod(v.c_str(), &e);
        if (e && *e == 0 && !v.empty()) return json(x);
        return json(v);
    }
    if (key == "stream" || key == "rebalance") {
        if (v == "true" || v == "1") return json(true);
        if (v == "false" || v == "0") return json(false);
    }
    /* `loras` as JSON text, or one adapter's name. Bounded like a request body: a form field
     * under the body cap can be brackets alone, and the deep tree's teardown would take the
     * process with it. Over-deep or over-budget reads as plain text, as a discarded parse did. */
    if ((key == "loras" || key == "lora") && !v.empty() && (v[0] == '[' || v[0] == '{')) {
        bool over = false, deep = false;
        json j = parse_json_bounded(v, 0, &over, &deep);
        if (!j.is_discarded() && !over && !deep) return j;
    }
    return json(v);
}

/* diffusers' calculate_dimensions: a target area at an aspect, each side rounded to `mult`. */
void dims_for(double area, double ratio, int32_t mult, int32_t* w, int32_t* h) {
    const double wd = std::sqrt(area * ratio);
    const double hd = wd / ratio;
    *w = (int32_t)std::lround(wd / mult) * mult;
    *h = (int32_t)std::lround(hd / mult) * mult;
    if (*w < mult) *w = mult;
    if (*h < mult) *h = mult;
}

std::string replace_all(std::string s, const std::string& what, const std::string& with) {
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + with.size()))
        s.replace(p, what.size(), with);
    return s;
}

/* A picture as the generator's encoder reads it: each channel u -> 2 * (u / 255) - 1 in f32, then
 * bf16 (VaeImageProcessor's preprocess, cast to the VAE's dtype). An RGB model reads the colour
 * channels and not the alpha, as PIL's convert("RGB") drops it. */
gen::Pixels to_pixels(const mm::FrameRGBA& f, int ch) {
    gen::Pixels p;
    p.w = f.w;
    p.h = f.h;
    p.ch = ch;
    p.bf16.resize((size_t)f.w * f.h * ch);
    for (size_t px = 0; px < (size_t)f.w * f.h; ++px)
        for (int c = 0; c < ch; ++c)
            p.bf16[px * ch + c] =
                rad_f32_to_bf16(2.0f * ((float)f.rgba[px * 4 + c] / 255.0f) - 1.0f);
    return p;
}

/* The centred w x h window of a picture (diffusers' resize_mode "crop" after its resize). */
mm::FrameRGBA crop_centre(const mm::FrameRGBA& f, int32_t w, int32_t h) {
    mm::FrameRGBA o;
    o.w = w;
    o.h = h;
    o.rgba.resize((size_t)w * h * 4);
    const int32_t x0 = (f.w - w) / 2, y0 = (f.h - h) / 2;
    for (int32_t y = 0; y < h; ++y)
        std::memcpy(&o.rgba[(size_t)y * w * 4], &f.rgba[((size_t)(y0 + y) * f.w + x0) * 4],
                    (size_t)w * 4);
    return o;
}

/* The decoded RGBA flattened on white (no alpha), for a jpeg or an opaque background. */
std::vector<uint8_t> on_white(const std::vector<uint8_t>& rgba, int32_t w, int32_t h) {
    mm::FrameRGBA f;
    f.w = w;
    f.h = h;
    f.rgba = rgba;
    mm::Frame o;
    mm::composite_white(f, &o);
    return std::move(o.rgb);
}

constexpr size_t kExperimentBodyBytes = 8u << 20;
constexpr uint64_t kMaxExperimentSeed = (1ull << 53) - 1;

bool parse_experiment_noise(const json& j, gen::ExperimentNoise& out) {
    if (!j.is_object()) return false;
    const auto seed = j.find("seed"), strength = j.find("strength"), grain = j.find("grain");
    if (seed == j.end() || !seed->is_number_integer() || strength == j.end() || !strength->is_number() ||
        grain == j.end() || !grain->is_number_integer())
        return false;
    out.seed = seed->get<uint64_t>();
    out.strength = strength->get<double>();
    const uint64_t grain_size = grain->get<uint64_t>();
    if (out.seed > kMaxExperimentSeed || !std::isfinite(out.strength) || out.strength < 0 ||
        out.strength > 2 || grain_size < 1 || grain_size > 32)
        return false;
    out.grain = int(grain_size);
    if (const auto m = j.find("mask"); m != j.end() && !m->is_null()) {
        if (!m->is_object()) return false;
        gen::ExperimentMask mask{};
        for (auto [name, dst] : {std::pair{"x", &mask.x}, {"y", &mask.y}, {"width", &mask.width},
                                 {"height", &mask.height}, {"feather", &mask.feather}}) {
            if (!m->contains(name)) {
                if (std::strcmp(name, "feather") == 0) continue;
                return false;
            }
            if (!(*m)[name].is_number()) return false;
            *dst = (*m)[name].get<double>();
            if (!std::isfinite(*dst) || *dst < 0 || *dst > 1) return false;
        }
        if (mask.width <= 0 || mask.height <= 0 || mask.x + mask.width > 1.0 + 1e-12 ||
            mask.y + mask.height > 1.0 + 1e-12)
            return false;
        out.mask = mask;
    }
    return true;
}

bool parse_experiment_detail(const json& in, gen::ExperimentDetail& out) {
    if (!in.is_object()) return false;
    auto& s = out.selection;
    for (const auto& [name, dest] : {std::pair{"x", &s.x}, {"y", &s.y}, {"width", &s.width},
         {"height", &s.height}, {"source_width", &out.source_width}, {"source_height", &out.source_height},
         {"step", &out.target}}) {
        const auto n = in.find(name);
        if (n == in.end() || !n->is_number_integer() || *n < 0 ||
            *n > std::numeric_limits<int32_t>::max()) return false;
        *dest = n->get<int>();
    }
    if (!s.width || !s.height || !out.target || int64_t(s.x) + s.width > out.source_width ||
        int64_t(s.y) + s.height > out.source_height) return false;
    if (const auto m = in.find("mask_b64"); m != in.end() && !m->is_null()) {
        if (!m->is_string()) return false;
        const auto& base64 = m->get_ref<const std::string&>();
        if (!base64_decode(base64, &out.mask) || out.mask.size() != size_t(s.width) * s.height ||
            base64 != base64_encode(out.mask.data(), out.mask.size())) return false;
    }
    if (const auto r = in.find("resume_path"); r != in.end() && !r->is_null()) {
        if (!r->is_string() || r->get_ref<const std::string&>().empty()) return false;
        out.resume_path = r->get<std::string>();
    }
    if (const auto layers = in.find("layers"); layers != in.end()) {
        if (!layers->is_array()) return false;
        for (const auto& layer : *layers) {
            if (!layer.is_string()) return false;
            out.layers.push_back(layer.get<std::string>());
        }
    }
    return true;
}

json resolved_experiment_noise(const gen::ExperimentNoise& noise, float sigma) {
    json mask = nullptr;
    if (noise.mask) {
        const auto& m = *noise.mask;
        mask = {{"x", m.x}, {"y", m.y}, {"width", m.width}, {"height", m.height}, {"feather", m.feather}};
    }
    return {{"version", gen::experiment_noise_version}, {"seed", noise.seed}, {"strength", noise.strength},
            {"grain", noise.grain}, {"mask", std::move(mask)}, {"sigma", sigma}};
}

}  // namespace

struct Server::ImageExperiment {
    std::string action;
    std::shared_ptr<gen::Experiment> job = std::make_shared<gen::Experiment>();
};

HttpResponse Server::handle_image_experiment(const HttpRequest& req) {
    if (!req.peer_is_loopback() || !req.host_is_loopback() || req.is_cross_origin() ||
        !req.header("X-Forwarded-For").empty())
        return HttpResponse::text(403, "worker experiment endpoint requires a direct loopback request\n");
    if (!deps_.images || deps_.upscale)
        return error_response(err_not_implemented("this worker has no experiment-capable image generator"), req.peer);
    if (req.body.size() > kExperimentBodyBytes)
        return HttpResponse::text(413, "experiment request exceeds the body limit\n");
    ApiError err;
    json body;
    if (parse_request_object(req.body, lim_, &body, &err) < 0)
        return error_response(err, req.peer);
    if (!body.contains("action") || !body["action"].is_string())
        return error_response(err_bad("action", "expected an action name"), req.peer);
    const auto schema = body.find("schema_version");
    if (schema == body.end() || !schema->is_number_integer() || *schema != RAD_MANAGER_EXPERIMENT_SCHEMA)
        return error_response(err_bad("schema_version", "incompatible image experiment protocol"), req.peer);
    ImageExperiment experiment;
    experiment.action = body["action"].get<std::string>();
    if (experiment.action == "capabilities") {
        json available = json::array();
        for (const auto& info : deps_.images->modes()) {
            if (deps_.images->supports_experiment(info.mode_index))
                available.push_back({{"mode", info.mode}, {"sampler", "flow_euler"}});
        }
        return HttpResponse::json_body(200, json_dump({{"schema_version", RAD_MANAGER_EXPERIMENT_SCHEMA}, {"modes", available},
            {"preview_content_type", "image/png"}, {"checkpoint_content_type", "application/octet-stream"},
            {"detail", !available.empty()}}));
    }
    const bool initial = experiment.action == "initial";
    if (initial) experiment.job->action = gen::ExperimentAction::Initial;
    else if (experiment.action == "advance") experiment.job->action = gen::ExperimentAction::Advance;
    else if (experiment.action == "noise_preview") experiment.job->action = gen::ExperimentAction::NoisePreview;
    else if (experiment.action == "reference") experiment.job->action = gen::ExperimentAction::Reference;
    else if (experiment.action == "detail") experiment.job->action = gen::ExperimentAction::Detail;
    else return error_response(err_bad("action", "expected initial, advance, noise_preview, reference or detail"), req.peer);
    const bool detail = experiment.job->action == gen::ExperimentAction::Detail;
    if (detail) {
        const auto params = body.find("detail");
        if (params == body.end() || !parse_experiment_detail(*params, experiment.job->detail.emplace()))
            return error_response(err_bad("detail", "expected source dimensions, a canvas rect, step and optional raw alpha mask or saved layers"), req.peer);
        if (!body.contains("checkpoint_stage_path"))
            return error_response(err_bad("checkpoint_stage_path", "detail requires a private staging path"), req.peer);
    }
    const bool reference = experiment.job->action == gen::ExperimentAction::Reference;
    if (const auto opening = body.find("opening_steps"); opening != body.end()) {
        if (!opening->is_number_integer() || (*opening != 2 && *opening != 5 && *opening != 6))
            return error_response(err_bad("opening_steps", "expected 2, 5, or 6 opening steps"), req.peer);
        experiment.job->opening_steps = opening->get<int32_t>();
    }
    if (!body.contains("settings") || !body["settings"].is_object())
        return error_response(err_bad("settings", "expected image generation settings"), req.peer);
    if (!initial && !reference) {
        const auto checkpoint = body.find("checkpoint_b64");
        if (checkpoint == body.end() || !checkpoint->is_string())
            return error_response(err_bad("checkpoint_b64", "expected a base64 checkpoint"), req.peer);
        const auto& encoded = checkpoint->get_ref<const std::string&>();
        if (encoded.empty() || !base64_decode(encoded, &experiment.job->checkpoint) ||
            encoded != base64_encode(experiment.job->checkpoint.data(), experiment.job->checkpoint.size()))
            return error_response(err_bad("checkpoint_b64", "expected a canonical base64 checkpoint"), req.peer);
    }
    if (const auto stage = body.find("checkpoint_stage_path"); stage != body.end()) {
        if ((!initial && !detail && experiment.job->action != gen::ExperimentAction::Advance) || !stage->is_string())
            return error_response(err_bad("checkpoint_stage_path", "expected a checkpoint staging path for this action"), req.peer);
        experiment.job->checkpoint_stage_path = stage->get<std::string>();
        if (experiment.job->checkpoint_stage_path.empty())
            return error_response(err_bad("checkpoint_stage_path", "checkpoint staging path is empty"), req.peer);
    }
    if (const auto noise = body.find("noise"); noise != body.end() && !noise->is_null()) {
        gen::ExperimentNoise parsed{};
        if (initial || reference || detail || !parse_experiment_noise(*noise, parsed))
            return error_response(err_bad("noise", "expected seed, strength 0..2, grain 1..32 and an optional normalized rectangle"), req.peer);
        experiment.job->noise = parsed;
    }
    if (experiment.action == "noise_preview" && !experiment.job->noise)
        return error_response(err_bad("noise", "noise preview requires noise settings"), req.peer);

    HttpRequest settings = req;
    settings.body = json_dump(body["settings"]);
    return handle_images(settings, false, &experiment);
}

HttpResponse Server::handle_images(const HttpRequest& req, bool edit, ImageExperiment* experiment) {
    if (deps_.upscale && !edit)
        return error_response(err_not_implemented("this model requires one edit reference"), req.peer);
    if ((!deps_.images || !deps_.tok) && !deps_.upscale)
        return error_response(err_not_implemented(
            "the images API requires an image generation model; this one generates text"),
            req.peer);
    const char* ep = edit ? "/v1/images/edits" : "/v1/images/generations";

    /* ---- the body, JSON or (an edit's usual form) multipart, as one JSON object */
    json body = json::object();
    std::vector<std::vector<uint8_t>> files;
    std::vector<uint8_t> mask_bytes;
    bool have_mask = false;
    if (!req.form.empty()) {
        for (const FormPart& p : req.form) {
            if (p.name == "image" || p.name == "image[]" || p.name == "images" || p.name == "images[]") {
                files.emplace_back(p.data.begin(), p.data.end());
            } else if (p.name == "mask") {
                if (have_mask)
                    return error_response(err_bad("mask", "duplicate form field"), req.peer);
                mask_bytes.assign(p.data.begin(), p.data.end());
                have_mask = true;
            } else {
                if (body.contains(p.name))
                    return error_response(err_bad(p.name.c_str(), "duplicate form field"), req.peer);
                body[p.name] = form_value(p.name, p.data);
            }
        }
    } else {
        ApiError err;
        if (parse_request_object(req.body, lim_, &body, &err) < 0)
            return error_response(err, req.peer);
        /* An edit's pictures as JSON: `images: [{image_url: "data:..."}]` and `mask: {image_url}`
         * (the newer API form), or `image` as one data URL or a list. */
        auto url_of = [](const json& v, std::string* u) {
            if (v.is_string()) { *u = v.get<std::string>(); return true; }
            if (v.is_object() && v.contains("image_url") && v["image_url"].is_string()) {
                *u = v["image_url"].get<std::string>();
                return true;
            }
            if (v.is_object() && v.contains("image_url") && v["image_url"].is_object() &&
                v["image_url"].contains("url") && v["image_url"]["url"].is_string()) {
                *u = v["image_url"]["url"].get<std::string>();
                return true;
            }
            return false;
        };
        for (const char* key : { "images", "images[]", "image", "image[]" }) {
            if (!body.contains(key)) continue;
            const json v = body[key];
            body.erase(key);
            std::vector<json> list;
            if (v.is_array()) list.assign(v.begin(), v.end());
            else list.push_back(v);
            for (const json& e : list) {
                std::string u;
                if (!url_of(e, &u))
                    return error_response(err_bad(key, "a picture is a data: URL, or an object "
                                                       "with an image_url"), req.peer);
                std::vector<uint8_t> bytes;
                ApiError err;
                if (decode_media_url(u, key, &bytes, &err) < 0) return error_response(err, req.peer);
                files.push_back(std::move(bytes));
            }
        }
        if (body.contains("mask")) {
            std::string u;
            if (!url_of(body["mask"], &u))
                return error_response(err_bad("mask", "the mask is a data: URL, or an object with "
                                                      "an image_url"), req.peer);
            body.erase("mask");
            ApiError err;
            if (decode_media_url(u, "mask", &mask_bytes, &err) < 0)
                return error_response(err, req.peer);
            have_mask = true;
        }
    }

    if (deps_.upscale) {
        static const char* allowed[] = {"model", "prompt", "size", "seed", "n", "response_format", "quality", "user"};
        for (auto it = body.begin(); it != body.end(); ++it) {
            bool known = false;
            for (const char* key : allowed) known |= it.key() == key;
            if (!known) return error_response(err_unsupported(it.key().c_str(), "ESRGAN uses fixed 4x scaling and no sampling steps"), req.peer);
        }
        if (have_mask) return error_response(err_unsupported("mask", "ESRGAN does not use a mask"), req.peer);
        if (files.size() != 1) return error_response(err_bad("image", "ESRGAN requires exactly one picture"), req.peer);
        if (files[0].empty() || files[0].size() > 32u * 1024 * 1024)
            return error_response(err_bad("image", "picture must contain 1..33554432 bytes"), req.peer);
        const auto& file = files[0];
        const bool png = file.size() >= 8 && std::memcmp(file.data(), "\x89PNG\r\n\x1a\n", 8) == 0;
        const bool jpeg = file.size() >= 3 && file[0] == 0xff && file[1] == 0xd8 && file[2] == 0xff;
        const bool webp = file.size() >= 12 && std::memcmp(file.data(), "RIFF", 4) == 0 &&
                          std::memcmp(file.data() + 8, "WEBP", 4) == 0;
        if (!png && !jpeg && !webp)
            return error_response(err_bad("image", "expected PNG, JPEG or WebP"), req.peer);
        if (body.contains("size") && body["size"] != "auto")
            return error_response(err_unsupported("size", "ESRGAN uses fixed 4x scaling and no sampling steps"), req.peer);
        if (body.contains("n") && (!body["n"].is_number_integer() || body["n"] != 1))
            return error_response(err_bad("n", "n must be 1"), req.peer);
        if (body.contains("response_format") && body["response_format"] != "b64_json")
            return error_response(err_bad("response_format", "response_format must be b64_json"), req.peer);
        if (body.contains("quality") && body["quality"] != "auto" && body["quality"] != "standard")
            return error_response(err_bad("quality", "quality must be auto or standard"), req.peer);
        if (body.contains("prompt") && (!body["prompt"].is_string() || body["prompt"].get<std::string>().empty() || body["prompt"].get<std::string>().size() > 20000))
            return error_response(err_bad("prompt", "prompt must contain 1..20000 characters"), req.peer);
        if (body.contains("model") && (!body["model"].is_string() || body["model"] != opt_.model_id))
            return error_response(err_bad("model", "this service serves one configured model"), req.peer);
        if (body.contains("seed") && (!body["seed"].is_number_integer() || body["seed"].get<int64_t>() < 0 || body["seed"].get<uint64_t>() >= (uint64_t(1) << 53)))
            return error_response(err_bad("seed", "seed must be an integer in 0..2^53-1"), req.peer);
        auto admission = std::make_shared<ImageAdmissionHold>();
        if (auto no = admit(1, req.peer, ApiShape::OpenAI, "n", false, &req)) return *no;
        admission->counts = admissions_;
        mm::FrameRGBA input;
        std::string why;
        if (mm::decode_image_rgba(files[0].data(), files[0].size(), gen::esrgan::kMaxPixels, &input, &why) < 0)
            return error_response(err_bad("image", "picture 1: " + why), req.peer);
        const int32_t width = input.w * gen::esrgan::kScale, height = input.h * gen::esrgan::kScale;
        auto ticket = std::make_shared<gen::Ticket>();
        if (deps_.upscale->submit(std::move(input), ticket, admission, &why) < 0)
            return error_response(err_overloaded(why), req.peer);
        admission.reset();
        gen::Image image;
        for (;;) {
            bool timeout = false;
            if (ticket->next(&image, 200, &timeout)) break;
            if (!timeout) {
                ApiError e = err_internal(ticket->why().empty() ? "ESRGAN failed" : ticket->why());
                return error_response(e, req.peer);
            }
            if (req.peer_gone() || stopping_.load()) {
                ticket->cancel.store(true);
                return req.peer_gone() ? HttpResponse::text(499, "client closed request\n") :
                    error_response(err_overloaded("the server is shutting down"), req.peer);
            }
        }
        if (image.w != width || image.h != height || image.ch != 4 || image.px.size() != size_t(width) * height * 4)
            return error_response(err_internal("ESRGAN returned invalid geometry"), req.peer);
        std::vector<uint8_t> encoded;
        if (mm::encode_image(image.px.data(), width, height, 4, "png", -1, &encoded, &why) < 0)
            return error_response(err_internal("the picture could not be encoded: " + why), req.peer);
        json out = {{"created", (int64_t)std::time(nullptr)}, {"data", json::array({{{"b64_json", base64_encode(encoded.data(), encoded.size())}}})},
                    {"size", std::to_string(width) + "x" + std::to_string(height)}, {"output_format", "png"}};
        metrics_.observe_http(200);
        return HttpResponse::json_body(200, json_dump(out));
    }

    /* ---- the mode (Stage 6b): one process may serve several pipelines over the same weights
     * (ImageGenInfo::mode). `mode` names one; without it an edit takes the first that reads
     * pictures and a generation the first (the default). */
    const ImageGenInfo* sel = &deps_.images->info();
    {
        const std::vector<ImageGenInfo>& ms = deps_.images->modes();
        std::string want;
        if (body.contains("mode") && !body["mode"].is_null()) {
            if (!body["mode"].is_string())
                return error_response(err_bad("mode", "expected a string"), req.peer);
            want = body["mode"].get<std::string>();
        }
        if (ms.size() > 1) {
            if (!want.empty()) {
                sel = nullptr;
                std::string names;
                for (const ImageGenInfo& m : ms) {
                    if (m.mode == want) sel = &m;
                    names += (names.empty() ? "" : ", ") + m.mode;
                }
                if (!sel)
                    return error_response(err_bad("mode", "unknown mode '" + want + "'; this model serves " +
                                                          names), req.peer);
            } else if (edit) {
                for (const ImageGenInfo& m : ms)
                    if (m.max_refs > 0) { sel = &m; break; }
            }
        } else if (!want.empty() && want != sel->mode) {
            return error_response(err_bad("mode", "this model serves one pipeline" +
                                                  (sel->mode.empty() ? std::string() : " ('" + sel->mode + "')") +
                                                  "; mode '" + want + "' is not it"), req.peer);
        }
    }
    const ImageGenInfo& info = *sel;
    const auto checkpoint_shape = experiment && !experiment->job->checkpoint.empty()
        ? gen::experiment_checkpoint_shape(experiment->job->checkpoint) : std::nullopt;
    const bool identity_edit = info.external_krea && info.name == "krea2-edit";
    const bool kroma_enhance = info.external_krea && info.name == "kroma-enhance";
    const bool krea_source = identity_edit || kroma_enhance;
    if (edit && (info.max_refs <= 0 || (info.external_krea && !krea_source)))
        return error_response(err_not_implemented("this model makes images from text only"),
                              req.peer);
    if (!edit && krea_source)
        return error_response(err_not_implemented("this model requires one edit reference"), req.peer);

    /* ---- the fields */
    ImgReq r;
    r.edit = edit;
    static const char* kKnown[] = {
        "prompt", "model", "n", "size", "quality", "background", "output_format",
        "output_compression", "response_format", "stream", "partial_images", "moderation",
        "style", "user", "input_fidelity", "seed", "negative_prompt", "true_cfg_scale",
        "guidance_scale",
        "steps", "num_inference_steps", "width", "height", "loras", "lora", "lora_profile", "sampler", "scheduler", "sampler_switch_step", "variations", "branch_at_percent",
        "rebalance", "mode", "reference_position", "stages", "experimental_flow",
    };
    for (auto it = body.begin(); it != body.end(); ++it) {
        bool known = false;
        for (const char* k : kKnown) known = known || it.key() == k;
        if (!known)
            return error_response(err_bad(it.key(), "'" + it.key() + "' is not a field of " +
                                                        std::string(ep)), req.peer);
    }
    auto str = [&](const char* k, std::string* out) -> int {
        if (!body.contains(k) || body[k].is_null()) return 0;
        if (!body[k].is_string()) return -1;
        *out = body[k].get<std::string>();
        return 1;
    };
    auto num = [&](const char* k, int64_t lo, int64_t hi, int64_t* out) -> int {
        if (!body.contains(k) || body[k].is_null()) return 0;
        if (!body[k].is_number_integer()) return -1;
        const int64_t v = body[k].get<int64_t>();
        if (v < lo || v > hi) return -1;
        *out = v;
        return 1;
    };
    if (str("prompt", &r.prompt) < 0)
        return error_response(err_bad("prompt", "expected a string"), req.peer);
    if (!body.contains("prompt"))
        return error_response(err_bad("prompt", "the prompt is required"), req.peer);
    /* Runtime LoRA adapters: `loras` and <lora:...> tags, which leave the prompt. */
    std::vector<std::pair<std::string, double>> loras;
    {
        std::string field, why;
        if (experiment) {
            if (body.contains("lora") || body.contains("lora_profile"))
                return error_response(err_bad("loras", "use the experiment's explicit adapter selection"), req.peer);
            if (parse_loras(json::object(), &r.prompt, &loras, &field, &why) < 0)
                return error_response(err_bad(field.c_str(), why), req.peer);
            if (!loras.empty())
                return error_response(err_bad("prompt", "use the experiment's adapter selection instead of prompt LoRA tags"), req.peer);
        }
        if (parse_loras(body, experiment ? nullptr : &r.prompt, &loras, &field, &why) < 0)
            return error_response(err_bad(field.c_str(), why), req.peer);
        const bool explicit_adapters=experiment || body.contains("lora") || body.contains("loras") || !loras.empty();
        const auto live=info.lora_source ? info.lora_source->current() : nullptr;
        const auto& profiles=live ? live->stacks : info.lora_profiles;
        if (body.contains("lora_profile")) {
            if (!body["lora_profile"].is_string() || explicit_adapters)
                return error_response(err_bad("lora_profile","use a named profile or explicit LoRAs, not both"),req.peer);
            const auto name=body["lora_profile"].get<std::string>();
            const auto profile=profiles.find(name);
            if (profile==profiles.end())
                return error_response(err_bad("lora_profile","unknown LoRA profile: "+name),req.peer);
            loras=profile->second;
        } else if (!explicit_adapters && !info.default_lora_profile.empty() && profiles.count(info.default_lora_profile)) {
            loras=profiles.at(info.default_lora_profile);
        }
        if (identity_edit) {
            const auto& required = info.identity_required_lora;
            if (required.first.empty() || !opt_.gen_lora_acquire) {
                ApiError e;
                e.status = 503;
                e.type = "server_error";
                e.message = "Krea identity edit requires a configured identity LoRA and adapter engine";
                return error_response(e, req.peer);
            }
            if (loras.empty() && !body.contains("lora") && !body.contains("loras") &&
                !body.contains("lora_profile") && info.default_lora_profile.empty())
                loras = info.identity_default_loras;
            bool found = false;
            for (const auto& entry : loras) if (entry.first == required.first) {
                if (found || entry.second != required.second)
                    return error_response(err_bad("loras", "identity LoRA must occur once at its configured strength"), req.peer);
                found = true;
            }
            if (!found) loras.insert(loras.begin(), required);
        }
        if (!loras.empty() && !opt_.gen_lora_acquire)
            return error_response(err_unsupported(field.c_str(), "this server was started without "
                                                                 "adapters (--lora, --lora-dir)"),
                                  req.peer);
    }
    /* An empty prompt becomes " ", as in the diffusers pipelines, unless the model pads a short
     * prompt itself (ImageGenInfo::min_tokens), as ComfyUI's tokenizers do. */
    if (r.prompt.empty() && info.min_tokens == 0) r.prompt = " ";
    std::string rf;
    if (str("response_format", &rf) < 0 || (!rf.empty() && rf != "b64_json" && rf != "url"))
        return error_response(err_bad("response_format", "expected b64_json"), req.peer);
    if (rf == "url") {
        ApiError e = err_unsupported("response_format",
                                     "url is not served: this server keeps no image to serve "
                                     "later; ask for b64_json");
        e.supported = { "b64_json" };
        return error_response(e, req.peer);
    }
    int64_t v = 0;
    if (num("n", 1, info.max_lanes, &v) < 0)
        return error_response(
            err_bad("n", "expected an integer in 1.." + std::to_string(info.max_lanes)), req.peer);
    r.n = body.contains("n") && !body["n"].is_null() ? (int32_t)v : 1;
    if (num("variations", 1, 4, &v) < 0)
        return error_response(err_bad("variations", "expected an integer in 1..4"), req.peer);
    if (body.contains("variations") && !body["variations"].is_null()) r.variations = int32_t(v);
    if (body.contains("branch_at_percent")) {
        const auto& p = body["branch_at_percent"];
        if (!p.is_number() || !std::isfinite(p.get<double>()) || p.get<double>() <= 0 || p.get<double>() >= 100 || r.variations == 1)
            return error_response(err_bad("branch_at_percent", "requires variations > 1 and a percentage greater than 0 and less than 100"), req.peer);
        r.branch_at_percent = p.get<float>();
    }
    if (r.variations > 1 && r.n != 1)
        return error_response(err_bad("variations", "use n=1; variations returns 2..4 related images serially"), req.peer);
    if (str("background", &r.background) < 0 ||
        (r.background != "auto" && r.background != "transparent" && r.background != "opaque")) {
        ApiError e = err_bad("background", "expected auto, transparent or opaque");
        e.supported = { "auto", "transparent", "opaque" };
        return error_response(e, req.peer);
    }
    if (str("output_format", &r.format) < 0 ||
        (r.format != "png" && r.format != "jpeg" && r.format != "webp")) {
        ApiError e = err_bad("output_format", "expected png, jpeg or webp");
        e.supported = { "png", "jpeg", "webp" };
        return error_response(e, req.peer);
    }
    if (r.background == "transparent" && r.format == "jpeg")
        return error_response(err_bad("background", "jpeg has no transparency; ask for png or "
                                                    "webp"), req.peer);
    if (r.background == "transparent" && info.pixel_channels < 4)
        return error_response(err_bad("background", "this model makes opaque images"), req.peer);
    if (num("output_compression", 0, 100, &v) < 0)
        return error_response(err_bad("output_compression", "expected an integer in 0..100"),
                              req.peer);
    if (body.contains("output_compression")) r.compression = (int32_t)v;
    if (body.contains("stream") && !body["stream"].is_null()) {
        if (!body["stream"].is_boolean())
            return error_response(err_bad("stream", "expected a boolean"), req.peer);
        r.stream = body["stream"].get<bool>();
    }
    if (num("partial_images", 0, 3, &v) < 0)
        return error_response(err_bad("partial_images", "expected an integer in 0..3"), req.peer);
    if (body.contains("partial_images")) r.previews = (int32_t)v;
    if (r.previews > 0 && !r.stream)
        return error_response(err_bad("partial_images", "partial images are sent on a stream; "
                                                        "set stream"), req.peer);
    if (str("quality", &r.quality) < 0 ||
        (r.quality != "auto" && r.quality != "low" && r.quality != "medium" &&
         r.quality != "high" && r.quality != "standard" && r.quality != "hd")) {
        ApiError e = err_bad("quality", "expected auto, low, medium or high (or standard, hd)");
        e.supported = { "auto", "low", "medium", "high", "standard", "hd" };
        return error_response(e, req.peer);
    }
    if (kroma_enhance && r.quality != "auto" && r.quality != "standard")
        return error_response(err_bad("quality", "Kroma enhancement accepts auto or standard"),
                              req.peer);
    /* The step count: the request's, or what its quality asks for, or the model's. */
    int64_t steps = 0;
    // Existing llama-swap image clients use `steps`. Keep both spellings explicit:
    // never silently choose one when a client sends conflicting values.
    const char* step_field = "num_inference_steps";
    int64_t legacy_steps = 0;
    const int legacy_present = num("steps", 1, 100, &legacy_steps);
    if (legacy_present < 0)
        return error_response(err_bad("steps", "expected an integer in 1..100"), req.peer);
    const int native_present = num("num_inference_steps", 1, 200, &steps);
    if (native_present < 0)
        return error_response(err_bad(step_field, "expected an integer in 1..200"),
                              req.peer);
    if (legacy_present > 0) {
        if (native_present > 0 && legacy_steps != steps)
            return error_response(err_bad("steps", "steps and num_inference_steps must agree"),
                                  req.peer);
        steps = legacy_steps;
        if (native_present == 0) step_field = "steps";
    }
    if (info.fixed_schedule) {
        if (steps != 0 && steps != info.fixed_steps)
            return error_response(err_unsupported(step_field,
                                                  "this model samples on its own " +
                                                      std::to_string(info.fixed_steps) +
                                                      "-step schedule and takes no other"),
                                  req.peer);
        steps = 0;
    } else if (steps == 0) {
        if (checkpoint_shape) {
            const int base_steps = checkpoint_shape->steps - (experiment->job->opening_steps - 2);
            if (base_steps < 1 || base_steps > 200) {
                ApiError e = err_bad("checkpoint_b64", "invalid saved denoising step count");
                e.status = 409;
                return error_response(e, req.peer);
            }
            steps = base_steps;
        } else if (r.quality == "low") steps = std::max<int64_t>(1, info.default_steps / 2);
        else if (r.quality == "medium") steps = std::max<int64_t>(1, info.default_steps * 3 / 4);
    }
    r.steps = (int32_t)steps;
    if (krea_source && r.steps > 100)
        return error_response(err_bad(step_field, identity_edit ? "Krea identity edit takes 1..100 steps" :
                                                                  "Kroma enhancement takes 1..100 steps"), req.peer);
    /* A discrete-time model's sampler and scheduler, by ComfyUI's names. */
    {
        std::string sname, kname;
        if (str("sampler", &sname) < 0)
            return error_response(err_bad("sampler", "expected a string"), req.peer);
        if (str("scheduler", &kname) < 0)
            return error_response(err_bad("scheduler", "expected a string"), req.peer);
        const bool dual = sname == "euler_dpmpp_2m";
        int64_t boundary = 0;
        const int boundary_present = num("sampler_switch_step", 1, 199, &boundary);
        if (boundary_present < 0)
            return error_response(err_bad("sampler_switch_step", "expected an integer in 1..steps-1"), req.peer);
        if (boundary_present && !dual)
            return error_response(err_bad("sampler_switch_step", "requires sampler euler_dpmpp_2m"), req.peer);
        if (dual) {
            if (!info.external_krea || krea_source || info.fixed_schedule || !kname.empty())
                return error_response(err_bad("sampler", "euler_dpmpp_2m is experimental Krea generation only; omit scheduler"), req.peer);
            const int64_t total = r.steps > 0 ? r.steps : info.default_steps;
            if (!boundary_present) boundary = total / 2;
            // Two or more finishing steps are needed for a genuine multistep update before sigma zero.
            if (boundary < 1 || boundary > total - 3)
                return error_response(err_bad("sampler_switch_step", "must leave at least three DPM++ finishing steps"), req.peer);
            r.sampler_switch_step = (int32_t)boundary;
        } else if (krea_source) {
            if (!sname.empty() && sname != "euler")
                return error_response(err_bad("sampler", identity_edit ? "Krea identity edit uses euler" :
                                                                         "Kroma enhancement uses euler"), req.peer);
            if (!kname.empty() && kname != "simple")
                return error_response(err_bad("scheduler", identity_edit ? "Krea identity edit uses simple" :
                                                                           "Kroma enhancement uses simple"), req.peer);
            r.sampler = RAD_GEN_SAMPLER_EULER;
            r.scheduler = RAD_GEN_SCHED_SIMPLE;
        } else if (!info.samplers && (!sname.empty() || !kname.empty())) {
            return error_response(err_unsupported(sname.empty() ? "scheduler" : "sampler",
                                                  "this model samples with flow-matching Euler "
                                                  "on its own schedule"), req.peer);
        } else {
            r.sampler = info.default_sampler;
            r.scheduler = info.default_scheduler;
        }
        if (!dual && !krea_source && !sname.empty()) {
            r.sampler = gen::sampler_id(sname);
            if (r.sampler < 0 || !(info.samplers & (1u << r.sampler))) {
                ApiError e = err_bad("sampler", "'" + sname + "' is not a sampler this model serves");
                for (int32_t i = 0; i < RAD_GEN_SAMPLER_COUNT; ++i)
                    if (info.samplers & (1u << i)) e.supported.push_back(gen::sampler_name(i));
                return error_response(e, req.peer);
            }
        }
        if (!krea_source && !kname.empty()) {
            r.scheduler = gen::scheduler_id(kname);
            if (r.scheduler < 0) {
                ApiError e = err_bad("scheduler", "'" + kname + "' is not a scheduler this model "
                                                  "serves");
                for (int32_t i = 0; i < RAD_GEN_SCHED_COUNT; ++i)
                    e.supported.push_back(gen::scheduler_name(i));
                return error_response(e, req.peer);
            }
        }
    }
    /* -1 asks for a random seed, as llama-server and the chat endpoints read it. */
    if (body.contains("seed") && !body["seed"].is_null()) {
        if (!body["seed"].is_number_integer())
            return error_response(err_bad("seed", "expected an integer"), req.peer);
        r.seed = (uint64_t)body["seed"].get<int64_t>();
        r.seed_given = body["seed"].is_number_unsigned() || body["seed"].get<int64_t>() != -1;
    }
    /* The conditioning at the plugin's fixed rebalance gains (Krea 2: its text taps). true or
     * "legacy" ConditioningKrea2Rebalance's defaults; "balanced", "detail", "subtle" the
     * comfyui-krea2-conditioning presets at the taps' RMS, on a model that declares presets
     * (RAD_GEN_COND_REBALANCE_PRESET). `false` is accepted everywhere. */
    if (body.contains("rebalance") && !body["rebalance"].is_null()) {
        const json& rb = body["rebalance"];
        static const char* const kPresets[] = { "legacy", "balanced", "detail", "subtle" };
        bool ok = rb.is_boolean();
        if (ok) r.rebalance = rb.get<bool>() ? RAD_GEN_COND_REBALANCE : 0;
        else if (rb.is_string())
            for (int i = 0; i < 4; ++i)
                if (rb.get<std::string>() == kPresets[i]) {
                    r.rebalance = RAD_GEN_COND_REBALANCE | (i << RAD_GEN_COND_REBALANCE_PRESET_SHIFT);
                    ok = true;
                }
        if (!ok)
            return error_response(err_bad("rebalance", "expected true, false, \"legacy\", "
                                                       "\"balanced\", \"detail\" or \"subtle\""),
                                  req.peer);
        if (r.rebalance && !(info.cond_opts & RAD_GEN_COND_REBALANCE))
            return error_response(err_unsupported("rebalance", "this model has no rebalance"),
                                  req.peer);
        if ((r.rebalance & RAD_GEN_COND_REBALANCE_PRESET) &&
            !(info.cond_opts & RAD_GEN_COND_REBALANCE_PRESET))
            return error_response(err_unsupported("rebalance", "this model's rebalance has no "
                                                               "presets; use true"),
                                  req.peer);
    }
    if (str("negative_prompt", &r.negative) < 0)
        return error_response(err_bad("negative_prompt", "expected a string"), req.peer);
    /* The scale in the model card's terms: off at 0 for a card that states it as
     * cond + s (cond - uncond), at 1 for uncond + s (cond - uncond). */
    const double cfg_off = info.cfg_original ? 0.0 : 1.0;
    const char* cfg_key = body.contains("guidance_scale") && !body["guidance_scale"].is_null()
                              ? "guidance_scale" : "true_cfg_scale";
    const bool cfg_given = body.contains(cfg_key) && !body[cfg_key].is_null();
    if (cfg_given && body.contains("true_cfg_scale") && body.contains("guidance_scale") &&
        !body["true_cfg_scale"].is_null())
        return error_response(err_bad("guidance_scale", "true_cfg_scale and guidance_scale are "
                                                        "the same field; name one"), req.peer);
    r.cfg = info.default_cfg;
    if (cfg_given) {
        if (!body[cfg_key].is_number())
            return error_response(err_bad(cfg_key, "expected a number"), req.peer);
        r.cfg = body[cfg_key].get<double>();
        if (!(r.cfg >= cfg_off && r.cfg <= 30.0))
            return error_response(err_bad(cfg_key, "expected a number in " +
                                                       std::string(cfg_off > 0 ? "1" : "0") +
                                                       "..30"), req.peer);
    }
    /* Guidance needs a scale past its off value and a negative prompt: the request's (empty
     * becomes " " as the prompt does), or the model's own. */
    const bool guided = r.cfg > cfg_off;
    const bool named_neg = body.contains("negative_prompt") && !body["negative_prompt"].is_null();
    if (krea_source && (guided || named_neg || r.n != 1))
        return error_response(err_bad(guided ? cfg_key : named_neg ? "negative_prompt" : "n",
            identity_edit ? "Krea identity edit uses CFG 1, an empty negative prompt and one output" :
                            "Kroma enhancement uses CFG 1, an empty negative prompt and one output"), req.peer);
    r.has_neg = guided && (named_neg || info.has_default_negative);
    if (r.has_neg && !named_neg) r.negative = info.default_negative;
    else if (r.has_neg && r.negative.empty() && info.min_tokens == 0) r.negative = " ";
    if (guided && !r.has_neg)
        return error_response(err_bad(cfg_key, "guidance needs a negative_prompt"), req.peer);

    if (body.contains("reference_position")) {
        const auto& position = body["reference_position"];
        if (!identity_edit || !position.is_string() ||
            (position != "aligned" && position != "beside"))
            return error_response(err_bad("reference_position",
                "Krea identity edit accepts aligned (retain layout) or beside (restage subject)"), req.peer);
    }
    /* ---- the pictures */
    if (edit) {
        if (files.empty())
            return error_response(err_bad("image", "an edit needs at least one picture"), req.peer);
        if ((int64_t)files.size() > info.max_refs)
            return error_response(err_bad("image", "at most " + std::to_string(info.max_refs) +
                                                       " pictures"), req.peer);
        for (size_t i = 0; i < files.size(); ++i) {
            mm::FrameRGBA f;
            std::string why;
            const int64_t max_source = kroma_enhance ? 1536ll * 1536 :
                identity_edit ? (1ll << 24) : kMaxSourcePixels;
            if (mm::decode_image_rgba(files[i].data(), files[i].size(), max_source, &f,
                                      &why) < 0)
                return error_response(err_bad("image", "picture " + std::to_string(i + 1) +
                                                           ": " + why), req.peer);
            r.images.push_back(std::move(f));
        }
        if (have_mask) {
            std::string why;
            if (mm::decode_image_rgba(mask_bytes.data(), mask_bytes.size(), kMaxSourcePixels,
                                      &r.mask, &why) < 0)
                return error_response(err_bad("mask", why), req.peer);
            if (r.mask.w != r.images[0].w || r.mask.h != r.images[0].h)
                return error_response(err_bad("mask", "the mask must be the first picture's "
                                                      "size"), req.peer);
            r.has_mask = true;
        }
    } else if (!files.empty() || have_mask) {
        return error_response(err_bad("image", "pictures go to /v1/images/edits"), req.peer);
    }
    /* `auto`: an edit of one picture with transparency keeps it; anything else is opaque, since an
     * image generated without transparency has only decoder noise in its alpha. Several pictures
     * are references for one scene: a cut-out among them (a person on a transparent background)
     * is a subject to place, not a request for a transparent result, which would wrap the prompt
     * in the transparency template and return the subject alone. Ask for `transparent` to get it. */
    if (r.background == "auto") {
        bool alpha = false;
        if (r.format != "jpeg" && info.pixel_channels >= 4 && r.images.size() == 1)
            for (size_t i = 3; i < r.images[0].rgba.size() && !alpha; i += 4)
                alpha = r.images[0].rgba[i] < kTransparentBelow;
        r.background = alpha ? "transparent" : "opaque";
    }

    /* ---- the size: `width`/`height`, `size` "WxH", or auto (the native area, at the last
     * picture's aspect for an edit). Sides are rounded down to the model's multiple. */
    const int32_t mult = kroma_enhance ? 1 : identity_edit ? 8 : (int32_t)info.size_multiple;
    std::string size = "auto";
    if (str("size", &size) < 0)
        return error_response(err_bad("size", "expected \"WxH\" or \"auto\""), req.peer);
    int64_t bw = 0, bh = 0;
    if (num("width", 1, 16384, &bw) < 0)
        return error_response(err_bad("width", "expected an integer in 1..16384"), req.peer);
    if (num("height", 1, 16384, &bh) < 0)
        return error_response(err_bad("height", "expected an integer in 1..16384"), req.peer);
    if ((bw > 0) != (bh > 0))
        return error_response(err_bad(bw ? "height" : "width", "width and height go together"),
                              req.peer);
    if (kroma_enhance) {
        if (size != "auto" || bw > 0)
            return error_response(err_bad("size", "Kroma enhancement preserves the source size"),
                                  req.peer);
        const auto& source = r.images.front();
        if (!gen::kroma_enhance::valid_geometry(source.w, source.h))
            return error_response(err_bad("image",
                "Kroma enhancement takes sides of 8..2048 pixels and at most 1536 squared pixels"),
                req.peer);
        r.w = source.w;
        r.h = source.h;
    } else if (bw > 0) {
        r.w = (int32_t)bw;
        r.h = (int32_t)bh;
    } else if (size != "auto") {
        int32_t a = 0, b = 0;
        const char* begin = size.data();
        const char* end = begin + size.size();
        auto first = std::from_chars(begin, end, a);
        auto second = first.ptr != end && *first.ptr == 'x'
            ? std::from_chars(first.ptr + 1, end, b) : std::from_chars(end, end, b);
        if (first.ec != std::errc{} || second.ec != std::errc{} || second.ptr != end || a <= 0 || b <= 0)
            return error_response(err_bad("size", "expected \"WxH\" or \"auto\""), req.peer);
        r.w = a;
        r.h = b;
    } else if (checkpoint_shape) {
        r.w = checkpoint_shape->width;
        r.h = checkpoint_shape->height;
    } else if (identity_edit) {
        r.w = (int32_t)info.default_width;
        r.h = (int32_t)info.default_height;
    } else if (edit && info.external_auxiliary && !info.external_krea) {
        try {
            const auto& first = r.images.front();
            const auto c = gen::qwen::reference_canvas(first.w,first.h,512);
            r.w = c.width; r.h = c.height;
        } catch (const std::exception& e) {
            return error_response(err_bad("image",e.what()),req.peer);
        }
    } else if (edit) {
        const mm::FrameRGBA& last = r.images.back();
        dims_for((double)info.default_width * info.default_height,
                 (double)last.w / (double)last.h, mult, &r.w, &r.h);
    } else {
        r.w = (int32_t)info.default_width;
        r.h = (int32_t)info.default_height;
    }
    if (info.external_auxiliary && !info.external_krea && (r.w < 64 || r.h < 64 || r.w%mult || r.h%mult ||
        (edit && (r.w%32 || r.h%32))))
        return error_response(err_bad("size","external Qwen sizes must match the workflow grid, at least 64 per side"),req.peer);
    if (identity_edit && (r.w < 64 || r.h < 64 || r.w > 1536 || r.h > 1536 ||
                          r.w % mult || r.h % mult))
        return error_response(err_bad("size",
            "Krea identity edit sizes must be 64..1536 per side in multiples of 8"), req.peer);
    r.w = r.w / mult * mult;
    r.h = r.h / mult * mult;
    if (r.w <= 0 || r.h <= 0)
        return error_response(err_bad("size", "each side at least " + std::to_string(mult) +
                                                  " pixels"), req.peer);
    if (info.external_auxiliary && r.has_mask)
        return error_response(err_bad("mask", "external auxiliaries do not support masks"), req.peer);
    if (info.external_auxiliary && !info.external_krea && (int64_t(r.w)*r.h > 1536ll*1536 ||
        ((size != "auto" || bw > 0) && (r.w > 1536 || r.h > 1536))))
        return error_response(err_bad("size",
            "external Qwen auxiliaries require an unmasked canvas within the workflow size/grid bounds"),req.peer);
    const int64_t ls = info.latent_scale;
    const int64_t pad = krea_source ? ls - 1 : 0;
    const int64_t sample_w = kroma_enhance ? gen::kroma_enhance::sample_side(r.w) : r.w;
    const int64_t sample_h = kroma_enhance ? gen::kroma_enhance::sample_side(r.h) : r.h;
    if (((sample_w + pad) / ls) * ((sample_h + pad) / ls) > info.max_tokens)
        return error_response(err_bad("size", std::to_string(r.w) + "x" + std::to_string(r.h) +
                                                  " is larger than this model makes (" +
                                                  std::to_string(info.max_tokens * ls * ls) +
                                                  " pixels)"), req.peer);
    if (!r.seed_given) {
        /* 53 bits: the seed is returned for reuse, and JavaScript reads JSON numbers as doubles,
         * so a wider seed would not round-trip. */
        std::random_device rd;
        r.seed = (((uint64_t)rd() << 32) ^ rd()) & (((uint64_t)1 << 53) - 1);
    }

    if (experiment && (r.stream || r.format != "png" || r.has_mask || !files.empty()))
        return error_response(err_bad("settings", "the experiment requires an unmasked PNG generation"), req.peer);

    // Standard worker transport for all experiment modes. The generator owns latent state,
    // visualization pixels, and each boundary's opaque checkpoint encoding.
    auto experiment_response = [&]() {
        auto& job = *experiment->job;
        auto& result = job.result;
        auto png = [](const gen::Image& image) {
            std::vector<uint8_t> bytes;
            std::string why;
            if (mm::encode_image(image.px.data(), image.w, image.h, image.ch, "png", -1, &bytes, &why) < 0)
                return std::string();
            return base64_encode(bytes.data(), bytes.size());
        };
        if (job.detail) {
            auto tile = png(result.detail_tile);
            if (tile.empty()) return error_response(err_internal("could not encode the detail tile"), req.peer);
            const auto& detail = *job.detail;
            const auto& s = detail.selection;
            metrics_.observe_http(200);
            return HttpResponse::json_body(200, json_dump({{"schema_version", RAD_MANAGER_EXPERIMENT_SCHEMA},
                {"step", result.step}, {"steps", result.steps}, {"seed", detail.seed},
                {"x", s.x}, {"y", s.y}, {"width", s.width}, {"height", s.height},
                {"tile_b64", std::move(tile)},
                {"denoiser_evaluations", result.denoiser_evaluations},
                {"conditioning_cache_hit", result.conditioning_cache_hit},
                {"tensor_digest", result.tensor_digest}, {"lane_ms", result.lane_ms.value_or(0)},
                {"checkpoint_write_ms", result.checkpoint_write_ms.value_or(0)}}));
        }
        std::string preview = png(result.preview);
        if (preview.empty()) return error_response(err_internal("could not encode the boundary preview"), req.peer);
        const char* kind = nullptr;
        switch (result.preview_kind) {
        case gen::PreviewKind::InitialNoise: kind = "initial_noise"; break;
        case gen::PreviewKind::CleanEstimate: kind = "clean_estimate"; break;
        case gen::PreviewKind::FinalImage: kind = "final"; break;
        case gen::PreviewKind::RefinedImage: kind = "refined_image"; break;
        case gen::PreviewKind::ProposedNoise: kind = "proposed_noise"; break;
        }
        json out = {{"schema_version", RAD_MANAGER_EXPERIMENT_SCHEMA}, {"steps", result.steps},
                    {"seed", r.seed}, {"step", result.step}, {"preview_kind", kind},
                    {"preview_content_type", "image/png"}, {"preview_b64", std::move(preview)}};
        if (!result.checkpoint.empty() || !job.checkpoint_stage_path.empty())
            out["checkpoint_content_type"] = "application/octet-stream";
        if (!result.checkpoint.empty()) {
            out["checkpoint_b64"] = base64_encode(result.checkpoint.data(), result.checkpoint.size());
        }
        if (result.mask.w > 0) {
            auto mask = png(result.mask);
            if (mask.empty()) return error_response(err_internal("could not encode the boundary mask"), req.peer);
            out["mask_b64"] = std::move(mask);
        }
        if (result.noise_sigma && job.noise) out["noise"] = resolved_experiment_noise(*job.noise, *result.noise_sigma);
        if (result.lane_ms) out["lane_ms"] = *result.lane_ms;
        if (result.checkpoint_write_ms) out["checkpoint_write_ms"] = *result.checkpoint_write_ms;
        if (!result.tensor_digest.empty()) out["tensor_digest"] = result.tensor_digest;
        if (!result.tensor_digests.empty()) out["tensor_digests"] = result.tensor_digests;
        metrics_.observe_http(200);
        return HttpResponse::json_body(200, json_dump(out));
    };

    /* ---- the request: prompts rendered and tokenised, pictures resized */
    auto g = std::make_unique<gen::Request>();
    if (experiment) g->experiment = experiment->job;
    // The public research API exchanges normalized H/16 x W/16 x 64 raster rows.
    // The manager routes the standard authenticated generation just like any other.
    std::shared_ptr<gen::ExperimentAdvance> flow;
    if (const auto it = body.find("experimental_flow"); it != body.end()) {
        const auto bad = [&](const char* why) { return error_response(err_bad("experimental_flow", why), req.peer); };
        if (edit || experiment || r.stream || r.n != 1 || r.variations != 1 || krea_source ||
            !info.external_auxiliary || ls != 16 || r.w % 16 || r.h % 16)
            return bad("requires one non-streaming Krea or Qwen text generation on a 16-pixel grid");
        if (!it->is_object() || it->size() != 2 || !it->contains("direction") ||
            !it->contains("bf16_le") || !(*it)["bf16_le"].is_string())
            return bad("expected direction and base64 bf16_le");
        const auto& direction = (*it)["direction"];
        if (direction != "invert" && direction != "replay") return bad("direction must be invert or replay");
        const size_t elements = size_t(r.h / 16) * size_t(r.w / 16) * 64;
        const auto& encoded = (*it)["bf16_le"].get_ref<const std::string&>();
        std::vector<uint8_t> raw;
        if (encoded.size() != 4 * ((elements * 2 + 2) / 3) || !base64_decode(encoded, &raw) ||
            raw.size() != elements * 2) return bad("tensor length must match the canvas");
        flow = std::make_shared<gen::ExperimentAdvance>();
        flow->direction = direction == "invert" ? gen::FlowDirection::Invert : gen::FlowDirection::Replay;
        flow->input.resize(elements);
        for (size_t i = 0; i < elements; ++i) {
            const uint16_t bits = raw[2*i] | uint16_t(raw[2*i+1]) << 8;
            if ((bits & 0x7f80u) == 0x7f80u) return bad("tensor contains a nonfinite value");
            flow->input[i] = bits;
        }
        g->advance = flow;
    }
    g->width = r.w;
    g->height = r.h;
    g->n = r.n;
    g->steps = r.steps;
    g->sampler = r.sampler;
    g->scheduler = r.scheduler;
    g->sampler_switch_step = r.sampler_switch_step;
    g->variations = r.variations;
    g->branch_at_percent = r.branch_at_percent;
    /* Staged resolution: [{"scale": 0.25, "steps": 5}, ...] or {"size": "512x512", "steps": 5}; the
     * opening steps run on those canvases and the remaining ones at the request's size. */
    if (const auto stages = body.find("stages"); stages != body.end() && !stages->is_null()) {
        const auto bad = [&](const char* why) { return error_response(err_bad("stages", why), req.peer); };
        if (experiment || !stages->is_array() || stages->size() > 16)
            return bad("expected an array of at most 16 stages, outside an experiment");
        for (const auto& st : *stages) {
            if (!st.is_object() || !st.contains("steps") || !st["steps"].is_number_integer())
                return bad("each stage needs an integer `steps`");
            gen::Request::Stage out;
            const int64_t steps = st["steps"].get<int64_t>();
            if (steps < 1 || steps > 200) return bad("a stage's steps must be 1..200");
            out.steps = int32_t(steps);
            if (st.contains("size") && st["size"].is_string()) {
                int w = 0, h = 0;
                char tail = 0;
                if (std::sscanf(st["size"].get_ref<const std::string&>().c_str(), "%dx%d%c", &w, &h, &tail) != 2)
                    return bad("a stage's size is WIDTHxHEIGHT");
                out.width = w;
                out.height = h;
            } else if (st.contains("scale") && st["scale"].is_number()) {
                const double scale = st["scale"].get<double>();
                if (!std::isfinite(scale) || scale <= 0 || scale > 1) return bad("a stage's scale must be in (0, 1]");
                /* To the 16-pixel token grid, and never below one 256-pixel side. */
                const auto side = [&](int32_t full) {
                    return std::min<int32_t>(full, std::max<int32_t>(256, int32_t(std::lround(full * scale / 16.0)) * 16));
                };
                out.width = side(r.w);
                out.height = side(r.h);
            } else {
                return bad("each stage needs a `scale` or a `size`");
            }
            g->stages.push_back(out);
        }
    } else if (!experiment && !flow && !edit && !info.default_stages.empty() && info.external_krea &&
               int64_t(r.w) * r.h >= info.stages_min_pixels && r.n == 1 && r.variations == 1 &&
               !r.has_mask && r.images.empty() && !r.sampler_switch_step && r.sampler == RAD_GEN_SAMPLER_EULER &&
               info.mode != "identity_edit" && info.mode != "enhance") {
        /* The deployment's default plan (--image-gen-stages), for the requests staging serves. */
        const int n_steps = int(r.steps > 0 ? r.steps : info.default_steps);
        for (const auto& p : gen::plan_stages(info.default_stages, r.w, r.h, n_steps, int(info.size_multiple)))
            g->stages.push_back({p.width, p.height, p.steps});
    }
    g->seed = r.seed;
    g->previews = r.previews;
    g->cond_opts = r.rebalance;
    g->mode = info.mode_index;
    /* The driver guides as uncond + cfg (cond - uncond); a card's cond + s (cond - uncond) is
     * that at s + 1. */
    g->cfg = (float)(info.cfg_original ? r.cfg + 1.0 : r.cfg);
    g->has_neg = r.has_neg;
    g->ticket = std::make_shared<gen::Ticket>();
    if (info.external_auxiliary) {
        auto a = std::make_shared<gen::qwen::AuxiliaryRequest>();
        a->prompt = r.background == "transparent" && !info.tmpl_transparent.empty()
            ? replace_all(info.tmpl_transparent,"{prompt}",r.prompt) : r.prompt;
        a->negative = r.negative;
        a->size_explicit = size != "auto" || bw > 0;
        if (body.contains("reference_position"))
            a->identity_reference_beside = body["reference_position"] == "beside";
        for (const auto& image : r.images) {
            // A transparent result reads the colour channels as they are, as the Python
            // workflow's RGB conversion does (alpha dropped, nothing composited). An opaque
            // one flattens a picture's transparency on white first: what lies under a
            // cut-out's transparent pixels is whatever the tool that made it left there,
            // usually black, and the model would take that for the picture's background.
            mm::Frame rgb{image.w,image.h,std::vector<uint8_t>(size_t(image.w)*image.h*3)};
            const bool flatten = r.background != "transparent";
            for (size_t i = 0; i < size_t(image.w)*image.h; ++i) {
                const uint8_t* px = image.rgba.data() + i * 4;
                const uint32_t al = flatten ? px[3] : 255;
                for (int c = 0; c < 3; ++c)
                    rgb.rgb[i * 3 + c] = (uint8_t)((px[c] * al + 255u * (255u - al) + 127u) / 255u);
            }
            a->references.push_back(std::move(rgb));
        }
        g->auxiliary = std::move(a);
    }

    std::vector<std::shared_ptr<mm::Item>> items;
    const int pch = (int)info.pixel_channels;
    for (const mm::FrameRGBA& f : r.images) {
        if (info.external_auxiliary) break;
        int32_t rw = 0, rh = 0;
        mm::FrameRGBA rs;
        if (info.ref_shrink_only) {
            /* Shrunk to the reference area only when larger, then cut to the size multiple. */
            const double area = (double)f.w * f.h;
            if (area > (double)info.ref_area) {
                const double k = std::sqrt((double)info.ref_area / area);
                rw = std::max<int32_t>(1, (int32_t)(f.w * k));
                rh = std::max<int32_t>(1, (int32_t)(f.h * k));
                mm::resize_lanczos_rgba(f, rw, rh, &rs);
            } else {
                rs = f;
            }
            const int32_t cw = rs.w / mult * mult, ch = rs.h / mult * mult;
            if (cw <= 0 || ch <= 0)
                return error_response(err_bad("image", "a picture must be at least " +
                                                           std::to_string(mult) + " pixels a side"),
                                      req.peer);
            if (cw != rs.w || ch != rs.h) rs = crop_centre(rs, cw, ch);
        } else {
            dims_for((double)info.ref_area, (double)f.w / (double)f.h, mult, &rw, &rh);
            mm::resize_lanczos_rgba(f, rw, rh, &rs);
        }
        g->refs.push_back(to_pixels(rs, pch));
        if (info.refs_encoder_only) continue;
        mm::Frame rgb;
        mm::composite_white(rs, &rgb);
        std::shared_ptr<mm::Item> it;
        std::string why;
        if (deps_.images->picture(rgb, &it, &why) < 0 || !it)
            return error_response(err_bad("image", "the picture could not be used: " + why),
                                  req.peer);
        items.push_back(std::move(it));
    }
    /* Repainting: the first picture at the output size, and per latent token the fraction of
     * its ls x ls pixels the mask leaves transparent. Those are repainted, the rest kept. */
    std::vector<uint8_t> keep_px, src_px;
    if (r.has_mask) {
        mm::FrameRGBA src, msk;
        mm::resize_lanczos_rgba(r.images[0], r.w, r.h, &src);
        mm::resize_lanczos_rgba(r.mask, r.w, r.h, &msk);
        g->inpaint = true;
        g->inp_src = to_pixels(src, pch);
        const int32_t lw = r.w / (int32_t)ls, lh = r.h / (int32_t)ls;
        g->inp_mask.assign((size_t)lw * lh, 0.0f);
        keep_px.assign((size_t)r.w * r.h, 0);
        for (int32_t y = 0; y < r.h; ++y)
            for (int32_t x = 0; x < r.w; ++x) {
                const bool edit_px = msk.rgba[((size_t)y * r.w + x) * 4 + 3] < kTransparentBelow;
                keep_px[(size_t)y * r.w + x] = edit_px ? 0 : 1;
                if (edit_px) g->inp_mask[(size_t)(y / ls) * lw + x / ls] += 1.0f;
            }
        for (float& m : g->inp_mask) m /= (float)(ls * ls);
        src_px = std::move(src.rgba);
    }

    auto render = [&](const std::string& prompt, const char* field, gen::Branch* out,
                      ApiError* err) -> int {
        /* A prompt spelling the media marker would be scanned for pictures this request never
         * uploaded, and the scan would walk off the item list: refuse the text, as the chat and
         * embeddings paths refuse marker text (oai.cpp). */
        if (prompt.find(RAD_MEDIA_MARKER) != std::string::npos) {
            *err = err_bad(field, std::string("contains \"") + RAD_MEDIA_MARKER +
                                        "\": it names a picture this request did not upload");
            return RAD_E_INVAL;
        }
        std::string text = r.background == "transparent" && !info.tmpl_transparent.empty()
                               ? replace_all(info.tmpl_transparent, "{prompt}", prompt)
                               : prompt;
        std::string tmpl = edit ? info.tmpl_edit : info.tmpl_text;
        if (edit) {
            std::string imgs;
            for (size_t i = 0; i < items.size(); ++i) {
                if (i) imgs += info.tmpl_image_sep;
                imgs += replace_all(replace_all(info.tmpl_image, "{n}", std::to_string(i + 1)),
                                    "{image}", RAD_MEDIA_MARKER);
            }
            tmpl = replace_all(tmpl, "{images}", imgs);
        }
        const std::string rendered = replace_all(tmpl, "{prompt}", text);
        /* Tokenised around the markers, each marker replaced by its picture's token run: the
         * chat path's tokenize_with_media, with the pictures already processed. */
        auto pm = std::make_shared<mm::PromptMedia>();
        size_t pos = 0, mi = 0;
        for (;;) {
            const size_t at = rendered.find(RAD_MEDIA_MARKER, pos);
            const std::string seg = rendered.substr(pos, at == std::string::npos ? std::string::npos
                                                                                 : at - pos);
            if (!seg.empty()) {
                auto ids = deps_.tok->encode(seg, false, /*parse_special=*/true);
                out->tokens.insert(out->tokens.end(), ids.begin(), ids.end());
            }
            if (at == std::string::npos) break;
            if (mi >= items.size()) {
                /* Unreachable for any request: the prompt text is refused above, so only a model
                 * template that spells the marker past its pictures could reach it. Belt for the
                 * day one does. */
                *err = err_internal("the render template spells the media marker more times "
                                    "than the request has pictures");
                return RAD_E_STATE;
            }
            mm::Placed pl;
            pl.item = items[mi++];
            pl.tok = (int32_t)out->tokens.size();
            out->tokens.insert(out->tokens.end(), pl.item->expand.begin(), pl.item->expand.end());
            pm->items.push_back(std::move(pl));
            pos = at + std::strlen(RAD_MEDIA_MARKER);
        }
        if (!pm->items.empty()) {
            pm->layout();
            out->media = std::move(pm);
        }
        /* The fixed turn the generator drops; the prompt must start with it. */
        const auto drop = deps_.tok->encode(info.drop_prefix, false, true);
        if (drop.size() > out->tokens.size() ||
            !std::equal(drop.begin(), drop.end(), out->tokens.begin())) {
            /* The model's own templates disagree; nothing the request did. */
            *err = err_internal("the prompt does not start with the model's fixed turn");
            return RAD_E_STATE;
        }
        out->n_drop = (int32_t)drop.size();
        /* The reference tokenizer's minimum length: an empty prompt is padding the model reads. */
        while ((int64_t)out->tokens.size() - out->n_drop < info.min_tokens)
            out->tokens.push_back(info.pad_token);
        if (info.aux_tokens) {
            if (deps_.images->encode_aux(prompt, &out->aux) < 0) {
                *err = err_internal("the prompt could not be read by the model's second "
                                    "tokenizer");
                return RAD_E_STATE;
            }
            if ((int64_t)out->aux.size() > info.aux_max_tokens) {
                *err = err_bad("prompt", "the prompt is " + std::to_string(out->aux.size()) +
                                             " tokens to this model's second tokenizer, which "
                                             "reads at most " +
                                             std::to_string(info.aux_max_tokens));
                return RAD_E_INVAL;
            }
        }
        /* A prompt read in windows: runs of at most chunk_tokens after the prefix, each between
         * its markers and padded to the window. */
        if (info.chunk_tokens > 0) {
            const size_t W = (size_t)info.chunk_tokens;
            std::vector<int32_t> win(out->tokens.begin(), out->tokens.begin() + out->n_drop);
            const size_t n_body = out->tokens.size() - (size_t)out->n_drop;
            size_t at = 0;
            do {
                const size_t take = std::min(W, n_body - at);
                win.push_back(info.chunk_bos);
                win.insert(win.end(), out->tokens.begin() + out->n_drop + (std::ptrdiff_t)at,
                           out->tokens.begin() + out->n_drop + (std::ptrdiff_t)(at + take));
                win.push_back(info.chunk_eos);
                win.resize(win.size() + (W - take), info.chunk_pad);
                at += take;
            } while (at < n_body);
            out->tokens = std::move(win);
        }
        if ((int64_t)out->tokens.size() > info.max_cond_tokens) {
            *err = err_bad("prompt", "the prompt is " + std::to_string(out->tokens.size()) +
                                         " tokens with its pictures; this deployment conditions on "
                                         "at most " + std::to_string(info.max_cond_tokens));
            return RAD_E_INVAL;
        }
        return RAD_OK;
    };
    {
        ApiError err;
        if (!info.external_auxiliary && render(r.prompt, "prompt", &g->pos, &err) < 0) return error_response(err, req.peer);
        if (!info.external_auxiliary && r.has_neg && render(r.negative, "negative_prompt", &g->neg, &err) < 0)
            return error_response(err, req.peer);
    }

    if (experiment) {
        std::string why;
        const int status = deps_.images->prepare_experiment(*g, &why);
        if (status < 0) {
            if (status == RAD_E_UNSUPPORTED)
                return error_response(err_not_implemented(why), req.peer);
            ApiError e = err_bad(status == RAD_E_STATE ? "checkpoint_b64" : "settings", why);
            if (status == RAD_E_STATE) e.status = 409;
            return error_response(e, req.peer);
        }
        if (experiment->job->action == gen::ExperimentAction::NoisePreview) return experiment_response();
    }

    auto admission = std::make_shared<ImageAdmissionHold>();
    if (auto no = admit(1, req.peer, ApiShape::OpenAI, "n", false, &req)) return *no;
    admission->counts = admissions_;
    g->admission_hold = admission;

    if (req.peer_gone()) return HttpResponse::text(499, "client closed request\n");
    /* ---- the adapters' slot, held until the driver retires the request */
    std::string lora_note;
    if (!loras.empty() && (!experiment || experiment->job->action != gen::ExperimentAction::Initial)) {
        std::string why;
        const int s = opt_.gen_lora_acquire(loras, &g->lora_slot, &g->lora_hold, &lora_note, &why);
        if (s < 0) {
            ApiError e = err_bad("loras", why);
            if (s == RAD_E_NOTFOUND) { e.status = 404; e.type = "not_found_error"; }
            else if (s != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
            return error_response(e, req.peer);
        }
    }

    if (req.peer_gone()) return HttpResponse::text(499, "client closed request\n");
    /* ---- admitted and queued */
    std::shared_ptr<gen::Ticket> ticket = g->ticket;
    {
        std::string why;
        const int s = deps_.images->submit(std::move(g), &why);
        if (s < 0) {
            ApiError e = err_bad("", why.empty() ? std::string(rad_strerror(s)) : why);
            if (s != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
            return error_response(e, req.peer);
        }
    }
    std::string lora_s;
    for (const auto& [n, w] : loras) lora_s += (lora_s.empty() ? " loras=" : ",") + n + fmt(":%g", w);
    if (r.sampler_switch_step)
        RAD_INFO("images: sampler=euler_dpmpp_2m switch_step=%d total_steps=%d history=reset noise=carry",
                 r.sampler_switch_step, r.steps > 0 ? r.steps : (int)info.default_steps);
    RAD_INFO("images: %s %dx%d n=%d steps=%d seed=%llu%s%s%s%s", edit ? "edit" : "generation", r.w,
             r.h, r.n, r.steps, (unsigned long long)r.seed, r.has_neg ? " guided" : "",
             r.has_mask ? " masked" : "", r.stream ? " streamed" : "", lora_s.c_str());

    /* ---- one finished picture to a file */
    const std::string size_s = std::to_string(r.w) + "x" + std::to_string(r.h);
    const bool flatten = r.format == "jpeg" || r.background == "opaque";
    const std::string fmt = r.format;
    const int32_t comp = r.compression;
    auto encode = [fmt, comp, keep_px, src_px, flatten](gen::Image& im, std::string* b64,
                                                        std::string* why) -> int {
        std::vector<uint8_t>& px = im.px;
        const size_t ch = (size_t)im.ch;
        if (!keep_px.empty() && !im.preview)
            for (size_t i = 0; i < keep_px.size(); ++i)
                if (keep_px[i]) std::memcpy(&px[i * ch], &src_px[i * 4], ch);
        std::vector<uint8_t> file;
        int s;
        if (ch == 3) {
            s = mm::encode_image(px.data(), im.w, im.h, 3, fmt, comp, &file, why);
        } else if (flatten) {
            const std::vector<uint8_t> rgb = on_white(px, im.w, im.h);
            s = mm::encode_image(rgb.data(), im.w, im.h, 3, fmt, comp, &file, why);
        } else {
            s = mm::encode_image(px.data(), im.w, im.h, 4, fmt, comp, &file, why);
        }
        if (s < 0) return s;
        *b64 = base64_encode(file.data(), file.size());
        return RAD_OK;
    };
    const std::string bg_out = flatten ? "opaque" : "transparent";
    /* The pictures' share of the input: their token runs, in every branch that carries them. */
    int64_t image_tok = 0;
    for (const auto& it : items) image_tok += (int64_t)it->expand.size();
    if (r.has_neg) image_tok *= 2;
    auto usage = [ticket, image_tok]() {
        json u;
        const int64_t in = ticket->in_tokens, out = ticket->out_tokens;
        u["total_tokens"] = in + out;
        u["input_tokens"] = in;
        u["output_tokens"] = out;
        u["input_tokens_details"] = json{ { "text_tokens", in - image_tok },
                                          { "image_tokens", image_tok } };
        return u;
    };
    auto branching = [ticket, prefix_seed=r.seed, percent=r.branch_at_percent]() {
        return json{{"prefix_seed",prefix_seed},{"requested_percent",percent},
                    {"shared_steps",ticket->shared_steps},{"total_steps",ticket->steps},
                    {"effective_percent",ticket->steps > 0 ? 100.0 * ticket->shared_steps / ticket->steps : 0.0},
                    {"denoiser_evaluations",ticket->denoiser_evaluations.load()}};
    };
    const int64_t created = (int64_t)std::time(nullptr);

    if (!r.stream) {
        std::vector<gen::Image> done;
        for (;;) {
            gen::Image im;
            bool to = false;
            if (ticket->next(&im, 20, &to)) {
                if (!im.preview) done.push_back(std::move(im));
                continue;
            }
            if (!to) break;
            if (req.peer_gone()) {
                ticket->cancel.store(true);
                metrics_.observe_http(499);
                return HttpResponse::text(499, "client closed request\n");
            }
            if (stopping_.load()) {
                ticket->cancel.store(true);
                return error_response(err_overloaded("the server is shutting down"), req.peer);
            }
        }
        admission.reset();
        if (ticket->status() < 0 || (!experiment && (int32_t)done.size() !=
            (flow && flow->direction == gen::FlowDirection::Invert ? 0 : r.n * r.variations))) {
            /* RAD_E_INVAL is the driver's admission refusal (a request this deployment can never
             * serve, e.g. conditioning longer than the cache), so a 400; anything else failed
             * while running. */
            ApiError e;
            const bool client = ticket->status() == RAD_E_INVAL;
            e.status = client ? 400 : 500;
            e.type = client ? "invalid_request_error" : "server_error";
            e.message = ticket->why().empty() ? "the image generator failed" : ticket->why();
            return error_response(e, req.peer);
        }
        if (experiment) return experiment_response();
        if (ticket->t_submit_ns > 0 && ticket->t_cond_ns >= ticket->t_submit_ns &&
            ticket->t_denoised_ns >= ticket->t_cond_ns && ticket->t_done_ns >= ticket->t_denoised_ns) {
            RAD_INFO("image timing: size=%dx%d steps=%d seed=%llu prepare_and_queue_ms=%.3f "
                     "denoise_ms=%.3f decode_and_finish_ms=%.3f driver_total_ms=%.3f",
                     r.w, r.h, r.steps, (unsigned long long)r.seed,
                     double(ticket->t_cond_ns - ticket->t_submit_ns) / 1e6,
                     double(ticket->t_denoised_ns - ticket->t_cond_ns) / 1e6,
                     double(ticket->t_done_ns - ticket->t_denoised_ns) / 1e6,
                     double(ticket->t_done_ns - ticket->t_submit_ns) / 1e6);
        }
        std::sort(done.begin(), done.end(),
                  [](const gen::Image& a, const gen::Image& b) { return a.index < b.index; });
        json out;
        out["created"] = created;
        json data = json::array();
        for (gen::Image& im : done) {
            std::string b64, why;
            if (encode(im, &b64, &why) < 0) {
                ApiError e;
                e.status = 500;
                e.type = "server_error";
                e.message = "the picture could not be encoded: " + why;
                return error_response(e, req.peer);
            }
            data.push_back(json{ { "b64_json", std::move(b64) }, { "revised_prompt", r.prompt },
                                 { "seed", im.seed } });
        }
        if (flow) {
            std::vector<uint8_t> bytes(flow->output.size() * 2);
            for (size_t i = 0; i < flow->output.size(); ++i) {
                bytes[2*i] = uint8_t(flow->output[i]);
                bytes[2*i+1] = uint8_t(flow->output[i] >> 8);
            }
            out["experimental_flow"] = {{"bf16_le", base64_encode(bytes.data(), bytes.size())},
                {"shape", {r.h / 16, r.w / 16, 64}}, {"sigmas", flow->sigmas},
                {"evaluations", ticket->denoiser_evaluations.load()}};
        }
        out["data"] = std::move(data);
        out["background"] = bg_out;
        out["output_format"] = r.format;
        out["quality"] = r.quality;
        /* The pictures' own size: a decoder with 2x upscaling built in returns twice the request's. */
        out["size"] = done.empty() ? size_s : std::to_string(done.front().w) + "x" + std::to_string(done.front().h);
        out["usage"] = usage();
        if (r.variations > 1) out["branching"] = branching();
        metrics_.observe_http(200);
        return HttpResponse::json_body(200, json_dump(out));
    }

    /* ---- streamed: partial images as previews arrive, one completed event per image */
    HttpResponse res;
    res.status = 200;
    res.content_type = "text/event-stream";
    res.set_header("Cache-Control", "no-cache");
    const std::string kind = edit ? "image_edit" : "image_generation";
    auto finished = std::make_shared<bool>(false);
    const std::string quality = r.quality;
    res.next = [this, ticket, kind, encode, created, size_s, bg_out, fmt, quality, usage, branching, variants=r.variations,
                finished](std::string& chunk) mutable -> bool {
        if (*finished) return false;
        gen::Image im;
        bool to = false;
        if (ticket->next(&im, 20, &to)) {
            std::string b64, why;
            json ev;
            if (encode(im, &b64, &why) < 0) {
                ev["type"] = "error";
                ev["error"] = json{ { "message", "the picture could not be encoded: " + why } };
            } else {
                ev["type"] = kind + (im.preview ? ".partial_image" : ".completed");
                ev["b64_json"] = std::move(b64);
                ev["created_at"] = created;
                ev["size"] = im.preview ? size_s : std::to_string(im.w) + "x" + std::to_string(im.h);
                ev["quality"] = quality;
                ev["background"] = bg_out;
                ev["output_format"] = fmt;
                ev["index"] = im.index;
                if (im.preview) ev["partial_image_index"] = im.preview_no;
                else { ev["usage"] = usage(); ev["seed"] = im.seed;
                    if (variants > 1) ev["branching"] = branching(); }
            }
            chunk = "event: " + ev["type"].get<std::string>() + "\ndata: " + json_dump(ev) + "\n\n";
            return true;
        }
        if (to) { chunk.clear(); return !stopping_.load(); }
        *finished = true;
        if (ticket->status() < 0) {
            json ev;
            ev["type"] = "error";
            ev["error"] = json{ { "message", ticket->why() },
                                { "type", ticket->status() == RAD_E_INVAL ? "invalid_request_error"
                                                                          : "server_error" } };
            chunk = "event: error\ndata: " + json_dump(ev) + "\n\n";
            return true;
        }
        chunk.clear();
        return false;
    };
    res.on_close = [ticket, admission = std::move(admission)](bool ok) mutable {
        if (!ok || !ticket->finished()) ticket->cancel.store(true);
        admission.reset();
    };
    metrics_.observe_http(200);
    return res;
}

}  /* namespace server */
}  /* namespace rad */
