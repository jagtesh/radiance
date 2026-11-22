#include "qwen_pipeline.h"
#include "mm/imaging.h"
#include "rad_plugin.h"
#include "util/simd.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <set>
#include <stdexcept>

namespace rad::gen::qwen {
namespace {
using json = nlohmann::json;
constexpr uint64_t kMaxPixels = 1536ull * 1536;
constexpr size_t kSettingsBytes = 65536;
[[noreturn]] void bad(const std::string& why) { throw std::invalid_argument("qwen: " + why); }
void keys(const json& j, std::initializer_list<const char*> allowed) {
    if (!j.is_object()) bad("configuration must be an object");
    for (auto it = j.begin(); it != j.end(); ++it) {
        bool known = false;
        for (auto key : allowed) known |= it.key() == key;
        if (!known) bad("unknown configuration field: " + it.key());
    }
}
int64_t integer(const json& j, int64_t low, int64_t high, const char* field) {
    if (!j.is_number_integer() || (j.is_number_unsigned() && j.get<uint64_t>() > uint64_t(high)))
        bad(std::string(field) + " must be an integer in range");
    const auto v = j.get<int64_t>();
    if (v < low || v > high) bad(std::string(field) + " is out of range");
    return v;
}
std::string string(const json& j, const char* field) {
    if (!j.contains(field) || !j.at(field).is_string() || j.at(field).get_ref<const std::string&>().empty())
        bad(std::string("missing/non-string configuration field: ") + field);
    return j.at(field).get<std::string>();
}
void canvas_ok(Canvas c, int multiple = 32) {
    if (c.width < 32 || c.height < 32 || c.width > 16384 || c.height > 16384 ||
        c.width % multiple || c.height % multiple || uint64_t(c.width) * c.height > kMaxPixels)
        bad("canvas must use multiples of 32 and fit the image pixel budget");
}
int32_t round_even(double x) {
    const auto a = int32_t(std::floor(x));
    const double f = x - a;
    return a + (f > 0.5 || (f == 0.5 && (a & 1)));
}
void cancelled(const std::atomic<bool>& cancel) {
    if (cancel.load()) throw std::runtime_error("qwen: cancelled");
}
size_t float_width(const Tensor& t) {
    if (t.dtype == "F32") return 4;
    if (t.dtype == "BF16" || t.dtype == "F16") return 2;
    bad("auxiliary tensor must be F32, F16 or BF16");
}
void storage_ok(const Tensor& t) {
    uint64_t bytes = float_width(t);
    for (uint64_t d : t.shape) {
        if (!d || d > (256ull << 20) / bytes) bad("invalid auxiliary tensor dimensions");
        bytes *= d;
    }
    if (bytes != t.data.size()) bad("auxiliary tensor storage does not match shape");
}
void latent_ok(const Tensor& t, Canvas c) {
    const auto actual = latent_canvas(t);
    if (actual.width != c.width || actual.height != c.height)
        bad("VAE latent must be BCHW or BC1HW at 64 channels and 16x compression");
    storage_ok(t);
}
uint32_t dtype_code(const Tensor& t) {
    return t.dtype == "F32" ? RAD_F32 : t.dtype == "BF16" ? RAD_BF16 : t.dtype == "F16" ? RAD_F16 : 0;
}
float value(const Tensor& t, size_t i) {
    if (t.dtype == "F32") {
        float f;
        std::memcpy(&f, t.data.data() + 4 * i, 4);
        return f;
    }
    uint16_t h;
    std::memcpy(&h, t.data.data() + 2 * i, 2);
    return t.dtype == "BF16" ? rad_bf16_to_f32(h) : rad_f16_to_f32(h);
}
provider::HttpSettings endpoint(const json& j, provider::HttpSettings defaults, bool vae) {
    if (vae) keys(j, {"provider", "origin", "path", "expected_sha256"});
    else keys(j, {"provider", "origin", "path"});
    if (string(j, "provider") != "remote") bad("only explicit remote HTTP auxiliaries are supported");
    defaults.origin = string(j, "origin");
    defaults.path = string(j, "path");
    if (defaults.origin.rfind("http://", 0) != 0 || defaults.origin.find_first_of("\r\n?#@") != std::string::npos ||
        defaults.origin.find('/', 7) != std::string::npos || defaults.origin.size() <= 7 ||
        defaults.path[0] != '/' || defaults.path.find_first_of("\r\n?#") != std::string::npos)
        bad("auxiliary origin/path must be an explicit HTTP origin and absolute path");
    return defaults;
}
}

namespace {
json parse_settings_document(const std::string& text) {
    if (text.size() > kSettingsBytes) bad("adapter configuration exceeds 64 KiB");
    std::vector<std::set<std::string>> seen;
    auto cb = [&](int depth, json::parse_event_t event, json& v) {
        if (depth > 16) bad("adapter configuration is too deeply nested");
        if (event == json::parse_event_t::object_start) seen.emplace_back();
        else if (event == json::parse_event_t::key && !seen.back().insert(v.get<std::string>()).second)
            bad("duplicate configuration field: " + v.get<std::string>());
        else if (event == json::parse_event_t::object_end) seen.pop_back();
        return true;
    };
    json j;
    try { j = json::parse(text, cb); }
    catch (const json::exception& e) { bad(std::string("invalid adapter configuration: ") + e.what()); }
    return j;
}
std::string read_settings_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) bad("cannot open adapter configuration: " + path.string());
    std::string text(kSettingsBytes + 1, '\0');
    f.read(text.data(), text.size());
    if (f.bad()) bad("cannot read adapter configuration: " + path.string());
    text.resize(size_t(f.gcount()));
    return text;
}
}

Settings parse_settings(const std::string& text) {
    const json j = parse_settings_document(text);
    keys(j, {"schema_version", "adapters", "transport", "reference_images", "macpro", "identity_edit", "lora_profiles", "default_lora_profile"});
    if (!j.contains("schema_version") || integer(j.at("schema_version"), 1, 1, "schema_version") != 1)
        bad("adapter schema_version must be 1");
    provider::HttpSettings http;
    if (j.contains("transport")) {
        const auto& t = j.at("transport");
        keys(t, {"connect_ms", "operation_ms", "idle_ms", "payload_bytes", "header_bytes", "api_key_env"});
        if (t.contains("api_key_env")) {
            http.api_key_env = string(t, "api_key_env");
            if (http.api_key_env.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos ||
                http.api_key_env.find_first_of("0123456789") == 0)
                bad("api_key_env must name an environment variable");
        }
        auto set = [&](const char* key, int64_t def, int64_t low, int64_t high) {
            return t.contains(key) ? integer(t.at(key), low, high, key) : def;
        };
        http.connect_ms = set("connect_ms", http.connect_ms, 1, 3600000);
        http.operation_ms = set("operation_ms", http.operation_ms, 1, 3600000);
        http.idle_ms = set("idle_ms", http.idle_ms, 1, 3600000);
        http.limits.payload_bytes = set("payload_bytes", http.limits.payload_bytes, 1024, 256ll << 20);
        http.limits.header_bytes = set("header_bytes", http.limits.header_bytes, 128, 1ll << 20);
        if (http.limits.header_bytes > http.limits.payload_bytes) bad("header budget exceeds payload budget");
    }
    if (!j.contains("adapters")) bad("missing adapters");
    const auto& a = j.at("adapters");
    keys(a, {"conditioning", "vae"});
    if (!a.contains("conditioning") || !a.contains("vae")) bad("conditioning and VAE adapters are required");
    Settings out;
    if (j.contains("identity_edit")) {
        const auto& edit = j.at("identity_edit");
        keys(edit, {"required_lora", "default_loras", "default_lora_profile", "reference_position"});
        if (edit.contains("default_lora_profile"))
            out.identity_default_lora_profile = string(edit, "default_lora_profile");
        if (edit.contains("reference_position")) {
            const auto position = string(edit, "reference_position");
            if (position != "aligned" && position != "beside") bad("identity reference_position must be aligned or beside");
            out.identity_reference_beside = position == "beside";
        }
        auto adapter = [&](const json& v) {
            keys(v, {"name", "weight"});
            const auto name = string(v, "name");
            if (!v.contains("weight") || !v.at("weight").is_number()) bad("LoRA weight must be a number");
            const double weight = v.at("weight").get<double>();
            if (!std::isfinite(weight) || weight == 0 || std::abs(weight) > 16)
                bad("LoRA weight must be nonzero and within [-16, 16]");
            return std::make_pair(name, weight);
        };
        if (!edit.contains("required_lora")) bad("identity_edit requires required_lora");
        out.identity_required_lora = adapter(edit.at("required_lora"));
        if (edit.contains("default_loras")) {
            const auto& defaults = edit.at("default_loras");
            if (!defaults.is_array() || defaults.size() > 15) bad("identity default_loras must be an array of at most 15 entries");
            std::set<std::string> names;
            for (const auto& v : defaults) {
                auto entry = adapter(v);
                if (!names.insert(entry.first).second) bad("duplicate identity default LoRA");
                if (entry.first == out.identity_required_lora.first && entry.second != out.identity_required_lora.second)
                    bad("identity default conflicts with required LoRA weight");
                out.identity_default_loras.push_back(std::move(entry));
            }
        }
    }
    if (j.contains("lora_profiles")) {
        const auto& profiles=j.at("lora_profiles");
        if (!profiles.is_object() || profiles.size()>32) bad("lora_profiles must be an object with at most 32 profiles");
        for (auto it=profiles.begin(); it!=profiles.end(); ++it) {
            if (it.key().empty() || !it.value().is_array() || it.value().size()>15)
                bad("LoRA profiles need a name and at most 15 adapters");
            std::set<std::string> names;
            auto& stack=out.lora_profiles[it.key()];
            for (const auto& v:it.value()) {
                keys(v,{"name","weight"});
                const auto name=string(v,"name");
                if (!v.contains("weight") || !v.at("weight").is_number()) bad("LoRA weight must be a number");
                const double weight=v.at("weight").get<double>();
                if (!std::isfinite(weight) || weight==0 || std::abs(weight)>16 || !names.insert(name).second)
                    bad("LoRA profile weights must be nonzero within [-16,16] with no duplicate adapters");
                if (name==out.identity_required_lora.first && weight!=out.identity_required_lora.second)
                    bad("LoRA profile conflicts with required identity strength");
                stack.emplace_back(name,weight);
            }
        }
    }
    if (j.contains("default_lora_profile")) {
        out.default_lora_profile=string(j,"default_lora_profile");
        /* Profiles written here are checked here; lora.conf's are checked by the engine against it. */
        if (!out.lora_profiles.empty() && !out.lora_profiles.count(out.default_lora_profile))
            bad("unknown default_lora_profile");
    }
    out.conditioning = endpoint(a.at("conditioning"), http, false);
    out.vae.http = endpoint(a.at("vae"), http, true);
    out.vae.expected_sha256 = string(a.at("vae"), "expected_sha256");
    if (out.vae.expected_sha256.size() != 64 ||
        out.vae.expected_sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
        bad("VAE expected_sha256 must be a lowercase SHA256");
    if (j.contains("reference_images")) {
        const auto& r = j.at("reference_images");
        keys(r, {"resolution", "max_count"});
        if (r.contains("resolution")) out.reference_resolution = integer(r.at("resolution"), 32, 1536, "resolution");
        if (r.contains("max_count")) out.max_references = integer(r.at("max_count"), 1, 16, "max_count");
    }
    if (!out.identity_default_lora_profile.empty() && !out.lora_profiles.empty() &&
        !out.lora_profiles.count(out.identity_default_lora_profile))
        bad("unknown identity default_lora_profile");
    return out;
}

Settings load_settings(const std::string& path) {
    auto j = parse_settings_document(read_settings_file(path));
    if (!j.is_object()) bad("configuration must be an object");
    if (j.contains("lora_profiles_file"))
        bad("lora_profiles_file is gone: the profiles are in lora.conf (radiance.conf's lora-conf)");
    return parse_settings(j.dump());
}

Settings settings_from_config(const Config& cfg) {
    /* URL -> origin and path, checked by parse_settings like the rest. */
    auto endpoint = [](const std::string& url, const char* option) {
        const size_t slash = url.rfind("http://", 0) == 0 ? url.find('/', 7) : std::string::npos;
        if (slash == std::string::npos) bad(std::string(option) + " must be http://HOST:PORT/PATH");
        return json{{"provider", "remote"}, {"origin", url.substr(0, slash)}, {"path", url.substr(slash)}};
    };
    if (cfg.image_vae_url.empty() || cfg.image_vae_sha256.empty())
        bad("--image-encoder-url needs --image-vae-url and --image-vae-sha256");
    json j{{"schema_version", 1}};
    j["adapters"]["conditioning"] = endpoint(cfg.image_encoder_url, "--image-encoder-url");
    j["adapters"]["vae"] = endpoint(cfg.image_vae_url, "--image-vae-url");
    j["adapters"]["vae"]["expected_sha256"] = cfg.image_vae_sha256;
    if (!cfg.image_lora_profile.empty()) j["default_lora_profile"] = cfg.image_lora_profile;
    if (!cfg.image_edit_lora.empty()) {
        /* NAME:STRENGTH, the strength 1 when left out. */
        const size_t colon = cfg.image_edit_lora.rfind(':');
        double weight = 1;
        if (colon != std::string::npos) {
            char* end = nullptr;
            weight = std::strtod(cfg.image_edit_lora.c_str() + colon + 1, &end);
            if (end == cfg.image_edit_lora.c_str() + colon + 1 || *end) bad("--image-edit-lora is NAME or NAME:STRENGTH");
        }
        j["identity_edit"]["required_lora"] = {{"name", cfg.image_edit_lora.substr(0, colon)}, {"weight", weight}};
        if (!cfg.image_edit_lora_profile.empty()) j["identity_edit"]["default_lora_profile"] = cfg.image_edit_lora_profile;
        j["identity_edit"]["reference_position"] = cfg.image_edit_reference_beside ? "beside" : "aligned";
    } else if (!cfg.image_edit_lora_profile.empty() || cfg.image_edit_reference_beside) {
        bad("--image-edit-lora-profile and --image-edit-reference need --image-edit-lora");
    }
    return parse_settings(j.dump());
}

Canvas reference_canvas(int32_t width, int32_t height, double resolution) {
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384 ||
        !std::isfinite(resolution) || resolution < 32 || resolution > 1536)
        bad("invalid reference geometry/resolution");
    Canvas c{std::max(32, round_even(std::sqrt(resolution * resolution * width / height) / 32) * 32),
             std::max(32, round_even(std::sqrt(resolution * resolution * height / width) / 32) * 32)};
    canvas_ok(c);
    return c;
}

Tensor prepare_reference(const mm::Frame& input, Canvas c, bool pil_center) {
    canvas_ok(c);
    if (input.w <= 0 || input.h <= 0 || uint64_t(input.w) * input.h > 16ull * 1024 * 1024 ||
        input.rgb.size() != uint64_t(input.w) * input.h * 3)
        bad("invalid source RGB image");
    const double scale = std::min(double(c.width) / input.w, double(c.height) / input.h);
    const int w = std::clamp(round_even(input.w * scale), 1, c.width);
    const int h = std::clamp(round_even(input.h * scale), 1, c.height);
    mm::Frame resized;
    if (w == input.w && h == input.h) resized = input;
    else mm::resize_lanczos_rgb(input, w, h, &resized);
    Tensor out{"F32", {1, uint64_t(c.height), uint64_t(c.width), 3},
               std::vector<uint8_t>(size_t(c.width) * c.height * 3 * 4, 0)};
    const int left = pil_center ? round_even((c.width - w) / 2.0) : (c.width - w) / 2;
    const int top = pil_center ? round_even((c.height - h) / 2.0) : (c.height - h) / 2;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int k = 0; k < 3; ++k) {
                const float v = resized.rgb[(size_t(y) * w + x) * 3 + k] / 255.0f;
                const size_t at = ((size_t(y + top) * c.width + x + left) * 3 + k) * 4;
                std::memcpy(out.data.data() + at, &v, 4);
            }
    return out;
}

AuxiliaryPipeline::AuxiliaryPipeline(Settings s)
    : AuxiliaryPipeline(s, remote_conditioning(s.conditioning), remote_vae(s.vae)) {}
AuxiliaryPipeline::AuxiliaryPipeline(Settings s, std::unique_ptr<ConditioningAdapter> c,
                                   std::unique_ptr<VaeAdapter> v)
    : settings_(std::move(s)), conditioning_(std::move(c)), vae_(std::move(v)) {
    if (!conditioning_ || !vae_) bad("both auxiliary implementations are required");
    if (settings_.max_references < 1 || settings_.max_references > 16 ||
        settings_.reference_resolution < 32 || settings_.reference_resolution > 1536)
        bad("invalid reference settings");
}

Prepared AuxiliaryPipeline::prepare(const std::string& prompt, const std::string& negative,
                                   const std::vector<mm::Frame>& references, std::optional<Canvas> canvas,
                                   bool encode_negative, const std::atomic<bool>& cancel) {
    cancelled(cancel);
    if (prompt.size() > 80000 || negative.size() > 80000) bad("conditioning prompt exceeds text budget");
    if (references.size() > size_t(settings_.max_references)) bad("too many reference images");
    if (canvas) {
        canvas_ok(*canvas,references.empty() ? 16 : 32);
        if (canvas->width > 1536 || canvas->height > 1536) bad("explicit canvas exceeds 1536 per side");
    }
    Prepared out;
    out.canvas = canvas.value_or(Canvas{1024, 1024});
    ConditioningInput in;
    in.positive = prompt;
    in.negative = negative;
    in.encode_negative = encode_negative;
    in.reference_latents = !references.empty();
    const double resolution = canvas ? std::sqrt(double(canvas->width) * canvas->height)
                                     : settings_.reference_resolution;
    // Complete cheap validation/preparation before invoking any remote inference.
    uint64_t image_bytes = 0;
    std::vector<Canvas> geometries;
    for (size_t i = 0; i < references.size(); ++i) {
        const auto& r = references[i];
        const Canvas c = (i == 0 && canvas) ? *canvas : reference_canvas(r.w, r.h, resolution);
        const uint64_t bytes = uint64_t(c.width) * c.height * 3 * 4;
        // Leave room for prompts/tensor descriptors in the shared wire envelope.
        const auto budget = settings_.conditioning.limits.payload_bytes;
        if (budget < 65536 || bytes > budget - 65536 || image_bytes > budget - 65536 - bytes)
            bad("prepared references exceed conditioning payload budget");
        image_bytes += bytes;
        geometries.push_back(c);
    }
    for (size_t i = 0; i < references.size(); ++i) {
        cancelled(cancel);
        const auto& r = references[i];
        const Canvas c = geometries[i];
        in.images.push_back(prepare_reference(r, c, i == 0 && canvas.has_value()));
        if (i == 0) out.canvas = c;
    }
    if (encode_locally_) out.reference_images = in.images;
    else for (const auto& image : in.images) {
        cancelled(cancel);
        auto latent = vae_->encode(image, cancel);
        cancelled(cancel);
        latent_ok(latent, Canvas{int32_t(image.shape[2]), int32_t(image.shape[1])});
        out.reference_latents.push_back(std::move(latent));
    }
    cancelled(cancel);
    out.conditioning = conditioning_->encode(in, cancel);
    cancelled(cancel);
    const uint64_t h = out.canvas.height / 16, w = out.canvas.width / 16;
    out.initial_latent = Tensor{"F32", {1, 64, h, w}, std::vector<uint8_t>(64 * h * w * 4, 0)};
    return out;
}

mm::FrameRGBA AuxiliaryPipeline::decode(const Tensor& latent, const std::atomic<bool>& cancel) {
    cancelled(cancel);
    Canvas c = latent_canvas(latent);
    canvas_ok(c,16);
    latent_ok(latent, c);
    auto decoded = vae_->decode(latent, cancel);
    cancelled(cancel);
    if (decoded.shape.size() != 4 || decoded.shape[0] != 1 ||
        decoded.shape[1] != uint64_t(c.height) || decoded.shape[2] != uint64_t(c.width) ||
        (decoded.shape[3] != 3 && decoded.shape[3] != 4)) bad("invalid decoded BHWC pixels");
    storage_ok(decoded);
    mm::FrameRGBA out{c.width, c.height, std::vector<uint8_t>(size_t(c.width) * c.height * 4)};
    if (simd::unit_to_rgba8(dtype_code(decoded), decoded.data.data(), int64_t(c.width) * c.height,
                            int(decoded.shape[3]), out.rgba.data()))
        return out;
    /* A nonfinite value: the scalar loop below reports it. */
    for (size_t i = 0; i < size_t(c.width) * c.height; ++i)
        for (size_t k = 0; k < 4; ++k) {
            float v = k >= decoded.shape[3] ? 1.0f : value(decoded, i * decoded.shape[3] + k);
            if (!std::isfinite(v)) bad("VAE returned nonfinite pixels");
            // Match Python png_base64: clip, then truncate (not round) to uint8.
            out.rgba[i * 4 + k] = uint8_t(std::clamp(v * 255.0f, 0.0f, 255.0f));
        }
    return out;
}

ConditioningRows conditioning_rows(const Prepared& in, const char* branch, int64_t max_rows) {
    const auto& m = in.conditioning;
    const auto tensor_name = std::string(branch) + ".cond";
    const auto it = m.tensors.find(tensor_name);
    if (!m.metadata.contains(branch) || !m.metadata.at(branch).is_object() || it == m.tensors.end())
        bad("missing external conditioning branch");
    const auto& t = it->second;
    if (t.shape.size() != 3 || t.shape[0] != 1 || t.shape[1] < 1 ||
        t.shape[1] > uint64_t(std::max<int64_t>(0, max_rows)) || t.shape[2] != 4096)
        bad("external conditioning must be [1,T,4096] within the pass bound");
    storage_ok(t);
    const auto& extra = m.metadata.at(branch);
    // The production encoder removes all-true masks. A nontrivial mask needs
    // explicit masked-prefix support; silently discarding one changes attention.
    if (extra.contains("attention_mask") || m.tensors.count(std::string(branch) + ".attention_mask"))
        bad("masked external conditioning is not supported by the block-causal driver");
    ConditioningRows out;
    out.count = int64_t(t.shape[1]);
    out.width = int64_t(t.shape[2]);
    std::vector<int32_t> slots;
    if (extra.contains("image_slots")) {
        if (!extra.at("image_slots").is_array()) bad("image_slots must be an ordered array");
        for (const auto& slot : extra.at("image_slots"))
            slots.push_back(int32_t(integer(slot, 0, out.count, "image_slots")));
    }
    std::vector<std::pair<int32_t,int32_t>> grids;
    for (const auto& ref : in.reference_latents) {
        const auto canvas = latent_canvas(ref);
        grids.emplace_back(canvas.height / 16,canvas.width / 16);
    }
    /* Pictures the engine encodes itself: the same grids, from the prepared pixels [1,H,W,3]. */
    for (const auto& image : in.reference_images) {
        if (image.shape.size() != 4 || image.shape[1] % 16 || image.shape[2] % 16)
            bad("prepared reference picture is not on the latent grid");
        grids.emplace_back(int32_t(image.shape[1] / 16), int32_t(image.shape[2] / 16));
    }
    std::string why;
    if (build_embedded_layout(out.count, slots, grids, max_rows, &out.layout, &why) < 0) bad(why);
    out.bf16.resize(size_t(out.count * out.width));
    if (simd::to_bf16_finite(dtype_code(t), t.data.data(), out.bf16.data(), int64_t(out.bf16.size())))
        return out;
    for (size_t i = 0; i < out.bf16.size(); ++i) {
        const float v = value(t, i);
        if (!std::isfinite(v)) bad("nonfinite external conditioning");
        out.bf16[i] = rad_f32_to_bf16(v);
        if (!std::isfinite(rad_bf16_to_f32(out.bf16[i]))) bad("external conditioning overflows BF16");
    }
    return out;
}

Canvas latent_canvas(const Tensor& t) {
    if ((t.shape.size() != 4 && t.shape.size() != 5) || t.shape[0] != 1 || t.shape[1] != 64 ||
        (t.shape.size() == 5 && t.shape[2] != 1)) bad("invalid raw VAE latent geometry");
    const auto h = t.shape[t.shape.size()-2], w = t.shape.back();
    if (!h || !w || h > 1024 || w > 1024 || h * w > kMaxPixels/256)
        bad("invalid raw VAE latent geometry");
    return {int32_t(w*16),int32_t(h*16)};
}

std::vector<uint16_t> vae_rows_bf16(const Tensor& t) {
    const auto c = latent_canvas(t);
    storage_ok(t);
    const size_t n = size_t(c.height / 16) * (c.width / 16);
    std::vector<uint16_t> out(n * 64);
    for (size_t c = 0; c < 64; ++c)
        for (size_t row = 0; row < n; ++row) {
            const float v = value(t, c * n + row);
            if (!std::isfinite(v)) bad("nonfinite VAE latent");
            out[row * 64 + c] = rad_f32_to_bf16(v);
            if (!std::isfinite(rad_bf16_to_f32(out[row * 64 + c]))) bad("VAE latent overflows BF16");
        }
    return out;
}

Tensor vae_bchw_bf16(const uint16_t* rows, int32_t h, int32_t w) {
    if (!rows || h < 1 || w < 1 || int64_t(h)*w > int64_t(kMaxPixels/256))
        bad("invalid decoded latent geometry");
    const size_t n = size_t(h) * w;
    Tensor out{"BF16", {1,64,1,uint64_t(h),uint64_t(w)}, std::vector<uint8_t>(n*64*2)};
    for (size_t c = 0; c < 64; ++c)
        for (size_t row = 0; row < n; ++row)
            std::memcpy(out.data.data() + (c*n + row)*2, rows + row*64 + c, 2);
    return out;
}
} // namespace rad::gen::qwen
