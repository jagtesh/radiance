#include "qwen_pipeline.h"
#include "mm/imaging.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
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
void canvas_ok(Canvas c) {
    if (c.width < 32 || c.height < 32 || c.width > 16384 || c.height > 16384 ||
        c.width % 32 || c.height % 32 || uint64_t(c.width) * c.height > kMaxPixels)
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
    const std::vector<uint64_t> expected{1, 64, uint64_t(c.height / 16), uint64_t(c.width / 16)};
    if (t.shape != expected) bad("VAE latent must be BCHW at 64 channels and 16x compression");
    storage_ok(t);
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

Settings parse_settings(const std::string& text) {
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
    keys(j, {"schema_version", "adapters", "transport", "reference_images", "macpro"});
    if (!j.contains("schema_version") || integer(j.at("schema_version"), 1, 1, "schema_version") != 1)
        bad("adapter schema_version must be 1");
    provider::HttpSettings http;
    if (j.contains("transport")) {
        const auto& t = j.at("transport");
        keys(t, {"connect_ms", "operation_ms", "idle_ms", "payload_bytes", "header_bytes"});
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
    return out;
}

Settings load_settings(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) bad("cannot open adapter configuration: " + path);
    std::string text(kSettingsBytes + 1, '\0');
    f.read(text.data(), text.size());
    if (f.bad()) bad("cannot read adapter configuration: " + path);
    text.resize(size_t(f.gcount()));
    return parse_settings(text);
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
        canvas_ok(*canvas);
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
    for (const auto& image : in.images) {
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
    if (latent.shape.size() != 4 || latent.shape[0] != 1 || latent.shape[1] != 64 ||
        latent.shape[2] > 1024 || latent.shape[3] > 1024) bad("invalid decode latent geometry");
    Canvas c{int32_t(latent.shape[3] * 16), int32_t(latent.shape[2] * 16)};
    canvas_ok(c);
    latent_ok(latent, c);
    auto decoded = vae_->decode(latent, cancel);
    cancelled(cancel);
    if (decoded.shape.size() != 4 || decoded.shape[0] != 1 ||
        decoded.shape[1] != uint64_t(c.height) || decoded.shape[2] != uint64_t(c.width) ||
        (decoded.shape[3] != 3 && decoded.shape[3] != 4)) bad("invalid decoded BHWC pixels");
    storage_ok(decoded);
    mm::FrameRGBA out{c.width, c.height, std::vector<uint8_t>(size_t(c.width) * c.height * 4)};
    for (size_t i = 0; i < size_t(c.width) * c.height; ++i)
        for (size_t k = 0; k < 4; ++k) {
            float v = k >= decoded.shape[3] ? 1.0f : value(decoded, i * decoded.shape[3] + k);
            if (!std::isfinite(v)) bad("VAE returned nonfinite pixels");
            // Match Python png_base64: clip, then truncate (not round) to uint8.
            out.rgba[i * 4 + k] = uint8_t(std::clamp(v * 255.0f, 0.0f, 255.0f));
        }
    return out;
}
} // namespace rad::gen::qwen
