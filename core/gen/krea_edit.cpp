#include "krea_edit.h"
#include "qwen_torch_noise.h"
#include "mm/imaging.h"
#include "rad_plugin.h"
#include "rad_runtime.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rad::gen::krea {
namespace {
constexpr int32_t grounding_px = 768;
constexpr int32_t max_side = 2048;
constexpr int64_t max_source_pixels = 16 * 1024 * 1024;
constexpr char grounded_system[] =
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n";
constexpr char grounded_vision[] = "<|vision_start|><|image_pad|><|vision_end|>";
constexpr char grounded_suffix[] = "<|im_end|>\n<|im_start|>assistant\n";
constexpr float mean[] = {-0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f,
                          -0.1517f, 1.5508f, 0.4134f, -0.0715f, 0.5517f, -0.3632f,
                          -0.1922f, -0.9497f, 0.2503f, -0.2921f};
constexpr float stddev[] = {2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f,
                            2.6052f, 2.0743f, 3.2687f, 2.1526f, 2.8652f, 1.5579f,
                            1.6382f, 1.1253f, 2.8251f, 1.9160f};

int32_t round_even(double value) {
    const auto base = int32_t(std::floor(value));
    const double remainder = value - base;
    return base + (remainder > 0.5 || (remainder == 0.5 && base % 2));
}

bool valid_source(EditCanvas size) {
    return size.width > 0 && size.height > 0 &&
        int64_t(size.width) * size.height <= max_source_pixels;
}

bool valid_target(EditCanvas size) {
    return size.width >= 16 && size.height >= 16 &&
        size.width <= max_side && size.height <= max_side &&
        size.width % 8 == 0 && size.height % 8 == 0;
}

void validate_frame(const mm::Frame& frame) {
    if (!valid_source({frame.w, frame.h}) ||
        frame.rgb.size() != size_t(frame.w) * frame.h * 3)
        throw std::invalid_argument("krea edit: invalid source image");
}

provider::Tensor bhwc(const std::vector<float>& pixels, int32_t w, int32_t h) {
    provider::Tensor out{"F32", {1, size_t(h), size_t(w), 3},
                         std::vector<uint8_t>(pixels.size() * sizeof(float))};
    std::memcpy(out.data.data(), pixels.data(), out.data.size());
    return out;
}

// Comfy's area mode is adaptive average pooling. The input windows can overlap
// when a size is not evenly divisible by its output size.
provider::Tensor grounding_image(const mm::Frame& frame) {
    const int32_t longest = std::max(frame.w, frame.h);
    const double scale = std::min(1.0, double(grounding_px) / longest);
    const int32_t w = std::max(1, round_even(frame.w * scale));
    const int32_t h = std::max(1, round_even(frame.h * scale));
    std::vector<float> pixels(size_t(w) * h * 3);
    /* float(v) / 255.0f for every byte, the same values the division gives. */
    float unit[256];
    for (int v = 0; v < 256; ++v) unit[v] = float(v) / 255.0f;
    for (int32_t y = 0; y < h; ++y) {
        const int32_t y0 = int64_t(y) * frame.h / h;
        const int32_t y1 = (int64_t(y + 1) * frame.h + h - 1) / h;
        for (int32_t x = 0; x < w; ++x) {
            const int32_t x0 = int64_t(x) * frame.w / w;
            const int32_t x1 = (int64_t(x + 1) * frame.w + w - 1) / w;
            float rgb[3] = {};
            for (int32_t iy = y0; iy < y1; ++iy)
                for (int32_t ix = x0; ix < x1; ++ix)
                    for (int c = 0; c < 3; ++c)
                        rgb[c] += unit[frame.rgb[(size_t(iy) * frame.w + ix) * 3 + c]];
            for (int c = 0; c < 3; ++c)
                pixels[(size_t(y) * w + x) * 3 + c] = rgb[c] / (y1 - y0) / (x1 - x0);
        }
    }
    return bhwc(pixels, w, h);
}

float read_latent(const provider::Tensor& latent, size_t index) {
    if (latent.dtype == "F32") {
        float value;
        std::memcpy(&value, latent.data.data() + index * sizeof(value), sizeof(value));
        return value;
    }
    uint16_t value;
    std::memcpy(&value, latent.data.data() + index * sizeof(value), sizeof(value));
    return latent.dtype == "BF16" ? rad_bf16_to_f32(value) : rad_f16_to_f32(value);
}

float round_latent(float value, const std::string& dtype) {
    if (dtype == "BF16") return rad_bf16_to_f32(rad_f32_to_bf16(value));
    if (dtype == "F16") return rad_f16_to_f32(rad_f32_to_f16(value));
    return value;
}
}

ReferenceFit reference_fit(EditCanvas source, EditCanvas target) {
    if (!valid_source(source) || !valid_target(target))
        throw std::invalid_argument("krea edit: invalid fit geometry");
    const double sw = double(target.width) / source.width;
    const double sh = double(target.height) / source.height;
    double scale = std::min(sw, sh);
    int32_t w = target.width, h = target.height;
    if (source.width * scale >= w * 0.92 && source.height * scale >= h * 0.92) {
        scale = std::max(sw, sh);
    } else {
        w = std::clamp(int32_t(source.width * scale) / 16 * 16, 16, w / 16 * 16);
        h = std::clamp(int32_t(source.height * scale) / 16 * 16, 16, h / 16 * 16);
    }
    const int32_t cw = std::clamp(round_even(w / scale), 1, source.width);
    const int32_t ch = std::clamp(round_even(h / scale), 1, source.height);
    return {(source.width - cw) / 2, (source.height - ch) / 2, cw, ch, w, h};
}

provider::Tensor fitted_reference(const mm::Frame& frame, EditCanvas target) {
    validate_frame(frame);
    const auto fit = reference_fit({frame.w, frame.h}, target);
    mm::Frame cropped{fit.crop_width, fit.crop_height,
                      std::vector<uint8_t>(size_t(fit.crop_width) * fit.crop_height * 3)};
    const size_t row_bytes = size_t(fit.crop_width) * 3;
    for (int32_t y = 0; y < fit.crop_height; ++y)
        std::memcpy(cropped.rgb.data() + y * row_bytes,
                    frame.rgb.data() + (size_t(y + fit.y) * frame.w + fit.x) * 3, row_bytes);
    std::vector<float> pixels;
    mm::resize_bicubic_aa_f32(cropped, fit.width, fit.height, &pixels, true);
    for (float& pixel : pixels) pixel = std::clamp(pixel, 0.0f, 1.0f);
    return bhwc(pixels, fit.width, fit.height);
}

provider::Message grounded_request(const std::vector<const mm::Frame*>& frames,
                                   const std::string& prompt) {
    if (frames.empty() || frames.size() > 2)
        throw std::invalid_argument("krea edit: one or two pictures");
    std::string prefix = grounded_system;
    auto images = nlohmann::json::array();
    provider::Message request;
    for (size_t i = 0; i < frames.size(); ++i) {
        validate_frame(*frames[i]);
        prefix += grounded_vision;
        images.push_back(nullptr);
        request.tensors.emplace("image_" + std::to_string(i), grounding_image(*frames[i]));
    }
    /* The edit runs at CFG 1 with no negative branch, so only the instruction is encoded: the
     * unconditional encode would double the reply, which with two pictures' vision rows is past
     * the provider's own size limit. */
    request.metadata = {{"prompt", prefix + prompt + grounded_suffix},
                        {"negative_prompt", prefix + grounded_suffix},
                        {"images", images},
                        {"keep_vision", true}, {"encode_negative", false}};
    return request;
}

provider::Message grounded_request(const mm::Frame& frame, const std::string& prompt) {
    return grounded_request(std::vector<const mm::Frame*>{&frame}, prompt);
}

IdentityReference join_references(std::vector<IdentityReference> refs) {
    if (refs.empty()) throw std::invalid_argument("krea edit: no reference");
    if (refs.size() == 1) return std::move(refs.front());
    IdentityReference out;
    size_t rows = 0;
    for (const auto& r : refs) rows += r.rows.size() / 64;
    out.rows.reserve(rows * 64);
    out.rope.assign(4 * rows, 0.0f);
    size_t at = 0;
    for (const auto& r : refs) {
        const size_t n = r.rows.size() / 64;
        out.rows.insert(out.rows.end(), r.rows.begin(), r.rows.end());
        for (int c = 0; c < 4; ++c)
            std::copy_n(r.rope.data() + c * n, n, out.rope.data() + c * rows + at);
        at += n;
    }
    // The grid of the last reference; the rows above are what the denoiser reads.
    out.width = refs.back().width;
    out.height = refs.back().height;
    out.boost_rows = int64_t(refs.back().rows.size() / 64);
    return out;
}

IdentityReference identity_reference(const provider::Tensor& latent, EditCanvas fitted, EditCanvas target,
                                     int frame, bool beside) {
    if (frame < 1 || frame > 2) throw std::invalid_argument("krea edit: invalid reference frame");
    if (!valid_target(fitted) || !valid_target(target) ||
        fitted.width > target.width || fitted.height > target.height)
        throw std::invalid_argument("krea edit: invalid reference latent geometry");
    const size_t w = fitted.width / 8, h = fitted.height / 8;
    const bool bchw = latent.shape == std::vector<uint64_t>{1, 16, h, w};
    const bool bc1hw = latent.shape == std::vector<uint64_t>{1, 16, 1, h, w};
    const size_t element = latent.dtype == "F32" ? 4 :
        (latent.dtype == "BF16" || latent.dtype == "F16" ? 2 : 0);
    if ((!bchw && !bc1hw) || !element || latent.data.size() != 16 * h * w * element)
        throw std::invalid_argument("krea edit: invalid Wan VAE reference latent");

    IdentityReference out;
    out.width = (w + 1) / 2;
    out.height = (h + 1) / 2;
    const size_t rows = size_t(out.width) * out.height;
    out.rows.resize(rows * 64);
    out.rope.assign(4 * rows, 0.0f);
    out.boost_rows = int64_t(rows);
    const float yoff = ((target.height + 15) / 16 - out.height) * 0.5f;
    const float xoff = beside ? float((target.width + 15) / 16)
                              : ((target.width + 15) / 16 - out.width) * 0.5f;
    float shift[16], divisor[16];
    for (int c = 0; c < 16; ++c) {
        shift[c] = round_latent(mean[c], latent.dtype);
        divisor[c] = round_latent(stddev[c], latent.dtype);
    }
    for (int32_t y = 0; y < out.height; ++y) {
        for (int32_t x = 0; x < out.width; ++x) {
            const size_t row = size_t(y) * out.width + x;
            out.rope[row] = float(frame);
            out.rope[rows + row] = y + yoff;
            out.rope[2 * rows + row] = x + xoff;
            for (int c = 0; c < 16; ++c)
                for (size_t py = 0; py < 2; ++py)
                    for (size_t px = 0; px < 2; ++px) {
                        const size_t sy = std::min(h - 1, 2 * y + py);
                        const size_t sx = std::min(w - 1, 2 * x + px);
                        const float raw = read_latent(latent, (c * h + sy) * w + sx);
                        const float centered = round_latent(raw - shift[c], latent.dtype);
                        const float normalized = round_latent(centered / divisor[c], latent.dtype);
                        const uint16_t packed = rad_f32_to_bf16(normalized);
                        if (!std::isfinite(rad_bf16_to_f32(packed)))
                            throw std::invalid_argument("krea edit: nonfinite reference latent");
                        out.rows[row * 64 + c * 4 + py * 2 + px] = packed;
                    }
        }
    }
    return out;
}

std::vector<uint16_t> edit_noise(uint64_t seed, EditCanvas canvas) {
    if (!valid_target(canvas)) throw std::invalid_argument("krea edit: invalid noise geometry");
    const size_t h = canvas.height / 8, w = canvas.width / 8;
    const size_t rows = (h + 1) / 2, cols = (w + 1) / 2;
    const auto normal = torch_cpu_noise_bchw(seed, 16 * h * w);
    std::vector<uint16_t> noise(rows * cols * 64);
    for (size_t y = 0; y < rows; ++y)
        for (size_t x = 0; x < cols; ++x)
            for (size_t c = 0; c < 16; ++c)
                for (size_t py = 0; py < 2; ++py)
                    for (size_t px = 0; px < 2; ++px) {
                        const size_t sy = std::min(h - 1, 2 * y + py);
                        const size_t sx = std::min(w - 1, 2 * x + px);
                        noise[(y * cols + x) * 64 + c * 4 + py * 2 + px] =
                            rad_f32_to_bf16(normal[(c * h + sy) * w + sx]);
                    }
    return noise;
}

EditPipeline::EditPipeline(Settings settings)
    : reference_beside_(settings.identity_reference_beside),
      conditioning_(std::move(settings.conditioning)),
      vae_(std::move(settings.vae), std::move(settings.vae_sha256)) {}

PreparedEdit EditPipeline::prepare(const std::vector<mm::Frame>& frames, EditCanvas target,
                                   const std::string& prompt, int64_t max_tokens,
                                   const std::atomic<bool>& cancel, std::optional<bool> reference_beside) {
    if (frames.empty() || frames.size() > 2)
        throw std::invalid_argument("krea edit: one or two pictures");
    std::vector<IdentityReference> refs;
    std::vector<const mm::Frame*> grounded;
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto image = fitted_reference(frames[i], target);
        const EditCanvas fitted{int32_t(image.shape[2]), int32_t(image.shape[1])};
        refs.push_back(identity_reference(vae_.encode(image, cancel), fitted, target, int(i) + 1,
                                          reference_beside.value_or(reference_beside_) && i + 1 == frames.size()));
        grounded.push_back(&frames[i]);
    }
    auto reference = join_references(std::move(refs));
    const auto conditioned = conditioning_.call(grounded_request(grounded, prompt), cancel);
    // The identity forward passes mask=None into text fusion and builds its own DiT bias.
    return {{conditioning_rows(conditioned, max_tokens, "positive", true), ConditioningRows{}},
            std::move(reference)};
}

mm::FrameRGBA EditPipeline::decode(const uint16_t* rows, EditCanvas size, const std::atomic<bool>& cancel) {
    if (!valid_target(size)) throw std::invalid_argument("krea edit: invalid decode geometry");
    const auto latent = unpack_vae_latent(rows, (size.height + 15) / 16, (size.width + 15) / 16,
                                         size.height / 8, size.width / 8);
    return decoded_pixels(vae_.decode(latent, cancel), size.height, size.width, true);
}

} // namespace rad::gen::krea
