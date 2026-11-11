#include "kroma_enhance.h"
#include "qwen_torch_noise.h"
#include "rad_plugin.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rad::gen::kroma_enhance {
namespace {
constexpr float mean[] = {-0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f,
                          -0.1517f, 1.5508f, 0.4134f, -0.0715f, 0.5517f, -0.3632f,
                          -0.1922f, -0.9497f, 0.2503f, -0.2921f};
constexpr float stddev[] = {2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f,
                            2.6052f, 2.0743f, 3.2687f, 2.1526f, 2.8652f, 1.5579f,
                            1.6382f, 1.1253f, 2.8251f, 1.9160f};

size_t packed_index(size_t c, size_t y, size_t x, size_t patch_width) {
    return ((y / 2) * patch_width + x / 2) * 64 + c * 4 + (y % 2) * 2 + x % 2;
}
}

bool valid_geometry(int32_t width, int32_t height) {
    return width >= 8 && height >= 8 && width <= 2048 && height <= 2048 &&
           int64_t(width) * height <= 1536ll * 1536;
}

std::vector<float> sigmas(int32_t steps) {
    if (steps < 1 || steps > 100) throw std::invalid_argument("kroma enhancement: steps must be 1..100");
    const int expanded = steps * 4;
    std::vector<float> result;
    result.reserve(size_t(steps) + 1);
    const double stride = 10000.0 / expanded;
    for (int i = expanded - steps; i < expanded; ++i) {
        const int k = 10000 - int(double(i) * stride);
        const float t = float(k) / 10000.0f;
        const float e = float(std::exp(1.15));
        result.push_back((1.0f / (e + (1.0f / t - 1.0f))) * e);
    }
    result.push_back(0.0f);
    return result;
}

provider::Tensor pixels(const mm::Frame& source) {
    if (!valid_geometry(source.w, source.h) ||
        source.rgb.size() != size_t(source.w) * size_t(source.h) * 3)
        throw std::invalid_argument("kroma enhancement: invalid input geometry or RGB data");
    const int32_t w = sample_side(source.w), h = sample_side(source.h);
    const int32_t x = (source.w - w) / 2, y = (source.h - h) / 2;
    provider::Tensor result{"F32", {1, uint64_t(h), uint64_t(w), 3},
                            std::vector<uint8_t>(size_t(w) * h * 3 * sizeof(float))};
    for (int32_t row = 0; row < h; ++row) {
        const size_t start = (size_t(y + row) * source.w + x) * 3;
        const size_t end = size_t(w) * 3;
        for (size_t i = 0; i < end; ++i) {
            const float value = float(source.rgb[start + i]) / 255.0f;
            const size_t index = size_t(row) * end + i;
            std::memcpy(result.data.data() + index * sizeof(value), &value, sizeof(value));
        }
    }
    return result;
}

void require_output_geometry(const mm::Frame& source, const mm::FrameRGBA& output) {
    if (source.w <= 0 || source.h <= 0 || int64_t(source.w) * source.h > 1536ll * 1536 ||
        output.w != source.w || output.h != source.h ||
        output.rgba.size() != size_t(source.w) * size_t(source.h) * 4)
        throw std::invalid_argument("kroma enhancement: VAE output did not preserve input dimensions");
}

mm::FrameRGBA restore_canvas(const mm::Frame& source, mm::FrameRGBA cropped) {
    if (!valid_geometry(source.w, source.h) ||
        source.rgb.size() != size_t(source.w) * source.h * 3 ||
        cropped.w != sample_side(source.w) || cropped.h != sample_side(source.h) ||
        cropped.rgba.size() != size_t(cropped.w) * cropped.h * 4)
        throw std::invalid_argument("kroma enhancement: invalid decoded crop or source canvas");
    if (cropped.w == source.w && cropped.h == source.h) return cropped;
    // Restore the original RGB border pixels around the centered VAE crop.
    mm::FrameRGBA out{source.w, source.h, std::vector<uint8_t>(size_t(source.w) * source.h * 4, 255)};
    for (size_t i = 0; i < size_t(source.w) * source.h; ++i)
        std::memcpy(out.rgba.data() + i * 4, source.rgb.data() + i * 3, 3);
    const int32_t x = (source.w - cropped.w) / 2, y = (source.h - cropped.h) / 2;
    for (int32_t row = 0; row < cropped.h; ++row)
        std::memcpy(out.rgba.data() + (size_t(y + row) * source.w + x) * 4,
                    cropped.rgba.data() + size_t(row) * cropped.w * 4, size_t(cropped.w) * 4);
    require_output_geometry(source, out);
    return out;
}

std::vector<float> initialize(const std::vector<float>& latent, const std::vector<float>& noise,
                              float sigma) {
    if (latent.empty() || latent.size() != noise.size() || !std::isfinite(sigma) ||
        sigma < 0.0f || sigma > 1.0f)
        throw std::invalid_argument("kroma enhancement: invalid latent, noise or sigma");
    std::vector<float> result(latent.size());
    for (size_t i = 0; i < latent.size(); ++i) {
        if (!std::isfinite(latent[i]) || !std::isfinite(noise[i]))
            throw std::invalid_argument("kroma enhancement: nonfinite latent or noise");
        result[i] = sigma * noise[i] + (1.0f - sigma) * latent[i];
    }
    return result;
}

std::vector<uint16_t> initial_rows(const provider::Tensor& latent, int32_t height, int32_t width,
                                   uint64_t seed, float sigma) {
    if (!valid_geometry(width, height))
        throw std::invalid_argument("kroma enhancement: unsupported input geometry");
    const size_t h = height / 8, w = width / 8;
    const size_t count = 16 * h * w;
    const size_t element = latent.dtype == "F32" ? 4 :
        (latent.dtype == "BF16" || latent.dtype == "F16" ? 2 : 0);
    if (!element || latent.data.size() != count * element ||
        (latent.shape != std::vector<uint64_t>{1, 16, h, w} &&
         latent.shape != std::vector<uint64_t>{1, 16, 1, h, w}))
        throw std::runtime_error("kroma enhancement: unexpected VAE encoded latent");
    std::vector<float> values(count);
    bool nonzero = false;
    for (size_t i = 0; i < count; ++i) {
        if (element == 4) {
            std::memcpy(&values[i], latent.data.data() + i * element, element);
        } else {
            uint16_t bits;
            std::memcpy(&bits, latent.data.data() + i * element, element);
            values[i] = latent.dtype == "BF16" ? rad_bf16_to_f32(bits) : rad_f16_to_f32(bits);
        }
        if (!std::isfinite(values[i]))
            throw std::runtime_error("kroma enhancement: nonfinite VAE encoded latent");
        nonzero |= values[i] != 0.0f;
    }
    // Comfy prepares CPU noise in the source latent's dtype, then promotes both
    // inputs to F32. Wan21 process_in skips the affine for an all-zero latent.
    auto noise = torch_cpu_noise_bchw(seed, count);
    for (size_t i = 0; i < count; ++i) {
        if (latent.dtype == "BF16") noise[i] = rad_bf16_to_f32(rad_f32_to_bf16(noise[i]));
        if (latent.dtype == "F16") noise[i] = rad_f16_to_f32(rad_f32_to_f16(noise[i]));
        if (nonzero) {
            const size_t c = i / (h * w);
            values[i] = (values[i] - mean[c]) / stddev[c];
        }
    }
    const auto initial = initialize(values, noise, sigma);
    const size_t ph = (h + 1) / 2, pw = (w + 1) / 2;
    std::vector<uint16_t> rows(ph * pw * 64);
    for (size_t c = 0; c < 16; ++c)
        for (size_t y = 0; y < ph * 2; ++y)
            for (size_t x = 0; x < pw * 2; ++x) {
                // The Krea DiT wraps odd latent edges when packing 2x2 patches.
                const float v = initial[(c * h + y % h) * w + x % w];
                const uint16_t bits = rad_f32_to_bf16(v);
                if (!std::isfinite(rad_bf16_to_f32(bits)))
                    throw std::runtime_error("kroma enhancement: initialized latent overflows BF16");
                rows[packed_index(c, y, x, pw)] = bits;
            }
    return rows;
}

provider::Tensor vae_latent(const uint16_t* rows, int32_t height, int32_t width) {
    if (!rows || !valid_geometry(width, height))
        throw std::invalid_argument("kroma enhancement: unsupported decode geometry");
    const size_t h = height / 8, w = width / 8, pw = (w + 1) / 2;
    provider::Tensor out{"F32", {1, 16, 1, h, w}, std::vector<uint8_t>(16 * h * w * sizeof(float))};
    for (size_t c = 0; c < 16; ++c)
        for (size_t y = 0; y < h; ++y)
            for (size_t x = 0; x < w; ++x) {
                const float value = rad_bf16_to_f32(rows[packed_index(c, y, x, pw)]);
                const float raw = value * stddev[c] + mean[c];
                if (!std::isfinite(raw))
                    throw std::runtime_error("kroma enhancement: nonfinite VAE decode latent");
                const size_t dst = (c * h + y) * w + x;
                std::memcpy(out.data.data() + dst * sizeof(raw), &raw, sizeof(raw));
            }
    return out;
}

Pipeline::Pipeline(krea::Settings settings)
    : encoder_(std::move(settings.conditioning)),
      vae_(std::move(settings.vae), std::move(settings.vae_sha256)) {}

Prepared Pipeline::prepare(const mm::Frame& source, const std::string& prompt, int64_t max_tokens,
                           uint64_t seed, float sigma, const std::atomic<bool>& cancel) {
    const auto input = pixels(source);
    Prepared out;
    out.conditioning = encoder_.encode(prompt, max_tokens, cancel);
    out.state = initial_rows(vae_.encode(input, cancel), source.h, source.w, seed, sigma);
    return out;
}

mm::FrameRGBA Pipeline::decode(const uint16_t* rows, const mm::Frame& source,
                               const std::atomic<bool>& cancel) {
    if (!valid_geometry(source.w, source.h) ||
        source.rgb.size() != size_t(source.w) * source.h * 3)
        throw std::invalid_argument("kroma enhancement: invalid decode canvas");
    const int32_t h = sample_side(source.h), w = sample_side(source.w);
    return restore_canvas(source, krea::decoded_pixels(vae_.decode(vae_latent(rows, h, w), cancel), h, w));
}
}
