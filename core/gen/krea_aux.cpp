#include "krea_aux.h"
#include "rad_plugin.h"
#include "rad_runtime.h"
#include "rad_krea_rebalance.h"
#include "util/simd.h"
#include "mm/imaging.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rad::gen::krea {
void rebalance(ConditioningRows& rows, int32_t options) {
    if (!(options & RAD_GEN_COND_REBALANCE)) return;
    const int preset = (options & RAD_GEN_COND_REBALANCE_PRESET) >> RAD_GEN_COND_REBALANCE_PRESET_SHIFT;
    if (preset >= 4) return; // Matches the native encoder's handling of unknown preset rows.
    if (rows.tokens < 1 || rows.bf16.size() != size_t(rows.tokens) * 12 * 2560)
        throw std::invalid_argument("krea: invalid tap rows for rebalance");
    /* One gain per 2560-wide tap run: rad_f32_to_bf16(rad_bf16_to_f32(x) * gain), vectorised. */
    for (size_t at = 0; at < rows.bf16.size(); at += 2560) {
        const float gain = float(RAD_KREA_REBALANCE[preset][(at / 2560) % 12]);
        uint16_t* run = rows.bf16.data() + at;
        simd::bf16_scale_bf16(run, run, 2560, gain);
        if (!simd::bf16_all_finite(run, 2560))
            throw std::invalid_argument("krea: rebalanced tap overflows BF16");
    }
}

namespace {
uint32_t float_dtype(const std::string& d) {
    return d == "F32" ? RAD_F32 : d == "BF16" ? RAD_BF16 : d == "F16" ? RAD_F16 : 0;
}
}  /* namespace */
Pipeline::Pipeline(Settings s)
    : encoder_(std::move(s.conditioning)), vae_(std::move(s.vae), std::move(s.vae_sha256)) {}

std::array<ConditioningRows, 2> Pipeline::prepare(const std::string& prompt,
                                                   const std::string& negative,
                                                   bool has_negative, int64_t max_tokens,
                                                   const std::atomic<bool>& cancel) {
    std::array<ConditioningRows, 2> out;
    out[0] = encoder_.encode(prompt, max_tokens, cancel);
    if (has_negative) out[1] = encoder_.encode(negative, max_tokens, cancel);
    return out;
}

mm::FrameRGBA Pipeline::decode(const uint16_t* rows, int32_t height, int32_t width,
                                const std::atomic<bool>& cancel) {
    const auto input = unpack_vae_latent(rows, height, width);
    return decoded_pixels(vae_.decode(input, cancel), height * 16, width * 16, true);
}

/* The decoder's pixels as an RGBA frame of pixel_height x pixel_width. A decoder with 2x upscaling
 * built in (Wan 2.1 VAE upscale2x: latent x 16) answers at exactly twice that: with `keep_twice` the
 * frame is that picture as it came (the caller decides), without it the picture is brought to the
 * requested size with the Lanczos resize. */
mm::FrameRGBA decoded_pixels(const provider::Tensor& pixels, int32_t pixel_height, int32_t pixel_width,
                             bool keep_twice) {
    if (pixel_height < 1 || pixel_width < 1 || pixel_height > 2048 || pixel_width > 2048)
        throw std::invalid_argument("krea VAE: invalid pixel geometry");
    const size_t element = pixels.dtype == "F32" ? 4 :
        (pixels.dtype == "BF16" || pixels.dtype == "F16" ? 2 : 0);
    const bool twice = pixels.shape.size() == 4 && pixels.shape[1] == 2 * uint64_t(pixel_height) &&
                       pixels.shape[2] == 2 * uint64_t(pixel_width);
    const size_t h = size_t(pixel_height) * (twice ? 2 : 1), w = size_t(pixel_width) * (twice ? 2 : 1);
    if (!element || pixels.shape.size() != 4 || pixels.shape[0] != 1 ||
        pixels.shape[1] != h || pixels.shape[2] != w ||
        (pixels.shape[3] != 3 && pixels.shape[3] != 4) ||
        pixels.data.size() != h * w * pixels.shape[3] * element)
        throw std::runtime_error("krea VAE: invalid decoded BHWC pixels");
    mm::FrameRGBA out{int32_t(w), int32_t(h), std::vector<uint8_t>(h*w*4)};
    if (!simd::unit_to_rgba8(float_dtype(pixels.dtype), pixels.data.data(), int64_t(h * w),
                             int(pixels.shape[3]), out.rgba.data())) {
        /* A nonfinite value: the scalar loop names it. */
        for (size_t i = 0; i < h*w; ++i)
            for (size_t c = 0; c < 4; ++c) {
                float v = 1.0f;
                if (c < pixels.shape[3]) {
                    const size_t off = (i * pixels.shape[3] + c) * element;
                    if (element == 4) std::memcpy(&v, pixels.data.data() + off, element);
                    else {
                        uint16_t bits;
                        std::memcpy(&bits, pixels.data.data() + off, element);
                        v = pixels.dtype == "BF16" ? rad_bf16_to_f32(bits) : rad_f16_to_f32(bits);
                    }
                }
                if (!std::isfinite(v)) throw std::runtime_error("krea VAE: nonfinite decoded pixel");
                out.rgba[i*4+c] = uint8_t(std::clamp(v * 255.0f, 0.0f, 255.0f));
            }
    }
    if (!twice || keep_twice) return out;
    mm::FrameRGBA sized;
    mm::resize_lanczos_rgba(out, pixel_width, pixel_height, &sized);
    return sized;
}

std::vector<uint16_t> pack_vae_latent(const provider::Tensor& latent) {
    auto bad = [] { throw std::invalid_argument("krea: invalid raw VAE latent"); };
    const auto& shape = latent.shape;
    if ((shape.size() != 4 && shape.size() != 5) || shape[0] != 1 || shape[1] != 16 ||
        (shape.size() == 5 && shape[2] != 1)) bad();
    const size_t h = shape[shape.size()-2], w = shape.back();
    const size_t width = latent.dtype == "F32" ? 4 :
        (latent.dtype == "BF16" || latent.dtype == "F16" ? 2 : 0);
    if (!width || h < 2 || w < 2 || h > 256 || w > 256 || h % 2 || w % 2 ||
        latent.data.size() != 16 * h * w * width) bad();
    std::vector<uint16_t> out(16 * h * w);
    for (size_t c = 0; c < 16; ++c)
        for (size_t y = 0; y < h; ++y)
            for (size_t x = 0; x < w; ++x) {
                const size_t src = (c * h + y) * w + x;
                float v;
                if (width == 4) std::memcpy(&v, latent.data.data() + src * width, width);
                else {
                    uint16_t bits;
                    std::memcpy(&bits, latent.data.data() + src * width, width);
                    v = latent.dtype == "BF16" ? rad_bf16_to_f32(bits) : rad_f16_to_f32(bits);
                }
                if (!std::isfinite(v)) bad();
                const size_t dst = ((y / 2) * (w / 2) + x / 2) * 64 + c * 4 + (y % 2) * 2 + x % 2;
                out[dst] = rad_f32_to_bf16(v);
                if (!std::isfinite(rad_bf16_to_f32(out[dst]))) bad();
            }
    return out;
}

provider::Tensor unpack_vae_latent(const uint16_t* rows, int32_t height, int32_t width,
                                  int32_t crop_height, int32_t crop_width) {
    if (!rows || height < 1 || width < 1 || height > 128 || width > 128)
        throw std::invalid_argument("krea: invalid packed VAE latent geometry");
    if (crop_height < 0 || crop_width < 0 || crop_height > height * 2 || crop_width > width * 2)
        throw std::invalid_argument("krea: invalid VAE latent crop");
    const size_t w = width, h2 = crop_height ? crop_height : height * 2,
        w2 = crop_width ? crop_width : width * 2;
    provider::Tensor out{"BF16", {1, 16, 1, h2, w2}, std::vector<uint8_t>(16 * h2 * w2 * 2)};
    for (size_t y = 0; y < h2; ++y)
        for (size_t x = 0; x < w2; ++x)
            for (size_t c = 0; c < 16; ++c) {
                const size_t in = ((y / 2) * w + x / 2) * 64 + c * 4 + (y % 2) * 2 + x % 2;
                const size_t dst = (c * h2 + y) * w2 + x;
                std::memcpy(out.data.data() + dst * 2, rows + in, 2);
            }
    return out;
}

Encoder::Encoder(provider::HttpSettings settings) : client_(std::move(settings)) {}

ConditioningRows Encoder::encode(const std::string& prompt, int64_t max_tokens,
                                 const std::atomic<bool>& cancel) {
    provider::Message request;
    request.metadata = {{"prompt", prompt}, {"negative_prompt", ""},
                        {"images", nlohmann::json::array()}, {"keep_vision", true},
                        {"encode_negative", false}};
    return conditioning_rows(client_.call(request, cancel), max_tokens);
}

ConditioningRows conditioning_rows(const provider::Message& m, int64_t max_tokens,
                                    const char* branch, bool ignore_mask) {
    auto bad = [] { throw std::invalid_argument("krea: invalid remote conditioning"); };
    const std::string name(branch);
    auto it = m.tensors.find(name + ".cond");
    if (!m.metadata.contains(name) || !m.metadata.at(name).is_object() || it == m.tensors.end()) bad();
    if (!ignore_mask && (m.metadata.at(name).contains("attention_mask") ||
                         m.tensors.count(name + ".attention_mask"))) bad();
    const auto& t = it->second;
    constexpr uint64_t features = 12 * 2560;
    if (max_tokens >= 1 && t.shape.size() == 3 && t.shape[1] > uint64_t(max_tokens))
        throw std::invalid_argument("krea: the prompt and its pictures encode to " +
                                    std::to_string(t.shape[1]) + " rows; this model takes " +
                                    std::to_string(max_tokens));
    if (max_tokens < 1 || t.shape.size() != 3 || t.shape[0] != 1 || !t.shape[1] ||
        t.shape[2] != features) bad();
    const size_t width = t.dtype == "F32" ? 4 : (t.dtype == "BF16" || t.dtype == "F16" ? 2 : 0);
    if (!width || t.shape[1] > (256ull << 20) / (features * width) ||
        t.data.size() != t.shape[1] * features * width) bad();
    ConditioningRows out;
    out.tokens = int64_t(t.shape[1]);
    out.bf16.resize(size_t(t.shape[1] * features));
    if (simd::to_bf16_finite(float_dtype(t.dtype), t.data.data(), out.bf16.data(), int64_t(out.bf16.size())))
        return out;
    for (size_t i = 0; i < out.bf16.size(); ++i) {
        float v;
        if (width == 4) std::memcpy(&v, t.data.data() + i * width, width);
        else {
            uint16_t bits;
            std::memcpy(&bits, t.data.data() + i * width, width);
            v = t.dtype == "BF16" ? rad_bf16_to_f32(bits) : rad_f16_to_f32(bits);
        }
        if (!std::isfinite(v)) bad();
        out.bf16[i] = rad_f32_to_bf16(v);
        if (!std::isfinite(rad_bf16_to_f32(out.bf16[i]))) bad();
    }
    return out;
}
}
