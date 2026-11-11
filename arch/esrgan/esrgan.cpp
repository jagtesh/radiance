#include "esrgan.h"

#include "format/torch_zip.h"
#include "plugin/registry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <new>
#include <unordered_map>
#include <utility>

namespace rad::gen::esrgan {
namespace {

constexpr int kRgb = 3;
constexpr int kFeatures = 64;
constexpr int kGrowth = 32;
constexpr int kBlocks = 23;

int fail(int code, std::string message, std::string* why) {
    if (why) *why = std::move(message);
    return code;
}

int cancelled(std::string* why) { return fail(RAD_E_CANCELLED, "ESRGAN cancelled", why); }

uint8_t png_byte(float x) { return static_cast<uint8_t>(std::clamp(x, 0.0f, 1.0f) * 255.0f); }

struct Sample {
    int low, high;
    float high_weight;
};

Sample alpha_sample(int dst, int size) {
    const float src = std::max(0.0f, (dst + 0.5f) / kScale - 0.5f);
    const int low = static_cast<int>(src);
    return {low, std::min(low + 1, size - 1), src - low};
}

float alpha_at(const mm::FrameRGBA& input, Sample x, Sample y) {
    auto alpha = [&](int row, int col) { return input.rgba[(size_t(row) * input.w + col) * 4 + 3] / 255.0f; };
    // Match PyTorch's CPU interpolation order, including the fused multiply-add.
    const float top = std::fma(1.0f - x.high_weight, alpha(y.low, x.low), x.high_weight * alpha(y.low, x.high));
    const float bottom = std::fma(1.0f - x.high_weight, alpha(y.high, x.low), x.high_weight * alpha(y.high, x.high));
    return std::fma(1.0f - y.high_weight, top, y.high_weight * bottom);
}

std::vector<int> tile_starts(int length, int tile) {
    if (length <= tile) return {0};
    std::vector<int> starts;
    for (int p = 0; p < length - kOverlap; p += tile - kOverlap) starts.push_back(p);
    return starts;
}

void feather(float& weight, int at, int length) {
    constexpr int ramp = kScale * kOverlap;
    if (ramp >= length) return;
    const int end = length - at - 1;
    const int near = std::min(at, end), far = std::max(at, end);
    if (near < ramp) weight *= (near + 1) / float(ramp);
    if (far < ramp) weight *= (far + 1) / float(ramp);
}

struct Conv {
    int in = 0, out = 0;
    std::string name;
    std::vector<float> w, b;
};

using Tensors = std::unordered_map<std::string, const TorchTensor*>;

int read_tensor(Tensors& tensors, const std::string& name, const std::vector<int64_t>& shape,
                std::vector<float>* data, std::string* why) {
    const auto it = tensors.find(name);
    if (it == tensors.end()) return fail(RAD_E_SHAPE, "missing ESRGAN tensor " + name, why);
    const TorchTensor& t = *it->second;
    if (t.dtype != RAD_F32) return fail(RAD_E_DTYPE, "ESRGAN tensor must be F32: " + name, why);
    size_t count = 1;
    for (const auto dim : shape) count *= dim;
    if (t.shape != shape || t.bytes != count * sizeof(float))
        return fail(RAD_E_SHAPE, "invalid ESRGAN tensor shape: " + name, why);
    data->resize(count);
    // Legacy torch.save storage does not guarantee float alignment.
    std::memcpy(data->data(), t.data, t.bytes);
    if (!std::all_of(data->begin(), data->end(), [](float v) { return std::isfinite(v); }))
        return fail(RAD_E_INVAL, "nonfinite ESRGAN tensor: " + name, why);
    tensors.erase(it);
    return RAD_OK;
}

int read_conv(Tensors& tensors, const std::string& name, int in, int out, Conv* c, std::string* why) {
    c->in = in;
    c->out = out;
    c->name = name;
    const int status = read_tensor(tensors, name + ".weight", {out, in, 3, 3}, &c->w, why);
    if (status < 0) return status;
    return read_tensor(tensors, name + ".bias", {out}, &c->b, why);
}

RadTensor tensor(const float* data, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = const_cast<float*>(data);
    t.dtype = RAD_F32;
    t.rank = shape.size();
    std::copy(shape.begin(), shape.end(), t.shape);
    rad_tensor_pack(&t);
    return t;
}

void leaky_relu(std::vector<float>& x) {
    for (float& v : x) if (v < 0.0f) v *= 0.2f;
}

void residual(std::vector<float>& x, const std::vector<float>& skip, float scale) {
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * scale + skip[i];
}

void append_growth(std::vector<float>& dense, const std::vector<float>& growth, size_t pixels, int channels) {
    const int next = channels + kGrowth;
    dense.resize(pixels * next);
    for (size_t p = pixels; p-- > 0;) {
        float* row = dense.data() + p * next;
        std::memmove(row, dense.data() + p * channels, channels * sizeof(float));
        std::memcpy(row + channels, growth.data() + p * kGrowth, kGrowth * sizeof(float));
    }
}

} // namespace

int upscale(const mm::FrameRGBA& input, int tile, const TileEvaluator& evaluate,
            const std::atomic<bool>& cancel, mm::FrameRGBA* output, std::string* why) try {
    const int w = input.w, h = input.h;
    if (!output || !evaluate || tile <= kOverlap || tile > kTile)
        return fail(RAD_E_INVAL, "invalid ESRGAN output, tile or evaluator", why);
    if (w <= 0 || h <= 0 || int64_t(w) * h > kMaxPixels || input.rgba.size() != size_t(w) * h * 4)
        return fail(RAD_E_SHAPE, "ESRGAN requires an RGBA input of at most one megapixel", why);
    if (cancel.load()) return cancelled(why);

    const int out_w = w * kScale, out_h = h * kScale;
    const size_t out_pixels = size_t(out_w) * out_h;
    const bool tiled = w > tile || h > tile;
    std::vector<float> rgb, tile_rgb;
    std::vector<float> sums(tiled ? out_pixels * kRgb : 0);
    std::vector<float> weights(tiled ? out_pixels : 0);
    const auto xs = tile_starts(w, tile);
    const auto ys = tile_starts(h, tile);
    for (const int y0 : ys) {
        for (const int x0 : xs) {
            if (cancel.load()) return cancelled(why);
            const int tw = std::min(tile, w - x0), th = std::min(tile, h - y0);
            const int ow = tw * kScale, oh = th * kScale;
            rgb.resize(size_t(tw) * th * kRgb);
            for (int y = 0; y < th; ++y)
                for (int x = 0; x < tw; ++x)
                    for (int c = 0; c < kRgb; ++c)
                        rgb[(size_t(y) * tw + x) * kRgb + c] =
                            input.rgba[(size_t(y0 + y) * w + x0 + x) * 4 + c] / 255.0f;
            const int status = evaluate(rgb, tw, th, cancel, &tile_rgb, why);
            if (status < 0) return status;
            if (tile_rgb.size() != size_t(ow) * oh * kRgb)
                return fail(RAD_E_SHAPE, "ESRGAN tile output must be 4x RGB", why);
            for (float& v : tile_rgb) {
                if (!std::isfinite(v)) return fail(RAD_E_INVAL, "nonfinite ESRGAN tile output", why);
                v = std::clamp(v, 0.0f, 1.0f);
            }
            if (!tiled) break;
            for (int y = 0; y < oh; ++y) {
                if (cancel.load()) return cancelled(why);
                float vertical = 1.0f;
                feather(vertical, y, oh);
                for (int x = 0; x < ow; ++x) {
                    float blend = vertical;
                    feather(blend, x, ow);
                    const size_t i = size_t(y0 * kScale + y) * out_w + x0 * kScale + x;
                    const size_t j = size_t(y) * ow + x;
                    weights[i] += blend;
                    for (int c = 0; c < kRgb; ++c) sums[i * kRgb + c] += tile_rgb[j * kRgb + c] * blend;
                }
            }
        }
    }

    mm::FrameRGBA result{out_w, out_h, std::vector<uint8_t>(out_pixels * 4)};
    for (int y = 0; y < out_h; ++y) {
        if (cancel.load()) return cancelled(why);
        const Sample sy = alpha_sample(y, h);
        for (int x = 0; x < out_w; ++x) {
            const size_t i = size_t(y) * out_w + x;
            for (int c = 0; c < kRgb; ++c) {
                const size_t j = i * kRgb + c;
                result.rgba[i * 4 + c] = png_byte(tiled ? sums[j] / weights[i] : tile_rgb[j]);
            }
            result.rgba[i * 4 + 3] = png_byte(alpha_at(input, alpha_sample(x, w), sy));
        }
    }
    *output = std::move(result);
    if (why) why->clear();
    return RAD_OK;
} catch (const std::bad_alloc&) {
    return fail(RAD_E_NOMEM, "ESRGAN tile allocation failed", why);
}

struct Model::Network {
    using DenseBlock = std::array<Conv, 5>;
    using RRDB = std::array<DenseBlock, 3>;

    Registry& registry;
    Conv first, trunk, up2, up4, hr, last;
    std::array<RRDB, kBlocks> blocks;

    explicit Network(Registry& r) : registry(r) {}

    int bind(const TorchZipFile& file, std::string* why) {
        Tensors tensors;
        for (const auto& t : file.tensors()) {
            if (!tensors.emplace(t.name, &t).second)
                return fail(RAD_E_INVAL, "duplicate ESRGAN tensor " + t.name, why);
        }
        int status = read_conv(tensors, "model.0", kRgb, kFeatures, &first, why);
        if (status < 0) return status;
        for (size_t i = 0; i < blocks.size(); ++i) {
            const std::string prefix = "model.1.sub." + std::to_string(i) + ".RDB";
            for (size_t j = 0; j < blocks[i].size(); ++j) {
                auto& block = blocks[i][j];
                for (size_t c = 0; c < block.size(); ++c) {
                    const std::string name = prefix + std::to_string(j + 1) + ".conv" + std::to_string(c + 1) + ".0";
                    status = read_conv(tensors, name, kFeatures + c * kGrowth,
                                       c == block.size() - 1 ? kFeatures : kGrowth, &block[c], why);
                    if (status < 0) return status;
                }
            }
        }
        for (const auto& [name, layer] : {std::pair{"model.1.sub.23", &trunk}, {"model.3", &up2},
                                         {"model.6", &up4}, {"model.8", &hr}}) {
            status = read_conv(tensors, name, kFeatures, kFeatures, layer, why);
            if (status < 0) return status;
        }
        status = read_conv(tensors, "model.10", kFeatures, kRgb, &last, why);
        if (status < 0) return status;
        if (!tensors.empty()) return fail(RAD_E_SHAPE, "unexpected ESRGAN tensor " + tensors.begin()->first, why);
        return RAD_OK;
    }

    int conv(const Conv& c, const float* x, int w, int h, int up, bool activate, std::vector<float>& y,
             const std::atomic<bool>& cancel, std::string* why) const {
        if (cancel.load()) return cancelled(why);
        const int ow = w * up, oh = h * up;
        Geometry g;
        g.set_i("M", int64_t(ow) * oh);
        g.set_i("cin", c.in);
        g.set_i("cout", c.out);
        g.set_i("k", 3);
        g.set_i("stride", 1);
        g.set_s("pad", "same");
        g.set_i("up", up);
        g.set_s("dtype", "f32");
        // These bundled host kernels consume canonical OIHW weights directly.
        const KernelRow* row = registry.select_in("libavx", "conv2d_nhwc", g, RAD_DOMAIN_HOST);
        if (!row) row = registry.select_in("libref", "conv2d_nhwc", g, RAD_DOMAIN_HOST);
        if (!row) return fail(RAD_E_NOKERNEL, "no native F32 ESRGAN convolution kernel", why);
        y.resize(size_t(ow) * oh * c.out);
        const RadTensor operands[] = {tensor(x, {h, w * c.in}), tensor(c.w.data(), {c.out, c.in, 3, 3}),
                                      tensor(c.b.data(), {c.out}), tensor(y.data(), {oh, ow * c.out})};
        RadArgs args{};
        args.t = operands;
        args.n_t = std::size(operands);
        args.p = g.params();
        args.n_p = g.n_params();
        args.world_size = 1;
        args.kv_used_max_h = -1;
        const int status = row->info->launch(&args, nullptr);
        if (status < 0) return fail(status, "ESRGAN convolution failed at " + c.name, why);
        if (activate) leaky_relu(y);
        return RAD_OK;
    }

    int finish(const std::vector<float>& x, int w, int h, int output_w, int output_h,
               const std::atomic<bool>& cancel, std::vector<float>* output, std::string* why) const {
        // The four tail convolutions depend on at most two neighboring input rows on either side.
        // Keep those rows for each strip and discard their output to bound the 4x F32 workspace.
        constexpr int strip = 32;
        constexpr int halo = 2;
        std::vector<float> a, b;
        output->resize(size_t(output_w) * output_h * kRgb);
        for (int y = 0; y < h; y += strip) {
            const int begin = std::max(0, y - halo), end = std::min(h, y + strip + halo);
            const int rows = end - begin;
            int status = conv(up2, x.data() + size_t(begin) * w * kFeatures, w, rows, 2, true, a, cancel, why);
            if (status < 0) return status;
            status = conv(up4, a.data(), w * 2, rows * 2, 2, true, b, cancel, why);
            if (status < 0) return status;
            status = conv(hr, b.data(), w * kScale, rows * kScale, 1, true, a, cancel, why);
            if (status < 0) return status;
            status = conv(last, a.data(), w * kScale, rows * kScale, 1, false, b, cancel, why);
            if (status < 0) return status;
            const int first_row = y * kScale, last_row = std::min(output_h, (y + strip) * kScale);
            for (int i = first_row; i < last_row; ++i)
                std::memcpy(output->data() + size_t(i) * output_w * kRgb,
                            b.data() + size_t(i - begin * kScale) * w * kScale * kRgb,
                            size_t(output_w) * kRgb * sizeof(float));
        }
        return RAD_OK;
    }

    int run(std::span<const float> rgb, int width, int height, const std::atomic<bool>& cancel,
            std::vector<float>* output, std::string* why) const {
        // Spandrel requires size >= 2 and replicates the single row or column before inference.
        const int w = std::max(2, width), h = std::max(2, height);
        std::vector<float> padded;
        if (w != width || h != height) {
            padded.resize(size_t(w) * h * kRgb);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    std::copy_n(rgb.data() + (size_t(std::min(y, height - 1)) * width + std::min(x, width - 1)) * kRgb,
                                kRgb, padded.data() + (size_t(y) * w + x) * kRgb);
            rgb = padded;
        }
        std::vector<float> x;
        {
            std::vector<float> skip, rrdb_skip, dense, growth, update;
            int status = conv(first, rgb.data(), w, h, 1, false, skip, cancel, why);
            if (status < 0) return status;
            x = skip;
            const size_t pixels = size_t(w) * h;
            dense.reserve(pixels * (kFeatures + 4 * kGrowth));
            for (const auto& rrdb : blocks) {
                rrdb_skip = x;
                for (const auto& rdb : rrdb) {
                    dense = x;
                    for (size_t i = 0; i < rdb.size() - 1; ++i) {
                        status = conv(rdb[i], dense.data(), w, h, 1, true, growth, cancel, why);
                        if (status < 0) return status;
                        append_growth(dense, growth, pixels, rdb[i].in);
                    }
                    status = conv(rdb.back(), dense.data(), w, h, 1, false, update, cancel, why);
                    if (status < 0) return status;
                    residual(update, x, 0.2f);
                    x.swap(update);
                }
                residual(x, rrdb_skip, 0.2f);
            }
            status = conv(trunk, x.data(), w, h, 1, false, update, cancel, why);
            if (status < 0) return status;
            residual(update, skip, 1.0f);
            x.swap(update);
        }
        return finish(x, w, h, width * kScale, height * kScale, cancel, output, why);
    }
};

Model::Model() = default;
Model::~Model() = default;

int Model::load(const std::string& checkpoint, Registry& registry, std::string* why) try {
    if (!registry.plugin("libavx") && !registry.plugin("libref"))
        return fail(RAD_E_NOKERNEL, "ESRGAN requires a native host convolution library", why);
    TorchZipFile file;
    int status = file.open(checkpoint, why);
    if (status < 0) return status;
    auto network = std::make_unique<Network>(registry);
    status = network->bind(file, why);
    if (status < 0) return status;
    network_ = std::move(network);
    if (why) why->clear();
    return RAD_OK;
} catch (const std::bad_alloc&) {
    return fail(RAD_E_NOMEM, "ESRGAN checkpoint allocation failed", why);
}

int Model::upscale(const mm::FrameRGBA& input, const std::atomic<bool>& cancel,
                   mm::FrameRGBA* output, std::string* why) const {
    if (!network_) return fail(RAD_E_INVAL, "ESRGAN checkpoint is not loaded", why);
    const auto evaluate = [&](auto rgb, int w, int h, const auto& stop, auto* out, auto* error) {
        return network_->run(rgb, w, h, stop, out, error);
    };
    int status = RAD_E_NOMEM;
    for (int tile = kTile; tile >= 128 && status == RAD_E_NOMEM; tile /= 2)
        status = esrgan::upscale(input, tile, evaluate, cancel, output, why);
    return status;
}

} // namespace rad::gen::esrgan
