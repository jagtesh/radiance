/* FLUX.2 Klein 4B: host-side contract for the installed production checkpoint.
 * This is not a registered inference architecture. No device graph or kernels are
 * implied by successful binding; see README.md for the remaining execution work. */
#pragma once
#include "text/gguf.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <unordered_set>

namespace rad::flux2 {
inline constexpr int hidden = 3072, head_dim = 128, heads = 24;
inline constexpr int context_dim = 7680, channels = 128, spatial_scale = 16;
inline constexpr int double_blocks = 5, single_blocks = 20, mlp_width = 9216;
inline constexpr int default_steps = 4, min_text_rows = 512;
inline constexpr int rope_theta = 2000;
inline constexpr std::array<int, 4> rope_axes = {32, 32, 32, 32};

/* Declaration of the denoiser's execution order, not an executable RAD graph.
 * Double blocks have distinct image/text streams, joined for attention only;
 * single blocks act on [text | image | references]. All use the current
 * timestep, including references (the deployed method is index, not
 * index_timestep_zero). Attention and MLP residuals are sequential in each
 * double block, but parallel branches of one residual in each single block. */
enum class Stage {
    image_embed, timestep_mlp, text_embed, global_double_modulation,
    double_stream_block, concatenate_text_image, global_single_modulation,
    single_stream_block, final_modulated_norm_projection, select_generated_rows
};
struct StageSpec { Stage stage; int block = -1; };
inline std::vector<StageSpec> denoiser_plan() {
    std::vector<StageSpec> out = {{Stage::image_embed}, {Stage::timestep_mlp},
        {Stage::text_embed}, {Stage::global_double_modulation}};
    for (int i = 0; i < double_blocks; ++i) out.push_back({Stage::double_stream_block, i});
    out.push_back({Stage::concatenate_text_image});
    out.push_back({Stage::global_single_modulation});
    for (int i = 0; i < single_blocks; ++i) out.push_back({Stage::single_stream_block, i});
    out.push_back({Stage::final_modulated_norm_projection});
    out.push_back({Stage::select_generated_rows});
    return out;
}

struct TensorSpec {
    std::string name;
    std::vector<int64_t> ne; // GGUF fastest dimension first; no transposition.
    uint32_t ggml_type;
};

/* Exact observed Q4_K_M recipe, not a conversion target. Preserve every type
 * and payload. In particular, small tensors are BF16/F32, not Q4. */
inline std::vector<TensorSpec> checkpoint_schema() {
    std::vector<TensorSpec> out;
    auto add = [&](std::string n, std::initializer_list<int64_t> shape, uint32_t t) {
        out.push_back({std::move(n), shape, t});
    };
    for (int i = 0; i < double_blocks; ++i) {
        const uint32_t t = (i == 0 || i == 4) ? 13 : 12;
        for (const char* stream : {"img", "txt"}) {
            auto p = "double_blocks." + std::to_string(i) + "." + stream;
            add(p + "_attn.norm.key_norm.scale", {128}, 0);
            add(p + "_attn.norm.query_norm.scale", {128}, 0);
            add(p + "_attn.proj.weight", {3072, 3072}, t);
            add(p + "_attn.qkv.weight", {3072, 9216}, 13);
            add(p + "_mlp.0.weight", {3072, 18432}, t);
            add(p + "_mlp.2.weight", {9216, 3072}, t);
        }
    }
    add("double_stream_modulation_img.lin.weight", {3072, 18432}, 30);
    add("double_stream_modulation_txt.lin.weight", {3072, 18432}, 30);
    add("final_layer.adaLN_modulation.1.weight", {3072, 6144}, 30);
    add("final_layer.linear.weight", {3072, 128}, 30);
    add("img_in.weight", {128, 3072}, 30);
    for (int i = 0; i < single_blocks; ++i) {
        const uint32_t t = (i < 2 || i >= 18) ? 13 : 12;
        auto p = "single_blocks." + std::to_string(i);
        add(p + ".linear1.weight", {3072, 27648}, t);
        add(p + ".linear2.weight", {12288, 3072}, t);
        add(p + ".norm.key_norm.scale", {128}, 0);
        add(p + ".norm.query_norm.scale", {128}, 0);
    }
    add("single_stream_modulation.lin.weight", {3072, 9216}, 30);
    add("time_in.in_layer.weight", {256, 3072}, 30);
    add("time_in.out_layer.weight", {3072, 3072}, 30);
    add("txt_in.weight", {7680, 3072}, 30);
    return out;
}

/* Validate all names/shapes/dtypes before returning any binding. An absent or
 * unsupported tensor never becomes a zero weight or a silently cast tensor. */
inline void validate_directory(std::span<const GgufTensor> tensors) {
    const auto schema = checkpoint_schema();
    if (tensors.size() != schema.size()) throw std::invalid_argument("flux2: expected exactly 149 tensors");
    std::unordered_set<std::string> seen;
    for (const auto& t : tensors) {
        if (!seen.insert(t.name).second) throw std::invalid_argument("flux2: duplicate tensor " + t.name);
        auto it = std::find_if(schema.begin(), schema.end(), [&](const auto& s) { return s.name == t.name; });
        if (it == schema.end()) throw std::invalid_argument("flux2: unexpected tensor " + t.name);
        if (t.n_dims != it->ne.size() || t.ggml_type != it->ggml_type)
            throw std::invalid_argument("flux2: rank/dtype mismatch for " + t.name);
        for (size_t d = 0; d < it->ne.size(); ++d)
            if (t.ne[d] != it->ne[d]) throw std::invalid_argument("flux2: shape mismatch for " + t.name);
    }
}

struct BoundTensor {
    std::string name;
    uint32_t ggml_type;
    std::array<int64_t, 4> ne;
    std::span<const std::byte> bytes;
};
/* file owns all returned spans and must remain open. This reads no payload,
 * allocates no device memory and changes no checkpoint precision. */
inline std::vector<BoundTensor> bind_checkpoint(const GgufFile& file) {
    std::string arch;
    int64_t file_type = 0, quant_version = 0;
    if (!file.is_open() || !file.get_str("general.architecture", &arch) || arch != "flux" ||
        !file.get_i64("general.file_type", &file_type) || file_type != 15 ||
        !file.get_i64("general.quantization_version", &quant_version) || quant_version != 2)
        throw std::invalid_argument("flux2: not the production Klein 4B Q4_K_M container profile");
    validate_directory(file.tensors());
    std::vector<BoundTensor> out;
    for (const auto& s : checkpoint_schema()) {
        const auto& t = *file.tensor(s.name);
        auto data = static_cast<const std::byte*>(file.tensor_data(t));
        if (!data) throw std::invalid_argument("flux2: inaccessible tensor " + t.name);
        out.push_back({t.name, t.ggml_type, {t.ne[0], t.ne[1], t.ne[2], t.ne[3]}, {data, static_cast<size_t>(t.bytes)}});
    }
    return out;
}

inline double empirical_mu(int64_t sequence_length, int steps) {
    const double m200 = 0.00016927 * sequence_length + 0.45666666;
    if (sequence_length > 4300) return m200;
    const double m10 = 8.73809524e-05 * sequence_length + 1.89833333;
    const double a = (m200 - m10) / 190.0;
    return a * steps + m200 - 200.0 * a;
}

/* Mirrors nodes_flux.get_schedule at float32 tensor precision; exp(mu) is a
 * scalar converted to float32 for torch arithmetic. Zero is an explicit endpoint. */
inline std::vector<float> schedule(int steps, int width, int height) {
    if (steps < 1 || steps > 4096 || width < 16 || height < 16 ||
        static_cast<int64_t>(width) * height > 1536LL * 1536)
        throw std::invalid_argument("flux2: invalid schedule dimensions/steps");
    // Python round uses ties-to-even. Area is integral; avoid dependence on fenv.
    const int64_t area = static_cast<int64_t>(width) * height;
    int64_t seq = area / 256;
    const auto rem = area % 256;
    if (rem > 128 || (rem == 128 && (seq & 1))) ++seq;
    const float e = static_cast<float>(std::exp(empirical_mu(seq, steps)));
    std::vector<float> out(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        if (i == steps) { out[i] = 0; continue; }
        // torch.linspace computes each half from its closest endpoint.
        const float delta = -1.0f / steps;
        const float t = (i < (steps + 1) / 2) ? 1.0f + delta * i : -delta * (steps - i);
        out[i] = e / (e + (1.0f / t - 1.0f));
    }
    return out;
}

struct Grid { int height, width; };
struct ReferenceFit {
    int width, height, fitted_width, fitted_height, left, top, right, bottom;
};
inline int round_even(double v) {
    const double lo = std::floor(v);
    return static_cast<int>(lo + ((v - lo > .5 || (v - lo == .5 && static_cast<int64_t>(lo) % 2)) ? 1 : 0));
}
/* Geometry only: production resampling still requires Lanczos followed by
 * black padding. References are normalized to 1024^2 area even when smaller. */
inline ReferenceFit reference_fit(int width, int height) {
    if (width < 1 || height < 1 || width > 65536 || height > 65536)
        throw std::invalid_argument("flux2: invalid reference dimensions");
    ReferenceFit f{};
    f.width = std::max(16, round_even(std::sqrt(1024.0 * 1024 * width / height) / 16) * 16);
    f.height = std::max(16, round_even(std::sqrt(1024.0 * 1024 * height / width) / 16) * 16);
    const double scale = std::min(static_cast<double>(f.width) / width, static_cast<double>(f.height) / height);
    f.fitted_width = std::clamp(round_even(width * scale), 1, f.width);
    f.fitted_height = std::clamp(round_even(height * scale), 1, f.height);
    f.left = (f.width - f.fitted_width) / 2;
    f.top = (f.height - f.fitted_height) / 2;
    f.right = f.width - f.fitted_width - f.left;
    f.bottom = f.height - f.fitted_height - f.top;
    return f;
}
struct RowRange { size_t begin, end; };
struct Layout {
    size_t text_rows = 0;
    RowRange image{};
    std::vector<RowRange> references;
    std::vector<std::array<float, 4>> ids; // [text | generated image | ordered references]
};
inline Layout token_layout(size_t remote_text_rows, Grid image, std::span<const Grid> references) {
    if (remote_text_rows == 0 || image.height < 1 || image.width < 1 ||
        static_cast<int64_t>(image.height) * image.width > 9216)
        throw std::invalid_argument("flux2: invalid text/image token grid");
    Layout out;
    out.text_rows = std::max<size_t>(min_text_rows, remote_text_rows);
    if (out.text_rows > 65536) throw std::invalid_argument("flux2: text admission required");
    out.ids.reserve(out.text_rows);
    for (size_t i = 0; i < out.text_rows; ++i) out.ids.push_back({0, 0, 0, static_cast<float>(i)});
    auto append = [&](Grid g, float index) -> RowRange {
        if (g.height < 1 || g.width < 1 || static_cast<int64_t>(g.height) * g.width > 16384)
            throw std::invalid_argument("flux2: invalid reference token grid");
        const auto start = out.ids.size();
        for (int y = 0; y < g.height; ++y)
            for (int x = 0; x < g.width; ++x) out.ids.push_back({index, static_cast<float>(y), static_cast<float>(x), 0});
        return {start, out.ids.size()};
    };
    out.image = append(image, 0);
    // No FLUX3 ten-reference clamp: production accepts an ordered sequence.
    float index = 0;
    for (auto grid : references) out.references.push_back(append(grid, index += 10));
    return out;
}

inline std::vector<float> left_pad_text(std::span<const float> remote, size_t rows) {
    if (!rows || rows > 65536 || remote.size() != rows * context_dim)
        throw std::invalid_argument("flux2: remote text must be [1, rows, 7680]");
    std::vector<float> out(std::max<size_t>(rows, min_text_rows) * context_dim, 0);
    std::copy(remote.begin(), remote.end(), out.end() - remote.size());
    return out;
}

/* Patch size is one on the 128-channel /16 latent: NCHW <-> token-major,
 * without FLUX1's extra 2x2 patchification or FLUX3's mode-major ordering. */
inline std::vector<float> pack_latent(std::span<const float> nchw, size_t rows) {
    if (!rows || rows > 9216 || nchw.size() != rows * channels)
        throw std::invalid_argument("flux2: invalid latent extent");
    std::vector<float> out(nchw.size());
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < channels; ++c) out[r * channels + c] = nchw[c * rows + r];
    return out;
}
inline void euler_step(std::span<float> latent, std::span<const float> velocity, float sigma, float next_sigma) {
    if (latent.size() != velocity.size() || !std::isfinite(sigma) || !std::isfinite(next_sigma) ||
        sigma <= 0 || next_sigma < 0 || next_sigma >= sigma)
        throw std::invalid_argument("flux2: invalid Euler step");
    for (size_t i = 0; i < latent.size(); ++i) latent[i] += velocity[i] * (next_sigma - sigma);
}
} // namespace rad::flux2
