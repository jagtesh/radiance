#include "qwen_torch_noise.h"
#include <random>
#include <stdexcept>

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#define CPU_CAPABILITY_AVX2 1
#include "pytorch_avx_math.h"
#undef CPU_CAPABILITY_AVX2

namespace {
void normal_fill(float* x, size_t count) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 two_pi = _mm256_set1_ps(6.28318530717958647692);
    const __m256 minus_two = _mm256_set1_ps(-2.0f);
    for (size_t i = 0; i < count; i += 16) {
        const __m256 u1 = _mm256_sub_ps(one, _mm256_loadu_ps(x + i));
        const __m256 u2 = _mm256_loadu_ps(x + i + 8);
        const __m256 radius = _mm256_sqrt_ps(_mm256_mul_ps(minus_two, log256_ps(u1)));
        const __m256 theta = _mm256_mul_ps(two_pi, u2);
        __m256 sine, cosine;
        sincos256_ps(theta, &sine, &cosine);
        const __m256 zero = _mm256_setzero_ps();
        _mm256_storeu_ps(x + i, _mm256_fmadd_ps(_mm256_mul_ps(radius, cosine), one, zero));
        _mm256_storeu_ps(x + i + 8, _mm256_fmadd_ps(_mm256_mul_ps(radius, sine), one, zero));
    }
}
}
#pragma GCC pop_options
#define RAD_QWEN_TORCH_AVX 1
#endif

namespace rad::gen {
std::vector<float> torch_cpu_noise_bchw(uint64_t seed, size_t count) {
    if (count < 16 || count % 16 || count > 64 * 128 * 128)
        throw std::invalid_argument("image noise: invalid latent size");
#if defined(RAD_QWEN_TORCH_AVX)
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma"))
        throw std::runtime_error("image noise: PyTorch AVX2/FMA CPU stream unavailable");
    std::vector<float> bchw(count);
    std::mt19937 rng{uint32_t(seed)};
    for (float& u : bchw) u = float(rng() & 0xffffffu) * (1.0f / 16777216.0f);
    normal_fill(bchw.data(), bchw.size());
    return bchw;
#else
    (void)seed;
    throw std::runtime_error("image noise: PyTorch AVX2/FMA CPU stream unavailable");
#endif
}
}

namespace rad::gen::qwen {
std::vector<float> torch_cpu_noise(uint64_t seed, int32_t height, int32_t width) {
    if (height < 1 || width < 1 || height > 96 || width > 96)
        throw std::invalid_argument("qwen noise: invalid latent dimensions");
    const size_t pixels = size_t(height) * size_t(width);
    const auto bchw = torch_cpu_noise_bchw(seed, pixels * 64);
    std::vector<float> rows(bchw.size());
    for (size_t c = 0; c < 64; ++c)
        for (size_t p = 0; p < pixels; ++p) rows[p * 64 + c] = bchw[c * pixels + p];
    return rows;
}
}
