/* lora/simd.cpp -- see simd.h. */
#include "simd.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define RAD_LORA_X86 1
#define RAD_AVX2 __attribute__((target("avx2,fma,f16c")))
#endif

namespace rad::lora::simd {
namespace {

bool detect() {
#ifdef RAD_LORA_X86
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}
const bool kAvx2 = detect();

#ifdef RAD_LORA_X86
RAD_AVX2 inline __m256 load_bf16(const uint16_t* p) {
    const __m256i w = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(w, 16));
}
/* rad_f32_to_bf16 on 8 lanes: round to nearest even, a NaN forced quiet. */
RAD_AVX2 inline void store_bf16(uint16_t* p, __m256 f) {
    const __m256i u = _mm256_castps_si256(f);
    const __m256i abs = _mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff));
    const __m256i nan = _mm256_cmpgt_epi32(abs, _mm256_set1_epi32(0x7f800000));
    const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i rne = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7fff)), odd), 16);
    const __m256i qn = _mm256_or_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(0x40));
    const __m256i r = _mm256_blendv_epi8(rne, qn, nan);
    const __m128i lo = _mm256_castsi256_si128(r), hi = _mm256_extracti128_si256(r, 1);
    _mm_storeu_si128((__m128i*)p, _mm_packus_epi32(lo, hi));
}

RAD_AVX2 void to_f32_bf16_v(const uint16_t* s, float* d, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(d + i, load_bf16(s + i));
    for (; i < n; ++i) d[i] = rad_bf16_to_f32(s[i]);
}
RAD_AVX2 void to_f32_f16_v(const uint16_t* s, float* d, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(d + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s + i))));
    for (; i < n; ++i) d[i] = rad_f16_to_f32(s[i]);
}
RAD_AVX2 void scale_f32_d_v(float* x, int64_t n, double s) {
    const __m256d sv = _mm256_set1_pd(s);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m128 lo = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), sv));
        const __m128 hi = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), sv));
        _mm256_storeu_ps(x + i, _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1));
    }
    for (; i < n; ++i) x[i] = (float)(x[i] * s);
}
RAD_AVX2 void f32_to_bf16_v(const float* s, uint16_t* d, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) store_bf16(d + i, _mm256_loadu_ps(s + i));
    for (; i < n; ++i) d[i] = rad_f32_to_bf16(s[i]);
}
RAD_AVX2 void bf16_scale_bf16_v(const uint16_t* s, uint16_t* d, int64_t n, float k) {
    const __m256 kv = _mm256_set1_ps(k);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) store_bf16(d + i, _mm256_mul_ps(load_bf16(s + i), kv));
    for (; i < n; ++i) d[i] = rad_f32_to_bf16(rad_bf16_to_f32(s[i]) * k);
}
RAD_AVX2 float absmax_v(const float* x, int64_t n) {
    const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    /* max(x, acc) returns acc when x is a NaN, as std::max(amax, |x|) keeps amax. */
    for (; i + 8 <= n; i += 8) acc = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + i), mask), acc);
    float l[8];
    _mm256_storeu_ps(l, acc);
    float m = 0.0f;
    for (float v : l) m = std::max(m, v);
    for (; i < n; ++i) m = std::max(m, std::fabs(x[i]));
    return m;
}
/* rad_f32_to_fp8e4m3 on 8 lanes. Normal codes (|v| >= 2^-6) round the f32 mantissa to 3 bits to
 * nearest even in the integer domain (a carry moves into the exponent, as the scalar's q == 8
 * case does) and clamp at 0x7e; subnormal codes are |v| * 2^9 rounded to nearest even, which is
 * exact (a power-of-two scale) and gives 0 below 2^-10 and 8 (the smallest normal) at the top,
 * as the scalar's shift does. NaN 0x7f, |v| >= 448 0x7e; the sign is or-ed into every code. */
RAD_AVX2 void f32_to_e4m3_v(const float* s, uint8_t* d, int64_t n, float mul) {
    const __m256 mv = _mm256_set1_ps(mul);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(s + i), mv);
        const __m256i u = _mm256_castps_si256(v);
        const __m256i sign = _mm256_and_si256(_mm256_srli_epi32(u, 24), _mm256_set1_epi32(0x80));
        const __m256i a = _mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff));
        const __m256i nan = _mm256_cmpgt_epi32(a, _mm256_set1_epi32(0x7f800000));
        const __m256i sat = _mm256_cmpgt_epi32(a, _mm256_set1_epi32(0x43e00000 - 1));
        const __m256i normal = _mm256_cmpgt_epi32(a, _mm256_set1_epi32(0x3c800000 - 1));
        const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(a, 20), _mm256_set1_epi32(1));
        const __m256i r = _mm256_add_epi32(_mm256_add_epi32(a, _mm256_set1_epi32(0x7ffff)), odd);
        __m256i cn = _mm256_or_si256(
            _mm256_slli_epi32(_mm256_sub_epi32(_mm256_srli_epi32(r, 23), _mm256_set1_epi32(120)), 3),
            _mm256_and_si256(_mm256_srli_epi32(r, 20), _mm256_set1_epi32(7)));
        cn = _mm256_min_epi32(cn, _mm256_set1_epi32(0x7e));
        const __m256 sub = _mm256_round_ps(_mm256_mul_ps(_mm256_castsi256_ps(a), _mm256_set1_ps(512.0f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i cs = _mm256_cvttps_epi32(sub);
        __m256i c = _mm256_blendv_epi8(cs, cn, normal);
        c = _mm256_blendv_epi8(c, _mm256_set1_epi32(0x7e), sat);
        c = _mm256_blendv_epi8(c, _mm256_set1_epi32(0x7f), nan);
        c = _mm256_or_si256(c, sign);
        const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
        _mm_storel_epi64((__m128i*)(d + i), _mm_packus_epi16(p16, p16));
    }
    for (; i < n; ++i) d[i] = rad_f32_to_fp8e4m3(s[i] * mul);
}
#endif

}  /* namespace */

bool vectorised() { return kAvx2; }

bool to_f32(uint32_t dtype, const void* src, float* dst, int64_t n) {
    const uint16_t* h = (const uint16_t*)src;
    switch (dtype) {
        case RAD_BF16:
#ifdef RAD_LORA_X86
            if (kAvx2) { to_f32_bf16_v(h, dst, n); return true; }
#endif
            for (int64_t i = 0; i < n; ++i) dst[i] = rad_bf16_to_f32(h[i]);
            return true;
        case RAD_F16:
#ifdef RAD_LORA_X86
            if (kAvx2) { to_f32_f16_v(h, dst, n); return true; }
#endif
            for (int64_t i = 0; i < n; ++i) dst[i] = rad_f16_to_f32(h[i]);
            return true;
        case RAD_F32:
            std::memcpy(dst, src, (size_t)n * 4);
            return true;
        default:
            return false;
    }
}

void scale_f32_d(float* x, int64_t n, double s) {
#ifdef RAD_LORA_X86
    if (kAvx2) { scale_f32_d_v(x, n, s); return; }
#endif
    for (int64_t i = 0; i < n; ++i) x[i] = (float)(x[i] * s);
}

void f32_to_bf16(const float* src, uint16_t* dst, int64_t n) {
#ifdef RAD_LORA_X86
    if (kAvx2) { f32_to_bf16_v(src, dst, n); return; }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = rad_f32_to_bf16(src[i]);
}

void bf16_scale_bf16(const uint16_t* src, uint16_t* dst, int64_t n, float s) {
#ifdef RAD_LORA_X86
    if (kAvx2) { bf16_scale_bf16_v(src, dst, n, s); return; }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = rad_f32_to_bf16(rad_bf16_to_f32(src[i]) * s);
}

float absmax_f32(const float* x, int64_t n) {
#ifdef RAD_LORA_X86
    if (kAvx2) return absmax_v(x, n);
#endif
    float m = 0.0f;
    for (int64_t i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
    return m;
}

void f32_to_e4m3(const float* src, uint8_t* dst, int64_t n, float mul) {
#ifdef RAD_LORA_X86
    if (kAvx2) { f32_to_e4m3_v(src, dst, n, mul); return; }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = rad_f32_to_fp8e4m3(src[i] * mul);
}

}  /* namespace rad::lora::simd */
