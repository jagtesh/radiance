/* util/simd.cpp -- see simd.h. Built with -ffp-contract=off (core/CMakeLists.txt).
 *
 * The build targets the host CPU (CMakeLists.txt, RAD_HOST_ARCH), so most of these are plain loops
 * the compiler vectorises for it: written branch-free, element by element, with the same operations
 * as the scalar conversions in rad_plugin.h. Intrinsics remain only where the compiler cannot
 * produce the loop itself, each under the ISA macro it needs (a build for another CPU takes the
 * scalar form):
 *   to_f32 (f16)   F16C's widening, with signalling-NaN payloads rebuilt (rad_f16_to_f32's
 *                  subnormal loop does not vectorise)
 *   absmax_f32     a float max reduction (GCC does not reorder one without -ffast-math)
 *   f32_to_e4m3    rad_f32_to_fp8e4m3's branches, as integer rounding in lanes
 *   unit_to_u8     a float clamp (GCC keeps its compares as branches under -ftrapping-math)
 * The file is built -O3 (core/CMakeLists.txt): -O2's cost model refuses loops that need an
 * overlap check.
 */
#include "simd.h"
#include "rad_plugin.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) && defined(__AVX2__)
#include <immintrin.h>
#endif

namespace rad::simd {
namespace {

std::atomic<bool> g_fma{true};   /* --resize-fma's default */

inline float bits_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

/* rad_f32_to_bf16 without the early return, so that the loop around it vectorises. */
inline uint16_t bf16_of(float f) {
    const uint32_t u = f32_bits(f);
    const uint32_t rne = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    const uint32_t qnan = (u >> 16) | 0x40u;
    return (uint16_t)((u & 0x7fffffffu) > 0x7f800000u ? qnan : rne);
}
inline float f32_of_bf16(uint16_t h) { return bits_f32((uint32_t)h << 16); }

}  /* namespace */

bool to_f32(uint32_t dtype, const void* src, float* dst, int64_t n) {
    const uint16_t* h = (const uint16_t*)src;
    switch (dtype) {
        case RAD_BF16:
            for (int64_t i = 0; i < n; ++i) dst[i] = f32_of_bf16(h[i]);
            return true;
        case RAD_F16: {
            int64_t i = 0;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__F16C__)
            /* F16C's widening is exact except that it quiets a signalling NaN; rad_f16_to_f32 keeps
             * the payload as it is, so NaN lanes are rebuilt from the bits. */
            for (; i + 8 <= n; i += 8) {
                const __m128i x = _mm_loadu_si128((const __m128i*)(h + i));
                const __m256i w = _mm256_cvtepu16_epi32(x);
                const __m256i a = _mm256_and_si256(w, _mm256_set1_epi32(0x7fff));
                const __m256i nan = _mm256_cmpgt_epi32(a, _mm256_set1_epi32(0x7c00));
                const __m256i bits = _mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(w, _mm256_set1_epi32(0x8000)), 16),
                                    _mm256_set1_epi32(0x7f800000)),
                    _mm256_slli_epi32(_mm256_and_si256(w, _mm256_set1_epi32(0x3ff)), 13));
                const __m256i r = _mm256_blendv_epi8(_mm256_castps_si256(_mm256_cvtph_ps(x)), bits, nan);
                _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(r));
            }
#endif
            for (; i < n; ++i) dst[i] = rad_f16_to_f32(h[i]);
            return true;
        }
        case RAD_F32:
            std::memcpy(dst, src, (size_t)n * 4);
            return true;
        default:
            return false;
    }
}

void scale_f32_d(float* x, int64_t n, double s) {
    for (int64_t i = 0; i < n; ++i) x[i] = (float)((double)x[i] * s);
}

void f32_to_bf16(const float* src, uint16_t* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] = bf16_of(src[i]);
}

void bf16_scale_bf16(const uint16_t* src, uint16_t* dst, int64_t n, float s) {
    for (int64_t i = 0; i < n; ++i) dst[i] = bf16_of(f32_of_bf16(src[i]) * s);
}

float absmax_f32(const float* x, int64_t n) {
    int64_t i = 0;
    float m = 0.0f;
#if defined(__x86_64__) && defined(__AVX2__)
    const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 acc = _mm256_setzero_ps();
    /* max(x, acc) returns acc when x is a NaN, as std::max(amax, |x|) keeps amax. */
    for (; i + 8 <= n; i += 8) acc = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + i), mask), acc);
    float l[8];
    _mm256_storeu_ps(l, acc);
    for (float v : l) m = std::max(m, v);
#endif
    for (; i < n; ++i) m = std::max(m, std::fabs(x[i]));
    return m;
}

void f32_to_e4m3(const float* s, uint8_t* d, int64_t n, float mul) {
    int64_t i = 0;
#if defined(__x86_64__) && defined(__AVX2__)
    /* Normal codes (|v| >= 2^-6) round the f32 mantissa to 3 bits to nearest even in the integer
     * domain (a carry moves into the exponent, as the scalar's q == 8 case does) and clamp at 0x7e;
     * subnormal codes are |v| * 2^9 rounded to nearest even, which is exact (a power-of-two scale)
     * and gives 0 below 2^-10 and 8 (the smallest normal) at the top, as the scalar's shift does.
     * NaN 0x7f, |v| >= 448 0x7e; the sign is or-ed into every code. */
    const __m256 mv = _mm256_set1_ps(mul);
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
#endif
    for (; i < n; ++i) d[i] = rad_f32_to_fp8e4m3(s[i] * mul);
}

/* Finiteness as an or over the exponent test, without an early exit, so that it vectorises. */
bool all_finite(const float* x, int64_t n) {
    uint32_t bad = 0;
    for (int64_t i = 0; i < n; ++i) bad |= (f32_bits(x[i]) & 0x7f800000u) == 0x7f800000u;
    return !bad;
}

bool bf16_all_finite(const uint16_t* x, int64_t n) {
    /* A 16-bit accumulator keeps the lanes 16 wide (a 32-bit one widens every element). */
    uint16_t bad = 0;
    for (int64_t i = 0; i < n; ++i) bad |= (uint16_t)((uint16_t)(x[i] & 0x7f80u) == 0x7f80u);
    return !bad;
}

bool to_bf16_finite(uint32_t dtype, const void* src, uint16_t* dst, int64_t n) {
    if (dtype != RAD_F32 && dtype != RAD_BF16 && dtype != RAD_F16) return false;
    if (dtype == RAD_BF16) {
        /* A finite bf16 rounds back to itself through f32. */
        if (!bf16_all_finite((const uint16_t*)src, n)) return false;
        std::memcpy(dst, src, (size_t)n * 2);
        return true;
    }
    constexpr int64_t kChunk = 4096;
    float buf[kChunk];
    const size_t esz = dtype == RAD_F32 ? 4 : 2;
    for (int64_t at = 0; at < n; at += kChunk) {
        const int64_t c = std::min(kChunk, n - at);
        const void* s = (const uint8_t*)src + (size_t)at * esz;
        const float* f = dtype == RAD_F32 ? (const float*)s : buf;
        if (dtype != RAD_F32) to_f32(dtype, s, buf, c);
        if (!all_finite(f, c)) return false;
        f32_to_bf16(f, dst + at, c);
        if (!bf16_all_finite(dst + at, c)) return false;
    }
    return true;
}

/* uint8_t(std::clamp(v * 255, 0, 255)) on finite v. GCC will not turn the clamp's float compares
 * into selects (they may trap, -ftrapping-math), so: the product, max with 0, min with 255 (the
 * same results after truncation; a -0 clamps to 0 either way), then truncation. */
void unit_to_u8(const float* src, uint8_t* dst, int64_t n) {
    int64_t i = 0;
#if defined(__x86_64__) && defined(__AVX2__)
    const __m256 k = _mm256_set1_ps(255.0f), lo = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src + i), k), lo), k);
        const __m256i c = _mm256_cvttps_epi32(v);
        const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
        _mm_storel_epi64((__m128i*)(dst + i), _mm_packus_epi16(p16, p16));
    }
#endif
    for (; i < n; ++i) dst[i] = uint8_t(std::clamp(src[i] * 255.0f, 0.0f, 255.0f));
}

bool unit_to_rgba8(uint32_t dtype, const void* src, int64_t pixels, int channels, uint8_t* rgba) {
    if ((dtype != RAD_F32 && dtype != RAD_BF16 && dtype != RAD_F16) || (channels != 3 && channels != 4))
        return false;
    constexpr int64_t kPix = 1024;
    float buf[kPix * 4];
    uint8_t u8[kPix * 4];
    const size_t esz = dtype == RAD_F32 ? 4 : 2;
    for (int64_t at = 0; at < pixels; at += kPix) {
        const int64_t c = std::min(kPix, pixels - at), m = c * channels;
        const void* s = (const uint8_t*)src + (size_t)(at * channels) * esz;
        const float* f = buf;
        if (dtype == RAD_F32) f = (const float*)s;
        else to_f32(dtype, s, buf, m);
        if (!all_finite(f, m)) return false;
        uint8_t* o = rgba + (size_t)at * 4;
        if (channels == 4) { unit_to_u8(f, o, m); continue; }
        unit_to_u8(f, u8, m);
        for (int64_t p = 0; p < c; ++p) {
            o[p * 4 + 0] = u8[p * 3 + 0];
            o[p * 4 + 1] = u8[p * 3 + 1];
            o[p * 4 + 2] = u8[p * 3 + 2];
            o[p * 4 + 3] = 255;   /* uint8_t(clamp(1.0f * 255, 0, 255)) */
        }
    }
    return true;
}

void axpy_f32(float* acc, const float* x, float w, int64_t n) {
    /* This file is built -ffp-contract=off: the unfused loop rounds the product, then the sum. */
    if (g_fma.load(std::memory_order_relaxed))
        for (int64_t i = 0; i < n; ++i) acc[i] = std::fma(x[i], w, acc[i]);
    else
        for (int64_t i = 0; i < n; ++i) acc[i] = acc[i] + x[i] * w;
}

void axpy_u8_i32(int32_t* acc, const uint8_t* x, int32_t k, int64_t n) {
    for (int64_t i = 0; i < n; ++i) acc[i] += (int32_t)x[i] * k;
}

void set_resize_fma(bool on) { g_fma.store(on, std::memory_order_relaxed); }
bool resize_fma() { return g_fma.load(std::memory_order_relaxed); }

}  /* namespace rad::simd */
