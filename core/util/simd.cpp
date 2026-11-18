/* util/simd.cpp -- see simd.h. Built with -ffp-contract=off (core/CMakeLists.txt). */
#include "simd.h"
#include "rad_plugin.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define RAD_SIMD_X86 1
#define RAD_AVX2 __attribute__((target("avx2,fma,f16c")))
#endif

namespace rad::simd {
namespace {

bool detect() {
#ifdef RAD_SIMD_X86
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}
const bool kAvx2 = detect();
std::atomic<bool> g_fma{true};   /* --resize-fma's default */

#ifdef RAD_SIMD_X86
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
/* F16C's widening is exact except that it quiets a signalling NaN; rad_f16_to_f32 keeps the
 * payload as it is, so NaN lanes are rebuilt from the bits. */
RAD_AVX2 void to_f32_f16_v(const uint16_t* s, float* d, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i*)(s + i));
        const __m256i w = _mm256_cvtepu16_epi32(h);
        const __m256i a = _mm256_and_si256(w, _mm256_set1_epi32(0x7fff));
        const __m256i nan = _mm256_cmpgt_epi32(a, _mm256_set1_epi32(0x7c00));
        const __m256i bits = _mm256_or_si256(
            _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(w, _mm256_set1_epi32(0x8000)), 16),
                            _mm256_set1_epi32(0x7f800000)),
            _mm256_slli_epi32(_mm256_and_si256(w, _mm256_set1_epi32(0x3ff)), 13));
        const __m256i r = _mm256_blendv_epi8(_mm256_castps_si256(_mm256_cvtph_ps(h)), bits, nan);
        _mm256_storeu_ps(d + i, _mm256_castsi256_ps(r));
    }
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
/* A float is finite when its exponent is not all ones. */
RAD_AVX2 bool all_finite_v(const float* x, int64_t n) {
    const __m256i e = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i u = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(x + i)), e);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(u, e));
    }
    if (!_mm256_testz_si256(bad, bad)) return false;
    for (; i < n; ++i) if (!std::isfinite(x[i])) return false;
    return true;
}
RAD_AVX2 bool bf16_all_finite_v(const uint16_t* x, int64_t n) {
    const __m256i e = _mm256_set1_epi16(0x7f80);
    __m256i bad = _mm256_setzero_si256();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i u = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(x + i)), e);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi16(u, e));
    }
    if (!_mm256_testz_si256(bad, bad)) return false;
    for (; i < n; ++i) if ((x[i] & 0x7f80) == 0x7f80) return false;
    return true;
}
/* uint8_t(std::clamp(v * 255, 0, 255)) on finite v: the product, max with 0, min with 255 (the
 * same IEEE operations as the clamp), then truncation. */
RAD_AVX2 void unit_to_u8_v(const float* s, uint8_t* d, int64_t n) {
    const __m256 k = _mm256_set1_ps(255.0f), lo = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(s + i), k), lo), k);
        const __m256i c = _mm256_cvttps_epi32(v);
        const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
        _mm_storel_epi64((__m128i*)(d + i), _mm_packus_epi16(p16, p16));
    }
    for (; i < n; ++i) d[i] = uint8_t(std::clamp(s[i] * 255.0f, 0.0f, 255.0f));
}
RAD_AVX2 void axpy_v(float* acc, const float* x, float w, int64_t n) {
    const __m256 wv = _mm256_set1_ps(w);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(acc + i, _mm256_add_ps(_mm256_loadu_ps(acc + i), _mm256_mul_ps(_mm256_loadu_ps(x + i), wv)));
    for (; i < n; ++i) acc[i] = acc[i] + x[i] * w;
}
RAD_AVX2 void axpy_fma_v(float* acc, const float* x, float w, int64_t n) {
    const __m256 wv = _mm256_set1_ps(w);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(_mm256_loadu_ps(x + i), wv, _mm256_loadu_ps(acc + i)));
    for (; i < n; ++i) acc[i] = std::fma(x[i], w, acc[i]);
}
RAD_AVX2 void axpy_u8_v(int32_t* acc, const uint8_t* x, int32_t k, int64_t n) {
    const __m256i kv = _mm256_set1_epi32(k);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(x + i)));
        __m256i* a = (__m256i*)(acc + i);
        _mm256_storeu_si256(a, _mm256_add_epi32(_mm256_loadu_si256(a), _mm256_mullo_epi32(v, kv)));
    }
    for (; i < n; ++i) acc[i] += (int32_t)x[i] * k;
}
#endif

}  /* namespace */

bool vectorised() { return kAvx2; }

bool to_f32(uint32_t dtype, const void* src, float* dst, int64_t n) {
    const uint16_t* h = (const uint16_t*)src;
    switch (dtype) {
        case RAD_BF16:
#ifdef RAD_SIMD_X86
            if (kAvx2) { to_f32_bf16_v(h, dst, n); return true; }
#endif
            for (int64_t i = 0; i < n; ++i) dst[i] = rad_bf16_to_f32(h[i]);
            return true;
        case RAD_F16:
#ifdef RAD_SIMD_X86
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
#ifdef RAD_SIMD_X86
    if (kAvx2) { scale_f32_d_v(x, n, s); return; }
#endif
    for (int64_t i = 0; i < n; ++i) x[i] = (float)(x[i] * s);
}

void f32_to_bf16(const float* src, uint16_t* dst, int64_t n) {
#ifdef RAD_SIMD_X86
    if (kAvx2) { f32_to_bf16_v(src, dst, n); return; }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = rad_f32_to_bf16(src[i]);
}

void bf16_scale_bf16(const uint16_t* src, uint16_t* dst, int64_t n, float s) {
#ifdef RAD_SIMD_X86
    if (kAvx2) { bf16_scale_bf16_v(src, dst, n, s); return; }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = rad_f32_to_bf16(rad_bf16_to_f32(src[i]) * s);
}

float absmax_f32(const float* x, int64_t n) {
#ifdef RAD_SIMD_X86
    if (kAvx2) return absmax_v(x, n);
#endif
    float m = 0.0f;
    for (int64_t i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
    return m;
}

void f32_to_e4m3(const float* src, uint8_t* dst, int64_t n, float mul) {
#ifdef RAD_SIMD_X86
    if (kAvx2) { f32_to_e4m3_v(src, dst, n, mul); return; }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = rad_f32_to_fp8e4m3(src[i] * mul);
}

bool all_finite(const float* x, int64_t n) {
#ifdef RAD_SIMD_X86
    if (kAvx2) return all_finite_v(x, n);
#endif
    for (int64_t i = 0; i < n; ++i) if (!std::isfinite(x[i])) return false;
    return true;
}

bool bf16_all_finite(const uint16_t* x, int64_t n) {
#ifdef RAD_SIMD_X86
    if (kAvx2) return bf16_all_finite_v(x, n);
#endif
    for (int64_t i = 0; i < n; ++i) if ((x[i] & 0x7f80) == 0x7f80) return false;
    return true;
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

void unit_to_u8(const float* src, uint8_t* dst, int64_t n) {
#ifdef RAD_SIMD_X86
    if (kAvx2) { unit_to_u8_v(src, dst, n); return; }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = uint8_t(std::clamp(src[i] * 255.0f, 0.0f, 255.0f));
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
    const bool fused = g_fma.load(std::memory_order_relaxed);
#ifdef RAD_SIMD_X86
    if (kAvx2) { fused ? axpy_fma_v(acc, x, w, n) : axpy_v(acc, x, w, n); return; }
#endif
    if (fused) for (int64_t i = 0; i < n; ++i) acc[i] = std::fma(x[i], w, acc[i]);
    else for (int64_t i = 0; i < n; ++i) acc[i] = acc[i] + x[i] * w;
}

void axpy_u8_i32(int32_t* acc, const uint8_t* x, int32_t k, int64_t n) {
#ifdef RAD_SIMD_X86
    if (kAvx2) { axpy_u8_v(acc, x, k, n); return; }
#endif
    for (int64_t i = 0; i < n; ++i) acc[i] += (int32_t)x[i] * k;
}

void set_resize_fma(bool on) { g_fma.store(on, std::memory_order_relaxed); }
bool resize_fma() { return g_fma.load(std::memory_order_relaxed); }

}  /* namespace rad::simd */
