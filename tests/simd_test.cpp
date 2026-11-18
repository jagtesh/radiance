/* simd_test -- util/simd.h's vector forms give the scalar code's bits.
 *
 * Every primitive is run over random values and the edges (zero, signed zero, subnormals, ties,
 * saturation, NaN, infinity) at lengths that leave a scalar tail, and compared bit for bit with
 * the scalar expression it replaces. Also: kvsave's piecewise checksum against the whole one. On a
 * CPU without AVX2 the scalar forms are compared with themselves, which still checks the plumbing.
 */
#include "rad_test.h"

#include "mempress/kvsave.h"
#include "rad_plugin.h"
#include "util/simd.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace rad;

namespace {

uint32_t g_seed = 0x9e3779b9u;
uint32_t next() { g_seed ^= g_seed << 13; g_seed ^= g_seed >> 17; g_seed ^= g_seed << 5; return g_seed; }

bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

/* Random bit patterns, values in a modest range, and the edges; odd length. */
std::vector<float> sample_floats() {
    std::vector<float> f;
    const float edges[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 448.0f, 449.0f, 464.0f, 480.0f, -500.0f, 1e30f,
                            -1e30f, 3.4e38f, 65504.0f, 65520.0f, std::ldexp(1.0f, -6), std::ldexp(1.0f, -7),
                            std::ldexp(1.0f, -9), std::ldexp(1.0f, -10), std::ldexp(1.5f, -10),
                            std::ldexp(1.0f, -11), std::ldexp(3.0f, -10), std::ldexp(1.0f, -14),
                            std::ldexp(1.0f, -24), std::ldexp(1.0f, -25), 1.0625f, 1.1875f,
                            1.0f / 255.0f, 254.999f, 255.0f, 256.0f, 0.99999994f, 1.0000001f,
                            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::signaling_NaN(), std::numeric_limits<float>::denorm_min(),
                            std::numeric_limits<float>::max(), std::numeric_limits<float>::min() };
    for (float e : edges) f.push_back(e);
    for (int i = 0; i < 40000; ++i) {
        uint32_t u = next();
        float x;
        std::memcpy(&x, &u, 4);
        if (i % 3 == 0) f.push_back(x);
        else if (i % 3 == 1) f.push_back((float)((int)(next() % 2000001) - 1000000) * std::ldexp(1.0f, (int)(next() % 40) - 30));
        else f.push_back((float)(next() % 1000003) / 1000000.0f - 0.0001f);   /* around [0, 1] */
    }
    f.push_back(0.25f);   /* a tail of 1 past the 8-lane blocks */
    return f;
}

std::vector<float> finite_of(const std::vector<float>& f) {
    std::vector<float> o;
    for (float x : f) if (std::isfinite(x)) o.push_back(x);
    return o;
}

}  /* namespace */

TEST(simd_conversions_give_the_scalar_bits) {
    const std::vector<float> f = sample_floats();
    const int64_t n = (int64_t)f.size();
    std::vector<uint16_t> b(n), bs(n), bi(n);
    simd::f32_to_bf16(f.data(), b.data(), n);
    for (int64_t i = 0; i < n; ++i) CHECK_EQ((int)b[(size_t)i], (int)rad_f32_to_bf16(f[(size_t)i]));
    std::vector<float> back(n);
    REQUIRE(simd::to_f32(RAD_BF16, b.data(), back.data(), n));
    for (int64_t i = 0; i < n; ++i) CHECK(same(back[(size_t)i], rad_bf16_to_f32(b[(size_t)i])));
    REQUIRE(simd::to_f32(RAD_F32, f.data(), back.data(), n));
    for (int64_t i = 0; i < n; ++i) CHECK(same(back[(size_t)i], f[(size_t)i]));
    CHECK(!simd::to_f32(RAD_F8E4M3, f.data(), back.data(), 1));
    simd::bf16_scale_bf16(b.data(), bs.data(), n, 0.3f);
    for (int64_t i = 0; i < n; ++i) CHECK_EQ((int)bs[(size_t)i], (int)rad_f32_to_bf16(rad_bf16_to_f32(b[(size_t)i]) * 0.3f));
    bi = b;   /* in place, as rebalance runs it */
    simd::bf16_scale_bf16(bi.data(), bi.data(), n, 7.5f);
    for (int64_t i = 0; i < n; ++i) CHECK_EQ((int)bi[(size_t)i], (int)rad_f32_to_bf16(rad_bf16_to_f32(b[(size_t)i]) * 7.5f));
    std::vector<float> sc(f);
    simd::scale_f32_d(sc.data(), n, 1.3);
    for (int64_t i = 0; i < n; ++i) {
        const float want = (float)(f[(size_t)i] * 1.3);
        CHECK(same(sc[(size_t)i], want) || (std::isnan(want) && std::isnan(sc[(size_t)i])));
    }
    std::vector<uint8_t> e8(n);
    for (const float mul : { 1.0f, 37.5f, 1.0f / 448.0f }) {
        simd::f32_to_e4m3(f.data(), e8.data(), n, mul);
        for (int64_t i = 0; i < n; ++i) CHECK_EQ((int)e8[(size_t)i], (int)rad_f32_to_fp8e4m3(f[(size_t)i] * mul));
    }
    const std::vector<float> fin = finite_of(f);
    float want = 0.0f;
    for (float x : fin) want = std::max(want, std::fabs(x));
    CHECK_EQ(simd::absmax_f32(fin.data(), (int64_t)fin.size()), want);
    CHECK_EQ(simd::absmax_f32(fin.data(), 0), 0.0f);
}

/* Every f16 code, NaN payloads included (F16C alone would quiet a signalling NaN). */
TEST(simd_f16_widening_is_exact_for_every_code) {
    std::vector<uint16_t> h(65536 + 3);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (uint16_t)i;
    std::vector<float> f(h.size());
    REQUIRE(simd::to_f32(RAD_F16, h.data(), f.data(), (int64_t)h.size()));
    for (size_t i = 0; i < h.size(); ++i) CHECK(same(f[i], rad_f16_to_f32(h[i])));
}

TEST(simd_finiteness_matches_isfinite) {
    std::vector<float> f = finite_of(sample_floats());
    CHECK(simd::all_finite(f.data(), (int64_t)f.size()));
    CHECK(simd::all_finite(f.data(), 0));
    for (float bad : { std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                       std::numeric_limits<float>::quiet_NaN() })
        for (size_t at : { (size_t)0, (size_t)7, (size_t)8, f.size() - 1 }) {   /* in a block and in the tail */
            std::vector<float> g(f);
            g[at] = bad;
            CHECK(!simd::all_finite(g.data(), (int64_t)g.size()));
        }
    std::vector<uint16_t> b(65536 + 5);
    for (size_t i = 0; i < b.size(); ++i) b[i] = (uint16_t)i;
    for (size_t i = 0; i < b.size(); ++i)
        CHECK_EQ(simd::bf16_all_finite(&b[i], 1), (bool)std::isfinite(rad_bf16_to_f32(b[i])));
    std::vector<uint16_t> ok;
    for (uint16_t x : b) if (std::isfinite(rad_bf16_to_f32(x))) ok.push_back(x);
    CHECK(simd::bf16_all_finite(ok.data(), (int64_t)ok.size()));
    for (size_t at : { (size_t)0, (size_t)15, (size_t)16, ok.size() - 1 }) {
        std::vector<uint16_t> g(ok);
        g[at] = 0x7f80;
        CHECK(!simd::bf16_all_finite(g.data(), (int64_t)g.size()));
    }
}

/* The conditioning rows' conversion: the scalar loop's bf16 where it succeeds, false exactly
 * where the scalar loop would throw. */
TEST(simd_to_bf16_finite_matches_the_scalar_loop) {
    const std::vector<float> fin = finite_of(sample_floats());
    std::vector<float> small;   /* within bf16's range, so nothing overflows */
    for (float x : fin) if (std::fabs(x) < 1e38f) small.push_back(x);
    const int64_t n = (int64_t)small.size();
    std::vector<uint16_t> out(n), h(n), b(n);
    REQUIRE(simd::to_bf16_finite(RAD_F32, small.data(), out.data(), n));
    for (int64_t i = 0; i < n; ++i) CHECK_EQ((int)out[(size_t)i], (int)rad_f32_to_bf16(small[(size_t)i]));
    for (int64_t i = 0; i < n; ++i) {
        h[(size_t)i] = rad_f32_to_f16(small[(size_t)i]);
        if ((h[(size_t)i] & 0x7c00) == 0x7c00) h[(size_t)i] = 0x3c00;   /* f16 overflow: keep finite */
        b[(size_t)i] = rad_f32_to_bf16(small[(size_t)i]);
    }
    REQUIRE(simd::to_bf16_finite(RAD_F16, h.data(), out.data(), n));
    for (int64_t i = 0; i < n; ++i) CHECK_EQ((int)out[(size_t)i], (int)rad_f32_to_bf16(rad_f16_to_f32(h[(size_t)i])));
    REQUIRE(simd::to_bf16_finite(RAD_BF16, b.data(), out.data(), n));
    for (int64_t i = 0; i < n; ++i) CHECK_EQ((int)out[(size_t)i], (int)b[(size_t)i]);
    /* An input NaN, an input infinity, an f32 that rounds up to bf16 infinity. */
    for (float bad : { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 3.4e38f }) {
        std::vector<float> g(small);
        g[(size_t)n / 2] = bad;
        CHECK(!simd::to_bf16_finite(RAD_F32, g.data(), out.data(), n));
    }
    CHECK(!simd::to_bf16_finite(RAD_I8, small.data(), out.data(), 1));
}

TEST(simd_unit_pixels_match_the_scalar_truncation) {
    const std::vector<float> fin = finite_of(sample_floats());
    const int64_t n = (int64_t)fin.size();
    std::vector<uint8_t> u(n);
    simd::unit_to_u8(fin.data(), u.data(), n);
    for (int64_t i = 0; i < n; ++i)
        CHECK_EQ((int)u[(size_t)i], (int)uint8_t(std::clamp(fin[(size_t)i] * 255.0f, 0.0f, 255.0f)));
    /* RGBA8 from 3 and 4 channels, f32 / bf16 / f16, over more than one 1024-pixel chunk. */
    std::vector<float> px;
    for (int i = 0; i < 2500 * 4; ++i) px.push_back((float)(next() % 1200001) / 1000000.0f - 0.1f);
    for (int ch : { 3, 4 }) {
        const int64_t pixels = (int64_t)px.size() / 4;
        std::vector<float> src(px.begin(), px.begin() + pixels * ch);
        std::vector<uint16_t> sb(src.size()), sh(src.size());
        for (size_t i = 0; i < src.size(); ++i) { sb[i] = rad_f32_to_bf16(src[i]); sh[i] = rad_f32_to_f16(src[i]); }
        for (uint32_t dt : { (uint32_t)RAD_F32, (uint32_t)RAD_BF16, (uint32_t)RAD_F16 }) {
            const void* p = dt == RAD_F32 ? (const void*)src.data() : dt == RAD_BF16 ? (const void*)sb.data() : (const void*)sh.data();
            std::vector<uint8_t> rgba((size_t)pixels * 4);
            REQUIRE(simd::unit_to_rgba8(dt, p, pixels, ch, rgba.data()));
            for (int64_t i = 0; i < pixels; ++i)
                for (int c = 0; c < 4; ++c) {
                    float v = 1.0f;
                    if (c < ch) v = rad_load_f32(p, dt, i * ch + c);
                    CHECK_EQ((int)rgba[(size_t)(i * 4 + c)], (int)uint8_t(std::clamp(v * 255.0f, 0.0f, 255.0f)));
                }
        }
        std::vector<float> bad(src);
        bad[bad.size() - 1] = std::numeric_limits<float>::infinity();
        std::vector<uint8_t> rgba((size_t)pixels * 4);
        CHECK(!simd::unit_to_rgba8(RAD_F32, bad.data(), pixels, ch, rgba.data()));
    }
}

/* The resizes' tap accumulation: separate rounding by default, one fused rounding with the
 * experimental option; integers exactly. */
TEST(simd_axpy_matches_the_scalar_tap_sums) {
    const std::vector<float> fin = finite_of(sample_floats());
    std::vector<float> x;
    for (float v : fin) if (std::fabs(v) < 1e6f) x.push_back(v);
    const int64_t n = (int64_t)x.size();
    const float taps[] = { 0.7f, -0.13f, 0.0f, -0.0f, 1e-3f, 0.4300001f };
    REQUIRE(simd::resize_fma());   /* --resize-fma's default */
    for (int fused = 0; fused < 2; ++fused) {
        simd::set_resize_fma(fused != 0);
        std::vector<float> acc((size_t)n, 0.0f), want((size_t)n, 0.0f);
        for (int t = 0; t < 6; ++t) {
            const float* xs = x.data() + t;   /* misaligned, shifted inputs */
            simd::axpy_f32(acc.data(), xs, taps[t], n - 6);
            for (int64_t i = 0; i < n - 6; ++i) {
                volatile float prod = xs[i] * taps[t];   /* rounded on its own */
                want[(size_t)i] = fused ? std::fma(xs[i], taps[t], want[(size_t)i]) : want[(size_t)i] + prod;
            }
        }
        for (int64_t i = 0; i < n - 6; ++i) CHECK(same(acc[(size_t)i], want[(size_t)i]));
    }
    simd::set_resize_fma(true);
    std::vector<uint8_t> u((size_t)1003);
    for (auto& v : u) v = (uint8_t)next();
    std::vector<int32_t> ia(u.size(), 1 << 21), iw(u.size(), 1 << 21);
    for (int32_t k : { 4194304, -123456, 77, 0 }) {
        simd::axpy_u8_i32(ia.data(), u.data(), k, (int64_t)u.size());
        for (size_t i = 0; i < u.size(); ++i) iw[i] += (int32_t)u[i] * k;
    }
    CHECK(ia == iw);
}

TEST(kvsave_checksum_in_pieces_equals_the_whole) {
    std::vector<unsigned char> b((size_t)(1 << 20) + 37);
    for (auto& v : b) v = (unsigned char)next();
    for (size_t len : { (size_t)0, (size_t)1, (size_t)31, (size_t)32, (size_t)1000, b.size() }) {
        const uint64_t whole = mp::kvsave_sum(b.data(), len);
        for (size_t piece : { (size_t)32, (size_t)4096, (size_t)65536 }) {
            mp::KvSum s;
            size_t at = 0;
            while (len - at > piece) { s.update(b.data() + at, piece); at += piece; }
            s.update(b.data() + at, len - at);
            CHECK_EQ(s.finish(), whole);
        }
    }
}

RAD_TEST_MAIN()
