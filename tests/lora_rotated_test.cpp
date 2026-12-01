/* lora_rotated_test.cpp -- a runtime LoRA over a GEMM whose weight is stored in the "fwht128" basis
 * (rotated int8, gemm_nt_q at i8a8h behind had_quant_act_i8g), on libref.
 *
 * The GEMM's `a` there is not the activation x but the int8 codes of x H (H the unnormalised
 * 128-wide Sylvester Hadamard, block-diagonal along K) with an f32 scale per (row, 128), and the
 * shrink reads those same codes. The core packs A in the weight's basis, A H / 128
 * (lora::to_fwht_basis, through lora::pack_modules for a site with fwht = 128), so that
 * (A H / 128)(H x) = A x. Held here:
 *
 *   - pack_modules writes, for a rotated site, bf16(A H / 128) from the file's values;
 *   - lora_shrink over the rotated codes and the packed A' equals, to A' 's bf16 rounding, the same
 *     shrink over the unrotated activation those codes stand for (the dequantised codes times
 *     H / 128) and the file's A -- the same quantised activation, read in the two bases;
 *   - the whole site, gemm_nt_q at i8a8h then lora_expand, equals a double-precision W x + s B A x
 *     computed from the dequantised, unrotated weight and activation;
 *   - a full LoKr's W2 over one column slice of the activation (the exact path's U, K = E a whole
 *     number of 128-blocks): W2 H / 128 against the rotated slice equals W2 against the unrotated;
 *   - a full LoKr whose E is not whole 128-blocks (Krea 2's text fusion down projection: W1 4 x 4,
 *     W2 640 x 1728 over 6912 columns), run as the exact path runs it -- B / G shrinks over G E
 *     columns against lora::rotated_w2's [G C, G E] factor, then lokr_mix -- after the rotated
 *     GEMM, equals W x + s (W1 (x) W2) x in double; also at G = 4 and across scale-group origins.
 *
 * The site is held at both scale groups: 128, and IQ8R's 256, where one activation scale (and one
 * weight scale) covers two 128-wide rotation blocks. The basis A is packed in is the rotation's,
 * 128 wide, whatever the group; the shrink multiplies each code by its group's scale either way.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "format/safetensors.h"
#include "lora/lora.h"
#include "lora/lokr.h"

#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace rad;

namespace {

typedef int (*LaunchFn)(const RadArgs*, RadStream);

struct Ref {
    void* h = nullptr;
    LaunchFn had_quant = nullptr, gemm_q = nullptr, shrink = nullptr, expand = nullptr;
    LaunchFn shrink_offset = nullptr, lokr_mix = nullptr;
};

Ref open_ref() {
    Ref L;
    std::vector<std::string> paths;
    if (const char* home = std::getenv("RADIANCE_HOME")) paths.push_back(std::string(home) + "/kernels/libref.so");
    paths.push_back("radiance_home/kernels/libref.so");
    paths.push_back("build/radiance_home/kernels/libref.so");
    for (auto& p : paths)
        if ((L.h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL))) break;
    if (!L.h) return L;
    auto open = (int (*)(void))dlsym(L.h, "rad_plugin_open");
    if (open && open() < 0) return L;
    auto cnt = (int (*)(void))dlsym(L.h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(L.h, "rad_kernel_at");
    if (!cnt || !at) return L;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || !k->op || !k->launch) continue;
        if (!std::strcmp(k->op, "had_quant_act_i8g")) L.had_quant = k->launch;
        if (!std::strcmp(k->op, "gemm_nt_q")) L.gemm_q = k->launch;
        if (!std::strcmp(k->op, "lora_shrink")) L.shrink = k->launch;
        if (!std::strcmp(k->op, "lora_expand")) L.expand = k->launch;
        if (!std::strcmp(k->op, "lora_shrink_offset")) L.shrink_offset = k->launch;
        if (!std::strcmp(k->op, "lokr_mix")) L.lokr_mix = k->launch;
    }
    return L;
}

RadTensor mk(const void* data, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = const_cast<void*>(data);
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t s = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.shape[i] = shape[(size_t)i]; t.stride[i] = s; s *= shape[(size_t)i]; }
    return t;
}

struct Params {
    std::vector<RadParam> p;
    std::vector<std::string> keep;
    Params() { keep.reserve(8); }
    Params& i(const char* k, long long v) { RadParam q{}; q.key = k; q.kind = RAD_P_INT; q.ival = v; p.push_back(q); return *this; }
    Params& s(const char* k, const char* v) {
        keep.emplace_back(v);
        RadParam q{}; q.key = k; q.kind = RAD_P_STR; q.sval = keep.back().c_str(); p.push_back(q);
        return *this;
    }
};

int launch(LaunchFn fn, std::vector<RadTensor>& t, Params& P) {
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size(); a.p = P.p.data(); a.n_p = (int)P.p.size(); a.world_size = 1;
    return fn(&a, nullptr);
}

/* x -> x H / 128 block-wise in double: the inverse of the activation's rotation (H H = 128 I). */
void unrotate(std::vector<double>& v, int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c0 = 0; c0 < cols; c0 += 128) {
            double* b = &v[(size_t)(r * cols + c0)];
            for (int64_t h = 1; h < 128; h <<= 1)
                for (int64_t i = 0; i < 128; i += h << 1)
                    for (int64_t j = i; j < i + h; ++j) { const double x = b[j], y = b[j + h]; b[j] = x + y; b[j + h] = x - y; }
            for (int i = 0; i < 128; ++i) b[i] /= 128.0;
        }
}

/* One site of one module over the whole weight: what build_sites makes for an unsharded plain
 * GEMM, here with the weight's fwht128 basis. */
lora::Site one_site(int64_t K, int64_t N, int R) {
    lora::Site s;
    s.gemm = 1; s.weight = "w"; s.shard = RAD_SHARD_NONE;
    s.K_r = K; s.k_lo = 0; s.K_full = K; s.N_r = N; s.R = R;
    s.pool = 0; s.op = "gemm_nt_q"; s.n_modules = 1; s.max_rank = R; s.fwht = 128;
    lora::SiteSource src; src.module = "m"; src.targeted = true; src.slot = 0; src.part_lo = 0; src.part_hi = 1;
    s.sources = { src };
    lora::SitePart part; part.module = "m"; part.src_lo = 0; part.src_hi = N; part.y_col = 0; part.t_off = 0;
    s.parts = { part };
    s.part_total = { N }; s.part_lo = { 0 }; s.part_hi = { N }; s.part_y = { 0 };
    return s;
}

}  /* namespace */

TEST(to_fwht_basis_is_the_weight_transform) {
    /* fwhtN's v = w H / N (rad_encoding.h) and the activation's x H: <v, x H> = <w, x>. */
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w(256), x(256), v, xh;
    for (auto& e : w) e = nd(rng);
    for (auto& e : x) e = nd(rng);
    v = w;
    lora::to_fwht_basis(v.data(), 1, 256, 128);
    xh = x;
    lora::to_fwht_basis(xh.data(), 1, 256, 128);
    for (auto& e : xh) e *= 128.0f;                  /* the activation's unnormalised H */
    double a = 0, b = 0, mag = 0;
    for (int k = 0; k < 256; ++k) { a += (double)w[k] * x[k]; b += (double)v[k] * xh[k]; mag += std::fabs(w[k] * x[k]); }
    CHECK_NEAR(a, b, 1e-5 * mag);
    /* Twice is 1/128 of the identity: H H = 128 I. */
    std::vector<float> u = v;
    lora::to_fwht_basis(u.data(), 1, 256, 128);
    for (int k = 0; k < 256; ++k) CHECK_NEAR(u[k] * 128.0f, w[k], 1e-5f);
}

/* The site at scale group G: 128 (a bf16 scale per [1 x 128]), or IQ8R's 256 (a u8 scale per
 * [1 x 256] under a bf16 one a row, served as their product, the one bf16 a (row, 256) libr4d's
 * layout multiplies out). The rotation, and so the adapter's basis, is 128 wide either way; the
 * activation then carries one scale per (row, G) over two rotation blocks at 256, which the shrink
 * reads as it reads any group. */
static void rotated_site(const int64_t G) {
    const Ref ref = open_ref();
    REQUIRE(ref.had_quant && ref.gemm_q && ref.shrink && ref.expand);
    constexpr int64_t M = 37, N = 160;
    const int64_t K = G == 256 ? 512 : 384;
    constexpr int R = 16, S = 2, slot = 1;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);

    /* The activation as the trunk holds it (bf16), with an outlier column for the rotation to
     * spread, then had_quant_act_i8g: codes of x H and an f32 scale per (row, G). */
    std::vector<uint16_t> x((size_t)(M * K));
    for (int64_t i = 0; i < M * K; ++i) x[(size_t)i] = rad_f32_to_bf16(nd(rng) * ((i % K) == 5 ? 20.f : 1.f));
    std::vector<int8_t> q((size_t)(M * K));
    std::vector<float> qs((size_t)(M * K / G));
    {
        std::vector<RadTensor> t = { mk(x.data(), RAD_BF16, { M, K }), mk(q.data(), RAD_I8, { M, K }),
                                     mk(qs.data(), RAD_F32, { M, K / G }) };
        Params P; P.i("M", M).i("n", K).i("group", G).s("dtype", "bf16");
        REQUIRE_EQ(launch(ref.had_quant, t, P), RAD_OK);
    }
    /* What those codes stand for, unrotated: x_u = (codes * scale) H / 128. */
    std::vector<double> xu((size_t)(M * K));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t k = 0; k < K; ++k) xu[(size_t)(m * K + k)] = (double)q[(size_t)(m * K + k)] * qs[(size_t)(m * K / G + k / G)];
    unrotate(xu, M, K);

    /* The weight stored as the converter stores fwht128 int8: v = w H / 128, int8 codes with a
     * bf16 scale per [1 x G] (at 256 the u8 times the row's bf16, rounded once to the bf16 the
     * layout serves). Its unrotated value, for the reference, is dequant(v) H. */
    std::vector<float> w((size_t)(N * K));
    for (auto& e : w) e = 0.05f * nd(rng);
    std::vector<float> v = w;
    lora::to_fwht_basis(v.data(), N, K, 128);
    std::vector<int8_t> wc((size_t)(N * K));
    std::vector<uint16_t> ws((size_t)(N * K / G));
    std::vector<double> wu((size_t)(N * K));
    for (int64_t n = 0; n < N; ++n) {
        float rmax = 0;
        for (int64_t k = 0; k < K; ++k) rmax = std::max(rmax, std::fabs(v[(size_t)(n * K + k)]));
        const float s2 = rad_bf16_to_f32(rad_f32_to_bf16(rmax / (127.f * 255.f)));
        for (int64_t g = 0; g < K / G; ++g) {
            float amax = 0;
            for (int i = 0; i < G; ++i) amax = std::max(amax, std::fabs(v[(size_t)(n * K + g * G + i)]));
            uint16_t sb = rad_f32_to_bf16(amax / 127.f);
            if (G == 256) {
                const float u8 = std::min(255.f, std::max(1.f, std::ceil(amax / 127.f / s2)));
                sb = rad_f32_to_bf16(u8 * s2);
            }
            const float sc = rad_bf16_to_f32(sb);
            ws[(size_t)(n * K / G + g)] = sb;
            for (int i = 0; i < G; ++i) {
                const size_t o = (size_t)(n * K + g * G + i);
                float r = std::nearbyintf(v[o] / sc);
                r = std::min(127.f, std::max(-127.f, r));
                wc[o] = (int8_t)r;
                wu[o] = (double)r * sc * 128.0;    /* dequant(v) times 128, unrotated below */
            }
        }
    }
    unrotate(wu, N, K);

    /* The adapter as a file holds it: lora_A [r, K], lora_B [N, r] bf16, alpha 2r. */
    constexpr int r = 12;
    std::vector<uint16_t> fa((size_t)(r * K)), fb((size_t)(N * r));
    for (auto& e : fa) e = rad_f32_to_bf16(0.05f * nd(rng));
    for (auto& e : fb) e = rad_f32_to_bf16(0.05f * nd(rng));
    StTensor tA, tB;
    tA.dtype = RAD_BF16; tA.shape = { r, K }; tA.data = (const uint8_t*)fa.data(); tA.bytes = fa.size() * 2;
    tB.dtype = RAD_BF16; tB.shape = { N, r }; tB.data = (const uint8_t*)fb.data(); tB.bytes = fb.size() * 2;
    lora::AdModule am;
    am.name = "m"; am.A = &tA; am.B = &tB; am.rank = r; am.alpha = 2.0 * r; am.scale = 2.0f;
    std::map<std::string, lora::AdModule> mods{ { "m", am } };

    std::vector<lora::Site> sites = { one_site(K, N, R) };
    lora::AdapterInfo info;
    std::vector<lora::PackedSite> packed;
    std::string err;
    REQUIRE_EQ(lora::pack_modules(sites, R, mods, &info, &packed, &err), RAD_OK);
    REQUIRE_EQ(packed.size(), (size_t)1);
    const lora::PackedSite& ps = packed[0];
    REQUIRE(!ps.empty);
    /* The packed A is bf16(A H / 128) of the file's values; rows past r are zero. */
    {
        std::vector<float> want((size_t)(r * K));
        for (size_t i = 0; i < want.size(); ++i) want[i] = rad_bf16_to_f32(fa[i]);
        lora::to_fwht_basis(want.data(), r, K, 128);
        int bad = 0;
        for (int64_t j = 0; j < R; ++j)
            for (int64_t k = 0; k < K; ++k) {
                const uint16_t got = ps.a[(size_t)(j * K + k)];
                const uint16_t exp = j < r ? rad_f32_to_bf16(want[(size_t)(j * K + k)]) : 0;
                bad += got != exp;
            }
        CHECK_EQ(bad, 0);
    }

    /* The pools of S slots with the adapter in `slot`, and every row of the pass in it. */
    std::vector<uint16_t> pa((size_t)(S * R * K), 0), pb((size_t)(S * N * R), 0), pa_u((size_t)(S * R * K), 0);
    std::vector<float> pscale((size_t)(S * N), 0.f);
    std::memcpy(&pa[(size_t)(slot * R * K)], ps.a.data(), ps.a.size() * 2);
    std::memcpy(&pb[(size_t)(slot * N * R)], ps.b.data(), ps.b.size() * 2);
    std::memcpy(&pscale[(size_t)(slot * N)], ps.scale.data(), ps.scale.size() * 4);
    for (int64_t j = 0; j < r; ++j)
        std::memcpy(&pa_u[(size_t)((slot * R + j) * K)], &fa[(size_t)(j * K)], (size_t)K * 2);
    std::vector<int32_t> slots((size_t)M, slot);

    /* t' = A' (codes * scale): the rotated site's shrink. */
    std::vector<float> t_rot((size_t)(M * R)), t_unr((size_t)(M * R));
    {
        std::vector<RadTensor> t = { mk(q.data(), RAD_I8, { M, K }), mk(qs.data(), RAD_F32, { M, K / G }),
                                     mk(slots.data(), RAD_I32, { M }), mk(pa.data(), RAD_BF16, { S, R, K }),
                                     mk(t_rot.data(), RAD_F32, { M, R }) };
        Params P; P.i("M", M).i("K", K).i("R", R).i("S", S).i("group", G).s("dtype", "i8");
        REQUIRE_EQ(launch(ref.shrink, t, P), RAD_OK);
    }
    /* t = A x_u: the same LoRA over the unrotated activation the same codes stand for. */
    {
        std::vector<float> xf(xu.begin(), xu.end());
        std::vector<RadTensor> t = { mk(xf.data(), RAD_F32, { M, K }), RadTensor{},
                                     mk(slots.data(), RAD_I32, { M }), mk(pa_u.data(), RAD_BF16, { S, R, K }),
                                     mk(t_unr.data(), RAD_F32, { M, R }) };
        Params P; P.i("M", M).i("K", K).i("R", R).i("S", S).i("group", 0).s("dtype", "f32");
        REQUIRE_EQ(launch(ref.shrink, t, P), RAD_OK);
    }
    /* A' differs from A H / 128 by one bf16 rounding an element (2^-9 relative), so t' from t by
     * at most 2^-9 sum |A'_jk x'_k| plus the f32 sums' own error. */
    double worst = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t j = 0; j < R; ++j) {
            double mag = 0;
            for (int64_t k = 0; k < K; ++k)
                mag += std::fabs(rad_bf16_to_f32(pa[(size_t)((slot * R + j) * K + k)]) *
                                 (double)q[(size_t)(m * K + k)] * qs[(size_t)(m * K / G + k / G)]);
            const double tol = std::ldexp(1.0, -9) * mag + 2 * (K + 2) * std::ldexp(1.0, -24) * 128 * mag + 1e-12;
            const double e = std::fabs((double)t_rot[(size_t)(m * R + j)] - t_unr[(size_t)(m * R + j)]);
            worst = std::max(worst, e / tol);
            CHECK(e <= tol);
            if (j >= r) CHECK_EQ(t_rot[(size_t)(m * R + j)], 0.0f);
        }
    std::printf("  group %lld: rotated vs unrotated shrink: worst %.3f of the bound\n", (long long)G, worst);

    /* The whole site: y = gemm_nt_q i8a8h (codes, scale, v) then y += s B t'. */
    std::vector<uint16_t> y((size_t)(M * N));
    {
        std::vector<RadTensor> t = { mk(q.data(), RAD_I8, { M, K }), mk(qs.data(), RAD_F32, { M, K / G }),
                                     mk(wc.data(), RAD_I8, { N, K }), mk(ws.data(), RAD_BF16, { N, K / G }),
                                     mk(y.data(), RAD_BF16, { M, N }), RadTensor{}, RadTensor{} };
        Params P; P.i("M", M).i("N", N).i("K", K).i("group", G).s("dtype", "i8a8h");
        REQUIRE_EQ(launch(ref.gemm_q, t, P), RAD_OK);
    }
    {
        std::vector<RadTensor> t = { mk(t_rot.data(), RAD_F32, { M, R }), mk(slots.data(), RAD_I32, { M }),
                                     mk(pb.data(), RAD_BF16, { S, N, R }), mk(pscale.data(), RAD_F32, { S, N }),
                                     mk(y.data(), RAD_BF16, { M, N }) };
        Params P; P.i("M", M).i("N", N).i("R", R).i("S", S).s("dtype", "bf16");
        REQUIRE_EQ(launch(ref.expand, t, P), RAD_OK);
    }
    /* Against W_u x_u + 2 B (A x_u) in double. y is bf16 twice rounded (the GEMM's output, then
     * the expand's sum), so 2^-8 of |y| a rounding, plus the shrink's bound carried through B. */
    int bad = 0;
    double worst_y = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            double base = 0, bmag = 0, delta = 0, dmag = 0;
            for (int64_t k = 0; k < K; ++k) {
                base += wu[(size_t)(n * K + k)] * xu[(size_t)(m * K + k)];
                bmag += std::fabs(wu[(size_t)(n * K + k)] * xu[(size_t)(m * K + k)]);
            }
            for (int64_t j = 0; j < r; ++j) {
                double tj = 0, tm = 0;
                for (int64_t k = 0; k < K; ++k) {
                    tj += rad_bf16_to_f32(fa[(size_t)(j * K + k)]) * xu[(size_t)(m * K + k)];
                    tm += std::fabs(rad_bf16_to_f32(fa[(size_t)(j * K + k)]) * xu[(size_t)(m * K + k)]);
                }
                const double bj = rad_bf16_to_f32(fb[(size_t)(n * r + j)]);
                delta += bj * tj;
                dmag += std::fabs(bj) * tm;
            }
            const double want = base + 2.0 * delta;
            const double got = rad_bf16_to_f32(y[(size_t)(m * N + n)]);
            const double tol = std::ldexp(1.0, -8) * (2 * std::fabs(want) + 1e-3) + 1e-5 * bmag +
                               2.0 * std::ldexp(1.0, -8) * dmag;
            worst_y = std::max(worst_y, std::fabs(got - want) / tol);
            bad += !(std::fabs(got - want) <= tol);
        }
    CHECK_EQ(bad, 0);
    std::printf("  group %lld: rotated site vs W x + s B A x: worst %.3f of the bound\n", (long long)G, worst_y);
}

TEST(rotated_lora_over_a_rotated_int8_gemm_matches_the_unrotated_reference) { rotated_site(128); }

/* IQ8R's layout: a 256-wide scale group over the same 128-wide rotation. */
TEST(rotated_lora_over_an_iq8r_gemm_matches_the_unrotated_reference) { rotated_site(256); }

TEST(lokr_w2_over_a_rotated_column_slice) {
    /* The exact full-LoKr path's U[m, j, c] = sum_e x(m, j E + e) W2[c, e], one shrink a W1
     * column over the activation's columns [j E, (j + 1) E). With E a whole number of 128-blocks
     * the slice is rotated by its own blocks, so W2 H / 128 meets it as A' does. */
    const Ref ref = open_ref();
    REQUIRE(ref.had_quant && ref.shrink);
    constexpr int64_t M = 9, Bk = 2, E = 256, K = Bk * E, C = 32;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x((size_t)(M * K));
    for (auto& e : x) e = rad_f32_to_bf16(nd(rng));
    std::vector<int8_t> q((size_t)(M * K));
    std::vector<float> qs((size_t)(M * K / 128));
    {
        std::vector<RadTensor> t = { mk(x.data(), RAD_BF16, { M, K }), mk(q.data(), RAD_I8, { M, K }),
                                     mk(qs.data(), RAD_F32, { M, K / 128 }) };
        Params P; P.i("M", M).i("n", K).i("group", 128).s("dtype", "bf16");
        REQUIRE_EQ(launch(ref.had_quant, t, P), RAD_OK);
    }
    std::vector<double> xu((size_t)(M * K));
    for (int64_t i = 0; i < M * K; ++i) xu[(size_t)i] = (double)q[(size_t)i] * qs[(size_t)(i / 128)];
    unrotate(xu, M, K);
    std::vector<float> w2((size_t)(C * E));
    for (auto& e : w2) e = rad_bf16_to_f32(rad_f32_to_bf16(0.05f * nd(rng)));
    std::vector<float> w2r = w2;
    lora::to_fwht_basis(w2r.data(), C, E, 128);
    std::vector<uint16_t> pool((size_t)(C * E));
    for (size_t i = 0; i < pool.size(); ++i) pool[i] = rad_f32_to_bf16(w2r[i]);
    std::vector<int32_t> slots((size_t)M, 0);
    for (int64_t j = 0; j < Bk; ++j) {
        std::vector<float> u((size_t)(M * C));
        RadTensor a = mk(q.data() + j * E, RAD_I8, { M, E });
        a.stride[0] = K;
        RadTensor as = mk(qs.data() + j * E / 128, RAD_F32, { M, E / 128 });
        as.stride[0] = K / 128;
        std::vector<RadTensor> t = { a, as, mk(slots.data(), RAD_I32, { M }), mk(pool.data(), RAD_BF16, { 1, C, E }),
                                     mk(u.data(), RAD_F32, { M, C }) };
        Params P; P.i("M", M).i("K", E).i("R", C).i("S", 1).i("group", 128).s("dtype", "i8");
        REQUIRE_EQ(launch(ref.shrink, t, P), RAD_OK);
        int bad = 0;
        for (int64_t m = 0; m < M; ++m)
            for (int64_t c = 0; c < C; ++c) {
                double want = 0, mag = 0;
                for (int64_t e = 0; e < E; ++e) {
                    want += (double)w2[(size_t)(c * E + e)] * xu[(size_t)(m * K + j * E + e)];
                    mag += std::fabs(rad_bf16_to_f32(pool[(size_t)(c * E + e)]) * (double)q[(size_t)(m * K + j * E + e)] *
                                     qs[(size_t)((m * K + j * E + e) / 128)]);
                }
                const double tol = std::ldexp(1.0, -9) * mag + 1e-4 * mag * std::ldexp(1.0, -8) + 1e-12;
                bad += !(std::fabs((double)u[(size_t)(m * C + c)] - want) <= tol);
            }
        CHECK_EQ(bad, 0);
    }
}

/* The exact full-LoKr path at a rotated site whose W2 width E does not tile the 128-block:
 * G = lokr_group(E, 128) W1 columns a shrink, W2 as lora::rotated_w2 stores it, the shrinks'
 * outputs side by side in t and lokr_mix over them (core/runtime/issue.cpp issues the same), on top
 * of the rotated int8 GEMM at scale group Gs. */
static void lokr_rotated_site(int64_t A, int64_t B, int64_t C, int64_t E, int64_t Gs, int64_t want_G) {
    const Ref ref = open_ref();
    REQUIRE(ref.had_quant && ref.gemm_q && ref.shrink_offset && ref.lokr_mix);
    const int64_t M = 5, K = B * E, N = A * C;
    REQUIRE_EQ(K % Gs, (int64_t)0);
    constexpr int S = 2, slot = 1;
    constexpr double strength = 0.8;
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 1.f);

    std::vector<uint16_t> x((size_t)(M * K));
    for (int64_t i = 0; i < M * K; ++i) x[(size_t)i] = rad_f32_to_bf16(nd(rng) * ((i % K) == 7 ? 20.f : 1.f));
    std::vector<int8_t> q((size_t)(M * K));
    std::vector<float> qs((size_t)(M * K / Gs));
    {
        std::vector<RadTensor> t = { mk(x.data(), RAD_BF16, { M, K }), mk(q.data(), RAD_I8, { M, K }),
                                     mk(qs.data(), RAD_F32, { M, K / Gs }) };
        Params P; P.i("M", M).i("n", K).i("group", Gs).s("dtype", "bf16");
        REQUIRE_EQ(launch(ref.had_quant, t, P), RAD_OK);
    }
    std::vector<double> xu((size_t)(M * K));
    for (int64_t i = 0; i < M * K; ++i) xu[(size_t)i] = (double)q[(size_t)i] * qs[(size_t)(i / Gs)];
    unrotate(xu, M, K);

    /* The base weight, fwht128 int8 with a bf16 scale per [1 x Gs], and its unrotated value. */
    std::vector<float> v((size_t)(N * K));
    for (auto& e : v) e = 0.02f * nd(rng);
    lora::to_fwht_basis(v.data(), N, K, 128);
    std::vector<int8_t> wc((size_t)(N * K));
    std::vector<uint16_t> ws((size_t)(N * K / Gs));
    std::vector<double> wu((size_t)(N * K));
    for (int64_t g = 0; g < N * K / Gs; ++g) {
        float amax = 0;
        for (int64_t i = 0; i < Gs; ++i) amax = std::max(amax, std::fabs(v[(size_t)(g * Gs + i)]));
        ws[(size_t)g] = rad_f32_to_bf16(amax / 127.f);
        const float sc = rad_bf16_to_f32(ws[(size_t)g]);
        for (int64_t i = 0; i < Gs; ++i) {
            const size_t o = (size_t)(g * Gs + i);
            const float r = std::min(127.f, std::max(-127.f, std::nearbyintf(v[o] / sc)));
            wc[o] = (int8_t)r;
            wu[o] = (double)r * sc * 128.0;
        }
    }
    unrotate(wu, N, K);

    /* The LoKr as the file holds it (bf16 W1 [A, B], W2 [C, E]) and its pool. */
    std::vector<uint16_t> w1f((size_t)(A * B)), w2f((size_t)(C * E));
    for (auto& e : w1f) e = rad_f32_to_bf16(nd(rng));
    for (auto& e : w2f) e = rad_f32_to_bf16(0.02f * nd(rng));
    LokrPool lp;
    lp.A = A; lp.B = B; lp.C = C; lp.E = E; lp.fwht = 128;
    lp.G = lora::lokr_group(E, 128);
    REQUIRE_EQ(lp.G, want_G);
    REQUIRE_EQ(B % lp.G, (int64_t)0);
    REQUIRE_EQ(lp.w2_cols() % 128, (int64_t)0);
    std::vector<uint16_t> stored;
    lora::rotated_w2(lp, w2f.data(), &stored);
    const int64_t qC = lp.w2_rows(), qE = lp.w2_cols(), nq = B / lp.G;
    REQUIRE_EQ((int64_t)stored.size(), qC * qE);
    std::vector<uint16_t> pool((size_t)(S * qC * qE), 0);
    std::memcpy(&pool[(size_t)(slot * qC * qE)], stored.data(), stored.size() * 2);
    std::vector<float> w1p((size_t)(S * A * B), 0.f);
    for (int64_t i = 0; i < A * B; ++i) w1p[(size_t)(slot * A * B + i)] = float(strength * rad_bf16_to_f32(w1f[(size_t)i]));
    std::vector<int32_t> slots((size_t)M, slot);

    std::vector<uint16_t> y((size_t)(M * N));
    {
        std::vector<RadTensor> t = { mk(q.data(), RAD_I8, { M, K }), mk(qs.data(), RAD_F32, { M, K / Gs }),
                                     mk(wc.data(), RAD_I8, { N, K }), mk(ws.data(), RAD_BF16, { N, K / Gs }),
                                     mk(y.data(), RAD_BF16, { M, N }), RadTensor{}, RadTensor{} };
        Params P; P.i("M", M).i("N", N).i("K", K).i("group", Gs).s("dtype", "i8a8h");
        REQUIRE_EQ(launch(ref.gemm_q, t, P), RAD_OK);
    }
    std::vector<uint16_t> y_base = y;
    /* Shrink j over columns [j G E, (j + 1) G E), its scales from the group holding the slice's
     * first column at the slice's origin within it; G C outputs at t's column j G C. */
    std::vector<float> tt((size_t)(M * B * C), 0.f);
    for (int64_t j = 0; j < nq; ++j) {
        const int64_t origin = (j * qE) % Gs;
        RadTensor a = mk(q.data() + j * qE, RAD_I8, { M, qE });
        a.stride[0] = K;
        const int64_t ncol = (qE + origin + Gs - 1) / Gs;
        RadTensor as = mk(qs.data() + j * qE / Gs, RAD_F32, { M, ncol });
        as.stride[0] = K / Gs;
        RadTensor to = mk(tt.data() + j * qC, RAD_F32, { M, qC });
        to.stride[0] = B * C;
        std::vector<RadTensor> t = { a, as, mk(slots.data(), RAD_I32, { M }), mk(pool.data(), RAD_BF16, { S, qC, qE }), to };
        Params P; P.i("M", M).i("K", qE).i("R", qC).i("S", S).i("group", Gs).i("group_offset", origin).s("dtype", "i8");
        REQUIRE_EQ(launch(ref.shrink_offset, t, P), RAD_OK);
    }
    {
        std::vector<RadTensor> t = { mk(tt.data(), RAD_F32, { M, B * C }), mk(slots.data(), RAD_I32, { M }),
                                     mk(w1p.data(), RAD_F32, { S, A, B }), mk(y.data(), RAD_BF16, { M, N }) };
        Params P; P.i("M", M).i("A", A).i("B", B).i("C", C).i("S", S).s("dtype", "bf16");
        REQUIRE_EQ(launch(ref.lokr_mix, t, P), RAD_OK);
    }

    /* Against W_u x_u + s (W1 (x) W2) x_u in double. Each U element carries the stored factor's
     * bf16 rounding, at most 2^-9 of sum |stored| |code * scale| over its slice (umag); y is bf16
     * rounded twice (the GEMM's output, then the mix's sum). */
    std::vector<double> u((size_t)(M * B * C)), umag((size_t)(M * B * C));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t j = 0; j < B; ++j)
            for (int64_t c = 0; c < C; ++c) {
                double acc = 0;
                for (int64_t e = 0; e < E; ++e)
                    acc += (double)rad_bf16_to_f32(w2f[(size_t)(c * E + e)]) * xu[(size_t)(m * K + j * E + e)];
                u[(size_t)((m * B + j) * C + c)] = acc;
                const int64_t qj = j / lp.G, r = j % lp.G;
                double mag = 0;
                for (int64_t k = 0; k < qE; ++k) {
                    const int64_t col = qj * qE + k;
                    mag += std::fabs((double)rad_bf16_to_f32(stored[(size_t)((r * C + c) * qE + k)]) *
                                     q[(size_t)(m * K + col)] * qs[(size_t)((m * K + col) / Gs)]);
                }
                umag[(size_t)((m * B + j) * C + c)] = mag;
            }
    int bad = 0, visible = 0;
    double worst = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            const int64_t i = n / C, c = n % C;
            double base = 0, bmag = 0, delta = 0, dmag = 0;
            for (int64_t k = 0; k < K; ++k) {
                base += wu[(size_t)(n * K + k)] * xu[(size_t)(m * K + k)];
                bmag += std::fabs(wu[(size_t)(n * K + k)] * xu[(size_t)(m * K + k)]);
            }
            for (int64_t j = 0; j < B; ++j) {
                const double w1 = strength * rad_bf16_to_f32(w1f[(size_t)(i * B + j)]);
                delta += w1 * u[(size_t)((m * B + j) * C + c)];
                dmag += std::fabs(w1) * umag[(size_t)((m * B + j) * C + c)];
            }
            const double want = base + delta;
            const double got = rad_bf16_to_f32(y[(size_t)(m * N + n)]);
            const double gb = rad_bf16_to_f32(y_base[(size_t)(m * N + n)]);
            const double tol = std::ldexp(1.0, -8) * (2 * std::fabs(want) + 1e-3) + 1e-5 * bmag +
                               std::ldexp(1.0, -8) * dmag;
            worst = std::max(worst, std::fabs(got - want) / tol);
            bad += !(std::fabs(got - want) <= tol);
            visible += std::fabs(gb - want) > tol;     /* the delta is not lost in the tolerance */
        }
    CHECK_EQ(bad, 0);
    CHECK(visible > M * N / 2);
    std::printf("  LoKr W1 %lldx%lld, W2 %lldx%lld, group %lld: G %lld, worst %.3f of the bound, delta visible at %d of %lld\n",
                (long long)A, (long long)B, (long long)C, (long long)E, (long long)Gs, (long long)lp.G, worst, visible,
                (long long)(M * N));
}

/* Krea 2's text fusion down projection: W1 4 x 4, W2 640 x 1728 over 6912 columns, at the 128
 * group and IQ8R's 256 (where the second shrink's slice starts mid-group: 3456 = 13.5 x 256). */
TEST(lokr_w2_1728_wide_over_a_rotated_int8_gemm) { lokr_rotated_site(4, 4, 640, 1728, 128, 2); }
TEST(lokr_w2_1728_wide_over_an_iq8r_gemm) { lokr_rotated_site(4, 4, 640, 1728, 256, 2); }

/* E = 96 shares 32 with 128: four W1 columns a shrink, 384 wide, origins 0 and 128 at group 256. */
TEST(lokr_w2_96_wide_groups_four_columns) {
    lokr_rotated_site(3, 8, 24, 96, 128, 4);
    lokr_rotated_site(3, 8, 24, 96, 256, 4);
}

TEST(lokr_group_is_one_unless_rotated_and_not_whole_blocks) {
    CHECK_EQ(lora::lokr_group(1728, 0), (int64_t)1);     /* unrotated: as before */
    CHECK_EQ(lora::lokr_group(640, 128), (int64_t)1);    /* 5 blocks: the 1728-row gate / up */
    CHECK_EQ(lora::lokr_group(1536, 128), (int64_t)1);
    CHECK_EQ(lora::lokr_group(1728, 128), (int64_t)2);
    CHECK_EQ(lora::lokr_group(96, 128), (int64_t)4);
    CHECK_EQ(lora::lokr_group(1, 128), (int64_t)128);
    /* At G = 1 the stored factor is W2 H / 128 itself, as before the grouping existed. */
    LokrPool lp; lp.C = 3; lp.E = 256; lp.fwht = 128; lp.G = 1;
    std::vector<uint16_t> w2((size_t)(lp.C * lp.E)), got;
    for (size_t i = 0; i < w2.size(); ++i) w2[i] = rad_f32_to_bf16(std::sin(0.37f * (float)i));
    std::vector<float> want((size_t)(lp.C * lp.E));
    for (size_t i = 0; i < want.size(); ++i) want[i] = rad_bf16_to_f32(w2[i]);
    lora::to_fwht_basis(want.data(), lp.C, lp.E, 128);
    lora::rotated_w2(lp, w2.data(), &got);
    REQUIRE_EQ(got.size(), want.size());
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) bad += got[i] != rad_f32_to_bf16(want[i]);
    CHECK_EQ(bad, 0);
}

RAD_TEST_MAIN()
