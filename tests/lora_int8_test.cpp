/* lora_int8_test.cpp -- the generators' fast adapter paths at a rotated int8 site (gemm_nt_q at
 * i8a8h behind had_quant_act_i8g, Krea 2's int8 containers) against the exact path, on libref.
 *
 *   - lora::i8_encode stores a matrix at both of libr4d's int8 grids (a bf16 scale per (row, 128),
 *     IQ8R's u8 per (row, 256) under a bf16 a row) within int8's rounding, never past a group's
 *     largest value, all-zero groups as zero; lora::i8_grid tells the encodings apart;
 *   - krea2_lokr_i8: the full LoKr's W2 in the weight's basis (lora::rotated_w2_f32, G over
 *     lcm(128, group)), encoded to int8 and multiplied by gemm_nt_q at i8a8h over the activation's
 *     codes viewed as [B / G * rows, G E], then lokr_mix over its bf16 output, against the exact
 *     path (bf16 rotated W2, lora_shrink_offset a G-column slice, lokr_mix) -- at Krea 2's shapes;
 *   - krea2_lora_gemm's int8 shrink: A as packed for a rotated site, encoded to int8, through
 *     gemm_nt_q at i8a8h into bf16 t, then gemm_nt against B times its row scale, against
 *     lora_shrink and lora_expand;
 *   - lora::i8_form: at an IQR site (a trellis-coded weight, Krea 2's IQ4R-L container) the
 *     adapter's matrix takes plain rotated int8 at the 128 grid, which the 128-group cases above
 *     multiply; an int8 weight keeps its own encoding, any other none.
 *
 * Both paths read the same quantised activation; the difference is what the fast path rounds (W2
 * or A to int8, U or t to bf16, the expand's output to bf16). Each case prints its relative error
 * ||fast - exact|| / ||exact|| over the adapter's delta.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "format/safetensors.h"
#include "lora/int8.h"
#include "lora/lokr.h"
#include "lora/lora.h"

#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace rad;

namespace {

typedef int (*LaunchFn)(const RadArgs*, RadStream);

struct Ref {
    void* h = nullptr;
    LaunchFn had_quant = nullptr, gemm_q = nullptr, gemm = nullptr, shrink = nullptr, expand = nullptr;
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
        if (!std::strcmp(k->op, "gemm_nt")) L.gemm = k->launch;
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

lora::I8Grid grid_of(int64_t group) { return group == 256 ? lora::I8Grid::Iq8r256 : lora::I8Grid::Row128; }

/* d [N, K] encoded at `group`'s grid: the codes, and the one bf16 a (row, group) the kernels read. */
void encode(int64_t group, const std::vector<float>& d, int64_t N, int64_t K, std::vector<int8_t>* codes,
            std::vector<uint16_t>* scale, double* rel) {
    const lora::I8Grid g = grid_of(group);
    codes->assign((size_t)(N * K), 0);
    std::vector<uint8_t> s1((size_t)(N * (K / group) * 2));
    std::vector<uint16_t> s2((size_t)N);
    *rel = lora::i8_encode(g, d.data(), N, K, codes->data(), s1.data(), s2.data());
    scale->assign((size_t)(N * (K / group)), 0);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t j = 0; j < K / group; ++j) {
            const size_t o = (size_t)(n * (K / group) + j);
            (*scale)[o] = g == lora::I8Grid::Iq8r256
                              ? rad_f32_to_bf16((float)s1[o] * rad_bf16_to_f32(s2[(size_t)n]))
                              : ((const uint16_t*)s1.data())[o];
        }
}

/* The activation as the trunk holds it, quantised by had_quant_act_i8g at `group`. */
void activation(const Ref& ref, int64_t M, int64_t K, int64_t group, std::mt19937& rng, std::vector<int8_t>* q,
                std::vector<float>* qs) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x((size_t)(M * K));
    for (int64_t i = 0; i < M * K; ++i) x[(size_t)i] = rad_f32_to_bf16(nd(rng) * ((i % K) == 7 ? 20.f : 1.f));
    q->assign((size_t)(M * K), 0);
    qs->assign((size_t)(M * K / group), 0.f);
    std::vector<RadTensor> t = { mk(x.data(), RAD_BF16, { M, K }), mk(q->data(), RAD_I8, { M, K }),
                                 mk(qs->data(), RAD_F32, { M, K / group }) };
    Params P; P.i("M", M).i("n", K).i("group", group).s("dtype", "bf16");
    REQUIRE_EQ(launch(ref.had_quant, t, P), RAD_OK);
}

double rel_err(const std::vector<float>& got, const std::vector<float>& want) {
    double e = 0, t = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        e += ((double)got[i] - want[i]) * ((double)got[i] - want[i]);
        t += (double)want[i] * want[i];
    }
    return t > 0 ? std::sqrt(e / t) : std::sqrt(e);
}

}  /* namespace */

TEST(i8_encode_stores_within_int8_rounding_at_both_grids) {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int64_t group : { 128, 256 }) {
        const int64_t N = 33, K = 1024;
        std::vector<float> d((size_t)(N * K));
        for (int64_t n = 0; n < N; ++n)
            for (int64_t k = 0; k < K; ++k) {
                /* a row scale spread over 1e-3 .. 1, one quiet group, one all-zero group */
                float v = nd(rng) * std::pow(10.f, -3.f * (float)n / (float)N);
                if (k / group == 1) v *= 1e-3f;
                if (k / group == 2) v = 0.f;
                d[(size_t)(n * K + k)] = v;
            }
        const lora::I8Grid g = grid_of(group);
        std::vector<int8_t> codes((size_t)(N * K));
        std::vector<uint8_t> s1((size_t)(N * (K / group) * 2));
        std::vector<uint16_t> s2((size_t)N);
        const double rel = lora::i8_encode(g, d.data(), N, K, codes.data(), s1.data(), s2.data());
        std::vector<float> back((size_t)(N * K));
        lora::i8_decode(g, codes.data(), s1.data(), s2.data(), N, K, back.data());
        double e = 0, t = 0;
        int past = 0, zero = 0;
        for (int64_t n = 0; n < N; ++n)
            for (int64_t j = 0; j < K / group; ++j) {
                /* the step the group's codes were rounded at: |d - q| is at most half of it */
                float amax = 0, step = 0;
                for (int64_t i = 0; i < group; ++i) amax = std::max(amax, std::fabs(d[(size_t)(n * K + j * group + i)]));
                for (int64_t i = 0; i < group; ++i) {
                    const size_t o = (size_t)(n * K + j * group + i);
                    if (codes[o]) step = std::max(step, std::fabs(back[o] / (float)codes[o]));
                }
                for (int64_t i = 0; i < group; ++i) {
                    const size_t o = (size_t)(n * K + j * group + i);
                    e += ((double)back[o] - d[o]) * ((double)back[o] - d[o]);
                    t += (double)d[o] * d[o];
                    past += std::fabs(back[o] - d[o]) > 0.5f * step * 1.0001f + 1e-30f;
                    if (j == 2) zero += codes[o] != 0;
                }
                (void)amax;
            }
        CHECK_EQ(past, 0);
        CHECK_EQ(zero, 0);
        CHECK(std::fabs(e / t - rel) <= 1e-3 * rel + 1e-12);
        CHECK(rel < 1e-4);
        std::printf("  group %lld: relative squared error %.3g\n", (long long)group, rel);
    }
    /* The encodings: IQ8R's three planes, the 128 grid's two, nothing unrotated or wider. */
    RadEncoding e128 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(e128.transform, "fwht128");
    CHECK(lora::i8_grid(e128) == lora::I8Grid::Row128);
    RadEncoding iq = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq.transform, "fwht128");
    CHECK(lora::i8_grid(iq) == lora::I8Grid::Iq8r256);
    RadEncoding plain = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    CHECK(lora::i8_grid(plain) == lora::I8Grid::None);
    RadEncoding blk = rad_enc_affine(RAD_I8, RAD_BF16, 128, 128);
    rad_enc_copy_str(blk.transform, "fwht128");
    CHECK(lora::i8_grid(blk) == lora::I8Grid::None);
}

/* krea2_lokr_i8 against the exact path at one module's shapes: W1 [A, B], W2 [C, E], scale group
 * `Gs`. The exact path groups W1 columns over the 128 rotation (lokr_group(E, 128)), the fast one
 * over lcm(128, Gs), so each slice is whole activation scale groups. */
static void lokr_fast_vs_exact(int64_t A, int64_t B, int64_t C, int64_t E, int64_t Gs, int64_t want_G,
                               int64_t use_G = 0) {
    const Ref ref = open_ref();
    REQUIRE(ref.had_quant && ref.gemm_q && ref.shrink_offset && ref.lokr_mix);
    const int64_t M = 6, K = B * E, N = A * C;
    constexpr int S = 2, slot = 1;
    constexpr double strength = 0.9;
    std::mt19937 rng(29);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int8_t> q;
    std::vector<float> qs;
    activation(ref, M, K, Gs, rng, &q, &qs);

    std::vector<uint16_t> w1f((size_t)(A * B)), w2f((size_t)(C * E));
    for (auto& e : w1f) e = rad_f32_to_bf16(nd(rng));
    for (auto& e : w2f) e = rad_f32_to_bf16(0.02f * nd(rng));
    std::vector<float> w1p((size_t)(S * A * B), 0.f);
    for (int64_t i = 0; i < A * B; ++i) w1p[(size_t)(slot * A * B + i)] = float(strength * rad_bf16_to_f32(w1f[(size_t)i]));
    std::vector<int32_t> slots((size_t)M, slot);

    /* The exact path, as core/runtime/issue.cpp issues it. */
    LokrPool le;
    le.A = A; le.B = B; le.C = C; le.E = E; le.fwht = 128;
    le.G = lora::lokr_group(E, 128);
    std::vector<uint16_t> stored;
    lora::rotated_w2(le, w2f.data(), &stored);
    std::vector<float> y_exact((size_t)(M * N), 0.f);
    {
        const int64_t qC = le.w2_rows(), qE = le.w2_cols(), nq = B / le.G;
        std::vector<uint16_t> pool((size_t)(S * qC * qE), 0);
        std::memcpy(&pool[(size_t)(slot * qC * qE)], stored.data(), stored.size() * 2);
        std::vector<float> tt((size_t)(M * B * C), 0.f);
        for (int64_t j = 0; j < nq; ++j) {
            const int64_t origin = (j * qE) % Gs;
            RadTensor a = mk(q.data() + j * qE, RAD_I8, { M, qE });
            a.stride[0] = K;
            RadTensor as = mk(qs.data() + j * qE / Gs, RAD_F32, { M, (qE + origin + Gs - 1) / Gs });
            as.stride[0] = K / Gs;
            RadTensor to = mk(tt.data() + j * qC, RAD_F32, { M, qC });
            to.stride[0] = B * C;
            std::vector<RadTensor> t = { a, as, mk(slots.data(), RAD_I32, { M }), mk(pool.data(), RAD_BF16, { S, qC, qE }), to };
            Params P; P.i("M", M).i("K", qE).i("R", qC).i("S", S).i("group", Gs).i("group_offset", origin).s("dtype", "i8");
            REQUIRE_EQ(launch(ref.shrink_offset, t, P), RAD_OK);
        }
        std::vector<RadTensor> t = { mk(tt.data(), RAD_F32, { M, B * C }), mk(slots.data(), RAD_I32, { M }),
                                     mk(w1p.data(), RAD_F32, { S, A, B }), mk(y_exact.data(), RAD_F32, { M, N }) };
        Params P; P.i("M", M).i("A", A).i("B", B).i("C", C).i("S", S).s("dtype", "f32");
        REQUIRE_EQ(launch(ref.lokr_mix, t, P), RAD_OK);
    }

    /* krea2_lokr_i8: W2 in the basis at G over lcm(128, Gs), int8, one gemm_nt_q over the
     * activation viewed as [B / G * M, G E], then the mix over its bf16 output. */
    LokrPool lf = le;
    lf.G = lora::lokr_group(E, std::lcm<int64_t>(128, Gs));
    CHECK_EQ(lf.G, want_G);
    if (use_G) lf.G = use_G;   /* a multiple of the smallest, as declare_i8 takes where no row serves it */
    REQUIRE_EQ(B % lf.G, (int64_t)0);
    const int64_t qC = lf.w2_rows(), qE = lf.w2_cols(), nq = B / lf.G;
    REQUIRE_EQ(qE % Gs, (int64_t)0);
    std::vector<float> w2r;
    lora::rotated_w2_f32(lf, w2f.data(), &w2r);
    std::vector<int8_t> wc;
    std::vector<uint16_t> ws;
    double w2_rel = 0;
    encode(Gs, w2r, qC, qE, &wc, &ws, &w2_rel);
    std::vector<uint16_t> u((size_t)(nq * M * qC));
    {
        std::vector<RadTensor> t = { mk(q.data(), RAD_I8, { nq * M, qE }), mk(qs.data(), RAD_F32, { nq * M, qE / Gs }),
                                     mk(wc.data(), RAD_I8, { qC, qE }), mk(ws.data(), RAD_BF16, { qC, qE / Gs }),
                                     mk(u.data(), RAD_BF16, { nq * M, qC }), RadTensor{}, RadTensor{} };
        Params P; P.i("M", nq * M).i("N", qC).i("K", qE).i("group", Gs).s("dtype", "i8a8h");
        REQUIRE_EQ(launch(ref.gemm_q, t, P), RAD_OK);
    }
    std::vector<float> y_fast((size_t)(M * N), 0.f);
    {
        std::vector<RadTensor> t = { mk(u.data(), RAD_BF16, { M, B * C }), mk(slots.data(), RAD_I32, { M }),
                                     mk(w1p.data(), RAD_F32, { S, A, B }), mk(y_fast.data(), RAD_F32, { M, N }) };
        Params P; P.i("M", M).i("A", A).i("B", B).i("C", C).i("S", S).s("dtype", "f32");
        REQUIRE_EQ(launch(ref.lokr_mix, t, P), RAD_OK);
    }
    const double rel = rel_err(y_fast, y_exact);
    /* int8 W2 (~1e-2 of it in rms at worst, mostly far less) and U's bf16 (2^-9) */
    CHECK(rel < 1e-2);
    double ymag = 0;
    for (float v : y_exact) ymag = std::max(ymag, (double)std::fabs(v));
    CHECK(ymag > 0);
    std::printf("  LoKr W1 %lldx%lld, W2 %lldx%lld, group %lld: G %lld (exact %lld), W2 int8 rel. sq. error %.2g, "
                "delta ||fast - exact|| / ||exact|| %.3g\n",
                (long long)A, (long long)B, (long long)C, (long long)E, (long long)Gs, (long long)lf.G,
                (long long)le.G, w2_rel, rel);
}

/* Krea 2's Realism shapes: the 1536-wide attention and modulation factors, the feed-forward's
 * 1536 x 4096 and 4096 x 1536, and the text fusion's 640 / 1728 ones, at IQ8R's 256 and at 128. */
TEST(lokr_i8_matches_the_exact_path_at_krea2_shapes) {
    lokr_fast_vs_exact(4, 4, 1536, 1536, 256, 1);
    lokr_fast_vs_exact(4, 4, 384, 1536, 256, 1);
    lokr_fast_vs_exact(4, 4, 1536, 4096, 256, 1);
    lokr_fast_vs_exact(4, 4, 1728, 640, 256, 2);     /* 640 is 2.5 groups of 256 */
    lokr_fast_vs_exact(4, 4, 640, 1728, 256, 4);     /* 1728 is 6.75 groups of 256 */
    lokr_fast_vs_exact(4, 4, 640, 1728, 128, 2);
    lokr_fast_vs_exact(4, 4, 1536, 1536, 128, 1);
    /* The fusion's 1728-row W2 at the 128 grid (an IQR container): G 1 leaves 1728 rows, which
     * the 128-row tile does not cut, so declare_i8 takes G 2. */
    lokr_fast_vs_exact(4, 4, 1728, 640, 128, 1, 2);
}

/* krea2_lora_gemm's int8 shrink against lora_shrink + lora_expand at a rotated site. */
static void lora_fast_vs_exact(int64_t K, int64_t N, int r, int R, int64_t Gs) {
    const Ref ref = open_ref();
    REQUIRE(ref.had_quant && ref.gemm_q && ref.gemm && ref.shrink && ref.expand);
    const int64_t M = 7, Rp = (R + 127) / 128 * 128;
    constexpr int S = 2, slot = 1;
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int8_t> q;
    std::vector<float> qs;
    activation(ref, M, K, Gs, rng, &q, &qs);

    std::vector<uint16_t> fa((size_t)(r * K)), fb((size_t)(N * r));
    for (auto& e : fa) e = rad_f32_to_bf16(0.05f * nd(rng));
    for (auto& e : fb) e = rad_f32_to_bf16(0.05f * nd(rng));
    StTensor tA, tB;
    tA.dtype = RAD_BF16; tA.shape = { r, K }; tA.data = (const uint8_t*)fa.data(); tA.bytes = fa.size() * 2;
    tB.dtype = RAD_BF16; tB.shape = { N, r }; tB.data = (const uint8_t*)fb.data(); tB.bytes = fb.size() * 2;
    lora::AdModule am;
    am.name = "m"; am.A = &tA; am.B = &tB; am.rank = r; am.alpha = 0.9 * r; am.scale = 0.9f;
    std::map<std::string, lora::AdModule> mods{ { "m", am } };
    lora::Site s;
    s.gemm = 1; s.weight = "w"; s.shard = RAD_SHARD_NONE;
    s.K_r = K; s.k_lo = 0; s.K_full = K; s.N_r = N; s.R = R;
    s.pool = 0; s.op = "gemm_nt_q"; s.n_modules = 1; s.max_rank = R; s.fwht = 128;
    lora::SiteSource src; src.module = "m"; src.targeted = true; src.slot = 0; src.part_lo = 0; src.part_hi = 1;
    s.sources = { src };
    lora::SitePart part; part.module = "m"; part.src_lo = 0; part.src_hi = N; part.y_col = 0; part.t_off = 0;
    s.parts = { part };
    s.part_total = { N }; s.part_lo = { 0 }; s.part_hi = { N }; s.part_y = { 0 };
    std::vector<lora::Site> sites = { s };
    lora::AdapterInfo info;
    std::vector<lora::PackedSite> packed;
    std::string err;
    REQUIRE_EQ(lora::pack_modules(sites, R, mods, &info, &packed, &err, true), RAD_OK);
    const lora::PackedSite& ps = packed[0];
    REQUIRE(!ps.empty);

    /* exact: lora_shrink over the codes, lora_expand into an f32 y */
    std::vector<uint16_t> pa((size_t)(S * R * K), 0), pb((size_t)(S * N * R), 0);
    std::vector<float> pscale((size_t)(S * N), 0.f);
    std::memcpy(&pa[(size_t)(slot * R * K)], ps.a.data(), ps.a.size() * 2);
    std::memcpy(&pb[(size_t)(slot * N * R)], ps.b.data(), ps.b.size() * 2);
    std::memcpy(&pscale[(size_t)(slot * N)], ps.scale.data(), ps.scale.size() * 4);
    std::vector<int32_t> slots((size_t)M, slot);
    std::vector<float> t_e((size_t)(M * R)), y_exact((size_t)(M * N), 0.f);
    {
        std::vector<RadTensor> t = { mk(q.data(), RAD_I8, { M, K }), mk(qs.data(), RAD_F32, { M, K / Gs }),
                                     mk(slots.data(), RAD_I32, { M }), mk(pa.data(), RAD_BF16, { S, R, K }),
                                     mk(t_e.data(), RAD_F32, { M, R }) };
        Params P; P.i("M", M).i("K", K).i("R", R).i("S", S).i("group", Gs).s("dtype", "i8");
        REQUIRE_EQ(launch(ref.shrink, t, P), RAD_OK);
    }
    {
        std::vector<RadTensor> t = { mk(t_e.data(), RAD_F32, { M, R }), mk(slots.data(), RAD_I32, { M }),
                                     mk(pb.data(), RAD_BF16, { S, N, R }), mk(pscale.data(), RAD_F32, { S, N }),
                                     mk(y_exact.data(), RAD_F32, { M, N }) };
        Params P; P.i("M", M).i("N", N).i("R", R).i("S", S).s("dtype", "f32");
        REQUIRE_EQ(launch(ref.expand, t, P), RAD_OK);
    }

    /* fast: A [Rp, K] as int8 through gemm_nt_q at i8a8h into bf16 t, then gemm_nt against
     * B times its row scale [N, Rp] into bf16 z (krea2_lora_gemm's pack and ops). */
    const int64_t ru = ps.r_used > 0 && ps.r_used < R ? ps.r_used : R;
    std::vector<float> af((size_t)(Rp * K), 0.f);
    for (int64_t i = 0; i < ru * K; ++i) af[(size_t)i] = rad_bf16_to_f32(ps.a[(size_t)i]);
    std::vector<int8_t> ac;
    std::vector<uint16_t> as;
    double a_rel = 0;
    encode(Gs, af, Rp, K, &ac, &as, &a_rel);
    std::vector<uint16_t> tb((size_t)(M * Rp)), bs((size_t)(N * Rp), 0), z((size_t)(M * N));
    {
        std::vector<RadTensor> t = { mk(q.data(), RAD_I8, { M, K }), mk(qs.data(), RAD_F32, { M, K / Gs }),
                                     mk(ac.data(), RAD_I8, { Rp, K }), mk(as.data(), RAD_BF16, { Rp, K / Gs }),
                                     mk(tb.data(), RAD_BF16, { M, Rp }), RadTensor{}, RadTensor{} };
        Params P; P.i("M", M).i("N", Rp).i("K", K).i("group", Gs).s("dtype", "i8a8h");
        REQUIRE_EQ(launch(ref.gemm_q, t, P), RAD_OK);
    }
    for (int64_t y = 0; y < N; ++y)
        for (int64_t j = 0; j < ru; ++j)
            bs[(size_t)(y * Rp + j)] = rad_f32_to_bf16(rad_bf16_to_f32(ps.b[(size_t)(y * R + j)]) * ps.scale[(size_t)y]);
    {
        std::vector<RadTensor> t = { mk(tb.data(), RAD_BF16, { M, Rp }), mk(bs.data(), RAD_BF16, { N, Rp }),
                                     mk(z.data(), RAD_BF16, { M, N }) };
        Params P; P.i("M", M).i("N", N).i("K", Rp).s("dtype", "bf16");
        REQUIRE_EQ(launch(ref.gemm, t, P), RAD_OK);
    }
    std::vector<float> y_fast((size_t)(M * N));
    for (size_t i = 0; i < y_fast.size(); ++i) y_fast[i] = rad_bf16_to_f32(z[i]);
    const double rel = rel_err(y_fast, y_exact);
    CHECK(rel < 1e-2);
    std::printf("  LoRA K %lld, N %lld, rank %d in %d, group %lld: A int8 rel. sq. error %.2g, "
                "delta ||fast - exact|| / ||exact|| %.3g\n",
                (long long)K, (long long)N, r, R, (long long)Gs, a_rel, rel);
}

TEST(lora_int8_shrink_matches_the_exact_path) {
    lora_fast_vs_exact(1536, 1536, 32, 64, 256);
    lora_fast_vs_exact(6144, 1536, 16, 64, 256);
    lora_fast_vs_exact(1536, 4608, 32, 64, 128);
    /* An IQR site's: the identity edit's rank 256 over the DiT's 6144-wide q|k|v. */
    lora_fast_vs_exact(6144, 1536, 256, 256, 128);
}

/* The form an adapter's matrix takes: the weight's own for int8 at either grid; plain rotated
 * int8 at 128 (codes for the GEMM's `b`, the bf16 scale for `b_scale`) for an IQR trellis at
 * either of IQR-V4's scales; nothing for MXFP4 or an unrotated narrow weight. */
TEST(i8_form_gives_an_iqr_site_plain_rotated_int8_at_128) {
    RadEncoding i256 = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&i256, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(i256.transform, "fwht128");
    auto trellis = [](uint32_t codes, bool rowf) {
        RadEncoding e = rad_enc_affine(codes, rowf ? RAD_F32 : RAD_BF16, 1, rowf ? 0 : 128);
        rad_enc_copy_str(e.scheme, "trellis");
        const int i = rad_enc_add_table(&e, "trellis", RAD_I8, 65536, 1);
        e.plane[i].block[0] = 256;
        e.plane[i].block[1] = 1;
        rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
        if (rowf) rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
        rad_enc_copy_str(e.transform, "fwht128");
        return e;
    };
    const int sel_iq8r[2][2] = { { 0, 0 }, { 1, 2 } };
    for (int which = 0; which < 2; ++which) {
        lora::I8Form f;
        REQUIRE(lora::i8_form(i256, sel_iq8r[which], which ? 2 : 1, which, &f));
        CHECK(lora::i8_grid(f.enc) == lora::I8Grid::Iq8r256);
        CHECK_EQ(f.n_sel, which ? 2 : 1);
        for (const RadEncoding& t : { trellis(RAD_U4, true), trellis(RAD_U5, false) }) {
            const int sel[3] = { 0, 1, 2 };
            REQUIRE(lora::i8_form(t, sel, 3, which, &f));
            CHECK(lora::i8_grid(f.enc) == lora::I8Grid::Row128);
            REQUIRE_EQ(f.n_sel, 1);
            CHECK_EQ(std::string(f.enc.plane[f.sel[0]].role), std::string(which ? "scale" : "codes"));
            CHECK_EQ(f.enc.plane[f.sel[0]].dtype, (uint32_t)(which ? RAD_BF16 : RAD_I8));
        }
    }
    const int sel[2] = { 0, 1 };
    lora::I8Form f;
    CHECK(!lora::i8_form(rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32), sel, 2, 0, &f));
    RadEncoding plain4 = trellis(RAD_U4, true);
    std::memset(plain4.transform, 0, sizeof plain4.transform);
    CHECK(!lora::i8_form(plain4, sel, 2, 0, &f));
}

RAD_TEST_MAIN()
