/* lora_givens_test.cpp -- a runtime LoRA over a ParoQuant-rotated weight ("givens", rad_encoding.h),
 * on libref.
 *
 * Such a weight's rows are stored as v = w T, T = D G_1 ... G_S per rotated part (a channel scale,
 * then stages of disjoint Givens pairs), and its GEMM is fed x' = x T^-T -- givens_rotate's
 * x / rscale through the same stages, one copy a part side by side for a fused weight. The shrink
 * reads that x', so the core packs A as A T for the module's part (lora::to_givens_basis through
 * pack_modules) and, for P parts, places it in its part's K columns of the shrink's P K:
 * <a T, x T^-T> = <a, x>. Held here:
 *
 *   - to_givens_basis is the weight's transform: <to_givens_basis(a), givens_rotate(x)> = <a, x>,
 *     against libref's own activation rotation, for each part;
 *   - the whole site, one part (attn_k-like) and two parts (a fused gate|up, each part its own
 *     rotation and its own module), at a 16-bit activation (w4a16_asym's f16 from givens_rotate):
 *     base v x' plus lora_shrink over x' with the packed A and lora_expand, equals base and adapter
 *     on the unrotated weight and activation, w x + s B A x, in double, to the bf16 rounding of the
 *     packed factors and the f16 rounding of x';
 *   - the same adapter packed without the rotation does not (the check has teeth);
 *   - a site whose tables were never attached is refused at pack time.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "format/safetensors.h"
#include "lora/lora.h"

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
    LaunchFn rotate = nullptr, shrink = nullptr, expand = nullptr;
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
        if (!std::strcmp(k->op, "givens_rotate")) L.rotate = k->launch;
        if (!std::strcmp(k->op, "lora_shrink")) L.shrink = k->launch;
        if (!std::strcmp(k->op, "lora_expand")) L.expand = k->launch;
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

/* Tables as libquant's paroquant writes them: per part a channel scale, and S stages, each a
 * perfect matching of every 128 columns (random), at random angles. */
std::shared_ptr<lora::GivensTables> tables(int P, int S, int64_t K, uint32_t seed) {
    auto t = std::make_shared<lora::GivensTables>();
    t->P = P; t->S = S; t->K = K;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sc(0.5f, 2.0f), an(-0.6f, 0.6f);
    t->scale.resize((size_t)(P * K));
    for (auto& e : t->scale) e = sc(rng);
    t->pairs.resize((size_t)(P * S * K));
    t->angle.resize((size_t)(P * S * K / 2));
    for (auto& e : t->angle) e = an(rng);
    for (int r = 0; r < P * S; ++r)
        for (int64_t g0 = 0; g0 < K; g0 += 128) {
            std::vector<int32_t> o(128);
            for (int i = 0; i < 128; ++i) o[(size_t)i] = (int32_t)(g0 + i);
            std::shuffle(o.begin(), o.end(), rng);
            for (int i = 0; i < 128; ++i) t->pairs[(size_t)(r * K + g0 + i)] = o[(size_t)i];
        }
    return t;
}

/* x' = givens_rotate(x): [M, P K] in `dt` (f32 or f16). */
std::vector<uint8_t> rotate(const Ref& ref, const lora::GivensTables& t, const std::vector<float>& x,
                            int64_t M, uint32_t dt) {
    std::vector<uint8_t> y((size_t)(M * t.P * t.K * (dt == RAD_F32 ? 4 : 2)));
    std::vector<RadTensor> v = { mk(x.data(), RAD_F32, { M, t.K }),
                                 mk(t.pairs.data(), RAD_I32, { (int64_t)t.P * t.S, t.K }),
                                 mk(t.angle.data(), RAD_F32, { (int64_t)t.P * t.S, t.K / 2 }),
                                 mk(t.scale.data(), RAD_F32, { (int64_t)t.P, t.K }),
                                 mk(y.data(), dt, { M, (int64_t)t.P * t.K }) };
    Params p;
    p.i("M", M).i("n", t.K).i("group", 128).s("dtype", dt == RAD_F32 ? "f32" : "f16")
        .i("stages", t.S).i("parts", t.P);
    if (launch(ref.rotate, v, p) != RAD_OK) y.clear();
    return y;
}

/* A site over a weight of `P` rotated parts, one module (checkpoint tensor) a part, each n rows. */
lora::Site site(int64_t K, int64_t n, int P, int R, std::shared_ptr<const lora::GivensTables> tab) {
    lora::Site s;
    s.gemm = 1; s.weight = "w"; s.shard = RAD_SHARD_NONE;
    s.K_r = K; s.k_lo = 0; s.K_full = K; s.N_r = n * P; s.R = R * P;
    s.pool = 0; s.op = "gemm_nt_q"; s.n_modules = P; s.max_rank = R;
    s.g_parts = P; s.g_stages = tab ? tab->S : 0; s.g_source = "w"; s.g_tab = tab;
    for (int p = 0; p < P; ++p) {
        lora::SiteSource src;
        src.module = "m" + std::to_string(p); src.targeted = true; src.slot = p;
        src.part_lo = p; src.part_hi = p + 1;
        s.sources.push_back(src);
        lora::SitePart part;
        part.module = src.module; part.src_lo = 0; part.src_hi = n; part.y_col = p * n;
        part.t_off = (int64_t)p * R; part.row_part = p;
        s.parts.push_back(part);
        s.part_total.push_back(n); s.part_lo.push_back(0); s.part_hi.push_back(n);
        s.part_y.push_back(p * n);
    }
    return s;
}

/* base + adapter on the rotated weight, against both on the unrotated one. Returns the relative
 * error of the whole output and of the adapter's part of it. */
void run_site(int P, bool rotate_a, double* rel_y, double* rel_d) {
    const Ref ref = open_ref();
    REQUIRE(ref.rotate && ref.shrink && ref.expand);
    constexpr int64_t M = 9, K = 256, n = 96;
    constexpr int R = 16, r = 12, S = 3, slot = 1;
    const int64_t N = n * P;
    auto tab = tables(P, 8, K, 21 + P);
    std::mt19937 rng(5 + P);
    std::normal_distribution<float> nd(0.f, 1.f);

    std::vector<float> x((size_t)(M * K)), w((size_t)(N * K));
    for (int64_t i = 0; i < M * K; ++i) x[(size_t)i] = nd(rng) * ((i % K) == 7 ? 15.f : 1.f);
    for (auto& e : w) e = 0.05f * nd(rng);
    /* The weight as stored: each part's rows through its own transform, v = w T_p. */
    std::vector<double> v((size_t)(N * K));
    for (int64_t row = 0; row < N; ++row) {
        std::vector<double> t(w.begin() + row * K, w.begin() + (row + 1) * K);
        lora::to_givens_basis(*tab, (int)(row / n), t.data());
        for (int64_t k = 0; k < K; ++k) v[(size_t)(row * K + k)] = t[(size_t)k];
    }
    /* The activation as the GEMM and the shrink read it: f16, [M, P K]. */
    const std::vector<uint8_t> xr = rotate(ref, *tab, x, M, RAD_F16);
    REQUIRE(!xr.empty());
    const uint16_t* xh = (const uint16_t*)xr.data();

    /* The adapter's files: one module a part, lora_A [r, K], lora_B [n, r], alpha 2r. */
    std::vector<std::vector<uint16_t>> fa((size_t)P), fb((size_t)P);
    std::vector<StTensor> tA((size_t)P), tB((size_t)P);
    std::map<std::string, lora::AdModule> mods;
    for (int p = 0; p < P; ++p) {
        fa[(size_t)p].resize((size_t)(r * K));
        fb[(size_t)p].resize((size_t)(n * r));
        for (auto& e : fa[(size_t)p]) e = rad_f32_to_bf16(0.05f * nd(rng));
        for (auto& e : fb[(size_t)p]) e = rad_f32_to_bf16(0.05f * nd(rng));
        tA[(size_t)p].dtype = RAD_BF16; tA[(size_t)p].shape = { r, K };
        tA[(size_t)p].data = (const uint8_t*)fa[(size_t)p].data(); tA[(size_t)p].bytes = fa[(size_t)p].size() * 2;
        tB[(size_t)p].dtype = RAD_BF16; tB[(size_t)p].shape = { n, r };
        tB[(size_t)p].data = (const uint8_t*)fb[(size_t)p].data(); tB[(size_t)p].bytes = fb[(size_t)p].size() * 2;
        lora::AdModule am;
        am.name = "m" + std::to_string(p); am.A = &tA[(size_t)p]; am.B = &tB[(size_t)p];
        am.rank = r; am.alpha = 2.0 * r; am.scale = 2.0f;
        mods.emplace(am.name, am);
    }

    std::vector<lora::Site> sites = { site(K, n, P, R, tab) };
    if (!rotate_a) {
        /* The control: the same layout with the identity rotation, so A is packed unrotated. */
        auto id = std::make_shared<lora::GivensTables>(*tab);
        for (auto& e : id->scale) e = 1.0f;
        for (auto& e : id->angle) e = 0.0f;
        sites[0].g_tab = id;
    }
    lora::AdapterInfo info;
    std::vector<lora::PackedSite> packed;
    std::string err;
    REQUIRE_EQ(lora::pack_modules(sites, R, mods, &info, &packed, &err), RAD_OK);
    const lora::PackedSite& ps = packed[0];
    const int64_t KS = sites[0].k_shrink(), RR = sites[0].R;
    REQUIRE_EQ(KS, (int64_t)P * K);
    REQUIRE_EQ(ps.a.size(), (size_t)(RR * KS));
    /* Each module's A only in its part's columns. */
    int stray = 0;
    for (int p = 0; p < P; ++p)
        for (int64_t j = p * R; j < p * R + r; ++j)
            for (int64_t k = 0; k < KS; ++k)
                if (k / K != p) stray += ps.a[(size_t)(j * KS + k)] != 0;
    CHECK_EQ(stray, 0);

    /* The pools of slot `slot` of S, and the slot of every row. */
    std::vector<uint16_t> pa((size_t)(S * RR * KS), 0), pb((size_t)(S * N * RR), 0);
    std::vector<float> psc((size_t)(S * N), 0.0f);
    std::memcpy(&pa[(size_t)(slot * RR * KS)], ps.a.data(), ps.a.size() * 2);
    std::memcpy(&pb[(size_t)(slot * N * RR)], ps.b.data(), ps.b.size() * 2);
    std::memcpy(&psc[(size_t)(slot * N)], ps.scale.data(), ps.scale.size() * 4);
    std::vector<int32_t> slots((size_t)M, slot);

    /* Base on the rotated side: v x' in double, from the f16 activation a GEMM reads (part p's rows
     * meet copy p, as gemm_nt_q's pb1/pb2 say). */
    std::vector<float> y((size_t)(M * N));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t row = 0; row < N; ++row) {
            const int64_t p = row / n;
            double acc = 0;
            for (int64_t k = 0; k < K; ++k)
                acc += v[(size_t)(row * K + k)] * (double)rad_f16_to_f32(xh[(size_t)(m * P * K + p * K + k)]);
            y[(size_t)(m * N + row)] = (float)acc;
        }
    std::vector<float> y_base = y;
    std::vector<float> t((size_t)(M * RR), 0.0f);
    {
        std::vector<RadTensor> a = { mk(xh, RAD_F16, { M, KS }), mk(nullptr, RAD_F32, { M, 1 }),
                                     mk(slots.data(), RAD_I32, { M }), mk(pa.data(), RAD_BF16, { S, RR, KS }),
                                     mk(t.data(), RAD_F32, { M, RR }) };
        a[1].data = nullptr;
        Params p;
        p.i("M", M).i("K", KS).i("R", RR).i("S", S).s("dtype", "f16");
        REQUIRE_EQ(launch(ref.shrink, a, p), RAD_OK);
    }
    {
        std::vector<RadTensor> a = { mk(t.data(), RAD_F32, { M, RR }), mk(slots.data(), RAD_I32, { M }),
                                     mk(pb.data(), RAD_BF16, { S, N, RR }), mk(psc.data(), RAD_F32, { S, N }),
                                     mk(y.data(), RAD_F32, { M, N }) };
        Params p;
        p.i("M", M).i("N", N).i("R", RR).i("S", S).s("dtype", "f32");
        REQUIRE_EQ(launch(ref.expand, a, p), RAD_OK);
    }

    /* The unrotated reference: w x + s B A x, in double from the file's values. */
    double ey = 0, ny = 0, ed = 0, nd2 = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t row = 0; row < N; ++row) {
            const int64_t p = row / n, rr = row % n;
            double base = 0;
            for (int64_t k = 0; k < K; ++k) base += (double)w[(size_t)(row * K + k)] * x[(size_t)(m * K + k)];
            double delta = 0;
            for (int j = 0; j < r; ++j) {
                double ax = 0;
                for (int64_t k = 0; k < K; ++k)
                    ax += (double)rad_bf16_to_f32(fa[(size_t)p][(size_t)(j * K + k)]) * x[(size_t)(m * K + k)];
                delta += (double)rad_bf16_to_f32(fb[(size_t)p][(size_t)(rr * r + j)]) * ax;
            }
            delta *= 2.0;
            const double got = y[(size_t)(m * N + row)], got_d = got - y_base[(size_t)(m * N + row)];
            ey += (got - base - delta) * (got - base - delta);
            ny += (base + delta) * (base + delta);
            ed += (got_d - delta) * (got_d - delta);
            nd2 += delta * delta;
        }
    *rel_y = std::sqrt(ey / ny);
    *rel_d = std::sqrt(ed / nd2);
}

}  /* namespace */

TEST(to_givens_basis_meets_the_activation_rotation) {
    const Ref ref = open_ref();
    REQUIRE(ref.rotate);
    constexpr int64_t K = 256, M = 3;
    for (int P : { 1, 2 }) {
        auto t = tables(P, 8, K, 3 + P);
        std::mt19937 rng(9);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t)(M * K));
        for (auto& e : x) e = nd(rng);
        const std::vector<uint8_t> xr = rotate(ref, *t, x, M, RAD_F32);
        REQUIRE(!xr.empty());
        const float* xp = (const float*)xr.data();
        double worst = 0;
        for (int p = 0; p < P; ++p) {
            std::vector<double> a((size_t)K);
            for (auto& e : a) e = nd(rng);
            std::vector<double> at = a;
            lora::to_givens_basis(*t, p, at.data());
            for (int64_t m = 0; m < M; ++m) {
                double want = 0, got = 0, mag = 0;
                for (int64_t k = 0; k < K; ++k) {
                    want += a[(size_t)k] * x[(size_t)(m * K + k)];
                    got += at[(size_t)k] * xp[(size_t)(m * P * K + p * K + k)];
                    mag += std::fabs(a[(size_t)k] * x[(size_t)(m * K + k)]);
                }
                worst = std::max(worst, std::fabs(want - got) / mag);
            }
        }
        std::fprintf(stderr, "    %d part(s): <a T, x'> against <a, x>, worst %.2e of sum |a x|\n", P, worst);
        CHECK(worst < 1e-5);   /* f32 rotation of x against an f64 one of a */
    }
}

TEST(an_adapter_on_a_rotated_weight_is_the_adapter_on_the_unrotated_one) {
    for (int P : { 1, 2 }) {
        double ry = 1, rd = 1, cy = 0, cd = 0;
        run_site(P, true, &ry, &rd);
        run_site(P, false, &cy, &cd);
        std::fprintf(stderr, "    %d part(s): base + adapter %.2e, adapter %.2e of the unrotated; "
                             "A packed unrotated: adapter %.2e\n", P, ry, rd, cd);
        /* The packed factors are bf16 (2^-9) and x' f16 (2^-11): the adapter's sum is a few parts
         * in 1000 off, the whole output (base dominant) less. */
        CHECK(rd < 1e-2);
        CHECK(ry < 5e-3);
        CHECK(cd > 0.3);
    }
}

TEST(a_givens_site_without_its_tables_is_refused) {
    std::vector<lora::Site> sites = { site(256, 64, 1, 16, nullptr) };
    sites[0].g_parts = 1; sites[0].g_stages = 8;
    std::vector<uint16_t> fa((size_t)(4 * 256), rad_f32_to_bf16(0.1f)), fb((size_t)(64 * 4), rad_f32_to_bf16(0.1f));
    StTensor tA, tB;
    tA.dtype = RAD_BF16; tA.shape = { 4, 256 }; tA.data = (const uint8_t*)fa.data(); tA.bytes = fa.size() * 2;
    tB.dtype = RAD_BF16; tB.shape = { 64, 4 }; tB.data = (const uint8_t*)fb.data(); tB.bytes = fb.size() * 2;
    lora::AdModule am;
    am.name = "m0"; am.A = &tA; am.B = &tB; am.rank = 4; am.alpha = 4; am.scale = 1.0f;
    std::map<std::string, lora::AdModule> mods{ { "m0", am } };
    lora::AdapterInfo info;
    std::vector<lora::PackedSite> packed;
    std::string err;
    CHECK(lora::pack_modules(sites, 16, mods, &info, &packed, &err) < 0);
    CHECK(err.find("rotation tables") != std::string::npos);
}

TEST(attach_givens_reads_the_tables_once_a_weight) {
    auto t = tables(2, 8, 256, 1);
    std::vector<lora::Site> sites = { site(256, 64, 2, 16, nullptr), site(256, 64, 2, 16, nullptr) };
    for (auto& x : sites) x.g_stages = 8;
    int calls = 0;
    std::string err;
    const int st = lora::attach_givens(sites, [&](const std::string& src, const char* role, int64_t* bytes) -> const void* {
        ++calls;
        if (src != "w") return nullptr;
        if (!std::strcmp(role, "t.scale")) { *bytes = (int64_t)t->scale.size() * 4; return t->scale.data(); }
        if (!std::strcmp(role, "t.pairs")) { *bytes = (int64_t)t->pairs.size() * 4; return t->pairs.data(); }
        if (!std::strcmp(role, "t.angle")) { *bytes = (int64_t)t->angle.size() * 4; return t->angle.data(); }
        return nullptr;
    }, &err);
    REQUIRE_EQ(st, RAD_OK);
    CHECK_EQ(calls, 3);
    REQUIRE(sites[0].g_tab && sites[1].g_tab);
    CHECK(sites[0].g_tab == sites[1].g_tab);
    CHECK_EQ(sites[0].g_tab->K, (int64_t)256);
    std::vector<lora::Site> none = { site(256, 64, 1, 16, nullptr) };
    CHECK(lora::attach_givens(none, [](const std::string&, const char*, int64_t*) -> const void* { return nullptr; },
                              &err) < 0);
}

RAD_TEST_MAIN()
