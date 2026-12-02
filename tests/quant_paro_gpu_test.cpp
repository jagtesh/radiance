/* quant_paro_gpu_test.cpp -- ParoQuant and AutoRound on the card fit as well as the host.
 *
 * libquant's card path (libquant/lq_paro_gpu.hip) runs both stages of paroquant, and autoround,
 * with the products D . H on rocBLAS: by default (card_gemm=f16) on the matrix cores with H
 * equilibrated by its diagonal, f16 operands and f32 sums; f16x3 splits each operand in two for
 * about 22 bits; f32 is sgemm. It is not the host's bits: the products sum in another order, and
 * both descents follow gradient signs, so where a gradient is near zero the card may step the other
 * way and the trajectories part. What it promises is the host's method at the host's quality. The
 * cases check that three ways:
 *
 *   - One stage-one step (steps=1, iters=0): Adam's first step moves every angle and scale by lr
 *     times g / (|g| + eps), lr times the sign of its gradient unless the gradient is near eps,
 *     so the tables the card writes must be the host's. With f32 and f16x3 products: every entry
 *     within 1e-4 of the host's but one in a thousand, and none a step the other way (2 lr apart).
 *     With f16, a gradient within f16's rounding of zero may take the other sign: at most one in
 *     2000 the other way, and all but one in a hundred within 1e-4. This pins the card's forward,
 *     fake quantisation, inverse, product and backward pass to the host's. Measured (u4 2560x2560 /
 *     fp4 1024x5120): f32 none the other way, 0 / 2 past 1e-4; f16x3 none, 0 / 6; f16 4 / 5 the
 *     other way, 27 / 41 past 1e-4.
 *   - The whole fit (both stages, the same seed, pairs and calibration, short schedules so the
 *     host's run is seconds): the output error (the Hessian's quadratic form, over a sample of
 *     rows) of the card's planes against the host's, and both well below rounding to nearest.
 *     The bound is what the method itself varies by. Two fits whose only difference is the
 *     pairs' seed part by up to 5% on these cases (measured: 1.050, 1.009, 0.949, 0.990), and the
 *     card's runs are one more such draw. So each case's card error is at most kCase (7%) above
 *     the host's, and over the cases the geometric mean of card / host at most kMean (2%) above
 *     one (the seed spread's mean was 0.999). A wrong gradient or a wrong Hessian product shows
 *     as tens of percent, or as no gain over rounding to nearest. Measured, card / host: f16
 *     0.924, 0.979, 1.003, 1.017 (mean 0.980); f16x3 0.931, 0.978, 0.999, 1.044 (mean 0.987);
 *     f32 0.941, 0.966, 1.022, 1.017 (mean 0.986).
 *   - autoround alone, the same way (measured: 0.2415 of rtn's error on the card, 0.2464 on the
 *     host).
 *
 * Shapes are real projections: 2560x2560 and 2560x9216 (a 4B model's attention and down
 * projections), 1024x5120 and 6144x5120 rows of Qwen3.8-27B (its attn_k, and a slice of its
 * ssm_out width 6144 as K). The grids are the three paroquant serves: u4 and u5 with an f16
 * scale and u8 zero a 128, and fp4_e2m1 with an E8M0 exponent a 32 (rotations in 128s).
 *
 * The unit entry runs with every card hidden and checks that the card path is refused; the _card
 * entry runs the comparisons.
 */
#include "quant_fixture.h"

#include <dlfcn.h>

#include <chrono>
#include <cmath>
#include <thread>

using namespace rad;
using namespace qfix;

namespace {

constexpr double kCase = 0.07, kMean = 0.02;

RadQuantDevicesFn devices_hook() {
    const rad::Plugin* p = reg().plugin("libquant");
    return p && p->handle ? (RadQuantDevicesFn)dlsym(p->handle, "rad_quant_devices") : nullptr;
}

bool card(bool on) {
    const RadQuantDevicesFn f = devices_hook();
    if (!f) return false;
    const int id = 0;
    return f(&id, on ? 1 : 0) == RAD_OK;
}

template <class F> void par(int64_t n, F fn) {
    const int T = (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t)
        th.emplace_back([&, t] { for (int64_t i = t; i < n; i += T) fn(i); });
    for (auto& x : th) x.join();
}

/* An input Gram for K channels: a diagonal with energy over two decades and a handful of outlier
 * channels a hundred times louder, plus a rank-32 part that ties channels together (the input's
 * correlations), so a rotation has something to send the error away from. */
std::vector<float> gram(int64_t K, uint64_t seed) {
    const int64_t r = 32;
    const std::vector<float> u = draw(K * r, seed);
    std::vector<double> amp((size_t)K);
    for (int64_t c = 0; c < K; ++c) {
        amp[(size_t)c] = std::pow(10.0, (double)((c * 37) % K) / (double)K * 2.0);
        if ((c * 2654435761u) % 997 < 4) amp[(size_t)c] *= 100.0;
    }
    std::vector<float> h((size_t)(K * K));
    par(K, [&](int64_t i) {
        for (int64_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < r; ++k) s += (double)u[(size_t)(i * r + k)] * u[(size_t)(j * r + k)];
            s *= 400.0 * std::sqrt(amp[(size_t)i] * amp[(size_t)j]);
            if (i == j) s += amp[(size_t)i];
            h[(size_t)(i * K + j)] = (float)s;
        }
    });
    return h;
}

/* The output error of `d` against `w` over every `step`-th row: sum (d - w) H (d - w)^T. */
double out_err(const std::vector<float>& w, const std::vector<float>& d, const std::vector<float>& h,
               int64_t N, int64_t K, int64_t step) {
    const int64_t n = (N + step - 1) / step;
    std::vector<double> part((size_t)n, 0.0);
    par(n, [&](int64_t i) {
        const int64_t r = i * step;
        std::vector<double> e((size_t)K);
        for (int64_t k = 0; k < K; ++k) e[(size_t)k] = (double)d[(size_t)(r * K + k)] - w[(size_t)(r * K + k)];
        double s = 0.0;
        for (int64_t a = 0; a < K; ++a) {
            if (e[(size_t)a] == 0.0) continue;
            double t = 0.0;
            const float* hr = &h[(size_t)(a * K)];
            for (int64_t b = 0; b < K; ++b) t += (double)hr[b] * e[(size_t)b];
            s += e[(size_t)a] * t;
        }
        part[(size_t)i] = s;
    });
    double s = 0.0;
    for (double x : part) s += x;
    return s;
}

struct Case {
    const char* what;
    const char* name;
    int64_t N, K;
    int grid;                      /* 0 u4, 1 u5, 2 fp4 */
    const char* parts = nullptr;   /* parts= */
};

Opts grid_opts(int grid) {
    Opts o;
    if (grid == 2) o.s("codes", "fp4_e2m1").i("group", 32).s("scale", "e8m0").i("rot_group", 128);
    else o.s("codes", grid == 0 ? "u4" : "u5").s("zero", "u8").i("group", 128).s("scale", "f16");
    return o;
}

/* A calibration directory holding a Gram for each case's name. */
struct Calib {
    TempDir t{ "rad_paro_gpu" };
    std::vector<std::pair<std::string, std::vector<float>>> h;
    const std::vector<float>& add(const char* name, int64_t K) {
        for (auto& x : h)
            if (x.first == name) return x.second;
        h.emplace_back(name, gram(K, 7 + (uint64_t)K));
        std::string stem(name);
        stem = stem.substr(0, stem.size() - 7);                   /* less ".weight" */
        write_gram(t.path + "/gram.r0." + stem + ".bin", K, 4 * K, h.back().second);
        return h.back().second;
    }
};
Calib& calib() {
    static Calib c;
    return c;
}

double secs(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Quantised run(bool on_card, Opts o, const Case& c, const std::vector<float>& w, double* t,
              const char* gemm = nullptr) {
    if (!card(on_card)) {
        Quantised q;
        q.status = RAD_E_DEVICE;
        return q;
    }
    if (gemm) o.s("card_gemm", gemm);
    const auto t0 = std::chrono::steady_clock::now();
    Quantised q = quantise(quantizer("paroquant"), o, c.name, c.N, c.K, w);
    if (t) *t = secs(t0);
    card(false);
    return q;
}

TEST(the_card_path_is_refused_without_a_card) {
    NEED_LIBQUANT();
    const RadQuantDevicesFn f = devices_hook();
    REQUIRE(f != nullptr);
    if (card(true)) {
        card(false);
        SKIP("a card is visible; the _card entry runs the comparisons");
    }
    const int id = 0;
    CHECK(f(&id, 1) != RAD_OK);
}

TEST(one_stage_one_step_moves_the_tables_as_the_host_does) {
    NEED_LIBQUANT();
    if (!card(true)) SKIP("no card visible");
    card(false);
    const Case cs[] = {
        { "u4, 2560x2560", "blk.0.attn_q.weight", 2560, 2560, 0 },
        { "fp4, 1024x5120", "blk.3.attn_k.weight", 1024, 5120, 2 },
    };
    for (const Case& c : cs) {
        const std::vector<float> w = draw(c.N * c.K, 11 + (uint64_t)c.K, 6.0f);
        calib().add(c.name, c.K);
        Opts o = grid_opts(c.grid);
        o.i("steps", 1).i("iters", 0).i("sample_rows", 256).s("calib", calib().t.path.c_str());
        const Quantised h = run(false, o, c, w, nullptr);
        REQUIRE_EQ(h.status, RAD_OK);
        for (const char* gm : { "f32", "f16x3", "f16" }) {
            const Quantised d = run(true, o, c, w, nullptr, gm);
            REQUIRE_EQ(d.status, RAD_OK);
            const int ip = rad_enc_find(&h.enc, "t.pairs");
            int64_t n = 0, same = 0, near = 0, far = 0;
            for (int p : { rad_enc_find(&h.enc, "t.scale"), rad_enc_find(&h.enc, "t.angle") }) {
                const float* a = (const float*)h.planes[(size_t)p].data();
                const float* b = (const float*)d.planes[(size_t)p].data();
                const int64_t m = (int64_t)(h.planes[(size_t)p].size() / 4);
                for (int64_t i = 0; i < m; ++i, ++n) {
                    same += a[i] == b[i];
                    near += std::fabs(a[i] - b[i]) <= 1e-4f;
                    far += std::fabs(a[i] - b[i]) > 1e-2f;   /* a step the other way: 2 lr apart */
                }
            }
            CHECK(h.planes[(size_t)ip] == d.planes[(size_t)ip]);   /* the pairs */
            std::fprintf(stderr, "    %-16s %-6s of %lld table entries %lld the host's, %lld within "
                                 "1e-4, %lld stepped the other way\n", c.what, gm, (long long)n,
                         (long long)same, (long long)near, (long long)far);
            if (std::string(gm) == "f16") {
                CHECK(near >= n - n / 100);
                CHECK(far <= n / 2000);
            } else {
                CHECK(near >= n - n / 1000);
                CHECK_EQ(far, (int64_t)0);
            }
        }
    }
}

TEST(the_cards_fit_is_as_good_as_the_hosts) {
    NEED_LIBQUANT();
    if (!card(true)) SKIP("no card visible");
    card(false);
    const Case cs[] = {
        { "u4, 2560x2560", "blk.0.attn_q.weight", 2560, 2560, 0 },
        { "u5, 1024x5120", "blk.3.attn_k.weight", 1024, 5120, 1 },
        { "u4, 1024x6144", "blk.3.attn_output.weight", 1024, 6144, 0 },
        { "fp4, 2560x9216", "blk.0.ffn_down.weight", 2560, 9216, 2 },
        { "u4, 2x1024x2560 parts", "blk.0.ffn_gate_up.weight", 2048, 2560, 0, "1024,1024" },
    };
    double logs = 0.0, logs3 = 0.0;
    for (const Case& c : cs) {
        const std::vector<float> w = draw(c.N * c.K, 21 + (uint64_t)c.K, 6.0f);
        const std::vector<float>& H = calib().add(c.name, c.K);
        Opts o = grid_opts(c.grid);
        o.i("steps", 12).i("iters", 6).i("sample_rows", 128).s("calib", calib().t.path.c_str());
        if (c.parts) o.s("parts", c.parts);
        Opts r = grid_opts(c.grid);
        double th = 0, td = 0, t3 = 0;
        const Quantised h = run(false, o, c, w, &th);
        const Quantised d = run(true, o, c, w, &td);
        const Quantised d3 = run(true, o, c, w, &t3, "f16x3");
        const Quantised n = quantise(quantizer("rtn"), r, c.name, c.N, c.K, w);
        REQUIRE_EQ(h.status, RAD_OK);
        REQUIRE_EQ(d.status, RAD_OK);
        REQUIRE_EQ(d3.status, RAD_OK);
        REQUIRE_EQ(n.status, RAD_OK);
        if (c.parts) CHECK_EQ(rad_enc_givens_parts(&d.enc), (int64_t)2);
        const int64_t step = std::max<int64_t>(1, c.N / 128);
        const double eh = out_err(w, decode(h, c.N, c.K), H, c.N, c.K, step);
        const double ed = out_err(w, decode(d, c.N, c.K), H, c.N, c.K, step);
        const double e3 = out_err(w, decode(d3, c.N, c.K), H, c.N, c.K, step);
        const double en = out_err(w, decode(n, c.N, c.K), H, c.N, c.K, step);
        std::fprintf(stderr, "    %-16s output error of rtn's: host %.4f, card f16 %.4f (%.4f of the "
                             "host's), f16x3 %.4f (%.4f); host %.1f s, card %.2f s\n", c.what,
                     eh / en, ed / en, ed / eh, e3 / en, e3 / eh, th, td);
        CHECK(ed <= eh * (1.0 + kCase));
        CHECK(e3 <= eh * (1.0 + kCase));
        CHECK(ed < en * 0.9);
        logs += std::log(ed / eh);
        logs3 += std::log(e3 / eh);
    }
    const double nc = (double)(sizeof cs / sizeof cs[0]);
    const double mean = std::exp(logs / nc), mean3 = std::exp(logs3 / nc);
    std::fprintf(stderr, "    card/host over the cases, geometric mean: f16 %.4f, f16x3 %.4f\n", mean,
                 mean3);
    CHECK(mean <= 1.0 + kMean);
    CHECK(mean3 <= 1.0 + kMean);
}

TEST(autoround_on_the_card_is_as_good_as_the_hosts) {
    NEED_LIBQUANT();
    if (!card(true)) SKIP("no card visible");
    card(false);
    const Case c = { "i4, 1024x5120", "blk.3.attn_k.weight", 1024, 5120, 0 };
    const std::vector<float> w = draw(c.N * c.K, 31, 6.0f);
    const std::vector<float>& H = calib().add(c.name, c.K);
    Opts o;
    o.s("codes", "i4").i("group", 128).s("scale", "f16").i("iters", 8)
        .s("calib", calib().t.path.c_str());
    Opts r;
    r.s("codes", "i4").i("group", 128).s("scale", "f16");
    REQUIRE(card(false));
    const Quantised h = quantise(quantizer("autoround"), o, c.name, c.N, c.K, w);
    REQUIRE(card(true));
    const Quantised d = quantise(quantizer("autoround"), o, c.name, c.N, c.K, w);
    card(false);
    const Quantised n = quantise(quantizer("rtn"), r, c.name, c.N, c.K, w);
    REQUIRE_EQ(h.status, RAD_OK);
    REQUIRE_EQ(d.status, RAD_OK);
    const double eh = out_err(w, decode(h, c.N, c.K), H, c.N, c.K, 8);
    const double ed = out_err(w, decode(d, c.N, c.K), H, c.N, c.K, 8);
    const double en = out_err(w, decode(n, c.N, c.K), H, c.N, c.K, 8);
    std::fprintf(stderr, "    autoround %s output error of rtn's: host %.4f, card %.4f\n", c.what,
                 eh / en, ed / en);
    CHECK(ed <= eh * (1.0 + kCase));
}

/* Not a check: PARO_BENCH=1 times the card at the default schedule (steps 200, iters 100) on
 * Qwen3.8-27B's trunk shapes, for the extrapolation in docs/TOOLS.md. PARO_BENCH=fp4 times the
 * MXFP4 form (stage one only). */
TEST(bench_the_27b_shapes_at_the_default_schedule) {
    NEED_LIBQUANT();
    const char* b = getenv("PARO_BENCH");
    if (!b) SKIP("set PARO_BENCH=1 (or fp4) to time the card");
    if (!card(true)) SKIP("no card visible");
    card(false);
    const int grid = std::string(b) == "fp4" ? 2 : 0;
    const Case cs[] = {
        { "attn_k/v", "blk.3.attn_k.weight", 1024, 5120, grid },
        { "attn_qg", "blk.3.attn_qg.weight", 12288, 5120, grid },
        { "ssm_out/attn_output", "blk.0.ssm_out.weight", 5120, 6144, grid },
        { "ssm_inz", "blk.0.ssm_inz.weight", 16384, 5120, grid },
        { "ffn_gate_up", "blk.0.ffn_gate_up.weight", 34816, 5120, grid },
        { "ffn_down", "blk.0.ffn_down.weight", 5120, 17408, grid },
    };
    const char* only = getenv("PARO_BENCH_ONLY");
    for (const Case& c : cs) {
        if (only && std::string(only) != c.what) continue;
        const std::vector<float> w = draw(c.N * c.K, 41 + (uint64_t)c.K, 6.0f);
        calib().add(c.name, c.K);
        Opts o = grid_opts(c.grid);
        o.s("calib", calib().t.path.c_str());
        double t = 0;
        const Quantised d = run(true, o, c, w, &t);
        REQUIRE_EQ(d.status, RAD_OK);
        std::fprintf(stderr, "    BENCH %-20s %6lldx%-6lld %.2f s\n", c.what, (long long)c.N,
                     (long long)c.K, t);
    }
}

}  /* namespace */

RAD_TEST_MAIN()
