/* tests/r4d_emu: IQ8R's 256-group forms on the host SIMT emulator.
 *
 *   had_quant_act_iq8r, gated_had_quant_iq8r, gate_had_quant_iq8r (r4d_iq8r_quant.hip): each
 *     128-wide half of a 256-column group rotated on its own, one scale amax / 127 for the pair.
 *     Held byte for byte to a host restatement (the butterfly in libref's stage order, which is
 *     r4d_fwht_wave's, the products in r4d_fused_quant_fp8.hip's roundings), and the plain
 *     quantiser to libref's had_quant_act_i8g at group 256 when $RADIANCE_HOME holds libref.
 *   rms_mod_had_quant_i8g at groups 128 and 256 (r4d_video.hip): byte for byte the emulated
 *     rms_mod's bf16 row followed by the host quantiser above, and that row in `z`.
 *   gemm_iq8r_tiled and gemm_iq8r_nt_m16 (r4d_gemm_fp8a8.hip) over a weight laid out by
 *     r4d_rad_relayout_i8_block from IQ8R's three planes (i8 codes, a u8 scale per [1 x 256], a bf16
 *     scale a row): against a double-precision sum over the codes with each (row, 256)'s scale the
 *     bf16 product of the two levels, to bf16's rounding. The narrow tile split and unsplit.
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_encoding.h"
#include "r4d_plugin.h"
#include "ref_host.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(23);
static int g_fails = 0;
static void fail(const char* what, const char* fmt, long long a = 0, long long b = 0) {
    ++g_fails;
    if (g_fails > 40) return;
    std::printf("FAIL %s: ", what);
    std::printf(fmt, a, b);
    std::printf("\n");
}

static RadTensor t2(void* p, uint32_t dt, int64_t r, int64_t c, int64_t ld = 0) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = ld ? ld : c; t.stride[1] = 1;
    return t;
}
static RadTensor t1(void* p, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
    return t;
}

struct Params {
    std::vector<RadParam> p;
    std::vector<std::string> keep;
    Params() { keep.reserve(16); }
    Params& i(const char* k, long long v) { RadParam q{}; q.key = k; q.kind = RAD_P_INT; q.ival = v; p.push_back(q); return *this; }
    Params& f(const char* k, double v) { RadParam q{}; q.key = k; q.kind = RAD_P_F64; q.dval = v; p.push_back(q); return *this; }
    Params& s(const char* k, const char* v) {
        keep.emplace_back(v);
        RadParam q{}; q.key = k; q.kind = RAD_P_STR; q.sval = keep.back().c_str(); p.push_back(q);
        return *this;
    }
};
typedef int (*LaunchFn)(const RadArgs*, RadStream);
static int run(LaunchFn fn, std::vector<RadTensor>& t, Params& P, void* scratch = nullptr,
               int64_t scratch_bytes = 0) {
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size(); a.p = P.p.data(); a.n_p = (int)P.p.size();
    a.world_size = 1;
    a.scratch = scratch; a.scratch_bytes = scratch_bytes;
    return fn(&a, nullptr);
}

static std::vector<uint16_t> randb(size_t n, float sd, int outlier_every = 0) {
    std::normal_distribution<float> d(0.f, sd);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = f2b(d(rng) * (outlier_every && i % outlier_every == 3 ? 24.f : 1.f));
    return v;
}

/* ---- the host quantiser: 128-wide butterflies in libref's stage order, then one scale a group */
static void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}
/* Row `row` (bf16-exact values) into codes and scales at `group` (128 or 256). */
static void host_quant(const float* row, int64_t n, int64_t group, int8_t* q, float* s) {
    std::vector<float> v(row, row + n);
    for (int64_t b = 0; b < n; b += 128) fwht128(&v[(size_t)b]);
    for (int64_t g = 0; g < n / group; ++g) {
        float m = 0.f;
        for (int64_t i = 0; i < group; ++i) m = std::fmax(m, std::fabs(v[(size_t)(g * group + i)]));
        const float sc = m > 0.f ? m * (1.0f / 127.0f) : 1.0f;
        const float inv = 1.0f / sc;
        s[g] = sc;
        for (int64_t i = 0; i < group; ++i) {
            const float c = std::rint(std::fmin(std::fmax(v[(size_t)(g * group + i)] * inv, -127.f), 127.f));
            q[g * group + i] = (int8_t)c;
        }
    }
}

static int cmp_codes(const char* what, const std::vector<int8_t>& got, const std::vector<int8_t>& want,
                     const std::vector<float>& gs, const std::vector<float>& ws) {
    long long bad = 0, bads = 0;
    for (size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i];
    for (size_t i = 0; i < gs.size(); ++i) bads += std::memcmp(&gs[i], &ws[i], 4) != 0;
    if (bad || bads) fail(what, "%lld codes and %lld scales differ", bad, bads);
    return (int)(bad + bads);
}

/* libref's had_quant_act_i8g, or null. */
static LaunchFn libref_had_quant() {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return nullptr;
    void* h = dlopen((std::string(home) + "/kernels/libref.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return nullptr;
    auto open = (int (*)(void))dlsym(h, "rad_plugin_open");
    if (open && open() < 0) return nullptr;
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return nullptr;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (k && k->op && !std::strcmp(k->op, "had_quant_act_i8g")) return k->launch;
    }
    return nullptr;
}

static void test_had_quant(LaunchFn ref) {
    const int64_t M = 5, n = 768;
    std::vector<uint16_t> x = randb((size_t)(M * n), 1.f, 97);
    std::vector<int8_t> q((size_t)(M * n)), wq(q.size());
    std::vector<float> s((size_t)(M * n / 256)), ws(s.size());
    std::vector<RadTensor> t = { t2(x.data(), RAD_BF16, M, n), t2(q.data(), RAD_I8, M, n),
                                 t2(s.data(), RAD_F32, M, n / 256) };
    Params P; P.i("M", M).i("n", n).i("group", 256).s("dtype", "bf16");
    if (run(r4d_rad_had_quant_act_iq8r, t, P) != RAD_OK) { fail("had_quant_act_iq8r", "launch refused"); return; }
    std::vector<float> row((size_t)n);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t i = 0; i < n; ++i) row[(size_t)i] = b2f(x[(size_t)(m * n + i)]);
        host_quant(row.data(), n, 256, &wq[(size_t)(m * n)], &ws[(size_t)(m * n / 256)]);
    }
    cmp_codes("had_quant_act_iq8r vs host", q, wq, s, ws);
    if (ref) {
        std::vector<int8_t> rq(q.size());
        std::vector<float> rs(s.size());
        std::vector<RadTensor> tr = { t2(x.data(), RAD_BF16, M, n), t2(rq.data(), RAD_I8, M, n),
                                      t2(rs.data(), RAD_F32, M, n / 256) };
        if (run(ref, tr, P) != RAD_OK) fail("libref had_quant_act_i8g at 256", "launch refused");
        else cmp_codes("had_quant_act_iq8r vs libref", q, rq, s, rs);
    }
    /* A group must be whole: 640 columns is two and a half. */
    std::vector<RadTensor> tb = { t2(x.data(), RAD_BF16, 1, 640), t2(q.data(), RAD_I8, 1, 640),
                                  t2(s.data(), RAD_F32, 1, 2) };
    Params Pb; Pb.i("M", 1).i("n", 640).i("group", 256).s("dtype", "bf16");
    if (run(r4d_rad_had_quant_act_iq8r, tb, Pb) == RAD_OK) fail("had_quant_act_iq8r", "640 columns accepted");
}

static void test_gated() {
    const int64_t M = 4, n = 512;
    std::vector<uint16_t> gu = randb((size_t)(M * 2 * n), 1.5f, 61);
    std::vector<int8_t> q((size_t)(M * n)), wq(q.size());
    std::vector<float> s((size_t)(M * n / 256)), ws(s.size());
    std::vector<uint16_t> y((size_t)(M * n)), wy(y.size());
    std::vector<RadTensor> t = { t2(gu.data(), RAD_BF16, M, 2 * n), t2(q.data(), RAD_I8, M, n),
                                 t2(s.data(), RAD_F32, M, n / 256), t2(y.data(), RAD_BF16, M, n) };
    Params P; P.i("M", M).i("n", n).i("group", 256).s("dtype", "bf16").s("act", "silu");
    if (run(r4d_rad_gated_had_quant_iq8r, t, P) != RAD_OK) { fail("gated_had_quant_iq8r", "launch refused"); return; }
    std::vector<float> row((size_t)n);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t i = 0; i < n; ++i) {
            const float g = b2f(gu[(size_t)(m * 2 * n + i)]);
            const float a = g / (1.0f + std::exp(-g));
            const uint16_t h = f2b(a * b2f(gu[(size_t)(m * 2 * n + n + i)]));
            wy[(size_t)(m * n + i)] = h;
            row[(size_t)i] = b2f(h);
        }
        host_quant(row.data(), n, 256, &wq[(size_t)(m * n)], &ws[(size_t)(m * n / 256)]);
    }
    cmp_codes("gated_had_quant_iq8r", q, wq, s, ws);
    long long bad = 0;
    for (size_t i = 0; i < y.size(); ++i) bad += y[i] != wy[i];
    if (bad) fail("gated_had_quant_iq8r", "%lld bf16 products differ", bad);
}

/* Token rows; the gate a column slice of a wider row, read at its own pitch. */
static void test_gate() {
    const int64_t M = 6, n = 768, gp = 2 * n;
    std::vector<uint16_t> g = randb((size_t)(M * gp), 2.f), x = randb((size_t)(M * n), 1.f, 41);
    std::vector<int8_t> q((size_t)(M * n)), wq(q.size());
    std::vector<float> s((size_t)(M * n / 256)), ws(s.size());
    std::vector<uint16_t> y((size_t)(M * n)), wy(y.size());
    std::vector<RadTensor> t = { t2(g.data() + n, RAD_BF16, M, n, gp), t2(x.data(), RAD_BF16, M, n),
                                 t2(q.data(), RAD_I8, M, n), t2(s.data(), RAD_F32, M, n / 256),
                                 t2(y.data(), RAD_BF16, M, n) };
    Params P; P.i("M", M).i("n", n).i("group", 256).s("dtype", "bf16").s("act", "sigmoid");
    if (run(r4d_rad_gate_had_quant_iq8r, t, P) != RAD_OK) { fail("gate_had_quant_iq8r", "launch refused"); return; }
    std::vector<float> row((size_t)n);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t i = 0; i < n; ++i) {
            const float gv = b2f(g[(size_t)(m * gp + n + i)]);
            const uint16_t ab = f2b(1.0f / (1.0f + std::exp(-gv)));
            const uint16_t h = f2b(b2f(ab) * b2f(x[(size_t)(m * n + i)]));
            wy[(size_t)(m * n + i)] = h;
            row[(size_t)i] = b2f(h);
        }
        host_quant(row.data(), n, 256, &wq[(size_t)(m * n)], &ws[(size_t)(m * n / 256)]);
    }
    cmp_codes("gate_had_quant_iq8r", q, wq, s, ws);
    long long bad = 0;
    for (size_t i = 0; i < y.size(); ++i) bad += y[i] != wy[i];
    if (bad) fail("gate_had_quant_iq8r", "%lld bf16 products differ", bad);
}

/* rms_mod_had_quant_i8g: the emulated rms_mod's row, then the host quantiser. Krea 2's norm:
 * a zero-centred gain, the norm and gain rounded once. */
static void test_rms_mod(int64_t group, int gated) {
    const int64_t M = 7, n = 1536, n_seq = 2;
    std::vector<uint16_t> y = randb((size_t)(M * n), 1.f), gt = randb((size_t)(n_seq * n), 0.5f);
    std::vector<uint16_t> sc = randb((size_t)(n_seq * 2 * n), 0.3f), w = randb((size_t)n, 0.2f);
    std::vector<uint16_t> x0 = randb((size_t)(M * n), 2.f, 131);
    std::vector<int32_t> cu = { 0, 3, (int32_t)M };
    std::vector<uint16_t> xa = x0, xb = x0, z((size_t)(M * n)), zb((size_t)(M * n));
    std::vector<int8_t> q((size_t)(M * n)), wq(q.size());
    std::vector<float> s((size_t)(M * n / group)), ws(s.size());
    Params P;
    P.i("M", M).i("n", n).f("eps", 1e-5).i("group", group).i("gated", gated).s("dtype", "bf16")
     .f("wadd", 1.0).i("norm_once", 1);
    std::vector<RadTensor> ta = { t2(y.data(), RAD_BF16, M, n), t2(gt.data(), RAD_BF16, n_seq, n),
                                  t2(sc.data(), RAD_BF16, n_seq, 2 * n), t1(w.data(), RAD_BF16, n),
                                  t1(cu.data(), RAD_I32, n_seq + 1), t2(xa.data(), RAD_BF16, M, n),
                                  t2(z.data(), RAD_BF16, M, n) };
    if (!gated) { ta[0] = RadTensor{}; ta[1] = RadTensor{}; }
    if (run(r4d_rad_rms_mod, ta, P) != RAD_OK) { fail("rms_mod", "launch refused"); return; }
    std::vector<RadTensor> tb = { t2(y.data(), RAD_BF16, M, n), t2(gt.data(), RAD_BF16, n_seq, n),
                                  t2(sc.data(), RAD_BF16, n_seq, 2 * n), t1(w.data(), RAD_BF16, n),
                                  t1(cu.data(), RAD_I32, n_seq + 1), t2(xb.data(), RAD_BF16, M, n),
                                  t2(q.data(), RAD_I8, M, n), t2(s.data(), RAD_F32, M, n / group),
                                  t2(zb.data(), RAD_BF16, M, n) };
    if (!gated) { tb[0] = RadTensor{}; tb[1] = RadTensor{}; }
    if (run(r4d_rad_rms_mod_had_quant_i8g, tb, P) != RAD_OK) {
        fail("rms_mod_had_quant_i8g", "launch refused at group %lld", group);
        return;
    }
    std::vector<float> row((size_t)n);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t i = 0; i < n; ++i) row[(size_t)i] = b2f(z[(size_t)(m * n + i)]);
        host_quant(row.data(), n, group, &wq[(size_t)(m * n)], &ws[(size_t)(m * n / group)]);
    }
    char what[96];
    std::snprintf(what, sizeof what, "rms_mod_had_quant_i8g group %lld gated %d", (long long)group, gated);
    cmp_codes(what, q, wq, s, ws);
    long long bad = 0, badx = 0;
    for (size_t i = 0; i < z.size(); ++i) { bad += z[i] != zb[i]; badx += xa[i] != xb[i]; }
    if (bad || badx) fail(what, "%lld z and %lld residual values differ from rms_mod's", bad, badx);
}

/* ---- the GEMMs over IQ8R's planes, laid out by the hook */
struct Iq8rWeight {
    int64_t N = 0, K = 0;
    std::vector<int8_t> codes;
    std::vector<uint8_t> s1;          /* [N][K/256] */
    std::vector<uint16_t> s2;         /* [N] bf16 */
    std::vector<uint8_t> frag;        /* the laid-out codes */
    std::vector<uint16_t> tiles;      /* the laid-out scales */
};

static bool lay_out(Iq8rWeight& W) {
    RadEncoding e = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(e.transform, "fwht128");
    Params P; P.i("N", W.N).i("K", W.K).i("group", 256).s("dtype", "i8a8h");
    RadTensor pc = t2(W.codes.data(), RAD_I8, W.N, W.K);
    RadTensor ps[2] = { t2(W.s1.data(), RAD_U8, W.N, W.K / 256), t2(W.s2.data(), RAD_BF16, W.N, 1) };
    const int sc[1] = { 0 }, ss[2] = { 1, 2 };
    RadLayout L{};
    if (r4d_rad_layout_i8_block(P.p.data(), (int)P.p.size(), 2, &e, sc, &pc, 1, &L) != RAD_OK) return false;
    W.frag.resize((size_t)L.bytes);
    if (r4d_rad_relayout_i8_block(P.p.data(), (int)P.p.size(), 2, &e, sc, &pc, 1, W.frag.data(),
                                  L.bytes) != RAD_OK)
        return false;
    if (r4d_rad_layout_i8_block(P.p.data(), (int)P.p.size(), 3, &e, ss, ps, 2, &L) != RAD_OK) return false;
    W.tiles.resize((size_t)L.bytes / 2);
    if (r4d_rad_relayout_i8_block(P.p.data(), (int)P.p.size(), 3, &e, ss, ps, 2, W.tiles.data(),
                                  L.bytes) != RAD_OK)
        return false;
    /* The product does not come apart into its levels. */
    if (r4d_rad_unrelayout_i8_block(P.p.data(), (int)P.p.size(), 3, &e, ss, W.tiles.data(), L.bytes,
                                    ps, 2) == RAD_OK)
        return false;
    /* A 128-group dtype over the same planes is refused. */
    Params P128; P128.i("N", W.N).i("K", W.K).i("group", 128).s("dtype", "i8a8h");
    return r4d_rad_layout_i8_block(P128.p.data(), (int)P128.p.size(), 3, &e, ss, ps, 2, &L) != RAD_OK;
}

static Iq8rWeight make_weight(int64_t N, int64_t K) {
    Iq8rWeight W;
    W.N = N; W.K = K;
    W.codes.resize((size_t)(N * K));
    W.s1.resize((size_t)(N * K / 256));
    W.s2.resize((size_t)N);
    std::uniform_int_distribution<int> c(-127, 127), u(1, 255);
    std::normal_distribution<float> d(0.f, 1.f);
    for (auto& v : W.codes) v = (int8_t)c(rng);
    for (auto& v : W.s1) v = (uint8_t)u(rng);
    for (auto& v : W.s2) v = f2b(std::fabs(d(rng)) * 1e-4f + 1e-6f);
    return W;
}

static void check_gemm(const char* what, const Iq8rWeight& W, int64_t M, const std::vector<int8_t>& a,
                       const std::vector<float>& as, const std::vector<uint16_t>& y) {
    const int64_t N = W.N, K = W.K, G = K / 256;
    long long bad = 0;
    double worst = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n) {
            double want = 0, mag = 0;
            for (int64_t g = 0; g < G; ++g) {
                long long acc = 0, am = 0;
                for (int64_t k = g * 256; k < g * 256 + 256; ++k) {
                    const long long p = (long long)a[(size_t)(m * K + k)] * W.codes[(size_t)(n * K + k)];
                    acc += p;
                    am += p < 0 ? -p : p;
                }
                const double ws = b2f(f2b((float)W.s1[(size_t)(n * G + g)] * b2f(W.s2[(size_t)n])));
                const double sc = ws * as[(size_t)(m * G + g)];
                want += (double)acc * sc;
                mag += (double)am * std::fabs(sc);
            }
            const double got = b2f(y[(size_t)(m * N + n)]);
            const double tol = std::ldexp(1.0, -8) * std::fabs(want) + 1e-6 * mag + 1e-30;
            worst = std::fmax(worst, std::fabs(got - want) / tol);
            bad += !(std::fabs(got - want) <= tol);
        }
    if (bad) fail(what, "%lld of %lld outputs off the double sum", bad, M * N);
    std::printf("  %-34s worst %.3f of the bound\n", what, worst);
}

static void test_gemms() {
    Iq8rWeight W = make_weight(256, 1024);
    if (!lay_out(W)) { fail("IQ8R layout", "the hook refused IQ8R's planes or accepted a wrong form"); return; }
    const int64_t K = W.K, N = W.N, G = K / 256;
    std::uniform_int_distribution<int> c(-127, 127);
    std::uniform_real_distribution<float> sd(1e-3f, 2e-2f);
    for (int64_t M : { (int64_t)130, (int64_t)20, (int64_t)3 }) {
        std::vector<int8_t> a((size_t)(M * K));
        std::vector<float> as((size_t)(M * G));
        for (auto& v : a) v = (int8_t)c(rng);
        for (auto& v : as) v = sd(rng);
        std::vector<uint16_t> y((size_t)(M * N), 0);
        auto ops = [&](std::vector<uint16_t>& out, bool declared_two) {
            /* The scale view as an arch declares it (two planes at [N][K]) or as the stored plane. */
            RadTensor bs = declared_two ? t2(W.tiles.data(), RAD_U8, N, K)
                                        : t2((void*)W.tiles.data(), RAD_BF16, N, G);
            return std::vector<RadTensor>{ t2(a.data(), RAD_I8, M, K), t2(as.data(), RAD_F32, M, G),
                                           t2((void*)W.frag.data(), RAD_I8, N, K), bs,
                                           t2(out.data(), RAD_BF16, M, N) };
        };
        Params P; P.i("M", M).i("N", N).i("K", K).i("group", 256).s("dtype", "i8a8h");
        {
            auto t = ops(y, true);
            if (run(r4d_rad_gemm_iq8r_tiled, t, P) != RAD_OK) fail("gemm_iq8r_tiled", "launch refused at M %lld", M);
            else check_gemm(("gemm_iq8r_tiled M " + std::to_string(M)).c_str(), W, M, a, as, y);
        }
        if (M > 64) continue;
        /* The narrow tile: split over the scratch it asks for, and unsplit without it. */
        RadArgs qa{};
        std::vector<RadTensor> tq = ops(y, false);
        qa.t = tq.data(); qa.n_t = (int)tq.size(); qa.p = P.p.data(); qa.n_p = (int)P.p.size();
        const int64_t need = r4d_rad_gemm_iq8r_m16_scratch(&qa);
        std::vector<float> scratch((size_t)(need / 4 + 4));
        for (int split = 1; split >= 0; --split) {
            std::vector<uint16_t> yn((size_t)(M * N), 0);
            auto t = ops(yn, split == 0);
            const int rc = split ? run(r4d_rad_gemm_iq8r_m16, t, P, scratch.data(), need)
                                 : run(r4d_rad_gemm_iq8r_m16, t, P);
            const std::string nm = "gemm_iq8r_nt_m16 M " + std::to_string(M) +
                                   (split && need ? " split" : " unsplit");
            if (rc != RAD_OK) fail("gemm_iq8r_nt_m16", "launch refused at M %lld", M);
            else check_gemm(nm.c_str(), W, M, a, as, yn);
        }
    }
}

int main() {
    const LaunchFn ref = libref_had_quant();
    std::printf("libref: %s\n", ref ? "loaded" : "not found (host restatement only)");
    test_had_quant(ref);
    test_gated();
    test_gate();
    for (int64_t group : { (int64_t)128, (int64_t)256 })
        for (int gated : { 0, 1 }) test_rms_mod(group, gated);
    test_gemms();
    std::printf("%s (%d failures)\n", g_fails ? "FAIL" : "ok", g_fails);
    return g_fails ? 1 : 0;
}
