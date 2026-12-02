/* quant_search_gpu_test.cpp -- rule=search on the card writes the host's bytes.
 *
 * rtn's rule=search (libquant/lq_grid.cpp) runs on the card when rad-convert --gpus names one
 * (libquant/lq_search_gpu.hip): the rotation and each block's scale search there, a thread a
 * block doing the host's f64 loop in the host's order, the rest on the host as before. That
 * promises the host's planes byte for byte, so each case quantises one weight on the host and on
 * card 0 and compares every plane. The cases are the forms the recipes use: IQ8R's (i8, a u8
 * sub-scale a 256 under one bf16 a row, fwht128, clamp=sym), its group-128 bf16 form, the
 * drafter head's asymmetric u2 and the embedding's u6 (no rotation, so imatrix-weighted), a float
 * first level under a second (whose second pass searches again on the card), and a short last
 * block. Weights carry outliers, and one case is scaled into f16-subnormal scales.
 *
 * The unit entry runs with every card hidden and checks that the card is refused; the _card entry
 * runs the comparisons.
 */
#include "quant_fixture.h"

#include <dlfcn.h>

#include <chrono>

using namespace rad;
using namespace qfix;

namespace {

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

bool same(const Quantised& a, const Quantised& b, std::string* where) {
    if (a.enc.n_planes != b.enc.n_planes) { *where = "plane count"; return false; }
    for (int i = 0; i < a.enc.n_planes; ++i) {
        const std::vector<uint8_t>& x = a.planes[(size_t)i];
        const std::vector<uint8_t>& y = b.planes[(size_t)i];
        if (x.size() != y.size()) { *where = std::string(a.enc.plane[i].role) + " size"; return false; }
        for (size_t j = 0; j < x.size(); ++j)
            if (x[j] != y[j]) {
                *where = std::string(a.enc.plane[i].role) + " byte " + std::to_string(j);
                return false;
            }
    }
    return true;
}

struct Case {
    const char* what;
    const char* opts;      /* key=value,... */
    int64_t N, K;
    float scale;
    bool imatrix;
};

Opts parse(const char* s) {
    Opts o;
    std::string all(s);
    size_t p = 0;
    while (p < all.size()) {
        size_t e = all.find(',', p);
        if (e == std::string::npos) e = all.size();
        const std::string kv = all.substr(p, e - p);
        const size_t q = kv.find('=');
        o.s(kv.substr(0, q).c_str(), kv.substr(q + 1).c_str());
        p = e + 1;
    }
    return o;
}

double secs(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

TEST(the_card_is_refused_without_a_card) {
    NEED_LIBQUANT();
    REQUIRE(devices_hook() != nullptr);
    if (card(true)) {
        card(false);
        SKIP("a card is visible; the _card entry runs the comparisons");
    }
    CHECK(!card(true));
}

TEST(the_card_searches_the_hosts_bytes) {
    NEED_LIBQUANT();
    if (!card(true)) SKIP("no card visible");
    card(false);
    const Case cs[] = {
        { "IQ8R: i8, u8 a 256 under bf16, fwht128", "codes=i8,group=256,scale=u8,scale2=bf16,"
          "block2=1x*,transform=fwht128,clamp=sym,rule=search", 768, 3072, 1.0f, false },
        { "IQ8R down: i8, bf16 a 128, fwht128", "codes=i8,group=128,scale=bf16,transform=fwht128,"
          "clamp=sym,rule=search", 1024, 2048, 1.0f, false },
        { "drafter head: u2 zero u8, f16 a 128", "codes=u2,zero=u8,group=128,scale=f16,rule=search",
          512, 2048, 1.0f, true },
        { "embedding: u6 zero u6, bf16 a 128", "codes=u6,zero=u6,group=128,scale=bf16,rule=search",
          512, 2048, 1.0f, true },
        { "i4, e4m3 a 32 under f32 (searched again)", "codes=i4,group=32,scale=fp8_e4m3,scale2=f32,"
          "rule=search", 256, 2048, 1.0f, true },
        { "i8 sym, a short last block, imatrix", "codes=i8,group=256,scale=bf16,clamp=sym,rule=search",
          300, 1000, 1.0f, true },
        { "i8, f16 a 128, scales in f16's subnormals", "codes=i8,group=128,scale=f16,transform=fwht128,"
          "clamp=sym,rule=search", 256, 1024, 1e-6f, false },
    };
    for (const Case& c : cs) {
        std::vector<float> w = draw(c.N * c.K, 7 + (uint64_t)c.K, 8.0f);
        for (float& x : w) x *= c.scale;
        std::vector<float> imp;
        if (c.imatrix) {
            imp = draw(c.K, 99, 0.0f);
            for (float& x : imp) x = 1.0f + 40.0f * x * x;
        }
        Opts o = parse(c.opts);
        REQUIRE(card(false));
        auto t0 = std::chrono::steady_clock::now();
        const Quantised h = quantise(quantizer("rtn"), o, "blk.0.attn_q.weight", c.N, c.K, w,
                                     c.imatrix ? imp.data() : nullptr);
        const double th = secs(t0);
        REQUIRE(card(true));
        t0 = std::chrono::steady_clock::now();
        const Quantised d = quantise(quantizer("rtn"), o, "blk.0.attn_q.weight", c.N, c.K, w,
                                     c.imatrix ? imp.data() : nullptr);
        const double td = secs(t0);
        card(false);
        REQUIRE_EQ(h.status, RAD_OK);
        REQUIRE_EQ(d.status, RAD_OK);
        std::string where;
        const bool ok = same(h, d, &where);
        std::fprintf(stderr, "    %-44s %s (host %.2f s, card %.2f s)\n", c.what,
                     ok ? "the host's bytes" : ("differs at " + where).c_str(), th, td);
        CHECK(ok);
    }
}

/* Not a check: SEARCH_BENCH=1 times IQ8R's search over `SEARCH_BENCH_GB` GB of f32 weight (default
 * 1) in 12288x3072 pieces on the card. */
TEST(bench_iq8r_search) {
    NEED_LIBQUANT();
    if (!getenv("SEARCH_BENCH")) SKIP("set SEARCH_BENCH=1 to time the card");
    if (!card(true)) SKIP("no card visible");
    const int64_t N = 12288, K = 3072;
    const double gb = getenv("SEARCH_BENCH_GB") ? atof(getenv("SEARCH_BENCH_GB")) : 1.0;
    const int pieces = std::max(1, (int)(gb * 1e9 / (double)(N * K * 4)));
    const std::vector<float> w = draw(N * K, 5, 8.0f);
    Opts o = parse("codes=i8,group=256,scale=u8,scale2=bf16,block2=1x*,transform=fwht128,"
                   "clamp=sym,rule=search");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < pieces; ++i) {
        const Quantised d = quantise(quantizer("rtn"), o, "blk.0.attn_q.weight", N, K, w);
        REQUIRE_EQ(d.status, RAD_OK);
    }
    const double t = secs(t0);
    card(false);
    std::fprintf(stderr, "    BENCH iq8r search: %d x %lldx%lld (%.2f G values) in %.2f s, %.2f G values/s\n",
                 pieces, (long long)N, (long long)K, pieces * (double)(N * K) / 1e9, t,
                 pieces * (double)(N * K) / 1e9 / t);
}

}  /* namespace */

RAD_TEST_MAIN()
