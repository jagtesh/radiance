/* quant_m2xfp_gpu_test.cpp -- the m2xfp4 scale search on the card writes the host's bytes.
 *
 * libquant's card path (libquant/lq_gpu.h, m2xfp_gpu) promises the host loop's planes, so a
 * container does not depend on the machine that converted it. The card does not divide: it
 * compares each weight against the exact rounding thresholds of the host's division
 * (lq_m2xfp_gpu.hip), so the cases put weights where that argument is thinnest: exactly on a
 * code's midpoint times a candidate scale and one ulp either side, negative values small enough
 * that the quotient underflows to zero, subnormal and near-overflow groups, zero groups,
 * infinities and NaNs. They also cover each bias sweep, a short last group and a short last
 * subgroup, and calls from several threads at once.
 *
 * The unit entry runs with every card hidden and checks nothing but the skip; the _card entry
 * runs the comparisons.
 */
#include "quant_fixture.h"

#include <dlfcn.h>

#include <limits>
#include <thread>

using namespace rad;
using namespace qfix;

namespace {

RadQuantDevicesFn devices_hook() {
    const rad::Plugin* p = reg().plugin("libquant");
    return p && p->handle ? (RadQuantDevicesFn)dlsym(p->handle, "rad_quant_devices") : nullptr;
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

/* Weights on and beside the rounding boundaries: a group's largest value fixes its exponent,
 * and the rest are a code midpoint times one of the candidate scales, moved by -1, 0 or 1 ulp. */
std::vector<float> boundaries(int64_t n, uint64_t seed, float scale) {
    std::vector<float> w = draw(n, seed, 6.0f);
    static const float mid[7] = { 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f };
    uint64_t z = seed * 0x9E3779B97F4A7C15ull + 1;
    auto next = [&]() {
        z ^= z << 13; z ^= z >> 7; z ^= z << 17;
        return (uint32_t)(z >> 32);
    };
    for (int64_t i = 0; i < n; ++i) {
        w[(size_t)i] *= scale;
        const uint32_t r = next();
        if (r % 3 == 0) continue;                       /* a third stay as drawn */
        const int e = -9 + (int)((r >> 4) % 8);         /* around the drawn values' exponents */
        const float c = 1.0f + 0.25f * (float)((r >> 8) & 3);
        float v = std::ldexp(mid[(r >> 12) % 7] * c, e) * scale;
        const int step = (int)((r >> 16) % 3) - 1;
        if (step) v = std::nextafter(v, step > 0 ? std::numeric_limits<float>::infinity() : 0.0f);
        w[(size_t)i] = (r >> 20) & 1 ? -v : v;
    }
    return w;
}

struct Case {
    const char* what;
    int64_t N, K;
    int adaptive, wide;
    float scale;
    int special;       /* 1: zero groups and tiny negatives; 2: infinities and NaNs */
};

}  /* namespace */

TEST(the_card_writes_the_hosts_bytes) {
    NEED_LIBQUANT();
    const RadQuantDevicesFn fn = devices_hook();
    REQUIRE(fn != nullptr);
    const int zero[] = { 0 };
    const int st = fn(zero, 1);
    if (st == RAD_E_UNSUPPORTED) SKIP("this libquant has no device path");
    if (st != RAD_OK) SKIP("no card visible");
    REQUIRE_EQ(fn(nullptr, 0), (int)RAD_OK);

    const Case cases[] = {
        { "wide sweep, whole groups",                 512, 2304, 1, 1, 1.0f,   0 },
        { "narrow sweep",                             300, 1152, 1, 0, 1.0f,   0 },
        { "bias pinned",                              300, 1152, 0, 0, 1.0f,   0 },
        { "a short last group and subgroup",          700,  301, 1, 1, 1.0f,   0 },
        { "an odd column count below a group",       2000,   27, 1, 1, 1.0f,   0 },
        { "zero groups and underflowing negatives",   400,  512, 1, 1, 1.0f,   1 },
        { "subnormal groups",                         400,  512, 1, 1, 1e-37f, 1 },
        { "the smallest exponents",                   400,  512, 1, 1, 3e-44f, 1 },
        { "near overflow",                            400,  512, 1, 1, 1e36f,  0 },
        { "infinities and NaNs",                      400,  512, 1, 1, 1.0f,   2 },
    };
    int n = 0;
    for (const Case& c : cases) {
        std::vector<float> w = boundaries(c.N * c.K, 4100 + (uint64_t)n++, c.scale);
        if (c.special == 1)
            for (int64_t i = 0; i < c.N * c.K; ++i) {
                if ((i / 32) % 5 == 0) w[(size_t)i] = 0.0f;                 /* whole zero groups */
                else if (i % 11 == 0) w[(size_t)i] = -1e-45f;               /* quotient underflows */
                else if (i % 13 == 0) w[(size_t)i] = -0.0f;
            }
        if (c.special == 2)
            for (int64_t i = 0; i < c.N * c.K; i += 97)
                w[(size_t)i] = (i / 97) % 3 == 0 ? std::numeric_limits<float>::infinity()
                             : (i / 97) % 3 == 1 ? -std::numeric_limits<float>::infinity()
                                                 : std::numeric_limits<float>::quiet_NaN();
        Opts o;
        o.i("adaptive", c.adaptive).i("wide", c.wide);
        REQUIRE_EQ(fn(nullptr, 0), (int)RAD_OK);
        const Quantised host = quantise(quantizer("m2xfp4"), o, "blk.0.w.weight", c.N, c.K, w);
        REQUIRE_EQ(fn(zero, 1), (int)RAD_OK);
        const Quantised card = quantise(quantizer("m2xfp4"), o, "blk.0.w.weight", c.N, c.K, w);
        REQUIRE_EQ(host.status, RAD_OK);
        REQUIRE_EQ(card.status, RAD_OK);
        std::string where;
        const bool ok = same(host, card, &where);
        std::fprintf(stderr, "    %-44s %s%s\n", c.what, ok ? "same bytes" : "DIFFERS at ",
                     ok ? "" : where.c_str());
        CHECK(ok);
    }

    /* Weights quantised side by side, as a converter with several weights in flight would. */
    constexpr int kSide = 4;
    std::vector<std::vector<float>> ws;
    std::vector<Quantised> hosts, cards(kSide);
    Opts o;
    o.i("adaptive", 1).i("wide", 1);
    REQUIRE_EQ(fn(nullptr, 0), (int)RAD_OK);
    for (int x = 0; x < kSide; ++x) {
        ws.push_back(boundaries(600 * 1152, 5200 + (uint64_t)x, 1.0f));
        hosts.push_back(quantise(quantizer("m2xfp4"), o, "blk.0.w.weight", 600, 1152, ws.back()));
    }
    REQUIRE_EQ(fn(zero, 1), (int)RAD_OK);
    std::vector<std::thread> th;
    for (int x = 0; x < kSide; ++x)
        th.emplace_back([&, x] {
            Opts ox = o;
            cards[(size_t)x] = quantise(quantizer("m2xfp4"), ox, "blk.0.w.weight", 600, 1152,
                                        ws[(size_t)x]);
        });
    for (std::thread& t : th) t.join();
    int bad = 0;
    std::string where;
    for (int x = 0; x < kSide; ++x)
        bad += cards[(size_t)x].status != RAD_OK || !same(hosts[(size_t)x], cards[(size_t)x], &where);
    std::fprintf(stderr, "    %-44s %d of %d differ\n", "four weights side by side", bad, kSide);
    CHECK_EQ(bad, 0);
    REQUIRE_EQ(fn(nullptr, 0), (int)RAD_OK);
}

RAD_TEST_MAIN()
