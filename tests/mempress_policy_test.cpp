/* mempress_policy_test.cpp -- the memory pressure manager's pure policy (core/mempress/policy.h),
 * its calibration file (calib.h) and the engine-local extent table (table.h). docs/MEMORY_PRESSURE.md
 * §12.1: pressure levels at every boundary, ladder order over random fleets (I5), global LRU for
 * KV, the best-fit tail, T_hold, the queued-claim exemption, the golden plans A and B of §8.8, and
 * the host ladder with Drop only when the disk is CRITICAL. No device, no files except calib's. */
#include "mempress/calib.h"
#include "mempress/params.h"
#include "rad_core.h"
#include "mempress/clock.h"
#include "mempress/policy.h"
#include "mempress/table.h"
#include "rad_test.h"

#include <cmath>
#include <fstream>
#include <map>
#include <random>
#include <set>

using namespace rad::mp;

namespace {

constexpr int64_t KiB = 1024, MiB = 1024 * KiB, GiB = 1024 * MiB;
constexpr uint64_t S = 1000000000ull;   /* one second in ns */
int64_t gib(double g) { return (int64_t)std::llround(g * (double)GiB); }
/* The built-in defaults of every --mem-* tunable: the values §8 of the blueprint gives. */
const PolicyParams P = policy_params(rad::Config{});

Extent slack(uint64_t id, int64_t bytes, SlackKind k = SlackKind::Arena) {
    Extent e;
    e.id = id; e.cls = Class::Slack; e.state = State::Resident; e.tier = Tier::Vram;
    e.bytes = e.vram_bytes = bytes; e.slack = k;
    return e;
}
Extent kv(uint64_t id, uint64_t conv, int64_t bytes, uint64_t last_use, uint32_t depth = 0, int64_t unit = 512 * KiB) {
    Extent e;
    e.id = id; e.cls = Class::KvIdle; e.state = State::Resident; e.tier = Tier::Vram;
    e.bytes = e.vram_bytes = bytes; e.owner_sub = conv; e.last_use_ns = last_use; e.depth = depth; e.unit = unit;
    e.source = Source::HostStore;
    return e;
}
Extent layer(uint64_t id, uint64_t index, int64_t bytes, bool clean = true) {
    Extent e;
    e.id = id; e.cls = Class::Weights; e.state = State::Resident; e.tier = Tier::Vram;
    e.bytes = e.vram_bytes = bytes; e.owner_sub = index; e.weight = WeightKind::Layer; e.clean = clean;
    e.source = clean ? Source::LayoutCache : Source::HostStore;
    return e;
}
Extent delta(uint64_t id, int64_t bytes, bool cached) {
    Extent e = layer(id, 0, bytes, cached);
    e.weight = WeightKind::LoraDelta;
    e.source = cached ? Source::LayoutCache : Source::Rebuild;
    return e;
}
Extent cond_pool(uint64_t id, int64_t bytes) {
    Extent e;
    e.id = id; e.cls = Class::Cond; e.state = State::Resident; e.tier = Tier::Vram; e.bytes = e.vram_bytes = bytes;
    return e;
}

int64_t total(const Plan& p, int engine = -1) {
    int64_t n = 0;
    for (const auto& it : p.items) if (engine < 0 || it.engine == engine) n += it.bytes;
    return n;
}

/* §8.8: Swift idle with three 60K-token conversations (32 KiB a token), every layer group about
 * 251 MiB, the arena 0.82 GiB; card 31.86 GiB, reserve 0.25 GiB. */
struct Fleet {
    static constexpr int kSwift = 1, kKrea = 2;
    int64_t conv_bytes = 60000LL * 32 * KiB;
    std::vector<EngineView> engines;
    int64_t capacity = gib(31.86), reserve = gib(0.25);
    int64_t used = 0;
    uint64_t now = 100000 * S;
    Fleet() {
        EngineView swift;
        swift.id = kSwift; swift.model = "radiance-swift"; swift.last_active_ns = now - 600 * S;
        uint64_t id = 1;
        swift.extents.push_back(slack(id++, gib(0.82)));
        for (int c = 0; c < 3; ++c) swift.extents.push_back(kv(id++, 1000 + c, conv_bytes, now - (900 - 100 * c) * S));
        for (int l = 0; l < 64; ++l) swift.extents.push_back(layer(id++, l, 251 * MiB));
        Extent mg = layer(id++, 0, 10 * MiB);
        mg.weight = WeightKind::ModelGroup;
        swift.extents.push_back(mg);
        swift.committed = gib(16.82) + 3 * conv_bytes;
        used = swift.committed;
        engines.push_back(swift);
        EngineView krea;
        krea.id = kKrea; krea.model = "krea2"; krea.last_active_ns = now;
        engines.push_back(krea);
    }
    Pressure for_demand(int64_t demand) const {
        TierInput t;
        t.capacity = capacity; t.free = capacity - used; t.reserve = reserve; t.watermark_floor = P.vram_watermark_floor;
        return pressure(t, demand, parkable_vram(kKrea, engines), true, P);
    }
};

}  /* namespace */

/* ------------------------------------------------------------------ pressure */

TEST(pressure_levels_at_every_boundary) {
    TierInput t;
    t.capacity = 32 * GiB; t.reserve = 256 * MiB; t.claims = 0; t.watermark_floor = 512 * MiB;
    const int64_t W = std::max<int64_t>(512 * MiB, (int64_t)(0.03 * 32 * GiB));
    /* No claim: H >= W is NONE, just below is LOW, at H == 0 still LOW. */
    t.free = t.reserve + W;
    Pressure p = pressure(t, 0, 0, false, P);
    CHECK_EQ(p.watermark, W);
    CHECK_EQ(p.headroom, W);
    CHECK(p.level == Level::None);
    t.free = t.reserve + W - 1;
    CHECK(pressure(t, 0, 0, false, P).level == Level::Low);
    t.free = t.reserve;
    CHECK(pressure(t, 0, 0, false, P).level == Level::Low);
    /* A claim that fits is LOW, never NONE. */
    t.free = t.reserve + W + GiB;
    CHECK(pressure(t, GiB, 0, true, P).level == Level::Low);
    CHECK_EQ(pressure(t, GiB, 0, true, P).need, -W);
    /* need = N - H: 0 is not HIGH; 1 byte with enough parkable is HIGH; need == X HIGH; X+1 CRITICAL. */
    t.free = t.reserve + 4 * GiB;
    p = pressure(t, 4 * GiB, 10 * GiB, true, P);
    CHECK_EQ(p.need, 0);
    CHECK(p.level == Level::Low);
    p = pressure(t, 4 * GiB + 1, 10 * GiB, true, P);
    CHECK_EQ(p.need, 1);
    CHECK(p.level == Level::High);
    p = pressure(t, 6 * GiB, 2 * GiB, true, P);
    CHECK_EQ(p.need, 2 * GiB);
    CHECK(p.level == Level::High);
    p = pressure(t, 6 * GiB + 1, 2 * GiB, true, P);
    CHECK(p.level == Level::Critical);
    /* Claims of others count against headroom; negative headroom with no claim needs reclaim. */
    t.claims = 5 * GiB;
    p = pressure(t, 0, 2 * GiB, false, P);
    CHECK_EQ(p.headroom, -GiB);
    CHECK_EQ(p.need, GiB);
    CHECK(p.level == Level::High);
    /* The watermark is 3% of capacity above the floor. */
    t.capacity = 100 * GiB;
    CHECK_EQ(pressure(t, 0, 0, false, P).watermark, 3 * GiB);
}

TEST(claim_slack_is_half_the_watermark_capped_at_256_mib) {
    CHECK_EQ(claim_slack(256 * MiB, P), 128 * MiB);
    CHECK_EQ(claim_slack(GiB, P), 256 * MiB);
    CHECK_EQ(claim_slack(0, P), 0);
}

/* ------------------------------------------------------------------ golden plans (§8.8) */

TEST(golden_plan_a_krea2_without_lora_parks_the_arena_and_the_oldest_conversation_tail) {
    Fleet f;
    const Pressure p = f.for_demand(gib(11.61));
    /* Room for KV: 31.86 - 0.25 - 16.82 - 11.61 = 3.18 GiB; 5.49 GiB of KV, so 2.31 GiB short. */
    CHECK_NEAR((double)p.need / GiB, 2.31, 0.01);
    CHECK(p.level == Level::High);
    const Plan plan = plan_vram(p.need, Fleet::kKrea, f.engines, defaults(), P, f.now);
    REQUIRE(plan.ok());
    REQUIRE_EQ(plan.items.size(), (size_t)2);
    CHECK(plan.items[0].rung == Rung::R0a);
    CHECK(plan.items[0].cls == Class::Slack);
    CHECK_EQ(plan.items[0].bytes, gib(0.82));
    CHECK(plan.items[1].rung == Rung::R1a);
    CHECK_EQ(plan.items[1].extent, (uint64_t)2);          /* the oldest conversation */
    CHECK(plan.items[1].partial);
    CHECK_NEAR((double)plan.items[1].bytes / GiB, 1.49, 0.01);
    CHECK_EQ(plan.items[1].bytes % (512 * KiB), 0);
    CHECK(plan.items[1].bytes - (p.need - gib(0.82)) < 512 * KiB);
    /* No layers move. */
    for (const auto& it : plan.items) CHECK(it.cls != Class::Weights);
    CHECK(plan.stop.empty());
    /* Restoring those 1.49 GiB from the HostStore at the §8.8 10 GiB/s takes 0.15-0.31 s. */
    const double r = restore_s(defaults(), Source::HostStore, plan.items[1].bytes);
    CHECK(r >= 0.14 && r <= 0.31);
}

TEST(golden_plan_b_krea2_with_lora_parks_all_kv_the_arena_and_layers_41_to_63) {
    Fleet f;
    const Pressure p = f.for_demand(gib(21.23));
    CHECK(p.level == Level::High);
    const Plan plan = plan_vram(p.need, Fleet::kKrea, f.engines, defaults(), P, f.now);
    REQUIRE(plan.ok());
    /* Arena, the three conversations whole (oldest first), then 23 layer groups from 63 down. */
    REQUIRE_EQ(plan.items.size(), (size_t)(1 + 3 + 23));
    CHECK(plan.items[0].rung == Rung::R0a);
    for (int c = 0; c < 3; ++c) {
        CHECK(plan.items[1 + c].rung == Rung::R1a);
        CHECK_EQ(plan.items[1 + c].extent, (uint64_t)(2 + c));
        CHECK_EQ(plan.items[1 + c].bytes, f.conv_bytes);
        CHECK(!plan.items[1 + c].partial);
    }
    int64_t layers = 0;
    std::vector<uint64_t> got;
    for (size_t i = 4; i < plan.items.size(); ++i) {
        const auto& it = plan.items[i];
        CHECK(it.rung == Rung::R3a);
        got.push_back(it.extent);
        layers += it.bytes;
    }
    /* Extent ids 5..68 are layers 0..63: the deepest 23 are ids 68 down to 46 (layers 63..41). */
    for (size_t k = 0; k < got.size(); ++k) CHECK_EQ(got[k], (uint64_t)(68 - k));
    CHECK_NEAR((double)layers / GiB, 5.64, 0.01);
    /* About 5.62 GiB was short after the KV and the arena. */
    CHECK_NEAR((double)(p.need - gib(0.82) - 3 * f.conv_bytes) / GiB, 5.62, 0.02);
    /* Swift's next request: about 1.2 s of layer restore at 4.8 GiB/s. */
    const double r = restore_s(defaults(), Source::LayoutCache, layers);
    CHECK(r > 1.1 && r < 1.3);
}

/* ------------------------------------------------------------------ the ladder's order */

TEST(best_fit_tail_takes_the_smallest_candidate_that_covers_the_rest) {
    EngineView a;
    a.id = 1;
    a.extents = { slack(1, 1000 * MiB), slack(2, 150 * MiB), slack(3, 50 * MiB) };
    std::vector<EngineView> fleet{a};
    Plan p = plan_vram(100 * MiB, 9, fleet, defaults(), P, 0);
    REQUIRE_EQ(p.items.size(), (size_t)1);
    CHECK_EQ(p.items[0].extent, (uint64_t)2);
    /* Need smaller than every candidate: the smallest. */
    p = plan_vram(10 * MiB, 9, fleet, defaults(), P, 0);
    REQUIRE_EQ(p.items.size(), (size_t)1);
    CHECK_EQ(p.items[0].extent, (uint64_t)3);
    /* Larger than all but one: largest first until something covers the rest. */
    p = plan_vram(1100 * MiB, 9, fleet, defaults(), P, 0);
    REQUIRE_EQ(p.items.size(), (size_t)2);
    CHECK_EQ(p.items[0].extent, (uint64_t)1);
    CHECK_EQ(p.items[1].extent, (uint64_t)2);
    p = plan_vram(1190 * MiB, 9, fleet, defaults(), P, 0);
    REQUIRE_EQ(p.items.size(), (size_t)3);
    CHECK_EQ(p.freed, 1200 * MiB);
}

TEST(kv_is_one_global_lru_across_engines_deepest_first_inside_a_conversation) {
    const uint64_t now = 10000 * S;
    EngineView a, b;
    a.id = 1; b.id = 2;
    /* Conversations by last use: b/20 (oldest), a/10, b/21, a/11. a/10 has two extents. */
    a.extents = { kv(1, 10, 100 * MiB, now - 50 * S, 0), kv(2, 10, 100 * MiB, now - 60 * S, 1), kv(3, 11, 100 * MiB, now - 5 * S) };
    b.extents = { kv(4, 20, 100 * MiB, now - 90 * S), kv(5, 21, 100 * MiB, now - 20 * S) };
    std::vector<EngineView> fleet{a, b};
    const Plan p = plan_vram(450 * MiB, 9, fleet, defaults(), P, now);
    REQUIRE_EQ(p.items.size(), (size_t)5);
    const std::vector<std::pair<int, uint64_t>> want = { {2, 4}, {1, 2}, {1, 1}, {2, 5}, {1, 3} };
    for (size_t i = 0; i < want.size(); ++i) {
        CHECK_EQ(p.items[i].engine, want[i].first);
        CHECK_EQ(p.items[i].extent, want[i].second);
        CHECK(p.items[i].rung == Rung::R1a);
    }
    /* The last one only in part: 50 MiB in 512 KiB units. */
    CHECK(p.items[4].partial);
    CHECK_EQ(p.items[4].bytes, 50 * MiB);
}

TEST(kv_rungs_go_others_then_the_demander_then_active_engines) {
    const uint64_t now = 10000 * S;
    EngineView other, dem, busy;
    other.id = 1; dem.id = 2; busy.id = 3; busy.in_flight = 2;
    other.extents = { kv(1, 1, 100 * MiB, now - 1 * S), layer(9, 5, 100 * MiB) };
    dem.extents = { kv(2, 2, 100 * MiB, now - 900 * S), slack(5, 10 * MiB, SlackKind::KvChunks), slack(6, 10 * MiB, SlackKind::Arena) };
    busy.extents = { kv(3, 3, 100 * MiB, now - 999 * S), slack(7, 20 * MiB, SlackKind::StateSlots),
                     slack(8, 500 * MiB, SlackKind::Staging), layer(10, 1, 100 * MiB), cond_pool(11, 100 * MiB) };
    std::vector<EngineView> fleet{other, dem, busy};
    const Plan p = plan_vram(400 * MiB, 2, fleet, defaults(), P, now);
    std::vector<Rung> rungs;
    for (const auto& it : p.items) rungs.push_back(it.rung);
    /* 0b: only the pool slack of the demander and of the active engine (largest first); the
     * demander's arena and the active engine's staging are not taken. */
    REQUIRE(p.items.size() >= 5);
    CHECK(p.items[0].rung == Rung::R0b); CHECK_EQ(p.items[0].extent, (uint64_t)7);
    CHECK(p.items[1].rung == Rung::R0b); CHECK_EQ(p.items[1].extent, (uint64_t)5);
    CHECK(p.items[2].rung == Rung::R1a); CHECK_EQ(p.items[2].extent, (uint64_t)1);
    CHECK(p.items[3].rung == Rung::R1b); CHECK_EQ(p.items[3].extent, (uint64_t)2);
    CHECK(p.items[4].rung == Rung::R1c); CHECK_EQ(p.items[4].extent, (uint64_t)3);
    for (const auto& it : p.items) {
        CHECK(it.extent != 6 && it.extent != 8);                      /* not their slack kinds */
        if (it.engine == 3) CHECK(it.rung == Rung::R0b || it.rung == Rung::R1c);   /* I1 */
        if (it.engine == 2) CHECK(it.rung == Rung::R0b || it.rung == Rung::R1b);
    }
    /* The other engine's layer comes after every KV rung; the active engine's layer and cond pool
     * are never taken. */
    CHECK(p.items.back().rung == Rung::R3a);
    CHECK_EQ(p.items.back().extent, (uint64_t)9);
}

TEST(cond_pools_come_after_kv_and_before_weights) {
    EngineView a;
    a.id = 1;
    a.extents = { layer(1, 3, 100 * MiB), cond_pool(2, 100 * MiB), kv(3, 1, 100 * MiB, 5) };
    const Plan p = plan_vram(300 * MiB, 9, {a}, defaults(), P, 10 * S);
    REQUIRE_EQ(p.items.size(), (size_t)3);
    CHECK(p.items[0].rung == Rung::R1a);
    CHECK(p.items[1].rung == Rung::R2);
    CHECK(p.items[2].rung == Rung::R3a);
}

TEST(inside_a_model_a_cached_delta_then_the_deepest_layers_then_the_model_group_and_dirty_last) {
    EngineView a;
    a.id = 1;
    Extent mg = layer(1, 0, 10 * MiB);
    mg.weight = WeightKind::ModelGroup;
    a.extents = { mg, layer(2, 0, 100 * MiB), layer(3, 1, 100 * MiB), layer(4, 2, 100 * MiB), delta(5, 300 * MiB, true) };
    EngineView b;
    b.id = 2;
    b.extents = { delta(6, 300 * MiB, false) };
    const Plan p = plan_vram(10 * GiB, 9, {a, b}, defaults(), P, 1000 * S, false);
    std::vector<uint64_t> order;
    for (const auto& it : p.items) order.push_back(it.extent);
    const std::vector<uint64_t> want = { 5, 4, 3, 2, 1, 6 };
    CHECK(order == want);
    CHECK(p.items.back().rung == Rung::R3b);
    CHECK(!p.ok());
    CHECK(p.stop.empty());
}

TEST(victims_are_ordered_by_score_idle_longest_first) {
    const uint64_t now = 100000 * S;
    EngineView a, b;
    a.id = 1; a.last_active_ns = now - 100 * S;
    b.id = 2; b.last_active_ns = now - 1000 * S;
    a.extents = { layer(1, 0, 100 * MiB) };
    b.extents = { layer(2, 0, 100 * MiB) };
    const Plan p = plan_vram(100 * MiB, 9, {a, b}, defaults(), P, now);
    REQUIRE_EQ(p.items.size(), (size_t)1);
    CHECK_EQ(p.items[0].engine, 2);
}

TEST(t_hold_protects_an_extent_restored_moments_ago) {
    const Calib c = defaults();
    const uint64_t now = 100000 * S;
    ScoreInput s;
    s.bytes = 251 * MiB; s.clean = true; s.source = Source::LayoutCache; s.model_last_active_ns = now - 600 * S;
    const double base = score(s, c, P, now);
    CHECK(base > 0);
    /* T_hold = max(2 s, 4 x restore_s); for 251 MiB at 4.8 GiB/s restore_s is ~0.05 s, so 2 s. */
    CHECK_NEAR(t_hold_s(c, P, Source::LayoutCache, s.bytes), 2.0, 1e-9);
    s.last_restore_ns = now - 1 * S;
    CHECK_EQ(score(s, c, P, now), 0.0);
    s.last_restore_ns = now - 3 * S;
    CHECK(score(s, c, P, now) > 0);
    /* A big extent holds longer: 4 x restore_s. */
    s.bytes = 20 * GiB;
    const double hold = t_hold_s(c, P, Source::LayoutCache, s.bytes);
    CHECK(hold > 16.0);
    s.last_restore_ns = now - (uint64_t)((hold - 0.5) * 1e9);
    CHECK_EQ(score(s, c, P, now), 0.0);
    s.last_restore_ns = now - (uint64_t)((hold + 0.5) * 1e9);
    CHECK(score(s, c, P, now) > 0);
    /* In a plan: the freshly restored engine's layers go last on their rung. */
    EngineView a, b;
    a.id = 1; a.last_active_ns = now - 5000 * S;
    b.id = 2; b.last_active_ns = now - 100 * S;
    a.extents = { layer(1, 0, 100 * MiB) };
    a.extents[0].last_restore_ns = now - S / 2;
    b.extents = { layer(2, 0, 100 * MiB) };
    const Plan p = plan_vram(150 * MiB, 9, {a, b}, c, P, now);
    REQUIRE_EQ(p.items.size(), (size_t)2);
    CHECK_EQ(p.items[0].engine, 2);
    CHECK_EQ(p.items[1].engine, 1);
}

TEST(an_engine_with_a_queued_claim_is_taken_last_on_its_rung) {
    const uint64_t now = 100000 * S;
    ScoreInput s;
    s.bytes = GiB; s.clean = true; s.source = Source::LayoutCache; s.model_last_active_ns = 0;
    CHECK(score(s, defaults(), P, now) > 0);
    s.claim_queued = true;
    CHECK_EQ(score(s, defaults(), P, now), 0.0);
    EngineView a, b;
    a.id = 1; a.last_active_ns = now - 9000 * S; a.claim_queued = true;
    b.id = 2; b.last_active_ns = now - 10 * S;
    a.extents = { layer(1, 0, 100 * MiB) };
    b.extents = { layer(2, 0, 100 * MiB) };
    const Plan p = plan_vram(150 * MiB, 9, {a, b}, defaults(), P, now);
    REQUIRE_EQ(p.items.size(), (size_t)2);
    CHECK_EQ(p.items[0].engine, 2);
    /* Exempt is "last", not "never": the claim's own KV is still not before the weights rung. */
    CHECK_EQ(p.items[1].engine, 1);
}

TEST(rung_four_stops_the_least_recently_used_idle_engine_when_short) {
    const uint64_t now = 100000 * S;
    EngineView a, b, busy;
    a.id = 1; a.last_active_ns = now - 50 * S; a.committed = 4 * GiB;
    b.id = 2; b.last_active_ns = now - 500 * S; b.committed = 6 * GiB;
    busy.id = 3; busy.in_flight = 1; busy.last_active_ns = 0; busy.committed = 10 * GiB;
    b.extents = { slack(1, GiB) };
    Plan p = plan_vram(5 * GiB, 9, {a, b, busy}, defaults(), P, now);
    CHECK(p.ok());
    REQUIRE_EQ(p.stop.size(), (size_t)1);
    CHECK_EQ(p.stop[0], 2);                     /* LRU; its 1 GiB already planned is not counted twice */
    CHECK_EQ(p.freed, 6 * GiB);
    p = plan_vram(12 * GiB, 9, {a, b, busy}, defaults(), P, now);
    CHECK(!p.ok());
    CHECK_EQ(p.shortfall, 2 * GiB);
    CHECK(p.stop == std::vector<int>({2, 1}));   /* never the active engine */
    p = plan_vram(5 * GiB, 9, {a, b, busy}, defaults(), P, now, false);
    CHECK(p.stop.empty());
    CHECK_EQ(p.shortfall, 4 * GiB);
}

TEST(pinned_and_non_resident_extents_are_never_planned) {
    EngineView a;
    a.id = 1;
    Extent pinned = kv(1, 1, GiB, 1);
    pinned.pins = 1;
    Extent parked = layer(2, 0, GiB);
    parked.state = State::ParkedHost;
    Extent work = slack(3, GiB);
    work.cls = Class::Working;
    a.extents = { pinned, parked, work };
    const Plan p = plan_vram(GiB, 9, {a}, defaults(), P, 10, false);
    CHECK(p.items.empty());
    CHECK_EQ(parkable_vram(9, {a}), 0);
    CHECK(plan_vram(0, 9, {a}, defaults(), P, 10).items.empty());
}

TEST(random_fleets_keep_the_ladder_order_and_i5) {
    std::mt19937_64 rng(12345);
    auto pick = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    const uint64_t now = 1000000 * S;
    int checked_plans = 0, weight_plans = 0;
    for (int round = 0; round < 400; ++round) {
        const int n = (int)pick(1, 4);
        std::vector<EngineView> fleet;
        uint64_t id = 1;
        for (int g = 0; g < n; ++g) {
            EngineView e;
            e.id = g + 1;
            e.in_flight = pick(0, 3) == 0 ? (int)pick(1, 4) : 0;
            e.claim_queued = pick(0, 5) == 0;
            e.last_active_ns = now - (uint64_t)pick(0, 5000) * S;
            const int nk = (int)pick(0, 6);
            for (int k = 0; k < nk; ++k)
                e.extents.push_back(kv(id++, (uint64_t)pick(1, 3), pick(1, 200) * MiB, now - (uint64_t)pick(0, 9000) * S,
                                       (uint32_t)pick(0, 3), pick(0, 1) ? 512 * KiB : 0));
            const int ns = (int)pick(0, 3);
            for (int k = 0; k < ns; ++k) e.extents.push_back(slack(id++, pick(1, 500) * MiB, (SlackKind)pick(1, 5)));
            const int nl = (int)pick(0, 12);
            for (int k = 0; k < nl; ++k) {
                Extent l = layer(id++, (uint64_t)k, pick(50, 300) * MiB, pick(0, 4) != 0);
                if (pick(0, 6) == 0) l.pins = 1;
                if (pick(0, 8) == 0) l.last_restore_ns = now - (uint64_t)pick(0, 4) * S;
                e.extents.push_back(l);
            }
            if (pick(0, 3) == 0) e.extents.push_back(cond_pool(id++, pick(100, 2000) * MiB));
            if (pick(0, 4) == 0) e.extents.push_back(delta(id++, pick(500, 6000) * MiB, pick(0, 1)));
            e.committed = pick(1, 20) * GiB;
            fleet.push_back(e);
        }
        const int demander = (int)pick(1, n + 1);       /* n + 1: a demander not yet in the fleet */
        const int64_t need = pick(1, 30000) * MiB;
        const Plan p = plan_vram(need, demander, fleet, defaults(), P, now);
        ++checked_plans;
        std::map<std::pair<int, uint64_t>, int64_t> took;
        std::map<int, const EngineView*> by_id;
        for (const auto& e : fleet) by_id[e.id] = &e;
        Rung last = Rung::R0a;
        bool saw_weights = false;
        for (const auto& it : p.items) {
            CHECK((int)it.rung >= (int)last);                         /* rungs in order */
            last = it.rung;
            took[std::make_pair(it.engine, it.extent)] += it.bytes;
            const EngineView* g = by_id[it.engine];
            REQUIRE(g);
            if (g->in_flight > 0 && g->id != demander) CHECK(it.rung == Rung::R0b || it.rung == Rung::R1c);   /* I1 */
            if (g->id == demander) CHECK(it.rung == Rung::R0b || it.rung == Rung::R1b);
            if (it.cls == Class::Weights) saw_weights = true;
        }
        int64_t sum = 0;
        for (const auto& [k, b] : took) {
            const EngineView* g = by_id[k.first];
            const Extent* e = nullptr;
            for (const auto& x : g->extents) if (x.id == k.second) e = &x;
            REQUIRE(e);
            CHECK(b <= e->vram_bytes);                                /* never more than there is */
            CHECK(parkable(*e));
            sum += b;
        }
        CHECK_EQ(sum, total(p));
        /* I5: weights are planned only when every parkable idle KV extent of every engine is taken. */
        if (saw_weights) {
            ++weight_plans;
            for (const auto& g : fleet)
                for (const auto& e : g.extents)
                    if (e.cls == Class::KvIdle && parkable(e)) CHECK_EQ((took[std::make_pair(g.id, e.id)]), e.vram_bytes);
        }
        /* Accounting: freed covers need exactly when ok. */
        CHECK(p.ok() ? p.freed >= need : p.freed + p.shortfall == need);
        if (p.stop.empty()) CHECK_EQ(p.freed, sum);
    }
    CHECK(checked_plans == 400);
    CHECK(weight_plans > 20);
}

/* ------------------------------------------------------------------ the host ladder (§3.4) */

TEST(host_ladder_order_and_drop_only_when_the_disk_is_critical) {
    std::vector<HostCand> c = {
        {1, 1, HostKind::ParkedKv, 1 * GiB, 300, 0, 0},
        {1, 2, HostKind::CleanCopy, 2 * GiB, 0, 0, 0},
        {1, 3, HostKind::Snapshot, 160 * MiB, 50, 0, 2},
        {2, 4, HostKind::EmptySegment, 64 * MiB, 0, 0, 0},
        {2, 5, HostKind::ResidentKvCopy, 512 * MiB, 900, 0, 0},
        {2, 6, HostKind::ResidentKvCopy, 512 * MiB, 100, 0, 0},
        {2, 7, HostKind::ParkedKv, 1 * GiB, 200, 1, 0},
        {1, 8, HostKind::Snapshot, 160 * MiB, 10, 0, 1},
        {1, 9, HostKind::CleanCopy, 3 * GiB, 0, 0, 0},
    };
    std::vector<HostEngine> engines = { {1, 0, 10, 20 * GiB}, {2, 1, 5, 20 * GiB} };
    /* Ample disk: everything freed or spilled in ladder order, no drop, then a stop of the idle engine. */
    DiskInput disk{100 * GiB, 4 * GiB};
    HostPlan p = plan_host(100 * GiB, c, engines, disk);
    std::vector<uint64_t> order;
    for (const auto& it : p.items) if (it.action != HostAction::Stop) order.push_back(it.extent);
    const std::vector<uint64_t> want = { 9, 2, 4, 6, 5, 7, 1, 8, 3 };
    CHECK(order == want);
    int last = 0;
    for (const auto& it : p.items) {
        CHECK(it.rung >= last);
        last = it.rung;
        CHECK(it.action != HostAction::Drop);
        if (it.extent == 7 || it.extent == 1 || it.extent == 8 || it.extent == 3) CHECK(it.action == HostAction::Spill);
    }
    CHECK(!p.disk_critical);
    REQUIRE(p.items.back().action == HostAction::Stop);
    CHECK_EQ(p.items.back().engine, 1);         /* never engine 2, which is active */
    CHECK_EQ(p.disk_used, 2 * GiB + 320 * MiB);
    /* A small need stops early. */
    p = plan_host(3 * GiB, c, engines, disk);
    REQUIRE_EQ(p.items.size(), (size_t)1);
    CHECK_EQ(p.items[0].extent, (uint64_t)9);
    /* Disk with room for one KV spill: the second does not fit, the disk goes CRITICAL, and the
     * oldest remaining parked KV and snapshots drop instead. */
    disk = DiskInput{5 * GiB + 100 * MiB, 4 * GiB};
    p = plan_host(100 * GiB, c, engines, disk);
    CHECK(p.disk_critical);
    std::vector<std::pair<uint64_t, HostAction>> tail;
    for (const auto& it : p.items) if (it.rung >= 3 && it.rung <= 5) tail.push_back({it.extent, it.action});
    const std::vector<std::pair<uint64_t, HostAction>> want2 = {
        {7, HostAction::Spill}, {8, HostAction::Drop}, {3, HostAction::Drop}, {1, HostAction::Drop} };
    CHECK(tail == want2);
    /* Disk already at its reserve: no spill at all, drops only once H0-H2 are used up. */
    disk = DiskInput{3 * GiB, 4 * GiB};
    p = plan_host(7 * GiB, c, engines, disk);
    for (const auto& it : p.items) CHECK(it.action != HostAction::Spill);
    CHECK(p.ok());
    CHECK(p.items.back().action == HostAction::Drop);
}

/* ------------------------------------------------------------------ calibration */

TEST(calib_defaults_are_the_blueprint_assumptions_and_a_file_overrides_them_key_by_key) {
    const Calib d = defaults();
    CHECK_NEAR((double)d.file_to_vram_bps / GiB, 4.8, 1e-3);
    CHECK_EQ(d.h2d_bps, 10 * GiB);
    CHECK_NEAR(restore_s(d, Source::None, GiB), 0.0, 1e-12);
    CHECK_EQ(park_s(d, true, 10 * GiB), 0.0);
    CHECK_NEAR(park_s(d, false, 10 * GiB), 1.0, 1e-9);
    CHECK_EQ(bandwidth(d, Source::LayoutCache), d.file_to_vram_bps);
    const std::string path = radtest::tmp_path("calib.json");
    std::ofstream(path) << R"({"h2d_bps": 42819213328, "file_to_vram_bps": null, "commit_us_per_gib": 120.6,
                              "restore_fixed_us": {"LayoutCache": 3000}, "unknown": 1, "measured_at": "today"})";
    Calib c;
    std::string err;
    REQUIRE(load(path, &c, &err));
    CHECK_EQ(c.h2d_bps, (int64_t)42819213328);
    CHECK_EQ(c.file_to_vram_bps, d.file_to_vram_bps);         /* null keeps the default */
    CHECK_NEAR(c.commit_us_per_gib, 120.6, 1e-9);
    CHECK_EQ(c.restore_fixed_us[(int)Source::LayoutCache], (int64_t)3000);
    CHECK_EQ(c.restore_fixed_us[(int)Source::HostStore], d.restore_fixed_us[(int)Source::HostStore]);
    CHECK_EQ(c.measured_at, std::string("today"));
    /* Round trip. */
    c.disk_write_bps = 2 * GiB;
    const std::string out = radtest::tmp_path("calib-out.json");
    REQUIRE(save(out, c, &err));
    Calib r;
    REQUIRE(load(out, &r, &err));
    CHECK_EQ(r.h2d_bps, c.h2d_bps);
    CHECK_EQ(r.disk_write_bps, 2 * GiB);
    CHECK_EQ(r.restore_fixed_us[(int)Source::LayoutCache], (int64_t)3000);
    /* Missing and malformed files fall back to defaults with an error. */
    CHECK(!load(radtest::tmp_path("absent.json"), &r, &err));
    CHECK_EQ(r.h2d_bps, d.h2d_bps);
    std::ofstream(path) << "[1,2]";
    CHECK(!load(path, &r, &err));
    CHECK(err.find("not a JSON object") != std::string::npos);
}

/* ------------------------------------------------------------------ the table and the clock */

TEST(table_ids_gens_pins_and_stale_changes) {
    Table t;
    const uint64_t a = t.add(kv(0, 7, 100 * MiB, 50));
    const uint64_t b = t.add(layer(0, 3, 200 * MiB));
    CHECK_EQ(a, (uint64_t)1);
    CHECK_EQ(b, (uint64_t)2);
    Extent e;
    REQUIRE(t.get(a, &e));
    CHECK_EQ(e.gen, 0u);
    uint32_t g = 0;
    CHECK(t.set_state(a, State::Parking, 0, &g));
    CHECK_EQ(g, 1u);
    CHECK(!t.set_state(a, State::ParkedHost, 0));            /* stale gen: refused, unchanged */
    REQUIRE(t.get(a, &e));
    CHECK(e.state == State::Parking);
    CHECK(t.update(a, [](Extent& x) { x.state = State::Resident; x.vram_bytes = 64 * MiB; x.id = 99; }));
    REQUIRE(t.get(a, &e));
    CHECK_EQ(e.gen, 2u);
    CHECK_EQ(e.id, a);
    CHECK(t.update(a, [](Extent& x) { x.restore_us = 5; }));
    REQUIRE(t.get(a, &e));
    CHECK_EQ(e.gen, 2u);                                      /* no state change, no bump */
    CHECK(t.touch(a, 40));
    REQUIRE(t.get(a, &e));
    CHECK_EQ(e.last_use_ns, (uint64_t)50);                    /* never backwards */
    CHECK(t.touch(a, 70));
    CHECK(t.pin(b));
    CHECK_EQ(t.parkable_extents().size(), (size_t)1);
    const ClassTotals tot = t.totals();
    CHECK_EQ(tot.vram[(int)Class::KvIdle], 64 * MiB);
    CHECK_EQ(tot.vram[(int)Class::Weights], 200 * MiB);
    CHECK_EQ(tot.parkable_vram[(int)Class::Weights], 0);
    CHECK_EQ(t.vram_bytes(), 264 * MiB);
    CHECK(t.unpin(b));
    CHECK(!t.unpin(b));
    CHECK_EQ(t.parkable_extents().size(), (size_t)2);
    CHECK(t.remove(a));
    CHECK(!t.remove(a));
    CHECK(!t.set_state(a, State::Resident, 2));
    CHECK_EQ(t.add(slack(0, MiB)), (uint64_t)3);              /* ids are never reused */
    CHECK_EQ(t.size(), (size_t)2);
}

TEST(clock_is_boottime_and_converts_monotonic_stamps) {
    const uint64_t a = now_ns();
    const uint64_t b = now_ns();
    CHECK(b >= a);
    const int64_t off = boot_minus_mono_ns();
    CHECK(off > -1000000);                     /* boottime >= monotonic, less sampling jitter */
    const uint64_t m = mono_ns();
    const uint64_t conv = from_mono(m, off);
    const uint64_t n = now_ns();
    CHECK(conv <= n + 1000000);
    CHECK(n - conv < 50000000ull);
    CHECK_EQ(std::string(name(Level::Critical)), std::string("critical"));
    CHECK_EQ(std::string(name(Rung::R3a)), std::string("3a"));
    CHECK_EQ(std::string(name(Source::LayoutCache)), std::string("LayoutCache"));
}

TEST(every_tunable_comes_from_the_options_not_the_code) {
    rad::Config cfg;
    cfg.mem_watermark_fraction = 0.10;
    cfg.mem_vram_watermark_floor_mib = 64;
    cfg.mem_slack_fraction = 0.25;
    cfg.mem_slack_cap_mib = 64;
    cfg.mem_hold_min_ms = 10000;
    cfg.mem_hold_restore_multiple = 1;
    cfg.mem_score_epsilon_ms = 1000;
    cfg.mem_vram_reserve_mib = 1024;
    const PolicyParams q = policy_params(cfg);
    CHECK_EQ(q.vram_watermark_floor, 64 * MiB);
    CHECK_EQ(q.vram_reserve, GiB);
    CHECK_EQ(q.disk_reserve, 4 * GiB);                               /* untouched: the built-in default */
    TierInput t;
    t.capacity = 32 * GiB; t.free = 8 * GiB; t.watermark_floor = q.vram_watermark_floor;
    CHECK_EQ(pressure(t, 0, 0, false, q).watermark, (int64_t)(0.10 * 32 * GiB));
    CHECK_EQ(claim_slack(GiB, q), 64 * MiB);
    CHECK_EQ(claim_slack(128 * MiB, q), 32 * MiB);
    const uint64_t now = 100000 * S;
    ScoreInput s;
    s.bytes = 251 * MiB; s.clean = true; s.source = Source::LayoutCache; s.model_last_active_ns = now - 600 * S;
    s.last_restore_ns = now - 3 * S;
    CHECK(score(s, defaults(), P, now) > 0);                         /* default hold 2 s: past it */
    CHECK_EQ(score(s, defaults(), q, now), 0.0);                     /* 10 s hold: still held */
    s.last_restore_ns = 0;
    /* The epsilon is the score's floor: 600 s idle over about 1 s. */
    CHECK(score(s, defaults(), q, now) < 600.0);
    CHECK(score(s, defaults(), P, now) > 5000.0);
}

RAD_TEST_MAIN()
