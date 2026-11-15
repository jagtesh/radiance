/* manager_policy_vectors_test.cpp -- the shared vectors that hold radiance manager's port of the VRAM
 * ladder (manager/src/policy.rs) to core/mempress/policy.cpp (docs/MANAGER.md §12, phase 3b).
 *
 * tests/data/policy/vram_vectors.json holds random fleets with the plan this policy makes for
 * each. This test checks the file still matches the C++ (a policy change must regenerate it, and
 * the Rust test then holds the port to the new rules). To write it again:
 *   RAD_WRITE_POLICY_VECTORS=tests/data/policy/vram_vectors.json build/tests/manager_policy_vectors_test
 */
#include "mempress/policy.h"
#include "rad_test.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <random>
#include <sstream>

using namespace rad;
using namespace rad::mp;
using json = nlohmann::ordered_json;

namespace {

const std::string kPath = std::string(RAD_SOURCE_DIR) + "/tests/data/policy/vram_vectors.json";

json ext_json(const Extent& e) {
    return json{ { "id", e.id }, { "cls", (int)e.cls }, { "state", (int)e.state }, { "vram_bytes", e.vram_bytes },
                 { "last_use_ns", e.last_use_ns }, { "pins", e.pins }, { "clean", e.clean },
                 { "source", (int)e.source }, { "owner_sub", e.owner_sub }, { "slack", (int)e.slack },
                 { "weight", (int)e.weight }, { "depth", e.depth }, { "unit", e.unit },
                 { "last_restore_ns", e.last_restore_ns } };
}

Extent ext_of(const json& j) {
    Extent e;
    e.id = j["id"];
    e.cls = (Class)(int)j["cls"];
    e.state = (State)(int)j["state"];
    e.vram_bytes = j["vram_bytes"];
    e.last_use_ns = j["last_use_ns"];
    e.pins = j["pins"];
    e.clean = j["clean"];
    e.source = (Source)(int)j["source"];
    e.owner_sub = j["owner_sub"];
    e.slack = (SlackKind)(int)j["slack"];
    e.weight = (WeightKind)(int)j["weight"];
    e.depth = j["depth"];
    e.unit = j["unit"];
    e.last_restore_ns = j["last_restore_ns"];
    return e;
}

json plan_json(const Plan& p) {
    json items = json::array();
    for (const PlanItem& it : p.items)
        items.push_back({ { "engine", it.engine }, { "extent", it.extent }, { "cls", (int)it.cls },
                          { "rung", (int)it.rung }, { "bytes", it.bytes }, { "partial", it.partial } });
    return json{ { "items", items }, { "stop", p.stop }, { "need", p.need }, { "freed", p.freed },
                 { "shortfall", p.shortfall } };
}

json calib_json(const Calib& c) {
    json fixed = json::array();
    for (int i = 0; i < kSources; ++i) fixed.push_back(c.restore_fixed_us[i]);
    return json{ { "h2d_bps", c.h2d_bps }, { "d2h_bps", c.d2h_bps }, { "file_to_vram_bps", c.file_to_vram_bps },
                 { "container_to_vram_bps", c.container_to_vram_bps }, { "commit_us_per_gib", c.commit_us_per_gib },
                 { "map_call_us", c.map_call_us }, { "restore_fixed_us", fixed } };
}

/* A random fleet in the shapes the engines report: slack chunks and slots, conversations of idle
 * KV (divisible), conditioning pools, layer groups as a tail with a model group, LoRA deltas;
 * some pinned or not resident; engines active or idle, some with a queued claim. */
std::vector<EngineView> fleet(std::mt19937_64& rng, uint64_t now) {
    auto r = [&](uint64_t n) { return n ? rng() % n : 0; };
    std::vector<EngineView> es;
    const int n = 1 + (int)r(4);
    uint64_t id = 1;
    for (int k = 0; k < n; ++k) {
        EngineView g;
        g.id = k + 1;
        g.model = "m" + std::to_string(k + 1);
        g.in_flight = r(4) == 0 ? (int)(1 + r(3)) : 0;
        g.claim_queued = r(6) == 0;
        g.last_active_ns = now - r(600) * 1000000000ull;
        const int64_t MiB = 1 << 20;
        for (int s = 0; s < (int)r(4); ++s) {
            Extent e;
            e.id = id++;
            e.cls = Class::Slack;
            e.state = State::Resident;
            e.vram_bytes = (int64_t)(1 + r(512)) * MiB;
            e.slack = (SlackKind)(1 + r(5));
            e.last_use_ns = now - r(100) * 1000000000ull;
            g.extents.push_back(e);
        }
        for (int c = 0; c < (int)r(5); ++c) {
            const uint64_t root = 1000 + r(50);
            const uint64_t used = now - r(900) * 1000000000ull;
            for (int d = 0; d < (int)(1 + r(4)); ++d) {
                Extent e;
                e.id = id++;
                e.cls = Class::KvIdle;
                e.state = r(10) == 0 ? State::ParkedHost : State::Resident;
                e.vram_bytes = (int64_t)(32 + r(2048)) * MiB;
                e.unit = r(2) ? 32 * MiB : 0;
                e.owner_sub = root;
                e.depth = (uint32_t)d;
                e.last_use_ns = used - (uint64_t)d;
                e.pins = r(12) == 0 ? 1 : 0;
                e.source = Source::HostStore;
                g.extents.push_back(e);
            }
        }
        if (r(3) == 0) {
            Extent e;
            e.id = id++;
            e.cls = Class::Cond;
            e.state = State::Resident;
            e.vram_bytes = (int64_t)(256 + r(4096)) * MiB;
            e.last_use_ns = now - r(300) * 1000000000ull;
            g.extents.push_back(e);
        }
        const int layers = (int)r(30);
        for (int l = 0; l < layers; ++l) {
            Extent e;
            e.id = id++;
            e.cls = Class::Weights;
            e.state = State::Resident;
            e.weight = WeightKind::Layer;
            e.owner_sub = (uint64_t)l;
            e.vram_bytes = (int64_t)(64 + r(256)) * MiB;
            e.clean = r(8) != 0;
            e.source = r(2) ? Source::LayoutCache : Source::Container;
            e.last_restore_ns = r(5) == 0 ? now - r(20) * 1000000000ull : 0;
            g.extents.push_back(e);
        }
        if (layers > 0) {
            Extent e;
            e.id = id++;
            e.cls = Class::Weights;
            e.state = State::Resident;
            e.weight = WeightKind::ModelGroup;
            e.vram_bytes = (int64_t)(128 + r(1024)) * MiB;
            e.clean = true;
            e.source = Source::Container;
            g.extents.push_back(e);
        }
        if (r(4) == 0) {
            Extent e;
            e.id = id++;
            e.cls = Class::Weights;
            e.state = State::Resident;
            e.weight = WeightKind::LoraDelta;
            e.vram_bytes = (int64_t)(64 + r(512)) * MiB;
            e.clean = r(2);
            e.source = Source::Rebuild;
            g.extents.push_back(e);
        }
        int64_t total = 0;
        for (const Extent& e : g.extents) total += e.vram_bytes;
        g.committed = total + (int64_t)r(4096) * MiB;
        es.push_back(std::move(g));
    }
    return es;
}

}  /* namespace */

TEST(shared_policy_vectors_match_the_engines_ladder) {
    const char* write = std::getenv("RAD_WRITE_POLICY_VECTORS");
    PolicyParams prm{};
    prm.hold_min_s = 2.0;
    prm.hold_multiple = 4.0;
    prm.score_epsilon_s = 0.05;
    if (write && *write) {
        std::mt19937_64 rng(20261115);
        Calib cal = defaults();
        json out = json::array();
        for (int k = 0; k < 300; ++k) {
            const uint64_t now = 1000000000000000ull + (uint64_t)k * 7919;
            std::vector<EngineView> es = fleet(rng, now);
            const int demander = 1 + (int)(rng() % (es.size() + 1));   /* sometimes a starting engine (not listed) */
            const int64_t need = (int64_t)(rng() % (24ull << 30));
            const bool allow_stop = rng() % 4 != 0;
            if (k % 3 == 1) cal.h2d_bps = (int64_t)(25ll << 30);   /* other calibrations too */
            const Plan p = plan_vram(need, demander, es, cal, prm, now, allow_stop);
            json engines = json::array();
            for (const EngineView& g : es) {
                json xs = json::array();
                for (const Extent& e : g.extents) xs.push_back(ext_json(e));
                engines.push_back({ { "id", g.id }, { "model", g.model }, { "in_flight", g.in_flight },
                                    { "claim_queued", g.claim_queued }, { "last_active_ns", g.last_active_ns },
                                    { "committed", g.committed }, { "extents", xs } });
            }
            out.push_back({ { "need", need }, { "demander", demander }, { "now", now }, { "allow_stop", allow_stop },
                            { "calib", calib_json(cal) },
                            { "params", { { "hold_min_s", prm.hold_min_s }, { "hold_multiple", prm.hold_multiple },
                                          { "score_epsilon_s", prm.score_epsilon_s } } },
                            { "engines", engines }, { "plan", plan_json(p) } });
            cal = defaults();
        }
        std::ofstream f(write);
        f << out.dump() << "\n";
        REQUIRE(f.good());
    }
    std::ifstream f(kPath);
    REQUIRE(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    const json vs = json::parse(ss.str());
    REQUIRE(vs.size() >= 200);
    int k = 0;
    for (const json& v : vs) {
        std::vector<EngineView> es;
        for (const json& gj : v["engines"]) {
            EngineView g;
            g.id = gj["id"];
            g.model = gj["model"];
            g.in_flight = gj["in_flight"];
            g.claim_queued = gj["claim_queued"];
            g.last_active_ns = gj["last_active_ns"];
            g.committed = gj["committed"];
            for (const json& ej : gj["extents"]) g.extents.push_back(ext_of(ej));
            es.push_back(std::move(g));
        }
        Calib cal = defaults();
        cal.h2d_bps = v["calib"]["h2d_bps"];
        const Plan p = plan_vram(v["need"], v["demander"], es, cal, prm, v["now"], v["allow_stop"]);
        const bool same = plan_json(p) == v["plan"];
        if (!same) std::fprintf(stderr, "    vector %d: the C++ plan changed: regenerate the vectors\n", k);
        CHECK(same);
        ++k;
    }
}

RAD_TEST_MAIN()
