/* mempress_fsm_test.cpp -- state-machine property test (docs/MEMORY_PRESSURE.md §12.2, audit C36).
 *
 * Random event sequences against the real state and executor code, with the invariants of §1
 * checked after every event. Nothing here is a model of the code under test:
 *
 *   mp::Agent       the engine's memory agent: order handling (park, exit, stale epochs, the
 *                   generator's 409 active, deadlines), the model state machine, the job queue the
 *                   orders run on, the extent table it syncs, its report.
 *   mp::XWeights    the weights executor over a real elastic weights pool (VMem on the card, the
 *                   host backend's pool here), a real layout cache and a real container file:
 *                   parks decommit, restores commit, read every byte back and check it.
 *   mp::Table       through the agent's accounting.
 *
 * What the engine adds around them is a few lines of glue (Engine::mem_weights_park and
 * mem_weights_tick in core/engine_mem.cpp): refuse a park while a request is in flight, drain the
 * stream (the barrier), set the agent's weights state around the executor's call. The harness does
 * exactly that and no more, on a loop thread of its own, as the engine's loop does.
 *
 * Events: a park order for a random tail (sometimes over a stale epoch, sometimes with a deadline
 * the loop cannot meet), a request arriving and finishing (it restores what it needs and reads the
 * weights), a restore with its source gone (an injected error), an accounting pass, an exit order.
 *
 * Checked after every event:
 *   I1  operation wins: nothing parks while a request is in flight (a generator refuses the whole
 *       order 409 active; a text engine's quiesce refuses the park).
 *   I2  no unbacked read: the weights are read only while every group is resident and committed,
 *       and the agent says it is runnable exactly then.
 *   I3  nothing lost silently: bytes are conserved (resident + parked = all; parked = what the
 *       parks took less what the restores gave back), a failed restore loses nothing, and every
 *       read gives the bytes of a run that never parked.
 *   I4  address stability: the pool's base and every group's offset never move.
 *   I6  barrier before decommit: pages leave the pool only inside a park, after that park's
 *       barrier, with no read since.
 *   I7  a victim never waits: an order whose deadline the loop cannot meet is answered at the
 *       deadline, with nothing parked.
 *   I8  one writer: every executor call and every accounting pass runs on the loop thread, and an
 *       extent's generation only grows.
 *   No deadlock: every event returns within its bound, and at the end one request finds the
 *   weights whole.
 * I5 (KV before layers) is a property of the ladder, which is radiance manager's: its property
 * test is manager/src/policy.rs `random_fleets_keep_the_ladder_order_and_i5`. */
#include "format/layout_cache.h"
#include "mem/pools.h"
#include "mempress/agent.h"
#include "mempress/x_weights.h"
#include "place/planner.h"
#include "rad_core.h"
#include "rad_internal.h"
#include "rad_test.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

using namespace rad;
using Json = nlohmann::ordered_json;

namespace {

constexpr int64_t KiB = 1024, MiB = 1024 * 1024;

int64_t granule() { return VMem::granularity() > 0 ? VMem::granularity() : 2 * MiB; }

uint64_t fnv(const uint8_t* p, int64_t n, uint64_t h) {
    for (int64_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

/* A weights pool laid out in park groups with real sources, as tests/mempress_weights_test.cpp
 * builds it: the model group and `layers` layer groups, even units in a layout cache and odd ones
 * in a container file. */
struct Weights {
    Config cfg;
    Pools pools;
    RadStream st = nullptr;
    place::StaticLayout layout;
    std::vector<place::StaticUnit> units;
    std::vector<std::vector<uint8_t>> data;
    int64_t region_off = 0;
    std::string dir, container;
    std::vector<LayoutCacheEntry> entries;
    std::shared_ptr<LayoutCache> lc;
    mp::XWeights xw;
    uint64_t reference = 0;

    Weights(int layers, const std::string& where, uint64_t seed) {
        VMem::set_commit_settle_ns(0);
        std::mt19937_64 rng(seed);
        units.push_back({-1, 75 * KiB + 128});
        units.push_back({-1, 260 * KiB + 4 * KiB});
        for (int l = 0; l < layers; ++l) {
            units.push_back({l, 330 * KiB + 64 * (l + 1)});
            units.push_back({l, 180 * KiB});
        }
        layout = place::static_layout(units, granule());
        cfg.vram_weights_mib = (layout.total + granule()) / MiB + 2;
        cfg.vram_kv_mib = 2;
        cfg.host_pool_mib = 0;
        REQUIRE(pools.configure(cfg, 0, nullptr, nullptr, true) == RAD_OK);
        int64_t off = 0;
        REQUIRE(pools.weights().reserve("static weights", layout.total, granule(), &off) != nullptr);
        region_off = off;
        REQUIRE(pools.weights().commit(0, pools.weights().used()) == RAD_OK);
        REQUIRE(rad_stream_create(&st, 0) == RAD_OK);
        dir = where;
        std::filesystem::create_directories(dir);
        container = dir + "/container.bin";
        data.resize(units.size());
        for (size_t i = 0; i < units.size(); ++i) {
            data[i].resize((size_t)units[i].bytes);
            for (auto& b : data[i]) b = (uint8_t)rng();
        }
        std::vector<int64_t> coff(units.size(), -1);
        {
            const int fd = ::open(container.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
            REQUIRE(fd >= 0);
            int64_t at = 4096;
            for (size_t i = 1; i < units.size(); i += 2) {
                coff[i] = at;
                REQUIRE(::pwrite(fd, data[i].data(), data[i].size(), (off_t)coff[i]) == (ssize_t)data[i].size());
                at = align_up(coff[i] + units[i].bytes, 4096);
            }
            ::close(fd);
        }
        std::vector<size_t> lc_units;
        for (size_t i = 0; i < units.size(); i += 2) {
            LayoutCacheEntry e;
            e.name = "w" + std::to_string(i);
            e.form = "test";
            e.bytes = units[i].bytes;
            entries.push_back(e);
            lc_units.push_back(i);
        }
        {
            LayoutCache fill;
            std::string why;
            REQUIRE(fill.begin(dir, "fsmtest", entries, 0, &why));
            for (size_t k = 0; k < lc_units.size(); ++k) fill.put(k, data[lc_units[k]].data());
            REQUIRE(fill.commit(&why));
        }
        lc = std::make_shared<LayoutCache>();
        {
            std::string why;
            REQUIRE(lc->open(dir, "fsmtest", entries, &why));
        }
        for (size_t i = 0; i < units.size(); ++i) {
            REQUIRE(rad_memcpy_async(dst(i), data[i].data(), units[i].bytes, st) == RAD_OK);
            REQUIRE(rad_stream_sync(st) == RAD_OK);
        }
        std::vector<mp::XWeights::Group> groups;
        for (const place::ParkGroup& g : layout.groups) {
            mp::XWeights::Group xg;
            xg.layer = g.layer;
            xg.off = region_off + g.off;
            xg.bytes = g.bytes;
            groups.push_back(xg);
        }
        mp::XWeights::Config xc;
        xc.threads = 2;
        xc.window = 64 * KiB;
        xc.verify = true;
        xc.check_ms = 0;
        xc.sample_stride = 32 * KiB;
        xw.configure(xc, &pools.weights(), std::move(groups));
        xw.set_container(container);
        xw.set_layout_cache(lc);
        size_t k = 0;
        for (size_t i = 0; i < units.size(); ++i) {
            const int64_t d = region_off + layout.off[i];
            if (i % 2 == 0) xw.note(d, units[i].bytes, mp::Source::LayoutCache, (int32_t)k++, 0);
            else xw.note(d, units[i].bytes, mp::Source::Container, -1, coff[i]);
        }
        xw.finish_load();
        reference = region_sum();
    }
    ~Weights() {
        if (st) rad_stream_destroy(st);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    uint8_t* dst(size_t i) { return (uint8_t*)pools.weights().base() + region_off + layout.off[i]; }
    uint64_t region_sum() {
        uint64_t h = 1469598103934665603ull;
        std::vector<uint8_t> buf;
        for (size_t i = 0; i < units.size(); ++i) {
            buf.assign((size_t)units[i].bytes, 0);
            if (rad_memcpy_async(buf.data(), dst(i), units[i].bytes, st) != RAD_OK || rad_stream_sync(st) != RAD_OK) return 0;
            h = fnv(buf.data(), units[i].bytes, h);
        }
        return h;
    }
    /* What a decommit loses, made visible where the pool is a whole allocation. */
    void scribble_parked() {
        if (pools.weights().elastic()) return;
        for (const auto& g : xw.groups())
            if (g.parked) {
                (void)rad_memset_async((uint8_t*)pools.weights().base() + g.off, 0xa5, g.bytes, st);
                (void)rad_stream_sync(st);
            }
    }
    int64_t total_bytes() const {
        int64_t n = 0;
        for (const auto& g : xw.groups()) n += g.bytes;
        return n;
    }
};

/* The engine around the agent and the executor: its loop thread, its requests and the glue of
 * core/engine_mem.cpp. Everything it counts is for the invariants. */
struct World {
    Weights w;
    std::string kind;
    std::unique_ptr<mp::Agent> agent;
    std::thread loop;
    std::thread::id loop_id;
    std::atomic<bool> stop{false};
    std::atomic<int64_t> in_flight{0};
    std::atomic<int> slow_ms{0};            /* the loop is busy this long before its next job */

    /* What the invariants read; written on the loop thread only. */
    int64_t seq = 0;                        /* a clock of loop-thread events */
    int64_t last_barrier = -1, last_read = -1;
    bool    in_park = false;
    int     violations = 0;
    std::string first_violation;
    int64_t parks = 0, restores = 0, failed_restores = 0, reads = 0, park_calls_while_busy = 0;
    int64_t parked_by_parks = 0, restored_by_restores = 0;
    int64_t committed_before = 0;
    void*   base0 = nullptr;
    std::vector<int64_t> offs0;
    std::map<uint64_t, uint32_t> gens;      /* the table's generations, as last seen */

    void fail(const std::string& what) {
        ++violations;
        if (first_violation.empty()) first_violation = what;
    }
    void on_loop(const char* what) {
        if (std::this_thread::get_id() != loop_id) fail(std::string("I8: ") + what + " ran off the loop thread");
    }

    World(int layers, const std::string& dir, uint64_t seed, const std::string& k) : w(layers, dir, seed), kind(k) {
        base0 = w.pools.weights().base();
        for (const auto& g : w.xw.groups()) offs0.push_back(g.off);
        mp::AgentConfig c;
        c.model = "fsm";
        c.kind = kind;
        c.pid = (int64_t)::getpid();
        c.account_ms = 1;
        c.activate_hold_ms = 0;     /* active is a request in flight here; the hold after a request line is the agent's own test */
        c.report_timeout_ms = 2000;
        c.order_wait_ms = 2000;
        c.executors = {"weights"};
        mp::AgentHooks h;
        h.account = [this] { return account(); };
        h.load = [this] { return mp::Load{in_flight.load(), 0}; };
        h.park = [this](const mp::ParkWork& pw) { return park(pw); };
        h.try_exit = [this] { return in_flight.load() == 0; };
        h.manager_event = [](const std::string&) {};
        agent = std::make_unique<mp::Agent>(std::move(c), std::move(h));
        loop = std::thread([this] {
            loop_id = std::this_thread::get_id();
            while (!stop.load()) {
                const int s = slow_ms.exchange(0);
                if (s > 0) std::this_thread::sleep_for(std::chrono::milliseconds(s));
                agent->jobs().run();
                agent->tick();
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        });
        while (loop_id == std::thread::id()) std::this_thread::yield();
        call([this] { agent->account_now(); });
        agent->set_ready();
    }
    ~World() {
        stop.store(true);
        loop.join();
    }
    /* Run `f` on the loop thread and wait for it. */
    void call(const std::function<void()>& f) { REQUIRE(agent->jobs().call(f, 20000)); }

    /* Engine::mem_account's part for the weights: one extent a park group. */
    mp::Snapshot account() {
        on_loop("an accounting pass");
        mp::Snapshot s;
        for (const auto& g : w.xw.groups()) {
            mp::Item it;
            it.key = "weights/" + std::to_string(g.layer);
            it.kind = "weights";
            it.e.cls = mp::Class::Weights;
            it.e.state = g.parked ? mp::State::Absent : mp::State::Resident;
            it.e.tier = g.parked ? mp::Tier::None : mp::Tier::Vram;
            it.e.bytes = g.bytes;
            it.e.vram_bytes = g.parked ? 0 : g.bytes;
            it.e.clean = true;
            it.e.source = mp::Source::LayoutCache;
            it.e.weight = g.layer < 0 ? mp::WeightKind::ModelGroup : mp::WeightKind::Layer;
            it.e.owner_sub = (uint64_t)(g.layer < 0 ? 0 : g.layer);
            s.items.push_back(it);
            s.device_bytes += it.e.vram_bytes;
        }
        s.in_flight = (int)in_flight.load();
        s.weight_groups = w.xw.n_groups();
        s.weights = w.xw.report();
        return s;
    }

    /* Engine::mem_weights_park: refuse while a request is in flight (I1), drain the stream (the
     * barrier, I6), set the state around the executor's call. */
    mp::ParkDone park(const mp::ParkWork& pw) {
        on_loop("a park");
        mp::ParkDone d;
        if (pw.weight_layers.empty()) return d;
        if (in_flight.load() > 0) {
            d.weights_refused = "active";
            return d;
        }
        (void)rad_stream_sync(w.st);
        last_barrier = ++seq;
        agent->set_weights_state(mp::Agent::Weights::Parking);
        committed_before = w.pools.weights().committed();
        in_park = true;
        const mp::XWeights::ParkResult pr = w.xw.park(pw.weight_layers, pw.why.c_str());
        in_park = false;
        /* I6: pages left the pool inside this park, after its barrier, with no read since. */
        if (w.pools.weights().committed() < committed_before && !(last_barrier > last_read))
            fail("I6: a park decommitted with a read after its barrier");
        w.scribble_parked();
        agent->set_weights_state(w.xw.any_parked() ? mp::Agent::Weights::Parked : mp::Agent::Weights::Resident);
        ++parks;
        parked_by_parks += pr.bytes;
        d.weights_groups = pr.groups;
        d.weights_freed = pr.bytes;
        d.weights_refused = pr.refused;
        d.vram_freed = pr.bytes;
        ++seq;
        return d;
    }

    /* Engine::mem_weights_tick: a request that finds layers parked restores them first. False when
     * the restore failed (the layers stay parked, the request fails). */
    bool restore() {
        on_loop("a restore");
        if (!w.xw.any_parked()) return true;
        agent->set_weights_state(mp::Agent::Weights::Restoring);
        const int64_t parked = w.xw.parked_bytes();
        const mp::XWeights::RestoreResult r = w.xw.restore("a request");
        ++seq;
        if (r.st != RAD_OK) {
            ++failed_restores;
            /* I3: a failed restore loses nothing: what was parked still is. */
            if (w.xw.parked_bytes() != parked) fail("I3: a failed restore changed what is parked");
            agent->set_weights_state(mp::Agent::Weights::Parked);
            return false;
        }
        ++restores;
        restored_by_restores += r.bytes;
        agent->set_weights_state(mp::Agent::Weights::Resident);
        return true;
    }

    /* A request: arrives (the engine is active from its request line), restores what it needs,
     * reads the weights, finishes. Returns whether it was served. */
    bool request() {
        agent->activate();
        in_flight.fetch_add(1);
        bool served = false;
        call([&] {
            if (!restore()) return;
            /* I2: no read while anything is unbacked. */
            if (w.xw.any_parked() || w.xw.verify_committed() != RAD_OK) { fail("I2: a read with a group not resident"); return; }
            last_read = ++seq;
            ++reads;
            /* I3, I4: the bytes of a run that never parked, at the addresses they always had. */
            if (w.region_sum() != w.reference) fail("I3: a read after a restore differs from the never-parked bytes");
            served = true;
        });
        in_flight.fetch_sub(1);
        return served;
    }

    /* The invariants, after every event (on the loop thread, so the executor is still). */
    void check(const char* after) {
        call([&] {
            agent->account_now();
            int64_t resident = 0, parked = 0;
            size_t k = 0;
            for (const auto& g : w.xw.groups()) {
                (g.parked ? parked : resident) += g.bytes;
                if (g.off != offs0[k++]) fail(std::string("I4: a group's offset moved after ") + after);
                if (!g.parked && w.pools.weights().elastic() && !w.pools.weights().is_committed(g.off, g.bytes))
                    fail(std::string("I2: a resident group is not committed after ") + after);
                if (g.parked && w.pools.weights().elastic() && w.pools.weights().is_committed(g.off, g.bytes))
                    fail(std::string("I3: a parked group is still committed after ") + after);
            }
            if (w.pools.weights().base() != base0) fail(std::string("I4: the pool's base moved after ") + after);
            if (resident + parked != w.total_bytes()) fail(std::string("I3: bytes not conserved after ") + after);
            if (parked != w.xw.parked_bytes()) fail(std::string("I3: the executor's parked bytes disagree after ") + after);
            if (parked_by_parks - restored_by_restores != parked) fail(std::string("I3: parks less restores is not what is parked after ") + after);
            if (in_park) fail("a park left open");
            /* I8: the table's generations only grow, and its states are the executor's. */
            int64_t table_vram = 0;
            for (const mp::Extent& e : agent->table().snapshot()) {
                auto it = gens.find(e.id);
                if (it != gens.end() && e.gen < it->second) fail(std::string("I8: an extent's generation went back after ") + after);
                gens[e.id] = e.gen;
                table_vram += e.vram_bytes;
            }
            if (table_vram != resident) fail(std::string("I3: the table's VRAM is not the resident bytes after ") + after);
        });
        /* I2: the agent says runnable exactly when nothing is parked (any thread). */
        const Json r = agent->report_json();
        const bool whole = agent->weights_state() == mp::Agent::Weights::Resident;
        if (r.value("runnable", false) != (whole && !agent->exiting()))
            fail(std::string("I2: runnable disagrees with the weights state after ") + after);
    }
};

std::string scratch(const std::string& leaf) { return radtest::tmp_path(leaf.c_str()); }

int64_t ms_since(std::chrono::steady_clock::time_point t0) {
    return (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
}

/* One random run. Returns the number of events that changed state, for the caller's floor. */
void run(uint64_t seed, const std::string& kind, int events, int64_t* parks_out, int64_t* restores_out, int64_t* refusals_out) {
    World W(5, scratch("fsm-" + kind + "-" + std::to_string(seed)), seed, kind);
    REQUIRE(W.w.reference != 0);
    std::mt19937 rng((uint32_t)seed);
    int order_n = 0;
    int64_t refusals = 0;
    bool exited = false;
    bool had_tail = false;      /* the last order named layers (false: everything was parked already) */
    auto park_order = [&](uint64_t epoch, int64_t deadline_ms, std::string* reply) {
        const int64_t want = (int64_t)(rng() % 6 + 1) * granule();
        std::vector<int32_t> tail;
        W.call([&] { tail = W.w.xw.tail_for(want); });
        had_tail = !tail.empty();
        Json j = {{"order_id", "c-1-" + std::to_string(seed) + "/m" + std::to_string(++order_n)}, {"claim_id", "c-1"},
                  {"arbiter", "manager"}, {"model", "other"}, {"engine_epoch", epoch},
                  {"items", Json::array({Json{{"kind", "weights_tail"}, {"layers", tail}, {"bytes", want}}})}};
        if (deadline_ms > 0) j["deadline_ms"] = deadline_ms;
        return W.agent->order("park", j.dump(), reply);
    };
    for (int ev = 0; ev < events && !exited; ++ev) {
        const int pick = (int)(rng() % 100);
        const auto t0 = std::chrono::steady_clock::now();
        const char* what = "";
        if (pick < 34) {
            /* A park order, idle. */
            what = "a park order";
            std::string reply;
            const int64_t before = W.parks;
            const int st = park_order(W.agent->engine_epoch(), 0, &reply);
            CHECK_EQ(st, 200);
            if (st == 200 && W.parks == before) ++refusals;     /* nothing left to park */
        } else if (pick < 44) {
            /* A park order over an older epoch: refused whole, nothing parks. */
            what = "a stale park order";
            if (W.agent->engine_epoch() > 0) {
                std::string reply;
                const int64_t before = W.parks;
                CHECK_EQ(park_order(W.agent->engine_epoch() - 1, 0, &reply), 409);
                CHECK(reply.find("stale_epoch") != std::string::npos);
                CHECK_EQ(W.parks, before);
                ++refusals;
            }
        } else if (pick < 58) {
            /* I1: a park order while a request is in flight. A generator refuses the order whole
             * (409 active); a text engine takes the order and its quiesce refuses the park. Either
             * way the executor is not called. */
            what = "a park order while a request is in flight";
            W.in_flight.fetch_add(1);
            W.agent->activate();
            std::string reply;
            const int64_t before_bytes = W.parked_by_parks;
            const int st = park_order(W.agent->engine_epoch(), 0, &reply);
            if (kind == "image") {
                CHECK_EQ(st, 409);
                CHECK(reply.find("\"active\"") != std::string::npos);
            } else {
                CHECK_EQ(st, 200);
                if (had_tail) CHECK(reply.find("active") != std::string::npos);
                CHECK_EQ(Json::parse(reply).value("vram_freed", (int64_t)-1), (int64_t)0);
            }
            if (W.parked_by_parks != before_bytes) W.fail("I1: layers parked while a request was in flight");
            W.in_flight.fetch_sub(1);
            ++refusals;
        } else if (pick < 80) {
            /* A request: restores what is parked, reads the weights. */
            what = "a request";
            CHECK(W.request());
        } else if (pick < 88) {
            /* An injected error: the restore's source is gone. The request fails, the layers stay
             * parked and nothing is lost; with the source back the next request is served. */
            what = "a request whose restore fails";
            bool parked = false;
            W.call([&] { parked = W.w.xw.any_parked(); W.w.xw.set_container(W.w.dir + "/no-such-container"); });
            bool served = false;
            (void)stderr_of([&] { served = W.request(); });
            if (parked) {
                bool still = false;
                W.call([&] { still = W.w.xw.any_parked(); });
                /* It may have been served from the layout cache alone only if nothing of the
                 * container's was parked; otherwise it failed and everything parked still is. */
                if (!served) CHECK(still);
            } else {
                CHECK(served);
            }
            W.call([&] { W.w.xw.set_container(W.w.container); });
        } else if (pick < 95) {
            /* I7: a deadline the loop cannot meet (it is busy for 400 ms): the order is answered at
             * its deadline, refused, and nothing parks afterwards for it. */
            what = "a park order past its deadline";
            const int64_t before = W.parks;
            W.slow_ms.store(400);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            std::string reply;
            const auto t1 = std::chrono::steady_clock::now();
            const int st = park_order(W.agent->engine_epoch(), 50, &reply);
            const int64_t took = ms_since(t1);
            if (took > 50 + 1000 + 600) W.fail("I7: an order waited " + std::to_string(took) + " ms past a 50 ms deadline");
            CHECK_EQ(st, 200);
            if (W.parks == before && had_tail) {
                CHECK(reply.find("deadline") != std::string::npos);
                ++refusals;
            }
            /* The loop comes back; nothing of that order runs late. */
            std::this_thread::sleep_for(std::chrono::milliseconds(450));
            const int64_t after = W.parks;
            W.call([] {});
            CHECK_EQ(W.parks, after);
        } else if (pick < 98) {
            what = "an accounting pass";
            W.call([&] { W.agent->account_now(); });
        } else {
            /* An exit order: refused while a request is in flight, accepted when idle; after it
             * every park is refused (410) and the engine is not runnable. */
            what = "an exit order";
            W.in_flight.fetch_add(1);
            W.agent->activate();
            std::string reply;
            CHECK_EQ(W.agent->order("exit", R"({"order_id":"x/busy)" + std::to_string(ev) + R"("})", &reply), 409);
            W.in_flight.fetch_sub(1);
            CHECK(!W.agent->exiting());
        }
        /* No deadlock: every event returns within its bound. */
        if (ms_since(t0) > 15000) W.fail(std::string("an event took more than 15 s: ") + what);
        W.check(what);
        if (W.violations > 0) break;
    }
    /* At the end the weights are whole again for one more request, and an exit is accepted. */
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(W.request());
    W.check("the last request");
    {
        /* The activate hold has to pass before the engine counts as idle. */
        std::string reply;
        int st = 409;
        for (int k = 0; k < 400 && st == 409; ++k) {
            st = W.agent->order("exit", R"({"order_id":"x/end)" + std::to_string(k) + R"("})", &reply);
            if (st == 409) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK_EQ(st, 200);
        CHECK(W.agent->exiting());
        std::string pr;
        CHECK_EQ(park_order(W.agent->engine_epoch(), 0, &pr), 410);
        W.check("the exit");
    }
    if (W.violations > 0) std::fprintf(stderr, "    seed %llu (%s): %d violation(s), first: %s\n", (unsigned long long)seed,
                                       kind.c_str(), W.violations, W.first_violation.c_str());
    CHECK_EQ(W.violations, 0);
    CHECK(W.reads > 0);
    *parks_out += W.parks;
    *restores_out += W.restores;
    *refusals_out += refusals;
}

}  /* namespace */

/* A text engine: orders are taken while it serves, and its quiesce refuses the park (I1). */
TEST(random_orders_requests_and_errors_keep_the_invariants_on_a_text_engine) {
    int64_t parks = 0, restores = 0, refusals = 0;
    for (uint64_t seed : {11ull, 12ull, 13ull, 14ull}) run(seed, "text", 60, &parks, &restores, &refusals);
    /* The runs did something: layers parked and came back, and orders were refused. */
    CHECK(parks > 20);
    CHECK(restores > 10);
    CHECK(refusals > 10);
}

/* A generator: a park order against a busy one is refused whole, 409 active (I1, §7). */
TEST(random_orders_requests_and_errors_keep_the_invariants_on_a_generator) {
    int64_t parks = 0, restores = 0, refusals = 0;
    for (uint64_t seed : {21ull, 22ull, 23ull}) run(seed, "image", 60, &parks, &restores, &refusals);
    CHECK(parks > 15);
    CHECK(restores > 8);
    CHECK(refusals > 8);
}

/* The harness itself is able to see a violation: a glue that parks while a request is in flight
 * (the bug I1 forbids) is caught by the same checks. Without this a harness that checked nothing
 * would pass. */
TEST(the_invariant_checks_catch_a_park_under_a_running_request) {
    World W(3, scratch("fsm-bad"), 99, "text");
    W.in_flight.fetch_add(1);
    /* The executor called directly, past the glue's quiesce, with a request in flight. */
    W.call([&] {
        const auto tail = W.w.xw.tail_for(INT64_MAX);
        W.w.xw.park(tail, "a bug");
        W.w.scribble_parked();
    });
    W.check("a park past the quiesce");
    /* The bookkeeping no longer adds up (bytes parked that no park order took), and the agent
     * still says runnable with layers parked. */
    CHECK(W.violations > 0);
    W.in_flight.fetch_sub(1);
    W.call([&] { (void)W.w.xw.restore("the test"); });
}

RAD_TEST_MAIN()
