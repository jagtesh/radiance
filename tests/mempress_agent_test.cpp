/* mempress_agent_test.cpp -- Stage 2 of the memory pressure manager (docs/MEMORY_PRESSURE.md §13):
 * the loop-thread job queue (core/mempress/exec.h), the pinned-host ledger (hostbudget.h) and the
 * agent (agent.h): extent registration, the /admin/mem report's schema (§10.1), its accounting
 * against fake sysfs and fdinfo trees, and the metrics (§10.2). No device. */
#include "mempress/agent.h"
#include "mempress/clock.h"
#include "mempress/exec.h"
#include "mempress/hostbudget.h"
#include "rad_core.h"
#include "rad_test.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

using namespace rad;
namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

namespace {

constexpr int64_t MiB = 1024 * 1024, GiB = 1024 * MiB;

/* ------------------------------------------------------------------ fake trees */

struct Tree {
    fs::path root;
    Tree() {
        std::string t = (fs::temp_directory_path() / "rad-agent-XXXXXX").string();
        if (!mkdtemp(t.data())) throw std::runtime_error("cannot make " + t);
        root = t;
        fs::create_directories(root / "sys/0000:03:00.0");
        fs::create_directories(root / "proc");
        fs::create_directories(root / "cgroup");
        fs::create_directories(root / "spill");
        write("proc/meminfo", "MemTotal: 65536000 kB\nMemAvailable: 32768000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n");
    }
    ~Tree() { std::error_code ec; fs::remove_all(root, ec); }
    void write(const fs::path& rel, const std::string& text) {
        fs::create_directories((root / rel).parent_path());
        std::ofstream(root / rel) << text;
    }
    void card(int64_t total, int64_t used) {
        write("sys/0000:03:00.0/mem_info_vram_total", std::to_string(total) + "\n");
        write("sys/0000:03:00.0/mem_info_vram_used", std::to_string(used) + "\n");
    }
    void process(int64_t pid, const std::string& start) {
        write("proc/" + std::to_string(pid) + "/stat",
              std::to_string(pid) + " (radiance) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 " + start + " 0 0\n");
        fs::create_directories(root / "proc" / std::to_string(pid) / "fdinfo");
    }
    void fd(int64_t pid, int fdn, const std::string& client, int64_t resident, int64_t shared) {
        write("proc/" + std::to_string(pid) + "/fdinfo/" + std::to_string(fdn),
              "drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t" + client +
                  "\ndrm-resident-vram:\t" + std::to_string(resident / 1024) + " KiB\ndrm-shared-vram:\t" +
                  std::to_string(shared / 1024) + " KiB\n");
    }
    mp::Roots roots() const {
        mp::Roots r;
        r.device = (root / "sys/0000:03:00.0").string();
        r.proc = (root / "proc").string();
        r.cgroup = (root / "cgroup").string();
        return r;
    }
};

mp::Item item(const std::string& key, const char* kind, mp::Class c, int64_t vram, uint32_t pins = 0) {
    mp::Item it;
    it.key = key;
    it.kind = kind;
    it.e.cls = c;
    it.e.state = mp::State::Resident;
    it.e.tier = mp::Tier::Vram;
    it.e.bytes = it.e.vram_bytes = vram;
    it.e.pins = pins;
    return it;
}

mp::Item conv(const std::string& id, int64_t vram, uint64_t used_mono) {
    mp::Item it = item("kv/" + id, "kv", mp::Class::KvIdle, vram);
    it.conv = id;
    it.tokens = vram / (32 * 1024);
    it.e.last_use_ns = used_mono;
    it.e.unit = 2 * MiB;
    it.e.owner_sub = std::hash<std::string>{}(id);
    return it;
}

/* A text engine of 30 GiB: weights 15.70, arena 0.82, KV 13 GiB of which two idle conversations,
 * staging the rest. */
mp::Snapshot swift_like(uint64_t old_mono, uint64_t new_mono) {
    mp::Snapshot s;
    s.items.push_back(item("weights", "weights", mp::Class::Weights, 15 * GiB + 717 * MiB));
    s.items.back().e.clean = true;
    s.items.back().e.weight = mp::WeightKind::ModelGroup;
    s.items.push_back(item("arena", "arena", mp::Class::Slack, 840 * MiB));
    s.items.back().e.slack = mp::SlackKind::Arena;
    s.items.push_back(conv("aaaa", 3 * GiB, old_mono));
    s.items.push_back(conv("bbbb", 2 * GiB, new_mono));
    s.items.push_back(item("kv/working", "kv", mp::Class::Working, 1 * GiB));
    s.items.push_back(item("kv/free_chunks", "kv", mp::Class::Slack, 7 * GiB));
    s.items.back().e.slack = mp::SlackKind::KvChunks;
    s.items.push_back(item("staging", "staging and other buffers", mp::Class::Working, 200 * MiB));
    for (const auto& it : s.items) s.device_bytes += it.e.vram_bytes;
    return s;
}

int64_t total_vram(const mp::Snapshot& s) {
    int64_t n = 0;
    for (const auto& it : s.items) n += it.e.vram_bytes;
    return n;
}

mp::AgentConfig config(const Tree& t) {
    mp::AgentConfig c;
    c.model = "radiance-swift";
    c.roots = t.roots();
    c.spill_dir = (t.root / "spill/not-yet").string();
    c.shm_dir = (t.root / "spill").string();
    c.vram_reserve = 96 * MiB;
    c.host_reserve = 4096 * MiB;
    c.disk_reserve = 4 * GiB;
    c.calib = mp::defaults();
    c.calib_source = "defaults (test)";
    c.pid = 100;
    c.account_ms = 1000;
    c.report_timeout_ms = 200;
    c.job_queue = 8;
    c.report_conversations = 1;
    return c;
}

}  /* namespace */

/* ================================================================== the job queue */

TEST(job_queue_runs_in_order_and_only_what_was_queued_before_the_run) {
    mp::JobQueue q(8);
    std::vector<int> seen;
    CHECK(q.post([&] { seen.push_back(1); }));
    CHECK(q.post([&] {
        seen.push_back(2);
        q.post([&] { seen.push_back(3); });   /* posted while running: waits for the next run */
    }));
    CHECK_EQ(q.pending(), (size_t)2);
    CHECK_EQ(q.run(), 2);
    CHECK(seen == (std::vector<int>{1, 2}));
    CHECK_EQ(q.run(), 1);
    CHECK(seen == (std::vector<int>{1, 2, 3}));
    CHECK_EQ(q.run(), 0);
    CHECK_EQ(q.ran(), (int64_t)3);
}

TEST(job_queue_refuses_beyond_its_capacity_and_after_close) {
    mp::JobQueue q(2);
    CHECK(q.post([] {}));
    CHECK(q.post([] {}));
    CHECK(!q.post([] {}));
    CHECK_EQ(q.refused(), (int64_t)1);
    q.close();
    CHECK(!q.post([] {}));
    CHECK_EQ(q.run(), 0);                      /* close dropped the queued ones */
}

TEST(job_queue_call_waits_for_the_loop_and_a_throwing_job_is_counted) {
    mp::JobQueue q(4);
    std::atomic<bool> stop{false};
    std::thread loop([&] { while (!stop.load()) { q.run(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });
    int value = 0;
    CHECK(q.call([&] { value = 42; }, 5000));
    CHECK_EQ(value, 42);
    CHECK(q.call([] { throw std::runtime_error("boom"); }, 5000));
    CHECK_EQ(q.failed(), (int64_t)1);
    stop.store(true);
    loop.join();
}

TEST(job_queue_call_cancels_a_job_that_never_started) {
    mp::JobQueue q(4);
    bool ran = false;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(!q.call([&] { ran = true; }, 30));   /* nobody runs the queue */
    CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(30));
    CHECK_EQ(q.run(), 0);                      /* cancelled: never runs later */
    CHECK(!ran);
    std::atomic<bool> give_up{false};
    std::thread t([&] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); give_up.store(true); });
    CHECK(!q.call([&] { ran = true; }, -1, [&] { return give_up.load(); }, 5));
    t.join();
    CHECK_EQ(q.run(), 0);
    CHECK(!ran);
}

TEST(job_queue_call_waits_for_a_job_already_running_past_its_timeout) {
    mp::JobQueue q(4);
    std::atomic<bool> started{false};
    std::thread loop([&] {
        while (q.pending() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        q.run();
    });
    int value = 0;
    CHECK(q.call([&] { started.store(true); std::this_thread::sleep_for(std::chrono::milliseconds(60)); value = 7; }, 10));
    CHECK(started.load());
    CHECK_EQ(value, 7);
    loop.join();
}

/* ================================================================== the host budget */

TEST(host_budget_records_pinned_kinds_by_tag_and_passes_others_through) {
    std::map<void*, int64_t> live;
    int frees = 0;
    mp::HostBudget b([&](int64_t n, int) { void* p = std::malloc((size_t)n); live[p] = n; return p; },
                     [&](void* p, int) { live.erase(p); std::free(p); ++frees; });
    void* a = b.pin("sampler staging", 4096, RAD_MEM_HOST_PINNED);
    void* c = b.pin("sampler staging", 8192, RAD_MEM_HOST_PINNED);
    void* d = b.pin("host_pool", 1 * MiB, RAD_MEM_HOST_MAPPED);
    void* s = b.pin("checkpoint snapshot store", 2 * MiB, RAD_MEM_HOST_PINNED, mp::PinUse::Elastic);
    void* v = b.pin("activation arena", 3 * MiB, RAD_MEM_DEVICE);       /* not host memory: unrecorded */
    void* m = std::malloc(512 * 1024);       /* a file range pinned in place, recorded after the fact */
    live[m] = 512 * 1024;
    b.adopt("n-gram table (shared file)", m, 512 * 1024, RAD_MEM_HOST_MAPPED, mp::PinUse::Floor, true);
    REQUIRE(a && c && d && s && v && m);
    CHECK_EQ(b.pinned(), 4096 + 8192 + 1 * MiB + 2 * MiB + 512 * 1024);
    CHECK_EQ(b.floor(), 4096 + 8192 + 1 * MiB + 512 * 1024);
    const auto rows = b.rows();
    REQUIRE_EQ(rows.size(), (size_t)4);
    CHECK_EQ(rows[0].tag, std::string("checkpoint snapshot store"));    /* largest first */
    CHECK_EQ(rows[0].use, mp::PinUse::Elastic);
    for (const auto& r : rows) {
        if (r.tag == "sampler staging") { CHECK_EQ(r.count, (int64_t)2); CHECK_EQ(r.bytes, (int64_t)(4096 + 8192)); }
        if (r.tag == "n-gram table (shared file)") { CHECK_EQ(r.kind, (int)RAD_MEM_HOST_MAPPED); CHECK_EQ(r.file_bytes, (int64_t)(512 * 1024)); }
    }
    const int64_t peak = b.pinned();
    b.unpin(a, RAD_MEM_HOST_PINNED);
    b.unpin(s, RAD_MEM_HOST_PINNED);
    b.unpin(v, RAD_MEM_DEVICE);
    b.unpin(m, RAD_MEM_HOST_MAPPED);
    CHECK_EQ(b.pinned(), 8192 + 1 * MiB);
    CHECK_EQ(b.peak(), peak);
    CHECK_EQ(b.untracked_frees(), (int64_t)0);
    /* Allocated around the budget: freed all the same, and counted. */
    void* stray = std::malloc(64);
    live[stray] = 64;
    b.unpin(stray, RAD_MEM_HOST_PINNED);
    CHECK_EQ(b.untracked_frees(), (int64_t)1);
    b.unpin(nullptr, RAD_MEM_HOST_PINNED);
    b.unpin(c, RAD_MEM_HOST_PINNED);
    b.unpin(d, RAD_MEM_HOST_MAPPED);
    CHECK_EQ(b.pinned(), (int64_t)0);
    CHECK(b.rows().empty());
    CHECK(live.empty());
    CHECK_EQ(frees, 7);
}

TEST(host_pins_hold_the_grant_through_allocation_and_refuse_without_it) {
    int reservations = 0, released = 0, allocations = 0;
    bool refuse = false;
    mp::HostBudget b([&](int64_t n, int) {
        CHECK(reservations > released);
        ++allocations;
        return std::malloc((size_t)n);
    }, [](void* p, int) { std::free(p); });
    b.set_claim([&](int64_t n, const char*) -> mp::HostBudget::Lease {
        CHECK(n >= 16);
        if (refuse) return {};
        ++reservations;
        return mp::HostBudget::Lease(&reservations, [&](void*) { ++released; });
    }, 16);
    for (int i = 0; i < 2; ++i) {
        void* p = b.pin("small", 8, RAD_MEM_HOST_PINNED);
        REQUIRE(p != nullptr);
        b.unpin(p, RAD_MEM_HOST_PINNED);
    }
    CHECK_EQ(reservations, 1);
    CHECK_EQ(released, 1);
    refuse = true;
    CHECK(b.pin("large", 32, RAD_MEM_HOST_PINNED) == nullptr);
    CHECK_EQ(allocations, 2);
}

TEST(host_budget_records_nothing_when_the_backend_refuses) {
    mp::HostBudget b([](int64_t, int) -> void* { return nullptr; }, [](void*, int) {});
    CHECK(b.pin("x", 4096, RAD_MEM_HOST_PINNED) == nullptr);
    b.adopt("y", nullptr, 4096, RAD_MEM_HOST_MAPPED);
    CHECK_EQ(b.pinned(), (int64_t)0);
    CHECK(b.rows().empty());
}

/* ================================================================== the agent */

TEST(agent_registers_extents_by_key_keeping_ids_and_dropping_what_vanished) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);
    t.process(100, "5000");
    mp::Snapshot snap = swift_like(1, 2);
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    mp::Agent a(config(t), h);
    a.account_now();
    CHECK_EQ(a.table().size(), snap.items.size());
    CHECK_EQ(a.table().vram_bytes(), total_vram(snap));
    uint64_t weights_id = 0, conv_id = 0;
    for (const auto& e : a.table().snapshot()) {
        if (e.cls == mp::Class::Weights) weights_id = e.id;
        if (e.cls == mp::Class::KvIdle && e.vram_bytes == 3 * GiB) conv_id = e.id;
    }
    REQUIRE(weights_id && conv_id);
    /* Next pass: the old conversation is gone, the working set grew, a pin was taken. */
    snap.items.erase(snap.items.begin() + 2);
    for (auto& it : snap.items) {
        if (it.key == "kv/working") it.e.vram_bytes = it.e.bytes = 4 * GiB;
        if (it.key == "weights") it.e.pins = 1;
    }
    a.account_now();
    CHECK_EQ(a.table().size(), snap.items.size());
    CHECK(!a.table().get(conv_id, nullptr));
    mp::Extent w;
    REQUIRE(a.table().get(weights_id, &w));        /* same id across passes */
    CHECK_EQ(w.pins, (uint32_t)1);
    CHECK_EQ(w.gen, (uint32_t)0);                   /* sizes and pins are not state changes */
    CHECK_EQ(a.table().vram_bytes(), total_vram(snap));
    /* tick() accounts only once the interval has passed. */
    int calls = 0;
    h.account = [&] { ++calls; return snap; };
    mp::Agent b(config(t), h);
    b.tick();
    b.tick();
    CHECK_EQ(calls, 1);
}

TEST(admin_mem_report_has_the_section_10_1_schema_and_its_accounting) {
    Tree t;
    /* The card: 30 GiB used. This engine (pid 100) holds 30.5 GiB by its ledger... Real monotonic
     * stamps: the agent adds the measured BOOTTIME - MONOTONIC offset, about 0 here with a few ns
     * of jitter either way, and a stamp of 1 or 2 ns wrapped below zero (1 run in 3 failed). */
    const uint64_t now_mono = mp::mono_ns();
    mp::Snapshot snap = swift_like(now_mono - 20000000000ull, now_mono - 10000000000ull);
    const int64_t extents = total_vram(snap);
    /* ...the kernel counts it 230 MiB more (driver context), 13 GiB of it shared (VMem KV); one
     * other client holds 512 MiB; 300 MiB is still draining from a process that exited. */
    const int64_t self_resident = extents + 230 * MiB;
    const int64_t other = 512 * MiB;
    const int64_t used = self_resident + other + 300 * MiB;
    t.card(32 * GiB, used);
    t.process(100, "5000");
    t.process(200, "6000");
    t.fd(100, 5, "41", self_resident, 13 * GiB);
    t.fd(200, 3, "42", other, 0);
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    mp::Agent a(config(t), h);
    std::atomic<bool> stop{false};
    std::thread loop([&] { while (!stop.load()) { a.jobs().run(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });
    const Json r = Json::parse(a.report(/*fresh=*/true));
    stop.store(true);
    loop.join();

    /* §10.1's keys, every one. */
    for (const char* k : {"schema", "model", "token", "state", "runnable", "in_flight", "engine_epoch", "last_active_ns",
                          "tiers", "weights", "kv", "extents_other", "claims", "counters", "calib"})
        CHECK(r.contains(k));
    CHECK_EQ(r["schema"].get<int>(), 2);
    CHECK_EQ(r["arbiter"].get<std::string>(), std::string("none"));   /* started by hand */
    CHECK(!r["managed"].get<bool>());
    CHECK(!r.contains("stale"));
    CHECK_EQ(r["model"].get<std::string>(), std::string("radiance-swift"));
    CHECK_EQ(r["token"].get<std::string>(), std::string("100-5000"));
    const Json& v = r["tiers"]["vram"];
    for (const char* k : {"capacity", "free", "reserve", "level", "parkable", "self"}) CHECK(v.contains(k));
    /* The headroom, the watermark and the claims in flight are radiance manager's figures. */
    for (const char* k : {"claims", "headroom", "watermark"}) CHECK(!v.contains(k));
    for (const char* k : {"committed", "working", "slack", "kv_idle", "cond", "weights", "va_reserved", "unaccounted"})
        CHECK(v["self"].contains(k));
    for (const char* k : {"available", "reserve", "headroom", "self"}) CHECK(r["tiers"]["host"].contains(k));
    for (const char* k : {"pinned", "floor", "store"}) CHECK(r["tiers"]["host"]["self"].contains(k));
    for (const char* k : {"kv", "snapshot", "weights", "delta"}) CHECK(r["tiers"]["host"]["self"]["store"].contains(k));
    CHECK(r["tiers"]["shm"].contains("free"));
    for (const char* k : {"free", "reserve", "self"}) CHECK(r["tiers"]["disk"].contains(k));
    CHECK(r["tiers"]["disk"]["self"].contains("spill"));
    for (const char* k : {"groups", "resident", "parked"}) CHECK(r["weights"].contains(k));
    for (const char* k : {"total", "committed", "free"}) CHECK(r["kv"]["chunks"].contains(k));
    for (const char* k : {"parks", "restores", "spills", "drops", "park_bytes", "restore_bytes", "restore_ms_p50",
                          "restore_ms_p99", "claims", "claim_wait_ms_p99", "refused", "orders_in"})
        CHECK(r["counters"].contains(k));
    for (const char* k : {"h2d_bps", "d2h_bps", "file_to_vram_bps", "disk_write_bps", "commit_us_per_gib",
                          "decommit_us_per_gib", "free_credit_ms", "measured_at"})
        CHECK(r["calib"].contains(k));

    /* The classes sum to what the engine holds. */
    CHECK_EQ(v["capacity"].get<int64_t>(), 32 * GiB);
    CHECK_EQ(v["free"].get<int64_t>(), 32 * GiB - used);
    CHECK_EQ(v["self"]["committed"].get<int64_t>(), extents);
    CHECK_EQ(v["self"]["weights"].get<int64_t>(), 15 * GiB + 717 * MiB);
    CHECK_EQ(v["self"]["kv_idle"].get<int64_t>(), 5 * GiB);
    CHECK_EQ(v["self"]["slack"].get<int64_t>(), 7 * GiB + 840 * MiB);
    CHECK_EQ(v["self"]["working"].get<int64_t>(), 1 * GiB + 200 * MiB);
    CHECK_EQ(v["self"]["resident"].get<int64_t>(), self_resident);   /* shared included (VMem) */
    CHECK_EQ(v["self"]["unaccounted"].get<int64_t>(), 230 * MiB);
    /* §3.1: unaccounted = sysfs used - this engine's extents - the other live clients; it is
     * this process's driver share plus what is still draining, never reclaimable. */
    const Json& acc = r["accounting"];
    CHECK_EQ(acc["sysfs_used"].get<int64_t>(), used);
    CHECK_EQ(acc["others_resident"].get<int64_t>(), other);
    CHECK_EQ(acc["draining"].get<int64_t>(), 300 * MiB);
    CHECK_EQ(acc["unaccounted"].get<int64_t>(), 230 * MiB + 300 * MiB);
    CHECK_EQ(acc["extents"].get<int64_t>() + acc["unaccounted"].get<int64_t>() + acc["others_resident"].get<int64_t>(), used);
    CHECK(acc["extents_vs_fdinfo_pct"].get<double>() < 1.0);
    CHECK_EQ(acc["device_ledger_minus_extents"].get<int64_t>(), (int64_t)0);

    /* Conversations: most recent first, capped by --mem-report-conversations (1 here). */
    REQUIRE_EQ(r["kv"]["conversations"].size(), (size_t)1);
    CHECK_EQ(r["kv"]["conversations"][0]["id"].get<std::string>(), std::string("bbbb"));
    CHECK_EQ(r["kv"]["conversations_total"].get<int64_t>(), (int64_t)2);
    CHECK_EQ(r["kv"]["conversations_vram"].get<int64_t>(), 5 * GiB);
    CHECK_EQ(r["extents"].size(), snap.items.size());
    CHECK_EQ(r["extents_other"].size(), snap.items.size() - 2);
    /* A report the loop could not refresh in time says so. */
    mp::Agent idle(config(t), h);
    const Json stale = Json::parse(idle.report(true));
    CHECK(stale.value("stale", false));
}

TEST(extents_round_trip_through_the_report) {
    mp::Extent e;
    e.id = 7; e.gen = 3; e.cls = mp::Class::KvIdle; e.state = mp::State::ParkedHost; e.tier = mp::Tier::Vram;
    e.bytes = 5; e.vram_bytes = 4; e.host_bytes = 1; e.last_use_ns = 99; e.pins = 2; e.clean = true;
    e.source = mp::Source::HostStore; e.owner_sub = 11; e.slack = mp::SlackKind::KvChunks;
    e.weight = mp::WeightKind::Layer; e.depth = 6; e.unit = 2 * MiB; e.last_restore_ns = 55;
    const mp::Extent b = mp::Agent::extent_from(mp::Agent::extent_json(e));
    CHECK_EQ(b.id, e.id); CHECK_EQ(b.gen, e.gen); CHECK(b.cls == e.cls); CHECK(b.state == e.state); CHECK(b.tier == e.tier);
    CHECK_EQ(b.bytes, e.bytes); CHECK_EQ(b.vram_bytes, e.vram_bytes); CHECK_EQ(b.host_bytes, e.host_bytes);
    CHECK_EQ(b.last_use_ns, e.last_use_ns); CHECK_EQ(b.pins, e.pins); CHECK_EQ(b.clean, e.clean); CHECK(b.source == e.source);
    CHECK_EQ(b.owner_sub, e.owner_sub); CHECK(b.slack == e.slack); CHECK(b.weight == e.weight); CHECK_EQ(b.depth, e.depth);
    CHECK_EQ(b.unit, e.unit); CHECK_EQ(b.last_restore_ns, e.last_restore_ns);
}

TEST(metrics_name_the_memory_series_with_the_model_label) {
    Tree t;
    t.card(32 * GiB, 30 * GiB);
    t.process(100, "5000");
    mp::Snapshot snap = swift_like(1, 2);
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    mp::Agent a(config(t), h);
    a.account_now();
    const std::string m = a.metrics();
    for (const char* n : {"rad_mem_tier_free_bytes", "rad_mem_tier_headroom_bytes", "rad_mem_pressure_level",
                          "rad_mem_extent_bytes", "rad_mem_model_state", "rad_mem_unaccounted_vram_bytes",
                          "rad_mem_host_pinned_bytes"})
        CHECK(has(m, std::string("# TYPE ") + n + " "));
    CHECK(has(m, "rad_mem_tier_free_bytes{model_name=\"radiance-swift\",engine=\"0\",tier=\"vram\"} 2147483648\n"));
    CHECK(has(m, "rad_mem_extent_bytes{model_name=\"radiance-swift\",engine=\"0\",class=\"kv_idle\",state=\"resident\"} 5368709120\n"));
    CHECK(has(m, "rad_mem_model_state{model_name=\"radiance-swift\",engine=\"0\",state=\"warm\"} 1\n"));
}

/* Audit 2026-11-16 §3.6: under 3e the weights' VRAM blocks belong to radiance manager and are
 * mapped by the worker. The kernel's fdinfo counts such a block in full in the manager's client
 * and again in every worker that maps it, while sysfs counts it once. The agent summed every
 * client, so "others" held the manager's copy of this engine's own weights, clients_resident came
 * to 45-49 GiB on a 32 GiB card and unaccounted (and rad_mem_unaccounted_vram_bytes) to about
 * -15 GiB on every worker.
 *
 * The owner's client is the same memory as its mappers' and is not another holder: a block is
 * counted through the worker that maps it. The card here: 30 GiB used; this worker's fdinfo 20 GiB
 * (16 of them imported blocks), another worker 10 GiB, the manager 16 GiB (the blocks, all shared). */
TEST(vram_accounting_counts_the_managers_blocks_once_through_their_mapper) {
    Tree t;
    t.card(32 * GiB, 30 * GiB);
    t.process(100, "5000");                       /* this worker */
    t.process(200, "6000");                       /* another worker */
    t.process(50, "4000");                        /* radiance manager: the blocks' owner */
    t.fd(100, 5, "41", 20 * GiB, 16 * GiB);
    t.fd(200, 3, "42", 10 * GiB, 0);
    t.fd(50, 9, "40", 16 * GiB, 16 * GiB);
    mp::Snapshot snap;
    snap.items.push_back(item("weights", "weights", mp::Class::Weights, 16 * GiB));
    snap.items.push_back(item("kv/working", "kv", mp::Class::Working, 3 * GiB));
    snap.device_bytes = 19 * GiB;
    snap.imported_bytes = 16 * GiB;
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    mp::AgentConfig c = config(t);
    c.owner_pid = 50;
    mp::Agent a(c, h);
    a.account_now();
    a.probe_now();
    const mp::Agent::Json acc = a.report_json()["accounting"];
    fprintf(stderr, "    %s\n", acc.dump().c_str());
    /* The other worker alone is "others"; the manager's 16 GiB are this worker's weights. */
    CHECK_EQ(acc["others_resident"].get<int64_t>(), (int64_t)(10 * GiB));
    /* used 30 = extents 19 + others 10 + 1 (this process's driver share: 20 - 19). */
    CHECK_EQ(acc["unaccounted"].get<int64_t>(), (int64_t)(1 * GiB));
    CHECK(acc["unaccounted"].get<int64_t>() >= 0);
    CHECK_EQ(acc["unaccounted_driver"].get<int64_t>(), (int64_t)(1 * GiB));
    CHECK_EQ(acc["draining"].get<int64_t>(), (int64_t)0);
    /* Every client's resident memory, the owner's blocks once: within the card. */
    CHECK_EQ(acc["clients_resident"].get<int64_t>(), (int64_t)(30 * GiB));
    CHECK(acc["clients_resident"].get<int64_t>() <= 32 * GiB);
    /* And said: what this engine maps of the manager's, and what the manager holds. */
    CHECK_EQ(acc["imported"].get<int64_t>(), (int64_t)(16 * GiB));
    CHECK_EQ(acc["owner_resident"].get<int64_t>(), (int64_t)(16 * GiB));
    const std::string m = a.metrics();
    auto metric = [&m](const std::string& name) {
        const size_t at = m.find("\n" + name + "{");
        const size_t sp = at == std::string::npos ? at : m.find("} ", at);
        return sp == std::string::npos ? -1e300 : atof(m.c_str() + sp + 2);
    };
    CHECK_EQ((int64_t)metric("rad_mem_unaccounted_vram_bytes"), (int64_t)(1 * GiB));
    CHECK(metric("rad_mem_unaccounted_vram_bytes") >= 0);
    CHECK_EQ((int64_t)metric("rad_mem_imported_vram_bytes"), (int64_t)(16 * GiB));

    /* The same card from the other worker, which imports nothing: the manager's client is still
     * not a second holder of the first worker's weights. */
    mp::Snapshot other;
    other.items.push_back(item("weights", "weights", mp::Class::Weights, 9 * GiB));
    other.device_bytes = 9 * GiB;
    mp::AgentHooks h2;
    h2.account = [&] { return other; };
    mp::AgentConfig c2 = config(t);
    c2.pid = 200;
    c2.owner_pid = 50;
    mp::Agent b(c2, h2);
    b.account_now();
    b.probe_now();
    const mp::Agent::Json acc2 = b.report_json()["accounting"];
    CHECK_EQ(acc2["others_resident"].get<int64_t>(), (int64_t)(20 * GiB));
    CHECK_EQ(acc2["unaccounted"].get<int64_t>(), (int64_t)(1 * GiB));

    /* Blocks the manager holds that no worker maps (a stopped model's weights) are on the card and
     * nobody's: they show as the owner's idle blocks, not as a negative. */
    t.fd(50, 9, "40", 22 * GiB, 22 * GiB);        /* 6 GiB more, idle (the fake card is only numbers) */
    t.card(48 * GiB, 36 * GiB);
    a.probe_now();
    const mp::Agent::Json acc3 = a.report_json()["accounting"];
    CHECK_EQ(acc3["owner_idle"].get<int64_t>(), (int64_t)(6 * GiB));
    CHECK_EQ(acc3["others_resident"].get<int64_t>(), (int64_t)(16 * GiB));   /* the worker and the idle blocks */
}

/* Audit 2026-11-16 §3.8, MANAGER.md §12 "A worker that loses the manager": a managed worker whose
 * manager link is dead (the hook answers false) used to fall through to "no board" and was
 * granted unarbitrated, on a card it shares. It keeps the budget it has: a claim is granted only
 * while the engine's committed VRAM plus the claim stays within what it held when the link was
 * first seen dead; anything more is refused; nobody is asked for anything. */
TEST(a_managed_worker_with_a_dead_manager_link_is_granted_only_what_is_already_its_own) {
    Tree t;
    t.card(32 * GiB, 20 * GiB);                 /* 12 GiB free: the old path granted on sight */
    t.process(100, "5000");
    mp::Snapshot snap = swift_like(1, 2);
    const int64_t held = total_vram(snap);
    int asked = 0, parks = 0;
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    h.manager_claim = [&](const std::string&, int64_t, const std::string&, int64_t, bool, mp::ClaimResult*) {
        asked++;
        return false;                           /* the link is dead: no answer, no manager */
    };
    h.park = [&](const mp::ParkWork&) { parks++; return mp::ParkDone{}; };
    mp::Agent a(config(t), h);
    a.account_now();

    mp::ClaimResult r = a.claim_sync(1 * GiB, "a KV chunk", 1000);
    CHECK(!r.granted);
    CHECK(has(r.why, "manager link"));
    CHECK_EQ(asked, 1);

    /* It gave 2 GiB of its own back (the free chunks shrank): that much is still its own. */
    for (auto& it : snap.items)
        if (it.key == "kv/free_chunks") it.e.bytes = it.e.vram_bytes = 5 * GiB;
    CHECK_EQ(total_vram(snap), held - 2 * GiB);
    a.account_now();
    r = a.claim_sync(1 * GiB, "a KV chunk", 1000);
    CHECK(r.granted);
    CHECK(has(r.why, "manager link"));
    r = a.claim_sync(2 * GiB, "a KV chunk", 1000);
    CHECK(r.granted);
    r = a.claim_sync(2 * GiB + 2 * MiB, "a KV chunk", 1000);
    CHECK(!r.granted);
    CHECK_EQ(r.shortfall, (int64_t)(2 * MiB));
    r = a.claim_sync(12 * GiB, "the startup", 1000);
    CHECK(!r.granted);
    /* Nobody was ordered to park or exit: an engine has no way to order another any more. */
    CHECK_EQ(parks, 0);
}

/* Guard (passes before the fix too): a hand-started engine, with no manager hook at all, is a
 * single engine and is granted (MANAGER.md §14). */
TEST(a_hand_started_engine_with_no_manager_hook_is_granted_as_a_single_engine) {
    Tree t;
    t.card(32 * GiB, 20 * GiB);
    t.process(100, "5000");
    mp::Snapshot snap = swift_like(1, 2);
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    mp::Agent a(config(t), h);
    a.account_now();
    CHECK(a.claim_sync(1 * GiB, "a KV chunk", 1000).granted);
}

/* docs/MANAGER.md §14: an engine started by hand (no control socket) is a single engine. Its
 * budget is the card as it found it; it claims from nobody, parks for nobody, and holds no
 * pressure policy of its own. That is a mode of the executor, never a second arbiter: there is no
 * board for it to join and no peer it could order. */
TEST(a_hand_started_engine_runs_alone_it_parks_for_nobody_and_reads_no_pressure) {
    Tree t;
    t.card(32 * GiB, 31 * GiB + 900 * MiB);            /* a card as good as full */
    t.process(100, "5000");
    mp::Snapshot snap = swift_like(1, 2);
    int parks = 0, exits = 0;
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    h.park = [&](const mp::ParkWork&) { ++parks; return mp::ParkDone{}; };
    h.exit = [&] { ++exits; };
    mp::Agent a(config(t), h);
    a.set_ready();
    a.account_now();
    a.probe_now();
    std::atomic<bool> stop{false};
    std::thread loop([&] { while (!stop.load()) { a.jobs().run(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });

    /* It parks for nobody: an order has no manager behind it, so it is refused and nothing runs. */
    std::string reply;
    CHECK_EQ(a.order("park", R"({"order_id":"o-1","claim_id":"c-1","model":"krea2","items":[{"kind":"slack"},{"kind":"kv_idle","bytes":1073741824}]})", &reply), 409);
    CHECK_EQ(Json::parse(reply).value("reason", std::string()), std::string("no_manager"));
    CHECK_EQ(a.order("exit", R"({"order_id":"o-2","claim_id":"c-1","model":"krea2"})", &reply), 409);
    CHECK_EQ(Json::parse(reply).value("reason", std::string()), std::string("no_manager"));
    stop.store(true);
    loop.join();
    CHECK_EQ(parks, 0);
    CHECK_EQ(exits, 0);
    CHECK(!a.exiting());

    /* It claims from nobody: its own claim is granted at once, with no round and nothing freed by
     * anyone, whatever the card shows. */
    const mp::ClaimResult c = a.claim_sync(4 * GiB, "a KV chunk", 1000);
    CHECK(c.granted);
    CHECK_EQ(c.rounds, 0);
    CHECK_EQ(c.exits, 0);
    CHECK_EQ(c.freed, (int64_t)0);
    CHECK(c.waited_ms < 500);

    /* It holds no pressure policy: the level is the manager's to say, and nobody says it. */
    CHECK(a.vram_level() == mp::Level::None);
    const Json r = a.report_json();
    CHECK_EQ(r.value("arbiter", std::string("?")), std::string("none"));
    CHECK(!r.contains("board"));
    CHECK(r["claims"].empty());
    CHECK_EQ(r["tiers"]["vram"].value("level", std::string("?")), std::string("none"));
}

/* A managed engine (radiance manager started it: a control socket) carries out the manager's
 * orders and acts on the manager's pressure level. */
TEST(a_managed_engine_takes_orders_and_its_pressure_level_from_the_manager) {
    Tree t;
    t.card(32 * GiB, 20 * GiB);                        /* a card with room: the level is not read off it */
    t.process(100, "5000");
    mp::Snapshot snap = swift_like(1, 2);
    int parks = 0;
    mp::ParkWork last;
    std::vector<std::string> events;
    std::mutex em;
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    h.park = [&](const mp::ParkWork& w) { ++parks; last = w; mp::ParkDone d; d.decommitted = d.vram_freed = 1 * GiB; return d; };
    h.manager_event = [&](const std::string& l) { std::lock_guard<std::mutex> lk(em); events.push_back(l); };
    h.manager_claim = [&](const std::string&, int64_t, const std::string&, int64_t, bool, mp::ClaimResult* res) {
        res->granted = true;
        res->rounds = 1;
        res->freed = 2 * GiB;
        res->why = "1 round, 2.00 GiB given back, 0 exits";
        return true;
    };
    mp::AgentConfig c = config(t);
    c.executors = {"kv"};
    mp::Agent a(c, h);
    a.set_ready();
    a.account_now();
    std::atomic<bool> stop{false};
    std::thread loop([&] { while (!stop.load()) { a.jobs().run(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });

    CHECK(a.managed());
    CHECK(a.arbitrated());
    std::string reply;
    CHECK_EQ(a.order("park", R"({"order_id":"c-9-1/0","claim_id":"c-9-1","model":"krea2","engine_epoch":0,"deadline_ms":1500,"items":[{"kind":"slack","bytes":1073741824}]})", &reply), 200);
    stop.store(true);
    loop.join();
    CHECK_EQ(parks, 1);
    CHECK_EQ(last.slack_bytes, 1 * GiB);
    CHECK_EQ(last.deadline_ms, (int64_t)1500);         /* the order's deadline is the manager's */
    CHECK_EQ(Json::parse(reply)["vram_freed"].get<int64_t>(), 1 * GiB);

    /* Its claim is the manager's to decide. */
    const mp::ClaimResult cr = a.claim_sync(4 * GiB, "a KV chunk", 1000);
    CHECK(cr.granted);
    CHECK_EQ(cr.rounds, 1);
    CHECK_EQ(cr.freed, 2 * GiB);

    /* The level is the manager's word, whatever the card shows. */
    CHECK(a.vram_level() == mp::Level::None);
    a.set_vram_level(mp::Level::High);
    CHECK(a.vram_level() == mp::Level::High);
    const Json r = a.report_json();
    CHECK_EQ(r["arbiter"].get<std::string>(), std::string("manager"));
    CHECK(r["managed"].get<bool>());
    CHECK_EQ(r["tiers"]["vram"]["level"].get<std::string>(), std::string("high"));
    CHECK(has(a.metrics(), "rad_mem_pressure_level{model_name=\"radiance-swift\",engine=\"0\",tier=\"vram\"} 2\n"));
    CHECK(mp::level_from("critical") == mp::Level::Critical);
    CHECK(mp::level_from("nonsense") == mp::Level::None);

    /* Its extents go to the manager when it publishes. */
    a.publish_tick();
    std::lock_guard<std::mutex> lk(em);
    REQUIRE(!events.empty());
    CHECK(events.back().rfind("EVENT extents {", 0) == 0);
}

/* Orders as the manager sends them (docs/MEMORY_PRESSURE.md §5.4): idempotent by order_id, refused
 * when planned over an older epoch, an exit refused while requests wait, and nothing after an
 * accepted exit. (Ported from the board's arbiter tests: the engine's side of an order is the same
 * whoever sends it.) */
TEST(orders_are_idempotent_by_id_and_stale_epochs_and_active_exits_are_refused) {
    Tree t;
    t.card(32 * GiB, 20 * GiB);
    t.process(100, "5000");
    mp::Snapshot snap;
    snap.items.push_back(item("kv/aaaa", "kv", mp::Class::KvIdle, 2 * GiB));
    std::atomic<int> parks{0};
    std::atomic<int64_t> waiting{0};
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    h.load = [&] { return mp::Load{0, waiting.load()}; };
    h.park = [&](const mp::ParkWork& w) { ++parks; mp::ParkDone d; d.kv_bytes = d.vram_freed = std::min<int64_t>(w.kv_bytes, 2 * GiB); return d; };
    h.try_exit = [&] { return waiting.load() == 0; };
    h.manager_event = [](const std::string&) {};
    mp::AgentConfig c = config(t);
    c.executors = {"kv"};
    mp::Agent a(c, h);
    std::atomic<bool> stop{false};
    std::thread loop([&] { while (!stop.load()) { a.jobs().run(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });
    a.account_now();
    a.set_ready();
    const std::string park = Json{{"order_id", "c-9-1/0"}, {"claim_id", "c-9-1"}, {"engine_epoch", 0},
                                  {"items", Json::array({Json{{"kind", "kv_idle"}, {"bytes", GiB}, {"older_than_ns", 5}}})}}.dump();
    std::string r1, r2, r3;
    CHECK_EQ(a.order("park", park, &r1), 200);
    CHECK_EQ(a.order("park", park, &r2), 200);
    CHECK_EQ(r1, r2);                     /* the stored reply, not a second park */
    CHECK_EQ(parks.load(), 1);
    CHECK_EQ(a.engine_epoch(), (uint64_t)1);
    /* Planned over the report before that park: stale. */
    const std::string stale = Json{{"order_id", "c-9-2/0"}, {"engine_epoch", 0},
                                   {"items", Json::array({Json{{"kind", "slack"}}})}}.dump();
    CHECK_EQ(a.order("park", stale, &r3), 409);
    CHECK(has(r3, "stale_epoch"));
    /* An item this engine has no executor for is refused inside a 200, and nothing runs. */
    const std::string weights = Json{{"order_id", "c-9-3/0"}, {"engine_epoch", 1},
                                     {"items", Json::array({Json{{"kind", "weights_tail"}, {"bytes", GiB}},
                                                            Json{{"kind", "arena"}, {"bytes", 1}}})}}.dump();
    std::string r4;
    CHECK_EQ(a.order("park", weights, &r4), 200);
    CHECK(has(r4, "unsupported"));
    CHECK_EQ(parks.load(), 1);
    /* An exit while a request waits: 409 active, and the engine keeps serving. */
    waiting.store(1);
    std::string r5;
    CHECK_EQ(a.order("exit", Json{{"order_id", "c-9-4/0"}}.dump(), &r5), 409);
    CHECK(has(r5, "\"active\""));
    CHECK(!a.exiting());
    waiting.store(0);
    std::string r6;
    CHECK_EQ(a.order("exit", Json{{"order_id", "c-9-5/0"}}.dump(), &r6), 200);
    CHECK(a.exiting());
    std::string r7;
    CHECK_EQ(a.order("park", Json{{"order_id", "c-9-6/0"}}.dump(), &r7), 410);
    std::string r8;
    CHECK_EQ(a.order("park", "[1,2]", &r8), 400);
    stop.store(true);
    loop.join();
}

/* A generator is never paused mid-render (§7): a park order against a busy one is refused whole. */
TEST(a_busy_image_engine_answers_park_orders_409_active) {
    Tree t;
    t.card(32 * GiB, 20 * GiB);
    t.process(100, "5000");
    mp::Snapshot snap;
    snap.items.push_back(item("arena", "arena", mp::Class::Slack, 4 * GiB));
    snap.items.back().e.slack = mp::SlackKind::Arena;
    std::atomic<int> parks{0};
    std::atomic<int64_t> admitted{0};
    mp::ParkWork last;
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    h.load = [&] { return mp::Load{admitted.load(), 0}; };
    h.park = [&](const mp::ParkWork& w) { ++parks; last = w; return mp::ParkDone{}; };
    h.manager_event = [](const std::string&) {};
    mp::AgentConfig c = config(t);
    c.model = "kroma";
    c.kind = "image";
    c.executors = {"arena", "cond", "weights"};
    mp::Agent a(c, h);
    std::atomic<bool> stop{false};
    std::thread loop([&] { while (!stop.load()) { a.jobs().run(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });
    a.account_now();
    a.set_ready();
    admitted.store(1);
    std::string reply;
    CHECK_EQ(a.order("park", R"({"order_id":"a","items":[{"kind":"arena","bytes":1}]})", &reply), 409);
    CHECK(has(reply, "active"));
    CHECK_EQ(parks.load(), 0);
    admitted.store(0);
    CHECK_EQ(a.order("park", R"({"order_id":"b","items":[{"kind":"arena","bytes":1},{"kind":"cond"}]})", &reply), 200);
    stop.store(true);
    loop.join();
    CHECK_EQ(parks.load(), 1);
    CHECK_EQ(last.arena_bytes, (int64_t)1);
    CHECK_EQ(last.cond_bytes, INT64_MAX);
}

/* docs/MEMORY_PRESSURE.md §10.2 (audit C37): every memory series moves when its event happens. The
 * executors count the events (the KV executor's parks, restores and drops by reason, the weights
 * executor's, the regions'); the agent turns the counts into the series, and counts its own
 * refusals. rad_mem_dropped_bytes_total is the one to alert on: it is there at zero before any
 * drop, for every known reason. */
TEST(each_memory_metric_moves_when_its_event_happens) {
    Tree t;
    t.card(32 * GiB, 20 * GiB);
    t.process(100, "5000");
    mp::Snapshot snap = swift_like(1, 2);
    snap.exec = Json{{"parks", 0}, {"park_entries", 0}, {"park_bytes", 0}, {"restores", 0}, {"restore_bytes", 0},
                     {"restore_calls", 0}, {"restore_ms_total", 0.0}, {"drop_entries", 0}, {"drop_bytes", 0},
                     {"drops_by_reason", Json::object()}, {"decommits", 0}, {"decommit_bytes", 0}};
    snap.weights = Json{{"groups", 4}, {"resident", 4}, {"parked", Json::array()}, {"parks", 0}, {"park_bytes", 0},
                        {"park_groups", 0}, {"restores", 0}, {"restore_bytes", 0}, {"restore_groups", 0}, {"restore_ms_total", 0.0}};
    snap.regions = Json{{"arena", {{"parks", 0}, {"park_bytes", 0}}}, {"cond", {{"parks", 0}, {"park_bytes", 0}}},
                        {"restores", 0}};
    bool grant = true;
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    h.park = [&](const mp::ParkWork&) { return mp::ParkDone{}; };
    h.manager_event = [](const std::string&) {};
    h.manager_claim = [&](const std::string&, int64_t, const std::string&, int64_t, bool, mp::ClaimResult* res) {
        res->granted = grant;
        res->why = grant ? "the headroom covered it" : "no memory within 1 s";
        return true;
    };
    mp::AgentConfig c = config(t);
    c.executors = {"kv", "weights"};
    mp::Agent a(c, h);
    std::atomic<bool> stop{false};
    std::thread loop([&] { while (!stop.load()) { a.jobs().run(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });
    a.account_now();
    a.set_ready();
    const std::string L = "model_name=\"radiance-swift\",engine=\"0\",";
    auto value = [&](const std::string& series) -> double {
        const std::string m = a.metrics(), key = series + " ";
        const size_t at = m.find("\n" + key);
        if (at == std::string::npos) return -1e300;
        return std::strtod(m.c_str() + at + 1 + key.size(), nullptr);
    };
    const std::string moved_kv_park = "rad_mem_moved_bytes_total{" + L + "class=\"kv_idle\",direction=\"park\"}";
    const std::string moved_kv_restore = "rad_mem_moved_bytes_total{" + L + "class=\"kv_idle\",direction=\"restore\"}";
    const std::string moved_w_park = "rad_mem_moved_bytes_total{" + L + "class=\"weights\",direction=\"park\"}";
    const std::string moved_w_restore = "rad_mem_moved_bytes_total{" + L + "class=\"weights\",direction=\"restore\"}";
    const std::string moved_slack = "rad_mem_moved_bytes_total{" + L + "class=\"slack\",direction=\"park\"}";
    const std::string tr_kv_park = "rad_mem_transitions_total{" + L + "class=\"kv_idle\",from=\"resident\",to=\"parked_host\",reason=\"park\"}";
    const std::string tr_kv_restore = "rad_mem_transitions_total{" + L + "class=\"kv_idle\",from=\"parked_host\",to=\"resident\",reason=\"restore\"}";
    const std::string tr_kv_drop = "rad_mem_transitions_total{" + L + "class=\"kv_idle\",from=\"resident\",to=\"dropped\",reason=\"host_full\"}";
    const std::string tr_w_park = "rad_mem_transitions_total{" + L + "class=\"weights\",from=\"resident\",to=\"absent\",reason=\"park\"}";
    const std::string tr_w_restore = "rad_mem_transitions_total{" + L + "class=\"weights\",from=\"absent\",to=\"resident\",reason=\"restore\"}";
    const std::string dropped_full = "rad_mem_dropped_bytes_total{" + L + "class=\"kv_idle\",reason=\"host_full\"}";
    const std::string dropped_corrupt = "rad_mem_dropped_bytes_total{" + L + "class=\"kv_idle\",reason=\"corrupt\"}";
    const std::string rs_kv_sum = "rad_mem_restore_seconds_sum{" + L + "class=\"kv_idle\"}";
    const std::string rs_kv_n = "rad_mem_restore_seconds_count{" + L + "class=\"kv_idle\"}";
    const std::string rs_w_sum = "rad_mem_restore_seconds_sum{" + L + "class=\"weights\"}";
    const std::string rs_w_n = "rad_mem_restore_seconds_count{" + L + "class=\"weights\"}";
    const std::string ref_stale = "rad_mem_refused_total{" + L + "reason=\"stale_epoch\"}";
    const std::string ref_claim = "rad_mem_refused_total{" + L + "reason=\"claim\"}";
    const std::string ref_active = "rad_mem_refused_total{" + L + "reason=\"active\"}";

    /* Before any event: every series is there, at zero. */
    for (const std::string& s : {moved_kv_park, moved_kv_restore, moved_w_park, moved_w_restore, moved_slack, tr_kv_park, tr_kv_restore,
                                 tr_w_park, tr_w_restore, dropped_full, dropped_corrupt, rs_kv_sum, rs_kv_n, rs_w_sum, rs_w_n,
                                 ref_stale, ref_claim, ref_active}) {
        if (value(s) != 0.0) std::fprintf(stderr, "    %s is not there at zero\n", s.c_str());
        CHECK_EQ(value(s), 0.0);
    }
    for (const char* n : {"rad_mem_transitions_total", "rad_mem_moved_bytes_total", "rad_mem_dropped_bytes_total",
                          "rad_mem_restore_seconds", "rad_mem_refused_total"})
        CHECK(has(a.metrics(), std::string("# TYPE ") + n + " "));
    CHECK_EQ(a.report_json()["counters"]["parks"].get<int64_t>(), (int64_t)0);

    /* A KV park of two conversations (3 GiB), and 1 GiB of free chunks decommitted. */
    snap.exec["parks"] = 1; snap.exec["park_entries"] = 2; snap.exec["park_bytes"] = 3 * GiB;
    snap.exec["decommits"] = 1; snap.exec["decommit_bytes"] = 1 * GiB;
    a.account_now();
    CHECK_EQ(value(moved_kv_park), (double)(3 * GiB));
    CHECK_EQ(value(tr_kv_park), 2.0);
    CHECK_EQ(value(moved_slack), (double)(1 * GiB));
    CHECK_EQ(value(moved_kv_restore), 0.0);
    /* One of them restored, in 250 ms. */
    snap.exec["restores"] = 1; snap.exec["restore_bytes"] = 2 * GiB; snap.exec["restore_calls"] = 1; snap.exec["restore_ms_total"] = 250.0;
    a.account_now();
    CHECK_EQ(value(moved_kv_restore), (double)(2 * GiB));
    CHECK_EQ(value(tr_kv_restore), 1.0);
    CHECK_EQ(value(rs_kv_sum), 0.25);
    CHECK_EQ(value(rs_kv_n), 1.0);
    /* A conversation dropped because the host store was full: the series to alert on moves. */
    snap.exec["drop_entries"] = 1; snap.exec["drop_bytes"] = 512 * MiB;
    snap.exec["drops_by_reason"] = Json{{"host_full", {{"entries", 1}, {"bytes", 512 * MiB}, {"events", 1}}}};
    a.account_now();
    CHECK_EQ(value(dropped_full), (double)(512 * MiB));
    CHECK_EQ(value(tr_kv_drop), 1.0);
    CHECK_EQ(value(dropped_corrupt), 0.0);
    /* Layers parked (2 groups, 4 GiB) and restored in 1.2 s. */
    snap.weights["parks"] = 1; snap.weights["park_bytes"] = 4 * GiB; snap.weights["park_groups"] = 2;
    a.account_now();
    CHECK_EQ(value(moved_w_park), (double)(4 * GiB));
    CHECK_EQ(value(tr_w_park), 2.0);
    snap.weights["restores"] = 1; snap.weights["restore_bytes"] = 4 * GiB; snap.weights["restore_groups"] = 2;
    snap.weights["restore_ms_total"] = 1200.0;
    a.account_now();
    CHECK_EQ(value(moved_w_restore), (double)(4 * GiB));
    CHECK_EQ(value(tr_w_restore), 2.0);
    CHECK_EQ(value(rs_w_sum), 1.2);
    CHECK_EQ(value(rs_w_n), 1.0);
    /* The report's parks count every executor's (it read the KV executor's alone: 0 on an image
     * engine whose layers had parked ten times). */
    CHECK_EQ(a.report_json()["counters"]["parks"].get<int64_t>(), (int64_t)2);
    CHECK_EQ(a.report_json()["counters"]["restores"].get<int64_t>(), (int64_t)2);

    /* Refusals: an order over a stale epoch, and a claim the manager refuses. */
    std::string reply;
    CHECK_EQ(a.order("park", R"({"order_id":"x/1","engine_epoch":7,"items":[{"kind":"slack"}]})", &reply), 409);
    CHECK_EQ(value(ref_stale), 1.0);
    CHECK_EQ(value(ref_claim), 0.0);
    grant = false;
    CHECK(!a.claim_sync(1 * GiB, "a KV chunk", 1000).granted);
    CHECK_EQ(value(ref_claim), 1.0);
    CHECK_EQ(value(ref_active), 0.0);
    stop.store(true);
    loop.join();
}

/* The engine's half of the manager's extent table (audit E56): the engine pushes its whole table
 * as one EVENT extents when it has changed since the last push, at most every --mem-publish-ms,
 * and says nothing while it is unchanged (a keep-alive goes out after 5 s). The table itself is
 * the last accounting pass's (--mem-account-ms, or at once for a report): an event is as fresh as
 * that, which is why the manager's arbiter reads a report at plan time. */
TEST(the_extents_event_is_the_whole_table_pushed_when_it_changed) {
    Tree t;
    t.card(32 * GiB, 20 * GiB);
    t.process(100, "5000");
    mp::Snapshot snap = swift_like(0, 0);
    std::vector<std::string> events;
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    h.manager_event = [&](const std::string& l) { events.push_back(l); };
    mp::AgentConfig c = config(t);
    c.publish_ms = 1;
    mp::Agent a(c, h);
    a.account_now();
    a.set_ready();
    a.publish_tick();
    REQUIRE_EQ(events.size(), (size_t)1);
    const Json e0 = Json::parse(events[0].substr(events[0].find('{')));
    CHECK_EQ(e0["extents"].size(), snap.items.size());        /* the whole table, parkable or not */
    CHECK_EQ(e0["committed"].get<int64_t>(), total_vram(snap));
    /* Unchanged: nothing more, however often the tick runs. */
    for (int k = 0; k < 5; ++k) {
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        a.publish_tick();
    }
    CHECK_EQ(events.size(), (size_t)1);
    /* A conversation leaves the card: not pushed before the next accounting pass sees it... */
    for (auto& it : snap.items)
        if (it.key == "kv/aaaa") it.e.vram_bytes = 0;
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    a.publish_tick();
    CHECK_EQ(events.size(), (size_t)1);
    /* ...and pushed whole at the tick after it. */
    a.account_now();
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    a.publish_tick();
    REQUIRE_EQ(events.size(), (size_t)2);
    const Json e1 = Json::parse(events[1].substr(events[1].find('{')));
    CHECK_EQ(e1["extents"].size(), snap.items.size());
    CHECK_EQ(e1["committed"].get<int64_t>(), total_vram(snap));
    CHECK_EQ(e0["committed"].get<int64_t>() - e1["committed"].get<int64_t>(), 3 * GiB);
}

RAD_TEST_MAIN()

TEST(restore_claims_follow_http_demand_while_startup_claims_remain_independent) {
    Tree t; t.card(32 * GiB, 20 * GiB); t.process(100, "5000");
    std::atomic<int> independent{0}, request_owned{0};
    mp::AgentHooks h;
    h.account = [] { return swift_like(1, 2); };
    h.manager_event = [](const std::string&) {};
    h.manager_claim = [&](const std::string&, int64_t, const std::string&, int64_t,
                          bool request_bound, mp::ClaimResult* out) {
        if (request_bound) ++request_owned; else ++independent;
        out->granted = !request_bound;
        out->why = request_bound ? "request_cancelled: no live request" : "startup";
        return true;
    };
    mp::Agent a(config(t), h);
    CHECK(a.claim_sync(GiB, "startup", 1000).granted);
    REQUIRE(a.claim_restore(GiB, "restore"));
    mp::ClaimResult result;
    const auto until = std::chrono::steady_clock::now()+std::chrono::seconds(1);
    while (!a.restore_claim(&result)) {
        REQUIRE(std::chrono::steady_clock::now()<until);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(!result.granted);
    CHECK_EQ(independent.load(),1); CHECK_EQ(request_owned.load(),1);
}
