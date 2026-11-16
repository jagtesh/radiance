/* mempress_agent_test.cpp -- Stage 2 of the memory pressure manager (docs/MEMORY_PRESSURE.md §13):
 * the loop-thread job queue (core/mempress/exec.h), the pinned-host ledger (hostbudget.h) and the
 * agent (agent.h): extent registration, the /admin/mem report's schema (§10.1), its accounting
 * against fake sysfs and fdinfo trees, the metrics (§10.2) and the shadow plans. No device. */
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
    c.params = mp::policy_params(Config{});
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
    CHECK(r["shadow"].get<bool>());
    CHECK(!r.contains("stale"));
    CHECK_EQ(r["model"].get<std::string>(), std::string("radiance-swift"));
    CHECK_EQ(r["token"].get<std::string>(), std::string("100-5000"));
    const Json& v = r["tiers"]["vram"];
    for (const char* k : {"capacity", "free", "reserve", "claims", "headroom", "level", "self"}) CHECK(v.contains(k));
    for (const char* k : {"committed", "working", "slack", "kv_idle", "cond", "weights", "va_reserved", "unaccounted"})
        CHECK(v["self"].contains(k));
    for (const char* k : {"available", "reserve", "level", "self"}) CHECK(r["tiers"]["host"].contains(k));
    for (const char* k : {"pinned", "floor", "store"}) CHECK(r["tiers"]["host"]["self"].contains(k));
    for (const char* k : {"kv", "snapshot", "weights", "delta"}) CHECK(r["tiers"]["host"]["self"]["store"].contains(k));
    CHECK(r["tiers"]["shm"].contains("free"));
    for (const char* k : {"free", "reserve", "level", "self"}) CHECK(r["tiers"]["disk"].contains(k));
    CHECK(r["tiers"]["disk"]["self"].contains("spill"));
    for (const char* k : {"groups", "resident", "parked"}) CHECK(r["weights"].contains(k));
    for (const char* k : {"total", "committed", "free"}) CHECK(r["kv"]["chunks"].contains(k));
    for (const char* k : {"parks", "restores", "spills", "drops", "park_bytes", "restore_bytes", "restore_ms_p50",
                          "restore_ms_p99", "claims", "claim_wait_ms_p99", "refused", "exits_ordered"})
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

TEST(metrics_name_the_shadow_mode_series_with_the_model_label) {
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
                          "rad_mem_shadow_plans_total", "rad_mem_host_pinned_bytes"})
        CHECK(has(m, std::string("# TYPE ") + n + " "));
    CHECK(has(m, "rad_mem_tier_free_bytes{model_name=\"radiance-swift\",engine=\"0\",tier=\"vram\"} 2147483648\n"));
    CHECK(has(m, "rad_mem_extent_bytes{model_name=\"radiance-swift\",engine=\"0\",class=\"kv_idle\",state=\"resident\"} 5368709120\n"));
    CHECK(has(m, "rad_mem_model_state{model_name=\"radiance-swift\",engine=\"0\",state=\"warm\"} 1\n"));
}

TEST(shadow_plan_takes_slack_then_the_oldest_idle_kv_and_names_what_gpulease_did) {
    Tree t;
    /* 31 GiB used of 32: an image engine asking 9 GiB needs about 8.25 GiB plus slack. */
    t.card(32 * GiB, 31 * GiB);
    t.process(100, "5000");
    t.process(300, "7000");
    mp::Snapshot snap = swift_like(1000, 2000);
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    /* A resident, idle image engine on the card answers /admin/mem with its arena as slack. */
    h.peers = [] {
        mp::Peer self{"radiance-swift", "text", 18510, 100, 0};
        mp::Peer img{"krea2", "image", 18520, 300, 24000 * MiB};
        return std::vector<mp::Peer>{self, img};
    };
    std::vector<int> asked;
    h.fetch = [&](int port, int64_t, std::string* body) {
        asked.push_back(port);
        mp::Extent arena;
        arena.id = 2; arena.cls = mp::Class::Slack; arena.state = mp::State::Resident; arena.tier = mp::Tier::Vram;
        arena.vram_bytes = arena.bytes = 4 * GiB; arena.slack = mp::SlackKind::Arena;
        *body = Json{{"model", "krea2"}, {"in_flight", 0}, {"last_active_ns", 5},
                     {"extents", Json::array({mp::Agent::extent_json(arena)})}}.dump();
        return true;
    };
    mp::Agent a(config(t), h);
    a.account_now();
    a.shadow({"a GpuLease admission", 9 * GiB, "resize the KV cache from 13.00 GiB to 4.00 GiB"});
    std::string log;
    log = stderr_of([&] { CHECK_EQ(a.drain_shadow(), 1); });
    CHECK(asked == (std::vector<int>{18520}));      /* never itself */
    CHECK_EQ(a.shadow_plans(), (int64_t)1);
    CHECK(has(log, "mem: shadow: a GpuLease admission takes 9.00 GiB"));
    CHECK(has(log, "GpuLease instead: resize the KV cache"));
    const Json s = a.last_shadow();
    const Json& plan = s["plan"];
    CHECK(plan["shortfall"].get<int64_t>() == 0);
    const auto& items = plan["items"];
    REQUIRE_EQ(items.size(), (size_t)2);
    /* Rung 0a first: the slack of engines other than the demander, largest first with the
     * best-fit tail: Swift's free KV chunks (7 GiB), then krea2's arena (4 GiB) covers the rest. */
    CHECK_EQ(items[0]["rung"].get<std::string>(), std::string("0a"));
    int64_t slack = 0;
    bool kv_idle = false;
    for (const auto& it : items) {
        if (it["class"] == "slack") slack += it["bytes"].get<int64_t>();
        if (it["class"] == "kv_idle") kv_idle = true;
    }
    CHECK_EQ(slack, 11 * GiB);
    CHECK_EQ(items[1]["engine"].get<std::string>(), std::string("krea2"));
    CHECK(!kv_idle);                       /* slack covered it: no conversation is touched */
    CHECK_EQ(plan["engines"].get<int>(), 2);

    /* A bigger demand reaches the idle conversations, the oldest first. */
    a.shadow({"a GpuLease admission", 20 * GiB, "x"});
    (void)stderr_of([&] { a.drain_shadow(); });
    const Json s2 = a.last_shadow();
    std::vector<int64_t> kv;
    for (const auto& it : s2["plan"]["items"]) if (it["class"] == "kv_idle") kv.push_back(it["bytes"].get<int64_t>());
    REQUIRE(!kv.empty());
    CHECK_EQ(kv[0], 3 * GiB);              /* conversation aaaa, idle longest */

    /* Growth: nothing would move. */
    a.shadow({"a GpuLease reconcile", -2 * GiB, "resize the KV cache from 4.00 GiB to 6.00 GiB"});
    log = stderr_of([&] { a.drain_shadow(); });
    CHECK(has(log, "the manager would move nothing"));
    CHECK_EQ(a.shadow_plans(), (int64_t)3);
}

TEST(a_peer_that_does_not_answer_is_planned_as_active) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);
    t.process(100, "5000");
    mp::Snapshot snap = swift_like(1, 2);
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    h.peers = [] { return std::vector<mp::Peer>{{"qwen-edit", "image", 18530, 400, 0}}; };
    h.fetch = [](int, int64_t, std::string*) { return false; };
    mp::Agent a(config(t), h);
    a.account_now();
    a.shadow({"a GpuLease admission", 4 * GiB, "x"});
    const std::string log = stderr_of([&] { a.drain_shadow(); });
    CHECK(has(log, "qwen-edit did not answer /admin/mem (treated as active)"));
    CHECK_EQ(a.last_shadow()["plan"]["shortfall"].get<int64_t>(), (int64_t)0);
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
    int asked = 0, posts = 0, parks = 0;
    mp::AgentHooks h;
    h.account = [&] { return snap; };
    h.manager_claim = [&](const std::string&, int64_t, const std::string&, int64_t, mp::ClaimResult*) {
        asked++;
        return false;                           /* the link is dead: no answer, no manager */
    };
    h.post = [&](int, const std::string&, const std::string&, int64_t, int*, std::string*) { posts++; return false; };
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
    CHECK_EQ(posts, 0);                         /* nobody was ordered to park or exit */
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

RAD_TEST_MAIN()
