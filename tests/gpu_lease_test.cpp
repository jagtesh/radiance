/* gpu_lease_test.cpp -- the cross-process GPU lease ledger (core/mem/gpu_lease.h), against a fake
 * card, a fake process table and a recorded memory-control endpoint. No device and no engine. */
#include "mem/gpu_lease.h"
#include "rad_test.h"

#include <unistd.h>

#include <filesystem>
#include <fstream>

using namespace rad;
using Json = GpuLease::Json;
namespace fs = std::filesystem;

namespace {
constexpr int64_t MIB = 1024 * 1024;

struct World {
    fs::path root;
    std::vector<Json> calls;                     /* every non-empty body sent to the text engine */
    Json status = {{"supported", true}, {"kv_committed_bytes", 14268 * MIB}, {"kv_max_bytes", 14268 * MIB},
                   {"context_limit", 262144}, {"max_sequences", 12}, {"kv_min_bytes", 310 * MIB}};
    std::function<Json(const Json&)> answer;     /* overrides the default success */

    World() {
        std::string t = (fs::temp_directory_path() / "rad-lease-XXXXXX").string();
        if (!mkdtemp(t.data())) throw std::runtime_error("cannot make " + t);
        root = t;
        fs::create_directories(root / "device");
        fs::create_directories(root / "proc");
        vram(32768, 16000);
        Json policy = {{"device", (root / "device").string()}, {"state_directory", (root / "state").string()},
                       {"safety_mib", 512}, {"minimum_kv_mib", 1024}, {"admission_timeout_seconds", 1},
                       {"minimum_context_tokens", 32768}};
        std::ofstream(root / "policy.json") << policy.dump();
    }
    ~World() { std::error_code ec; fs::remove_all(root, ec); }
    void vram(int64_t total_mib, int64_t used_mib) {
        std::ofstream(root / "device/mem_info_vram_total") << total_mib * MIB;
        std::ofstream(root / "device/mem_info_vram_used") << used_mib * MIB;
    }
    /* A live process: /proc/<pid>/stat whose field 22 is `start`. */
    void process(int64_t pid, const std::string& start) {
        fs::create_directories(root / "proc" / std::to_string(pid) / "fdinfo");
        std::ofstream(root / "proc" / std::to_string(pid) / "stat")
            << pid << " (radi ance) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 " << start << " 0 0\n";
    }
    void kill(int64_t pid) { std::error_code ec; fs::remove_all(root / "proc" / std::to_string(pid), ec); }
    /* `shared_mib` of it reported as drm-shared-vram, as amdgpu reports a VMem pool. */
    void resident(int64_t pid, int64_t mib, const std::string& client = "7", int64_t shared_mib = 0) {
        std::ofstream(root / "proc" / std::to_string(pid) / "fdinfo" / "3")
            << "drm-pdev:\tdevice\ndrm-client-id:\t" << client << "\ndrm-resident-vram:\t" << mib * 1024
            << " KiB\ndrm-shared-vram:\t" << shared_mib * 1024 << " KiB\n";
    }
    GpuLease lease(int64_t pid, int64_t peak_mib, int port = 1234) {
        process(pid, std::to_string(1000 + pid));
        GpuLease g;
        g.proc_root = (root / "proc").string();
        g.self_pid = pid;
        g.poll_ms = 5;
        g.free_wait_ms = 50;
        g.remote = [this](int, const std::string& body) { return call(body); };
        GpuLeaseOptions o;
        o.policy_path = (root / "policy.json").string();
        o.peak_mib = peak_mib;
        o.model = peak_mib ? "image" : "swift";
        o.port = port;
        std::string err;
        CHECK(g.open(o, &err));
        return g;
    }
    Json call(const std::string& body) {
        if (body.empty()) return status;
        const Json request = Json::parse(body);
        calls.push_back(request);
        if (answer) return answer(request);
        Json out = status;
        if (request.contains("kv_budget_mib")) {
            out["kv_committed_bytes"] = request["kv_budget_mib"].get<int64_t>() * MIB;
            status["kv_committed_bytes"] = out["kv_committed_bytes"];
        }
        return out;
    }
    GpuLease::Control self() { return [this](const std::string& body) { return call(body); }; }
    Json ledger() {
        std::ifstream f(root / "state/leases.json");
        return Json::parse(f);
    }
};
}  /* namespace */

TEST(text_then_image_shrinks_the_cache_and_a_dead_image_grows_it_back) {
    World w;
    std::string err; int64_t images = -1, extra = -1;
    GpuLease text = w.lease(100, 0);
    REQUIRE(text.acquire(&images, &extra, &err));
    CHECK_EQ(images, 0); CHECK_EQ(extra, 0);
    CHECK(!w.ledger()[0]["ready"].get<bool>());
    REQUIRE(text.ready(w.self(), false, &err));
    CHECK_EQ(w.ledger()[0]["max_kv_mib"].get<int64_t>(), 14268);
    CHECK_EQ(w.calls.back()["kv_budget_mib"].get<int64_t>(), 14268);

    w.calls.clear();
    GpuLease image = w.lease(200, 12288);
    REQUIRE(image.acquire(&images, &extra, &err));
    REQUIRE_EQ(w.calls.size(), 1u);
    CHECK_EQ(w.calls[0], (Json{{"kv_budget_mib", 1980}, {"evict_idle", true}, {"drain", true}, {"min_context_tokens", 32768}}));
    CHECK_EQ(w.ledger().size(), 2u);

    /* The text engine sees the new lease and re-applies the same budget, without draining. */
    w.calls.clear();
    REQUIRE(text.reconcile(w.self(), &err));
    REQUIRE_EQ(w.calls.size(), 1u);
    CHECK_EQ(w.calls[0]["kv_budget_mib"].get<int64_t>(), 1980);
    CHECK(!w.calls[0]["drain"].get<bool>());
    w.calls.clear();
    REQUIRE(text.reconcile(w.self(), &err));
    CHECK_EQ(w.calls.size(), 0u);                        /* nothing changed: no call */

    /* The image process is gone: its lease is pruned and the cache grows back. */
    w.kill(200);
    REQUIRE(text.reconcile(w.self(), &err));
    REQUIRE_EQ(w.calls.size(), 1u);
    CHECK_EQ(w.calls[0]["kv_budget_mib"].get<int64_t>(), 14268);
    CHECK(!w.calls[0]["evict_idle"].get<bool>());
    CHECK_EQ(w.ledger().size(), 1u);
}

TEST(growth_the_engine_refuses_is_retried_on_the_next_reconcile) {
    World w; std::string err; int64_t a, b;
    GpuLease text = w.lease(100, 0);
    REQUIRE(text.acquire(&a, &b, &err)); REQUIRE(text.ready(w.self(), false, &err));
    GpuLease image = w.lease(200, 5120);
    REQUIRE(image.acquire(&a, &b, &err));
    REQUIRE(text.reconcile(w.self(), &err));
    w.kill(200);
    w.answer = [](const Json& r) {
        return r.contains("kv_budget_mib") ? Json{{"http_status", 409}, {"error", "out of device memory"}} : Json{{"ok", true}};
    };
    CHECK(!text.reconcile(w.self(), &err));
    CHECK(err.find("out of device memory") != std::string::npos);
    w.answer = nullptr; w.calls.clear();
    REQUIRE(text.reconcile(w.self(), &err));
    CHECK_EQ(w.calls.back()["kv_budget_mib"].get<int64_t>(), 14268);
}

TEST(an_image_the_text_cache_cannot_make_room_for_is_refused_and_leaves_no_lease) {
    World w; std::string err; int64_t a, b;
    GpuLease text = w.lease(100, 0);
    REQUIRE(text.acquire(&a, &b, &err)); REQUIRE(text.ready(w.self(), false, &err));
    /* 14268 - 14000 = 268 MiB is below both the policy minimum and the engine's floor. */
    GpuLease big = w.lease(200, 14000);
    CHECK(!big.acquire(&a, &b, &err));
    CHECK(err.find("insufficient LLM cache: 268 MiB would remain and swift needs at least 1024 MiB") != std::string::npos);
    CHECK_EQ(w.ledger().size(), 1u);
    CHECK(!big.held());
    /* The engine's own floor wins when it is above the policy's. */
    w.status["kv_min_bytes"] = 2500 * MIB;
    GpuLease mid = w.lease(201, 12288);
    CHECK(!mid.acquire(&a, &b, &err));
    CHECK(err.find("needs at least 2500 MiB") != std::string::npos);
}

TEST(a_resize_the_engine_keeps_refusing_cancels_the_drain_and_reports_it) {
    World w; std::string err; int64_t a, b;
    GpuLease text = w.lease(100, 0);
    REQUIRE(text.acquire(&a, &b, &err)); REQUIRE(text.ready(w.self(), false, &err));
    w.calls.clear();
    w.answer = [](const Json& r) {
        return r.contains("kv_budget_mib") ? Json{{"http_status", 409}, {"error", "active request reservations prevent resize"}}
                                           : Json{{"ok", true}};
    };
    GpuLease image = w.lease(200, 5120);
    CHECK(!image.acquire(&a, &b, &err));
    CHECK(err.find("GPU budget admission refused: active request reservations prevent resize") != std::string::npos);
    /* Retried until the one-second policy timeout, then the drain is undone at the current context. */
    bool undone = false;
    for (const Json& c : w.calls)
        if (c.contains("max_context_tokens")) { undone = true; CHECK_EQ(c["max_context_tokens"].get<int64_t>(), 262144); CHECK(!c["drain"].get<bool>()); }
    CHECK(undone);
    CHECK(w.calls.size() > 3u);
    CHECK_EQ(w.ledger().size(), 1u);
}

TEST(image_admission_waits_for_the_driver_to_show_the_memory_free) {
    World w; std::string err; int64_t a, b;
    w.vram(32768, 30000);                         /* 2768 MiB free: not 5120 + 512 */
    GpuLease image = w.lease(200, 5120);
    CHECK(!image.acquire(&a, &b, &err));
    CHECK(err.find("insufficient free memory") != std::string::npos);
    /* What the image process already holds counts against its own envelope. */
    w.resident(200, 3000);
    REQUIRE(image.acquire(&a, &b, &err));
    CHECK(image.held());
}

TEST(images_without_a_text_engine_are_bounded_by_the_card) {
    World w; std::string err; int64_t a, b;
    w.vram(32768, 0);
    GpuLease one = w.lease(200, 16384), two = w.lease(201, 12288), three = w.lease(202, 5120);
    REQUIRE(one.acquire(&a, &b, &err));
    REQUIRE(two.acquire(&a, &b, &err));
    CHECK(!three.acquire(&a, &b, &err));           /* 16384 + 12288 + 5120 + 512 > 32768 */
    CHECK(err.find("exceed GPU capacity") != std::string::npos);
    w.kill(200);                                   /* its lease dies with it */
    REQUIRE(three.acquire(&a, &b, &err));
    CHECK_EQ(w.ledger().size(), 2u);
}

TEST(a_text_engine_started_beside_images_leaves_their_unallocated_reservation_free) {
    World w; std::string err; int64_t images, extra;
    w.vram(32768, 4000);
    GpuLease image = w.lease(200, 6656);
    REQUIRE(image.acquire(&images, &extra, &err));
    w.resident(200, 4000);
    GpuLease text = w.lease(100, 0);
    REQUIRE(text.acquire(&images, &extra, &err));
    CHECK_EQ(images, 6656);
    CHECK_EQ(extra, 2656);
    /* An image may not be admitted while the text engine is still starting. */
    GpuLease late = w.lease(201, 5120);
    CHECK(!late.acquire(&images, &extra, &err));
    CHECK(err.find("text engine is starting") != std::string::npos);
    /* Ready with a virtual range: the budget follows the change in image leases from the start. */
    w.status["kv_max_bytes"] = 13156 * MIB; w.status["kv_committed_bytes"] = 6500 * MIB;
    w.status["image_first_virtual_kv"] = true;
    REQUIRE(text.ready(w.self(), true, &err));
    CHECK_EQ(w.calls.back()["kv_budget_mib"].get<int64_t>(), 6500);
    w.kill(200);
    REQUIRE(text.reconcile(w.self(), &err));
    CHECK_EQ(w.calls.back()["kv_budget_mib"].get<int64_t>(), 13156);
    /* A second text engine is refused. */
    GpuLease other = w.lease(101, 0);
    CHECK(!other.acquire(&images, &extra, &err));
    CHECK(err.find("only one text model") != std::string::npos);
}

TEST(a_reused_pid_does_not_inherit_a_lease_and_abandon_removes_only_its_own) {
    World w; std::string err; int64_t a, b;
    w.vram(32768, 0);
    GpuLease one = w.lease(200, 5120), two = w.lease(201, 5120);
    REQUIRE(one.acquire(&a, &b, &err)); REQUIRE(two.acquire(&a, &b, &err));
    w.process(200, "999999");                       /* the pid lives on as another process */
    two.abandon();
    CHECK(!two.held());
    CHECK_EQ(w.ledger().size(), 0u);
    CHECK_EQ(GpuLease::process_identity(200, (w.root / "proc").string()), std::string("999999"));
}

TEST(shared_headroom_credits_live_clients_once_and_keeps_the_minimum) {
    World w;
    w.vram(32768, 9000);
    w.process(300, "1"); w.process(301, "2");
    w.resident(300, 4000, "11"); w.resident(301, 4000, "11");     /* one client seen twice */
    const std::string dev = (w.root / "device").string(), proc = (w.root / "proc").string();
    CHECK_EQ(GpuLease::shared_headroom(dev, 9648, 128, proc), 5648);
    w.resident(301, 6000, "12");
    CHECK_EQ(GpuLease::shared_headroom(dev, 9648, 128, proc), 648);    /* credited at most what is used */
    CHECK_EQ(GpuLease::shared_headroom(dev, 2000, 128, proc), 128);
}

/* amdgpu reports a VMem pool (an elastic KV cache, qwen's kv_cond) under drm-shared-vram. The
 * lease credits a live client with all it holds, shared included (docs/MEMORY_PRESSURE_STAGE0.md
 * §8); subtracting shared credited qwen-edit with 6 GiB less than it held. */
TEST(shared_headroom_credits_vmem_pools_reported_as_shared) {
    World w;
    w.vram(32768, 9000);
    w.process(300, "1");
    w.resident(300, 8000, "11", 6144);
    const std::string dev = (w.root / "device").string(), proc = (w.root / "proc").string();
    CHECK_EQ(GpuLease::shared_headroom(dev, 9648, 128, proc), 1648);
    CHECK_EQ(GpuLease::resident_bytes("device", proc, nullptr), 1856 * MIB);   /* the private figure, unchanged */
}

TEST(a_policy_without_its_required_fields_is_refused) {
    World w; std::string err;
    std::ofstream(w.root / "bad.json") << R"({"device":"/x","state_directory":"/tmp/x","safety_mib":512})";
    GpuLease g; GpuLeaseOptions o; o.policy_path = (w.root / "bad.json").string();
    CHECK(!g.open(o, &err));
    CHECK(err.find("minimum_kv_mib") != std::string::npos);
    GpuLeaseOptions small; small.policy_path = (w.root / "policy.json").string(); small.peak_mib = 512;
    CHECK(!g.open(small, &err));
    CHECK(err.find("safety_mib") != std::string::npos);
}

RAD_TEST_MAIN()
