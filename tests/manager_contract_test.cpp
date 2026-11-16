/* manager_contract_test.cpp -- the engine's side of what radiance manager's arbiter depends on
 * (core/manager_protocol.h, audit E45): GET /admin/mem as the arbiter reads it, the park and exit
 * orders and their replies, EVENT extents, and the lines of a claim.
 *
 * tests/data/protocol/golden.json holds one of each, byte for byte. This test produces the
 * engine's half from the real agent (core/mempress/agent.*, mevents.*) and compares it with the
 * file, and feeds the manager's half of the file to the real agent. The manager's tests
 * (manager/src/protocol.rs `contract_*`) do the mirror image against the same file: they build the
 * manager's half with the arbiter's own code and read the engine's half with it. A change of a
 * field, a name or a line's shape on either side fails on that side or on the other.
 *
 * To see what the engine writes today (to bring the file up to date after a deliberate change,
 * with a bump of RAD_MANAGER_PROTOCOL_VERSION):
 *   RAD_CONTRACT_PRINT=1 build/tests/manager_contract_test */
#include "manager_protocol.h"
#include "mempress/agent.h"
#include "mempress/mevents.h"
#include "rad_core.h"
#include "server/http.h"
#include "rad_test.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

using namespace rad;
namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

namespace {

constexpr int64_t MiB = 1024 * 1024, GiB = 1024 * MiB;

Json golden() {
    std::ifstream in(std::string(RAD_SOURCE_DIR) + "/tests/data/protocol/golden.json");
    std::stringstream ss;
    ss << in.rdbuf();
    return Json::parse(ss.str(), nullptr, false);
}

/* A fake card and /proc, as the agent's probes read them. */
struct Tree {
    fs::path root;
    Tree() {
        std::string t = (fs::temp_directory_path() / "rad-contract-XXXXXX").string();
        if (!mkdtemp(t.data())) throw std::runtime_error("cannot make " + t);
        root = t;
        write("sys/0000:03:00.0/mem_info_vram_total", std::to_string(32 * GiB) + "\n");
        write("sys/0000:03:00.0/mem_info_vram_used", std::to_string(20 * GiB) + "\n");
        write("proc/meminfo", "MemTotal: 65536000 kB\nMemAvailable: 32768000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n");
        write("proc/100/stat", "100 (radiance) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 5000 0 0\n");
        fs::create_directories(root / "proc/100/fdinfo");
        fs::create_directories(root / "cgroup");
        fs::create_directories(root / "spill");
    }
    ~Tree() { std::error_code ec; fs::remove_all(root, ec); }
    void write(const fs::path& rel, const std::string& text) {
        fs::create_directories((root / rel).parent_path());
        std::ofstream(root / rel) << text;
    }
};

mp::Item item(const std::string& key, const char* kind, mp::Class c, int64_t vram) {
    mp::Item it;
    it.key = key;
    it.kind = kind;
    it.e.cls = c;
    it.e.state = mp::State::Resident;
    it.e.tier = mp::Tier::Vram;
    it.e.bytes = it.e.vram_bytes = vram;
    return it;
}

/* The fixture every piece of the file is made from: a text engine with one parkable layer group,
 * one idle conversation, free KV chunks and working memory. No time stamps (they would be the
 * clock's). */
mp::Snapshot fixture() {
    mp::Snapshot s;
    s.items.push_back(item("weights/layer/7", "weights", mp::Class::Weights, 1 * GiB));
    s.items.back().e.clean = true;
    s.items.back().e.source = mp::Source::LayoutCache;
    s.items.back().e.weight = mp::WeightKind::Layer;
    s.items.back().e.owner_sub = 7;
    s.items.push_back(item("kv/aaaa", "kv", mp::Class::KvIdle, 2 * GiB));
    s.items.back().conv = "aaaa";
    s.items.back().e.depth = 1;
    s.items.back().e.unit = 2 * MiB;
    s.items.back().e.owner_sub = 11;
    s.items.push_back(item("kv/free_chunks", "kv", mp::Class::Slack, 512 * MiB));
    s.items.back().e.slack = mp::SlackKind::KvChunks;
    s.items.push_back(item("kv/working", "kv", mp::Class::Working, 256 * MiB));
    s.items.back().e.pins = 1;
    for (const auto& it : s.items) s.device_bytes += it.e.vram_bytes;
    return s;
}

struct Fixture {
    Tree t;
    mp::Snapshot snap = fixture();
    std::vector<mp::ParkWork> parks;
    std::vector<std::string> events;
    std::mutex m;
    std::unique_ptr<mp::Agent> a;
    std::thread loop;
    std::atomic<bool> stop{false};

    Fixture() {
        mp::AgentConfig c;
        c.model = "m1";
        c.kind = "text";
        c.roots.device = (t.root / "sys/0000:03:00.0").string();
        c.roots.proc = (t.root / "proc").string();
        c.roots.cgroup = (t.root / "cgroup").string();
        c.spill_dir = (t.root / "spill").string();
        c.shm_dir = (t.root / "spill").string();
        c.calib = mp::defaults();
        c.pid = 100;
        c.port = 18600;
        c.executors = {"kv", "weights"};
        mp::AgentHooks h;
        h.account = [this] { return snap; };
        h.park = [this](const mp::ParkWork& w) {
            std::lock_guard<std::mutex> lk(m);
            parks.push_back(w);
            mp::ParkDone d;
            d.decommitted = w.slack_bytes;
            d.kv_bytes = w.kv_bytes;
            d.kv_entries = w.kv_bytes > 0 ? 1 : 0;
            d.weights_freed = w.weight_bytes;
            d.weights_groups = (int)w.weight_layers.size();
            d.vram_freed = d.decommitted + d.kv_bytes + d.weights_freed;
            return d;
        };
        h.manager_event = [this](const std::string& l) { std::lock_guard<std::mutex> lk(m); events.push_back(l); };
        a = std::make_unique<mp::Agent>(std::move(c), std::move(h));
        loop = std::thread([this] {
            while (!stop.load()) { a->jobs().run(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        });
        a->account_now();
        a->set_ready();
    }
    ~Fixture() {
        stop.store(true);
        loop.join();
    }
};

/* Every key of `want` is in `got` with the same value; objects recurse, arrays compare whole. */
bool subset(const Json& want, const Json& got, const std::string& at, std::string* why) {
    if (want.is_object()) {
        if (!got.is_object()) { *why = at + ": not an object"; return false; }
        for (auto it = want.begin(); it != want.end(); ++it) {
            if (!got.contains(it.key())) { *why = at + "/" + it.key() + ": missing"; return false; }
            if (!subset(it.value(), got[it.key()], at + "/" + it.key(), why)) return false;
        }
        return true;
    }
    if (want != got) { *why = at + ": " + got.dump() + " where the contract has " + want.dump(); return false; }
    return true;
}

const bool kPrint = std::getenv("RAD_CONTRACT_PRINT") != nullptr;

}  /* namespace */

/* GET /admin/mem: every field the arbiter reads is there with the contract's value (the golden's
 * "report" is exactly what it reads, no more). */
TEST(contract_the_report_carries_what_the_arbiter_reads) {
    const Json g = golden();
    REQUIRE(g.is_object());
    CHECK_EQ(g["protocol"].get<int>(), RAD_MANAGER_PROTOCOL_VERSION);
    Fixture f;
    const Json r = Json::parse(f.a->report(/*fresh=*/true));
    if (kPrint) {
        Json sub = {{"schema", r["schema"]}, {"executors", r["executors"]}, {"state", r["state"]}, {"in_flight", r["in_flight"]},
                    {"last_active_ns", r["last_active_ns"]}, {"engine_epoch", r["engine_epoch"]},
                    {"tiers", {{"vram", {{"self", {{"resident", r["tiers"]["vram"]["self"]["resident"]}}}}}}},
                    {"extents", r["extents"]}};
        std::printf("\"report\": %s\n", sub.dump().c_str());
    }
    CHECK_EQ(r["schema"].get<int>(), RAD_MANAGER_MEM_SCHEMA);
    std::string why;
    const bool ok = subset(g["report"], r, "report", &why);
    if (!ok) std::fprintf(stderr, "    %s\n", why.c_str());
    CHECK(ok);
    /* The names the arbiter matches on are the contract's lists, in the enums' order. */
    std::string classes, sources;
    for (mp::Class c : {mp::Class::Slack, mp::Class::KvIdle, mp::Class::Cond, mp::Class::Weights, mp::Class::Working})
        classes += (classes.empty() ? "" : ",") + std::string(mp::name(c));
    for (int i = 0; i < mp::kSources; ++i) sources += (sources.empty() ? "" : ",") + std::string(mp::name((mp::Source)i));
    CHECK_EQ(classes, std::string(RAD_MANAGER_CLASS_NAMES));
    CHECK_EQ(sources, std::string(RAD_MANAGER_SOURCE_NAMES));
    CHECK_EQ(std::string(mp::name(mp::State::Resident)), std::string(RAD_MANAGER_STATE_RESIDENT));
}

/* EVENT extents: the line the engine pushes is the file's, byte for byte. */
TEST(contract_the_extents_event_is_the_line_the_manager_reads) {
    const Json g = golden();
    REQUIRE(g.is_object());
    Fixture f;
    f.a->publish_tick();
    std::lock_guard<std::mutex> lk(f.m);
    REQUIRE(!f.events.empty());
    if (kPrint) std::printf("\"event_extents\": %s\n", Json(f.events.back()).dump().c_str());
    CHECK_EQ(f.events.back(), g["event_extents"].get<std::string>());
    CHECK(f.events.back().rfind(std::string(RAD_MANAGER_EVENT) + " " + RAD_MANAGER_EVENT_EXTENTS + " {", 0) == 0);
}

/* The park order as the manager writes it (the file's, built by the arbiter's code in the
 * manager's test) is carried out item by item, and the reply is the file's. */
TEST(contract_a_park_order_is_carried_out_and_answered_as_the_manager_reads_it) {
    const Json g = golden();
    REQUIRE(g.is_object());
    Fixture f;
    std::string reply;
    const int st = f.a->order("park", g["park_order"].dump(), &reply);
    CHECK_EQ(st, 200);
    if (kPrint) std::printf("\"park_reply\": %s\n", reply.c_str());
    {
        std::lock_guard<std::mutex> lk(f.m);
        REQUIRE_EQ(f.parks.size(), (size_t)1);
        const mp::ParkWork& w = f.parks[0];
        const Json& pw = g["park_work"];
        CHECK_EQ(w.slack_bytes, pw["slack_bytes"].get<int64_t>());
        CHECK_EQ(w.kv_bytes, pw["kv_bytes"].get<int64_t>());
        CHECK_EQ(w.weight_bytes, pw["weight_bytes"].get<int64_t>());
        CHECK_EQ(Json(w.weight_layers), pw["weight_layers"]);
        CHECK_EQ(w.deadline_ms, pw["deadline_ms"].get<int64_t>());
        CHECK_EQ(w.state_bytes, (int64_t)0);
        CHECK_EQ(w.arena_bytes, (int64_t)0);
    }
    CHECK_EQ(Json::parse(reply), g["park_reply"]);
    /* The same order again is the stored reply (idempotent by order_id); the next order planned
     * over the epoch before the park is refused as the file's stale reply. */
    std::string again;
    CHECK_EQ(f.a->order("park", g["park_order"].dump(), &again), 200);
    CHECK_EQ(again, reply);
    Json stale = g["park_order"];
    stale["order_id"] = "c-200-1/m2";
    std::string sr;
    CHECK_EQ(f.a->order("park", stale.dump(), &sr), 409);
    if (kPrint) std::printf("\"park_stale_reply\": %s\n", sr.c_str());
    CHECK_EQ(Json::parse(sr), g["park_stale_reply"]);
    CHECK_EQ(Json::parse(sr)["reason"].get<std::string>(), std::string(RAD_MANAGER_REASON_STALE_EPOCH));
}

/* The exit order: accepted when idle, and the reply is the file's. */
TEST(contract_an_exit_order_is_answered_as_the_manager_reads_it) {
    const Json g = golden();
    REQUIRE(g.is_object());
    Fixture f;
    std::string reply;
    CHECK_EQ(f.a->order("exit", g["exit_order"].dump(), &reply), 200);
    if (kPrint) std::printf("\"exit_reply\": %s\n", reply.c_str());
    CHECK_EQ(Json::parse(reply), g["exit_reply"]);
    CHECK(f.a->exiting());
    /* After it, a park is refused 410 exiting. */
    std::string pr;
    Json park = g["park_order"];
    park["order_id"] = "c-200-1/m9";
    CHECK_EQ(f.a->order("park", park.dump(), &pr), 410);
    CHECK_EQ(Json::parse(pr)["reason"].get<std::string>(), std::string(RAD_MANAGER_REASON_EXITING));
}

/* The lines of a claim: what the engine writes is the file's, and it reads the file's answers. */
TEST(contract_the_claim_lines_are_written_and_read_as_the_file_has_them) {
    const Json g = golden();
    REQUIRE(g.is_object());
    const Json& l = g["lines"];
    if (kPrint) {
        std::printf("\"claim\": %s\n", Json(mp::mline_claim("c-100-1", 1 * GiB, "a KV chunk\nthe card refused")).dump().c_str());
        std::printf("\"done\": %s\n", Json(mp::mline_done("c-100-1")).dump().c_str());
    }
    CHECK_EQ(mp::mline_claim("c-100-1", 1 * GiB, "a KV chunk\nthe card refused"), l["claim"].get<std::string>());
    CHECK_EQ(mp::mline_claim("c-100-1", 1 * GiB, "a KV chunk\nthe card refused", true), l["claim_request"].get<std::string>());
    CHECK_EQ(mp::mline_done("c-100-1"), l["done"].get<std::string>());

    mp::ClaimAnswer a;
    REQUIRE(mp::mparse_claim_answer(l["grant"].get<std::string>(), &a));
    CHECK(a.granted);
    CHECK_EQ(a.id, std::string("c-100-1"));
    CHECK_EQ(a.bytes, 1 * GiB);
    CHECK_EQ(a.rounds, 2);
    CHECK_EQ(a.exits, 1);
    CHECK_EQ(a.freed, 3 * GiB);
    CHECK_EQ(a.why, std::string("2 rounds, 3.00 GiB given back, 1 exit"));
    mp::ClaimAnswer r;
    REQUIRE(mp::mparse_claim_answer(l["refuse"].get<std::string>(), &r));
    CHECK(!r.granted);
    CHECK_EQ(r.id, std::string("c-100-1"));
    CHECK_EQ(r.shortfall, 512 * MiB);
    CHECK_EQ(r.why, std::string("no memory within 120 s: after round 2 short 0.50 GiB"));
    CHECK(!mp::mparse_claim_answer("ALIVE 1 0 0\n", &r));

    std::string tier, level;
    REQUIRE(mp::mparse_pressure(l["pressure"].get<std::string>(), &tier, &level));
    CHECK_EQ(tier, std::string("vram"));
    CHECK(mp::level_from(level.c_str()) == mp::Level::High);
    CHECK(!mp::mparse_pressure(l["grant"].get<std::string>(), &tier, &level));
}

/* Every worker flag the manager writes is an engine option, and the exit status of a start whose
 * port was taken is the contract's. */
TEST(contract_the_manager_link_flags_are_engine_options) {
    Config c;
    std::vector<std::string> a = { "radiance", "--no-config", "--model", "x", RAD_MANAGER_FLAG_MANAGER_LINK,
                                   RAD_MANAGER_FLAG_VRAM_RESERVE, "256" };
    std::vector<char*> argv;
    for (std::string& s : a) argv.push_back(s.data());
    REQUIRE_EQ(config_parse((int)argv.size(), argv.data(), &c), 0);
    CHECK(c.manager_link);
    CHECK_EQ(c.gpu_headroom_mib, (int64_t)256);
    CHECK_EQ(RAD_MANAGER_EXIT_CANNOT_BIND, 98);
}

/* A start whose port is taken says so in a way a process can report (its exit status,
 * RAD_MANAGER_EXIT_CANNOT_BIND), not only as a log line the manager would have to look for. */
TEST(contract_a_taken_port_is_a_bind_failure_the_process_can_report) {
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(s >= 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    REQUIRE_EQ(::bind(s, (sockaddr*)&sa, sizeof sa), 0);
    REQUIRE_EQ(::listen(s, 1), 0);
    socklen_t n = sizeof sa;
    REQUIRE_EQ(::getsockname(s, (sockaddr*)&sa, &n), 0);
    server::HttpTransport t;
    server::Router r;
    server::TransportOptions o;
    o.host = "127.0.0.1";
    o.port = ntohs(sa.sin_port);
    o.n_threads = 1;
    CHECK(!t.bind_failed());
    CHECK(t.serve(r, o) < 0);
    CHECK(t.bind_failed());
    ::close(s);
}

/* Audit 2026-11-16 (the unexplained "cannot bind 127.0.0.1:18608" of 01:55): the engine said only
 * that it could not bind, so the cause could not be read from the log afterwards. The refusal now
 * carries the system's reason and whether something is listening on the port. */
TEST(a_refused_bind_says_why_and_whether_something_listens_there) {
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(s >= 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    REQUIRE_EQ(::bind(s, (sockaddr*)&sa, sizeof sa), 0);
    socklen_t n = sizeof sa;
    REQUIRE_EQ(::getsockname(s, (sockaddr*)&sa, &n), 0);
    server::Router r;
    server::TransportOptions o;
    o.host = "127.0.0.1";
    o.port = ntohs(sa.sin_port);
    o.n_threads = 1;
    /* Bound and not listening (a socket between its bind and its listen, or a probe). */
    {
        server::HttpTransport t;
        const std::string log = stderr_of([&] { CHECK(t.serve(r, o) < 0); });
        CHECK(has(log, "cannot bind 127.0.0.1:" + std::to_string(o.port)));
        CHECK(has(log, std::strerror(EADDRINUSE)));
        CHECK(has(log, "nothing accepts connections there"));
    }
    /* Listening: another server has the port. */
    REQUIRE_EQ(::listen(s, 1), 0);
    {
        server::HttpTransport t;
        const std::string log = stderr_of([&] { CHECK(t.serve(r, o) < 0); });
        CHECK(has(log, std::strerror(EADDRINUSE)));
        CHECK(has(log, "something is listening there"));
    }
    ::close(s);
}

RAD_TEST_MAIN()
