/* mempress_board_test.cpp -- Stage 4 of the memory pressure manager (docs/MEMORY_PRESSURE.md §13):
 * the shared board (core/mempress/board.h, §5.3 and §12.1) over a fake /proc, and the arbitration
 * between agents (agent.h, §5.4) with fake transports: one agent's orders and reports are another
 * agent's order() and report(), the card is a fake sysfs whose "used" figure the victims' fakes
 * lower as they give memory back, and a process dies by losing its /proc entry. No device. */
#include "mempress/agent.h"
#include "mempress/board.h"
#include "mempress/calib.h"
#include "mempress/params.h"
#include "rad_core.h"
#include "rad_test.h"

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

using namespace rad;
namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

namespace {

constexpr int64_t MiB = 1024 * 1024, GiB = 1024 * MiB;

struct Tree {
    fs::path root;
    Tree() {
        std::string t = (fs::temp_directory_path() / "rad-board-XXXXXX").string();
        if (!mkdtemp(t.data())) throw std::runtime_error("cannot make " + t);
        root = t;
        fs::create_directories(root / "sys/0000:03:00.0");
        fs::create_directories(root / "proc");
        fs::create_directories(root / "cgroup");
        fs::create_directories(root / "spill");
        fs::create_directories(root / "board");
        write("proc/meminfo", "MemTotal: 65536000 kB\nMemAvailable: 32768000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n");
    }
    ~Tree() { std::error_code ec; fs::remove_all(root, ec); }
    void write(const fs::path& rel, const std::string& text) {
        fs::create_directories((root / rel).parent_path());
        std::ofstream(root / rel) << text;
    }
    std::mutex cm;
    int64_t total = 0, used = 0;
    void card(int64_t t, int64_t u) {
        std::lock_guard<std::mutex> lk(cm);
        total = t;
        used = u;
        write("sys/0000:03:00.0/mem_info_vram_total", std::to_string(total) + "\n");
        write("sys/0000:03:00.0/mem_info_vram_used", std::to_string(used) + "\n");
    }
    void give_back(int64_t bytes) {
        std::lock_guard<std::mutex> lk(cm);
        used = std::max<int64_t>(0, used - bytes);
        write("sys/0000:03:00.0/mem_info_vram_used", std::to_string(used) + "\n");
    }
    void process(int64_t pid, const std::string& start) {
        write("proc/" + std::to_string(pid) + "/stat",
              std::to_string(pid) + " (radiance) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 " + start + " 0 0\n");
        fs::create_directories(root / "proc" / std::to_string(pid) / "fdinfo");
    }
    void kill(int64_t pid) { std::error_code ec; fs::remove_all(root / "proc" / std::to_string(pid), ec); }
    mp::Roots roots() const {
        mp::Roots r;
        r.device = (root / "sys/0000:03:00.0").string();
        r.proc = (root / "proc").string();
        r.cgroup = (root / "cgroup").string();
        return r;
    }
    std::string board() const { return (root / "board").string(); }
};

mp::Board open_board(const Tree& t) {
    mp::Board b;
    mp::Board::Options o;
    o.dir = t.board();
    o.proc_root = t.roots().proc;
    std::string err;
    if (!b.open(o, &err)) throw std::runtime_error(err);
    return b;
}

mp::BoardEngine engine(int64_t pid, const std::string& start, const std::string& model) {
    mp::BoardEngine e;
    e.pid = pid;
    e.identity = start;
    e.token = std::to_string(pid) + "-" + start;
    e.model = model;
    return e;
}

mp::BoardClaim claim(const std::string& id, int64_t pid, const std::string& start, uint64_t created) {
    mp::BoardClaim c;
    c.id = id;
    c.pid = pid;
    c.identity = start;
    c.token = std::to_string(pid) + "-" + start;
    c.created_ns = created;
    c.bytes = GiB;
    return c;
}

/* ------------------------------------------------------------------ agents */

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

mp::AgentConfig config(const Tree& t, int64_t pid, const std::string& model, int port) {
    mp::AgentConfig c;
    c.model = model;
    c.roots = t.roots();
    c.spill_dir = (t.root / "spill").string();
    c.shm_dir = (t.root / "spill").string();
    c.params = mp::policy_params(Config{});
    c.calib = mp::defaults();
    c.calib.free_credit_ms = 10;
    c.pid = pid;
    c.report_timeout_ms = 200;
    c.job_queue = 8;
    c.board_dir = t.board();
    c.port = port;
    c.board_poll_ms = 10;
    c.board_update_ms = 10;
    c.park_deadline_ms = 500;
    c.credit_wait_extra_ms = 300;
    c.claim_timeout_ms = 3000;
    c.exit_wait_ms = 1000;
    c.activate_hold_ms = 0;
    c.free_poll_ms = 5;
    return c;
}

/* An engine for a test: an agent, a fake loop thread that runs its jobs, its admission, and what
 * its park hook did. */
struct Eng {
    Tree&     t;
    int64_t   pid;
    int       port;
    mp::Snapshot snap;
    std::atomic<int64_t> admitted{0}, waiting{0};
    std::atomic<int> parks{0}, holds{0}, releases{0};
    std::atomic<bool> exited{false}, die_on_exit{true};
    mp::ParkWork last;
    std::mutex m;
    std::unique_ptr<mp::Agent> a;
    std::thread loop;
    std::atomic<bool> stop{false};

    Eng(Tree& tree, int64_t p, const std::string& model, int prt, std::vector<std::string> execs,
        std::function<void(mp::AgentHooks&)> extra = {}, const std::string& kind = "text")
        : t(tree), pid(p), port(prt) {
        t.process(pid, std::to_string(5000 + pid));
        mp::AgentConfig c = config(t, pid, model, port);
        c.executors = std::move(execs);
        c.kind = kind;
        mp::AgentHooks h;
        h.account = [this] { return snap; };
        h.load = [this] { return mp::Load{admitted.load(), waiting.load()}; };
        h.hold = [this](bool on) { (on ? holds : releases).fetch_add(1); };
        h.park = [this](const mp::ParkWork& w) {
            mp::ParkDone d;
            std::lock_guard<std::mutex> lk(m);
            last = w;
            ++parks;
            /* Free what the order asks, bounded by what this fake holds parkable. */
            int64_t kv = 0, slack = 0;
            for (auto& it : snap.items) {
                if (it.e.cls == mp::Class::KvIdle) kv += it.e.vram_bytes;
                if (it.e.cls == mp::Class::Slack && it.e.slack == mp::SlackKind::KvChunks) slack += it.e.vram_bytes;
            }
            d.kv_bytes = std::min(kv, w.kv_bytes);
            d.decommitted = std::min(slack, w.slack_bytes);
            d.vram_freed = d.kv_bytes + d.decommitted;
            /* Layer groups named by a weights_tail item (Stage 5): their bytes come back. */
            for (int32_t l : w.weight_layers)
                for (auto& it : snap.items)
                    if (it.e.cls == mp::Class::Weights && it.e.vram_bytes > 0 &&
                        ((l < 0 && it.e.weight == mp::WeightKind::ModelGroup) ||
                         (l >= 0 && it.e.weight == mp::WeightKind::Layer && it.e.owner_sub == (uint64_t)l))) {
                        d.weights_freed += it.e.vram_bytes;
                        ++d.weights_groups;
                    }
            d.vram_freed += d.weights_freed;
            /* Stage 6: the arena (and contentless arena pages), the conditioning pool, the delta. */
            for (auto& it : snap.items) {
                if (it.e.cls == mp::Class::Slack && it.e.slack == mp::SlackKind::Arena && w.arena_bytes > 0) d.arena_freed += it.e.vram_bytes;
                if (it.e.cls == mp::Class::Cond && w.cond_bytes > 0) d.cond_freed += it.e.vram_bytes;
                if (it.e.cls == mp::Class::Weights && it.e.weight == mp::WeightKind::LoraDelta && w.delta_bytes > 0)
                    d.delta_freed += it.e.vram_bytes;
            }
            d.vram_freed += d.arena_freed + d.cond_freed + d.delta_freed;
            t.give_back(d.vram_freed);
            return d;
        };
        h.try_exit = [this] { return admitted.load() == 0 && waiting.load() == 0; };
        h.exit = [this] { exited.store(true); };
        if (extra) extra(h);
        a = std::make_unique<mp::Agent>(std::move(c), std::move(h));
        loop = std::thread([this] {
            while (!stop.load()) {
                a->jobs().run();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
    }
    ~Eng() {
        stop.store(true);
        if (loop.joinable()) loop.join();
    }
    void ready() {
        std::string err;
        REQUIRE(a->join(&err));
        a->account_now();
        a->set_ready();
        a->board_tick();
    }
};

/* Wire a demander's transports to its peers: fetch is report(), post is order(). An accepted
 * exit kills the process (its /proc entry goes) and gives its memory back, as the driver would. */
void wire(mp::AgentHooks& h, std::vector<Eng*>* peers) {
    h.fetch = [peers](int port, int64_t, std::string* body) {
        for (Eng* e : *peers)
            if (e->port == port && !e->exited.load()) { *body = e->a->report(false); return true; }
        return false;
    };
    h.post = [peers](int port, const std::string& path, const std::string& body, int64_t, int* status, std::string* reply) {
        for (Eng* e : *peers) {
            if (e->port != port || e->exited.load()) continue;
            const std::string kind = path.substr(path.rfind('/') + 1);
            *status = e->a->order(kind, body, reply);
            if (kind == "exit" && *status == 200 && e->die_on_exit.load()) {
                int64_t held = 0;
                for (auto& it : e->snap.items) held += it.e.vram_bytes;
                e->exited.store(true);
                e->t.kill(e->pid);
                e->t.give_back(held);
            }
            return true;
        }
        return false;
    };
}

int64_t sum(const mp::Snapshot& s) {
    int64_t n = 0;
    for (const auto& it : s.items) n += it.e.vram_bytes;
    return n;
}

}  /* namespace */

/* ================================================================== the board (§12.1) */

TEST(board_join_prune_and_queue_order) {
    Tree t;
    t.process(100, "5000");
    t.process(200, "6000");
    mp::Board b = open_board(t);
    CHECK(b.update([](mp::BoardState& s) {
        s.engines.push_back(engine(100, "5000", "swift"));
        s.engines.push_back(engine(200, "6000", "krea2"));
        s.claims.push_back(claim("c-200-2", 200, "6000", 50));
        s.claims.push_back(claim("c-100-1", 100, "5000", 50));   /* same time: the id orders */
        s.claims.push_back(claim("c-200-1", 200, "6000", 10));
        return true;
    }));
    mp::BoardState s;
    REQUIRE(b.read(&s));
    REQUIRE_EQ(s.engines.size(), (size_t)2);
    auto q = s.queue();
    REQUIRE_EQ(q.size(), (size_t)3);
    CHECK_EQ(q[0]->id, std::string("c-200-1"));
    CHECK_EQ(q[1]->id, std::string("c-100-1"));
    CHECK_EQ(q[2]->id, std::string("c-200-2"));
    /* A committing claim leaves the queue and counts as Q. */
    b.update([](mp::BoardState& st) { st.claim("c-200-1")->state = "committing"; st.claim("c-200-1")->granted = 3 * GiB; return true; });
    REQUIRE(b.read(&s));
    CHECK_EQ(s.queue().front()->id, std::string("c-100-1"));
    CHECK_EQ(s.committing_bytes(), 3 * GiB);
    CHECK_EQ(s.committing_bytes("200-6000"), (int64_t)0);   /* the owner's own grants are not Q */
    CHECK_EQ(s.committing_bytes("100-5000"), 3 * GiB);
    /* The process goes: its record and its claims are pruned at the next access. */
    t.kill(200);
    REQUIRE(b.read(&s));
    CHECK_EQ(s.engines.size(), (size_t)1);
    CHECK_EQ(s.engines[0].model, std::string("swift"));
    CHECK_EQ(s.claims.size(), (size_t)1);
    CHECK_EQ(s.claims[0].id, std::string("c-100-1"));
    CHECK(b.pruned_engines() >= 1);
    CHECK(b.pruned_claims() >= 2);
}

TEST(a_reused_pid_with_another_start_time_is_pruned) {
    Tree t;
    t.process(300, "7000");
    mp::Board b = open_board(t);
    b.update([](mp::BoardState& s) {
        s.engines.push_back(engine(300, "7000", "kroma"));
        s.claims.push_back(claim("c-300-1", 300, "7000", 1));
        return true;
    });
    /* The pid now names another process. */
    t.process(300, "9999");
    mp::BoardState s;
    REQUIRE(b.read(&s));
    CHECK(s.engines.empty());
    CHECK(s.claims.empty());
}

TEST(a_claim_whose_engine_is_gone_is_pruned_and_blocked_on_names_heal) {
    Tree t;
    t.process(100, "5000");
    t.process(200, "6000");
    mp::Board b = open_board(t);
    b.update([](mp::BoardState& s) {
        s.engines.push_back(engine(100, "5000", "swift"));
        mp::BoardClaim c = claim("c-100-1", 100, "5000", 1);
        c.blocked_on = {"200-6000"};
        s.claims.push_back(c);
        /* A claim whose engine record is gone although its process lives (left the board). */
        s.claims.push_back(claim("c-200-1", 200, "6000", 2));
        return true;
    });
    mp::BoardState s;
    REQUIRE(b.read(&s));
    REQUIRE_EQ(s.claims.size(), (size_t)1);
    CHECK(s.claims[0].blocked_on.empty());
}

TEST(a_torn_temp_file_is_removed_and_the_board_stays_whole) {
    Tree t;
    t.process(100, "5000");
    mp::Board b = open_board(t);
    b.update([](mp::BoardState& s) { s.engines.push_back(engine(100, "5000", "swift")); return true; });
    const uint64_t e0 = b.peek_epoch();
    /* A writer died halfway through its temp file: never renamed, so board.json is untouched. */
    t.write("board/board.json.tmp.4242", "{\"schema\": 2, \"engines\": [{\"tok");
    mp::BoardState s;
    REQUIRE(b.read(&s));
    CHECK_EQ(s.engines.size(), (size_t)1);
    CHECK(!fs::exists(t.root / "board/board.json.tmp.4242"));
    CHECK(b.peek_epoch() >= e0);
    CHECK_EQ(b.corrupt_reads(), (int64_t)0);
}

TEST(a_corrupt_board_is_treated_as_empty_and_rewritten) {
    Tree t;
    t.process(100, "5000");
    t.write("board/board.json", "{\"schema\": 2, \"engines\": [ not json");
    mp::Board b = open_board(t);
    mp::BoardState s;
    std::string err;
    CHECK(b.update([](mp::BoardState& st) { st.engines.push_back(engine(100, "5000", "swift")); return true; }, &err));
    CHECK_EQ(b.corrupt_reads(), (int64_t)1);
    REQUIRE(b.read(&s));
    CHECK_EQ(s.engines.size(), (size_t)1);
    const Json j = Json::parse(std::ifstream(t.root / "board/board.json"), nullptr, false);
    CHECK(j.is_object());
    CHECK_EQ(j.value("schema", 0), 2);
}

TEST(a_board_of_another_schema_refuses_the_engine) {
    Tree t;
    t.write("board/board.json", "{\"schema\": 1, \"leases\": []}");
    mp::Board b;
    mp::Board::Options o;
    o.dir = t.board();
    o.proc_root = t.roots().proc;
    std::string err;
    CHECK(!b.open(o, &err));
    CHECK(err.find("schema 1") != std::string::npos);
    CHECK(err.find("same build") != std::string::npos);
    /* An agent refuses to join it, and says why. */
    t.process(100, "5000");
    mp::AgentConfig c = config(t, 100, "swift", 1);
    mp::AgentHooks h;
    h.account = [] { return mp::Snapshot{}; };
    mp::Agent a(c, h);
    std::string jerr;
    CHECK(!a.join(&jerr));
    CHECK(jerr.find("schema 1") != std::string::npos);
    CHECK(!a.on_board());
}

TEST(concurrent_read_modify_write_keeps_the_board_valid_and_the_epoch_monotonic) {
    Tree t;
    t.process(100, "5000");
    {
        mp::Board b = open_board(t);
        b.update([](mp::BoardState& s) { s.engines.push_back(engine(100, "5000", "swift")); return true; });
    }
    const uint64_t e0 = open_board(t).peek_epoch();
    constexpr int kThreads = 6, kEach = 40, kProcs = 3;
    /* Processes too: flock serialises descriptors across processes as it does across threads.
     * Forked before any thread starts, so a child inherits no lock another thread held. */
    std::vector<pid_t> kids;
    for (int i = 0; i < kProcs; ++i) {
        const pid_t p = fork();
        if (p == 0) {
            mp::Board b;
            mp::Board::Options o;
            o.dir = t.board();
            o.proc_root = t.roots().proc;
            std::string err;
            if (!b.open(o, &err)) _exit(2);
            for (int k = 0; k < kEach; ++k)
                if (!b.update([](mp::BoardState& s) { ++s.observed["counter"].n; return true; })) _exit(3);
            _exit(0);
        }
        kids.push_back(p);
    }
    std::vector<std::thread> th;
    std::atomic<bool> bad{false};
    for (int i = 0; i < kThreads; ++i)
        th.emplace_back([&] {
            mp::Board b = open_board(t);
            uint64_t last = 0;
            for (int k = 0; k < kEach; ++k) {
                uint64_t seen = 0;
                if (!b.update([&](mp::BoardState& s) { seen = s.epoch; ++s.observed["counter"].n; return true; })) bad.store(true);
                if (seen < last) bad.store(true);   /* the epoch never goes back */
                last = seen;
            }
        });
    for (auto& x : th) x.join();
    for (pid_t p : kids) {
        int st = 0;
        waitpid(p, &st, 0);
        CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }
    CHECK(!bad.load());
    mp::Board b = open_board(t);
    mp::BoardState s;
    REQUIRE(b.read(&s));
    CHECK_EQ(s.observed["counter"].n, (int64_t)(kThreads * kEach + kProcs * kEach));
    CHECK(s.epoch >= e0 + (uint64_t)(kThreads * kEach + kProcs * kEach));
    CHECK_EQ(s.engines.size(), (size_t)1);
    CHECK_EQ(b.corrupt_reads(), (int64_t)0);
}

/* ================================================================== arbitration (§5.4) */

TEST(a_claim_the_headroom_covers_is_granted_without_orders) {
    Tree t;
    t.card(32 * GiB, 10 * GiB);
    std::vector<Eng*> peers;
    Eng d(t, 200, "krea2", 18520, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    const mp::ClaimResult r = d.a->claim_sync(8 * GiB, "the startup of krea2", 2000);
    CHECK(r.granted);
    CHECK_EQ(r.rounds, 0);
    mp::BoardState s;
    REQUIRE(d.a->board().read(&s));
    REQUIRE(s.claim(r.id));
    CHECK_EQ(s.claim(r.id)->state, std::string("committing"));
    CHECK_EQ(s.committing_bytes(), 8 * GiB);
    d.a->claim_done(r.id);
    REQUIRE(d.a->board().read(&s));
    CHECK(s.claims.empty());
}

/* A startup claim stays committing until serve(); the same engine's carve claim must not count it
 * as someone else's memory (it is already being allocated). */
TEST(an_engines_own_committing_claim_is_not_counted_against_its_next_claim) {
    Tree t;
    t.card(32 * GiB, 10 * GiB);
    std::vector<Eng*> peers;
    Eng d(t, 200, "radiance-swift", 18510, {"kv"}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    const mp::ClaimResult a = d.a->claim_sync(16 * GiB, "the startup of radiance-swift", 1000);
    REQUIRE(a.granted);
    t.give_back(-16 * GiB);   /* the pools are allocated */
    const mp::ClaimResult b = d.a->claim_sync(4 * GiB, "the KV carve of radiance-swift", 1000);
    CHECK(b.granted);
    CHECK_EQ(b.rounds, 0);
}

TEST(two_agents_slack_then_idle_kv_parks_in_ladder_order) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);   /* 1 GiB free */
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv"});
    v.snap.items.push_back(item("weights", "weights", mp::Class::Weights, 15 * GiB));
    v.snap.items.push_back(item("kv/free_chunks", "kv", mp::Class::Slack, 1 * GiB));
    v.snap.items.back().e.slack = mp::SlackKind::KvChunks;
    v.snap.items.push_back(item("kv/aaaa", "kv", mp::Class::KvIdle, 3 * GiB));
    v.snap.items.back().e.unit = 32 * MiB;
    v.snap.items.back().e.last_use_ns = 1000;
    v.snap.items.push_back(item("arena", "arena", mp::Class::Slack, 800 * MiB));   /* not parkable before Stage 6 */
    v.snap.items.back().e.slack = mp::SlackKind::Arena;
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "kroma", 18530, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    const mp::ClaimResult r = d.a->claim_sync(2 * GiB, "the startup of kroma", 3000);
    REQUIRE(r.granted);
    CHECK_EQ(r.exits, 0);
    CHECK(r.rounds >= 1);
    CHECK_EQ(v.parks.load(), 1);
    /* need = 2 GiB - (1 GiB free - 0.25 reserve) = 1.25 GiB, + 256 MiB slack: rung 0a takes the
     * 1 GiB of free chunks first, then rung 1a 0.5 GiB of idle KV. The arena is not offered. */
    CHECK_EQ(v.last.slack_bytes, 1 * GiB);
    CHECK_EQ(v.last.kv_bytes, 512 * MiB);
    CHECK_EQ(v.a->engine_epoch(), (uint64_t)1);
    CHECK(!v.exited.load());
    d.a->claim_done(r.id);
}

/* Unheld linear-state slots are rung 0a Slack too: the order names them apart from free chunks,
 * since the victim releases them by lowering its sequence limit. */
TEST(state_slots_are_ordered_as_their_own_item) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv"});
    v.snap.items.push_back(item("weights", "weights", mp::Class::Weights, 15 * GiB));
    v.snap.items.push_back(item("kv/free_states", "kv", mp::Class::Slack, 3 * GiB));
    v.snap.items.back().e.slack = mp::SlackKind::StateSlots;
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "kroma", 18530, {}, [&](mp::AgentHooks& h) {
        wire(h, &peers);
        (void)h;
    });
    d.ready();
    /* The fake gives back only chunks and KV, so the claim is not granted; the order is what
     * this checks. */
    (void)d.a->claim_sync(2 * GiB, "the startup of kroma", 300);
    CHECK(v.parks.load() >= 1);
    CHECK_EQ(v.last.state_bytes, 3 * GiB);   /* one extent, taken whole on rung 0a */
    CHECK_EQ(v.last.slack_bytes, (int64_t)0);
}

/* The claim slack never forces a stop: parks that cover the need alone are preferred to rung 4. */
TEST(the_slack_alone_never_stops_an_engine) {
    Tree t;
    t.card(32 * GiB, 30 * GiB);   /* 2 GiB free: headroom 1.75 */
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv"});
    v.snap.items.push_back(item("weights", "weights", mp::Class::Weights, 15 * GiB));
    v.snap.items.push_back(item("kv/aaaa", "kv", mp::Class::KvIdle, 1 * GiB + 100 * MiB));
    v.snap.items.back().e.unit = 2 * MiB;
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "kroma", 18530, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    /* need = 2.75 - 1.75 = 1 GiB; with the 256 MiB slack it would be 1.25 GiB > 1.1 GiB parkable. */
    const mp::ClaimResult r = d.a->claim_sync(2 * GiB + 768 * MiB, "the startup of kroma", 2000);
    CHECK(r.granted);
    CHECK_EQ(r.exits, 0);
    CHECK(!v.exited.load());
    CHECK_EQ(v.last.kv_bytes, 1 * GiB);
}

/* Stage 5: a peer with the weights executor gives its idle KV first (I5), then its deepest layer
 * groups as a contiguous tail (rung 3a) in one weights_tail item, before any engine is stopped. */
mp::Item layer(int32_t l, int64_t bytes) {
    mp::Item it = item(l < 0 ? "weights/model" : "weights/L" + std::to_string(l), "weights", mp::Class::Weights, bytes);
    it.e.weight = l < 0 ? mp::WeightKind::ModelGroup : mp::WeightKind::Layer;
    it.e.owner_sub = l < 0 ? (uint64_t)-1 : (uint64_t)l;
    it.e.clean = true;
    it.e.source = mp::Source::LayoutCache;
    return it;
}

TEST(weights_park_after_every_idle_kv_byte_as_the_deepest_tail) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);   /* 1 GiB free: headroom 0.75 */
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv", "weights"});
    v.snap.items.push_back(layer(-1, 256 * MiB));
    for (int l = 0; l < 4; ++l) v.snap.items.push_back(layer(l, 512 * MiB));
    v.snap.items.push_back(item("kv/aaaa", "kv", mp::Class::KvIdle, 1 * GiB));
    v.snap.items.back().e.unit = 32 * MiB;
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "kroma", 18530, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    /* need = 3 GiB - 0.75 = 2.25 GiB, + 0.25 slack = 2.5: all idle KV (1 GiB), then layers 3, 2, 1
     * (1.5 GiB); layer 0 and the model group stay. */
    const mp::ClaimResult r = d.a->claim_sync(3 * GiB, "the startup of kroma", 3000);
    REQUIRE(r.granted);
    CHECK_EQ(r.exits, 0);
    CHECK(!v.exited.load());
    CHECK_EQ(v.last.kv_bytes, 1 * GiB);
    REQUIRE_EQ(v.last.weight_layers.size(), (size_t)3);
    CHECK_EQ(v.last.weight_layers[0], 3);
    CHECK_EQ(v.last.weight_layers[1], 2);
    CHECK_EQ(v.last.weight_layers[2], 1);
    CHECK_EQ(v.last.weight_bytes, 1536 * MiB);
    d.a->claim_done(r.id);
}

/* Slack a victim reports but cannot give back (a chunk with a held block) must not hold a claim in
 * a loop of orders that free nothing: after an order gives back almost nothing, the next round
 * leaves that engine's slack out and takes its layers. */
TEST(slack_that_frees_nothing_is_left_out_of_the_next_round) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);   /* headroom 0.75 GiB */
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv", "weights"}, [&](mp::AgentHooks& h) {
        auto inner = h.park;
        h.park = [inner](const mp::ParkWork& w) {
            mp::ParkWork only = w;
            only.slack_bytes = 0;        /* the free chunks never decommit */
            return inner(only);
        };
    });
    for (int l = 0; l < 4; ++l) v.snap.items.push_back(layer(l, 512 * MiB));
    v.snap.items.push_back(item("kv/free_chunks", "kv", mp::Class::Slack, 1 * GiB));
    v.snap.items.back().e.slack = mp::SlackKind::KvChunks;
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "kroma", 18530, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    const mp::ClaimResult r = d.a->claim_sync(1 * GiB + 512 * MiB, "the startup of kroma", 3000);
    REQUIRE(r.granted);
    CHECK_EQ(r.exits, 0);
    CHECK(r.rounds >= 2);
    CHECK(!v.last.weight_layers.empty());
    CHECK_EQ(v.last.weight_layers[0], 3);
    d.a->claim_done(r.id);
}

/* Without the weights executor a peer's layer extents never enter a plan, and a weights_tail item
 * sent anyway is refused as unsupported. */
TEST(an_engine_without_the_weights_executor_is_never_asked_for_layers) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv"});
    for (int l = 0; l < 4; ++l) v.snap.items.push_back(layer(l, 512 * MiB));
    v.snap.items.push_back(item("kv/aaaa", "kv", mp::Class::KvIdle, 1 * GiB));
    v.snap.items.back().e.unit = 32 * MiB;
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "kroma", 18530, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    const mp::ClaimResult r = d.a->claim_sync(3 * GiB, "the startup of kroma", 3000);
    CHECK(v.last.weight_layers.empty());
    CHECK(r.exits == 1 || !r.granted);   /* rung 4 instead */
    std::string reply;
    Eng w(t, 300, "radiance-glimmer", 18520, {"kv"});
    w.ready();
    const int st = w.a->order("park", R"({"order_id":"x","items":[{"kind":"weights_tail","layers":[3],"bytes":1}]})", &reply);
    CHECK_EQ(st, 200);
    CHECK(reply.find("unsupported") != std::string::npos);
    CHECK_EQ(w.parks.load(), 0);
    if (r.granted) d.a->claim_done(r.id);
}

/* Stage 6 (§7): an idle image engine gives back its arena (rung 0a), then its request-scoped
 * conditioning (rung 2), then its LoRA delta with a cache file (rung 3a, before any layer), in
 * one park order, and nothing is stopped. */
mp::Item arena_item(int64_t bytes) {
    mp::Item it = item("arena", "arena", mp::Class::Slack, bytes);
    it.e.slack = mp::SlackKind::Arena;
    return it;
}
mp::Item delta_item(int64_t bytes, bool clean) {
    mp::Item it = item("lora/delta", "lora delta", mp::Class::Weights, bytes);
    it.e.weight = mp::WeightKind::LoraDelta;
    it.e.clean = clean;
    it.e.source = clean ? mp::Source::LayoutCache : mp::Source::Rebuild;
    return it;
}

TEST(an_idle_image_engine_parks_arena_cond_and_delta_in_ladder_order_before_layers) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);   /* headroom 0.75 GiB */
    std::vector<Eng*> peers;
    Eng v(t, 100, "krea2", 18520, {"arena", "cond", "lora", "weights"}, {}, "image");
    v.snap.items.push_back(arena_item(4 * GiB));
    v.snap.items.push_back(item("kv", "cond", mp::Class::Cond, 2 * GiB));
    v.snap.items.push_back(delta_item(3 * GiB, true));
    for (int l = 0; l < 4; ++l) v.snap.items.push_back(layer(l, 1 * GiB));
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "radiance-swift", 18510, {"kv"}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    /* need 8.5 - 0.75 + 0.25 slack = 8: arena 4 + cond 2 + delta 3 = 9 covers it; no layer. */
    const mp::ClaimResult r = d.a->claim_sync(8 * GiB + 512 * MiB, "the restore of radiance-swift", 3000);
    REQUIRE(r.granted);
    CHECK_EQ(r.exits, 0);
    CHECK(!v.exited.load());
    CHECK_EQ(v.last.arena_bytes, 4 * GiB);
    CHECK_EQ(v.last.cond_bytes, 2 * GiB);
    CHECK_EQ(v.last.delta_bytes, 3 * GiB);
    CHECK(v.last.weight_layers.empty());
    d.a->claim_done(r.id);
}

/* A smaller need takes the arena alone (rung 0a before rung 2), and a dirty delta (no cache file)
 * goes after the clean layers (rung 3b). */
TEST(the_arena_goes_first_and_a_dirty_delta_after_every_clean_layer) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);
    std::vector<Eng*> peers;
    Eng v(t, 100, "krea2", 18520, {"arena", "cond", "lora", "weights"}, {}, "image");
    v.snap.items.push_back(arena_item(4 * GiB));
    v.snap.items.push_back(item("kv", "cond", mp::Class::Cond, 2 * GiB));
    v.snap.items.push_back(delta_item(3 * GiB, false));
    for (int l = 0; l < 2; ++l) v.snap.items.push_back(layer(l, 1 * GiB));
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "radiance-swift", 18510, {"kv"}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    const mp::ClaimResult r = d.a->claim_sync(3 * GiB, "a KV chunk", 3000);
    REQUIRE(r.granted);
    CHECK_EQ(v.last.arena_bytes, 4 * GiB);
    CHECK_EQ(v.last.cond_bytes, 0);
    CHECK_EQ(v.last.delta_bytes, 0);
    d.a->claim_done(r.id);
    /* Everything but the delta (4 + 2 + 2 = 8) is short of 9: the layers go, then the dirty delta. */
    t.card(32 * GiB, 31 * GiB);
    v.a->account_now();
    v.a->board_tick();
    const mp::ClaimResult r2 = d.a->claim_sync(9 * GiB + 512 * MiB, "the restore of radiance-swift", 3000);
    REQUIRE(r2.granted);
    CHECK_EQ(r2.exits, 0);
    CHECK_EQ(v.last.delta_bytes, 3 * GiB);
    CHECK_EQ(v.last.weight_layers.size(), (size_t)2);
    d.a->claim_done(r2.id);
}

/* §7: no mid-render pause. A park order against a busy image engine is refused whole with 409
 * active; an engine without the Stage 6 executors refuses the items as unsupported. */
TEST(a_busy_image_engine_answers_park_orders_409_active) {
    Tree t;
    t.card(32 * GiB, 20 * GiB);
    Eng v(t, 100, "kroma", 18530, {"arena", "cond", "weights"}, {}, "image");
    v.snap.items.push_back(arena_item(4 * GiB));
    v.ready();
    v.admitted.store(1);
    std::string reply;
    int st = v.a->order("park", R"({"order_id":"a","items":[{"kind":"arena","bytes":1}]})", &reply);
    CHECK_EQ(st, 409);
    CHECK(reply.find("active") != std::string::npos);
    CHECK_EQ(v.parks.load(), 0);
    v.admitted.store(0);
    st = v.a->order("park", R"({"order_id":"b","items":[{"kind":"arena","bytes":1},{"kind":"cond"}]})", &reply);
    CHECK_EQ(st, 200);
    CHECK_EQ(v.parks.load(), 1);
    CHECK_EQ(v.last.arena_bytes, 1);
    CHECK_EQ(v.last.cond_bytes, INT64_MAX);
    Eng w(t, 300, "radiance-glimmer", 18540, {"kv"});
    w.ready();
    st = w.a->order("park", R"({"order_id":"c","items":[{"kind":"arena","bytes":1},{"kind":"lora_delta","bytes":1}]})", &reply);
    CHECK_EQ(st, 200);
    CHECK(reply.find("unsupported") != std::string::npos);
    CHECK_EQ(w.parks.load(), 0);
}

/* The demander's own free chunks that will not decommit (rung 0b) are left out after one round
 * that freed nothing, so the plan moves on to a peer's layers instead of looping on them
 * (seen live: 354 rounds of "self freed 0.00 GiB"). */
TEST(own_slack_that_frees_nothing_is_left_out_and_the_plan_moves_on) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);   /* headroom 0.75 GiB */
    std::vector<Eng*> peers;
    Eng v(t, 100, "kroma", 18530, {"weights"}, {}, "image");   /* its arena is parked already */
    for (int l = 0; l < 4; ++l) v.snap.items.push_back(layer(l, 1 * GiB));
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "radiance-swift", 18510, {"kv"}, [&](mp::AgentHooks& h) {
        wire(h, &peers);
        h.park = [](const mp::ParkWork&) { return mp::ParkDone{}; };   /* its free chunks never decommit */
    });
    d.snap.items.push_back(item("kv/free_chunks", "kv", mp::Class::Slack, 1 * GiB));
    d.snap.items.back().e.slack = mp::SlackKind::KvChunks;
    d.ready();
    const mp::ClaimResult r = d.a->claim_sync(1 * GiB, "restoring parked layers", 3000);
    REQUIRE(r.granted);
    CHECK(r.rounds >= 2);
    CHECK(r.rounds <= 4);
    CHECK(!v.last.weight_layers.empty());
    d.a->claim_done(r.id);
}

/* A peer whose park orders free nothing at all (its layers refuse, say) is not asked again and
 * again: after three empty answers everything it reports is left out, and the claim stops it
 * (rung 4) instead of looping a few hundred MiB short (seen live: krea2's claim, "radiance-swift
 * parked 0.00 GiB ... short 0.07 GiB" every round). */
TEST(a_peer_that_never_frees_anything_is_stopped_instead_of_asked_forever) {
    Tree t;
    t.card(32 * GiB, 31 * GiB);   /* headroom 0.75 GiB */
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv", "weights"}, [&](mp::AgentHooks& h) {
        h.park = [](const mp::ParkWork&) { return mp::ParkDone{}; };   /* gives nothing back */
    });
    v.snap.items.push_back(item("kv/free_chunks", "kv", mp::Class::Slack, 512 * MiB));
    v.snap.items.back().e.slack = mp::SlackKind::KvChunks;
    v.snap.items.push_back(item("kv/aaaa", "kv", mp::Class::KvIdle, 512 * MiB));
    v.snap.items.back().e.unit = 32 * MiB;
    for (int l = 0; l < 4; ++l) v.snap.items.push_back(layer(l, 1 * GiB));
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "krea2", 18520, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    const mp::ClaimResult r = d.a->claim_sync(1 * GiB + 512 * MiB, "restoring the parked arena", 3000);
    REQUIRE(r.granted);
    CHECK_EQ(r.exits, 1);
    CHECK(v.exited.load());
    CHECK(r.rounds <= 5);
    d.a->claim_done(r.id);
}

/* A claim at the head that is short only because of an active engine, which is itself waiting on
 * a claim of its own queued behind (a parked engine restoring for its waiting request), steps to
 * the back of the queue: the restore is granted at once instead of both waiting for a timeout. */
TEST(a_claim_blocked_on_an_engine_that_waits_on_its_own_claim_steps_aside) {
    Tree t;
    t.card(32 * GiB, 28 * GiB);   /* 4 GiB free, headroom 3.75 */
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv", "weights"});
    for (int l = 0; l < 4; ++l) v.snap.items.push_back(layer(l, 1 * GiB));
    v.waiting.store(1);            /* a request waits for its parked layers */
    v.snap.in_flight = 1;
    v.ready();
    peers.push_back(&v);
    Eng d(t, 200, "krea2", 18520, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    std::atomic<bool> d_done{false};
    std::thread dt([&] { const mp::ClaimResult r = d.a->claim_sync(6 * GiB, "the startup of krea2", 3000); if (r.granted) d.a->claim_done(r.id); d_done.store(true); });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));   /* d is at the head, blocked on v */
    const mp::ClaimResult rv = v.a->claim_sync(2 * GiB, "restoring parked layers", 3000);
    CHECK(rv.granted);
    CHECK(rv.waited_ms < 1500);
    if (rv.granted) v.a->claim_done(rv.id);
    v.waiting.store(0);
    v.snap.in_flight = 0;
    v.a->account_now();
    dt.join();
    CHECK(d_done.load());
}

TEST(rung_4_stops_the_least_recently_used_idle_engine_when_parks_cannot_cover) {
    Tree t;
    t.card(32 * GiB, 30 * GiB);
    std::vector<Eng*> peers;
    /* Two idle image engines with nothing an executor of theirs can park. */
    Eng old(t, 100, "qwen-edit", 18540, {});
    old.snap.items.push_back(item("weights", "weights", mp::Class::Weights, 10 * GiB));
    old.ready();
    Eng recent(t, 101, "kroma", 18530, {});
    recent.snap.items.push_back(item("weights", "weights", mp::Class::Weights, 10 * GiB));
    recent.ready();
    /* Recency from the board record: qwen-edit was used longer ago. */
    old.a->board().update([&](mp::BoardState& s) { s.engine(old.a->token())->last_active_ns = 1; return true; });
    recent.a->board().update([&](mp::BoardState& s) { s.engine(recent.a->token())->last_active_ns = 2; return true; });
    peers = {&old, &recent};
    Eng d(t, 200, "radiance-swift", 18510, {"kv"}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    const mp::ClaimResult r = d.a->claim_sync(9 * GiB, "the startup of radiance-swift", 3000);
    REQUIRE(r.granted);
    CHECK_EQ(r.exits, 1);
    CHECK(old.exited.load());
    CHECK(!recent.exited.load());
    CHECK(old.a->exiting());
    mp::BoardState s;
    REQUIRE(d.a->board().read(&s));
    CHECK(!s.engine(old.a->token()));    /* it left the board (M7) and its process is gone */
    CHECK(s.engine(recent.a->token()));
    d.a->claim_done(r.id);
}

TEST(an_active_victim_is_waited_for_yields_and_then_stops) {
    Tree t;
    t.card(32 * GiB, 30 * GiB);
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv"});
    v.snap.items.push_back(item("weights", "weights", mp::Class::Weights, 16 * GiB));
    v.admitted.store(1);          /* a request in flight */
    v.ready();
    peers = {&v};
    Eng d(t, 200, "krea2", 18520, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    mp::ClaimResult r;
    std::thread demander([&] { r = d.a->claim_sync(16 * GiB, "the startup of krea2", 4000); });
    /* The claim names the active engine as the one it is blocked on; the victim's board tick sees
     * it and yields: admission held. */
    bool held = false;
    for (int k = 0; k < 400 && !held; ++k) {
        v.a->board_tick();
        held = v.holds.load() > 0;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(held);
    CHECK_EQ(v.a->model_state(), std::string("yielding"));
    CHECK(!v.exited.load());
    /* The running request finishes with nothing waiting: the engine is idle and the next round
     * stops it. */
    v.admitted.store(0);
    demander.join();
    CHECK(r.granted);
    CHECK_EQ(r.exits, 1);
    CHECK(v.exited.load());
}

TEST(a_yield_that_would_lose_waiting_requests_ends_and_the_claim_times_out) {
    Tree t;
    t.card(32 * GiB, 30 * GiB);
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv"});
    v.snap.items.push_back(item("weights", "weights", mp::Class::Weights, 16 * GiB));
    v.admitted.store(1);
    v.ready();
    peers = {&v};
    Eng d(t, 200, "krea2", 18520, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    mp::ClaimResult r;
    std::thread demander([&] { r = d.a->claim_sync(20 * GiB, "the startup of krea2", 800); });
    for (int k = 0; k < 400 && v.holds.load() == 0; ++k) {
        v.a->board_tick();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(v.holds.load() > 0);
    /* The running request ends, but one arrived meanwhile and waits: stopping would lose it. */
    v.waiting.store(1);
    v.admitted.store(0);
    for (int k = 0; k < 100 && v.releases.load() == 0; ++k) {
        v.a->board_tick();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(v.releases.load() > 0);
    CHECK(v.a->model_state() != std::string("yielding"));
    demander.join();
    CHECK(!r.granted);
    CHECK(r.why.find("no memory within") != std::string::npos);
    CHECK(!v.exited.load());
    mp::BoardState s;
    REQUIRE(d.a->board().read(&s));
    CHECK(s.claims.empty());   /* the refused claim left the queue */
}

TEST(a_victim_that_dies_is_pruned_and_its_memory_counted_once_freed) {
    Tree t;
    t.card(32 * GiB, 30 * GiB);
    std::vector<Eng*> peers;
    Eng v(t, 100, "qwen-edit", 18540, {});
    v.snap.items.push_back(item("weights", "weights", mp::Class::Weights, 15 * GiB));
    v.ready();
    peers = {&v};
    Eng d(t, 200, "krea2", 18520, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    /* It dies (kill -9) before the claim: no answer, pruned, and the driver frees its memory. */
    v.exited.store(true);
    t.kill(100);
    t.give_back(15 * GiB);
    const mp::ClaimResult r = d.a->claim_sync(10 * GiB, "the startup of krea2", 2000);
    CHECK(r.granted);
    CHECK_EQ(r.exits, 0);
    mp::BoardState s;
    REQUIRE(d.a->board().read(&s));
    CHECK_EQ(s.engines.size(), (size_t)1);
}

TEST(a_demander_that_dies_mid_claim_leaves_no_claim_and_the_next_one_proceeds) {
    Tree t;
    t.card(32 * GiB, 30 * GiB);
    std::vector<Eng*> peers;
    Eng v(t, 100, "radiance-swift", 18510, {"kv"});
    v.snap.items.push_back(item("weights", "weights", mp::Class::Weights, 16 * GiB));
    v.ready();
    /* A demander queued a claim and was killed while arbitrating. */
    t.process(300, "8000");
    v.a->board().update([](mp::BoardState& s) {
        s.engines.push_back(engine(300, "8000", "krea2"));
        mp::BoardClaim c = claim("c-300-1", 300, "8000", 1);
        c.state = "arbitrating";
        c.bytes = 20 * GiB;
        s.claims.push_back(c);
        return true;
    });
    t.kill(300);
    v.a->board_tick();     /* any access prunes it */
    mp::BoardState s;
    REQUIRE(v.a->board().read(&s));
    CHECK(s.claims.empty());
    CHECK_EQ(s.engines.size(), (size_t)1);
    /* Its would-be victim was never touched and still serves; the next claim is at the head. */
    CHECK_EQ(v.parks.load(), 0);
    peers = {&v};
    Eng d(t, 200, "kroma", 18530, {}, [&](mp::AgentHooks& h) { wire(h, &peers); });
    d.ready();
    const mp::ClaimResult r = d.a->claim_sync(1 * GiB, "the startup of kroma", 2000);
    CHECK(r.granted);
}

TEST(orders_are_idempotent_by_id_and_stale_epochs_and_active_exits_are_refused) {
    Tree t;
    t.card(32 * GiB, 20 * GiB);
    Eng v(t, 100, "radiance-swift", 18510, {"kv"});
    v.snap.items.push_back(item("kv/aaaa", "kv", mp::Class::KvIdle, 2 * GiB));
    v.ready();
    const std::string park = Json{{"order_id", "c-9-1/0"}, {"claim_id", "c-9-1"}, {"engine_epoch", 0},
                                  {"items", Json::array({Json{{"kind", "kv_idle"}, {"bytes", GiB}, {"older_than_ns", 5}}})}}.dump();
    std::string r1, r2, r3;
    CHECK_EQ(v.a->order("park", park, &r1), 200);
    CHECK_EQ(v.a->order("park", park, &r2), 200);
    CHECK_EQ(r1, r2);                     /* the stored reply, not a second park */
    CHECK_EQ(v.parks.load(), 1);
    CHECK_EQ(v.a->engine_epoch(), (uint64_t)1);
    /* Planned over the report before that park: stale. */
    const std::string stale = Json{{"order_id", "c-9-2/0"}, {"engine_epoch", 0},
                                   {"items", Json::array({Json{{"kind", "slack"}}})}}.dump();
    CHECK_EQ(v.a->order("park", stale, &r3), 409);
    CHECK(r3.find("stale_epoch") != std::string::npos);
    /* Weights are refused as unsupported before Stage 5. */
    const std::string weights = Json{{"order_id", "c-9-3/0"}, {"engine_epoch", 1},
                                     {"items", Json::array({Json{{"kind", "weights_tail"}, {"bytes", GiB}}})}}.dump();
    std::string r4;
    CHECK_EQ(v.a->order("park", weights, &r4), 200);
    CHECK(r4.find("unsupported") != std::string::npos);
    /* An exit while a request waits: 409 active, and the engine keeps serving. */
    v.waiting.store(1);
    std::string r5;
    CHECK_EQ(v.a->order("exit", Json{{"order_id", "c-9-4/0"}}.dump(), &r5), 409);
    CHECK(r5.find("\"active\"") != std::string::npos);
    CHECK(!v.a->exiting());
    v.waiting.store(0);
    std::string r6;
    CHECK_EQ(v.a->order("exit", Json{{"order_id", "c-9-5/0"}}.dump(), &r6), 200);
    CHECK(v.a->exiting());
    std::string r7;
    CHECK_EQ(v.a->order("park", Json{{"order_id", "c-9-6/0"}}.dump(), &r7), 410);
    /* activate and a malformed body. */
    std::string r8;
    CHECK_EQ(v.a->order("park", "[1,2]", &r8), 400);
}

TEST(the_startup_overhead_is_learned_on_the_board) {
    Tree t;
    t.card(32 * GiB, 0);
    Eng v(t, 100, "krea2", 18520, {});
    v.ready();
    CHECK_EQ(v.a->observed_overhead(), (int64_t)0);
    v.a->record_startup(22 * GiB, 22 * GiB + 400 * MiB);
    CHECK_EQ(v.a->observed_overhead(), 400 * MiB);
    v.a->record_startup(22 * GiB, 22 * GiB + 200 * MiB);   /* EWMA, weight 0.5 */
    CHECK_EQ(v.a->observed_overhead(), 300 * MiB);
}

TEST(the_report_names_the_board_state_and_claims) {
    Tree t;
    t.card(32 * GiB, 16 * GiB);
    Eng v(t, 100, "radiance-swift", 18510, {"kv"});
    v.ready();
    Json j = Json::parse(v.a->report(false));
    CHECK_EQ(j.value("shadow", true), false);
    CHECK_EQ(j.value("state", std::string()), std::string("warm"));
    CHECK_EQ(j.value("in_flight", -1), 0);
    CHECK(j["executors"].is_array() && j["executors"].size() == 1);
    v.a->activate();
    v.admitted.store(2);
    j = Json::parse(v.a->report(false));
    CHECK_EQ(j.value("state", std::string()), std::string("active"));
    CHECK_EQ(j.value("in_flight", 0), 2);
    v.a->board_tick();
    mp::BoardState s;
    REQUIRE(v.a->board().read(&s));
    REQUIRE(s.engine(v.a->token()));
    CHECK_EQ(s.engine(v.a->token())->state, std::string("active"));
    CHECK_EQ(s.engine(v.a->token())->in_flight, 2);
    v.a->leave();
    REQUIRE(v.a->board().read(&s));
    CHECK(s.engines.empty());
}

RAD_TEST_MAIN()
