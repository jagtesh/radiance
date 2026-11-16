/* agent.cpp -- see agent.h. */
#include "mempress/agent.h"

#include "mempress/clock.h"
#include "device/device.h"
#include "mempress/hostbudget.h"
#include "rad_internal.h"

#include "cpp-httplib/httplib.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <filesystem>

namespace rad::mp {
namespace {

namespace fs = std::filesystem;
using Json = Agent::Json;

/* The nearest existing directory at or above `p`, so a spill dir not created yet still measures
 * the filesystem it will live on. */
std::string existing_ancestor(std::string p) {
    std::error_code ec;
    fs::path q = p.empty() ? fs::path(".") : fs::path(p);
    for (int i = 0; i < 64 && !q.empty(); ++i) {
        if (fs::exists(q, ec)) return q.string();
        if (!q.has_parent_path() || q.parent_path() == q) break;
        q = q.parent_path();
    }
    return ".";
}

bool http_post(int port, const std::string& path, const std::string& body, int64_t timeout_ms, int* status,
               std::string* reply) {
    httplib::Client c("127.0.0.1", port);
    const auto t = std::chrono::milliseconds(std::max<int64_t>(timeout_ms, 1));
    c.set_connection_timeout(t);
    c.set_read_timeout(t);
    c.set_write_timeout(t);
    const auto r = c.Post(path.c_str(), body, "application/json");
    if (!r) return false;
    *status = r->status;
    *reply = r->body;
    return true;
}

bool http_fetch(int port, int64_t timeout_ms, std::string* body) {
    httplib::Client c("127.0.0.1", port);
    const auto t = std::chrono::milliseconds(std::max<int64_t>(timeout_ms, 1));
    c.set_connection_timeout(t);
    c.set_read_timeout(t);
    c.set_write_timeout(t);
    const auto r = c.Get("/admin/mem");
    if (!r || r->status != 200) return false;
    *body = r->body;
    return true;
}

std::string gib(int64_t b) { return fmt("%.2f GiB", (double)b / (double)(1ll << 30)); }

const char* level_name(Level l) { return name(l); }

/* A Prometheus label value. */
std::string esc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '\\' || c == '"') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    return o;
}

}  /* namespace */

/* ------------------------------------------------------------------ extents as JSON */

Json Agent::extent_json(const Extent& e) {
    return Json{{"id", e.id}, {"gen", e.gen}, {"class", name(e.cls)}, {"state", name(e.state)}, {"tier", name(e.tier)},
                {"bytes", e.bytes}, {"vram_bytes", e.vram_bytes}, {"host_bytes", e.host_bytes},
                {"last_use_ns", e.last_use_ns}, {"pins", e.pins}, {"clean", e.clean}, {"source", name(e.source)},
                {"owner_sub", e.owner_sub}, {"slack", (int)e.slack}, {"weight", (int)e.weight}, {"depth", e.depth},
                {"unit", e.unit}, {"last_restore_ns", e.last_restore_ns}};
}

Extent Agent::extent_from(const Json& j) {
    Extent e;
    auto str = [&](const char* k) { return j.contains(k) && j[k].is_string() ? j[k].get<std::string>() : std::string(); };
    e.id = j.value("id", (uint64_t)0);
    e.gen = j.value("gen", (uint32_t)0);
    const std::string c = str("class"), s = str("state"), t = str("tier"), src = str("source");
    for (Class k : {Class::Slack, Class::KvIdle, Class::Cond, Class::Weights, Class::Working}) if (c == name(k)) e.cls = k;
    for (int i = 0; i <= (int)State::Absent; ++i) if (s == name((State)i)) e.state = (State)i;
    for (int i = 0; i <= (int)Tier::None; ++i) if (t == name((Tier)i)) e.tier = (Tier)i;
    for (int i = 0; i < kSources; ++i) if (src == name((Source)i)) e.source = (Source)i;
    e.bytes = j.value("bytes", (int64_t)0);
    e.vram_bytes = j.value("vram_bytes", (int64_t)0);
    e.host_bytes = j.value("host_bytes", (int64_t)0);
    e.last_use_ns = j.value("last_use_ns", (uint64_t)0);
    e.pins = j.value("pins", (uint32_t)0);
    e.clean = j.value("clean", false);
    e.owner_sub = j.value("owner_sub", (uint64_t)0);
    e.slack = (SlackKind)j.value("slack", 0);
    e.weight = (WeightKind)j.value("weight", 0);
    e.depth = j.value("depth", (uint32_t)0);
    e.unit = j.value("unit", (int64_t)0);
    e.last_restore_ns = j.value("last_restore_ns", (uint64_t)0);
    return e;
}

/* ------------------------------------------------------------------ lifecycle */

Agent::Agent(AgentConfig cfg, AgentHooks hooks, JobQueue* jobs)
    : cfg_(std::move(cfg)), hooks_(std::move(hooks)), clock_offset_(boot_minus_mono_ns()) {
    if (!jobs) own_jobs_ = std::make_unique<JobQueue>(cfg_.job_queue);
    jobs_ = jobs ? jobs : own_jobs_.get();
    if (cfg_.pid <= 0) cfg_.pid = (int64_t)::getpid();
    if (!hooks_.fetch) hooks_.fetch = http_fetch;
    if (!hooks_.post) hooks_.post = http_post;
}

Agent::~Agent() { stop(); }

void Agent::start() {
    if (control_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(cmu_);
        stop_ = false;
    }
    control_ = std::thread([this] { control(); });
    {
        std::lock_guard<std::mutex> lk(qmu_);
        qstop_ = false;
    }
    if (!claimer_.joinable()) claimer_ = std::thread([this] { claimer(); });
}

void Agent::stop() {
    {
        std::lock_guard<std::mutex> lk(cmu_);
        stop_ = true;
    }
    ccv_.notify_all();
    if (control_.joinable()) control_.join();
    abort_claims_.store(true);
    {
        std::lock_guard<std::mutex> lk(qmu_);
        qstop_ = true;
    }
    qcv_.notify_all();
    if (claimer_.joinable()) claimer_.join();
    if (restore_claimer_.joinable()) restore_claimer_.join();
    leave();
}

/* ------------------------------------------------------------------ loop thread */

void Agent::tick() {
    uint64_t last;
    {
        std::lock_guard<std::mutex> lk(mu_);
        last = account_mono_;
    }
    if (last == 0 || mono_ns() - last >= (uint64_t)std::max<int64_t>(cfg_.account_ms, 1) * 1000000ull) account_now();
}

void Agent::account_now() {
    if (!hooks_.account) return;
    const uint64_t t0 = mono_ns();
    Snapshot s = hooks_.account();
    sync(s);
    std::lock_guard<std::mutex> lk(mu_);
    account_us_ = (int64_t)((mono_ns() - t0) / 1000);
    ++accounts_;
}

void Agent::sync(const Snapshot& s) {
    std::lock_guard<std::mutex> lk(mu_);
    std::map<std::string, uint64_t> seen;
    for (const Item& it0 : s.items) {
        Item it = it0;
        if (it.e.last_use_ns) it.e.last_use_ns = from_mono(it.e.last_use_ns, clock_offset_);
        if (it.e.last_restore_ns) it.e.last_restore_ns = from_mono(it.e.last_restore_ns, clock_offset_);
        uint64_t id = 0;
        auto k = ids_.find(it.key);
        if (k != ids_.end() && table_.update(k->second, [&](Extent& e) {
                const uint64_t keep_id = e.id;
                const uint32_t keep_gen = e.gen;
                e = it.e;
                e.id = keep_id;
                e.gen = keep_gen;
            }))
            id = k->second;
        else
            id = table_.add(it.e);
        seen[it.key] = id;
        meta_[id] = std::move(it);
    }
    for (const auto& kv : ids_)
        if (!seen.count(kv.first)) {
            table_.remove(kv.second);
            meta_.erase(kv.second);
        }
    ids_ = std::move(seen);
    snap_ = s;
    snap_.items.clear();
    account_mono_ = mono_ns();
}

void Agent::shadow(ShadowEvent ev) {
    Pending p;
    p.ev = std::move(ev);
    p.mine = table_.snapshot();
    {
        std::lock_guard<std::mutex> lk(mu_);
        p.in_flight = snap_.in_flight;
        p.last_active = snap_.last_active_mono ? from_mono(snap_.last_active_mono, clock_offset_) : 0;
    }
    p.committed = 0;
    for (const Extent& e : p.mine) p.committed += e.vram_bytes;
    {
        std::lock_guard<std::mutex> lk(cmu_);
        pending_.push_back(std::move(p));
    }
    ccv_.notify_all();
}

/* ------------------------------------------------------------------ control thread */

Agent::Facts Agent::measure() const {
    Facts f;
    f.vram = probe_vram(cfg_.roots);
    const std::string pci = fs::path(cfg_.roots.device).filename().string();
    if (!pci.empty()) {
        const std::vector<int64_t> me{cfg_.pid};
        int64_t r = 0, sh = 0;
        for (const ClientVram& c : resident_clients(pci, cfg_.roots.proc, &me)) { r += c.resident; sh += c.shared; }
        f.self_resident = r;
        f.self_shared = sh;
    }
    f.clients_resident = f.vram.resident_clients;
    f.host = probe_host(cfg_.roots, 0);
    f.disk = probe_fs(existing_ancestor(cfg_.spill_dir));
    f.shm = probe_fs(cfg_.shm_dir);
    f.at_ns = now_ns();
    f.valid = true;
    return f;
}

void Agent::probe_now() {
    Facts f = measure();
    const PolicyParams& prm = cfg_.params;
    TierInput t{std::max<int64_t>(f.vram.total, 0), std::max<int64_t>(f.vram.free, 0), prm.vram_reserve, 0,
                prm.vram_watermark_floor};
    const Pressure pv = pressure(t, 0, 0, false, prm);
    if (f.vram.total > 0) vram_level_.store((uint8_t)pv.level, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(mu_);
    facts_ = f;
}

int64_t Agent::reclaim_local(int64_t bytes, const char* why) {
    if (!hooks_.reclaim || bytes <= 0) return 0;
    const int64_t got = hooks_.reclaim(bytes, why);
    reclaims_.fetch_add(1, std::memory_order_relaxed);
    if (got > 0) reclaim_bytes_.fetch_add(got, std::memory_order_relaxed);
    return got;
}

void Agent::control() {
    using Clock = std::chrono::steady_clock;
    auto next_probe = Clock::now();
    auto next_board = Clock::now();
    for (;;) {
        Pending p;
        bool have = false;
        uint64_t exit_at = 0;
        {
            std::unique_lock<std::mutex> lk(cmu_);
            const auto until = std::min(next_probe, on_board() || hooks_.manager_event ? next_board : next_probe);
            ccv_.wait_until(lk, exit_at_mono_ ? std::min(until, Clock::now() + std::chrono::milliseconds(20)) : until,
                            [&] { return stop_ || !pending_.empty() || publish_due_.load(); });
            if (stop_) return;
            if (!pending_.empty()) {
                p = std::move(pending_.front());
                pending_.pop_front();
                have = true;
            }
            exit_at = exit_at_mono_;
        }
        /* An accepted exit order (M7): the reply has gone; stop the engine. */
        if (exit_at && mono_ns() >= exit_at) {
            {
                std::lock_guard<std::mutex> lk(cmu_);
                exit_at_mono_ = 0;
            }
            if (hooks_.exit) hooks_.exit();
        }
        if (have) {
            try { run_shadow(p); }
            catch (const std::exception& e) { RAD_WARN("mem: shadow plan failed: %s", e.what()); }
            continue;
        }
        if ((on_board() || hooks_.manager_event) && (Clock::now() >= next_board || publish_due_.load())) {
            try { board_tick(); }
            catch (const std::exception& e) { RAD_WARN("mem: board: %s", e.what()); }
            next_board = Clock::now() + std::chrono::milliseconds(std::max<int64_t>(cfg_.board_poll_ms, 1));
        }
        if (Clock::now() >= next_probe) {
            probe_now();
            next_probe = Clock::now() + std::chrono::milliseconds(std::max<int64_t>(cfg_.probe_ms, 1));
        }
    }
}

int Agent::drain_shadow() {
    int n = 0;
    for (;;) {
        Pending p;
        {
            std::lock_guard<std::mutex> lk(cmu_);
            if (pending_.empty()) break;
            p = std::move(pending_.front());
            pending_.pop_front();
        }
        run_shadow(p);
        ++n;
    }
    return n;
}

std::vector<EngineView> Agent::peer_views(int first_id, std::vector<std::string>* why) {
    std::vector<EngineView> out;
    if (!hooks_.peers) return out;
    int id = first_id;
    for (const Peer& peer : hooks_.peers()) {
        if (peer.pid == cfg_.pid || peer.port <= 0) continue;
        std::string body;
        if (!hooks_.fetch(peer.port, cfg_.report_timeout_ms, &body)) {
            /* §5.4 step 3: no answer is treated as active, so nothing of it is planned. */
            if (why) why->push_back(peer.model + " did not answer /admin/mem (treated as active)");
            EngineView g;
            g.id = id++;
            g.model = peer.model;
            g.in_flight = 1;
            out.push_back(std::move(g));
            continue;
        }
        const Json j = Json::parse(body, nullptr, false);
        if (!j.is_object()) {
            if (why) why->push_back(peer.model + " answered /admin/mem without a JSON object");
            continue;
        }
        EngineView g;
        g.id = id++;
        g.model = j.value("model", peer.model);
        g.in_flight = j.value("in_flight", 0);
        g.last_active_ns = j.value("last_active_ns", (uint64_t)0);
        if (j.contains("extents") && j["extents"].is_array())
            for (const auto& x : j["extents"]) {
                Extent e = extent_from(x);
                g.committed += e.vram_bytes;
                g.extents.push_back(e);
            }
        out.push_back(std::move(g));
    }
    return out;
}

void Agent::run_shadow(const Pending& p) {
    const uint64_t now = now_ns();
    const VramFacts v = probe_vram(cfg_.roots);
    Json rec = {{"at_ns", now}, {"what", p.ev.what}, {"demand", p.ev.demand}, {"lease_did", p.ev.lease_did}};
    if (p.ev.demand <= 0) {
        /* Growth: claims are on demand (§6.5 row 27), so the manager would move nothing. */
        if (p.ev.demand == 0)
            RAD_INFO("mem: shadow: %s leaves this engine's KV cache as it is (%s); the manager would move nothing",
                     p.ev.what.c_str(), p.ev.lease_did.c_str());
        else
            RAD_INFO("mem: shadow: %s gives this engine %s back (%s); the manager would move nothing: memory is "
                     "claimed when a request needs it", p.ev.what.c_str(), gib(-p.ev.demand).c_str(), p.ev.lease_did.c_str());
        rec["plan"] = Json{{"need", 0}, {"items", Json::array()}};
        shadow_plans_.fetch_add(1);
        std::lock_guard<std::mutex> lk(mu_);
        last_shadow_ = rec;
        return;
    }
    std::vector<EngineView> views;
    EngineView self;
    self.id = 0;
    self.model = cfg_.model;
    self.in_flight = p.in_flight;
    self.last_active_ns = p.last_active;
    self.committed = p.committed;
    self.extents = p.mine;
    views.push_back(self);
    std::vector<std::string> why;
    for (EngineView& g : peer_views(1, &why)) views.push_back(std::move(g));

    constexpr int kDemander = -1;   /* the engine GpuLease is admitting: not serving, no extents */
    TierInput t;
    t.capacity = std::max<int64_t>(v.total, 0);
    t.free = std::max<int64_t>(v.free, 0);
    t.reserve = cfg_.params.vram_reserve;
    t.watermark_floor = cfg_.params.vram_watermark_floor;
    const int64_t parkable = parkable_vram(kDemander, views);
    const Pressure pr = pressure(t, p.ev.demand, parkable, true, cfg_.params);
    const int64_t slack = claim_slack(pr.watermark, cfg_.params);
    const int64_t need = pr.need > 0 ? pr.need + slack : 0;
    const Plan plan = plan_vram(need, kDemander, views, cfg_.calib, cfg_.params, now, true);

    /* One phrase per rung and class: bytes, how many extents, and for KV how many conversations. */
    struct Agg { int64_t bytes = 0; int n = 0; int partial = 0; };
    std::map<std::pair<int, std::string>, Agg> by;
    Json items = Json::array();
    for (const PlanItem& it : plan.items) {
        const EngineView* g = nullptr;
        for (const auto& x : views) if (x.id == it.engine) g = &x;
        std::string label = name(it.cls);
        if (g && it.engine == 0) {
            std::lock_guard<std::mutex> lk(mu_);
            auto m = meta_.find(it.extent);
            if (m != meta_.end() && it.cls != Class::KvIdle) label = m->second.kind;
        }
        Agg& a = by[{(int)it.rung, (g ? g->model : std::string("?")) + " " + label}];
        a.bytes += it.bytes;
        ++a.n;
        if (it.partial) ++a.partial;
        items.push_back({{"engine", g ? g->model : std::string("?")}, {"extent", it.extent}, {"class", name(it.cls)},
                         {"rung", name(it.rung)}, {"bytes", it.bytes}, {"partial", it.partial}});
        RAD_DEBUG("mem: shadow:   rung %s %s extent %llu %s%s", name(it.rung), g ? g->model.c_str() : "?",
                  (unsigned long long)it.extent, gib(it.bytes).c_str(), it.partial ? " (part)" : "");
    }
    std::string took;
    for (const auto& kv : by) {
        if (!took.empty()) took += ", ";
        took += fmt("rung %s %s %s", name((Rung)kv.first.first), kv.first.second.c_str(), gib(kv.second.bytes).c_str());
        if (kv.second.n > 1) took += fmt(" in %d", kv.second.n);
        if (kv.second.partial) took += fmt(" (%d in part)", kv.second.partial);
    }
    for (int id : plan.stop) {
        for (const auto& x : views) if (x.id == id) took += (took.empty() ? "" : ", ") + std::string("rung 4 exit ") + x.model;
    }
    std::string peers_note;
    for (const auto& w : why) peers_note += "; " + w;
    RAD_INFO("mem: shadow: %s takes %s; card free %s, headroom %s, watermark %s -> need %s (+%s slack); the manager "
             "would %s%s. GpuLease instead: %s%s",
             p.ev.what.c_str(), gib(p.ev.demand).c_str(), gib(t.free).c_str(), gib(pr.headroom).c_str(),
             gib(pr.watermark).c_str(), gib(std::max<int64_t>(pr.need, 0)).c_str(), gib(slack).c_str(),
             need <= 0 ? "move nothing: the headroom covers it" : ("take " + gib(plan.freed) + ": " + took).c_str(),
             plan.shortfall > 0 ? (", short " + gib(plan.shortfall)).c_str() : "",
             p.ev.lease_did.c_str(), peers_note.c_str());
    rec["card"] = {{"free", t.free}, {"headroom", pr.headroom}, {"watermark", pr.watermark}, {"level", level_name(pr.level)}};
    rec["plan"] = {{"need", need}, {"slack", slack}, {"freed", plan.freed}, {"shortfall", plan.shortfall},
                   {"items", items}, {"engines", (int)views.size()}};
    if (!why.empty()) rec["peers"] = why;
    shadow_plans_.fetch_add(1);
    std::lock_guard<std::mutex> lk(mu_);
    last_shadow_ = rec;
}

Json Agent::last_shadow() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_shadow_.is_null() ? Json::object() : last_shadow_;
}

/* ------------------------------------------------------------------ the report (§10.1) */

std::string Agent::report(bool fresh) {
    bool stale = false;
    if (fresh) stale = !jobs_->call([this] { account_now(); }, cfg_.report_timeout_ms);
    Json j = report_json();
    if (stale) j["stale"] = true;
    return j.dump();
}

Json Agent::report_json() { return build_report(measure()); }

Json Agent::build_report(const Facts& f, bool full) {
    std::vector<Extent> ext = table_.snapshot();
    Snapshot s;
    std::map<uint64_t, Item> meta;
    uint64_t account_mono;
    int64_t account_us, accounts;
    {
        std::lock_guard<std::mutex> lk(mu_);
        s = snap_;
        meta = meta_;
        account_mono = account_mono_;
        account_us = account_us_;
        accounts = accounts_;
    }
    int64_t by_class[10] = {}, committed = 0;
    for (const Extent& e : ext) {
        by_class[(int)e.cls < 10 ? (int)e.cls : 9] += e.vram_bytes;
        committed += e.vram_bytes;
    }
    std::vector<EngineView> me(1);
    me[0].id = 0;
    me[0].in_flight = s.in_flight;
    me[0].extents = ext;
    const int64_t parkable = parkable_vram(-1, me);

    const PolicyParams& prm = cfg_.params;
    auto tier = [&](int64_t capacity, int64_t free, int64_t reserve, int64_t floor, int64_t x) {
        TierInput t{std::max<int64_t>(capacity, 0), std::max<int64_t>(free, 0), reserve, 0, floor};
        return pressure(t, 0, x, false, prm);
    };
    const Pressure pv = tier(f.vram.total, f.vram.free, prm.vram_reserve, prm.vram_watermark_floor, parkable);
    const Pressure ph = tier(f.host.mem_total, f.host.available, prm.host_reserve, prm.host_watermark_floor, 0);
    const Pressure pd = tier(f.disk.total, f.disk.free, prm.disk_reserve, prm.disk_watermark_floor, 0);

    /* §3.1: what sysfs shows used beyond the engines' reports. From one engine: beyond this
     * engine's extents and every other live client's resident VRAM. Split into this process's
     * driver share (the kernel's count of it beyond its own ledger: contexts, code objects, a
     * plugin's own hipMalloc) and what no live client holds: the driver's own reservations and
     * VRAM still draining from exited processes. */
    const int64_t used = f.vram.used;
    const int64_t others = f.clients_resident >= 0 && f.self_resident >= 0 ? std::max<int64_t>(0, f.clients_resident - f.self_resident) : 0;
    const int64_t driver = f.self_resident >= 0 ? f.self_resident - committed : 0;
    const int64_t draining = used >= 0 && f.clients_resident >= 0 ? std::max<int64_t>(0, used - f.clients_resident) : 0;
    const int64_t unaccounted = used >= 0 ? used - committed - others : 0;

    std::string token = token_.empty() ? std::to_string(cfg_.pid) + "-" + process_identity(cfg_.pid, cfg_.roots.proc) : token_;
    const Load ld = load_now();
    const bool is_busy = busy();
    Json j;
    j["schema"] = 2;
    /* Stage 4: plans across engines are carried out when the engine is on the board. */
    j["shadow"] = !on_board();
    j["board"] = on_board() ? Json{{"path", board_.path()}, {"epoch", board_.peek_epoch()}} : Json();
    j["executors"] = cfg_.executors;
    j["model"] = cfg_.model;
    j["kind"] = cfg_.kind;
    j["token"] = token;
    j["pid"] = cfg_.pid;
    j["port"] = cfg_.port;
    j["state"] = on_board() || ready_.load() || exiting_.load() ? model_state() : s.state;
    j["runnable"] = ready_.load() && !exiting_.load() && weights_state() == Weights::Resident;
    j["supported"] = s.supported;
    /* Admitted and waiting requests (a request line just parsed counts as one): what an arbiter
     * reads as active (I1). */
    j["in_flight"] = is_busy ? std::max<int64_t>({(int64_t)1, ld.admitted + ld.waiting, (int64_t)s.in_flight}) : 0;
    j["admission"] = {{"admitted", ld.admitted}, {"waiting", ld.waiting}};
    j["engine_epoch"] = engine_epoch_.load();
    uint64_t last_active = s.last_active_mono ? from_mono(s.last_active_mono, clock_offset_) : 0;
    if (const uint64_t a = last_activate_mono_.load()) last_active = std::max(last_active, from_mono(a, clock_offset_));
    j["last_active_ns"] = last_active;
    j["now_ns"] = f.at_ns;

    Json vself = {{"committed", committed}, {"working", by_class[(int)Class::Working]}, {"slack", by_class[(int)Class::Slack]},
                  {"kv_idle", by_class[(int)Class::KvIdle]}, {"cond", by_class[(int)Class::Cond]},
                  {"weights", by_class[(int)Class::Weights]}, {"va_reserved", s.va_reserved},
                  {"unaccounted", driver}, {"resident", f.self_resident}, {"resident_shared", f.self_shared},
                  {"device_ledger", s.device_bytes}};
    Json tiers;
    tiers["vram"] = {{"capacity", f.vram.total}, {"free", f.vram.free}, {"reserve", prm.vram_reserve}, {"claims", 0},
                     {"headroom", pv.headroom}, {"watermark", pv.watermark}, {"level", level_name(pv.level)},
                     {"parkable", parkable}, {"self", vself}};
    Json by_tag = Json::array();
    int64_t store_snapshot = 0;
    for (const PinRow& r : host_budget().rows()) {
        by_tag.push_back({{"tag", r.tag}, {"kind", r.kind == 3 ? "mapped" : "pinned"}, {"use", name(r.use)},
                          {"bytes", r.bytes}, {"count", r.count}, {"file_bytes", r.file_bytes}});
    }
    for (const Extent& e : ext) if (e.cls == Class::KvIdle && e.vram_bytes == 0) store_snapshot += e.host_bytes;
    (void)store_snapshot;
    int64_t ledger_pinned = 0, ledger_mapped = 0;
    rad_dev_alloc_totals(1 /* RAD_MEM_HOST_PINNED */, &ledger_pinned, nullptr);
    rad_dev_alloc_totals(3 /* RAD_MEM_HOST_MAPPED */, &ledger_mapped, nullptr);
    tiers["host"] = {{"capacity", f.host.mem_total}, {"available", f.host.available}, {"reserve", prm.host_reserve},
                     {"headroom", ph.headroom}, {"level", level_name(ph.level)}, {"cgroup_room", f.host.cgroup_room},
                     {"self", {{"pinned", host_budget().pinned()}, {"floor", host_budget().floor()},
                               {"peak", host_budget().peak()},
                               {"store", {{"kv", s.store_kv}, {"snapshot", s.store_snapshot}, {"weights", 0}, {"delta", 0},
                                          {"pinned", s.store_pinned}}},
                               /* The device layer's own count: more than `pinned` names an
                                * allocation that bypassed the budget. */
                               {"ledger", ledger_pinned + ledger_mapped},
                               {"untracked_frees", host_budget().untracked_frees()},
                               {"by_tag", by_tag}}}};
    tiers["shm"] = {{"free", f.shm.free}};
    tiers["disk"] = {{"path", existing_ancestor(cfg_.spill_dir)}, {"capacity", f.disk.total}, {"free", f.disk.free},
                     {"reserve", prm.disk_reserve}, {"level", level_name(pd.level)}, {"tmpfs", f.disk.tmpfs},
                     {"self", {{"spill", 0}}}};
    j["tiers"] = tiers;

    const double pct = used > 0 ? 100.0 * (double)(f.self_resident - committed) / (double)used : 0.0;
    j["accounting"] = {
        {"sysfs_used", used}, {"extents", committed}, {"unaccounted", unaccounted},
        {"unaccounted_driver", driver}, {"draining", draining}, {"others_resident", others},
        {"clients_resident", f.clients_resident}, {"self_resident", f.self_resident},
        /* extents + unaccounted + others = sysfs used, by construction; the independent check is
         * this engine's extents against the kernel's own count of it (fdinfo), as a share of the
         * card's used VRAM. */
        {"extents_vs_fdinfo_pct", pct},
        {"device_ledger_minus_extents", s.device_bytes - committed},
        {"account_age_ms", account_mono ? (int64_t)((mono_ns() - account_mono) / 1000000) : -1},
        {"account_us", account_us}, {"accounts", accounts}};

    int lr = 0;
    for (const Extent& e : ext) if (e.cls == Class::Weights && e.state == State::Resident) ++lr;
    if (s.regions.is_object()) j["regions"] = s.regions;
    if (s.weights.is_object()) j["weights"] = s.weights;
    else j["weights"] = {{"groups", s.weight_groups}, {"resident", lr}, {"parked", Json::array()}};

    /* Conversations: the most recently used first, at most --mem-report-conversations. */
    std::vector<std::pair<const Extent*, const Item*>> convs;
    for (const Extent& e : ext) {
        auto m = meta.find(e.id);
        if (m != meta.end() && !m->second.conv.empty()) convs.push_back({&e, &m->second});
    }
    std::stable_sort(convs.begin(), convs.end(), [](const auto& a, const auto& b) { return a.first->last_use_ns > b.first->last_use_ns; });
    Json conv = Json::array();
    int64_t conv_bytes = 0;
    for (const auto& c : convs) conv_bytes += c.first->vram_bytes;
    for (size_t i = 0; full && i < convs.size() && i < cfg_.report_conversations; ++i) {
        const Extent& e = *convs[i].first;
        conv.push_back({{"id", convs[i].second->conv}, {"tokens", convs[i].second->tokens}, {"last_use_ns", e.last_use_ns},
                        {"idle_s", e.last_use_ns && f.at_ns > e.last_use_ns ? (double)(f.at_ns - e.last_use_ns) / 1e9 : 0.0},
                        {"vram_bytes", e.vram_bytes}, {"host_bytes", e.host_bytes}, {"disk_bytes", 0},
                        {"state", name(e.state)}, {"pins", e.pins}, {"depth", e.depth}});
    }
    j["kv"] = {{"chunks", {{"total", s.kv_chunks.total}, {"committed", s.kv_chunks.committed}, {"free", s.kv_chunks.free},
                           {"bytes", s.kv_chunks.block_bytes}}},
               {"conversations_total", (int64_t)convs.size()}, {"conversations_vram", conv_bytes},
               {"conversations", conv}};
    Json other = Json::array(), all = Json::array();
    for (const Extent& e : ext) {
        if (!full) break;
        auto m = meta.find(e.id);
        const Item* it = m == meta.end() ? nullptr : &m->second;
        if (!it || it->conv.empty())
            other.push_back({{"id", e.id}, {"kind", it ? it->kind : std::string()}, {"key", it ? it->key : std::string()},
                             {"class", name(e.cls)}, {"state", name(e.state)}, {"bytes", e.bytes},
                             {"vram_bytes", e.vram_bytes}, {"host_bytes", e.host_bytes}, {"pins", e.pins}});
        all.push_back(extent_json(e));
    }
    j["extents_other"] = other;
    Json claims = Json::array();
    if (on_board() && full) {
        BoardState bs;
        if (board_.read(&bs))
            for (const BoardClaim& c : bs.claims) {
                Json blocked = Json::array();
                for (const auto& t : c.blocked_on) {
                    const BoardEngine* e = bs.engine(t);
                    blocked.push_back(e ? e->model : t);
                }
                claims.push_back({{"id", c.id}, {"model", c.model}, {"tier", c.tier}, {"bytes", c.bytes},
                                  {"age_ms", f.at_ns > c.created_ns ? (int64_t)((f.at_ns - c.created_ns) / 1000000) : 0},
                                  {"state", c.state}, {"why", c.why}, {"blocked_on", blocked}, {"mine", c.token == token_}});
            }
    }
    j["claims"] = claims;
    {
        std::lock_guard<std::mutex> lk(mu_);
        j["last_claim"] = last_claim_.is_null() ? Json::object() : last_claim_;
    }
    int64_t claim_p99 = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<int64_t> w(claim_waits_.begin(), claim_waits_.end());
        if (!w.empty()) {
            std::sort(w.begin(), w.end());
            claim_p99 = w[std::min(w.size() - 1, (size_t)((double)w.size() * 0.99))];
        }
    }
    const Json& x = s.exec;
    auto xi = [&](const char* k) { return x.is_object() ? x.value(k, (int64_t)0) : (int64_t)0; };
    j["counters"] = {{"parks", xi("parks")}, {"restores", xi("restores")}, {"spills", 0}, {"drops", xi("drop_entries")},
                     {"park_bytes", xi("park_bytes")}, {"restore_bytes", xi("restore_bytes")},
                     {"restore_ms_p50", 0}, {"restore_ms_p99", 0}, {"claims", claims_.load()},
                     {"claims_granted", claims_granted_.load()}, {"claims_refused", claims_refused_.load()},
                     {"claim_wait_ms_p99", claim_p99}, {"claim_wait_ms_max", claim_wait_ms_max_.load()}, {"claim_wait_ms_sum", claim_wait_ms_sum_.load()},
                     {"claims_async_posted", async_posted_.load()},
                     {"refused", orders_refused_.load()}, {"orders_in", orders_in_.load()}, {"orders_out", orders_out_.load()},
                     {"exits_ordered", exits_ordered_.load()}, {"yields", yields_.load()},
                     {"shadow_plans", shadow_plans_.load()},
                     {"reclaims_local", reclaims_.load()}, {"reclaim_local_bytes", reclaim_bytes_.load()}};
    if (x.is_object()) j["kv_exec"] = x;
    j["jobs"] = {{"ran", jobs_->ran()}, {"refused", jobs_->refused()}, {"failed", jobs_->failed()},
                 {"pending", (int64_t)jobs_->pending()}, {"capacity", (int64_t)jobs_->capacity()}};
    const Calib& c = cfg_.calib;
    j["calib"] = {{"h2d_bps", c.h2d_bps}, {"d2h_bps", c.d2h_bps}, {"file_to_vram_bps", c.file_to_vram_bps},
                  {"disk_write_bps", c.disk_write_bps}, {"commit_us_per_gib", c.commit_us_per_gib},
                  {"decommit_us_per_gib", c.decommit_us_per_gib}, {"free_credit_ms", c.free_credit_ms},
                  {"measured_at", c.measured_at}, {"source", cfg_.calib_source}};
    j["last_shadow"] = last_shadow();
    /* Every extent in full, for an arbiter's plan (§5.4 step 3). */
    j["extents"] = all;
    return j;
}

/* ------------------------------------------------------------------ metrics (§10.2) */

Agent::Facts Agent::last_facts() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (facts_.valid) return facts_;
    }
    probe_now();
    std::lock_guard<std::mutex> lk(mu_);
    return facts_;
}

std::string Agent::summary() {
    const Json r = build_report(last_facts(), /*full=*/false);
    const Json& v = r["tiers"]["vram"];
    const Json& a = r["accounting"];
    const Json& self = v["self"];
    const Json sh = last_shadow();
    Json o = {{"capacity", v.value("capacity", (int64_t)0)}, {"used", a.value("sysfs_used", (int64_t)0)},
              {"free", v.value("free", (int64_t)0)}, {"reserve", v.value("reserve", (int64_t)0)},
              {"level", v.value("level", std::string())}, {"committed", self.value("committed", (int64_t)0)},
              {"weights", self.value("weights", (int64_t)0)}, {"working", self.value("working", (int64_t)0)},
              {"kv_idle", self.value("kv_idle", (int64_t)0)}, {"slack", self.value("slack", (int64_t)0)},
              {"cond", self.value("cond", (int64_t)0)}, {"others", a.value("others_resident", (int64_t)0)},
              {"unaccounted", a.value("unaccounted", (int64_t)0)}, {"draining", a.value("draining", (int64_t)0)},
              {"conversations", r["kv"].value("conversations_total", (int64_t)0)},
              {"host_pinned", r["tiers"]["host"]["self"].value("pinned", (int64_t)0)},
              {"shadow_plans", shadow_plans_.load()}, {"state", r.value("state", std::string())}};
    if (sh.contains("plan"))
        o["last_shadow"] = {{"what", sh.value("what", std::string())}, {"demand", sh.value("demand", (int64_t)0)},
                            {"need", sh["plan"].value("need", (int64_t)0)}, {"freed", sh["plan"].value("freed", (int64_t)0)},
                            {"lease_did", sh.value("lease_did", std::string())}};
    return o.dump();
}

std::string Agent::metrics() {
    const Json r = build_report(last_facts(), /*full=*/false);
    const std::string base = "model_name=\"" + esc(cfg_.model) + "\",engine=\"0\"";
    std::string o;
    auto head = [&](const char* n, const char* type, const char* help) {
        o += "# HELP "; o += n; o += ' '; o += help; o += "\n# TYPE "; o += n; o += ' '; o += type; o += '\n';
    };
    auto line = [&](const char* n, const std::string& labels, double v) {
        o += n; o += '{'; o += base; if (!labels.empty()) { o += ','; o += labels; } o += "} ";
        o += fmt("%.17g", v); o += '\n';
    };
    const Json& t = r["tiers"];
    head("rad_mem_tier_free_bytes", "gauge", "Measured free bytes per tier (sysfs, MemAvailable, statvfs).");
    line("rad_mem_tier_free_bytes", "tier=\"vram\"", t["vram"].value("free", (int64_t)0));
    line("rad_mem_tier_free_bytes", "tier=\"host\"", t["host"].value("available", (int64_t)0));
    line("rad_mem_tier_free_bytes", "tier=\"shm\"", t["shm"].value("free", (int64_t)0));
    line("rad_mem_tier_free_bytes", "tier=\"disk\"", t["disk"].value("free", (int64_t)0));
    head("rad_mem_tier_headroom_bytes", "gauge", "Free less the reserve and other engines' claims.");
    line("rad_mem_tier_headroom_bytes", "tier=\"vram\"", t["vram"].value("headroom", (int64_t)0));
    line("rad_mem_tier_headroom_bytes", "tier=\"host\"", t["host"].value("headroom", (int64_t)0));
    head("rad_mem_pressure_level", "gauge", "Pressure per tier: 0 none, 1 low, 2 high, 3 critical.");
    auto lvl = [](const std::string& s) { return s == "low" ? 1 : s == "high" ? 2 : s == "critical" ? 3 : 0; };
    line("rad_mem_pressure_level", "tier=\"vram\"", lvl(t["vram"].value("level", std::string())));
    line("rad_mem_pressure_level", "tier=\"host\"", lvl(t["host"].value("level", std::string())));
    line("rad_mem_pressure_level", "tier=\"disk\"", lvl(t["disk"].value("level", std::string())));
    head("rad_mem_extent_bytes", "gauge", "This engine's VRAM by extent class and state.");
    std::map<std::pair<std::string, std::string>, int64_t> by;
    for (const Extent& e : table_.snapshot()) if (e.vram_bytes > 0) by[{name(e.cls), name(e.state)}] += e.vram_bytes;
    for (Class c : {Class::Slack, Class::KvIdle, Class::Cond, Class::Weights, Class::Working})
        by.emplace(std::make_pair(std::string(name(c)), std::string("resident")), 0);
    for (const auto& kv : by)
        line("rad_mem_extent_bytes", "class=\"" + kv.first.first + "\",state=\"" + kv.first.second + "\"", (double)kv.second);
    head("rad_mem_model_state", "gauge", "1 for this engine's current state.");
    const std::string st = r.value("state", std::string());
    for (const char* s : {"loading", "warm", "active", "yielding", "exiting"})
        line("rad_mem_model_state", std::string("state=\"") + s + "\"", st == s ? 1 : 0);
    const Json& a = r["accounting"];
    head("rad_mem_unaccounted_vram_bytes", "gauge", "sysfs used beyond this engine's extents and other live clients: driver share plus draining.");
    line("rad_mem_unaccounted_vram_bytes", "", a.value("unaccounted", (int64_t)0));
    head("rad_mem_draining_vram_bytes", "gauge", "sysfs used beyond every live client's resident VRAM: the driver's own reservations and VRAM exited processes have not yet given back.");
    line("rad_mem_draining_vram_bytes", "", a.value("draining", (int64_t)0));
    head("rad_mem_resident_vram_bytes", "gauge", "The kernel's count of this process (fdinfo drm-resident-vram, shared included).");
    line("rad_mem_resident_vram_bytes", "", a.value("self_resident", (int64_t)0));
    head("rad_mem_host_pinned_bytes", "gauge", "Pinned host memory through the host budget, by use.");
    const Json& hs = t["host"]["self"];
    line("rad_mem_host_pinned_bytes", "use=\"floor\"", hs.value("floor", (int64_t)0));
    line("rad_mem_host_pinned_bytes", "use=\"elastic\"", hs.value("pinned", (int64_t)0) - hs.value("floor", (int64_t)0));
    head("rad_mem_shadow_plans_total", "counter", "Plans the manager computed, in shadow mode, when GpuLease moved this engine's memory.");
    line("rad_mem_shadow_plans_total", "", (double)shadow_plans_.load());
    head("rad_mem_jobs_total", "counter", "Jobs marshalled onto the engine loop, by result.");
    line("rad_mem_jobs_total", "result=\"ran\"", (double)jobs_->ran());
    line("rad_mem_jobs_total", "result=\"refused\"", (double)jobs_->refused());
    line("rad_mem_jobs_total", "result=\"failed\"", (double)jobs_->failed());
    head("rad_mem_claims_total", "counter", "VRAM claims this engine arbitrated, by result (Stage 4).");
    line("rad_mem_claims_total", "result=\"granted\"", (double)claims_granted_.load());
    line("rad_mem_claims_total", "result=\"refused\"", (double)claims_refused_.load());
    head("rad_mem_claim_wait_seconds", "summary", "Time from a claim to its grant or refusal.");
    line("rad_mem_claim_wait_seconds_sum", "", (double)claim_wait_ms_sum_.load() / 1000.0);
    line("rad_mem_claim_wait_seconds_count", "", (double)(claims_granted_.load() + claims_refused_.load()));
    head("rad_mem_orders_total", "counter", "Orders this engine received from arbiters, by result.");
    line("rad_mem_orders_total", "result=\"received\"", (double)orders_in_.load());
    line("rad_mem_orders_total", "result=\"refused\"", (double)orders_refused_.load());
    head("rad_mem_exit_orders_total", "counter", "Exit orders (rung 4) this engine sent that were accepted.");
    line("rad_mem_exit_orders_total", "", (double)exits_ordered_.load());
    return o;
}

}  /* namespace rad::mp */
