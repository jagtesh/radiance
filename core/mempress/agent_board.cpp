/* agent_board.cpp -- the agent's Stage 4 half (docs/MEMORY_PRESSURE.md §5.3, §5.4, §4.2): the
 * board record, claims and their arbitration, the orders an engine takes from an arbiter, and
 * yielding. See agent.h. */
#include "mempress/agent.h"
#include "mempress/mevents.h"

#include "mempress/clock.h"
#include "rad_internal.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <filesystem>
#include <future>
#include <set>
#include <thread>

namespace rad::mp {
namespace {

namespace fs = std::filesystem;
using Json = Agent::Json;

std::string gib(int64_t b) { return fmt("%.2f GiB", (double)b / (double)(1ll << 30)); }

void sleep_ms(int64_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(std::max<int64_t>(ms, 1))); }

Json err_body(const std::string& reason, const std::string& msg) {
    return Json{{"reason", reason}, {"error", {{"message", msg}, {"type", "invalid_request_error"}, {"code", reason}}}};
}

/* Extents a peer can actually give back, by the executors it reports (§5.2). Stage 4 has one: the
 * KV executor parks idle KV and decommits free KV chunks. */
bool executable(const Extent& e, const std::vector<std::string>& execs) {
    const bool kv = std::find(execs.begin(), execs.end(), "kv") != execs.end();
    const bool weights = std::find(execs.begin(), execs.end(), "weights") != execs.end();
    if (kv && e.cls == Class::KvIdle) return e.vram_bytes > 0;
    /* Free chunks, and the backing of state slots no sequence holds (the engine lowers its
     * sequence limit and takes it back when a request needs it). */
    if (kv && e.cls == Class::Slack) return e.slack == SlackKind::KvChunks || e.slack == SlackKind::StateSlots;
    /* Stage 5: clean layer groups and the model group (x_weights); a LoRA delta or slots wait for
     * Stage 6. */
    if (weights && e.cls == Class::Weights && e.clean && e.vram_bytes > 0 &&
        (e.weight == WeightKind::Layer || e.weight == WeightKind::ModelGroup))
        return true;
    /* Stage 6: the idle arena (and contentless arena pages), a generator's conditioning pool, and
     * its LoRA delta (clean with a cache file, else dropped and rebuilt). */
    const auto has = [&](const char* x) { return std::find(execs.begin(), execs.end(), x) != execs.end(); };
    if (e.cls == Class::Slack && e.slack == SlackKind::Arena) return has("arena") && e.vram_bytes > 0;
    if (e.cls == Class::Cond) return has("cond") && e.vram_bytes > 0;
    if (e.cls == Class::Weights && e.weight == WeightKind::LoraDelta) return has("lora") && e.vram_bytes > 0;
    return false;
}

/* Generator kinds: no mid-render pause (§7), so a park order against a busy one is 409 active. */
bool generator_kind(const std::string& k) { return k == "image" || k == "audio" || k == "video" || k == "shape"; }

}  /* namespace */

/* ------------------------------------------------------------------ joining */

bool Agent::join(std::string* err) {
    if (cfg_.board_dir.empty()) return true;
    identity_ = process_identity(cfg_.pid, cfg_.roots.proc);
    token_ = std::to_string((long long)cfg_.pid) + "-" + identity_;
    Board::Options o;
    o.dir = cfg_.board_dir;
    o.proc_root = cfg_.roots.proc;
    o.device = cfg_.roots.device;
    if (!board_.open(o, err)) return false;
    const uint64_t now = now_ns();
    std::string why;
    const bool ok = board_.update([&](BoardState& s) {
        if (!s.device.empty() && !cfg_.roots.device.empty() && s.device != cfg_.roots.device)
            RAD_WARN("mem: the board in %s records device %s; this engine measures %s", cfg_.board_dir.c_str(),
                     s.device.c_str(), cfg_.roots.device.c_str());
        BoardEngine* e = s.engine(token_);
        if (!e) { s.engines.push_back(BoardEngine{}); e = &s.engines.back(); }
        e->token = token_;
        e->pid = cfg_.pid;
        e->identity = identity_;
        e->model = cfg_.model;
        e->kind = cfg_.kind;
        e->port = cfg_.port;
        e->state = "loading";
        e->runnable = false;
        e->joined_ns = now;
        e->last_active_ns = now;
        return true;
    }, &why);
    if (!ok) {
        if (err) *err = why;
        return false;
    }
    joined_.store(true);
    RAD_INFO("mem: joined the board %s as %s (%s, port %d)", board_.path().c_str(), token_.c_str(), cfg_.model.c_str(),
             cfg_.port);
    return true;
}

void Agent::set_ready() {
    ready_.store(true);
    publish_due_.store(true);
    ccv_.notify_all();
}

void Agent::leave() {
    if (!joined_.exchange(false)) return;
    std::string why;
    board_.update([&](BoardState& s) {
        s.engines.erase(std::remove_if(s.engines.begin(), s.engines.end(),
                                       [&](const BoardEngine& e) { return e.token == token_; }), s.engines.end());
        s.claims.erase(std::remove_if(s.claims.begin(), s.claims.end(),
                                      [&](const BoardClaim& c) { return c.token == token_; }), s.claims.end());
        return true;
    }, &why);
}

int64_t Agent::observed_overhead() {
    if (!board_.opened()) return 0;
    BoardState s;
    if (!board_.read(&s)) return 0;
    auto it = s.observed.find(cfg_.model);
    return it == s.observed.end() ? 0 : std::max<int64_t>(0, it->second.overhead_bytes);
}

void Agent::record_startup(int64_t demand, int64_t committed) {
    if (!board_.opened() || demand <= 0 || committed <= 0) return;
    const int64_t over = committed - demand;
    const double w = std::clamp(cfg_.overhead_weight, 0.0, 1.0);
    board_.update([&](BoardState& s) {
        Observed& o = s.observed[cfg_.model];
        o.overhead_bytes = o.n == 0 ? over : (int64_t)((1.0 - w) * (double)o.overhead_bytes + w * (double)over);
        o.peak_bytes = std::max(o.peak_bytes, committed);
        ++o.n;
        return true;
    });
    RAD_INFO("mem: startup used %s against a demand of %s (%s%s); the board learns it for the next start of %s",
             gib(committed).c_str(), gib(demand).c_str(), over >= 0 ? "+" : "-", gib(over >= 0 ? over : -over).c_str(),
             cfg_.model.c_str());
}

/* ------------------------------------------------------------------ state */

Load Agent::load_now() { return hooks_.load ? hooks_.load() : Load{}; }

bool Agent::busy() {
    const Load l = load_now();
    if (l.admitted > 0 || l.waiting > 0) return true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (snap_.in_flight > 0 && mono_ns() - account_mono_ < 2000000000ull) return true;
    }
    const uint64_t a = last_activate_mono_.load();
    return a && mono_ns() - a < (uint64_t)std::max<int64_t>(cfg_.activate_hold_ms, 0) * 1000000ull;
}

std::string Agent::model_state() {
    if (exiting_.load()) return "exiting";
    if (!ready_.load()) return "loading";
    const Weights w = weights_state();
    if (w == Weights::Restoring) return "restoring";
    if (w == Weights::Parking) return "parking";
    if (yielding_.load()) return "yielding";
    const bool b = busy();
    if (w == Weights::Parked) return b ? "restoring" : "parked_partial";
    return b ? "active" : "warm";
}

void Agent::set_weights_state(Weights w) {
    if (weights_state_.exchange((int)w) == (int)w) return;
    publish_due_.store(true);
    ccv_.notify_all();
}

bool Agent::activated_recently() const {
    const uint64_t a = last_activate_mono_.load();
    return a && mono_ns() - a < (uint64_t)std::max<int64_t>(cfg_.activate_hold_ms, 0) * 1000000ull;
}

bool Agent::claim_restore(int64_t bytes, const std::string& why) {
    std::lock_guard<std::mutex> lk(rmu_);
    if (restore_running_ || restore_ready_ || abort_claims_.load()) return false;
    if (restore_claimer_.joinable()) restore_claimer_.join();
    restore_running_ = true;
    restore_claimer_ = std::thread([this, bytes, why] {
        ClaimResult r = claim_sync(bytes, why, cfg_.claim_timeout_ms);
        std::lock_guard<std::mutex> g(rmu_);
        restore_res_ = std::move(r);
        restore_running_ = false;
        restore_ready_ = true;
    });
    return true;
}

bool Agent::restore_claim(ClaimResult* out) {
    std::lock_guard<std::mutex> lk(rmu_);
    if (!restore_ready_) return false;
    restore_ready_ = false;
    if (out) *out = std::move(restore_res_);
    restore_res_ = ClaimResult{};
    return true;
}

void Agent::activate() {
    last_activate_mono_.store(mono_ns());
    if (ready_.load() && !exiting_.load()) {
        publish_due_.store(true);
        ccv_.notify_all();
    }
}

/* ------------------------------------------------------------------ publishing (§5.3 Updates) */

void Agent::publish(bool force) {
    /* Off the board, still the manager's copy of this engine's extents (its arbiter plans from
     * fresh reports, but the events feed its table, shadow plans and /manager/status). */
    if (!on_board() && !hooks_.manager_event) return;
    const std::string st = model_state();
    const Load l = load_now();
    std::vector<Extent> ext = table_.snapshot();
    int64_t committed = 0, slack = 0, kv = 0, cond = 0, w = 0;
    for (const Extent& e : ext) {
        committed += e.vram_bytes;
        if (!parkable(e)) continue;
        if (e.cls == Class::Slack) slack += e.vram_bytes;
        else if (e.cls == Class::KvIdle) kv += e.vram_bytes;
        else if (e.cls == Class::Cond) cond += e.vram_bytes;
        else if (e.cls == Class::Weights) w += e.vram_bytes;
    }
    uint64_t last_active;
    {
        std::lock_guard<std::mutex> lk(mu_);
        last_active = snap_.last_active_mono ? from_mono(snap_.last_active_mono, clock_offset_) : 0;
    }
    const uint64_t act = last_activate_mono_.load();
    if (act) last_active = std::max(last_active, from_mono(act, clock_offset_));
    const int in_flight = (int)(l.admitted + l.waiting);
    const std::string sig = st + "/" + std::to_string(in_flight > 0) + "/" + std::to_string(engine_epoch_.load()) + "/" +
                            std::to_string(w);
    const uint64_t now = mono_ns();
    if (!force && sig == published_sig_ &&
        now - published_mono_ < (uint64_t)std::max<int64_t>(cfg_.board_update_ms, 1) * 1000000ull)
        return;
    published_sig_ = sig;
    published_mono_ = now;
    /* The manager's copy of this engine's extents (phase 3b): when they changed, and every 5 s. */
    if (hooks_.manager_event) {
        const std::string ev = mev_extents(cfg_.model, in_flight, last_active, committed, engine_epoch_.load(), ext);
        const size_t h = std::hash<std::string>{}(ev.substr(ev.find('{')));
        if (h != mev_hash_ || now - mev_sent_mono_ > 5000000000ull) {
            hooks_.manager_event(ev);
            mev_hash_ = h;
            mev_sent_mono_ = now;
        }
    }
    if (!on_board()) return;
    std::string why;
    board_.update([&](BoardState& s) {
        BoardEngine* e = s.engine(token_);
        if (!e) {
            /* Pruned (a board rebuilt after corruption): re-register (§11). */
            s.engines.push_back(BoardEngine{});
            e = &s.engines.back();
            e->token = token_;
            e->pid = cfg_.pid;
            e->identity = identity_;
            e->joined_ns = now_ns();
        }
        e->model = cfg_.model;
        e->kind = cfg_.kind;
        e->port = cfg_.port;
        e->state = st;
        e->runnable = ready_.load() && !exiting_.load() && weights_state() == Weights::Resident;
        e->in_flight = in_flight;
        e->engine_epoch = engine_epoch_.load();
        e->last_active_ns = last_active;
        e->committed = committed;
        e->parkable_slack = slack;
        e->parkable_kv_idle = kv;
        e->parkable_cond = cond;
        e->parkable_weights = w;
        return true;
    }, &why);
}

/* ------------------------------------------------------------------ yielding (§3.5, §8.6, M6) */

void Agent::board_tick() {
    if (!on_board() && !hooks_.manager_event) return;
    publish(publish_due_.exchange(false));
    if (!on_board()) return;
    if (exiting_.load() || !ready_.load()) return;
    BoardState s;
    if (!board_.read(&s)) return;
    const uint64_t now = now_ns();
    const uint64_t after = (uint64_t)std::max<int64_t>(cfg_.yield_after_ms, 0) * 1000000ull;
    std::string want;
    for (const BoardClaim* c : s.queue()) {
        if (c->token == token_) continue;
        if (std::find(c->blocked_on.begin(), c->blocked_on.end(), token_) == c->blocked_on.end()) continue;
        if (std::find(yield_failed_.begin(), yield_failed_.end(), c->id) != yield_failed_.end()) continue;
        if (c->blocked_since_ns && now - c->blocked_since_ns >= after) { want = c->id; break; }
    }
    /* Forget failed yields whose claims are gone. */
    yield_failed_.erase(std::remove_if(yield_failed_.begin(), yield_failed_.end(),
                                       [&](const std::string& id) { return !s.claim(id); }), yield_failed_.end());
    if (!yielding_.load()) {
        if (want.empty()) return;
        yield_claim_ = want;
        yielding_.store(true);
        yields_.fetch_add(1);
        if (hooks_.hold) hooks_.hold(true);
        const BoardClaim* c = s.claim(want);
        RAD_INFO("mem: model %s -> yielding: claim %s by %s (%s) is blocked on this engine; new requests wait until "
                 "the running ones finish", "active", want.c_str(), c ? c->model.c_str() : "?", c ? gib(c->bytes).c_str() : "?");
        publish(true);
        return;
    }
    /* Yielding: end it when the claim no longer needs this engine, or when the running requests
     * drained and requests are still waiting: this engine cannot stop without losing them, so the
     * yield cannot serve the claim (KV-only reclaim has no park for a warm engine's weights). */
    const BoardClaim* c = s.claim(yield_claim_);
    const bool still = c && std::find(c->blocked_on.begin(), c->blocked_on.end(), token_) != c->blocked_on.end();
    const Load l = load_now();
    bool end = false;
    const char* why = "";
    if (!c) { end = true; why = "the claim was served or withdrawn"; }
    else if (!still && c->state != "arbitrating") { end = true; why = "the claim no longer needs this engine"; }
    else if (l.admitted == 0 && l.waiting > 0) {
        end = true;
        why = "requests arrived while it drained, and a stop would lose them";
        yield_failed_.push_back(yield_claim_);
    }
    if (!end) return;
    yielding_.store(false);
    if (hooks_.hold) hooks_.hold(false);
    RAD_INFO("mem: model yielding -> %s: %s (claim %s)", busy() ? "active" : "warm", why, yield_claim_.c_str());
    yield_claim_.clear();
    publish(true);
}

/* ------------------------------------------------------------------ the views an arbiter plans over */

Agent::View Agent::self_view() {
    View s;
    s.v.id = 0;
    s.v.model = cfg_.model;
    s.v.in_flight = 0;   /* the demander: its own rungs (0b, 1b) are open to it */
    {
        std::lock_guard<std::mutex> lk(mu_);
        s.v.last_active_ns = snap_.last_active_mono ? from_mono(snap_.last_active_mono, clock_offset_) : 0;
    }
    for (const Extent& e : table_.snapshot()) {
        s.v.committed += e.vram_bytes;
        if (executable(e, cfg_.executors)) s.v.extents.push_back(e);
    }
    s.token = token_;
    s.port = cfg_.port;
    s.pid = cfg_.pid;
    s.identity = identity_;
    s.engine_epoch = engine_epoch_.load();
    return s;
}

std::vector<Agent::View> Agent::board_views(const BoardState& st, std::vector<std::string>* notes) {
    std::vector<View> out;
    out.push_back(self_view());
    int id = 1;
    /* Fetch every peer's report in parallel (§5.4 step 3: 750 ms each). */
    struct Got { const BoardEngine* e; bool ok; std::string body; };
    std::vector<std::future<Got>> fut;
    for (const BoardEngine& e : st.engines) {
        if (e.token == token_) continue;
        fut.push_back(std::async(std::launch::async, [this, &e] {
            Got g{&e, false, {}};
            if (e.state != "loading" && e.state != "exiting" && e.port > 0)
                g.ok = hooks_.fetch(e.port, cfg_.report_timeout_ms, &g.body);
            return g;
        }));
    }
    for (auto& f : fut) {
        Got g = f.get();
        const BoardEngine& e = *g.e;
        View v;
        v.v.id = id++;
        v.v.model = e.model;
        v.token = e.token;
        v.port = e.port;
        v.pid = e.pid;
        v.identity = e.identity;
        v.engine_epoch = e.engine_epoch;
        v.v.last_active_ns = e.last_active_ns;
        v.v.committed = e.committed;
        const Json j = g.ok ? Json::parse(g.body, nullptr, false) : Json();
        if (!g.ok || !j.is_object()) {
            /* No answer, a loading or exiting engine: active, nothing of it planned (§5.4). */
            v.reachable = false;
            v.v.in_flight = 1;
            if (notes && e.state != "loading" && e.state != "exiting")
                notes->push_back(e.model + " did not answer /admin/mem (treated as active)");
            else if (notes)
                notes->push_back(e.model + " is " + e.state);
            out.push_back(std::move(v));
            continue;
        }
        v.v.in_flight = j.value("in_flight", 0);
        v.v.last_active_ns = std::max<uint64_t>(j.value("last_active_ns", (uint64_t)0), e.last_active_ns);
        v.engine_epoch = j.value("engine_epoch", e.engine_epoch);
        const std::string state = j.value("state", std::string());
        if (state == "loading" || state == "exiting") v.v.in_flight = std::max(v.v.in_flight, 1);
        std::vector<std::string> execs;
        if (j.contains("executors") && j["executors"].is_array())
            for (const auto& x : j["executors"]) if (x.is_string()) execs.push_back(x.get<std::string>());
        int64_t committed = 0;
        if (j.contains("extents") && j["extents"].is_array())
            for (const auto& x : j["extents"]) {
                const Extent ex = extent_from(x);
                committed += ex.vram_bytes;
                if (executable(ex, execs)) v.v.extents.push_back(ex);
            }
        /* What an exit returns is the process's whole resident VRAM, driver share included. */
        int64_t resident = 0;
        if (j.contains("tiers") && j["tiers"].is_object() && j["tiers"].contains("vram"))
            resident = j["tiers"]["vram"].value("self", Json::object()).value("resident", (int64_t)0);
        v.v.committed = std::max(committed, resident);
        out.push_back(std::move(v));
    }
    return out;
}

/* ------------------------------------------------------------------ waiting on the card (I9) */

bool Agent::wait_gone(int64_t pid, const std::string& identity, int64_t timeout_ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max<int64_t>(timeout_ms, 0));
    for (;;) {
        const std::string id = process_identity(pid, cfg_.roots.proc);
        if (id.empty() || (!identity.empty() && id != identity)) return true;
        if (std::chrono::steady_clock::now() >= end) return false;
        sleep_ms(cfg_.free_poll_ms);
    }
}

int64_t Agent::wait_free(int64_t want, int64_t timeout_ms, int64_t* free_now) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto end = t0 + std::chrono::milliseconds(std::max<int64_t>(timeout_ms, 0));
    for (;;) {
        const VramFacts v = probe_vram(cfg_.roots);
        if (free_now) *free_now = v.free;
        if (v.free >= want) return 0;
        if (std::chrono::steady_clock::now() >= end) return want - std::max<int64_t>(v.free, 0);
        sleep_ms(cfg_.free_poll_ms);
    }
}

/* ------------------------------------------------------------------ orders out (§5.4 step 6) */

int64_t Agent::execute(const Plan& plan, const std::vector<View>& views, const std::string& claim_id, int* exits,
                       std::vector<std::string>* notes, std::map<std::string, std::pair<int64_t, int64_t>>* per) {
    std::set<int> stop(plan.stop.begin(), plan.stop.end());
    struct Order { const View* v; ParkWork w; std::vector<std::string> kinds; };
    std::map<int, Order> by;
    for (const PlanItem& it : plan.items) {
        if (stop.count(it.engine)) continue;   /* an engine that stops gives everything back anyway */
        const View* v = nullptr;
        for (const auto& x : views) if (x.v.id == it.engine) v = &x;
        if (!v) continue;
        Order& o = by[it.engine];
        o.v = v;
        if (it.cls == Class::KvIdle) {
            o.w.kv_bytes += it.bytes;
            for (const Extent& e : v->v.extents)
                if (e.id == it.extent) o.w.kv_cutoff_mono = std::max<uint64_t>(o.w.kv_cutoff_mono, e.last_use_ns);
        } else if (it.cls == Class::Slack) {
            SlackKind sk = SlackKind::KvChunks;
            for (const Extent& e : v->v.extents)
                if (e.id == it.extent) sk = e.slack;
            (sk == SlackKind::StateSlots ? o.w.state_bytes : sk == SlackKind::Arena ? o.w.arena_bytes : o.w.slack_bytes) += it.bytes;
        } else if (it.cls == Class::Cond) {
            o.w.cond_bytes += it.bytes;   /* rung 2: request-scoped, dropped */
        } else if (it.cls == Class::Weights) {
            /* Rung 3a: a layer group (owner_sub is its layer; the model group's is -1), or 3a/3b a
             * LoRA delta. */
            for (const Extent& e : v->v.extents)
                if (e.id == it.extent) {
                    if (e.weight == WeightKind::LoraDelta) {
                        o.w.delta_bytes += it.bytes;
                        continue;
                    }
                    o.w.weight_layers.push_back(e.weight == WeightKind::ModelGroup ? -1 : (int32_t)e.owner_sub);
                    o.w.weight_bytes += it.bytes;
                }
        }
    }
    const int seq = orders_out_.fetch_add((int64_t)by.size() + (int64_t)stop.size());
    int n = 0;
    std::vector<std::future<int64_t>> fut;
    std::vector<std::string> lines;
    std::mutex lm;
    for (auto& [id, o] : by) {
        const std::string oid = claim_id + "/" + std::to_string(seq + (n++));
        if (id == 0) {
            /* The demander's own rungs (0b, 1b) run on its own loop thread. */
            int64_t planned_self = 0;
            for (const PlanItem& it : plan.items) if (it.engine == 0) planned_self += it.bytes;
            fut.push_back(std::async(std::launch::async, [this, w = o.w, oid, planned_self, per, &lines, &lm]() -> int64_t {
                ParkWork pw = w;
                pw.kv_cutoff_mono = pw.kv_cutoff_mono ? (uint64_t)((int64_t)pw.kv_cutoff_mono - clock_offset_) : 0;
                pw.why = "this engine's own claim " + oid;
                ParkDone d;
                pw.weight_layers.clear();   /* a demander never parks its own layers (rung 3 is others') */
                pw.weight_bytes = 0;
                pw.arena_bytes = pw.cond_bytes = pw.delta_bytes = 0;   /* nor what it is about to use */
                if (hooks_.park)
                    jobs_->call([&] { d = hooks_.park(pw); }, cfg_.park_deadline_ms + 2000);
                std::lock_guard<std::mutex> lk(lm);
                lines.push_back(fmt("self freed %s", gib(d.vram_freed).c_str()));
                /* Counted like a peer's: own slack that frees nothing is left out of later rounds
                 * (it looped a claim forever on undecommittable free chunks). */
                if (per) (*per)[token_] = {planned_self, d.vram_freed};
                return d.vram_freed;
            }));
            continue;
        }
        Json items = Json::array();
        if (o.w.slack_bytes > 0) items.push_back({{"kind", "slack"}, {"bytes", o.w.slack_bytes}});
        if (o.w.state_bytes > 0) items.push_back({{"kind", "state_slots"}, {"bytes", o.w.state_bytes}});
        if (o.w.kv_bytes > 0)
            items.push_back({{"kind", "kv_idle"}, {"older_than_ns", o.w.kv_cutoff_mono}, {"bytes", o.w.kv_bytes}});
        if (o.w.arena_bytes > 0) items.push_back({{"kind", "arena"}, {"bytes", o.w.arena_bytes}});
        if (o.w.cond_bytes > 0) items.push_back({{"kind", "cond"}, {"bytes", o.w.cond_bytes}});
        if (o.w.delta_bytes > 0) items.push_back({{"kind", "lora_delta"}, {"bytes", o.w.delta_bytes}});
        if (!o.w.weight_layers.empty())
            items.push_back({{"kind", "weights_tail"}, {"layers", o.w.weight_layers}, {"bytes", o.w.weight_bytes}});
        const Json body = {{"order_id", oid}, {"claim_id", claim_id}, {"arbiter", token_}, {"model", cfg_.model},
                           {"engine_epoch", o.v->engine_epoch}, {"deadline_ms", cfg_.park_deadline_ms}, {"items", items}};
        const View* v = o.v;
        int64_t planned = 0;
        for (const PlanItem& it : plan.items) if (it.engine == id) planned += it.bytes;
        fut.push_back(std::async(std::launch::async, [this, v, body, planned, per, &lines, &lm]() -> int64_t {
            int status = 0;
            std::string reply;
            const bool ok = hooks_.post(v->port, "/admin/mem/park", body.dump(), cfg_.park_deadline_ms + 2000, &status, &reply);
            const Json r = ok ? Json::parse(reply, nullptr, false) : Json();
            int64_t freed = r.is_object() ? r.value("vram_freed", (int64_t)0) : 0;
            std::lock_guard<std::mutex> lk(lm);
            if (per) (*per)[v->token] = {planned, status == 200 ? freed : 0};
            if (!ok) lines.push_back(v->v.model + ": no answer to the park order");
            else if (status != 200)
                lines.push_back(fmt("%s: park order answered %d %s", v->v.model.c_str(), status,
                                    r.is_object() ? r.value("reason", std::string()).c_str() : ""));
            else
                lines.push_back(fmt("%s parked %s", v->v.model.c_str(), gib(freed).c_str()));
            return status == 200 ? freed : 0;
        }));
    }
    int64_t freed = 0;
    for (auto& f : fut) freed += f.get();
    /* Rung 4: stop the least recently used idle engines, one by one, and wait for each process to
     * be gone: the driver frees its memory only then. */
    for (int id : plan.stop) {
        const View* v = nullptr;
        for (const auto& x : views) if (x.v.id == id) v = &x;
        if (!v || id == 0) continue;
        const std::string oid = claim_id + "/" + std::to_string(seq + (n++));
        const Json body = {{"order_id", oid}, {"claim_id", claim_id}, {"arbiter", token_}, {"model", cfg_.model},
                           {"engine_epoch", v->engine_epoch}};
        int status = 0;
        std::string reply;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = hooks_.post(v->port, "/admin/mem/exit", body.dump(), cfg_.report_timeout_ms + 2000, &status, &reply);
        if (!ok || status != 200) {
            const Json r = Json::parse(reply, nullptr, false);
            lines.push_back(fmt("%s: exit order %s%s", v->v.model.c_str(), ok ? ("answered " + std::to_string(status)).c_str() : "unanswered",
                                r.is_object() ? (" " + r.value("reason", std::string())).c_str() : ""));
            continue;
        }
        exits_ordered_.fetch_add(1);
        RAD_INFO("mem: claim %s: rung 4: %s (pid %lld, %s committed) accepted an exit order; waiting for it to go",
                 claim_id.c_str(), v->v.model.c_str(), (long long)v->pid, gib(v->v.committed).c_str());
        const bool gone = wait_gone(v->pid, v->identity, cfg_.exit_wait_ms);
        const int64_t ms = (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (gone) {
            if (exits) ++*exits;
            freed += v->v.committed;
            lines.push_back(fmt("%s exited in %lld ms", v->v.model.c_str(), (long long)ms));
        } else {
            lines.push_back(fmt("%s accepted the exit and was still running after %lld ms", v->v.model.c_str(), (long long)ms));
        }
    }
    if (notes) for (auto& l : lines) notes->push_back(l);
    return freed;
}

/* ------------------------------------------------------------------ the arbitration (§5.4) */

ClaimResult Agent::claim_sync(int64_t bytes, const std::string& why, int64_t timeout_ms) {
    ClaimResult res;
    res.bytes = bytes;
    const auto t0 = std::chrono::steady_clock::now();
    auto waited = [&] {
        return (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    };
    claims_.fetch_add(1);
    auto finish = [&](bool granted) {
        res.granted = granted;
        res.waited_ms = waited();
        claim_wait_ms_sum_.fetch_add(res.waited_ms);
        int64_t m = claim_wait_ms_max_.load();
        while (res.waited_ms > m && !claim_wait_ms_max_.compare_exchange_weak(m, res.waited_ms)) {}
        (granted ? claims_granted_ : claims_refused_).fetch_add(1);
        Json rec = {{"id", res.id}, {"why", why}, {"bytes", bytes}, {"granted", granted}, {"waited_ms", res.waited_ms},
                    {"rounds", res.rounds}, {"exits", res.exits}, {"freed", res.freed}, {"note", res.why},
                    {"at_ns", now_ns()}};
        std::lock_guard<std::mutex> lk(mu_);
        last_claim_ = rec;
        claim_waits_.push_back(res.waited_ms);
        while (claim_waits_.size() > 256) claim_waits_.pop_front();
        return res;
    };
    if (bytes <= 0) return finish(true);
    /* --mem-arbiter manager: radiance manager decides (phase 3c), with or without a board; with no
     * answer from it (the link is dead), only what is already this engine's own is granted. */
    if (hooks_.manager_claim) {
        res.id = fmt("c-%lld-%d", (long long)cfg_.pid, claim_seq_.fetch_add(1) + 1);
        if (hooks_.manager_claim(res.id, bytes, why, timeout_ms, &res)) {
            RAD_INFO("mem: claim %s %s by the manager in %lld ms: %s", res.id.c_str(), res.granted ? "granted" : "refused",
                     (long long)waited(), res.why.c_str());
            dead_link_budget_.store(-1);   /* a manager answers again: its grants are the budget */
            return finish(res.granted);
        }
        res.id.clear();
        /* The manager link is gone (docs/MANAGER.md §12, "A worker that loses the manager"): this
         * engine keeps the grant it has and asks nobody. Its budget is what it held committed when
         * the link was first seen dead; a claim is granted only while committed + bytes stays
         * within it (memory that was already its own), never on the card's free memory, which a
         * manager it cannot hear may have given to someone else. */
        int64_t committed = 0;
        for (const Extent& e : table_.snapshot()) committed += e.vram_bytes;
        int64_t budget = dead_link_budget_.load();
        if (budget < 0) {
            budget = committed;
            dead_link_budget_.store(budget);
            RAD_WARN("mem: the manager link is gone: this engine keeps its budget of %s, claims nothing beyond it "
                     "and parks for nobody until a manager answers", gib(budget).c_str());
        }
        if (committed + bytes <= budget) {
            res.why = fmt("the manager link is gone: %s within this engine's own budget %s (committed %s)",
                          gib(bytes).c_str(), gib(budget).c_str(), gib(committed).c_str());
            return finish(true);
        }
        res.shortfall = committed + bytes - budget;
        res.why = fmt("the manager link is gone: %s is %s beyond this engine's budget %s (committed %s); "
                      "refused, not arbitrated", gib(bytes).c_str(), gib(res.shortfall).c_str(), gib(budget).c_str(),
                      gib(committed).c_str());
        RAD_WARN("mem: claim refused: %s", res.why.c_str());
        return finish(false);
    }
    const PolicyParams& prm = cfg_.params;
    VramFacts v0 = probe_vram(cfg_.roots);
    if (!on_board() || v0.total <= 0) {
        res.why = on_board() ? "the card's memory is unreadable" : "no board";
        return finish(true);
    }
    if (bytes > v0.total - prm.vram_reserve) {
        /* §3.5 step 4: more than the whole card even with everything else stopped. */
        res.shortfall = bytes - (v0.total - prm.vram_reserve);
        res.why = fmt("%s is more than this card's %s less the reserve %s", gib(bytes).c_str(), gib(v0.total).c_str(),
                      gib(prm.vram_reserve).c_str());
        return finish(false);
    }

    res.id = fmt("c-%lld-%d", (long long)cfg_.pid, claim_seq_.fetch_add(1) + 1);
    const uint64_t created = now_ns();
    const uint64_t deadline = created + (uint64_t)std::max<int64_t>(timeout_ms, 0) * 1000000ull;
    auto add = [&](BoardState& s) {
        if (s.claim(res.id)) return false;
        BoardClaim c;
        c.id = res.id;
        c.token = token_;
        c.pid = cfg_.pid;
        c.identity = identity_;
        c.model = cfg_.model;
        c.why = why;
        c.bytes = bytes;
        c.created_ns = created;
        c.deadline_ns = deadline;
        s.claims.push_back(c);
        return true;
    };
    auto remove = [&] {
        board_.update([&](BoardState& s) {
            const size_t n = s.claims.size();
            s.claims.erase(std::remove_if(s.claims.begin(), s.claims.end(), [&](const BoardClaim& c) { return c.id == res.id; }),
                           s.claims.end());
            return s.claims.size() != n;
        });
    };
    board_.update(add);
    RAD_INFO("mem: claim %s: %s of VRAM for %s; card free %s", res.id.c_str(), gib(bytes).c_str(), why.c_str(),
             gib(v0.free).c_str());

    int rounds_short = 0;
    std::string last_note;
    /* A peer whose park order gave back almost nothing of what was planned (Slack it reports but
     * cannot decommit: a chunk with a held block; idle KV the deadline left resident): in later
     * rounds of this claim its Slack is left out, then its idle KV too, so the plan moves on to its
     * layers and then to rung 4 instead of repeating an order that frees nothing. */
    std::map<std::string, int> exhausted;
    for (;;) {
        if (abort_claims_.load()) {
            remove();
            res.why = "the engine is stopping";
            return finish(false);
        }
        if (now_ns() > deadline) {
            remove();
            const VramFacts v = probe_vram(cfg_.roots);
            res.shortfall = std::max<int64_t>(0, bytes + prm.vram_reserve - std::max<int64_t>(v.free, 0));
            res.why = fmt("no memory within %lld s: short %s%s%s", (long long)(timeout_ms / 1000), gib(res.shortfall).c_str(),
                          last_note.empty() ? "" : "; ", last_note.c_str());
            RAD_WARN("mem: claim %s refused: %s", res.id.c_str(), res.why.c_str());
            return finish(false);
        }
        /* 1: wait to be the head of the queue. */
        BoardState st;
        if (!board_.read(&st)) { sleep_ms(cfg_.board_poll_ms); continue; }
        if (!st.claim(res.id)) board_.update(add);   /* pruned by a rebuilt board: queue again */
        const auto q = st.queue();
        if (q.empty() || q.front()->id != res.id) { sleep_ms(cfg_.board_poll_ms); continue; }
        /* 2: arbitrating. */
        board_.update([&](BoardState& s) {
            BoardClaim* c = s.claim(res.id);
            if (!c || c->state == "arbitrating") return false;
            c->state = "arbitrating";
            return true;
        });
        /* 3-4: what is free, and what others were granted and have not committed (Q). */
        const VramFacts v = probe_vram(cfg_.roots);
        const int64_t Q = st.committing_bytes(token_);
        TierInput t{std::max<int64_t>(v.total, 0), std::max<int64_t>(v.free, 0), prm.vram_reserve, Q, prm.vram_watermark_floor};
        std::vector<std::string> notes;
        std::vector<View> views = board_views(st, &notes);
        for (auto& x : views) {
            auto ex = exhausted.find(x.token);
            if (ex == exhausted.end()) continue;   /* the demander's own rungs too (0b, 1b) */
            /* 1: its slack; 2: and its idle KV; 3: everything it reports (layers, arena, cond,
             * delta), so the next plan takes another engine or stops this one (rung 4) instead of
             * asking again for what it does not give. */
            x.v.extents.erase(std::remove_if(x.v.extents.begin(), x.v.extents.end(), [&](const Extent& e) {
                return ex->second >= 3 || e.cls == Class::Slack || (ex->second >= 2 && e.cls == Class::KvIdle);
            }), x.v.extents.end());
        }
        std::vector<EngineView> ev;
        for (const auto& x : views) ev.push_back(x.v);
        const Pressure pr = pressure(t, bytes, parkable_vram(0, ev), true, prm);
        bool grant = pr.need <= 0;
        if (!grant) {
            /* 5: the plan. */
            const int64_t slack = claim_slack(pr.watermark, prm);
            const uint64_t now = now_ns();
            Plan plan = plan_vram(pr.need + slack, 0, ev, cfg_.calib, prm, now, true);
            /* The slack is hysteresis (§8.4), never a reason to stop an engine: when the need
             * alone is covered without rung 4, plan for the need. */
            if (!plan.stop.empty() || !plan.ok()) {
                const Plan bare = plan_vram(pr.need, 0, ev, cfg_.calib, prm, now, true);
                if (bare.ok() && bare.stop.empty()) plan = bare;
            }
            /* The manager plans the same claim from its own table and logs where it differs. */
            if (hooks_.manager_event) hooks_.manager_event(mev_plan(cfg_.model, plan.need, now, ev, plan));
            if (!plan.ok() || (plan.items.empty() && plan.stop.empty())) {
                /* Short: name the active engines a plan over idle ones would need (§3.5: queue,
                 * then they yield at their next request boundary). */
                std::vector<EngineView> hyp = ev;
                for (auto& e : hyp) if (e.id != 0) e.in_flight = 0;
                const Plan h = plan_vram(pr.need + slack, 0, hyp, cfg_.calib, prm, now, true);
                std::set<int> need_ids(h.stop.begin(), h.stop.end());
                for (const PlanItem& it : h.items) need_ids.insert(it.engine);
                std::vector<std::string> blocked;
                std::string names;
                for (const auto& x : views)
                    if (x.v.id != 0 && x.v.in_flight > 0 && need_ids.count(x.v.id) && x.reachable) {
                        blocked.push_back(x.token);
                        names += (names.empty() ? "" : ", ") + x.v.model;
                    }
                board_.update([&](BoardState& s) {
                    BoardClaim* c = s.claim(res.id);
                    if (!c) return false;
                    if (c->blocked_on == blocked) return false;
                    c->blocked_on = blocked;
                    c->blocked_since_ns = blocked.empty() ? 0 : now_ns();
                    return true;
                });
                /* An active engine this claim waits on may itself be waiting on a claim queued
                 * behind this one (a parked engine restoring for its waiting request): it cannot
                 * yield, so this claim steps to the back of the queue and lets that one arbitrate
                 * (they would otherwise wait on each other until one times out). */
                bool all_claiming = !blocked.empty();
                for (const std::string& tok : blocked) {
                    bool claiming = false;
                    for (const BoardClaim& c : st.claims)
                        if (c.token == tok && c.id != res.id && c.state == "waiting") claiming = true;
                    all_claiming = all_claiming && claiming;
                }
                if (all_claiming) {
                    board_.update([&](BoardState& s) {
                        BoardClaim* c = s.claim(res.id);
                        if (!c) return false;
                        c->created_ns = now_ns();
                        c->state = "waiting";
                        return true;
                    });
                    RAD_INFO("mem: claim %s: %s %s waiting on a claim of its own; this claim goes to the back of the queue",
                             res.id.c_str(), names.c_str(), blocked.size() == 1 ? "is" : "are");
                    sleep_ms(cfg_.board_poll_ms);
                    continue;
                }
                const std::string note = fmt("need %s, the idle engines can give %s%s%s", gib(pr.need + slack).c_str(),
                                             gib(plan.freed).c_str(), names.empty() ? "" : "; waiting on active ",
                                             names.c_str());
                if (note != last_note) RAD_INFO("mem: claim %s: %s", res.id.c_str(), note.c_str());
                last_note = note;
                sleep_ms(cfg_.board_poll_ms);
                continue;
            }
            board_.update([&](BoardState& s) {
                BoardClaim* c = s.claim(res.id);
                if (!c || c->blocked_on.empty()) return false;
                c->blocked_on.clear();
                c->blocked_since_ns = 0;
                return true;
            });
            /* 6: orders, then 7: the measured free memory. */
            std::string took;
            for (int id : plan.stop)
                for (const auto& x : views) if (x.v.id == id) took += (took.empty() ? "" : ", ") + ("rung 4 exit " + x.v.model);
            std::map<std::string, int64_t> agg;
            for (const PlanItem& it : plan.items) {
                if (std::find(plan.stop.begin(), plan.stop.end(), it.engine) != plan.stop.end()) continue;
                for (const auto& x : views)
                    if (x.v.id == it.engine) agg[fmt("rung %s %s %s", name(it.rung), x.v.model.c_str(), name(it.cls))] += it.bytes;
            }
            for (const auto& [k, b] : agg) took += (took.empty() ? "" : ", ") + k + " " + gib(b);
            RAD_INFO("mem: claim %s: free %s, headroom %s (claims committing %s): need %s + %s slack; plan: %s",
                     res.id.c_str(), gib(v.free).c_str(), gib(pr.headroom).c_str(), gib(Q).c_str(), gib(pr.need).c_str(),
                     gib(slack).c_str(), took.c_str());
            int exits = 0;
            std::vector<std::string> done;
            std::map<std::string, std::pair<int64_t, int64_t>> per;
            const int64_t round_freed = execute(plan, views, res.id, &exits, &done, &per);
            res.freed += round_freed;
            for (const auto& [tok, pf] : per)
                if (pf.first > 0 && pf.second * 8 < pf.first) {
                    const int lvl = ++exhausted[tok];
                    RAD_INFO("mem: claim %s: a park order planned %s and gave back %s; its %s left out of later rounds",
                             res.id.c_str(), gib(pf.first).c_str(), gib(pf.second).c_str(),
                             lvl >= 3 ? "parkable extents are all" : lvl >= 2 ? "slack and idle KV are" : "slack is");
                }
            res.exits += exits;
            ++res.rounds;
            std::string dl;
            for (const auto& d : done) dl += (dl.empty() ? "" : "; ") + d;
            const int64_t credit = (int64_t)(cfg_.credit_wait_multiple * cfg_.calib.free_credit_ms) + cfg_.credit_wait_extra_ms;
            int64_t free_now = 0;
            const int64_t want_free = bytes + prm.vram_reserve + Q;
            /* With no exit, the victims' replies say what they gave back: wait for that much to be
             * credited, not for memory no one freed (a short round would otherwise wait out the
             * whole credit time before the next plan). */
            const int64_t expect = exits == 0 ? std::min(want_free, v.free + round_freed) : want_free;
            int64_t short_by = wait_free(expect, credit, &free_now);
            if (expect < want_free) short_by = std::max<int64_t>(0, want_free - free_now);
            RAD_INFO("mem: claim %s: round %d: %s; card free %s%s", res.id.c_str(), res.rounds, dl.c_str(),
                     gib(free_now).c_str(), short_by > 0 ? (", short " + gib(short_by)).c_str() : "");
            grant = short_by <= 0;
            /* Released VRAM is wiped by the driver shortly after its release and may be handed
             * out before that (VMem::set_commit_settle_ns): give the victims' releases time. */
            if (grant && cfg_.commit_settle_ms > 0) sleep_ms(cfg_.commit_settle_ms);
            if (!grant) {
                last_note = "after round " + std::to_string(res.rounds) + " short " + gib(short_by);
                if (++rounds_short >= std::max(1, cfg_.arbitration_rounds)) {
                    /* §3.5: past the rounds the claim queues; it is retried at the poll interval
                     * until it is granted or times out. */
                    sleep_ms(cfg_.board_poll_ms);
                }
                continue;
            }
        }
        /* 8: committing. The caller commits and then calls claim_done(). */
        board_.update([&](BoardState& s) {
            BoardClaim* c = s.claim(res.id);
            if (!c) return false;
            c->state = "committing";
            c->granted = bytes;
            c->blocked_on.clear();
            return true;
        });
        res.why = res.rounds == 0 ? "the headroom covered it"
                                  : fmt("%d round%s, %s given back, %d exit%s", res.rounds, res.rounds == 1 ? "" : "s",
                                        gib(res.freed).c_str(), res.exits, res.exits == 1 ? "" : "s");
        RAD_INFO("mem: claim %s granted in %lld ms: %s", res.id.c_str(), (long long)waited(), res.why.c_str());
        return finish(true);
    }
}

void Agent::claim_done(const std::string& id) {
    if (!id.empty() && hooks_.manager_claim_done) hooks_.manager_claim_done(id);
    if (id.empty() || !board_.opened()) return;
    board_.update([&](BoardState& s) {
        const size_t n = s.claims.size();
        s.claims.erase(std::remove_if(s.claims.begin(), s.claims.end(), [&](const BoardClaim& c) { return c.id == id; }),
                       s.claims.end());
        return s.claims.size() != n;
    });
}

/* ------------------------------------------------------------------ runtime claims */

void Agent::claim_async(int64_t bytes, const char* why) {
    if (bytes <= 0 || !arbitrated()) return;
    {
        std::lock_guard<std::mutex> lk(qmu_);
        async_bytes_ = std::max(async_bytes_, bytes);
        if (why) async_why_ = why;
    }
    async_posted_.fetch_add(1, std::memory_order_relaxed);
    qcv_.notify_all();
}

void Agent::claimer() {
    for (;;) {
        int64_t bytes = 0;
        std::string why;
        {
            std::unique_lock<std::mutex> lk(qmu_);
            qcv_.wait(lk, [&] { return qstop_ || async_bytes_ > 0; });
            if (qstop_) return;
            bytes = async_bytes_;
            why = async_why_;
            async_bytes_ = 0;
            claiming_ = true;
        }
        /* §5.3: a claim the engine's own memory covers bypasses the queue. The scheduler already
         * parked this engine's idle KV (reclaim_local) before the commit was refused, so what is
         * left is free chunks, taken by the arbitration's own rung 0b. */
        const ClaimResult r = claim_sync(bytes, why.empty() ? "a KV chunk the card refused" : why, cfg_.claim_timeout_ms);
        claim_done(r.id);
        {
            std::lock_guard<std::mutex> lk(qmu_);
            claiming_ = false;
        }
        /* Do not spin on a refused claim: the next shortfall posts another. */
        if (!r.granted) sleep_ms(cfg_.board_poll_ms);
    }
}

/* ------------------------------------------------------------------ orders in (§5.4) */

void Agent::remember(const std::string& order_id, int status, const std::string& reply) {
    if (order_id.empty()) return;
    std::lock_guard<std::mutex> lk(omu_);
    orders_.push_back({order_id, {status, reply}});
    while (orders_.size() > std::max<size_t>(cfg_.order_history, 1)) orders_.pop_front();
}

int Agent::order(const std::string& kind, const std::string& body, std::string* reply) {
    orders_in_.fetch_add(1);
    if ((int64_t)body.size() > cfg_.max_body) {
        *reply = err_body("too_large", fmt("an order body is at most %lld bytes", (long long)cfg_.max_body)).dump();
        orders_refused_.fetch_add(1);
        return 413;
    }
    const Json j = body.empty() ? Json::object() : Json::parse(body, nullptr, false);
    if (!j.is_object()) {
        *reply = err_body("bad_json", "the order body must be a JSON object").dump();
        orders_refused_.fetch_add(1);
        return 400;
    }
    const std::string oid = j.value("order_id", std::string());
    if (!oid.empty()) {
        std::lock_guard<std::mutex> lk(omu_);
        for (const auto& o : orders_)
            if (o.first == oid) { *reply = o.second.second; return o.second.first; }   /* idempotent */
    }
    int status = 200;
    if (kind == "park") status = handle_park(j, reply);
    else if (kind == "exit") status = handle_exit(j, reply);
    else if (kind == "activate") {
        activate();
        *reply = Json{{"state", model_state()}, {"engine_epoch", engine_epoch_.load()}}.dump();
    } else if (kind == "evict") {
        const bool all = j.value("all", false);
        const double idle_s = all ? -1.0 : j.value("idle_s", -2.0);
        if (!all && idle_s < 0) {
            *reply = err_body("bad_order", "evict takes {\"all\": true} or {\"idle_s\": seconds}; named conversations "
                                           "are not supported before Stage 7").dump();
            status = 400;
        } else {
            int64_t dropped = 0;
            const bool ran = hooks_.evict && jobs_->call([&] { dropped = hooks_.evict(idle_s); }, cfg_.park_deadline_ms + 2000);
            *reply = Json{{"dropped_entries", dropped}, {"ran", ran}}.dump();
            if (!ran) status = hooks_.evict ? 503 : 501;
        }
    } else {
        *reply = err_body("unknown", "no such order: " + kind).dump();
        status = 404;
    }
    if (status >= 400) orders_refused_.fetch_add(1);
    if (kind == "park" || kind == "exit") remember(oid, status, *reply);
    return status;
}

int Agent::handle_park(const Json& j, std::string* reply) {
    const std::string oid = j.value("order_id", std::string());
    if (exiting_.load()) {
        *reply = err_body("exiting", "this engine is exiting").dump();
        return 410;
    }
    if (j.contains("engine_epoch") && j["engine_epoch"].is_number() && j.value("engine_epoch", (uint64_t)0) != engine_epoch_.load()) {
        Json r = err_body("stale_epoch", "the order was planned over an older report");
        r["engine_epoch"] = engine_epoch_.load();
        *reply = r.dump();
        return 409;
    }
    /* §7: a generator is never paused mid-render, so a park order against a busy one is refused
     * whole (the arbiter plans again without it). */
    if (generator_kind(cfg_.kind) && busy()) {
        Json r = err_body("active", "this engine is rendering or has requests waiting");
        r["state"] = model_state();
        *reply = r.dump();
        return 409;
    }
    ParkWork w;
    Json refused = Json::array(), done = Json::array();
    const auto has_exec = [&](const char* x) { return std::find(cfg_.executors.begin(), cfg_.executors.end(), x) != cfg_.executors.end(); };
    if (j.contains("items") && j["items"].is_array())
        for (const auto& it : j["items"]) {
            const std::string k = it.is_object() ? it.value("kind", std::string()) : std::string();
            if (k == "slack") {
                const int64_t b = it.value("bytes", (int64_t)-1);
                w.slack_bytes = b < 0 || w.slack_bytes == INT64_MAX ? INT64_MAX : w.slack_bytes + b;
            } else if (k == "state_slots") {
                w.state_bytes += std::max<int64_t>(0, it.value("bytes", (int64_t)0));
            } else if (k == "kv_idle") {
                w.kv_bytes += std::max<int64_t>(0, it.value("bytes", (int64_t)0));
                const uint64_t c = it.value("older_than_ns", (uint64_t)0);
                if (c) {
                    const uint64_t m = (uint64_t)std::max<int64_t>(0, (int64_t)c - clock_offset_);
                    w.kv_cutoff_mono = std::max(w.kv_cutoff_mono, m);
                }
            } else if (k == "weights_tail" && std::find(cfg_.executors.begin(), cfg_.executors.end(), "weights") != cfg_.executors.end()) {
                if (it.contains("layers") && it["layers"].is_array())
                    for (const auto& l : it["layers"]) if (l.is_number_integer()) w.weight_layers.push_back(l.get<int32_t>());
                w.weight_bytes += std::max<int64_t>(0, it.value("bytes", (int64_t)0));
                w.weight_verify = w.weight_verify || it.value("verify", false);
                w.weight_probe_ms = std::max<int64_t>(w.weight_probe_ms, it.value("probe_ms", (int64_t)0));
            } else if (k == "arena" && has_exec("arena")) {
                const int64_t b = it.value("bytes", (int64_t)-1);
                w.arena_bytes = b < 0 || w.arena_bytes == INT64_MAX ? INT64_MAX : w.arena_bytes + b;
            } else if (k == "cond" && has_exec("cond")) {
                const int64_t b = it.value("bytes", (int64_t)-1);
                w.cond_bytes = b < 0 || w.cond_bytes == INT64_MAX ? INT64_MAX : w.cond_bytes + b;
            } else if (k == "lora_delta" && has_exec("lora")) {
                const int64_t b = it.value("bytes", (int64_t)-1);
                w.delta_bytes = b < 0 || w.delta_bytes == INT64_MAX ? INT64_MAX : w.delta_bytes + b;
            } else {
                /* An item this engine has no executor for. */
                Json r = it;
                r["reason"] = "unsupported";
                refused.push_back(r);
            }
        }
    if (w.kv_bytes > 0 && w.kv_cutoff_mono == 0) w.kv_cutoff_mono = mono_ns();
    w.why = "claim " + j.value("claim_id", std::string("?")) + " by " + j.value("model", std::string("?"));
    ParkDone d;
    bool ran = true;
    if (hooks_.park && (w.kv_bytes > 0 || w.slack_bytes > 0 || w.state_bytes > 0 || !w.weight_layers.empty() ||
                        w.arena_bytes > 0 || w.cond_bytes > 0 || w.delta_bytes > 0))
        ran = jobs_->call([&] { d = hooks_.park(w); }, cfg_.park_deadline_ms + 1000);
    if (!ran) {
        if (w.kv_bytes > 0) refused.push_back({{"kind", "kv_idle"}, {"reason", "deadline"}});
        if (w.slack_bytes > 0) refused.push_back({{"kind", "slack"}, {"reason", "deadline"}});
        if (!w.weight_layers.empty()) refused.push_back({{"kind", "weights_tail"}, {"reason", "deadline"}});
        if (w.arena_bytes > 0 || w.cond_bytes > 0 || w.delta_bytes > 0) refused.push_back({{"kind", "arena"}, {"reason", "deadline"}});
    } else {
        if (w.arena_bytes > 0) done.push_back({{"kind", "arena"}, {"bytes", d.arena_freed}});
        if (w.cond_bytes > 0) done.push_back({{"kind", "cond"}, {"bytes", d.cond_freed}});
        if (w.delta_bytes > 0) done.push_back({{"kind", "lora_delta"}, {"bytes", d.delta_freed}});
        if (!d.regions_refused.empty() && (w.arena_bytes > 0 || w.cond_bytes > 0 || w.delta_bytes > 0))
            refused.push_back({{"kind", "arena"}, {"reason", d.regions_refused}});
        if (!w.weight_layers.empty()) {
            done.push_back({{"kind", "weights_tail"}, {"groups", d.weights_groups}, {"bytes", d.weights_freed}});
            if (!d.weights_refused.empty())
                refused.push_back({{"kind", "weights_tail"}, {"reason", d.weights_refused}});
        }
        if (w.kv_bytes > 0)
            done.push_back({{"kind", "kv_idle"}, {"entries", d.kv_entries}, {"bytes", d.kv_bytes}, {"dropped", d.kv_dropped},
                            {"deferred", d.kv_deferred}});
        if (w.slack_bytes > 0 || d.decommitted > 0) done.push_back({{"kind", "slack"}, {"bytes", d.decommitted}});
        if (w.state_bytes > 0)
            done.push_back({{"kind", "state_slots"}, {"bytes", d.state_released}, {"sequence_limit", d.seqs}});
    }
    const uint64_t ep = engine_epoch_.fetch_add(1) + 1;
    publish_due_.store(true);
    ccv_.notify_all();
    RAD_INFO("mem: park order %s (%s): %s freed (idle KV %lld entries %s, free chunks %s, state slots %s%s%s)%s",
             oid.c_str(), w.why.c_str(), gib(d.vram_freed).c_str(), (long long)d.kv_entries, gib(d.kv_bytes).c_str(),
             gib(d.decommitted).c_str(), gib(d.state_released).c_str(),
             d.seqs > 0 ? fmt(", sequence limit %lld", (long long)d.seqs).c_str() : "",
             ((w.weight_layers.empty() ? std::string() : fmt(", layers %d groups %s%s", d.weights_groups, gib(d.weights_freed).c_str(),
                                                d.weights_refused.empty() ? "" : (" (" + d.weights_refused + ")").c_str())) +
              (w.arena_bytes > 0 || w.cond_bytes > 0 || w.delta_bytes > 0
                  ? fmt(", arena %s, cond %s, lora delta %s%s", gib(d.arena_freed).c_str(), gib(d.cond_freed).c_str(),
                        gib(d.delta_freed).c_str(), d.regions_refused.empty() ? "" : (" (" + d.regions_refused + ")").c_str())
                  : std::string())).c_str(),
             ran ? "" : "; the loop did not run it in time");
    *reply = Json{{"order_id", oid}, {"engine_epoch", ep}, {"state", model_state()}, {"vram_freed", d.vram_freed},
                  {"done", done}, {"refused", refused}}.dump();
    return 200;
}

int Agent::handle_exit(const Json& j, std::string* reply) {
    const std::string oid = j.value("order_id", std::string());
    if (exiting_.load()) {
        *reply = Json{{"order_id", oid}, {"state", "exiting"}}.dump();
        return 200;
    }
    /* M7: only with nothing in flight, waiting, or just arrived. */
    if (!ready_.load() || busy() || (hooks_.try_exit && !hooks_.try_exit())) {
        Json r = err_body("active", "this engine has requests in flight or waiting");
        r["state"] = model_state();
        *reply = r.dump();
        return 409;
    }
    exiting_.store(true);
    RAD_INFO("mem: model %s -> exiting: exit order %s for claim %s by %s (rung 4); this engine leaves the card",
             "warm", oid.c_str(), j.value("claim_id", std::string("?")).c_str(), j.value("model", std::string("?")).c_str());
    leave();
    {
        std::lock_guard<std::mutex> lk(cmu_);
        exit_at_mono_ = mono_ns() + 100000000ull;   /* let this reply leave first */
    }
    ccv_.notify_all();
    *reply = Json{{"order_id", oid}, {"state", "exiting"}, {"engine_epoch", engine_epoch_.load()}}.dump();
    return 200;
}

}  /* namespace rad::mp */
