/* agent_orders.cpp -- the agent's claims and orders (docs/MANAGER.md §14, docs/MEMORY_PRESSURE.md
 * §5.4, §4.2): the claims this engine sends to radiance manager, the extents it pushes to it, and
 * the park and exit orders it carries out for it. The engine decides nothing about another engine:
 * it asks, it gives back, it executes and it reports. See agent.h. */
#include "mempress/agent.h"
#include "manager_protocol.h"
#include "mempress/mevents.h"

#include "mempress/clock.h"
#include "rad_internal.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <thread>

namespace rad::mp {
namespace {

using Json = Agent::Json;

std::string gib(int64_t b) { return fmt("%.2f GiB", (double)b / (double)(1ll << 30)); }

void sleep_ms(int64_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(std::max<int64_t>(ms, 1))); }

Json err_body(const std::string& reason, const std::string& msg) {
    return Json{{"reason", reason}, {"error", {{"message", msg}, {"type", "invalid_request_error"}, {"code", reason}}}};
}

/* Generator kinds: no mid-render pause (§7), so a park order against a busy one is 409 active. */
bool generator_kind(const std::string& k) { return k == "image" || k == "audio" || k == "video" || k == "shape"; }

}  /* namespace */

void Agent::note_refused(const std::string& reason) {
    std::lock_guard<std::mutex> lk(fmu_);
    ++refused_by_[reason.empty() ? std::string("refused") : reason];
}

/* ------------------------------------------------------------------ readiness */

void Agent::set_ready() {
    ready_.store(true);
    publish_due_.store(true);
    ccv_.notify_all();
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
        ClaimResult r = claim_sync(bytes, why, cfg_.claim_timeout_ms, true);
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
    /* The manager's copy of this engine's extents (docs/MANAGER.md §12): pushed when they change
     * and, unchanged, every 5 s. An engine started by hand has nobody to tell. */
    if (!hooks_.manager_event) return;
    const std::string st = model_state();
    const Load l = load_now();
    std::vector<Extent> ext = table_.snapshot();
    int64_t committed = 0, w = 0;
    for (const Extent& e : ext) {
        committed += e.vram_bytes;
        if (parkable(e) && e.cls == Class::Weights) w += e.vram_bytes;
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
        now - published_mono_ < (uint64_t)std::max<int64_t>(cfg_.publish_ms, 1) * 1000000ull)
        return;
    published_sig_ = sig;
    published_mono_ = now;
    const std::string ev = mev_extents(cfg_.model, in_flight, last_active, committed, engine_epoch_.load(), ext);
    const size_t h = std::hash<std::string>{}(ev.substr(ev.find('{')));
    if (h != mev_hash_ || now - mev_sent_mono_ > 5000000000ull) {
        hooks_.manager_event(ev);
        mev_hash_ = h;
        mev_sent_mono_ = now;
    }
}

void Agent::publish_tick() {
    if (!hooks_.manager_event) return;
    publish(publish_due_.exchange(false));
}

/* ------------------------------------------------------------------ claims */

ClaimResult Agent::claim_sync(int64_t bytes, const std::string& why, int64_t timeout_ms, bool request_bound) {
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
        if (!granted) note_refused("claim");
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
    /* radiance manager decides (docs/MANAGER.md §12); with no answer from it (the link is dead),
     * only what is already this engine's own is granted. */
    if (hooks_.manager_claim) {
        res.id = fmt("c-%lld-%d", (long long)cfg_.pid, claim_seq_.fetch_add(1) + 1);
        if (hooks_.manager_claim(res.id, bytes, why, timeout_ms, request_bound, &res)) {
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
    /* Started by hand (no control socket): a single engine. Its budget is the card as it found it;
     * it claims from nobody, so its own claim is granted at once and the commit that follows
     * succeeds or fails on the card itself (docs/MANAGER.md §14). */
    res.why = "a single engine: no manager to ask";
    return finish(true);
}

void Agent::claim_done(const std::string& id) {
    if (!id.empty() && hooks_.manager_claim_done) hooks_.manager_claim_done(id);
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
        const ClaimResult r = claim_sync(bytes, why.empty() ? "a KV chunk the card refused" : why, cfg_.claim_timeout_ms, true);
        claim_done(r.id);
        {
            std::lock_guard<std::mutex> lk(qmu_);
            claiming_ = false;
        }
        /* Do not spin on a refused claim: the next shortfall posts another. */
        if (!r.granted) sleep_ms(cfg_.claim_retry_ms);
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
        note_refused("too_large");
        return 413;
    }
    const Json j = body.empty() ? Json::object() : Json::parse(body, nullptr, false);
    if (!j.is_object()) {
        *reply = err_body("bad_json", "the order body must be a JSON object").dump();
        orders_refused_.fetch_add(1);
        note_refused("bad_json");
        return 400;
    }
    const std::string oid = j.value("order_id", std::string());
    if (!oid.empty()) {
        std::lock_guard<std::mutex> lk(omu_);
        for (const auto& o : orders_)
            if (o.first == oid) { *reply = o.second.second; return o.second.first; }   /* idempotent */
    }
    int status = 200;
    /* Park and exit orders are the manager's (docs/MANAGER.md §14). An engine with no manager
     * parks for nobody and stops for nobody: whoever sent this is not its arbiter. */
    if ((kind == "park" || kind == "exit") && !managed()) {
        Json r = err_body(RAD_MANAGER_REASON_NO_MANAGER, "this engine was started by hand and takes orders from nobody: only radiance "
                                        "manager orders a park or an exit");
        r["state"] = model_state();
        *reply = r.dump();
        status = 409;
    }
    else if (kind == "park") status = handle_park(j, reply);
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
            const bool ran = hooks_.evict && jobs_->call([&] { dropped = hooks_.evict(idle_s); }, cfg_.order_wait_ms);
            *reply = Json{{"dropped_entries", dropped}, {"ran", ran}}.dump();
            if (!ran) status = hooks_.evict ? 503 : 501;
        }
    } else {
        *reply = err_body("unknown", "no such order: " + kind).dump();
        status = 404;
    }
    if (status >= 400) {
        orders_refused_.fetch_add(1);
        const Json r = Json::parse(*reply, nullptr, false);
        note_refused(r.is_object() ? r.value("reason", std::string("refused")) : std::string("refused"));
    }
    if (kind == "park" || kind == "exit") remember(oid, status, *reply);
    return status;
}

int Agent::handle_park(const Json& j, std::string* reply) {
    const std::string oid = j.value("order_id", std::string());
    if (exiting_.load()) {
        *reply = err_body(RAD_MANAGER_REASON_EXITING, "this engine is exiting").dump();
        return 410;
    }
    if (j.contains("engine_epoch") && j["engine_epoch"].is_number() && j.value("engine_epoch", (uint64_t)0) != engine_epoch_.load()) {
        Json r = err_body(RAD_MANAGER_REASON_STALE_EPOCH, "the order was planned over an older report");
        r["engine_epoch"] = engine_epoch_.load();
        *reply = r.dump();
        return 409;
    }
    /* §7: a generator is never paused mid-render, so a park order against a busy one is refused
     * whole (the arbiter plans again without it). */
    if (generator_kind(cfg_.kind) && busy()) {
        Json r = err_body(RAD_MANAGER_REASON_ACTIVE, "this engine is rendering or has requests waiting");
        r["state"] = model_state();
        *reply = r.dump();
        return 409;
    }
    ParkWork w;
    /* The deadline is the manager's (its mem-park-deadline-ms, in every order): the park stops
     * there and answers with what it did (I7). */
    w.deadline_ms = j.contains("deadline_ms") && j["deadline_ms"].is_number_integer()
                        ? std::max<int64_t>(0, j["deadline_ms"].get<int64_t>()) : 0;
    const int64_t wait_ms = w.deadline_ms > 0 ? w.deadline_ms + 1000 : cfg_.order_wait_ms;
    Json refused = Json::array(), done = Json::array();
    const auto has_exec = [&](const char* x) { return std::find(cfg_.executors.begin(), cfg_.executors.end(), x) != cfg_.executors.end(); };
    if (j.contains("items") && j["items"].is_array())
        for (const auto& it : j["items"]) {
            const std::string k = it.is_object() ? it.value("kind", std::string()) : std::string();
            if (k == RAD_MANAGER_ITEM_SLACK) {
                const int64_t b = it.value("bytes", (int64_t)-1);
                w.slack_bytes = b < 0 || w.slack_bytes == INT64_MAX ? INT64_MAX : w.slack_bytes + b;
            } else if (k == RAD_MANAGER_ITEM_STATE_SLOTS) {
                w.state_bytes += std::max<int64_t>(0, it.value("bytes", (int64_t)0));
            } else if (k == RAD_MANAGER_ITEM_KV_IDLE) {
                w.kv_bytes += std::max<int64_t>(0, it.value("bytes", (int64_t)0));
                const uint64_t c = it.value("older_than_ns", (uint64_t)0);
                if (c) {
                    const uint64_t m = (uint64_t)std::max<int64_t>(0, (int64_t)c - clock_offset_);
                    w.kv_cutoff_mono = std::max(w.kv_cutoff_mono, m);
                }
            } else if (k == RAD_MANAGER_ITEM_WEIGHTS_TAIL && std::find(cfg_.executors.begin(), cfg_.executors.end(), "weights") != cfg_.executors.end()) {
                if (it.contains("layers") && it["layers"].is_array())
                    for (const auto& l : it["layers"]) if (l.is_number_integer()) w.weight_layers.push_back(l.get<int32_t>());
                w.weight_bytes += std::max<int64_t>(0, it.value("bytes", (int64_t)0));
                w.weight_verify = w.weight_verify || it.value("verify", false);
                w.weight_probe_ms = std::max<int64_t>(w.weight_probe_ms, it.value("probe_ms", (int64_t)0));
            } else if (k == RAD_MANAGER_ITEM_ARENA && has_exec("arena")) {
                const int64_t b = it.value("bytes", (int64_t)-1);
                w.arena_bytes = b < 0 || w.arena_bytes == INT64_MAX ? INT64_MAX : w.arena_bytes + b;
            } else if (k == RAD_MANAGER_ITEM_COND && has_exec("cond")) {
                const int64_t b = it.value("bytes", (int64_t)-1);
                w.cond_bytes = b < 0 || w.cond_bytes == INT64_MAX ? INT64_MAX : w.cond_bytes + b;
            } else if (k == RAD_MANAGER_ITEM_LORA_DELTA && has_exec("lora")) {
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
        ran = jobs_->call([&] { d = hooks_.park(w); }, wait_ms);
    if (!ran) {
        if (w.kv_bytes > 0) refused.push_back({{"kind", RAD_MANAGER_ITEM_KV_IDLE}, {"reason", "deadline"}});
        if (w.slack_bytes > 0) refused.push_back({{"kind", RAD_MANAGER_ITEM_SLACK}, {"reason", "deadline"}});
        if (!w.weight_layers.empty()) refused.push_back({{"kind", RAD_MANAGER_ITEM_WEIGHTS_TAIL}, {"reason", "deadline"}});
        if (w.arena_bytes > 0 || w.cond_bytes > 0 || w.delta_bytes > 0) refused.push_back({{"kind", RAD_MANAGER_ITEM_ARENA}, {"reason", "deadline"}});
    } else {
        if (w.arena_bytes > 0) done.push_back({{"kind", RAD_MANAGER_ITEM_ARENA}, {"bytes", d.arena_freed}});
        if (w.cond_bytes > 0) done.push_back({{"kind", RAD_MANAGER_ITEM_COND}, {"bytes", d.cond_freed}});
        if (w.delta_bytes > 0) done.push_back({{"kind", RAD_MANAGER_ITEM_LORA_DELTA}, {"bytes", d.delta_freed}});
        if (!d.regions_refused.empty() && (w.arena_bytes > 0 || w.cond_bytes > 0 || w.delta_bytes > 0))
            refused.push_back({{"kind", RAD_MANAGER_ITEM_ARENA}, {"reason", d.regions_refused}});
        if (!w.weight_layers.empty()) {
            done.push_back({{"kind", RAD_MANAGER_ITEM_WEIGHTS_TAIL}, {"groups", d.weights_groups}, {"bytes", d.weights_freed}});
            if (!d.weights_refused.empty())
                refused.push_back({{"kind", RAD_MANAGER_ITEM_WEIGHTS_TAIL}, {"reason", d.weights_refused}});
        }
        if (w.kv_bytes > 0)
            done.push_back({{"kind", RAD_MANAGER_ITEM_KV_IDLE}, {"entries", d.kv_entries}, {"bytes", d.kv_bytes}, {"dropped", d.kv_dropped},
                            {"deferred", d.kv_deferred}});
        if (w.slack_bytes > 0 || d.decommitted > 0) done.push_back({{"kind", RAD_MANAGER_ITEM_SLACK}, {"bytes", d.decommitted}});
        if (w.state_bytes > 0)
            done.push_back({{"kind", RAD_MANAGER_ITEM_STATE_SLOTS}, {"bytes", d.state_released}, {"sequence_limit", d.seqs}});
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
        Json r = err_body(RAD_MANAGER_REASON_ACTIVE, "this engine has requests in flight or waiting");
        r["state"] = model_state();
        *reply = r.dump();
        return 409;
    }
    exiting_.store(true);
    RAD_INFO("mem: model %s -> exiting: exit order %s for claim %s by %s (rung 4); this engine leaves the card",
             "warm", oid.c_str(), j.value("claim_id", std::string("?")).c_str(), j.value("model", std::string("?")).c_str());
    {
        std::lock_guard<std::mutex> lk(cmu_);
        exit_at_mono_ = mono_ns() + 100000000ull;   /* let this reply leave first */
    }
    ccv_.notify_all();
    *reply = Json{{"order_id", oid}, {"state", "exiting"}, {"engine_epoch", engine_epoch_.load()}}.dump();
    return 200;
}

}  /* namespace rad::mp */
