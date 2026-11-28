/* x_kv.cpp -- the KV executor; see x_kv.h. */
#include "mempress/x_kv.h"

#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/prefix.h"
#include "mempress/hoststore.h"
#include "mempress/hostbudget.h"
#include "place/heat.h"
#include "place/mover.h"
#include "runtime/tierexec.h"

#include "rad_internal.h"

#include <algorithm>

namespace rad::mp {

void XKv::configure(Config c, Deps d) {
    cfg_ = c;
    d_ = std::move(d);
}

bool XKv::host_on() const {
    return d_.pump && d_.tiers && d_.tiers->host_on() && !d_.ranks.empty() &&
           d_.ranks[0].tierx && d_.ranks[0].tierx->enabled() && d_.prefix && d_.prefix->demotable();
}

bool XKv::shadow_wanted() const {
    if (cfg_.shadow_always || !d_.vram_level) return true;
    return d_.vram_level() >= Level::Low;
}

/* ------------------------------------------------------------------ copies */

void XKv::land_pump() {
    if (!d_.pump || d_.pump->copy.empty()) return;
    TierPump& P = *d_.pump;
    bool good = true;
    for (size_t i = 0; i < d_.ranks.size(); ++i) {
        if (P.copy_st[i] == 0) P.copy_st[i] = d_.ranks[i].tierx->wait_copy();
        if (P.copy_st[i] < 0) good = false;
    }
    if (d_.ranks.size() > 1) (void)rad_dev_set(d_.ranks[0].device);
    const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
    d_.ranks[0].tierx->report_pass(P.copy, ok, rad_mono_ns());
    P.copy.clear();
}

int XKv::copy_now(std::vector<TierJob>& jobs) {
    if (jobs.empty()) return RAD_OK;
    const size_t step = (size_t)std::max<int64_t>(1, d_.pump ? d_.pump->max_copy : 1);
    int rc = RAD_OK;
    for (size_t at = 0; at < jobs.size(); at += step) {
        std::vector<TierJob> part(jobs.begin() + (long)at,
                                  jobs.begin() + (long)std::min(jobs.size(), at + step));
        std::vector<int> st(d_.ranks.size(), 0);
        for (size_t i = 0; i < d_.ranks.size(); ++i) {
            const int s = d_.ranks[i].tierx->issue_copy(part, d_.ranks[i].compute());
            if (s < 0) st[i] = s;
        }
        bool good = true;
        for (size_t i = 0; i < d_.ranks.size(); ++i) {
            if (st[i] == 0) st[i] = d_.ranks[i].tierx->wait_copy();
            if (st[i] < 0) good = false;
        }
        if (d_.ranks.size() > 1) (void)rad_dev_set(d_.ranks[0].device);
        const std::vector<char> ok(part.size(), good ? 1 : 0);
        d_.ranks[0].tierx->report_pass(part, ok, rad_mono_ns());
        if (!good) rc = RAD_E_DEVICE;
    }
    return rc;
}

bool XKv::flush_copies() {
    if (!d_.pump || d_.ranks.empty() || !d_.ranks[0].tierx->enabled()) return false;
    TierPump& P = *d_.pump;
    IdleTiers& T = *d_.tiers;
    bool landed = false;
    const uint64_t t0 = rad_mono_ns();
    struct Note {
        IdleTiers& t; uint64_t t0; bool worked = false;
        ~Note() { if (worked) t.note_flush((int64_t)(rad_mono_ns() - t0)); }
    } note{T, t0};
    /* Bounded: each round lands one batch of P.max_copy entries. */
    for (int round = 0; round < 64; ++round) {
        if (!P.copy.empty()) {
            note.worked = true;
            bool good = true;
            for (size_t i = 0; i < d_.ranks.size(); ++i) {
                if (P.copy_st[i] == 0) P.copy_st[i] = d_.ranks[i].tierx->wait_copy();
                if (P.copy_st[i] < 0) good = false;
            }
            if (d_.ranks.size() > 1) (void)rad_dev_set(d_.ranks[0].device);
            const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
            d_.ranks[0].tierx->report_pass(P.copy, ok, rad_mono_ns());
            P.copy.clear();
            landed = landed || good;
        }
        if (!T.writeback_waiting()) break;
        T.plan_writeback(P.max_copy, &P.copy);
        if (P.copy.empty()) break;
        P.copy_st.assign(d_.ranks.size(), 0);
        for (size_t i = 0; i < d_.ranks.size(); ++i) {
            const int st = d_.ranks[i].tierx->issue_copy(P.copy, d_.ranks[i].compute());
            if (st < 0) P.copy_st[i] = st;
        }
        if (d_.ranks.size() > 1) (void)rad_dev_set(d_.ranks[0].device);
    }
    return landed;
}

/* ------------------------------------------------------------------ park and drop */

XKv::ParkResult XKv::park(uint64_t cutoff_ns, int64_t bytes, const char* why,
                          const std::unordered_set<BlockHash, BlockHashHash>* spare,
                          const std::function<bool(const std::vector<int32_t>&)>& filter,
                          bool copy, int64_t deadline_ms, bool evict_at_deadline) {
    ParkResult r;
    const int64_t bound_ms = deadline_ms < 0 ? cfg_.reclaim_deadline_ms : deadline_ms;
    const HostAllocationDeadline allocation_deadline(bound_ms);
    PrefixCache* pc = d_.prefix;
    if (!pc || !pc->enabled() || bytes <= 0) return r;
    const uint64_t t0 = rad_mono_ns();
    uint64_t t_plan = t0, t_copy = t0;
    const int64_t eb = pc->entry_pool_bytes();
    if (eb <= 0) return r;

    /* The expert loan's drop: only what is already clean, no copy (tier_tick). */
    if (!copy) {
        if (!d_.tiers) return r;
        r.entries = pc->drop_clean();
        r.bytes = r.entries * eb;
    } else {
        const int64_t want = bytes == INT64_MAX ? INT64_MAX : (bytes + eb - 1) / eb;
        std::vector<BlockHash> cand;
        if (filter) {
            /* Every candidate, then those whose blocks the caller needs back. */
            std::vector<BlockHash> all;
            pc->park_candidates(cutoff_ns, INT64_MAX, spare, &all);
            for (const BlockHash& h : all) {
                if ((int64_t)cand.size() >= want) break;
                const std::vector<int32_t>* blocks = pc->entry_blocks(h);
                if (blocks && filter(*blocks)) cand.push_back(h);
            }
        } else {
            pc->park_candidates(cutoff_ns, want, spare, &cand);
        }
        if (cand.empty()) return r;

        if (!host_on()) {
            /* No host tier (a streamed group's cache, unified memory, no store): what leaves VRAM
             * is lost, as eviction always was without one. */
            r.dropped = drop(cand, "no_host_tier");
            r.dropped_bytes = r.dropped * eb;
            return r;
        }
        IdleTiers& T = *d_.tiers;
        /* 1. Nothing pending: land the copy batch in flight. */
        land_pump();
        /* Slices of one copy pass: slots for the slice (pinning a host-store segment when one is
         * needed, which on a host short of free memory costs 0.1-0.4 s a 64 MiB segment), the copy,
         * then its entries leave VRAM. The deadline bounds the whole park: the rest stays
         * resident (`deferred`) for the caller to ask again (I7: a park completes or stops under
         * its own deadline). */
        const size_t step = (size_t)std::max<int64_t>(1, d_.pump->max_copy);
        uint64_t slot_ns = 0, copy_ns = 0;
        size_t at = 0;
        bool grow = cfg_.park_grow_host;
        while (at < cand.size() && HostAllocationDeadline::wait_ms(1) > 0) {
            std::vector<BlockHash> slice(cand.begin() + (long)at,
                                         cand.begin() + (long)std::min(cand.size(), at + step));
            const uint64_t ts = rad_mono_ns();
            /* 2. A targeted write-back of the entries that have no host copy. */
            std::vector<TierJob> jobs;
            std::vector<BlockHash> refused, lost;
            const size_t visited = T.plan_writeback_for(slice, &jobs, &refused, grow);
            if (visited == 0) break;
            at += visited;
            slice.resize(visited);
            if (!refused.empty()) grow = false;
            /* 3. The host ladder's stand-in: room from a cheaper host-only entry, else the entry
             * is not kept. */
            for (const BlockHash& k : refused) {
                bool placed = false;
                BlockHash v;
                for (int tries = 0; tries < std::max(1, d_.pump->slow_budget) &&
                                    HostAllocationDeadline::wait_ms(1) > 0 &&
                                    T.cheaper_host_entry(k, &v) &&
                                    (!spare || !spare->count(v)); ++tries) {
                    (void)drop({ v }, "host_full");
                    std::vector<BlockHash> again;
                    if (T.plan_writeback_for({ k }, &jobs, &again, false) && again.empty()) {
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    if (!evict_at_deadline && HostAllocationDeadline::wait_ms(1) == 0) ++r.deferred;
                    else lost.push_back(k);
                }
            }
            const uint64_t tc = rad_mono_ns();
            slot_ns += tc - ts;
            r.copied += (int64_t)jobs.size();
            (void)copy_now(jobs);
            copy_ns += rad_mono_ns() - tc;
            /* 4. Every entry of the slice now clean leaves VRAM. */
            for (const BlockHash& k : slice)
                if (pc->park_entry(k)) { ++r.entries; r.bytes += eb; }
            if (!lost.empty()) {
                const int64_t n = drop(lost, "host_full");
                r.dropped += n;
                r.dropped_bytes += n * eb;
            }
        }
        if (evict_at_deadline && at < cand.size()) {
            const std::vector<BlockHash> expired(cand.begin() + (long)at, cand.end());
            const int64_t n = drop(expired, "park_deadline");
            r.dropped += n;
            r.dropped_bytes += n * eb;
        } else {
            r.deferred += (int64_t)(cand.size() - at);
        }
        t_plan = t0 + slot_ns;
        t_copy = t_plan + copy_ns;
    }
    if (r.entries <= 0 && r.dropped <= 0 && r.deferred <= 0) return r;
    const int64_t bs = pc->block_size();
    const double ms = (double)(rad_mono_ns() - t0) / 1e6;
    std::string line = fmt("park kv_idle %lld entries (%lld tok) %s vram->host (%lld copied, %lld "
                           "already on host) in %.1f ms for %s",
                           (long long)r.entries, (long long)(r.entries * bs),
                           humanb(r.bytes).c_str(), (long long)r.copied,
                           (long long)std::max<int64_t>(0, r.entries - r.copied), ms,
                           why ? why : "a reclaim");
    if (r.copied > 0)
        line += fmt(" [slots %.1f ms, copy %.1f ms (%.2f GiB/s)]", (double)(t_plan - t0) / 1e6,
                    (double)(t_copy - t_plan) / 1e6,
                    t_copy > t_plan ? (double)(r.copied * eb) / (double)(1ull << 30) /
                                          ((double)(t_copy - t_plan) / 1e9) : 0.0);
    if (r.dropped > 0) line += fmt("; %lld entries dropped after host parking could not keep them",
                                   (long long)r.dropped);
    if (r.deferred > 0)
        line += fmt("; %lld entries left resident at the park's deadline of %lld ms",
                    (long long)r.deferred, (long long)bound_ms);
    RAD_INFO("mem: %s", line.c_str());
    {
        std::lock_guard<std::mutex> lk(cmu_);
        ++parks_;
        park_entries_ += r.entries;
        park_bytes_ += r.bytes;
        park_copied_ += r.copied;
        last_park_ = line;
    }
    return r;
}

int64_t XKv::drop(const std::vector<BlockHash>& keys, const char* reason) {
    PrefixCache* pc = d_.prefix;
    if (!pc || keys.empty()) return 0;
    int64_t tokens = 0, vb = 0, hb = 0;
    const int64_t n = pc->drop(keys, &tokens, &vb, &hb);
    if (n <= 0) return 0;
    const std::string why = reason ? reason : "unknown";
    if (why == "ttl") pc->note_expired(n);
    const std::string line = fmt("drop kv_idle %lld entries (%lld tok, %s in VRAM, %s on host) "
                                 "reason=%s (re-prefill on return)", (long long)n, (long long)tokens,
                                 humanb(vb).c_str(), humanb(hb).c_str(), why.c_str());
    if (why == "ttl") RAD_INFO("mem: %s", line.c_str());
    else RAD_WARN("mem: %s", line.c_str());
    std::lock_guard<std::mutex> lk(cmu_);
    ++drops_;
    drop_entries_ += n;
    drop_bytes_ += vb + hb;
    Reason& rr = by_reason_[why];
    rr.entries += n;
    rr.bytes += vb + hb;
    ++rr.events;
    last_drop_ = line;
    return n;
}

void XKv::note_dropped(const char* reason, int64_t entries) {
    if (entries <= 0) return;
    const int64_t eb = d_.prefix ? d_.prefix->entry_pool_bytes() : 0;
    std::lock_guard<std::mutex> lk(cmu_);
    drop_entries_ += entries;
    drop_bytes_ += entries * eb;
    Reason& rr = by_reason_[reason ? reason : "unknown"];
    rr.entries += entries;
    rr.bytes += entries * eb;
    ++rr.events;
}

int64_t XKv::decommit_slack(int64_t bytes, uint64_t min_idle_ns, const char* why) {
    int64_t done = 0;
    for (const Rank& rk : d_.ranks) {
        if (!rk.kv) continue;
        if (d_.ranks.size() > 1 && rad_dev_set(rk.device) < 0) continue;
        done += rk.kv->decommit_free_chunks(bytes, min_idle_ns);
    }
    if (d_.ranks.size() > 1) (void)rad_dev_set(d_.ranks[0].device);
    if (done <= 0) return 0;
    RAD_INFO("mem: park slack kv_chunks %s decommit for %s [rung 0]", humanb(done).c_str(),
             why ? why : "a reclaim");
    std::lock_guard<std::mutex> lk(cmu_);
    ++decommits_;
    decommit_bytes_ += done;
    return done;
}

/* ------------------------------------------------------------------ the ticks */

/* Runs every iteration, busy or idle. A host copy is reported once its event signals, so the
 * first tick after it lands collects it and hands out the next. The scheduler's lock covers only
 * the bookkeeping (planning and reporting touch rank 0's manager, the prefix cache and the index
 * an HTTP cancel changes); issuing and polling touch none of that, and a transfer's records stay
 * pending while it is out. */
void XKv::tier_tick() {
    if (!d_.pump || d_.ranks.empty() || !d_.ranks[0].tierx->enabled()) return;
    TierPump& P = *d_.pump;
    IdleTiers& T = *d_.tiers;
    TierExec& lead = *d_.ranks[0].tierx;
    const uint64_t now = rad_mono_ns();

    /* ---- a copy that has landed on every rank is reported ---------------------------------- */
    if (!P.copy.empty()) {
        bool all = true, good = true;
        for (size_t i = 0; i < d_.ranks.size(); ++i) {
            if (P.copy_st[i] == 0) P.copy_st[i] = d_.ranks[i].tierx->copy_state();
            if (P.copy_st[i] == 0) all = false;
            else if (P.copy_st[i] < 0) good = false;
        }
        if (d_.ranks.size() > 1) (void)rad_dev_set(d_.ranks[0].device);
        if (all) {
            /* RADIANCE_DEBUG_TIER_VERIFY: each follower's hash of the replicated groups it
             * gathered is held against the window the leader wrote. */
            if (lead.verifying_replicated()) {
                for (size_t i = 1; i < d_.ranks.size(); ++i)
                    for (const TierJob& j : P.copy) {
                        uint64_t sum = 0;
                        if (d_.ranks[i].tierx->take_replicated_sum(j.key, &sum) && good)
                            (void)lead.verify_replicated(j, (int)i, sum);
                    }
            }
            /* A copy is good only if every rank's shard landed. */
            const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
            {
                const auto lk = d_.hold();
                lead.report_pass(P.copy, ok, now);
            }
            P.copy.clear();
        }
    }

    /* ---- the next copy: copy on idle, when it is worth it (§6.3) ---------------------------- */
    const bool shadow = shadow_wanted();
    if (!shadow) (void)T.compact_queue();
    if (P.copy.empty() && shadow && T.writeback_waiting()) {
        {
            const auto lk = d_.hold();
            T.plan_writeback(P.max_copy, &P.copy);
        }
        if (!P.copy.empty()) {
            P.copy_st.assign(d_.ranks.size(), 0);
            for (size_t i = 0; i < d_.ranks.size(); ++i) {
                const int st = d_.ranks[i].tierx->issue_copy(P.copy, d_.ranks[i].compute());
                if (st < 0) P.copy_st[i] = st;
            }
            if (d_.ranks.size() > 1) (void)rad_dev_set(d_.ranks[0].device);
        }
    }

    /* ---- the expert loan wants the blocks: entries whose copy landed leave VRAM ------------- */
    if (d_.lending && *d_.lending) {
        int64_t ceiling = 0;
        for (const Rank& r : d_.ranks) ceiling = std::max(ceiling, r.mover->loan_ceiling(Mover::kLendKV));
        const auto lk = d_.hold();
        if (d_.ranks[0].kv->loan_tokens() < ceiling)
            (void)park(now, INT64_MAX, "the expert loan", nullptr, {}, /*copy=*/false);
    }

    /* ---- a full host store: the host ladder's stand-in (drop the least valuable) ------------ */
    if (T.starved()) {
        std::vector<BlockHash> keys;
        T.take_room(P.slow_budget, &keys);
        if (!keys.empty()) {
            const auto lk = d_.hold();
            (void)drop(keys, "host_full");
        }
    }
}

void XKv::expire_tick(uint64_t now_ns) {
    if (cfg_.ttl_s <= 0 || now_ns - expire_last_ns_ < 1000000000ull) return;
    expire_last_ns_ = now_ns;
    PrefixCache* pc = d_.prefix;
    if (!pc || !pc->enabled()) return;
    const uint64_t ttl = (uint64_t)cfg_.ttl_s * 1000000000ull;
    if (now_ns <= ttl) return;
    const auto lk = d_.hold();
    std::vector<BlockHash> keys;
    pc->expired_keys(now_ns - ttl, &keys);
    (void)drop(keys, "ttl");
    (void)pc->expire_snapshots(now_ns - ttl);
    if (saved_) (void)saved_->expire_snaps(now_ns - ttl);
}

/* The KV loan (KVManager's loan block): kept as it was (Stage 3). The cache moves first when the
 * loan grows, the slabs first when it shrinks, so no block is ever both a cache block and a slab
 * slot; a lent block's chunk is committed before it is lent (KVManager::set_loan) and never
 * decommitted while lent (decommit_free_chunks), so loan and chunk decommit cannot meet. While a
 * runtime cap stands nothing is lent. */
void XKv::loan_tick(bool idle) {
    if (!d_.lending || !*d_.lending || d_.ranks.empty()) return;
    const uint64_t now = rad_mono_ns();
    if (now - loan_last_ns_ < 100000000ull) return;    /* 100 ms */
    loan_last_ns_ = now;

    const auto lk = d_.hold();
    KVManager& lead = *d_.ranks[0].kv;
    if (lead.runtime_tokens() > 0) return;

    const int64_t cur   = lead.loan_tokens();
    const int64_t spare = lead.spare_tokens();
    const int64_t chunk = std::max<int64_t>(cfg_.max_tok, 1);
    int64_t offer = cur;
    if (spare < cur || spare >= cur + chunk) offer = spare;
    int64_t held = 0;
    for (const Rank& r : d_.ranks) held = std::max(held, r.mover->loan_held(Mover::kLendKV));

    if (lead.set_loan(std::max(offer, held)) < 0) {
        RAD_ERR("kv loan: the cache refused a loan of %lld tokens it said it could spare; lending "
                "stops", (long long)std::max(offer, held));
        *d_.lending = false;
        return;
    }
    for (size_t i = 1; i < d_.ranks.size(); ++i) (void)d_.ranks[i].kv->follow(lead);
    for (const Rank& r : d_.ranks) {
        if (rad_dev_set(r.device) < 0) continue;
        (void)r.mover->set_loan(Mover::kLendKV, offer);
        if (idle) {
            const int st = r.mover->idle_tick(r.heat);
            if (st < 0) RAD_WARN("rank %d: filling the lent slots while idle: %s", r.device,
                                 rad_strerror(st));
        }
    }
    (void)rad_dev_set(d_.ranks[0].device);
}

void XKv::slack_tick() {
    if (d_.ranks.empty() || !d_.vram_level) return;
    const uint64_t now = rad_mono_ns();
    if (now - slack_last_ns_ < 1000000000ull) return;
    slack_last_ns_ = now;
    if (d_.vram_level() < Level::Low) return;
    bool any = false;
    for (const Rank& rk : d_.ranks)
        if (rk.kv && rk.kv->chunk_stats().free > 0) any = true;
    if (!any) return;
    /* I6: nothing may still read a freed block. The engine is idle here; drain its streams. */
    for (const Rank& rk : d_.ranks) {
        if (d_.ranks.size() > 1) (void)rad_dev_set(rk.device);
        (void)rad_stream_sync(rk.compute());
        if (rk.tierx) rk.tierx->quiesce();
    }
    if (d_.ranks.size() > 1) (void)rad_dev_set(d_.ranks[0].device);
    const auto lk = d_.hold();
    (void)decommit_slack(INT64_MAX, (uint64_t)std::max<int64_t>(cfg_.slack_idle_ms, 0) * 1000000ull,
                         "free KV chunks idle under pressure (--mem-slack-idle-ms)");
}

/* ------------------------------------------------------------------ the report */

nlohmann::ordered_json XKv::report() const {
    using J = nlohmann::ordered_json;
    J j;
    {
        std::lock_guard<std::mutex> lk(cmu_);
        J reasons = J::object();
        for (const auto& kv : by_reason_)
            reasons[kv.first] = {{"entries", kv.second.entries}, {"bytes", kv.second.bytes},
                                 {"events", kv.second.events}};
        j["parks"] = parks_;
        j["park_entries"] = park_entries_;
        j["park_bytes"] = park_bytes_;
        j["park_copied_entries"] = park_copied_;
        j["drops"] = drops_;
        j["drop_entries"] = drop_entries_;
        j["drop_bytes"] = drop_bytes_;
        j["drops_by_reason"] = reasons;
        j["decommits"] = decommits_;
        j["decommit_bytes"] = decommit_bytes_;
        j["last_park"] = last_park_;
        j["last_drop"] = last_drop_;
    }
    if (d_.tiers) {
        const IdleTiers::Stats st = d_.tiers->stats();
        j["restores"] = st.promoted;
        j["restore_entries_host_hits"] = st.host_hits;
        j["restore_bytes"] = st.promoted * d_.tiers->entry_bytes();
        j["restore_calls"] = st.restores;
        j["restore_ms_total"] = (double)st.restore_ns / 1e6;
        j["host_copies"] = st.to_host;
        j["host_bytes"] = st.host_bytes;
        j["held_back"] = st.held_back;
    }
    j["shadow"] = cfg_.shadow_always ? "always" : "pressure";
    j["shadow_now"] = shadow_wanted();
    if (saved_) j["saved"] = saved_->report();
    return j;
}

}  /* namespace rad::mp */
