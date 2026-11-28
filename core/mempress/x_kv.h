/* x_kv.h -- the KV executor (docs/MEMORY_PRESSURE.md §6.3, §6.4, §6.6; Stage 3).
 *
 * Idle conversations' KV leaves VRAM only through park() and stops existing only through drop():
 *
 *   park(cutoff, bytes)  the least recently used resident cache entries used at or before
 *                        `cutoff`, until `bytes` of pool are given back: each gets a host copy in
 *                        the elastic host store (a targeted write-back, landed before anything is
 *                        released) and then gives up its blocks. The entry stays in the index,
 *                        off the device; its next hit restores it (the prefix-hit ToDevice path at
 *                        admission). Nothing is lost unless the store has no room even after the
 *                        host ladder's stand-in (below): such an entry is dropped, logged.
 *   drop(keys, reason)   the entries go, wherever they are, logged at Warn (Info for ttl) and
 *                        counted by reason: ttl, admin, host_full, no_host_tier, restore_failed.
 *
 * The eviction paths that existed before route through them (§6.6):
 *
 *   scheduler trim / evict           Agent::reclaim_local(bytes) -> park (rungs 1b)
 *   expire_tick (--prefix-cache-ttl) drop(ttl)
 *   drop_clean in tier_tick (loan)   park of entries whose copy already landed
 *   tier DropHost (store full)       drop(host_full), until Stage 7's spill
 *
 * Copy on idle (IdleTiers' write-back queue) runs ahead only when it is worth it: with
 * --mem-kv-shadow always, or while VRAM pressure is LOW or higher (§6.3). Otherwise a park copies
 * what it takes, synchronously, under the caller's lock.
 *
 * Host ladder until Stage 7 (recorded in the design's implementation notes): a copy the store
 * cannot place takes room from the least valuable host-only entry worth less than it (older, or as
 * old and deeper), dropped with reason host_full; a copy worth less than everything on the host is
 * not taken, and a park then drops its entry (host_full). The store itself first gives back its
 * idle segments (rung H1).
 *
 * The engine's three tier ticks live here: tier_tick (collect a landed copy, start the next, make
 * room in a full store), expire_tick (the TTL) and loan_tick (the expert loan; kept as before, and
 * the loan's blocks are never in a decommitted chunk: KVManager::set_loan commits them, and
 * decommit_free_chunks never touches a lent chunk). slack_tick decommits free KV chunks that stayed
 * free for --mem-slack-idle-ms while VRAM pressure is LOW or higher (§8.4).
 *
 * Threads: the engine's loop thread only. park(), drop() and flush_copies() expect the caller to
 * hold the scheduler's lock; the ticks take it themselves around the bookkeeping. */
#pragma once
#include "mem/kvtier.h"
#include "mempress/kvsave.h"
#include "mempress/types.h"
#include "rad_core.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace rad {
class KVManager;
class PrefixCache;
class IdleTiers;
class TierExec;
class Mover;
class HeatEngine;
}

namespace rad::mp {

/* The tiers' work in flight: one copy batch per rank's transfer stream at a time. Each rank's
 * result is kept until all ranks have one, so a landed rank is not polled again and a failure is
 * not lost. */
struct TierPump {
    std::vector<TierJob> copy;
    std::vector<int>     copy_st;    /* per rank: 0 in flight, 1 landed, negative failed */
    int64_t              max_copy = 0;
    int                  slow_budget = 0;   /* host drops one plan may make */
};

class XKv {
public:
    struct Rank {
        KVManager*  kv = nullptr;
        TierExec*   tierx = nullptr;
        Mover*      mover = nullptr;
        HeatEngine* heat = nullptr;
        /* The rank's compute stream, read when used: the engine's is created after the executor. */
        std::function<RadStream()> compute;
        int         device = 0;
    };
    struct Config {
        int64_t ttl_s = 0;               /* --prefix-cache-ttl; 0 keeps entries until memory is wanted */
        int64_t max_tok = 1;             /* --max-num-batched-tokens: the loan grows in these steps */
        int64_t slack_idle_ms = 30000;   /* --mem-slack-idle-ms */
        bool    shadow_always = false;   /* --mem-kv-shadow always */
        int64_t reclaim_deadline_ms = 0; /* --mem-reclaim-deadline-ms; 0 is none */
        bool park_grow_host = true;     /* --mem-kv-park-grow-host */
    };
    struct Deps {
        std::vector<Rank> ranks;
        PrefixCache* prefix = nullptr;   /* rank 0's */
        IdleTiers*   tiers = nullptr;    /* rank 0's */
        std::unique_ptr<TierPump> pump;  /* null: the host tier is off */
        bool*        lending = nullptr;  /* Engine::lending_ */
        std::function<std::unique_lock<std::mutex>()> hold;   /* the scheduler's lock */
        /* VRAM pressure as the agent measured it; null (no agent) counts as LOW, so copies run
         * ahead as they did before the manager. */
        std::function<Level()> vram_level;
        /* The snapshot store (every rank's shard in one slot), for the save at exit; null for a
         * model without linear state. */
        SlotPool* snapshots = nullptr;
    };

    void configure(Config c, Deps d);
    bool host_on() const;

    /* ---- the two entry points (§6.6). Caller holds the scheduler's lock. */
    struct ParkResult {
        int64_t entries = 0;        /* left VRAM, kept on the host */
        int64_t bytes = 0;          /* pool bytes they gave back */
        int64_t copied = 0;         /* of them, entries copied by this park (the rest were clean) */
        int64_t dropped = 0;        /* entries dropped because the host had no room */
        int64_t dropped_bytes = 0;
        int64_t deferred = 0;       /* candidates left resident when the deadline passed */
    };
    /* `spare`: entries a park must not take (a restore's own chain). `filter`, when given, takes
     * an entry's block list and says whether parking it helps (a resize below a cap). `copy`
     * false parks only entries whose host copy has landed (the expert loan's drop_clean).
     * `deadline_ms` bounds the whole park (what is left stays resident, `deferred`): an order's
     * own deadline (the manager's), 0 for none; -1 is this engine's own bound for a park it does
     * for itself, --mem-reclaim-deadline-ms. Urgent local reserves can evict the remaining idle
     * candidates at expiry to let active requests advance. */
    ParkResult park(uint64_t cutoff_ns, int64_t bytes, const char* why,
                    const std::unordered_set<BlockHash, BlockHashHash>* spare = nullptr,
                    const std::function<bool(const std::vector<int32_t>&)>& filter = {},
                    bool copy = true, int64_t deadline_ms = -1, bool evict_at_deadline = false);
    int64_t drop(const std::vector<BlockHash>& keys, const char* reason);
    /* The tiers dropped an entry on their own (a failed restore that had started): counted. */
    void    note_dropped(const char* reason, int64_t entries);

    /* Free committed KV chunks back to the card (rung 0). Every stream that could read a freed
     * block must have drained (the caller syncs; I6). Returns bytes. */
    int64_t decommit_slack(int64_t bytes, uint64_t min_idle_ns, const char* why);

    /* ---- the ticks */
    void tier_tick();
    void expire_tick(uint64_t now_ns);
    void loan_tick(bool idle);
    /* Idle branch only: decommit chunks free for --mem-slack-idle-ms at LOW pressure or higher,
     * after syncing every stream. */
    void slack_tick();
    /* Issue and land every waiting host copy now. Caller holds the scheduler's lock. True when
     * any landed. */
    bool flush_copies();

    /* For /admin/mem: counters and the host store's figures. Any thread. */
    nlohmann::ordered_json report() const;

    /* ---- saved KV across exit (kvsave.h; x_kvsave.cpp) */
    /* At exit, with the step loop stopped: every idle entry and snapshot to a save file, most
     * recently used first, within the options' time budget and the room found. The cache is
     * emptied as it goes (an entry's host slot is reused by the next). Logs one line. */
    SaveResult save(const SaveOptions& o, const SaveIdentity& id);
    /* At start, before the server: removes stale files and adopts this model's saves (entries
     * off the device, snapshots indexed). Logs one line. Returns entries adopted. */
    int64_t adopt(const SaveOptions& o, const SaveIdentity& id);
    /* Restore path, scheduler lock held: loads the saved entries among `want` (a restore's chain,
     * in order) into host slots, stopping at the first that cannot be (no slot; a checksum
     * mismatch drops it, reason corrupt). Returns entries loaded. */
    int64_t load_saved(const std::vector<BlockHash>& want);
    /* Before a restore is planned: the deepest saved snapshot on this prompt's reachable chain,
     * if deeper than any in the store, into the snapshot store. True when one was loaded. */
    bool    load_saved_snapshot(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm);
    SavedKv* saved() { return saved_.get(); }

private:
    bool shadow_wanted() const;
    /* Land the pump's batch in flight (wait and report). Caller holds the lock. */
    void land_pump();
    /* Copy these jobs out on every rank and land them; reports each job. */
    int  copy_now(std::vector<TierJob>& jobs);

    Config cfg_;
    Deps   d_;
    uint64_t expire_last_ns_ = 0, loan_last_ns_ = 0, slack_last_ns_ = 0;

    struct Reason { int64_t entries = 0, bytes = 0, events = 0; };
    mutable std::mutex cmu_;
    int64_t parks_ = 0, park_entries_ = 0, park_bytes_ = 0, park_copied_ = 0;
    int64_t drops_ = 0, drop_entries_ = 0, drop_bytes_ = 0;
    int64_t decommits_ = 0, decommit_bytes_ = 0;
    std::map<std::string, Reason> by_reason_;
    std::string last_park_, last_drop_;
    std::unique_ptr<SavedKv> saved_;
    uint64_t saved_sessions_ = 0;   /* synthetic snapshot sessions for loaded saves */
};

}  /* namespace rad::mp */
