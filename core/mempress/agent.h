/* agent.h -- one engine's memory agent (docs/MANAGER.md §14, docs/MEMORY_PRESSURE.md §5.2).
 *
 * The engine is an executor that reports. The agent accounts this engine's memory as extents,
 * tells radiance manager about them, asks it for memory and carries out its orders; it decides
 * nothing about any other engine, reads no other engine's state and holds no policy about who gets
 * memory.
 *
 *   loop thread     Engine::mem_tick() runs the job queue (exec.h) and calls tick(), which at most
 *                   every --mem-account-ms asks the engine for an accounting Snapshot and syncs the
 *                   extent table (table.h) with it. Park orders run here as jobs (I8).
 *   control thread  measures the tiers every --mem-probe-ms (probe.h), pushes this engine's
 *                   extents to the manager when they change (EVENT extents) and carries out an
 *                   accepted exit order.
 *   claim thread    sends the claims posted from the loop thread (claim_async: a KV chunk the card
 *                   refused) to the manager, so the loop never waits on another process.
 *   any thread      report() is GET /admin/mem (§10.1), metrics() the /metrics lines (§10.2),
 *                   order() the POST /admin/mem/{park,activate,exit,evict} endpoints (§5.4).
 *
 * Two modes, one executor:
 *   managed       started by radiance manager (a control socket). Claims go to it (CLAIM; GRANT or
 *                 REFUSE), its park and exit orders are carried out, its pressure level is the one
 *                 this engine acts on.
 *   hand-started  no control socket: a single engine. Its budget is the card as it found it; it
 *                 claims from nobody (every claim of its own is granted at once), parks for nobody
 *                 (park and exit orders are refused 409 no_manager) and reads no pressure.
 *
 * Model states (§4.2): loading -> warm <-> active; warm -> parked_partial <-> restoring when layers
 * are parked; warm -> exiting on an exit order or SIGTERM. Holding requests while an engine gives
 * memory up (yielding) is the manager's, ahead of the worker.
 *
 * Accounting (§3.1): Σ extents' vram_bytes is the engine's own ledger (the device allocation
 * ledger plus VMem commits). The kernel's count of the process (fdinfo drm-resident-vram, shared
 * included) is larger by the driver's share: contexts, code objects, anything allocated outside
 * the ledger. Card-level, sysfs used exceeds the sum of every live client by what the driver holds
 * itself and by memory it has not yet taken back from exited processes: unaccounted, never
 * reclaimable. */
#pragma once
#include "mempress/calib.h"
#include "mempress/exec.h"
#include "mempress/probe.h"
#include "mempress/table.h"
#include "mempress/types.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rad::mp {

/* One extent as the engine sees it at an accounting pass. `key` is stable across passes and
 * names the extent in the table; id and gen in `e` are the table's to assign. */
struct Item {
    std::string key;        /* "weights", "kv/working", "kv/conv/<id>", ... */
    std::string kind;       /* weights, kv, arena, staging, snapshots, cond, ... */
    Extent      e;
    int64_t     tokens = 0; /* KV: tokens of the conversation's segment */
    std::string conv;       /* KV: the conversation (segment head) id */
};

/* What Engine::mem_account() returns, on the loop thread. Σ items' vram_bytes is the engine's
 * VRAM: `device_bytes` (the allocation ledger plus VMem commits) by construction. */
struct Snapshot {
    std::vector<Item> items;
    std::string state = "warm";     /* loading | warm | active */
    int         in_flight = 0;
    uint64_t    last_active_mono = 0;   /* rad_mono_ns() of the last admission or completion; 0 never */
    bool        supported = true;   /* false: tensor parallel (§1 non-goals) */
    int64_t     device_bytes = 0;
    /* Of the extents, bytes mapped from VRAM blocks another process owns (rad_dev_vmem_imported). */
    int64_t     imported_bytes = 0;
    int64_t     va_reserved = 0;    /* address space reserved and not committed (VMem pools) */
    struct { int64_t total = 0, committed = 0, free = 0, block_bytes = 0; } kv_chunks;
    int         weight_groups = 0;
    /* Stage 3: the KV executor's counters and the host store (x_kv.h, hoststore.h), as the
     * report's "counters" and tiers.host.self.store read them. */
    nlohmann::ordered_json exec;
    int64_t     store_kv = 0, store_snapshot = 0, store_pinned = 0;
    /* Stage 5: the weights executor (x_weights.h), as the report's "weights" reads it. */
    nlohmann::ordered_json weights;
    /* Stage 6: the arena, conditioning pool and LoRA delta executors, as the report's "regions". */
    nlohmann::ordered_json regions;
};

struct AgentConfig {
    std::string  model = "radiance";
    std::string  kind = "text";     /* text | image | audio | video | shape | embed */
    Roots        roots;             /* device sysfs, /proc, cgroup */
    std::string  spill_dir;
    std::string  shm_dir = "/dev/shm";
    /* The floors this engine itself leaves, for its report: the VRAM it left unclaimed when it
     * sized itself (--vram-reserve-mib), the host RAM its pins never cross
     * (--mem-host-reserve-mib) and the spill room it keeps (--mem-disk-reserve-gib). The
     * arbitration's thresholds are radiance manager's ([manager] keys), never here. */
    int64_t      vram_reserve = 0, host_reserve = 0, disk_reserve = 0;
    Calib        calib;
    std::string  calib_source;      /* the file, or why defaults() are used */
    int64_t      pid = 0;           /* 0: getpid() */
    /* The process that owns the VRAM blocks this engine maps (radiance manager, the parent of a
     * managed worker); 0: none. Its fdinfo client is the same memory as its mappers' and is not
     * counted as another holder (docs/MANAGER.md §12, "Accounting"). */
    int64_t      owner_pid = 0;
    int64_t      account_ms = 1000; /* --mem-account-ms */
    int64_t      probe_ms = 1000;   /* --mem-probe-ms */
    int64_t      report_timeout_ms = 750;   /* --mem-report-timeout-ms: how long a report waits for the loop */
    size_t       job_queue = 64;    /* --mem-job-queue */
    size_t       report_conversations = 64;   /* --mem-report-conversations */
    int          port = 0;                 /* this engine's loopback port (orders, reports) */
    int64_t      publish_ms = 500;         /* --mem-publish-ms: unchanged extents are pushed at most this often */
    int64_t      claim_retry_ms = 250;     /* --mem-claim-retry-ms: before a refused claim is asked again */
    int64_t      claim_timeout_ms = 120000;     /* --mem-claim-timeout (seconds there) */
    size_t       order_history = 64;       /* --mem-order-history */
    int64_t      max_body = 64 << 10;      /* --mem-max-body-kib */
    int64_t      activate_hold_ms = 2000;  /* --mem-activate-hold-ms */
    /* How long an order that carries no deadline of its own (evict; a park without deadline_ms)
     * waits for the loop: the report's wait, --mem-report-timeout-ms. */
    int64_t      order_wait_ms = 750;
    /* Executors this engine has (§5.2): "kv" when idle KV parks, "weights" for layer groups, and
     * "arena" (the idle arena), "cond" (a generator's conditioning pool) and "lora" (a generator's
     * LoRA delta). The manager never plans an extent of a class no executor covers. */
    std::vector<std::string> executors;
};

/* A park order's work, on this engine's loop thread (§5.4). */
struct ParkWork {
    int64_t     deadline_ms = 0;      /* the order's deadline (the manager's mem-park-deadline-ms); 0: none */
    uint64_t    kv_cutoff_mono = 0;   /* park idle KV last used at or before this (rad_mono_ns) */
    int64_t     kv_bytes = 0;         /* ... until this much pool is given back */
    int64_t     slack_bytes = 0;      /* free committed KV chunks to decommit; INT64_MAX: all */
    int64_t     state_bytes = 0;      /* unheld linear-state slots to release (rung 0a), idle engine only */
    /* Stage 5 (rung 3a): layer groups to park, a contiguous tail of the resident groups, by layer
     * (-1 the model group); idle engine only. */
    std::vector<int32_t> weight_layers;
    int64_t     weight_bytes = 0;
    bool        weight_verify = false;   /* debug: sum each group at park, check at restore */
    int64_t     weight_probe_ms = 0;     /* debug: the next restore logs differing groups over time */
    /* Stage 6, idle engine only (§7): the activation arena's transient region and any other
     * contentless arena pages (rung 0a, "arena"), a generator's request-scoped conditioning pool
     * (rung 2, "cond": dropped, never copied), and the LoRA delta planes (rung 3a/3b,
     * "lora_delta": decommitted; the next request that names the stack reads the delta cache or
     * rebuilds it). */
    int64_t     arena_bytes = 0;
    int64_t     cond_bytes = 0;
    int64_t     delta_bytes = 0;
    std::string why;
};
struct ParkDone {
    int64_t vram_freed = 0;           /* committed VRAM before minus after */
    int64_t kv_entries = 0, kv_bytes = 0, kv_dropped = 0, kv_deferred = 0;
    int64_t decommitted = 0;
    int64_t state_released = 0;       /* state-slot backing given back */
    int64_t seqs = 0;                 /* the sequence limit after the order (0: unchanged) */
    int64_t weights_freed = 0;        /* layer groups decommitted */
    int     weights_groups = 0;
    std::string weights_refused;      /* why some named group did not park ("activated", ...) */
    /* Stage 6 */
    int64_t arena_freed = 0, cond_freed = 0, delta_freed = 0;
    std::string regions_refused;      /* why the arena, cond or delta items did not park */
};
/* The server's admission, as the agent reads it: admitted requests (running or queued in the
 * scheduler) and requests waiting for an admission place. */
struct Load {
    int64_t admitted = 0, waiting = 0;
};

struct ClaimResult;

struct AgentHooks {
    std::function<Snapshot()>          account;   /* loop thread; required */
    /* Loop thread: park this engine's own idle KV to host until `bytes` of VRAM are free for its
     * own use (x_kv::park). Returns the bytes given back. Absent: nothing to reclaim. */
    std::function<int64_t(int64_t bytes, const char* why)> reclaim;
    /* Loop thread: carry out a park order (idle KV to host, then free chunks decommitted after
     * every stream drained). Absent: nothing parks (an engine without the KV executor). */
    std::function<ParkDone(const ParkWork&)> park;
    /* Loop thread: drop idle KV for POST /admin/mem/evict; `idle_s` < 0 is all of it. Returns
     * entries dropped. */
    std::function<int64_t(double idle_s)> evict;
    /* Any thread: the server's admission now. Absent: nothing is admitted or waiting. */
    std::function<Load()> load;
    /* Any thread: refuse new requests if nothing is admitted or waiting, atomically; false when
     * the engine has work. Absent: always true. */
    std::function<bool()> try_exit;
    /* Any thread: begin the graceful stop (the engine's SIGTERM path) after an accepted exit. */
    std::function<void()> exit;
    /* radiance manager's control socket (docs/MANAGER.md §12, mempress/mevents.h): this engine's
     * extents as it publishes them. Present: the engine is managed. Absent: started by hand. */
    std::function<void(const std::string& line)> manager_event;
    /* A VRAM claim, decided by radiance manager. Fills `res` and returns true when the manager
     * answered; false when the link is dead (the claim is then held to what is already this
     * engine's own). `manager_claim_done` tells it the granted memory is committed. Absent: the
     * engine claims from nobody (started by hand, or not on the card the manager arbitrates). */
    std::function<bool(const std::string& id, int64_t bytes, const std::string& why, int64_t timeout_ms, bool request_bound,
                       ClaimResult* res)> manager_claim;
    std::function<void(const std::string& id)> manager_claim_done;
};

/* A claim's outcome (Agent::claim_sync). */
struct ClaimResult {
    bool        granted = false;
    std::string id;                 /* the claim's id, for claim_done(); empty without one */
    int64_t     bytes = 0;
    int64_t     shortfall = 0;      /* when refused */
    int64_t     waited_ms = 0;
    int         rounds = 0;
    int         exits = 0;          /* engines the manager stopped for it */
    int64_t     freed = 0;          /* what the others gave back, as the manager reports it */
    std::string why;                /* refused: the reason; granted: a one-line summary */
};

class Agent {
public:
    using Json = nlohmann::ordered_json;

    /* `jobs` is the engine's loop queue (the engine runs it from mem_tick); null makes one of
     * --mem-job-queue for a test to run. */
    Agent(AgentConfig cfg, AgentHooks hooks, JobQueue* jobs = nullptr);
    ~Agent();
    Agent(const Agent&) = delete;
    Agent& operator=(const Agent&) = delete;

    void start();                   /* the control thread */
    void stop();                    /* joins it */

    /* ---- loop thread */
    /* Account if one is due (--mem-account-ms). The engine runs the job queue itself. */
    void tick();
    /* Account now, whatever the interval. */
    void account_now();

    /* A claim that needs only this engine's own memory (rungs 0b/1b): the scheduler's trim and
     * evict, which need KV blocks back, park idle KV to host (rung 1b); free chunks (0b) give no
     * block back and are left. Loop thread, under the scheduler's lock. Returns bytes given back. */
    int64_t reclaim_local(int64_t bytes, const char* why);
    /* A KV chunk the card refused (KVManager's commit hook). Queued for the claim thread, which
     * claims it; claims posted while one runs are folded into the next. Cheap. */
    void claim_async(int64_t bytes, const char* why);

    /* ---- claims and orders */
    /* Started by radiance manager (a control socket): it takes the manager's orders. */
    bool managed() const { return (bool)hooks_.manager_event; }
    /* Its claims are decided by radiance manager. Otherwise it claims from nobody. */
    bool arbitrated() const { return (bool)hooks_.manager_claim; }
    /* The engine has loaded and serves: warm, runnable. */
    void set_ready();
    /* A claim for `bytes` of VRAM, on the calling thread (never the loop thread). Managed: sent to
     * radiance manager, which grants or refuses; granted, it counts as committing there until
     * claim_done(). Request-bound claims expire when the manager has no remaining HTTP demand.
     * Started by hand: granted at once (a single engine). */
    ClaimResult claim_sync(int64_t bytes, const std::string& why, int64_t timeout_ms, bool request_bound = false);
    void claim_done(const std::string& id);
    /* A request line was parsed (M3): the engine counts as active for --mem-activate-hold-ms
     * even before the request is admitted, so the manager does not take it for idle. */
    void activate();
    /* POST /admin/mem/<kind> (park | activate | exit | evict) from a direct loopback connection.
     * Returns the HTTP status and fills *body. Park and exit are the manager's: an engine started
     * by hand refuses them (409 no_manager). */
    int order(const std::string& kind, const std::string& body, std::string* reply);
    /* loading | warm | active | parking | parked_partial | restoring | exiting */
    std::string model_state();
    /* ---- layer parking (M1-M4) */
    enum class Weights : int { Resident = 0, Parking = 1, Parked = 2, Restoring = 3 };
    /* The engine's weights state, any thread: Parked and Restoring make it not runnable and name
     * the model state. */
    void set_weights_state(Weights w);
    Weights weights_state() const { return (Weights)weights_state_.load(); }
    /* A request line parsed within --mem-activate-hold-ms (restore-ahead, §8.3). */
    bool activated_recently() const;
    /* The claim for parked layers' restore (M3), on its own thread; at most one at a time (false
     * while one runs). restore_claim() hands its result over once it is done. */
    bool claim_restore(int64_t bytes, const std::string& why);
    bool restore_claim(ClaimResult* out);
    uint64_t engine_epoch() const { return engine_epoch_.load(); }
    bool exiting() const { return exiting_.load(); }
    /* "<pid>-<starttime>": names this process in its report. */
    std::string token() const { return token_; }

    /* ---- any thread */
    /* VRAM pressure as radiance manager last said it (PRESSURE, core/manager_protocol.h): copy-on-
     * idle and slack decommit read it on the loop thread, so it is one atomic load. The engine
     * computes none of its own: started by hand it stays None. */
    Level vram_level() const { return (Level)vram_level_.load(std::memory_order_relaxed); }
    void  set_vram_level(Level l);
    JobQueue& jobs() { return *jobs_; }
    Table&    table() { return table_; }
    /* GET /admin/mem. `fresh`: account on the loop thread first, waiting at most
     * --mem-report-timeout-ms; a report that could not be refreshed says "stale": true. */
    std::string report(bool fresh);
    /* The §10.2 lines, Prometheus text format. */
    std::string metrics();
    /* The dashboard's figures (core/server/dashboard.cpp /stats): this engine's VRAM by class, the
     * card around it and pressure, from the last measurement; cheap enough to
     * poll every second. */
    std::string summary();

    /* ---- seams for tests: the control thread's work, synchronously */
    void    probe_now();
    Json    report_json();
    /* One pass of the control thread's reporting: push this engine's extents when due. */
    void    publish_tick();

    /* Extents to and from the report's "extents" array, which the manager's arbiter reads. */
    static Json   extent_json(const Extent& e);
    static Extent extent_from(const Json& j);

private:
    struct Facts {
        bool      valid = false;
        VramFacts vram;
        int64_t   self_resident = -1, self_shared = -1;   /* fdinfo of this process */
        int64_t   clients_resident = -1;                  /* every live client, shared included */
        /* The owner's client (AgentConfig::owner_pid), and the others' but for this process and
         * the owner: -1 without an owner. */
        int64_t   owner_resident = -1, others_plain = -1, others_shared = -1;
        HostFacts host;
        FsFacts   disk, shm;
        uint64_t  at_ns = 0;
    };

    void   sync(const Snapshot& s);
    Facts  measure() const;
    Json   build_report(const Facts& f, bool full = true);   /* !full: no per-extent arrays */
    Facts  last_facts();
    void   control();

    bool    busy();
    Load    load_now();
    void    publish(bool force);
    int     handle_park(const Json& j, std::string* reply);
    int     handle_exit(const Json& j, std::string* reply);
    void    claimer();
    void    remember(const std::string& order_id, int status, const std::string& reply);

    AgentConfig cfg_;
    AgentHooks  hooks_;
    size_t      mev_hash_ = 0;             /* the last extents event sent to the manager */
    uint64_t    mev_sent_mono_ = 0;
    Table       table_;
    std::unique_ptr<JobQueue> own_jobs_;
    JobQueue*   jobs_;
    int64_t     clock_offset_ = 0;  /* BOOTTIME - MONOTONIC */

    /* Loop-thread state, published under mu_. */
    mutable std::mutex mu_;
    std::map<std::string, uint64_t> ids_;    /* key -> table id */
    std::map<uint64_t, Item> meta_;          /* table id -> the item as last reported */
    Snapshot    snap_;                       /* items moved out */
    uint64_t    account_mono_ = 0;           /* when the last pass ran */
    int64_t     account_us_ = 0;
    int64_t     accounts_ = 0;
    Facts       facts_;

    std::atomic<uint8_t> vram_level_{(uint8_t)Level::None};
    std::atomic<int64_t> reclaims_{0}, reclaim_bytes_{0};
    std::thread control_;
    std::mutex  cmu_;
    std::condition_variable ccv_;
    bool        stop_ = false;

    std::string token_;
    std::atomic<bool>     ready_{false}, exiting_{false};
    std::atomic<uint64_t> engine_epoch_{0};
    std::atomic<uint64_t> last_activate_mono_{0};
    std::atomic<int>      claim_seq_{0};
    std::atomic<bool>     publish_due_{false};
    uint64_t    published_mono_ = 0;         /* control thread */
    std::string published_sig_;              /* control thread */
    uint64_t    exit_at_mono_ = 0;           /* control thread: when to call hooks_.exit */
    /* What this engine held committed when its manager link was first seen dead: the budget its
     * claims are held to until a manager answers again (-1: the link has answered). */
    std::atomic<int64_t>  dead_link_budget_{-1};
    std::mutex  omu_;                        /* order history */
    std::deque<std::pair<std::string, std::pair<int, std::string>>> orders_;
    /* claim thread */
    std::thread claimer_;
    std::mutex  qmu_;
    std::condition_variable qcv_;
    int64_t     async_bytes_ = 0;
    std::string async_why_;
    bool        claiming_ = false;
    bool        qstop_ = false;
    std::atomic<int64_t> claims_{0}, claims_granted_{0}, claims_refused_{0}, claim_wait_ms_max_{0}, claim_wait_ms_sum_{0};
    std::atomic<int64_t> orders_in_{0}, orders_refused_{0};
    /* What this engine refused or was refused, by reason (rad_mem_refused_total): an order's
     * reason (stale_epoch, active, no_manager, ...), and "claim" for a claim the manager refused. */
    void note_refused(const std::string& reason);
    std::mutex  fmu_;
    std::map<std::string, int64_t> refused_by_;
    std::atomic<int64_t> async_posted_{0};
    /* Stage 5 */
    std::atomic<int>  weights_state_{0};
    std::thread       restore_claimer_;
    std::mutex        rmu_;
    bool              restore_running_ = false, restore_ready_ = false;
    ClaimResult       restore_res_;
    std::atomic<bool> abort_claims_{false};
    Json        last_claim_;                 /* under mu_ */
    std::deque<int64_t> claim_waits_;        /* under mu_: the last claims' waits, for the p99 */
};

}  /* namespace rad::mp */
