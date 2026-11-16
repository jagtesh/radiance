/* agent.h -- one engine's memory pressure agent (docs/MEMORY_PRESSURE.md §5.2).
 *
 *   loop thread     Engine::mem_tick() runs the job queue (exec.h) and calls tick(), which at most
 *                   every --mem-account-ms asks the engine for an accounting Snapshot and syncs the
 *                   extent table (table.h) with it. Park orders run here as jobs (I8).
 *   control thread  measures the tiers every --mem-probe-ms (probe.h), keeps this engine's record
 *                   on the board current (Stage 4, board.h), watches the board for foreign claims
 *                   blocked on this engine (yield, §8.6) and carries out an accepted exit order.
 *   claim thread    arbitrates claims posted from the loop thread (claim_async: a KV chunk the
 *                   card refused), so the loop never waits on another process.
 *   any thread      report() is GET /admin/mem (§10.1), metrics() the /metrics lines (§10.2),
 *                   order() the POST /admin/mem/{park,activate,exit,evict} endpoints (§5.4).
 *
 * Stage 4 (board and arbitration, KV-only reclaim). A demander runs the arbitration of §5.4 (claim_sync) for its
 * own claim: the startup claim before the pools are sized (claim_sync from Engine::plan) and a
 * claim for each KV chunk the card refuses (claim_async). Victims give back free KV chunks (rungs
 * 0a/0b) and idle KV (rungs 1a-1c, parked to the host store); what that cannot cover stops the
 * least recently used idle engine (rung 4, POST /admin/mem/exit). Weights, arenas and conditioning
 * pools are not parkable before Stages 5 and 6, so peers' extents of those classes never enter a
 * plan.
 *
 * Model states (§4.2) with KV-only reclaim: loading -> warm <-> active; active -> yielding -> warm
 * when a foreign claim is blocked on this engine; warm -> exiting on an exit order or SIGTERM.
 * Parking and restoring touch idle KV only, which is an extent property, never a model state.
 *
 * Accounting (§3.1). The engine's own VRAM is its allocation ledger (rad_dev_alloc_totals plus
 * rad_dev_vmem_committed), split into extents; the kernel's count of the same process is fdinfo
 * drm-resident-vram, shared included (VMem pools are reported as shared, Stage 0). sysfs used
 * beyond the live clients' resident memory ("draining") is the driver's own reservations plus VRAM
 * it has not yet taken back from exited processes: unaccounted, never reclaimable. */
#pragma once
#include "mempress/board.h"
#include "mempress/calib.h"
#include "mempress/exec.h"
#include "mempress/params.h"
#include "mempress/policy.h"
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

/* Another engine on the card, from the GpuLease ledger (Stage 4: the board). */
struct Peer {
    std::string model, kind;
    int         port = 0;
    int64_t     pid = 0;
    int64_t     peak_bytes = 0;     /* an image lease's envelope */
};

struct AgentConfig {
    std::string  model = "radiance";
    std::string  kind = "text";     /* text | image | audio | video | shape | embed */
    Roots        roots;             /* device sysfs, /proc, cgroup */
    std::string  spill_dir;
    std::string  shm_dir = "/dev/shm";
    PolicyParams params{};
    Calib        calib;
    std::string  calib_source;      /* the file, or why defaults() are used */
    int64_t      pid = 0;           /* 0: getpid() */
    int64_t      account_ms = 1000; /* --mem-account-ms */
    int64_t      probe_ms = 1000;   /* --mem-probe-ms */
    int64_t      report_timeout_ms = 750;   /* --mem-report-timeout-ms */
    size_t       job_queue = 64;    /* --mem-job-queue */
    size_t       report_conversations = 64;   /* --mem-report-conversations */

    /* ---- Stage 4: the board and arbitration. An empty board_dir means no board: the engine is
     * standalone (tests, a host backend, a card the manager does not watch) and every claim is
     * granted at once. */
    std::string  board_dir;                /* --mem-state-dir */
    int          port = 0;                 /* this engine's loopback port (orders, reports) */
    int64_t      board_poll_ms = 250;      /* --mem-board-poll-ms */
    int64_t      board_update_ms = 500;    /* --mem-board-update-ms */
    int          arbitration_rounds = 5;   /* --mem-arbitration-rounds */
    int64_t      park_deadline_ms = 4000;  /* --mem-park-deadline-ms */
    double       credit_wait_multiple = 4; /* --mem-credit-wait-multiple */
    int64_t      credit_wait_extra_ms = 2000;   /* --mem-credit-wait-extra-ms */
    int64_t      claim_timeout_ms = 120000;     /* --mem-claim-timeout (seconds there) */
    int64_t      yield_after_ms = 0;       /* --mem-yield-after-ms */
    size_t       order_history = 64;       /* --mem-order-history */
    int64_t      max_body = 64 << 10;      /* --mem-max-body-kib */
    int64_t      exit_wait_ms = 30000;     /* --mem-exit-wait-ms */
    int64_t      activate_hold_ms = 2000;  /* --mem-activate-hold-ms */
    int64_t      free_poll_ms = 50;        /* --mem-free-poll-ms */
    double       overhead_weight = 0.5;    /* --mem-overhead-weight */
    int64_t      commit_settle_ms = 0;     /* --mem-commit-settle-ms: a grant after parks waits this long */
    /* Executors this engine has (§5.2): "kv" when idle KV parks, "weights" for layer groups, and
     * from Stage 6 "arena" (the idle arena), "cond" (a generator's conditioning pool) and "lora"
     * (a generator's LoRA delta). A peer's extents of a class no executor of its covers never
     * enter a plan. */
    std::vector<std::string> executors;
};

/* A park order's work, on the victim's loop thread (§5.4: kv_idle and slack items; Stage 4 has no
 * other executor). */
struct ParkWork {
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
    std::function<std::vector<Peer>()> peers;     /* any thread; absent: no peers */
    /* GET http://127.0.0.1:<port>/admin/mem; false on no answer. Absent: loopback HTTP. */
    std::function<bool(int port, int64_t timeout_ms, std::string* body)> fetch;
    /* Loop thread: park this engine's own idle KV to host until `bytes` of VRAM are free for its
     * own use (x_kv::park). Returns the bytes given back. Absent: nothing to reclaim. */
    std::function<int64_t(int64_t bytes, const char* why)> reclaim;

    /* ---- Stage 4 */
    /* POST http://127.0.0.1:<port><path> with a JSON body; false on no answer. Absent: loopback
     * HTTP. Tests route it to another Agent's order(). */
    std::function<bool(int port, const std::string& path, const std::string& body, int64_t timeout_ms,
                       int* status, std::string* reply)> post;
    /* Loop thread: carry out a park order (idle KV to host, then free chunks decommitted after
     * every stream drained). Absent: nothing parks (an engine without the KV executor). */
    std::function<ParkDone(const ParkWork&)> park;
    /* Loop thread: drop idle KV for POST /admin/mem/evict; `idle_s` < 0 is all of it. Returns
     * entries dropped. */
    std::function<int64_t(double idle_s)> evict;
    /* Any thread: the server's admission now. Absent: nothing is admitted or waiting. */
    std::function<Load()> load;
    /* Any thread: hold (true) or resume (false) admission while yielding (§8.6). */
    std::function<void(bool)> hold;
    /* Any thread: refuse new requests if nothing is admitted or waiting, atomically; false when
     * the engine has work. Absent: always true. */
    std::function<bool()> try_exit;
    /* Any thread: begin the graceful stop (the engine's SIGTERM path) after an accepted exit. */
    std::function<void()> exit;
    /* radiance manager's event stream (docs/MANAGER.md §12, mempress/mevents.h): this engine's
     * extents as it publishes them, and its arbiter's plans. Absent: no manager. */
    std::function<void(const std::string& line)> manager_event;
    /* --mem-arbiter manager (phase 3c): a VRAM claim decided by radiance manager instead of the
     * board. Fills `res` and returns true when the manager answered; false: the link is dead, and
     * the claim is held to the engine's own budget (Agent::claim_sync), never granted on the
     * card's free memory. `manager_claim_done` tells it the granted memory is committed. */
    std::function<bool(const std::string& id, int64_t bytes, const std::string& why, int64_t timeout_ms,
                       ClaimResult* res)> manager_claim;
    std::function<void(const std::string& id)> manager_claim_done;
};

/* A claim's outcome (Agent::claim_sync). */
struct ClaimResult {
    bool        granted = false;
    std::string id;                 /* the board's claim id, for claim_done(); empty without one */
    int64_t     bytes = 0;
    int64_t     shortfall = 0;      /* when refused */
    int64_t     waited_ms = 0;
    int         rounds = 0;
    int         exits = 0;          /* rung 4 orders that went through */
    int64_t     freed = 0;          /* what victims reported freeing */
    std::string why;                /* refused: the reason; granted: a one-line summary */
};

/* GpuLease moved this engine's memory: what it did, and how many bytes it takes (> 0) or gives
 * back (< 0). The agent logs the plan the manager would have made instead. */
struct ShadowEvent {
    std::string what;               /* "image lease", "reconcile", ... */
    int64_t     demand = 0;
    std::string lease_did;          /* GpuLease's own action, for the comparison */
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
    /* A shadow plan over the table as it is now (call account_now first). Queued for the
     * control thread. */
    void shadow(ShadowEvent ev);

    /* A claim that needs only this engine's own memory (rungs 0b/1b, §5.3: it bypasses the
     * board's queue). Stage 3: the scheduler's trim and evict, which need KV blocks back, park
     * idle KV to host (rung 1b); free chunks (0b) give no block back and are left. Loop thread,
     * under the scheduler's lock. Returns bytes given back. */
    int64_t reclaim_local(int64_t bytes, const char* why);
    /* A KV chunk the card refused (KVManager's commit hook). Queued for the claim thread, which
     * arbitrates need + slack; claims posted while one runs are folded into the next. Cheap. */
    void claim_async(int64_t bytes, const char* why);

    /* ---- Stage 4: board, claims, orders */
    /* Join the board as `loading` (M8). False with *err when the board refuses (another schema);
     * true and standalone when the agent has no board directory. */
    bool join(std::string* err);
    bool on_board() const { return board_.opened() && joined_.load(); }
    /* Claims are decided somewhere: on the board, or by radiance manager (--mem-arbiter manager, the
     * board retired: docs/MANAGER.md §12). */
    bool arbitrated() const { return on_board() || (bool)hooks_.manager_claim; }
    /* The engine has loaded and serves: warm, runnable. */
    void set_ready();
    /* Leave the board (M7), dropping this engine's record and claims. */
    void leave();
    /* The arbitration of §5.4 for `bytes` of VRAM, on the calling thread (never the loop thread):
     * queue on the board, plan over the live reports when at the head, order victims, wait for
     * the measured free memory (I9). Granted: the claim stays `committing` until claim_done(). */
    ClaimResult claim_sync(int64_t bytes, const std::string& why, int64_t timeout_ms);
    void claim_done(const std::string& id);
    /* The learned startup overhead of this model (board `observed`), 0 when none. */
    int64_t observed_overhead();
    /* Fold this start's overhead (committed after loading minus the startup demand) into it. */
    void record_startup(int64_t demand, int64_t committed);
    /* A request line was parsed (M3): the engine counts as active for --mem-activate-hold-ms
     * even before the request is admitted, so no arbiter takes it for idle. */
    void activate();
    /* POST /admin/mem/<kind> (park | activate | exit | evict) from a direct loopback connection.
     * Returns the HTTP status and fills *body. */
    int order(const std::string& kind, const std::string& body, std::string* reply);
    /* loading | warm | active | yielding | parked_partial | restoring | exiting */
    std::string model_state();
    /* ---- Stage 5: layer parking (M1-M4) */
    enum class Weights : int { Resident = 0, Parking = 1, Parked = 2, Restoring = 3 };
    /* The engine's weights state, any thread: Parked and Restoring make it not runnable on the
     * board and name the model state. */
    void set_weights_state(Weights w);
    Weights weights_state() const { return (Weights)weights_state_.load(); }
    /* A request line parsed within --mem-activate-hold-ms (restore-ahead, §8.3). */
    bool activated_recently() const;
    /* The claim for parked layers' restore (M3), arbitrated on its own thread; at most one at a
     * time (false while one runs). restore_claim() hands its result over once it is done. */
    bool claim_restore(int64_t bytes, const std::string& why);
    bool restore_claim(ClaimResult* out);
    uint64_t engine_epoch() const { return engine_epoch_.load(); }
    bool exiting() const { return exiting_.load(); }
    Board& board() { return board_; }
    /* The token this engine has on the board: "<pid>-<starttime>". */
    std::string token() const { return token_; }

    /* ---- any thread */
    /* VRAM pressure at the last measurement (no claim): copy-on-idle and slack decommit read it
     * on the loop thread, so it is one atomic load. */
    Level vram_level() const { return (Level)vram_level_.load(std::memory_order_relaxed); }
    JobQueue& jobs() { return *jobs_; }
    Table&    table() { return table_; }
    /* GET /admin/mem. `fresh`: account on the loop thread first, waiting at most
     * --mem-report-timeout-ms; a report that could not be refreshed says "stale": true. */
    std::string report(bool fresh);
    /* The §10.2 lines that mean something in shadow mode, Prometheus text format. */
    std::string metrics();
    /* The dashboard's figures (core/server/dashboard.cpp /stats): this engine's VRAM by class, the
     * card around it, pressure and the shadow plans, from the last measurement; cheap enough to
     * poll every second. */
    std::string summary();

    /* ---- seams for tests: the control thread's work, synchronously */
    void    probe_now();
    int     drain_shadow();          /* computes queued shadow plans; returns how many */
    int64_t shadow_plans() const { return shadow_plans_.load(); }
    Json    last_shadow() const;
    Json    report_json();
    /* One pass of the control thread's board work: publish this engine's record when due and
     * decide on yielding. */
    void    board_tick();

    /* Extents to and from the report's "extents" array, which a peer's arbiter reads. */
    static Json   extent_json(const Extent& e);
    static Extent extent_from(const Json& j);

private:
    struct Facts {
        bool      valid = false;
        VramFacts vram;
        int64_t   self_resident = -1, self_shared = -1;   /* fdinfo of this process */
        int64_t   clients_resident = -1;                  /* every live client, shared included */
        HostFacts host;
        FsFacts   disk, shm;
        uint64_t  at_ns = 0;
    };
    struct Pending { ShadowEvent ev; std::vector<Extent> mine; int in_flight; uint64_t last_active; int64_t committed; };

    void   sync(const Snapshot& s);
    Facts  measure() const;
    Json   build_report(const Facts& f, bool full = true);   /* !full: no per-extent arrays */
    Facts  last_facts();
    void   control();
    void   run_shadow(const Pending& p);
    std::vector<EngineView> peer_views(int first_id, std::vector<std::string>* why);

    /* Stage 4 */
    struct View {               /* one engine as an arbitration round sees it */
        EngineView  v;
        std::string token;
        int         port = 0;
        int64_t     pid = 0;
        std::string identity;
        uint64_t    engine_epoch = 0;
        bool        reachable = true;
    };
    bool    busy();
    Load    load_now();
    std::vector<View> board_views(const BoardState& st, std::vector<std::string>* notes);
    View    self_view();
    void    publish(bool force);
    bool    wait_gone(int64_t pid, const std::string& identity, int64_t timeout_ms);
    int64_t wait_free(int64_t want, int64_t timeout_ms, int64_t* free_now);
    int64_t execute(const Plan& plan, const std::vector<View>& views, const std::string& claim_id, int* exits,
                    std::vector<std::string>* notes, std::map<std::string, std::pair<int64_t, int64_t>>* per = nullptr);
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
    Json        last_shadow_;

    std::atomic<int64_t> shadow_plans_{0};
    std::atomic<uint8_t> vram_level_{(uint8_t)Level::None};
    std::atomic<int64_t> reclaims_{0}, reclaim_bytes_{0};
    std::thread control_;
    std::mutex  cmu_;
    std::condition_variable ccv_;
    std::deque<Pending> pending_;
    bool        stop_ = false;

    /* Stage 4 state */
    Board       board_;
    std::string token_, identity_;
    std::atomic<bool>     joined_{false}, ready_{false}, exiting_{false}, yielding_{false};
    std::atomic<uint64_t> engine_epoch_{0};
    std::atomic<uint64_t> last_activate_mono_{0};
    std::atomic<int>      claim_seq_{0};
    /* Committed VRAM when the manager link was first seen dead (-1: the link answers): the budget
     * claims are held to until a manager answers again. */
    std::atomic<int64_t>  dead_link_budget_{-1};
    std::atomic<bool>     publish_due_{false};
    uint64_t    published_mono_ = 0;         /* control thread */
    std::string published_sig_;              /* control thread */
    std::string yield_claim_;                /* control thread: the claim being yielded to */
    std::vector<std::string> yield_failed_;  /* control thread: claims a yield could not serve */
    uint64_t    exit_at_mono_ = 0;           /* control thread: when to call hooks_.exit */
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
    std::atomic<int64_t> orders_in_{0}, orders_refused_{0}, orders_out_{0}, exits_ordered_{0}, yields_{0};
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
