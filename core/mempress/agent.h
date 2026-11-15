/* agent.h -- one engine's memory pressure agent (docs/MEMORY_PRESSURE.md §5.2, Stage 2).
 *
 * Stage 2 is shadow mode: the agent accounts and observes, and changes nothing.
 *
 *   loop thread     Engine::mem_tick() runs the job queue (exec.h) and calls tick(), which at most
 *                   every --mem-account-ms asks the engine for an accounting Snapshot and syncs the
 *                   extent table (table.h) with it. Registration only: nothing is parked,
 *                   restored or decommitted.
 *   control thread  measures the tiers every --mem-probe-ms (probe.h) and computes shadow plans:
 *                   whenever GpuLease moves this engine's memory, the plan policy::plan_vram would
 *                   make over the live reports, logged at Info as "mem: shadow ...". It never
 *                   touches a GPU object.
 *   any thread      report() is GET /admin/mem (§10.1), metrics() the /metrics lines (§10.2).
 *
 * Accounting (§3.1). The engine's own VRAM is its allocation ledger (rad_dev_alloc_totals plus
 * rad_dev_vmem_committed), split into extents; the kernel's count of the same process is fdinfo
 * drm-resident-vram, shared included (VMem pools are reported as shared, Stage 0). sysfs used
 * beyond the live clients' resident memory ("draining") is the driver's own reservations plus VRAM
 * it has not yet taken back from exited processes: unaccounted, never reclaimable. */
#pragma once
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
};

struct AgentHooks {
    std::function<Snapshot()>          account;   /* loop thread; required */
    std::function<std::vector<Peer>()> peers;     /* any thread; absent: no peers */
    /* GET http://127.0.0.1:<port>/admin/mem; false on no answer. Absent: loopback HTTP. */
    std::function<bool(int port, int64_t timeout_ms, std::string* body)> fetch;
    /* Loop thread: park this engine's own idle KV to host until `bytes` of VRAM are free for its
     * own use (x_kv::park). Returns the bytes given back. Absent: nothing to reclaim. */
    std::function<int64_t(int64_t bytes, const char* why)> reclaim;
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

    AgentConfig cfg_;
    AgentHooks  hooks_;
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
};

}  /* namespace rad::mp */
