/* policy.h -- the manager's decisions, as pure functions (docs/MEMORY_PRESSURE.md §3.2-3.4, §8.2).
 *
 * No I/O, no clock, no globals: every input is an argument (`now` included), and every tunable comes
 * in a PolicyParams (params.h, from the --mem-* options), so every process that computes a plan
 * from the same reports gets the same plan (§5.1), and the tests can state plans exactly. The arbiter (Stage 4) feeds these from probe.h and the engines' /admin/mem reports. */
#pragma once
#include "mempress/calib.h"
#include "mempress/params.h"
#include "mempress/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad::mp {

/* ------------------------------------------------------------------ pressure (§3.2) */

enum class Level : uint8_t { None, Low, High, Critical };
const char* name(Level l);

struct TierInput {
    int64_t capacity = 0;          /* sysfs total, MemTotal, statvfs total */
    int64_t free = 0;              /* F_t, measured */
    int64_t reserve = 0;           /* R_t, the only static number (§9) */
    int64_t claims = 0;            /* Q_t, Σ uncommitted claims of others */
    int64_t watermark_floor = 0;   /* the tier's floor from PolicyParams */
};

struct Pressure {
    int64_t headroom = 0;          /* H = F - R - Q */
    int64_t watermark = 0;         /* W = max(floor, watermark_fraction x capacity) */
    int64_t need = 0;              /* N - H: > 0 means the ladder must free that much */
    int64_t parkable = 0;          /* X, as given */
    Level   level = Level::None;
};

/* `demand` is N, the bytes a claim asks for (0 without a claim); `parkable` is X for the demander.
 *   need > X               CRITICAL
 *   0 < need <= X          HIGH
 *   need <= 0, H >= W, no claim   NONE
 *   otherwise              LOW     (0 <= H < W, or a claim that already fits) */
Pressure pressure(const TierInput& t, int64_t demand, int64_t parkable, bool claim_exists, const PolicyParams& p);

/* Claims ask for need + slack (§8.4): slack = min(slack_fraction x W, slack_cap). */
int64_t claim_slack(int64_t watermark, const PolicyParams& p);

/* ------------------------------------------------------------------ scoring (§8.2) */

struct ScoreInput {
    int64_t  bytes = 0;
    bool     clean = false;
    Source   source = Source::None;
    uint64_t model_last_active_ns = 0;   /* the extent's model's recency */
    uint64_t last_restore_ns = 0;        /* 0: never restored */
    bool     claim_queued = false;       /* the extent's model has a claim queued */
};

/* V(e) = idle_s(model) / (restore_s + park_s + score_epsilon_s); higher is taken first on its rung.
 * 0 when the model has a claim queued, or within T_hold = max(hold_min_s, hold_multiple x
 * restore_s) of the extent's last restore (anti-thrash). §8.2's values (0.05 s, 2 s, 4x) are the
 * options' defaults. */
double score(const ScoreInput& in, const Calib& c, const PolicyParams& p, uint64_t now_ns);
double t_hold_s(const Calib& c, const PolicyParams& p, Source s, int64_t bytes);

/* ------------------------------------------------------------------ the VRAM ladder (§3.3) */

enum class Rung : uint8_t { R0a, R0b, R1a, R1b, R1c, R2, R3a, R3b, R4 };
const char* name(Rung r);

/* One engine as the arbiter sees it. `extents` are the ones it reports parkable (types.h
 * parkable()); others are ignored. */
struct EngineView {
    int         id = 0;
    std::string model;
    int         in_flight = 0;            /* > 0: active (I1) */
    bool        claim_queued = false;
    uint64_t    last_active_ns = 0;
    int64_t     committed = 0;            /* VRAM an exit would return (rung 4) */
    std::vector<Extent> extents;
};

struct PlanItem {
    int      engine = 0;
    uint64_t extent = 0;
    Class    cls = Class::Slack;
    Rung     rung = Rung::R0a;
    int64_t  bytes = 0;                   /* VRAM this item frees (may be part of a divisible extent) */
    bool     partial = false;
};

struct Plan {
    std::vector<PlanItem> items;          /* in execution (ladder) order */
    std::vector<int> stop;                /* rung 4: engines to send `exit`, in order */
    int64_t need = 0;
    int64_t freed = 0;                    /* Σ items + stopped engines' remaining committed */
    int64_t shortfall = 0;                /* need - freed when short, else 0 */
    bool    ok() const { return shortfall == 0; }
};

/* The ladder for `need` bytes of VRAM for engine `demander` (pass need + slack; §8.4). Each rung is
 * exhausted before the next starts (I5). Within a rung:
 *   0a, 0b, 2   largest first, with the best-fit tail: when some candidate is at least as large as
 *               what is still needed, the smallest such candidate is taken and the rung ends
 *   1a, 1b, 1c  global LRU (last_use_ns ascending, across engines); inside a conversation
 *               (owner_sub) deeper extents first; a divisible extent (unit > 0) parks only the
 *               units still needed
 *   3a, 3b      victims by score (§8.2); inside a model a LoRA delta first, then layer groups
 *               deepest first as a contiguous tail, then the model group
 *   4           least recently used non-active engine: an exit order
 * An active engine (in_flight > 0) gives only rung 0b slack and rung 1c idle KV (I1). */
Plan plan_vram(int64_t need, int demander, const std::vector<EngineView>& engines, const Calib& c,
               const PolicyParams& p, uint64_t now_ns, bool allow_stop = true);

/* X_t(d) of §3.2: the VRAM rungs 0a-3b could free for demander d. */
int64_t parkable_vram(int demander, const std::vector<EngineView>& engines);

/* ------------------------------------------------------------------ the host ladder (§3.4) */

enum class HostKind : uint8_t {
    CleanCopy,        /* H0: a HostStore copy of a clean extent (becomes SpilledDisk, no I/O) */
    EmptySegment,     /* H1: an empty HostStore segment, an idle O_DIRECT or stager window */
    ResidentKvCopy,   /* H2: a host copy of KV that is also still Resident in VRAM */
    ParkedKv,         /* H3: parked KV, spilled to disk (or H5: dropped) */
    Snapshot          /* H4: a linear-state snapshot, spilled (or H5: dropped) */
};
enum class HostAction : uint8_t { Free, Spill, Drop, Stop };
const char* name(HostAction a);

struct HostCand {
    int      engine = 0;
    uint64_t extent = 0;
    HostKind kind = HostKind::CleanCopy;
    int64_t  bytes = 0;
    uint64_t last_use_ns = 0;
    uint32_t depth = 0;              /* ParkedKv: deeper spills first */
    uint32_t retention = 0;          /* Snapshot: geometric-backoff retention rank, lower goes first */
};

struct HostEngine {
    int      id = 0;
    int      in_flight = 0;
    uint64_t last_active_ns = 0;
    int64_t  host_bytes = 0;         /* what a full park and exit would return */
};

struct DiskInput {
    int64_t free = 0;                /* statvfs of mem-spill-dir */
    int64_t reserve = 0;             /* R_disk */
};

struct HostItem {
    int        engine = 0;
    uint64_t   extent = 0;
    HostAction action = HostAction::Free;
    int64_t    bytes = 0;
    int        rung = 0;             /* 0..6 for H0..H6 */
};

struct HostPlan {
    std::vector<HostItem> items;
    int64_t need = 0, freed = 0, shortfall = 0;
    int64_t disk_used = 0;           /* bytes the plan writes to the spill dir */
    bool    disk_critical = false;   /* spills were refused for lack of disk headroom */
    bool    ok() const { return shortfall == 0; }
};

/* The host ladder for `need` bytes. Spills (H3, H4) are taken only while the spill dir keeps its
 * reserve; once one does not fit the disk is CRITICAL and the oldest parked KV and snapshots are
 * Dropped instead (H5). Drop never happens while the disk has room. H6 fully parks, then stops,
 * the least recently used non-active engine. */
HostPlan plan_host(int64_t need, const std::vector<HostCand>& cands, const std::vector<HostEngine>& engines,
                   const DiskInput& disk);

}  /* namespace rad::mp */
