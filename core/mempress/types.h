/* types.h -- the memory pressure manager's vocabulary (docs/MEMORY_PRESSURE.md §2).
 *
 * An Extent is the unit the manager moves between tiers: a layer group, a conversation's KV, a
 * pool's free chunks, an arena. Each belongs to one engine and is recorded only in that engine's
 * mp::Table (table.h). Nothing here does I/O. */
#pragma once
#include <cstdint>

namespace rad::mp {

enum class Tier : uint8_t { Vram, HostPinned, HostPageable, Shm, Disk, None };

/* Ladder rank = numeric value (§3.3): every extent of a lower class is reclaimed before any of a
 * higher one (invariant I5 for KvIdle before Weights). */
enum class Class : uint8_t {
    Slack = 0,     /* committed, contentless */
    KvIdle = 1,    /* KV of a conversation no running sequence references */
    Cond = 2,      /* image conditioning pool (qwen kv_cond) */
    Weights = 3,   /* layer groups, model group, LoRA slots */
    Working = 9    /* never reclaimable while pinned */
};

enum class State : uint8_t { Resident, Parking, ParkedHost, Spilling, SpilledDisk, Restoring, Dropped, Absent };

/* Where a parked extent comes back from (§6.1). */
enum class Source : uint8_t { None, HostStore, SpillFile, LayoutCache, Container, Rebuild };
constexpr int kSources = 6;

/* What kind of Slack an extent is. Rung 0b may take only free KV chunks and unheld state slots
 * from the demander and from active engines (§3.3). */
enum class SlackKind : uint8_t { None, KvChunks, StateSlots, Arena, Staging, Scratch };

/* What kind of Weights an extent is, for the order inside rung 3 (§3.3): layer groups deepest
 * first, then the model group. The values are the wire's (manager/src/policy.rs); 1 was a
 * generator's LoRA delta, retired with delta weights on 2026-11-18. */
enum class WeightKind : uint8_t { None = 0, LoraSlots = 2, Layer = 3, ModelGroup = 4 };

struct Extent {
    uint64_t id = 0;
    uint32_t gen = 0;                 /* bumps on every state change */
    Class    cls = Class::Working;
    State    state = State::Absent;
    Tier     tier = Tier::None;
    int64_t  bytes = 0, vram_bytes = 0, host_bytes = 0;
    uint64_t last_use_ns = 0;         /* mp::now_ns() */
    uint32_t pins = 0;                /* >0 => Working, not parkable */
    bool     clean = false;           /* a durable source other than HostStore/SpillFile exists */
    Source   source = Source::None;
    int64_t  restore_us = 0, park_us = 0;
    uint64_t owner_sub = 0;           /* chain root (KvIdle), layer index (Weights) */
    /* Not in §2.1's sketch; needed by the ladder's order. */
    SlackKind  slack = SlackKind::None;
    WeightKind weight = WeightKind::None;
    uint32_t depth = 0;               /* KV: position in its conversation, deeper parks first */
    int64_t  unit = 0;                /* >0: may be parked partially in multiples of this (KV) */
    uint64_t last_restore_ns = 0;     /* anti-thrash (T_hold, §8.2) */
};

/* VRAM pressure (§3.2), as radiance manager measures it and tells its workers (the PRESSURE line,
 * core/manager_protocol.h). An engine holds no threshold of its own: started by hand it reads
 * None. */
enum class Level : uint8_t { None, Low, High, Critical };
const char* name(Level l);
/* The level a name says; None for anything else. */
Level level_from(const char* name);

const char* name(Tier t);
const char* name(Class c);
const char* name(State s);
const char* name(Source s);

/* Parkable now: resident in VRAM, not pinned, not Working. */
inline bool parkable(const Extent& e) {
    return e.state == State::Resident && e.pins == 0 && e.cls != Class::Working && e.vram_bytes > 0;
}

}  /* namespace rad::mp */
