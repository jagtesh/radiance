/* table.h -- one engine's extents (docs/MEMORY_PRESSURE.md §2.2).
 *
 * The only record of what an engine holds and where. Rebuilt at startup, never persisted. Only the
 * engine's loop thread changes an extent's state (I8); other threads read a snapshot(). Every
 * state change bumps the extent's gen, and a change that names a stale gen is refused, which is
 * how a plan made from an old report fails safely (§11 "Stale plan"). */
#pragma once
#include "mempress/types.h"

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <vector>

namespace rad::mp {

struct ClassTotals {
    int64_t vram[10] = {};     /* by Class value */
    int64_t host[10] = {};
    int64_t parkable_vram[10] = {};
};

class Table {
public:
    /* Registers an extent and returns its id (ids start at 1 and are never reused). gen starts at 0. */
    uint64_t add(Extent e);
    bool     remove(uint64_t id);

    /* A copy, or false when there is no such extent. */
    bool get(uint64_t id, Extent* out) const;

    /* State change with the caller's view of gen. False (nothing changed) when the extent is gone or
     * `expect_gen` is stale; on success gen is incremented and *new_gen (if given) set. The tier and
     * byte split are the caller's to update alongside, through `update`. */
    bool set_state(uint64_t id, State s, uint32_t expect_gen, uint32_t* new_gen = nullptr);
    /* Arbitrary edits under the table's lock: sizes, tier, source, restore times. gen is not bumped
     * unless the edit changes the state, in which case it is. False when there is no such extent. */
    bool update(uint64_t id, const std::function<void(Extent&)>& edit);

    /* Recency and pins. touch() never moves time backwards. */
    bool touch(uint64_t id, uint64_t now_ns);
    bool pin(uint64_t id);
    bool unpin(uint64_t id);

    size_t size() const;
    std::vector<Extent> snapshot() const;
    std::vector<Extent> parkable_extents() const;   /* types.h parkable(), id order */
    ClassTotals totals() const;
    int64_t vram_bytes() const;                      /* Σ vram_bytes over every extent */

private:
    mutable std::mutex mu_;
    std::map<uint64_t, Extent> ext_;
    uint64_t next_ = 1;
};

}  /* namespace rad::mp */
