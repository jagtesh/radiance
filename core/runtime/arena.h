/* arena.h -- one contiguous allocation, sized by the buffer plan at load and never allocated from
 * at runtime.
 *
 * There is deliberately no allocate(): an allocator on the step path is the dynamic behaviour this
 * engine exists to remove (spec §3.1). Offsets come from the buffer plan, which computes liveness
 * over the declared op list for the worst step; the arena only owns the block they index into.
 *
 * Scratch sits at the tail and is shared by every op on a stream, which is safe because launches
 * on one stream execute in order. A context's second lane is a second stream, so a program that
 * declares one gets a second region per lane (Program::scratch_regions). A lane used without that
 * declaration shares region 0, and Ctx::issue orders a scratch user behind an unordered one on the
 * other lane. Program::scratch_bytes is the largest single kernel's requirement; a kernel asking
 * for more is refused by name in prepare.
 */
#pragma once
#include "../rad_core.h"
#include "../device/device.h"

#include <algorithm>

namespace rad {

class Arena {
public:
    Arena() = default;
    ~Arena() { release(); }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    /* `kind` is a RAD_MEM_* class: RAD_MEM_DEVICE for the device arena, RAD_MEM_HOST for the
     * second arena a program with RAD_DOMAIN_HOST buffers gets. `regions` scratch regions sit at the
     * tail, one per lane: region 0 of `scratch_bytes`, the others of `scratch_bytes1` (-1: the same;
     * Program::scratch_bytes_lane1). */
    int  init(int64_t plan_bytes, int64_t scratch_bytes, int kind, int regions = 1,
              int64_t scratch_bytes1 = -1);
    void release();

    /* ---- elastic (docs/MEMORY_PRESSURE.md §6.7, Stage 6) ------------------------------------
     *
     * Asked before init(): a device arena then lives in a VMem range (device.h), committed whole
     * at init, so its pages can go back to the card while nothing runs and come back with no copy.
     * Only the arena's transient region and scratch are ever given back (park_from): every
     * transient buffer is written before it is read inside one step (the buffer plan's liveness),
     * so no step sees what was there before; the fixed region below (PERSIST and DERIVED buffers,
     * a generator's LoRA delta planes) holds state across steps and is decommitted only by its
     * owner through decommit_range(). Without VMem (or a host arena) the request is ignored and
     * the arena is one allocation, as before. */
    void    set_elastic(bool on) { want_elastic_ = on; }
    /* Asked before init() with set_elastic: [lo, the scratch tail) is left uncommitted at init (an
     * image generator starting at its smallest arena level, Stage 6b; the level switch commits what
     * a larger one needs). Rounded inward to the granule. */
    void    set_initial_hole_from(int64_t lo) { hole_lo_ = lo; }
    /* Bytes init() left uncommitted that way (0 when none). */
    int64_t initial_hole() const { return hole_bytes_; }
    bool    elastic()   const { return vm_.base() != nullptr; }
    /* Bytes backed now: bytes() when not elastic. */
    int64_t committed() const { return elastic() ? std::min<int64_t>(vm_.committed(), bytes_) : bytes_; }
    /* Give back every granule wholly inside [off, bytes()) (rounds inward). Returns the bytes
     * freed (0 when not elastic or already parked). The caller has drained every stream that
     * could touch the range. */
    int64_t park_from(int64_t off);
    int64_t decommit_range(int64_t off, int64_t bytes);
    /* Back every byte again (idempotent; rounds outward). RAD_OK, or the commit's failure with
     * whatever did commit kept. A kernel may touch the arena only after this returns RAD_OK. */
    int     restore();
    int     commit_range(int64_t off, int64_t bytes);
    bool    is_committed(int64_t off, int64_t bytes) const {
        return !elastic() || vm_.is_committed(off, bytes);
    }
    /* Bytes of [off, off+bytes) not backed now (0 when not elastic). */
    int64_t uncommitted_in(int64_t off, int64_t bytes) const {
        if (!elastic() || bytes <= 0) return 0;
        const int64_t lo = std::max<int64_t>(off, 0), hi = std::min<int64_t>(off + bytes, bytes_);
        return hi > lo ? (hi - lo) - vm_.committed_in(lo, hi - lo) : 0;
    }
    /* Where the scratch tail starts: everything below it is the buffer plan's. */
    int64_t scratch_offset() const { return scratch_off_; }
    /* The bytes restore() would back now. */
    int64_t parked_bytes() const { return elastic() ? std::max<int64_t>(0, align_up(bytes_, granule()) - vm_.committed()) : 0; }
    static int64_t granule() { const int64_t g = VMem::granularity(); return g > 0 ? g : 1; }

    char*   base()          const { return base_; }
    /* Region `r`, or region 0 when the arena holds fewer. */
    void*   scratch(int r = 0) const {
        if (!base_) return nullptr;
        return base_ + scratch_off_ +
               (r > 0 && r < scratch_regions_ ? scratch_pitch_ + (r - 1) * scratch_pitch1_ : 0);
    }
    /* Region 0's size (the program's largest kernel), or region `r`'s. */
    int64_t scratch_bytes() const { return scratch_bytes_; }
    int64_t scratch_bytes(int r) const {
        return r > 0 && r < scratch_regions_ ? scratch_bytes1_ : scratch_bytes_;
    }
    int     scratch_regions() const { return scratch_regions_; }
    int64_t bytes()         const { return bytes_; }
    bool    live()          const { return base_ != nullptr; }

private:
    char*   base_ = nullptr;
    int     kind_ = RAD_MEM_DEVICE;
    int64_t bytes_ = 0;
    int64_t scratch_off_ = 0;
    int64_t scratch_bytes_ = 0;
    int64_t scratch_pitch_ = 0;     /* scratch_bytes_ padded to RAD_ALIGN_UNIT */
    int64_t scratch_bytes1_ = 0;    /* each region past 0 */
    int64_t scratch_pitch1_ = 0;
    int     scratch_regions_ = 1;
    bool    want_elastic_ = false;
    int64_t hole_lo_ = -1, hole_bytes_ = 0;
    VMem    vm_;                    /* elastic only */
};


/* The arena's size, computed without allocating it. Shared by Ctx::bind_arena (allocates at the
 * end of startup) and the VRAM budget resolver (subtracts it before the pools are allocated), so
 * the two cannot drift apart and overcommit the card.
 *
 * `dev_out` is the plan_bytes the device arena's init() receives; `total_out` is what it
 * allocates, plan and scratch both padded to RAD_ALIGN_UNIT as Arena::init pads them.
 * Returns the total. */
int64_t arena_plan_bytes(const Program& P, int64_t* dev_out, int64_t* total_out);

/* The host activation arena's size (the RAD_DOMAIN_HOST buffers), which Ctx::bind_arena pins and
 * maps at the end of startup; 0 when the program declares none. */
int64_t arena_host_bytes(const Program& P);

/* The arena level a step of `rows` tokens runs at: the smallest level that holds it, or 0 (the
 * full plan) when none does. `level_rows[k]` is the largest step level k serves; entry 0 is the
 * full plan and is never chosen by size. */
int arena_level_for(const std::vector<int64_t>& level_rows, int64_t rows);
}  /* namespace rad */
