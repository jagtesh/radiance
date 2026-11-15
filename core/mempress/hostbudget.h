/* hostbudget.h -- the one ledger of pinned host memory (docs/MEMORY_PRESSURE.md §6.8).
 *
 * Every RAD_MEM_HOST_PINNED and RAD_MEM_HOST_MAPPED allocation in core/, and every file range
 * pinned in place (rad_dev_map_file), goes through mp::pin / mp::map_file and comes back through
 * mp::unpin. The budget records each allocation by tag, so /admin/mem can say what the process
 * has pinned and why, and cross-checks its total against the device layer's own ledger
 * (rad_dev_alloc_totals), which names an allocation that bypassed it.
 *
 * Stage 2: pass-through. Nothing is refused and no host claim is posted; Stage 7 adds the reserve
 * check (`lockable_room`, the pin cap) in pin(). Thread-safe: allocations come from the loop
 * thread, rank threads, the tiers and HTTP handlers. */
#pragma once
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" void* rad_dev_map_file(int fd, int64_t foff, int64_t bytes);   /* core/device/device.h */

namespace rad::mp {

/* Whether the model can run without the memory (§6.8). The floor is what a parked engine still
 * pins; everything else becomes HostStore in Stage 3 and is elastic. */
enum class PinUse : uint8_t { Floor, Elastic };

struct PinRow {
    std::string tag;
    int         kind = 0;          /* RAD_MEM_HOST_PINNED or RAD_MEM_HOST_MAPPED */
    PinUse      use = PinUse::Floor;
    int64_t     bytes = 0;         /* live */
    int64_t     count = 0;         /* live allocations */
    int64_t     file_bytes = 0;    /* of `bytes`, file ranges pinned in place */
};

class HostBudget {
public:
    using AllocFn = std::function<void*(int64_t bytes, int kind)>;
    using FreeFn  = std::function<void(void* p, int kind)>;

    /* The device layer (rad_dev_alloc / rad_dev_free). */
    HostBudget();
    /* A test's backend. */
    HostBudget(AllocFn a, FreeFn f);

    /* rad_dev_alloc(bytes, kind), recorded under `tag` when it is a pinned kind. Any other kind
     * passes straight through unrecorded, so a caller that allocates "some kind" can always use
     * this. Null exactly when the backend returns null. */
    void* pin(const char* tag, int64_t bytes, int kind, PinUse use = PinUse::Floor);
    /* Record pinned memory obtained outside pin(): a file range pinned in place (mp::map_file).
     * unpin() frees it like any other. */
    void  adopt(const char* tag, void* p, int64_t bytes, int kind, PinUse use = PinUse::Floor, bool file = false);
    /* rad_dev_free. A pointer the budget never saw (allocated around it) is freed all the same and
     * counted in `untracked_frees`. */
    void  unpin(void* p, int kind);

    /* radiance manager's host claim (docs/MANAGER.md §7.2): called before a pinned allocation of
     * at least `min_bytes`, so the manager frees host RAM first; advisory (the allocation follows
     * whatever it answers). Absent: no manager. */
    void set_claim(std::function<void(int64_t bytes, const char* tag)> f, int64_t min_bytes);
    /* Room for a large pageable working set (a LoRA delta build on the host): the manager is asked
     * to make it, as for a pinned allocation, whatever its size (advisory; no manager: nothing). */
    void claim_room(int64_t bytes, const char* tag);

    int64_t pinned() const;                     /* live bytes of every pinned kind */
    int64_t floor() const;                      /* of which PinUse::Floor */
    int64_t peak() const;                       /* the most pinned at once */
    int64_t untracked_frees() const;
    std::vector<PinRow> rows() const;           /* by tag, kind and use; largest first */

private:
    struct Rec { std::string tag; int kind; PinUse use; int64_t bytes; bool file; };
    void note(void* p, Rec r);

    AllocFn alloc_;
    FreeFn  free_;
    std::function<void(int64_t, const char*)> claim_;
    int64_t claim_min_ = 0;
    mutable std::mutex mu_;
    std::unordered_map<void*, Rec> live_;
    int64_t pinned_ = 0, floor_ = 0, peak_ = 0, untracked_ = 0;
};

/* The process's budget. */
HostBudget& host_budget();

inline void* pin(const char* tag, int64_t bytes, int kind, PinUse use = PinUse::Floor) {
    return host_budget().pin(tag, bytes, kind, use);
}
/* rad_dev_map_file through the budget. Inline, so the budget's own object file names no device
 * call beyond rad_dev_alloc and rad_dev_free, which host-only tests fake (tests/sched_fakes.h). */
inline void* map_file(const char* tag, int fd, int64_t off, int64_t bytes, PinUse use = PinUse::Floor) {
    void* p = rad_dev_map_file(fd, off, bytes);
    if (p) host_budget().adopt(tag, p, bytes, 3 /* RAD_MEM_HOST_MAPPED */, use, /*file=*/true);
    return p;
}
inline void unpin(void* p, int kind) { host_budget().unpin(p, kind); }

const char* name(PinUse u);

}  /* namespace rad::mp */
