/* hostbudget.h -- the one ledger of pinned host memory (docs/MEMORY_PRESSURE.md §6.8).
 *
 * Every RAD_MEM_HOST_PINNED and RAD_MEM_HOST_MAPPED allocation in core/, and every file range
 * pinned in place (rad_dev_map_file), goes through mp::pin / mp::map_file and comes back through
 * mp::unpin. The budget records each allocation by tag, so /admin/mem can say what the process
 * has pinned and why, and cross-checks its total against the device layer's own ledger
 * (rad_dev_alloc_totals), which names an allocation that bypassed it.
 *
 * Managed allocations reserve host headroom before pinning. The ledger is shared across rank,
 * scheduler, and HTTP threads. */
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" void* rad_dev_map_file(int fd, int64_t foff, int64_t bytes);   /* core/device/device.h */

namespace rad::mp {

/* Bound control waits in one synchronous park, including its pool-to-pin fallback. */
class HostAllocationDeadline {
public:
    using Clock = std::chrono::steady_clock;
    explicit HostAllocationDeadline(int64_t budget_ms)
        : previous_(deadline_) {
        if (budget_ms > 0)
            deadline_ = std::min(deadline_, Clock::now() + std::chrono::milliseconds(budget_ms));
    }
    ~HostAllocationDeadline() { deadline_ = previous_; }
    HostAllocationDeadline(const HostAllocationDeadline&) = delete;
    HostAllocationDeadline& operator=(const HostAllocationDeadline&) = delete;

    static int64_t wait_ms(int64_t maximum) {
        if (deadline_ == Clock::time_point::max()) return maximum;
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline_ - Clock::now()).count();
        return std::min(maximum, std::max<int64_t>(0, remaining));
    }

private:
    static inline thread_local Clock::time_point deadline_ = Clock::time_point::max();
    Clock::time_point previous_;
};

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
     * this. A declined reservation or backend allocation failure returns null. */
    void* pin(const char* tag, int64_t bytes, int kind, PinUse use = PinUse::Floor);
    /* Record pinned memory obtained outside pin(): a file range pinned in place (mp::map_file).
     * unpin() frees it like any other. */
    void  adopt(const char* tag, void* p, int64_t bytes, int kind, PinUse use = PinUse::Floor, bool file = false);
    /* rad_dev_free. A pointer the budget never saw (allocated around it) is freed all the same and
     * counted in `untracked_frees`. */
    void  unpin(void* p, int kind);

    /* A grant stays outstanding until the allocation finishes. A null lease refuses it. */
    using Lease = std::shared_ptr<void>;
    using Claim = std::function<Lease(int64_t, const char*)>;
    void set_claim(Claim f, int64_t min_bytes);
    bool reserve(int64_t bytes, const char* tag, Lease& lease);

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
    Claim claim_;
    std::mutex claim_mu_;
    Lease small_lease_;
    int64_t small_room_ = 0;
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
    HostBudget::Lease lease;
    if (!host_budget().reserve(bytes, tag, lease)) return nullptr;
    void* p = rad_dev_map_file(fd, off, bytes);
    if (p) host_budget().adopt(tag, p, bytes, 3 /* RAD_MEM_HOST_MAPPED */, use, /*file=*/true);
    return p;
}
inline void unpin(void* p, int kind) { host_budget().unpin(p, kind); }

const char* name(PinUse u);

}  /* namespace rad::mp */
