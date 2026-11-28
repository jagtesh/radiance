/* hoststore.h -- the elastic pinned host store (docs/MEMORY_PRESSURE.md §6.8, Stage 3).
 *
 * Pinned host memory for what leaves VRAM and must come back across the link: idle conversations'
 * KV entries (IdleTiers, one slot per prefix-cache entry) and linear-state snapshots (the
 * checkpoint store, one slot per snapshot). It replaces the fixed HostArena, which pinned its
 * whole cap at startup: the store pins only what is held, in segments of --mem-host-segment-mib,
 * and gives a segment back once it has been wholly free for --mem-store-idle-ms (pinning costs
 * about 0.25 s/GiB on this host, so a segment is reused rather than re-pinned per object).
 *
 * Each slot class (a SlotPool: "kv_entry", "snapshot", later "weights" and "delta") has its own
 * slot size and its own segments. A segment holds whole slots: max(1, segment / slot) of them,
 * so a slot larger than a segment (Swift's 160.88 MiB snapshot) gets a segment of its own size.
 * Slot ids are `segment index * slots per segment + slot`, stable while held; a freed segment's
 * index is reused by the next one pinned.
 *
 * Consecutive-run allocation (HostArena::alloc_run's rule) is kept: the first free run at or
 * after the class's cursor, wrapping once, so a batch crosses the link as one strided copy per
 * run. A run never crosses a segment, and two consecutive ids in different segments are not
 * adjacent in memory: a caller that copies runs checks `at(s + k) == at(s) + k * slot_bytes`.
 *
 * The cap. Every pin goes through mp::pin (the host budget's ledger, tag "host store: <class>").
 * A new segment is pinned only while `room()` says the host can spare it: the engine's room is
 * what the host can still lock with --mem-host-reserve-mib held free, and the amdgpu pin cap
 * (Engine's wiring). A store with a fixed cap (tests) uses that instead. When a segment cannot be
 * pinned, wholly free segments of every class are unpinned first (host ladder rung H1) and the
 * pin is tried once more; then the allocation is refused (-1), and the caller's own policy
 * decides what goes (IdleTiers drops the least valuable host-only entry; the snapshot store
 * retires its least recently used snapshot).
 *
 * Thread-safe: one mutex over every class. IdleTiers calls in under its own lock and HTTP threads
 * read the counters; the store never calls back out. */
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rad::mp {

class HostStore;

/* One slot class of a HostStore. Created by HostStore::open(); the owner keeps it for as long as
 * its slots are referenced, and destroying it unpins its segments. The interface is HostArena's,
 * so a store's users moved over unchanged. */
class SlotPool {
public:
    ~SlotPool();
    SlotPool(const SlotPool&) = delete;
    SlotPool& operator=(const SlotPool&) = delete;

    bool    enabled() const { return slot_bytes_ > 0; }
    const std::string& name() const { return name_; }
    int64_t slot_bytes() const { return slot_bytes_; }
    int64_t slots_per_segment() const { return per_seg_; }
    int64_t segment_bytes() const { return seg_bytes_; }

    /* -1 when refused: no free slot pinned and no segment can be pinned. */
    int32_t alloc() { int32_t got = 0; return alloc_run(1, &got); }
    /* Up to `want` consecutive slots, the first free run at or after the cursor; `*got` is the
     * count, and the caller asks again for the rest. -1 when refused. */
    int32_t alloc_run(int32_t want, int32_t* got);
    int32_t alloc_run(int32_t want, int32_t* got, bool grow);
    void    free(int32_t slot);
    bool    in_use(int32_t slot) const;
    void*   at(int32_t slot) const;

    int64_t used_slots() const;
    int64_t pinned_slots() const;
    int64_t used_bytes() const { return used_slots() * slot_bytes_; }
    int64_t pinned_bytes() const;
    /* Slots the class could hold now: those pinned, plus whole segments the store could still
     * pin. Changes with the host's free memory. */
    int64_t capacity() const;
    int64_t free_slots() const { const int64_t c = capacity() - used_slots(); return c > 0 ? c : 0; }
    bool    full() const { return free_slots() <= 0; }
    int64_t cap_bytes() const { return capacity() * slot_bytes_; }
    /* Allocations refused since open. */
    int64_t refusals() const;

private:
    friend class HostStore;
    SlotPool(HostStore* store, std::string name, int64_t slot_bytes);

    struct Seg {
        void*   base = nullptr;
        int64_t used = 0;
        uint64_t free_since_ns = 0;      /* when `used` last reached 0; 0 while used */
        std::vector<uint64_t> bits;
    };
    bool is_used(const Seg& s, int64_t i) const { return (s.bits[(size_t)(i >> 6)] >> (i & 63)) & 1ull; }
    /* Under the store's lock. */
    int64_t take_run(int64_t seg, int64_t from, int32_t want);
    int     unpin_idle(uint64_t now_ns, uint64_t idle_ns, bool all);   /* segments unpinned */

    HostStore*  store_;
    std::string name_;
    int64_t     slot_bytes_ = 0;
    int64_t     per_seg_ = 0;
    int64_t     seg_bytes_ = 0;
    std::string tag_;
    std::vector<std::unique_ptr<Seg>> segs_;    /* null: an index whose segment was unpinned */
    int64_t     cursor_ = 0;                    /* a slot id */
    int64_t     used_ = 0;
    int64_t     pinned_segs_ = 0;
    int64_t     refused_ = 0;
};

class HostStore {
public:
    struct Options {
        int64_t segment_bytes = 64ll << 20;    /* --mem-host-segment-mib */
        int64_t idle_ms = 5000;                /* --mem-store-idle-ms */
        /* Bytes the host can still pin now; null means no limit beyond `cap_bytes`. */
        std::function<int64_t()> room;
        /* A fixed cap on everything the store pins; < 0 is none. */
        int64_t cap_bytes = -1;
        /* The pin backend; null is mp::pin / mp::unpin (the host budget). */
        std::function<void*(const char* tag, int64_t bytes)> pin;
        std::function<void(void*)> unpin;
        /* The clock for idle segments, nanoseconds; null is rad_mono_ns. */
        std::function<uint64_t()> now;
    };

    HostStore() = default;
    explicit HostStore(Options o) : opt_(std::move(o)) {}
    ~HostStore();
    HostStore(const HostStore&) = delete;
    HostStore& operator=(const HostStore&) = delete;

    /* Before any class is opened (the engine sets its options once at bring-up). */
    void configure(Options o);
    const Options& options() const { return opt_; }

    /* A slot class. Null for a non-positive slot size. */
    std::unique_ptr<SlotPool> open(const std::string& name, int64_t slot_bytes);

    /* Unpin segments wholly free for --mem-store-idle-ms. Loop thread, from Engine::mem_tick. */
    int  tick();
    /* Unpin every wholly free segment now (host rung H1). Returns bytes unpinned. */
    int64_t trim_idle();
    /* The control reader must remain available to answer a pin that holds mu_. */
    int64_t try_trim_idle();

    struct ClassStats {
        std::string name;
        int64_t slot_bytes = 0, used_slots = 0, pinned_bytes = 0, used_bytes = 0, segments = 0, refusals = 0;
    };
    struct Stats {
        int64_t pinned_bytes = 0, used_bytes = 0, segments = 0;
        int64_t pins = 0, unpins = 0, pinned_total = 0, refusals = 0, trims = 0;
        std::vector<ClassStats> classes;
    };
    Stats   stats() const;
    int64_t pinned_bytes() const;

private:
    friend class SlotPool;
    /* Under mu_: whether a segment of `bytes` may be pinned now. */
    bool    may_pin(int64_t bytes);
    void*   do_pin(const std::string& tag, int64_t bytes);
    void    do_unpin(void* p, int64_t bytes);
    uint64_t now_ns() const;
    int64_t trim_locked();
    void    detach(SlotPool* p);

    Options opt_;
    mutable std::mutex mu_;
    std::vector<SlotPool*> pools_;
    int64_t pinned_ = 0;
    int64_t pins_ = 0, unpins_ = 0, pinned_total_ = 0, refused_ = 0, trims_ = 0;
};

/* The process's store (the engine configures it at bring-up). */
HostStore& host_store();

}  /* namespace rad::mp */
