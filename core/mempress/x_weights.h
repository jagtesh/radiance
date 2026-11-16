/* x_weights.h -- the weights executor (docs/MEMORY_PRESSURE.md §6.1, §6.2, §4.1, Stage 5).
 *
 * A dense text engine's weights pool is a VMem range (Pools::configure(elastic_weights)) whose
 * static region the mover laid out in park groups: one group a layer and one model group, each
 * starting on a commit granule and padded to one (place::static_layout). A group is the unit this
 * executor moves:
 *
 *   park(layers)    the named groups, deepest first, are decommitted (E1/E2 for a clean extent:
 *                   no copy, the bytes have a durable source). The caller has made the engine
 *                   not runnable and drained every stream that could read them (I6, §6.2), so the
 *                   decommit follows the last reader. A group is parked only if it has a restore
 *                   source for every byte its weights occupy.
 *   restore()       every parked group, in ascending layer order (E5/E6): commit, read its runs
 *                   into pinned windows (O_DIRECT where the file system allows, else the page
 *                   cache), copy each window to the group on the executor's stream, then wait for
 *                   the copies. Addresses never change (I4): the weight tables, w_tmpl_ and pass
 *                   tapes stay valid and nothing is re-bound.
 *
 * Restore sources are recorded while the engine loads (§6.1 "Restore source recorded at load"):
 * a weight laid out for its kernel comes from its layout cache entry (format/layout_cache.h), one
 * stored as the container holds it from the container's plane. With RAM parking enabled,
 * prepared weights without a durable file source are copied to manager-owned host chunks before
 * decommit. A bounded transient disk copy is the last resort if RAM is unavailable or reclaimed;
 * refusal retains the sole backing. Groups with incomplete coverage never park.
 * Parks are always a contiguous tail of parkable groups: the plan
 * asks for the deepest first, and a request for a group above a resident one is refused.
 *
 * Debug guard (§4.1 rule 5): with RADIANCE_DEBUG_MEM_VERIFY=1 every park takes an FNV-1a sum of
 * each group (a copy to host) and its restore checks it, and verify_committed() (called at the top
 * of every step) checks every resident group is backed.
 *
 * Threads: the engine's loop thread only (VMem is not thread-safe; I8). restore() runs its reader
 * threads inside the call and joins them before it returns. */
#pragma once
#include "mempress/kvsave.h"
#include "mempress/types.h"
#include "mempress/weight_spill.h"

#include <nlohmann/json.hpp>

#include "device/device.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rad {
class Pool;
class LayoutCache;
}

namespace rad::mp {

/* One contiguous read that restores part of a group. */
struct WeightRun {
    Source  src = Source::None;   /* LayoutCache or Container */
    int32_t entry = -1;           /* LayoutCache: the entry */
    int64_t foff = 0;             /* Container: the file offset; LayoutCache: offset inside the entry */
    int64_t bytes = 0;
    int64_t dst = 0;              /* offset into the weights pool */
    const char* name = nullptr;   /* the weight (for the debug guard's report) */
    uint64_t fnv = 0;             /* the debug guard's sum of the run at park */
};

class XWeights {
public:
    struct Config {
        int     threads = 4;                 /* --mem-weights-restore-threads */
        int64_t window = 16ll << 20;         /* --mem-weights-window-mib */
        bool    verify = false;              /* RADIANCE_DEBUG_MEM_VERIFY=1 */
        int     device = 0;
        /* The restore check: a sum of every 1 MiB of each run, computed on the card, is kept at
         * park and computed again `check_ms` after the restore; a group whose sums differ is read
         * again (at most `check_rounds` times). 0 rounds: no check. A backend that cannot sum on
         * the card keeps 64 bytes every `sample_stride` instead. */
        int64_t sample_stride = 256ll << 10;
        int64_t check_ms = 100;
        int     check_rounds = 3;
        /* --mem-weights-ram: a parked group keeps a copy in host RAM from radiance manager's pool
         * (docs/MANAGER.md §7.2), and its restore copies it back (H2D) instead of reading the
         * file. The file stays the source of a group without a copy and of a check's re-read. */
        std::string spill_dir;
        int64_t spill_cap = 0, disk_reserve = 0;
        bool    ram = false;
        /* --mem-weights-ram-streams: 2 splits a copy-back evenly between the card's SDMA engine (on
         * the executor's stream) and a blit on a second stream. Measured on Swift, 15.8 GiB, once
         * engines had a DMA queue of their own again (16 Nov): SDMA alone 399 ms (39.6 GiB/s), an
         * even split 612 ms, 80% SDMA 442 ms; the less SDMA, the slower. The "~35 GiB/s for two
         * against ~15.6 for one" this option was added for was measured while no engine had a DMA
         * queue and both halves ran as copy kernels. */
        int     ram_streams = 1;
    };
    struct Group {
        int32_t layer = -1;                  /* -1: the model group */
        int64_t off = 0, bytes = 0;          /* in the pool, granule-aligned and padded */
        int64_t need = 0;                    /* bytes of weights placed in the group */
        int64_t covered = 0;                 /* ... of them with a recorded restore source */
        bool    ram_only = false;           /* no persistent prepared-weight backing */
        std::shared_ptr<WeightSpill> spill;  /* exists only while parked without a RAM copy */
        bool    unsourced = false;           /* a weight with no source (Rebuild) */
        bool    parkable = false;            /* set by finish_load() */
        bool    parked = false;
        Source  source = Source::None;       /* the main source (most bytes) */
        uint64_t last_park_mono = 0, last_restore_mono = 0;
        uint64_t fnv = 0;                    /* the debug guard's sum at park */
        int64_t ram_off = -1;                /* where its RAM copy goes (an image of the parkable tail) */
        bool    ram = false;                 /* the RAM copy holds the group's bytes */
        std::vector<uint8_t> samples;        /* the restore check's samples, taken at park */
        std::vector<WeightRun> runs;
        struct Expect { int64_t dst, bytes; std::string name; };
        std::vector<Expect> expected;        /* the placed weights (finish_load checks coverage) */
        std::string uncovered;               /* the first weight with no source, if any */
    };
    struct ParkResult {
        int     groups = 0;
        int64_t bytes = 0;
        int32_t first = -1, last = -1;       /* the layers parked (first <= last) */
        std::string refused;                 /* why some named group did not park, or empty */
    };
    struct RestoreResult {
        int     groups = 0;
        int64_t bytes = 0;
        int64_t read_bytes = 0;
        double  ms = 0, commit_ms = 0;
        int     st = 0;                      /* RAD_OK or the first failure */
        std::string why;
        int     reread_groups = 0;           /* groups the restore check read again */
        int64_t ram_bytes = 0;               /* copied back from the RAM copies */
        double  ram_ms = 0;                  /* ... in this long (one list on the DMA engine) */
        std::string check;                   /* what the restore check found, by round */
    };

    XWeights() = default;
    ~XWeights();
    XWeights(const XWeights&) = delete;
    XWeights& operator=(const XWeights&) = delete;

    /* `pool` is the elastic weights pool; `groups` its park groups (from Mover::park_groups()). */
    void configure(const Config& c, Pool* pool, std::vector<Group> groups);
    /* ---- while the engine loads */
    /* Note `bytes` of weights placed at pool offset `dst`, and where they come back from. A
     * source of None marks the group a Rebuild group. Runs outside every group are ignored (the
     * slab, the file tier's buffers). */
    void note(int64_t dst, int64_t bytes, Source src, int32_t entry, int64_t foff, const char* name = nullptr);
    /* The debug guard (sums across park/restore) on or off from now on. */
    void set_verify(bool on) { cfg_.verify = on; }
    /* Debug: the next restore samples its groups every 100 ms for `ms` after its commits, logging
     * how many differ, before its check. */
    void set_probe_ms(int64_t ms) { probe_ms_ = ms; }
    /* Test seam: called once the restore's reads have landed, before its check. */
    void set_after_write(std::function<void()> f) { after_write_ = std::move(f); }
    /* Phase 3e (docs/MANAGER.md §12): `back` backs a parked group's range before the restore's
     * commit (with the manager's VRAM blocks; a negative return leaves it to the pool's commit),
     * and `restored` runs after a restore whose groups all came back and passed their check. */
    void set_backer(std::function<int(int64_t off, int64_t bytes)> back, std::function<void()> restored) {
        backer_ = std::move(back);
        restored_ = std::move(restored);
    }
    bool verify() const { return cfg_.verify; }
    /* A weight the mover placed in the pool at `dst` (every weight of every static unit): its
     * bytes must all be covered by noted sources, or its group is a Rebuild group. */
    void expect(int64_t dst, int64_t bytes, const std::string& name);
    void set_container(const std::string& path) { container_ = path; }
    void set_layout_cache(std::shared_ptr<LayoutCache> lc) { lc_ = std::move(lc); }
    /* Decide which groups may park; logs the summary. */
    void finish_load();

    /* ---- loop thread */
    /* Park the named layers (a contiguous tail of resident parkable groups, deepest first). The
     * caller holds the engine not runnable and has drained every stream. */
    ParkResult park(std::vector<int32_t> layers, const char* why);
    /* Every resident parkable group from the deepest down to `bytes` (planning helper for tests
     * and the admin endpoint): the layers park() would be given. */
    std::vector<int32_t> tail_for(int64_t bytes) const;
    RestoreResult restore(const char* why);
    /* RAD_OK when every resident group is backed (the debug guard at the top of a step). */
    int  verify_committed() const;

    /* ---- the RAM copies (Config::ram) */
    /* Where room for them comes from: `ask(bytes)` returns the manager's chunks or null. Called on
     * the loop thread while a park runs, when the copies need more room than they have. */
    void set_ram_source(std::function<std::shared_ptr<ChunkList>(int64_t bytes)> ask) { ram_ask_ = std::move(ask); }
    void enable_ram(int streams = 1) { cfg_.ram = true; cfg_.ram_streams = streams; }
    bool ram_on() const { return cfg_.ram; }
    bool ram_wired() const { return bool(ram_ask_); }
    /* Test seam: how a chunk is pinned and mapped, and unmapped (default rad_dev_map_file and
     * rad_dev_free(RAD_MEM_HOST_MAPPED)); a host-backend test maps with plain mmap. */
    void set_ram_mapper(std::function<void*(int fd, int64_t bytes)> map, std::function<void(void*, int64_t)> unmap) {
        ram_map_ = std::move(map);
        ram_unmap_ = std::move(unmap);
    }
    /* Gives every RAM chunk back (unpinned, unmapped, closed; the copies are forgotten) and returns
     * their bytes. Any thread: waits for a park or restore using them. */
    int64_t drop_ram(const char* why);

    bool    enabled() const { return pool_ != nullptr && !groups_.empty(); }
    bool    any_parked() const { return parked_bytes_ > 0; }
    int64_t parked_bytes() const { return parked_bytes_; }
    int64_t parkable_bytes() const;
    int     n_groups() const { return (int)groups_.size(); }
    const std::vector<Group>& groups() const { return groups_; }
    nlohmann::ordered_json report() const;

private:
    int  ensure_windows();
    /* Room in the RAM copies for [0, end): asks for more when short. False if there is none. */
    bool spill_group(Group& g, bool from_ram);
    int restore_spill(Group& g, int64_t* bytes);
    bool ram_room(int64_t end);
    /* The copy list of `g` to (true) or from its RAM copy, appended to `segs`; the caller submits
     * one list (the card's DMA engine) and syncs. */
    void ram_segs(const Group& g, bool to_host, std::vector<RadCopySeg>* segs);
    std::function<std::shared_ptr<ChunkList>(int64_t)> ram_ask_;
    void*   stream2_ = nullptr;              /* RadStream: the copy-back's blit half (ram_streams 2) */
    std::function<void*(int, int64_t)> ram_map_;
    std::function<void(void*, int64_t)> ram_unmap_;
    std::mutex ram_mu_;                      /* the chunks and maps: park/restore against drop_ram */
    std::vector<std::shared_ptr<ChunkList>> ram_lists_;
    std::vector<void*> ram_maps_;            /* one pinned mapping a chunk, in order */
    int64_t ram_chunk_ = 0;
    int64_t ram_cap_ = 0;
    int64_t ram_last_drop_ = 0;
    int64_t ram_copies_ = 0, ram_copy_bytes_ = 0, ram_restore_bytes_ = 0, ram_drops_ = 0;
    double  ram_copy_ms_ = 0, ram_restore_ms_ = 0, ram_pin_ms_ = 0;
    int  read_runs(const std::vector<const WeightRun*>& runs, int64_t* read_bytes, std::string* why);
    uint64_t checksum(Group& g, std::string* why, bool per_run, bool compare);
    /* The restore check's samples of `g` as the pool holds them now, into `out`. */
    int  sample(const Group& g, std::vector<uint8_t>* out);
    void*   samples_ = nullptr;              /* pinned: the samples of one group read back */
    int64_t samples_bytes_ = 0;
    int64_t checks_ = 0, check_rereads_ = 0;
    int64_t probe_ms_ = 0;
    bool    sums_ok_ = true;                 /* the backend sums ranges on the card */
    std::function<void()> after_write_;
    std::function<int(int64_t, int64_t)> backer_;
    std::function<void()> restored_;

    Config  cfg_;
    Pool*   pool_ = nullptr;
    std::vector<Group> groups_;
    std::string container_;
    std::shared_ptr<LayoutCache> lc_;
    int64_t parked_bytes_ = 0;
    /* Pinned windows: 2 a reader thread, made at the first park (so a restore never waits on a
     * pin) and kept. */
    void*   windows_ = nullptr;
    int64_t window_bytes_ = 0;
    int     n_windows_ = 0;
    void*   stream_ = nullptr;               /* RadStream: the executor's own copy stream */
    std::vector<void*> win_ev_;              /* RadEvent a window: its copy has landed */
    /* Counters for /admin/mem. */
    int64_t parks_ = 0, park_bytes_ = 0, restores_ = 0, restore_bytes_ = 0, verify_fail_ = 0;
    int64_t park_groups_ = 0, restore_groups_ = 0;   /* groups moved, for rad_mem_transitions_total */
    double  restore_ms_total_ = 0;                   /* rad_mem_restore_seconds */
    double  last_restore_ms_ = 0, last_restore_gibps_ = 0;
    std::string last_park_, last_restore_;
};

}  /* namespace rad::mp */
