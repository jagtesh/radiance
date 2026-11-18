/* kvsave.h -- conversations survive an engine exit (docs/MEMORY_PRESSURE.md O-9, "Implementation
 * notes -- saved KV across exit").
 *
 * With --mem-vram-decommit off (the R9700's VMem aliasing defect, Stage 5 notes) a running engine
 * never gives VRAM back: when another model needs the card, an idle engine is stopped (rung 4) and
 * llama-swap starts it again on its next request. Before this, the stop threw away every cached
 * conversation, and the next turn of each re-prefilled tens of thousands of tokens.
 *
 * Now an engine that exits with nothing in flight (an exit order, or SIGTERM: a router restart)
 * writes its idle KV -- the prefix cache's entries, one host slot each -- and the linear-state
 * snapshots a hybrid model needs for a hit, to a save file, most recently used first, under a time
 * budget (--mem-kv-save-budget-ms) well inside the manager's mem-exit-wait-ms. Copying VRAM to
 * host is a plain read and is not touched by the driver defect.
 *
 * The next start of the same served model with the same weights and KV layout adopts the file:
 * every entry enters the prefix cache off the device ("saved": a host-tier record with no slot yet)
 * and every snapshot is indexed. Nothing is read until a prompt hits: the restore path loads the
 * hit's entries into host-store slots (checksum verified; a mismatch drops the entry and the
 * request re-prefills from there) and then restores them as any parked entry (the prefix-hit
 * ToDevice path), and loads the deepest saved snapshot on the chain into the snapshot store. The
 * file is unlinked as soon as it is adopted and kept open, so its pages go with the process
 * whatever way it ends; an entry's range is punched out of a tmpfs file once loaded.
 *
 * Where: a tmpfs directory (--mem-kv-save-dir, under /dev/shm) when host RAM available beyond
 * --mem-host-reserve-mib and the --mem-kv-save-shm-cap-mib cap cover the estimate; otherwise
 * <--mem-spill-dir>/kv on disk (O_DIRECT where it works), within the disk's free space beyond
 * --mem-disk-reserve-gib; if neither will take everything, as much as fits.
 *
 * Format (little-endian, version 1):
 *   [0, 4096)        FileHeader: magic, version, served name, weights lineage, a hash and a
 *                    description of the KV layout, counts, the index's place and checksum, the
 *                    header's own checksum; room reserved for Stage 7's spill files.
 *   [4096, data_end) records, each 4096-aligned and padded: an entry's slot bytes, a snapshot's.
 *   [index_off, ..)  the index: an EntryRec plus the entry's token ids for every entry, most
 *                    recently used first and every parent before its children; then a SnapRec for
 *                    every snapshot. Each record carries its data's offset, length and checksum.
 * The file is written under a temporary name and renamed when complete.
 *
 * Threads: the save runs on the main thread after the step loop has stopped; adoption runs before
 * the server starts; loads run on the loop thread under the scheduler's lock. Counters are read by
 * HTTP threads under a mutex. */
#pragma once
#include "mem/prefix.h"
#include "rad_core.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace rad::mp {

/* ------------------------------------------------------------------ checksum */
/* FNV-1a 64 over 64-bit words in four lanes (about 8 GB/s here, against 1 GB/s byte-wise), folded
 * with the length; a tail shorter than a word is folded byte by byte. */
uint64_t kvsave_sum(const void* p, size_t n);
/* kvsave_sum in pieces, for hashing data while it is still in cache from a copy: update() with
 * consecutive pieces, each a multiple of 32 bytes but the last, then finish() gives
 * kvsave_sum(the whole, its length). */
class KvSum {
public:
    void update(const void* p, size_t n);
    uint64_t finish() const;
private:
    uint64_t h_[4] = { 0xcbf29ce484222325ull, 0x84222325cbf29ce4ull,
                       0x9ce484222325cbf2ull, 0x2325cbf29ce48422ull };
    uint64_t n_ = 0;
    unsigned char tail_[32] = {};
    uint32_t tail_n_ = 0;
};

/* ------------------------------------------------------------------ identity */
/* What a save must match to be adopted. `layout` is a description of everything that decides what
 * a slot's bytes mean (the KV groups' geometry and dtype, the slot layout, block size, snapshot
 * layout, ranks, the plugin, the control vector); its hash is compared, and the text is logged on a
 * mismatch. */
struct SaveIdentity {
    std::string served;          /* --served-model-name, or the model path */
    std::string lineage;         /* the weights: container path, size and mtime, tp */
    std::string layout;          /* see above */
    int64_t     entry_bytes = 0; /* one prefix-cache entry's host slot */
    int64_t     block_tokens = 0;
    int64_t     snapshot_bytes = 0;  /* one snapshot-store slot; 0 for a model without */
    uint64_t    layout_hash() const;
};

/* Everything in an engine's configuration that changes the numbers a KV entry holds for the same
 * tokens: part of SaveIdentity::layout (Engine::mem_kv_identity), so a save made under another
 * setting is refused instead of adopted. */
std::string kv_numerics_key(const Config& cfg);

/* The file name's prefix for a served name: [A-Za-z0-9._-] kept, others '_', plus '.'. */
std::string kvsave_prefix(const std::string& served);

/* ------------------------------------------------------------------ records */
struct SavedEntryMeta {
    BlockHash key, parent;
    uint64_t  age_ns = 0;        /* unused for this long when the file was written */
    uint32_t  depth = 0;
    uint64_t  off = 0, bytes = 0, sum = 0;
    std::vector<int32_t> tokens;
};
struct SavedSnapMeta {
    BlockHash key;
    int64_t   pos = 0;
    uint64_t  age_ns = 0;
    uint64_t  off = 0, bytes = 0, sum = 0;
};

/* ------------------------------------------------------------------ the manager's chunks */
/* A save laid across radiance manager's host-RAM chunks (core/manager_protocol.h,
 * docs/MANAGER.md §7): logical offset L is chunk L / chunk_bytes at L % chunk_bytes. Owns its
 * descriptors (closed by the destructor; the manager keeps its own). */
class ChunkList {
public:
    ChunkList(std::vector<int> fds, uint64_t chunk_bytes) : fds_(std::move(fds)), bytes_(chunk_bytes) {}
    ~ChunkList();
    ChunkList(const ChunkList&) = delete;
    ChunkList& operator=(const ChunkList&) = delete;
    uint64_t capacity() const { return (uint64_t)fds_.size() * bytes_; }
    size_t   count() const { return fds_.size(); }
    uint64_t chunk_bytes() const { return bytes_; }
    int      fd(size_t i) const { return fds_[i]; }
    /* False past the capacity or on a failed call. */
    bool write(const void* p, uint64_t n, uint64_t off) const;
    bool read(void* p, uint64_t n, uint64_t off) const;
    /* Gives the range's pages back (a hole in each chunk it covers). */
    void punch(uint64_t off, uint64_t n) const;
    /* The ranges of [0, capacity) that hold data (not punched), in logical offsets, sorted and
     * merged across chunk borders; one SEEK_DATA/SEEK_HOLE walk a chunk. False: a chunk's file
     * system cannot tell (then everything counts as data). */
    bool data_extents(std::vector<std::pair<uint64_t, uint64_t>>* out) const;

private:
    std::vector<int> fds_;
    uint64_t bytes_ = 0;
};

/* ------------------------------------------------------------------ writing */
class SaveWriter {
public:
    ~SaveWriter();
    /* A temporary file in `dir` (created if missing) for `final_name`. `disk`: try O_DIRECT. */
    bool open(const std::string& dir, const std::string& final_name, bool disk, std::string* why);
    /* Into radiance manager's chunks instead (docs/MANAGER.md §7): the old header is zeroed
     * first (chunks are reused), records are written straight from the caller's memory (no
     * staging copy), the header last, nothing is renamed, and the capacity bounds the save.
     * `label` names it in logs. */
    bool open_chunks(std::shared_ptr<ChunkList> chunks, const std::string& label, std::string* why);
    /* Appends one record, 4096-aligned and padded; `*off` and `*sum` say where and what. Into
     * chunks the write runs on a writer thread while the caller checksums the next record, so
     * `data` must stay valid until drain() (or finish()) returns.
     * With `known`, `*sum` already holds the record's kvsave_sum (checked as it was read back from
     * an earlier save) and is not computed again: the same file, one pass over the data fewer. */
    bool add(const void* data, uint64_t bytes, uint64_t* off, uint64_t* sum, bool known = false);
    /* Waits until every record handed to add() is written; false if a write failed. Call before
     * the memory behind those records is reused or freed. */
    bool drain();
    /* Records handed to add() so far, and a wait until the first `n` of them are written (false
     * if a write failed): a fence finer than drain(), so the caller frees one batch's memory while
     * the next batch is still being written. */
    uint64_t queued() const { return queued_; }
    bool wait_written(uint64_t n);
    /* Where the time went (ns): checksums on the caller's thread, writes on the writer's, and the
     * caller's waits for the writer. */
    struct Timing { uint64_t sum_ns = 0, write_ns = 0, wait_ns = 0; };
    Timing timing() const { return timing_; }
    /* Bytes the file holds so far, padding included. */
    uint64_t size() const { return pos_ + fill_; }
    /* Writes the index and the header, syncs a disk file, and renames it into place. */
    bool finish(const SaveIdentity& id, const std::vector<SavedEntryMeta>& entries,
                const std::vector<SavedSnapMeta>& snaps, std::string* why);
    /* Removes the temporary file. */
    void abort();
    const std::string& path() const { return final_; }
    bool direct() const { return direct_; }
    bool to_chunks() const { return chunks_ != nullptr; }

private:
    bool flush(bool all);
    bool put(const void* p, uint64_t n);
    bool put_at(const void* p, uint64_t n, uint64_t off);
    void stop_writer();
    std::shared_ptr<ChunkList> chunks_;
    /* The writer thread (chunks only): jobs in order, at most kWriterDepth queued. */
    struct Job { const void* p; uint64_t n, off; };
    std::thread writer_;
    std::mutex wmu_;
    std::condition_variable wcv_;
    std::deque<Job> jobs_;
    bool writer_busy_ = false, writer_stop_ = false, writer_failed_ = false;
    uint64_t queued_ = 0, written_ = 0;   /* records handed to the writer, and written */
    Timing timing_;
    int         fd_ = -1;
    bool        direct_ = false, disk_ = false;
    std::string tmp_, final_;
    char*       buf_ = nullptr;        /* 4096-aligned staging */
    uint64_t    cap_ = 0, fill_ = 0;   /* staging bytes */
    uint64_t    pos_ = 0;              /* file offset of buf_[0] */
};

/* ------------------------------------------------------------------ reading */
class SavedFile {
public:
    ~SavedFile();
    /* Opens and checks a save against `want`. On a mismatch (another served name, other weights,
     * another layout) or a damaged header or index, returns null with `*mismatch` true (the caller
     * deletes the file) and `*why` saying what differed. */
    static std::unique_ptr<SavedFile> open(const std::string& path, const SaveIdentity& want,
                                           std::vector<SavedEntryMeta>* entries,
                                           std::vector<SavedSnapMeta>* snaps, bool* mismatch,
                                           std::string* why);
    /* The same from radiance manager's chunks (the hot cache): nothing is unlinked; a mismatch is
     * reported, never deleted (the manager owns the chunks); a loaded record's pages are punched
     * out of its chunks. */
    static std::unique_ptr<SavedFile> open_chunks(std::shared_ptr<ChunkList> chunks, const std::string& label,
                                                  const SaveIdentity& want, std::vector<SavedEntryMeta>* entries,
                                                  std::vector<SavedSnapMeta>* snaps, bool* mismatch,
                                                  std::string* why);
    /* Reads one record into `dst` and checks it. False on a short read or a checksum mismatch. */
    bool read(uint64_t off, uint64_t bytes, uint64_t sum, void* dst, std::string* why);
    /* A tmpfs file gives a loaded record's pages back (a hole); no-op on disk. */
    void release(uint64_t off, uint64_t bytes);
    /* open() and open_chunks() leave out of their lists every record an earlier reader released
     * (a hole: one walk over the file's data extents, not a query a record, which on tmpfs walked
     * to the end of the file each time and made a 3.9 GiB adopt take 43 s), and the entries below
     * it on its chain, and count them here: a save its reader used and never replaced is not a
     * complete save. */
    int64_t consumed_entries() const { return consumed_entries_; }
    int64_t consumed_snaps() const { return consumed_snaps_; }
    const std::string& path() const { return path_; }
    bool     shm() const { return shm_; }
    uint64_t created_unix_ns() const { return created_ns_; }
    uint64_t file_bytes() const { return file_bytes_; }
    void     unlink_now();

private:
    static std::unique_ptr<SavedFile> open_open(std::unique_ptr<SavedFile> f, const SaveIdentity& want,
                                                std::vector<SavedEntryMeta>* entries,
                                                std::vector<SavedSnapMeta>* snaps, bool* mismatch,
                                                std::string* why);
    bool        get_at(void* p, uint64_t n, uint64_t off) const;
    std::shared_ptr<ChunkList> chunks_;
    int         fd_ = -1, dfd_ = -1;   /* buffered, and O_DIRECT for a disk file */
    std::string path_;
    bool        shm_ = false, linked_ = true;
    uint64_t    created_ns_ = 0, file_bytes_ = 0;
    int64_t     consumed_entries_ = 0, consumed_snaps_ = 0;
public:
    /* Where open() spent its time, for the adopt line. */
    struct OpenTimes { double header_ms = 0, index_ms = 0, parse_ms = 0, holes_ms = 0; };
    const OpenTimes& open_times() const { return times_; }
private:
    OpenTimes   times_;
    char*       bounce_ = nullptr;     /* O_DIRECT reads */
    uint64_t    bounce_cap_ = 0;
};

/* Every save of `served` in `dir`, newest first (by the time in the name). */
std::vector<std::string> kvsave_files(const std::string& dir, const std::string& served);

/* Housekeeping for one directory: removes temporary files whose writer is gone, saves older than
 * `max_age_s` (0: no limit) of any model. Returns how many files went; `bytes` adds their size. */
int kvsave_prune(const std::string& dir, int64_t max_age_s, int64_t* bytes = nullptr);

/* Bytes the save files in `dir` take (every model's), for the tmpfs cap. */
int64_t kvsave_dir_bytes(const std::string& dir);

/* ------------------------------------------------------------------ an engine's adopted saves */
class SavedKv {
public:
    struct Ref {
        int32_t  file = -1;
        uint64_t off = 0, bytes = 0, sum = 0;
    };
    struct Snap {
        Ref      ref;
        int64_t  pos = 0;
        uint64_t used_ns = 0;    /* the engine's monotonic clock */
    };

    int32_t add_file(std::unique_ptr<SavedFile> f);
    void    add_entry(const BlockHash& key, const Ref& r);
    void    add_snap(const BlockHash& key, const Snap& s);
    bool    entry(const BlockHash& key, Ref* out) const;
    bool    snap(const BlockHash& key, Snap* out) const;
    const std::unordered_map<BlockHash, Snap, BlockHashHash>& snaps() const { return snaps_; }
    /* Reads the record into `dst`, verifying it. */
    bool    read(const Ref& r, void* dst, std::string* why);
    /* The record is no longer needed (loaded, or its entry went): forget it and give a tmpfs
     * file's pages back. */
    void    release_entry(const BlockHash& key);
    void    release_snap(const BlockHash& key);
    /* Snapshots no lookup can resume from any more: unused since `cutoff_ns` (the TTL). */
    int64_t expire_snaps(uint64_t cutoff_ns);
    bool    empty() const { return entries_.empty() && snaps_.empty(); }
    int64_t entries_held() const { return (int64_t)entries_.size(); }
    int64_t snaps_held() const { return (int64_t)snaps_.size(); }
    /* Bytes still held by unread records. */
    int64_t bytes_held() const;

    /* ---- counters, for /admin/mem (any thread) */
    struct Stats {
        /* the last save this process wrote (at exit: only its log line sees it) and adoption */
        int64_t adopted_entries = 0, adopted_snaps = 0, adopted_bytes = 0, adopted_conversations = 0;
        double  adopt_ms = 0, saved_age_s = 0;
        std::string adopted_from, adopted_tier;
        int64_t rejected_files = 0, pruned_files = 0, pruned_bytes = 0;
        int64_t loaded_entries = 0, loaded_bytes = 0, loaded_snaps = 0, loaded_snap_bytes = 0;
        int64_t load_calls = 0;
        double  load_ms = 0;
        int64_t corrupt_entries = 0, corrupt_snaps = 0, load_refused = 0;
        int64_t requests_restored = 0;
        std::string last_error;
    };
    Stats stats() const { std::lock_guard<std::mutex> lk(mu_); return st_; }
    template <class F> void update(F&& f) { std::lock_guard<std::mutex> lk(mu_); f(st_); }
    nlohmann::ordered_json report() const;

private:
    std::vector<std::unique_ptr<SavedFile>> files_;
    std::unordered_map<BlockHash, Ref, BlockHashHash> entries_;
    std::unordered_map<BlockHash, Snap, BlockHashHash> snaps_;
    /* The maps' sizes for the report, which an HTTP thread reads while the loop changes them. */
    std::atomic<int64_t> held_entries_{0}, held_snaps_{0};
    mutable std::mutex mu_;
    Stats st_;
};

/* ------------------------------------------------------------------ options */
struct SaveOptions {
    int64_t     budget_ms = 8000;              /* --mem-kv-save-budget-ms */
    std::string shm_dir;                       /* --mem-kv-save-dir */
    int64_t     shm_cap_bytes = 0;             /* --mem-kv-save-shm-cap-mib */
    std::string disk_dir;                      /* <--mem-spill-dir>/kv; empty: no disk */
    int64_t     host_reserve_bytes = 0;        /* --mem-host-reserve-mib */
    int64_t     disk_reserve_bytes = 0;        /* --mem-disk-reserve-gib */
    int64_t     max_age_s = 0;                 /* --mem-kv-save-max-age-s */
    /* Host RAM available now, bytes (null: available_host_ram()); for tests. */
    std::function<int64_t()> host_available;
    /* radiance manager's hot cache (docs/MANAGER.md §7). `ask_chunks` (null: no manager) asks it
     * for room for `bytes` and returns chunks, or null for none (no room, no answer): then the
     * directories. `adopt` holds the last save's chunks (null: none). */
    std::function<std::shared_ptr<ChunkList>(int64_t bytes)> ask_chunks;
    std::shared_ptr<ChunkList> adopt;
};

/* What a save did, for its log line and the tests. */
struct SaveResult {
    bool        written = false;
    std::string path, tier;          /* "shm", "disk" or "memfd" */
    int64_t     entries = 0, snaps = 0, conversations = 0, tokens = 0;
    int64_t     bytes = 0;           /* the file */
    int64_t     candidates = 0, snap_candidates = 0;
    int64_t     copied = 0;          /* entries copied VRAM -> host for it */
    int64_t     skipped = 0;         /* entries left out (no slot, unreachable, unreadable) */
    bool        budget_hit = false, bytes_hit = false;
    double      ms = 0;
    std::string why;                 /* when not written */
};

}  /* namespace rad::mp */
