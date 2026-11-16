/* layout_cache.h -- the stored form of a model's rearranged weights, kept between loads
 * (--layout-cache).
 *
 * A container holds canonical planes and the loader rearranges them for the kernels that read
 * them (spec §4.3): a fragment order, a transposed scale plane, a widened dtype. That work is the
 * same at every load of the same container by the same code, so its result is kept: one file per
 * (container, code, declared weights), holding every staged weight's stored bytes. A later load
 * that finds the file uploads from it and neither reads those planes from the container nor
 * rearranges them. On a drive (the default) the file outlives a reboot; in a tmpfs it is also the
 * weights held in RAM, which loads faster and costs that memory.
 *
 * The file is `DIR/layout-<key>.rlc`: a header and an entry table in its first pages, then each
 * entry's bytes at a 4 KiB boundary. The key names everything the bytes depend on, so a file never
 * serves another model, another kernel library or another placement; see layout_cache_key.
 *
 * A cache must never stop a load. Every failure here is a reason string and "not cached": the
 * caller loads from the container as if the flag were off.
 *
 *   - A fill writes `<file>.tmp.<pid>` and renames it over the name when every entry is in, so a
 *     reader sees a whole file or none. Two engines filling the same key both finish; one wins.
 *   - A reader maps the file. Deleting it (eviction by another engine) does not disturb a mapping.
 *   - Before a fill, least recently used files are deleted until the new one fits under the cap
 *     and, on a drive, until it leaves kLayoutCacheDiskFree of the filesystem free. A hit touches
 *     its file. A temporary whose writer is gone is deleted.
 */
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace rad {

/* One stored weight as the key and the entry table name it. */
struct LayoutCacheEntry {
    std::string name;    /* the weight */
    int32_t     rank = 0;
    std::string form;    /* what the stored bytes are: layout tag, stored dtype, conversion */
    int64_t     bytes = 0;
};

/* FNV-1a 64, as 16 hex digits, over: the container's real path, size and mtime (to the
 * nanosecond); the same of every file in `code` (the engine binary and each loaded plugin, since a
 * kernel library may change a layout without renaming its tag); `tp`; and every entry. Empty if
 * the container or a code file cannot be stat'ed. */
std::string layout_cache_key(const std::string& container_path,
                             const std::vector<std::string>& code, int tp,
                             const std::vector<LayoutCacheEntry>& entries);

/* The key without the code: the same model, tensor parallelism and weights under any build. A
 * fill deletes the files of its own lineage once it is published (an earlier build's, which no
 * load of this build can hit), and every file of an older format, which none can read. */
std::string layout_cache_lineage(const std::string& container_path, int tp,
                                 const std::vector<LayoutCacheEntry>& entries);

class LayoutCache {
public:
    LayoutCache() = default;
    ~LayoutCache();
    LayoutCache(const LayoutCache&) = delete;
    LayoutCache& operator=(const LayoutCache&) = delete;

    /* Open DIR/layout-<key>.rlc if it holds exactly `entries`. True: entry i's stored bytes are
     * data(i) or read(i, ...). False: `why` says what was found (nothing, or a file that is not
     * this one).
     *
     * In a tmpfs the file is mapped: its pages are the memory, and data(i) is the entry. On a
     * drive it is not, since faulting a cold mapping in reads far below the drive's rate; data(i)
     * is null and read() takes [off, off + n) of the entry, any thread. With `direct`, past the
     * page cache where the filesystem allows: `dst` must then be 4 KiB aligned with room for `n`
     * rounded up to 4 KiB, and `off` a multiple of 4 KiB. */
    bool open(const std::string& dir, const std::string& key,
              const std::vector<LayoutCacheEntry>& entries, std::string* why, int64_t shared_cap = 0);
    const uint8_t* data(size_t i) const { return map_ ? map_ + offs_[i] : nullptr; }
    bool read(size_t i, int64_t off, uint8_t* dst, int64_t n, bool direct) const;

    /* Start a fill for `entries`, deleting least recently used files while the directory's cache
     * files and this one exceed `max_bytes` (0: no cap) or, on a drive, would leave less than
     * kLayoutCacheDiskFree free. False, with `why`, if it cannot be started: the file is over the
     * cap, the drive lacks the space even with every other cache file gone (for a tmpfs: the
     * machine lacks twice the file in available memory), or the temporary cannot be created. */
    bool begin(const std::string& dir, const std::string& key,
               const std::vector<LayoutCacheEntry>& entries, int64_t max_bytes, std::string* why,
               const std::string& lineage = "");
    bool filling() const { return filling_; }
    /* Entry i's stored bytes. Any thread; each entry once. A failed write fails the fill. */
    void put(size_t i, const uint8_t* src);
    /* Every entry is in: write the table and publish the file. False, with `why`, if an entry is
     * missing or a write failed; the temporary is deleted. */
    bool commit(std::string* why);

    int64_t file_bytes() const { return file_bytes_; }
    const std::string& path() const { return path_; }

private:
    void discard();

    std::string path_, tmp_;
    int         fd_ = -1, direct_fd_ = -1;
    int         budget_fd_ = -1;            /* bounded-cache reader/writer lock, released on discard */
    bool        filling_ = false;
    uint8_t*    map_ = nullptr;
    int64_t     file_bytes_ = 0;
    std::string key_, lineage_;
    std::vector<std::string> superseded_;
    std::vector<int64_t>  offs_, sizes_;
    std::vector<uint64_t> idents_, samples_;
    std::atomic<int64_t>  put_{0};
    std::atomic<bool>     failed_{false};
};

/* What a fill leaves free on a drive: a cache is never the reason a filesystem fills. */
constexpr int64_t kLayoutCacheDiskFree = (int64_t)4 << 30;

/* The default cap for a cache in a tmpfs: a quarter of the machine's memory. */
int64_t layout_cache_default_ram_cap();

}  /* namespace rad */
