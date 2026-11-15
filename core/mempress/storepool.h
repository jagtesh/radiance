/* storepool.h -- the host store's segments on radiance manager's pool (docs/MANAGER.md §12, phase 3d;
 * --mem-host-store-pool).
 *
 * The pin backend HostStore::Options takes (pin / unpin): a segment is a slice of a pool chunk the
 * manager gives (ASK <id> store, one chunk at a time), mapped and registered with the card by
 * rad_dev_map_file. The chunks are memfds the manager pre-faulted, so pinning one costs about a third
 * of pinning private memory, and host RAM has one accountant: the pool. A chunk wholly free again goes
 * back at once (GIVE store, the descriptor attached), and a RECLAIM store gives back every chunk the
 * store's idle segments free (HostStore::trim_idle). A segment larger than a chunk, or one the
 * manager has no room for, is pinned the ordinary way by the caller (pin returns null).
 *
 * Thread-safe: one mutex. HostStore calls in under its own lock; the reclaim comes on the link's
 * thread. */
#pragma once
#include "mempress/kvsave.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace rad::mp {

class StorePool {
public:
    struct Ops {
        /* One chunk of the pool for `bytes` (at most a chunk), or null. */
        std::function<std::shared_ptr<ChunkList>(int64_t bytes)> ask;
        /* Hands a chunk's descriptor back to the manager. */
        std::function<bool(int fd)> give;
        /* Maps [off, off + bytes) of the memfd pinned for the card; null on failure. */
        std::function<void*(int fd, int64_t off, int64_t bytes)> map;
        std::function<void(void* p)> unmap;
    };
    explicit StorePool(Ops ops) : ops_(std::move(ops)) {}
    ~StorePool();

    /* A slice of `bytes` (rounded up to 2 MiB) of a pool chunk, mapped; null when it does not fit a
     * chunk or the manager gives none. */
    void* pin(int64_t bytes);
    /* False when `p` is not one of this pool's (the caller unpins it the ordinary way). */
    bool  unpin(void* p);

    int64_t chunks() const;
    int64_t mapped_bytes() const;
    int64_t given_back() const { std::lock_guard<std::mutex> lk(mu_); return given_; }

private:
    struct Chunk {
        std::shared_ptr<ChunkList> list;   /* one chunk; closes its descriptor when dropped */
        int64_t bytes = 0;
        std::map<int64_t, int64_t> used;   /* offset -> length, mapped slices */
    };
    struct Slice { Chunk* c; int64_t off; int64_t len; };
    /* Under mu_: the first gap of `len` in `c`, or -1. */
    static int64_t fit(const Chunk& c, int64_t len);

    Ops ops_;
    mutable std::mutex mu_;
    std::vector<std::unique_ptr<Chunk>> chunks_;
    std::map<void*, Slice> slices_;
    int64_t given_ = 0;
};

}  /* namespace rad::mp */
