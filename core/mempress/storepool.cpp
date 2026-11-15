/* storepool.cpp -- see storepool.h. */
#include "mempress/storepool.h"

namespace rad::mp {

namespace {
constexpr int64_t kAlign = 2ll << 20;
}

StorePool::~StorePool() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& [p, s] : slices_)
        if (ops_.unmap) ops_.unmap(p);
    slices_.clear();
    chunks_.clear();
}

int64_t StorePool::fit(const Chunk& c, int64_t len) {
    int64_t at = 0;
    for (const auto& [o, n] : c.used) {
        if (o - at >= len) return at;
        at = o + n;
    }
    return c.bytes - at >= len ? at : -1;
}

void* StorePool::pin(int64_t bytes) {
    if (bytes <= 0 || !ops_.ask || !ops_.map) return nullptr;
    const int64_t len = (bytes + kAlign - 1) / kAlign * kAlign;
    std::lock_guard<std::mutex> lk(mu_);
    Chunk* c = nullptr;
    int64_t off = -1;
    for (auto& ch : chunks_)
        if ((off = fit(*ch, len)) >= 0) { c = ch.get(); break; }
    if (!c) {
        std::shared_ptr<ChunkList> got = ops_.ask(len);
        if (!got || got->count() != 1 || (int64_t)got->chunk_bytes() < len) return nullptr;
        auto ch = std::make_unique<Chunk>();
        ch->list = std::move(got);
        ch->bytes = (int64_t)ch->list->chunk_bytes();
        c = ch.get();
        chunks_.push_back(std::move(ch));
        off = 0;
    }
    void* p = ops_.map(c->list->fd(0), off, len);
    if (!p) {
        if (c->used.empty()) {
            /* A chunk that never held a slice: straight back. */
            if (ops_.give) (void)ops_.give(c->list->fd(0));
            for (auto it = chunks_.begin(); it != chunks_.end(); ++it)
                if (it->get() == c) { chunks_.erase(it); break; }
        }
        return nullptr;
    }
    c->used[off] = len;
    slices_[p] = Slice{ c, off, len };
    return p;
}

bool StorePool::unpin(void* p) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slices_.find(p);
    if (it == slices_.end()) return false;
    Chunk* c = it->second.c;
    if (ops_.unmap) ops_.unmap(p);
    c->used.erase(it->second.off);
    slices_.erase(it);
    if (c->used.empty()) {
        /* Unmapped and unregistered first; then the manager has it back and the descriptor closes. */
        if (ops_.give && ops_.give(c->list->fd(0))) given_ += c->bytes;
        for (auto ci = chunks_.begin(); ci != chunks_.end(); ++ci)
            if (ci->get() == c) { chunks_.erase(ci); break; }
    }
    return true;
}

int64_t StorePool::chunks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return (int64_t)chunks_.size();
}

int64_t StorePool::mapped_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t b = 0;
    for (const auto& [p, s] : slices_) b += s.len;
    return b;
}

}  /* namespace rad::mp */
