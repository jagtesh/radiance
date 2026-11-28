/* hoststore.cpp -- see hoststore.h. */
#include "mempress/hoststore.h"
#include "mempress/hostbudget.h"

#include "rad_internal.h"

#include <algorithm>

namespace rad::mp {

namespace {
constexpr int kPinned = 1;   /* RAD_MEM_HOST_PINNED (abi/rad_device.h) */
}

HostStore& host_store() {
    static HostStore s;
    return s;
}

/* ------------------------------------------------------------------ SlotPool */

SlotPool::SlotPool(HostStore* store, std::string name, int64_t slot_bytes)
    : store_(store), name_(std::move(name)), slot_bytes_(slot_bytes) {
    const int64_t seg = std::max<int64_t>(store->opt_.segment_bytes, 1);
    per_seg_ = std::max<int64_t>(1, seg / slot_bytes_);
    seg_bytes_ = per_seg_ * slot_bytes_;
    tag_ = "host store: " + name_;
}

SlotPool::~SlotPool() {
    if (!store_) return;
    std::lock_guard<std::mutex> lk(store_->mu_);
    for (auto& s : segs_) {
        if (!s) continue;
        store_->do_unpin(s->base, seg_bytes_);
        s.reset();
    }
    store_->detach(this);
}

int64_t SlotPool::take_run(int64_t si, int64_t from, int32_t want) {
    Seg& s = *segs_[(size_t)si];
    int64_t n = 0;
    while (n < want && from + n < per_seg_ && !is_used(s, from + n)) {
        s.bits[(size_t)((from + n) >> 6)] |= 1ull << ((from + n) & 63);
        ++n;
    }
    s.used += n;
    s.free_since_ns = 0;
    used_ += n;
    const int64_t next = si * per_seg_ + from + n;
    const int64_t end = (int64_t)segs_.size() * per_seg_;
    cursor_ = next >= end ? 0 : next;
    return n;
}

int32_t SlotPool::alloc_run(int32_t want, int32_t* got) {
    return alloc_run(want, got, true);
}

int32_t SlotPool::alloc_run(int32_t want, int32_t* got, bool grow) {
    *got = 0;
    if (want <= 0 || slot_bytes_ <= 0 || !store_) return -1;
    std::lock_guard<std::mutex> lk(store_->mu_);
    /* The first free slot at or after the cursor among pinned segments, wrapping once. A full
     * segment is skipped in one compare, a full word of a segment in another. */
    const int64_t nseg = (int64_t)segs_.size();
    const int64_t total = nseg * per_seg_;
    for (int pass = 0; pass < 2 && total > 0; ++pass) {
        const int64_t lo = pass == 0 ? cursor_ : 0;
        const int64_t hi = pass == 0 ? total : cursor_;
        for (int64_t id = lo; id < hi;) {
            const int64_t si = id / per_seg_;
            const Seg* s = segs_[(size_t)si].get();
            if (!s || s->used >= per_seg_) { id = (si + 1) * per_seg_; continue; }
            const int64_t i = id - si * per_seg_;
            if ((i & 63) == 0 && s->bits[(size_t)(i >> 6)] == ~0ull) { id += std::min<int64_t>(64, per_seg_ - i); continue; }
            if (!is_used(*s, i)) {
                const int64_t n = take_run(si, i, want);
                *got = (int32_t)n;
                return (int32_t)id;
            }
            ++id;
        }
    }
    if (!grow) return -1;
    /* Nothing free pinned: pin a segment, at the lowest unused index. */
    if (!store_->may_pin(seg_bytes_)) {
        /* H1: give back every wholly free segment of every class, then try once more. */
        if (store_->trim_locked() <= 0 || !store_->may_pin(seg_bytes_)) { ++refused_; ++store_->refused_; return -1; }
    }
    void* base = store_->do_pin(tag_, seg_bytes_);
    if (!base) { ++refused_; ++store_->refused_; return -1; }
    int64_t si = 0;
    while (si < (int64_t)segs_.size() && segs_[(size_t)si]) ++si;
    if (si == (int64_t)segs_.size()) segs_.emplace_back();
    auto seg = std::make_unique<Seg>();
    seg->base = base;
    seg->bits.assign((size_t)((per_seg_ + 63) / 64), 0ull);
    segs_[(size_t)si] = std::move(seg);
    ++pinned_segs_;
    const int64_t n = take_run(si, 0, want);
    *got = (int32_t)n;
    return (int32_t)(si * per_seg_);
}

void SlotPool::free(int32_t slot) {
    if (slot < 0 || !store_) return;
    std::lock_guard<std::mutex> lk(store_->mu_);
    const int64_t si = slot / per_seg_, i = slot - si * per_seg_;
    if (si >= (int64_t)segs_.size() || !segs_[(size_t)si]) return;
    Seg& s = *segs_[(size_t)si];
    /* A double free is ignored, so the counts stay right (HostArena's rule). */
    if (!is_used(s, i)) return;
    s.bits[(size_t)(i >> 6)] &= ~(1ull << (i & 63));
    --s.used;
    --used_;
    if (s.used == 0) s.free_since_ns = std::max<uint64_t>(store_->now_ns(), 1);
}

bool SlotPool::in_use(int32_t slot) const {
    if (slot < 0 || !store_) return false;
    std::lock_guard<std::mutex> lk(store_->mu_);
    const int64_t si = slot / per_seg_, i = slot - si * per_seg_;
    if (si >= (int64_t)segs_.size() || !segs_[(size_t)si]) return false;
    return is_used(*segs_[(size_t)si], i);
}

void* SlotPool::at(int32_t slot) const {
    if (slot < 0 || !store_) return nullptr;
    std::lock_guard<std::mutex> lk(store_->mu_);
    const int64_t si = slot / per_seg_, i = slot - si * per_seg_;
    if (si >= (int64_t)segs_.size() || !segs_[(size_t)si]) return nullptr;
    return (char*)segs_[(size_t)si]->base + i * slot_bytes_;
}

int64_t SlotPool::used_slots() const {
    if (!store_) return 0;
    std::lock_guard<std::mutex> lk(store_->mu_);
    return used_;
}

int64_t SlotPool::pinned_slots() const {
    if (!store_) return 0;
    std::lock_guard<std::mutex> lk(store_->mu_);
    return pinned_segs_ * per_seg_;
}

int64_t SlotPool::pinned_bytes() const {
    if (!store_) return 0;
    std::lock_guard<std::mutex> lk(store_->mu_);
    return pinned_segs_ * seg_bytes_;
}

int64_t SlotPool::refusals() const {
    if (!store_) return 0;
    std::lock_guard<std::mutex> lk(store_->mu_);
    return refused_;
}

int64_t SlotPool::capacity() const {
    if (!store_ || slot_bytes_ <= 0) return 0;
    std::lock_guard<std::mutex> lk(store_->mu_);
    int64_t more = INT64_MAX;
    const HostStore::Options& o = store_->opt_;
    if (o.cap_bytes >= 0) more = std::max<int64_t>(0, o.cap_bytes - store_->pinned_);
    if (o.room) more = std::min(more, std::max<int64_t>(0, o.room()));
    /* Wholly free segments of other classes count: a pin would trim them first. */
    int64_t idle = 0;
    for (const SlotPool* p : store_->pools_) {
        if (p == this) continue;
        for (const auto& s : p->segs_) if (s && s->used == 0) idle += p->seg_bytes_;
    }
    if (more != INT64_MAX) more += idle;
    const int64_t segs = more == INT64_MAX ? (int64_t)1 << 20 : more / seg_bytes_;
    return pinned_segs_ * per_seg_ + segs * per_seg_;
}

int SlotPool::unpin_idle(uint64_t now_ns, uint64_t idle_ns, bool all) {
    int n = 0;
    for (auto& s : segs_) {
        if (!s || s->used != 0) continue;
        if (!all && (s->free_since_ns == 0 || now_ns < s->free_since_ns + idle_ns)) continue;
        store_->do_unpin(s->base, seg_bytes_);
        s.reset();
        --pinned_segs_;
        ++n;
    }
    /* Trailing empty indices go, so the id space shrinks back. */
    while (!segs_.empty() && !segs_.back()) segs_.pop_back();
    const int64_t end = (int64_t)segs_.size() * per_seg_;
    if (cursor_ >= end) cursor_ = 0;
    return n;
}

/* ------------------------------------------------------------------ HostStore */

HostStore::~HostStore() {
    std::lock_guard<std::mutex> lk(mu_);
    /* Pools outliving their store keep no pointer to it. */
    for (SlotPool* p : pools_) p->store_ = nullptr;
    pools_.clear();
}

void HostStore::configure(Options o) {
    std::lock_guard<std::mutex> lk(mu_);
    opt_ = std::move(o);
}

std::unique_ptr<SlotPool> HostStore::open(const std::string& name, int64_t slot_bytes) {
    if (slot_bytes <= 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    std::unique_ptr<SlotPool> p(new SlotPool(this, name, slot_bytes));
    pools_.push_back(p.get());
    return p;
}

void HostStore::detach(SlotPool* p) {
    pools_.erase(std::remove(pools_.begin(), pools_.end(), p), pools_.end());
}

uint64_t HostStore::now_ns() const { return opt_.now ? opt_.now() : rad_mono_ns(); }

bool HostStore::may_pin(int64_t bytes) {
    if (opt_.cap_bytes >= 0 && pinned_ + bytes > opt_.cap_bytes) return false;
    if (opt_.room && opt_.room() < bytes) return false;
    return true;
}

void* HostStore::do_pin(const std::string& tag, int64_t bytes) {
    void* p = opt_.pin ? opt_.pin(tag.c_str(), bytes)
                       : mp::pin(tag.c_str(), bytes, kPinned, PinUse::Elastic);
    if (!p) return nullptr;
    pinned_ += bytes;
    pinned_total_ += bytes;
    ++pins_;
    return p;
}

void HostStore::do_unpin(void* p, int64_t bytes) {
    if (!p) return;
    if (opt_.unpin) opt_.unpin(p);
    else mp::unpin(p, kPinned);
    pinned_ -= bytes;
    ++unpins_;
}

int64_t HostStore::trim_locked() {
    const int64_t before = pinned_;
    const uint64_t now = now_ns();
    for (SlotPool* p : pools_) (void)p->unpin_idle(now, 0, /*all=*/true);
    const int64_t freed = before - pinned_;
    if (freed > 0) ++trims_;
    return freed;
}

int HostStore::tick() {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t now = now_ns();
    const uint64_t idle = (uint64_t)std::max<int64_t>(opt_.idle_ms, 0) * 1000000ull;
    int n = 0;
    for (SlotPool* p : pools_) n += p->unpin_idle(now, idle, /*all=*/false);
    return n;
}

int64_t HostStore::trim_idle() {
    std::lock_guard<std::mutex> lk(mu_);
    return trim_locked();
}

int64_t HostStore::try_trim_idle() {
    std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
    return lk.owns_lock() ? trim_locked() : 0;
}

int64_t HostStore::pinned_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pinned_;
}

HostStore::Stats HostStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s;
    s.pinned_bytes = pinned_;
    s.pins = pins_;
    s.unpins = unpins_;
    s.pinned_total = pinned_total_;
    s.refusals = refused_;
    s.trims = trims_;
    for (const SlotPool* p : pools_) {
        ClassStats c;
        c.name = p->name_;
        c.slot_bytes = p->slot_bytes_;
        c.used_slots = p->used_;
        c.used_bytes = p->used_ * p->slot_bytes_;
        c.pinned_bytes = p->pinned_segs_ * p->seg_bytes_;
        c.segments = p->pinned_segs_;
        c.refusals = p->refused_;
        s.used_bytes += c.used_bytes;
        s.segments += c.segments;
        s.classes.push_back(std::move(c));
    }
    return s;
}

}  /* namespace rad::mp */
