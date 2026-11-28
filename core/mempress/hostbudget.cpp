/* hostbudget.cpp -- see hostbudget.h. */
#include "mempress/hostbudget.h"

#include "rad_device.h"

#include <algorithm>
#include <map>
#include <tuple>

namespace rad::mp {

namespace {
bool pinned_kind(int kind) { return kind == RAD_MEM_HOST_PINNED || kind == RAD_MEM_HOST_MAPPED; }
}

const char* name(PinUse u) { return u == PinUse::Floor ? "floor" : "elastic"; }

HostBudget::HostBudget()
    : alloc_([](int64_t bytes, int kind) { return rad_dev_alloc(bytes, kind); }),
      free_([](void* p, int kind) { rad_dev_free(p, kind); }) {}

HostBudget::HostBudget(AllocFn a, FreeFn f) : alloc_(std::move(a)), free_(std::move(f)) {}

void HostBudget::note(void* p, Rec r) {
    std::lock_guard<std::mutex> lk(mu_);
    pinned_ += r.bytes;
    if (r.use == PinUse::Floor) floor_ += r.bytes;
    peak_ = std::max(peak_, pinned_);
    live_[p] = std::move(r);
}

void HostBudget::set_claim(Claim f, int64_t min_bytes) {
    std::lock_guard<std::mutex> lk(claim_mu_);
    claim_ = std::move(f);
    claim_min_ = min_bytes;
    small_lease_.reset();
    small_room_ = 0;
}

bool HostBudget::reserve(int64_t bytes, const char* tag, Lease& lease) {
    std::unique_lock<std::mutex> lk(claim_mu_);
    if (!claim_ || bytes <= 0) return true;
    if (bytes >= claim_min_) {
        auto claim = claim_;
        lk.unlock();
        lease = claim(bytes, tag);
        return bool(lease);
    }
    /* Several small pins share one reservation. The manager counts the entire grant until
     * all its allocations have finished and the unused allowance has been consumed. */
    if (bytes > small_room_) {
        const int64_t batch = claim_min_;
        auto claim = claim_;
        small_room_ = 0;
        small_lease_.reset();
        lk.unlock();
        auto fresh = claim(batch, tag);
        lk.lock();
        /* Another rank may have obtained an allowance while this one waited. An unused
         * fresh lease is returned here; a declined claim may still use that shared room. */
        if (bytes > small_room_) {
            if (!fresh) return false;
            small_lease_ = std::move(fresh);
            small_room_ = batch;
        }
    }
    small_room_ -= bytes;
    lease = small_lease_;
    if (small_room_ == 0) small_lease_.reset();
    return true;
}

void* HostBudget::pin(const char* tag, int64_t bytes, int kind, PinUse use) {
    Lease lease;
    if (pinned_kind(kind) &&
        (HostAllocationDeadline::wait_ms(1) == 0 || !reserve(bytes, tag, lease) ||
         HostAllocationDeadline::wait_ms(1) == 0)) return nullptr;
    void* p = alloc_(bytes, kind);
    if (p && pinned_kind(kind) && bytes > 0) note(p, Rec{tag ? tag : "untagged", kind, use, bytes, false});
    return p;
}

void HostBudget::adopt(const char* tag, void* p, int64_t bytes, int kind, PinUse use, bool file) {
    if (p && pinned_kind(kind) && bytes > 0) note(p, Rec{tag ? tag : "untagged", kind, use, bytes, file});
}

void HostBudget::unpin(void* p, int kind) {
    if (!p) return;
    if (pinned_kind(kind)) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(p);
        if (it == live_.end()) ++untracked_;
        else {
            pinned_ -= it->second.bytes;
            if (it->second.use == PinUse::Floor) floor_ -= it->second.bytes;
            live_.erase(it);
        }
    }
    free_(p, kind);
}

int64_t HostBudget::pinned() const { std::lock_guard<std::mutex> lk(mu_); return pinned_; }
int64_t HostBudget::floor() const { std::lock_guard<std::mutex> lk(mu_); return floor_; }
int64_t HostBudget::peak() const { std::lock_guard<std::mutex> lk(mu_); return peak_; }
int64_t HostBudget::untracked_frees() const { std::lock_guard<std::mutex> lk(mu_); return untracked_; }

std::vector<PinRow> HostBudget::rows() const {
    std::map<std::tuple<std::string, int, int>, PinRow> by;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& kv : live_) {
            const Rec& r = kv.second;
            PinRow& row = by[{r.tag, r.kind, (int)r.use}];
            row.tag = r.tag;
            row.kind = r.kind;
            row.use = r.use;
            row.bytes += r.bytes;
            row.count += 1;
            if (r.file) row.file_bytes += r.bytes;
        }
    }
    std::vector<PinRow> out;
    out.reserve(by.size());
    for (auto& kv : by) out.push_back(std::move(kv.second));
    std::stable_sort(out.begin(), out.end(), [](const PinRow& a, const PinRow& b) { return a.bytes > b.bytes; });
    return out;
}

HostBudget& host_budget() {
    /* Never destroyed: allocations are freed from static destructors in any order. */
    static HostBudget* b = new HostBudget();
    return *b;
}

}  /* namespace rad::mp */
