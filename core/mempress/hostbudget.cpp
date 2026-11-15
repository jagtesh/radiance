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

void HostBudget::set_claim(std::function<void(int64_t, const char*)> f, int64_t min_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    claim_ = std::move(f);
    claim_min_ = min_bytes;
}

void HostBudget::claim_room(int64_t bytes, const char* tag) {
    std::function<void(int64_t, const char*)> claim;
    {
        std::lock_guard<std::mutex> lk(mu_);
        claim = claim_;
    }
    if (claim && bytes > 0) claim(bytes, tag);
}

void* HostBudget::pin(const char* tag, int64_t bytes, int kind, PinUse use) {
    std::function<void(int64_t, const char*)> claim;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (claim_ && pinned_kind(kind) && bytes >= claim_min_) claim = claim_;
    }
    if (claim) claim(bytes, tag);   /* the manager makes room first (advisory) */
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
