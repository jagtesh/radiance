/* x_weights.cpp -- see x_weights.h. */
#include "mempress/x_weights.h"

#include "format/layout_cache.h"
#include "mem/pools.h"
#include "mempress/hostbudget.h"
#include "rad_internal.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <map>
#include <thread>

namespace rad::mp {
namespace {

constexpr int64_t kPage = 4096;

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string gib(int64_t b) { return fmt("%.2f GiB", (double)b / (double)(1ll << 30)); }

bool pread_all(int fd, uint8_t* dst, int64_t n, int64_t off) {
    for (int64_t got = 0; got < n;) {
        const ssize_t r = ::pread(fd, dst + got, (size_t)(n - got), (off_t)(off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        got += r;
    }
    return true;
}

const char* layer_name(int32_t l, char* buf, size_t n) {
    if (l < 0) std::snprintf(buf, n, "model");
    else std::snprintf(buf, n, "%d", l);
    return buf;
}

}  /* namespace */

XWeights::~XWeights() {
    if (stream_) {
        rad_stream_sync((RadStream)stream_);
        rad_stream_destroy((RadStream)stream_);
    }
    if (windows_) unpin(windows_, RAD_MEM_HOST_PINNED);
}

void XWeights::configure(const Config& c, Pool* pool, std::vector<Group> groups) {
    cfg_ = c;
    cfg_.threads = std::max(1, cfg_.threads);
    cfg_.window = std::max<int64_t>(kPage, align_up(cfg_.window, kPage));
    pool_ = pool;
    groups_ = std::move(groups);
    std::sort(groups_.begin(), groups_.end(), [](const Group& a, const Group& b) { return a.off < b.off; });
}

void XWeights::note(int64_t dst, int64_t bytes, Source src, int32_t entry, int64_t foff) {
    if (bytes <= 0) return;
    /* Groups are sorted by offset and disjoint. */
    auto it = std::upper_bound(groups_.begin(), groups_.end(), dst, [](int64_t d, const Group& g) { return d < g.off; });
    if (it == groups_.begin()) return;
    Group& g = *(it - 1);
    if (dst < g.off || dst + bytes > g.off + g.bytes) return;
    g.need += bytes;
    if (src == Source::None) { g.unsourced = true; return; }
    g.covered += bytes;
    g.runs.push_back({src, entry, foff, bytes, dst});
}

void XWeights::finish_load() {
    int parkable = 0;
    int64_t pb = 0, lc = 0, ct = 0, rebuild = 0;
    for (Group& g : groups_) {
        int64_t by_lc = 0, by_ct = 0;
        for (const WeightRun& r : g.runs) (r.src == Source::LayoutCache ? by_lc : by_ct) += r.bytes;
        g.source = g.runs.empty() ? Source::Rebuild : by_lc >= by_ct ? Source::LayoutCache : Source::Container;
        if (by_lc > 0 && !lc_) g.unsourced = true;
        if (by_ct > 0 && container_.empty()) g.unsourced = true;
        g.parkable = !g.unsourced && g.need > 0 && g.covered == g.need;
        if (g.parkable) { ++parkable; pb += g.bytes; lc += by_lc; ct += by_ct; }
        else rebuild += g.bytes;
    }
    RAD_INFO("mem: weights executor: %d park groups, %d parkable (%s: %s from the layout cache, %s from the container)%s",
             (int)groups_.size(), parkable, gib(pb).c_str(), gib(lc).c_str(), gib(ct).c_str(),
             rebuild > 0 ? fmt("; %s in groups with no restore source never park", gib(rebuild).c_str()).c_str() : "");
}

int64_t XWeights::parkable_bytes() const {
    int64_t n = 0;
    for (auto it = groups_.rbegin(); it != groups_.rend(); ++it) {
        if (it->parked) continue;
        if (!it->parkable) break;
        n += it->bytes;
    }
    return n;
}

std::vector<int32_t> XWeights::tail_for(int64_t bytes) const {
    std::vector<int32_t> out;
    int64_t got = 0;
    for (auto it = groups_.rbegin(); it != groups_.rend() && got < bytes; ++it) {
        if (it->parked) continue;
        if (!it->parkable) break;
        out.push_back(it->layer);
        got += it->bytes;
    }
    return out;
}

int XWeights::ensure_windows() {
    if (windows_) return RAD_OK;
    const int n = 2 * cfg_.threads;
    void* p = pin("weights restore windows", (int64_t)n * cfg_.window, RAD_MEM_HOST_PINNED);
    if (!p) return RAD_E_NOMEM;
    windows_ = p;
    window_bytes_ = cfg_.window;
    n_windows_ = n;
    if (!stream_) {
        RadStream s = nullptr;
        if (rad_stream_create(&s, 0) < 0) return RAD_E_STATE;
        stream_ = s;
    }
    return RAD_OK;
}

uint64_t XWeights::checksum(const Group& g, std::string* why) {
    /* Over the weights' bytes only (the runs, in order): a group's padding is whatever a fresh
     * commit holds. */
    uint64_t h = 1469598103934665603ull;
    if (ensure_windows() < 0) { if (why) *why = "no pinned window"; return 0; }
    uint8_t* w = (uint8_t*)windows_;
    for (const WeightRun& r : g.runs)
        for (int64_t off = 0; off < r.bytes; off += window_bytes_) {
            const int64_t n = std::min(window_bytes_, r.bytes - off);
            if (rad_memcpy_async(w, (char*)pool_->base() + r.dst + off, n, (RadStream)stream_) < 0 ||
                rad_stream_sync((RadStream)stream_) < 0) {
                if (why) *why = "a device copy failed";
                return 0;
            }
            for (int64_t i = 0; i < n; ++i) { h ^= w[i]; h *= 1099511628211ull; }
        }
    return h;
}

XWeights::ParkResult XWeights::park(std::vector<int32_t> layers, const char* why) {
    ParkResult res;
    if (!enabled() || layers.empty()) return res;
    if (ensure_windows() < 0) {
        res.refused = "no pinned memory for the restore windows";
        return res;
    }
    std::sort(layers.begin(), layers.end());
    layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    auto find = [&](int32_t l) -> Group* {
        for (Group& g : groups_) if (g.layer == l) return &g;
        return nullptr;
    };
    /* Deepest first; each must be resident, parkable, and every group deeper than it parked or
     * named (a contiguous tail). */
    std::vector<Group*> todo;
    for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
        Group* g = find(*it);
        if (!g) { res.refused = fmt("no group for layer %d", *it); break; }
        if (g->parked) continue;
        if (!g->parkable) { res.refused = fmt("layer %d has no restore source", g->layer); break; }
        bool tail = true;
        for (const Group& d : groups_)
            if (d.off > g->off && !d.parked && std::find(layers.begin(), layers.end(), d.layer) == layers.end()) tail = false;
        if (!tail) { res.refused = fmt("layer %d is not at the resident tail", g->layer); break; }
        todo.push_back(g);
    }
    const uint64_t now = rad_mono_ns();
    const auto t0 = std::chrono::steady_clock::now();
    for (Group* g : todo) {
        if (cfg_.verify) {
            std::string w;
            g->fnv = checksum(*g, &w);
            if (!w.empty()) RAD_WARN("mem: weights verify: layer %d's sum could not be taken: %s", g->layer, w.c_str());
        }
        const int st = pool_->decommit(g->off, g->bytes);
        if (st < 0) {
            res.refused = fmt("decommit of layer %d failed: %s", g->layer, rad_strerror(st));
            break;
        }
        g->parked = true;
        g->last_park_mono = now;
        parked_bytes_ += g->bytes;
        res.bytes += g->bytes;
        ++res.groups;
        if (res.groups == 1) res.last = g->layer;   /* deepest first: the first is the last layer */
        res.first = g->layer;
    }
    parks_ += res.groups > 0;
    park_bytes_ += res.bytes;
    char a[16], b[16];
    if (res.groups > 0) {
        last_park_ = fmt("layers %s..%s, %d groups, %s in %.1f ms for %s", layer_name(res.first, a, sizeof a),
                         layer_name(res.last, b, sizeof b), res.groups, gib(res.bytes).c_str(), ms_since(t0),
                         why ? why : "a park order");
        RAD_INFO("mem: weights parked: %s; %s parked in all [rung 3a]%s", last_park_.c_str(), gib(parked_bytes_).c_str(),
                 res.refused.empty() ? "" : (" (stopped: " + res.refused + ")").c_str());
    } else if (!res.refused.empty()) {
        RAD_INFO("mem: weights park refused for %s: %s", why ? why : "a park order", res.refused.c_str());
    }
    return res;
}

int XWeights::read_runs(const std::vector<const WeightRun*>& runs, int64_t* read_bytes, std::string* why) {
    /* Pieces of at most one window, in the given (ascending layer) order. */
    struct Piece { const WeightRun* r; int64_t at, n; };
    std::vector<Piece> pieces;
    for (const WeightRun* r : runs)
        for (int64_t at = 0; at < r->bytes; at += window_bytes_)
            pieces.push_back({r, at, std::min(window_bytes_, r->bytes - at)});
    int cfd = -1, cdirect = -1;
    bool need_c = false;
    for (const WeightRun* r : runs) need_c = need_c || r->src == Source::Container;
    if (need_c) {
        cfd = ::open(container_.c_str(), O_RDONLY | O_CLOEXEC);
        cdirect = ::open(container_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (cfd < 0) {
            if (cdirect >= 0) ::close(cdirect);
            if (why) *why = fmt("cannot open the container %s: %s", container_.c_str(), std::strerror(errno));
            return RAD_E_IO;
        }
    }
    std::atomic<size_t> next{0};
    std::atomic<int> failed{0};
    std::atomic<int64_t> got{0};
    std::mutex smu, emu;
    std::string err;
    const int threads = std::min<int>(cfg_.threads, std::max<int>(1, (int)pieces.size()));
    auto worker = [&](int t) {
        (void)rad_dev_set(cfg_.device);
        RadEvent ev[2] = { nullptr, nullptr };
        bool live[2] = { false, false };
        for (RadEvent& e : ev) if (rad_event_create(&e) < 0) { failed.store(1); }
        int slot = 0;
        auto fail = [&](const std::string& m) {
            failed.store(1);
            std::lock_guard<std::mutex> lk(emu);
            if (err.empty()) err = m;
        };
        while (!failed.load()) {
            const size_t i = next.fetch_add(1);
            if (i >= pieces.size()) break;
            const Piece& p = pieces[i];
            uint8_t* w = (uint8_t*)windows_ + (int64_t)(2 * t + slot) * window_bytes_;
            if (live[slot]) {
                if (rad_event_sync(ev[slot]) < 0) { fail("a copy to the card failed"); break; }
                live[slot] = false;
            }
            bool ok = false;
            if (p.r->src == Source::LayoutCache) {
                if (const uint8_t* m = lc_->data((size_t)p.r->entry)) {
                    std::memcpy(w, m + p.r->foff + p.at, (size_t)p.n);
                    ok = true;
                } else {
                    /* Entry offsets are window multiples, so a direct read stays aligned. */
                    ok = lc_->read((size_t)p.r->entry, p.r->foff + p.at, w, p.n, (p.r->foff + p.at) % kPage == 0);
                }
            } else {
                const int64_t off = p.r->foff + p.at;
                const int64_t lo = off / kPage * kPage, hi = align_up(off + p.n, kPage);
                if (cdirect >= 0 && off == lo && hi - lo <= window_bytes_) {
                    /* A read past EOF comes back short; read what is there. */
                    ok = true;
                    for (int64_t g = 0; g < p.n;) {
                        const ssize_t r = ::pread(cdirect, w + g, (size_t)(hi - lo - g), (off_t)(lo + g));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) { ok = false; break; }
                        g += r;
                    }
                    if (!ok) ok = pread_all(cfd, w, p.n, off);
                } else {
                    ok = pread_all(cfd, w, p.n, off);
                }
            }
            if (!ok) { fail(fmt("a read of %s at offset %lld failed: %s", p.r->src == Source::LayoutCache ? "the layout cache" : "the container",
                                (long long)(p.r->foff + p.at), std::strerror(errno))); break; }
            {
                std::lock_guard<std::mutex> lk(smu);
                if (rad_memcpy_async((char*)pool_->base() + p.r->dst + p.at, w, p.n, (RadStream)stream_) < 0 ||
                    rad_event_record(ev[slot], (RadStream)stream_) < 0) {
                    fail("queueing a copy to the card failed");
                    break;
                }
            }
            live[slot] = true;
            got.fetch_add(p.n);
            slot ^= 1;
        }
        for (int s = 0; s < 2; ++s) {
            if (live[s] && rad_event_sync(ev[s]) < 0) fail("a copy to the card failed");
            if (ev[s]) rad_event_destroy(ev[s]);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(worker, t);
    worker(0);
    for (std::thread& th : pool) th.join();
    if (cfd >= 0) ::close(cfd);
    if (cdirect >= 0) ::close(cdirect);
    (void)rad_dev_set(cfg_.device);
    if (rad_stream_sync((RadStream)stream_) < 0 && !failed.load()) { failed.store(1); err = "the copy stream failed"; }
    if (read_bytes) *read_bytes = got.load();
    if (failed.load()) {
        if (why) *why = err;
        return RAD_E_IO;
    }
    return RAD_OK;
}

XWeights::RestoreResult XWeights::restore(const char* why) {
    RestoreResult res;
    if (!any_parked()) return res;
    const auto t0 = std::chrono::steady_clock::now();
    if (ensure_windows() < 0) {
        res.st = RAD_E_NOMEM;
        res.why = "no pinned memory for the restore windows";
        return res;
    }
    /* E5 (1): commit, ascending layer order. A refusal leaves everything parked (I9: re-claim). */
    std::vector<Group*> todo;
    for (Group& g : groups_) if (g.parked) todo.push_back(&g);
    for (size_t i = 0; i < todo.size(); ++i) {
        const int st = pool_->commit(todo[i]->off, todo[i]->bytes);
        if (st < 0) {
            for (size_t k = 0; k < i; ++k) (void)pool_->decommit(todo[k]->off, todo[k]->bytes);
            res.st = st;
            res.why = fmt("the card refused committing layer %d: %s", todo[i]->layer, rad_strerror(st));
            RAD_WARN("mem: weights restore for %s: %s; the layers stay parked", why ? why : "a request", res.why.c_str());
            return res;
        }
    }
    res.commit_ms = ms_since(t0);
    /* E5 (2-4): the reads, ascending layer order, then wait for every copy. */
    std::vector<const WeightRun*> runs;
    for (Group* g : todo) for (const WeightRun& r : g->runs) runs.push_back(&r);
    std::string err;
    const int st = read_runs(runs, &res.read_bytes, &err);
    if (st < 0) {
        for (Group* g : todo) (void)pool_->decommit(g->off, g->bytes);
        res.st = st;
        res.why = err;
        RAD_ERR("mem: weights restore for %s failed: %s; the layers stay parked", why ? why : "a request", err.c_str());
        return res;
    }
    const uint64_t now = rad_mono_ns();
    for (Group* g : todo) {
        if (cfg_.verify && g->fnv) {
            std::string w;
            const uint64_t h = checksum(*g, &w);
            if (h != g->fnv) {
                ++verify_fail_;
                RAD_ERR("mem: weights verify: layer %d came back different (FNV %016llx, was %016llx)%s", g->layer,
                        (unsigned long long)h, (unsigned long long)g->fnv, w.empty() ? "" : (": " + w).c_str());
                res.st = RAD_E_STATE;
                res.why = fmt("layer %d failed its checksum", g->layer);
            }
        }
        g->parked = false;
        g->last_restore_mono = now;
        parked_bytes_ -= g->bytes;
        res.bytes += g->bytes;
        ++res.groups;
    }
    res.ms = ms_since(t0);
    ++restores_;
    restore_bytes_ += res.bytes;
    last_restore_ms_ = res.ms;
    last_restore_gibps_ = res.ms > 0 ? (double)res.read_bytes / (double)(1ll << 30) / (res.ms / 1000.0) : 0;
    last_restore_ = fmt("%d groups, %s (%s read) in %.0f ms (commit %.0f ms), %.2f GiB/s, for %s", res.groups,
                        gib(res.bytes).c_str(), gib(res.read_bytes).c_str(), res.ms, res.commit_ms, last_restore_gibps_,
                        why ? why : "a request");
    RAD_INFO("mem: weights restored: %s", last_restore_.c_str());
    return res;
}

int XWeights::verify_committed() const {
    if (!enabled()) return RAD_OK;
    for (const Group& g : groups_)
        if (!g.parked && !pool_->is_committed(g.off, g.bytes)) {
            RAD_ERR("mem: weights verify: layer %d is resident by the books and not backed at +%lld (%s)", g.layer,
                    (long long)g.off, humanb(g.bytes).c_str());
            return RAD_E_STATE;
        }
    return RAD_OK;
}

nlohmann::ordered_json XWeights::report() const {
    using Json = nlohmann::ordered_json;
    int resident = 0, parkable = 0;
    Json parked = Json::array();
    const Group* first = nullptr;
    const Group* last = nullptr;
    int64_t run = 0;
    auto flush = [&] {
        if (!first) return;
        parked.push_back({{"first", first->layer}, {"last", last->layer}, {"bytes", run}, {"source", name(first->source)}});
        first = last = nullptr;
        run = 0;
    };
    for (const Group& g : groups_) {
        if (!g.parked) { ++resident; flush(); }
        else { if (!first) first = &g; last = &g; run += g.bytes; }
        parkable += g.parkable;
    }
    flush();
    return Json{{"groups", (int)groups_.size()}, {"resident", resident}, {"parkable_groups", parkable},
                {"parkable_bytes", parkable_bytes()}, {"parked_bytes", parked_bytes_}, {"parked", parked},
                {"parks", parks_}, {"park_bytes", park_bytes_}, {"restores", restores_}, {"restore_bytes", restore_bytes_},
                {"last_park", last_park_}, {"last_restore", last_restore_}, {"last_restore_ms", last_restore_ms_},
                {"last_restore_gibps", last_restore_gibps_}, {"verify", cfg_.verify}, {"verify_failures", verify_fail_},
                {"windows_pinned", (int64_t)n_windows_ * window_bytes_}};
}

}  /* namespace rad::mp */
