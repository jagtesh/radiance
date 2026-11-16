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
#include <condition_variable>
#include <deque>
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
    (void)drop_ram("the engine is stopping");
    if (stream_) {
        rad_stream_sync((RadStream)stream_);
        rad_stream_destroy((RadStream)stream_);
    }
    if (stream2_) {
        rad_stream_sync((RadStream)stream2_);
        rad_stream_destroy((RadStream)stream2_);
    }
    for (void* e : win_ev_) if (e) rad_event_destroy((RadEvent)e);
    if (windows_) unpin(windows_, RAD_MEM_HOST_PINNED);
    if (samples_) unpin(samples_, RAD_MEM_HOST_PINNED);
}

void XWeights::configure(const Config& c, Pool* pool, std::vector<Group> groups) {
    cfg_ = c;
    cfg_.threads = std::max(1, cfg_.threads);
    cfg_.window = std::max<int64_t>(kPage, align_up(cfg_.window, kPage));
    pool_ = pool;
    groups_ = std::move(groups);
    std::sort(groups_.begin(), groups_.end(), [](const Group& a, const Group& b) { return a.off < b.off; });
}

void XWeights::note(int64_t dst, int64_t bytes, Source src, int32_t entry, int64_t foff, const char* name) {
    if (bytes <= 0) return;
    /* Groups are sorted by offset and disjoint. */
    auto it = std::upper_bound(groups_.begin(), groups_.end(), dst, [](int64_t d, const Group& g) { return d < g.off; });
    if (it == groups_.begin()) return;
    Group& g = *(it - 1);
    if (dst < g.off || dst + bytes > g.off + g.bytes) return;
    g.need += bytes;
    if (src == Source::None && !cfg_.ram) { g.unsourced = true; return; }
    if (src == Source::None) g.ram_only = true;
    g.covered += bytes;
    g.runs.push_back({src, entry, foff, bytes, dst, name, 0});
}

void XWeights::expect(int64_t dst, int64_t bytes, const std::string& name) {
    if (bytes <= 0) return;
    auto it = std::upper_bound(groups_.begin(), groups_.end(), dst, [](int64_t d, const Group& g) { return d < g.off; });
    if (it == groups_.begin()) return;
    Group& g = *(it - 1);
    if (dst < g.off || dst >= g.off + g.bytes) return;
    g.expected.push_back({dst, bytes, name});
}

void XWeights::finish_load() {
    int parkable = 0;
    int64_t pb = 0, lc = 0, ct = 0, rebuild = 0;
    for (Group& g : groups_) {
        /* Every placed weight's bytes must lie inside the union of the runs. */
        if (!g.expected.empty()) {
            std::vector<std::pair<int64_t, int64_t>> iv;
            for (const WeightRun& r : g.runs) iv.push_back({r.dst, r.dst + r.bytes});
            std::sort(iv.begin(), iv.end());
            std::vector<std::pair<int64_t, int64_t>> merged;
            for (const auto& x : iv) {
                if (!merged.empty() && x.first <= merged.back().second) merged.back().second = std::max(merged.back().second, x.second);
                else merged.push_back(x);
            }
            for (const Group::Expect& e : g.expected) {
                bool ok = false;
                auto m = std::upper_bound(merged.begin(), merged.end(), std::make_pair(e.dst, INT64_MAX));
                if (m != merged.begin()) { --m; ok = m->first <= e.dst && e.dst + e.bytes <= m->second; }
                if (!ok) {
                    g.unsourced = true;
                    if (g.uncovered.empty()) g.uncovered = e.name;
                }
            }
        }
        int64_t by_lc = 0, by_ct = 0;
        for (const WeightRun& r : g.runs) {
            if (r.src == Source::LayoutCache) by_lc += r.bytes;
            else if (r.src == Source::Container) by_ct += r.bytes;
        }
        g.source = g.runs.empty() ? Source::Rebuild : by_lc >= by_ct ? Source::LayoutCache : Source::Container;
        if (g.ram_only) g.source = Source::HostStore;
        if (by_lc > 0 && !lc_) g.unsourced = true;
        if (by_ct > 0 && container_.empty()) g.unsourced = true;
        g.parkable = !g.unsourced && g.need > 0 && g.covered == g.need;
        if (g.parkable) { ++parkable; pb += g.bytes; lc += by_lc; ct += by_ct; }
        else rebuild += g.bytes;
    }
    std::string names;
    int shown = 0;
    for (const Group& g : groups_)
        if (!g.uncovered.empty() && shown++ < 4) names += fmt("%s layer %d: '%s'", names.empty() ? "" : ",", g.layer, g.uncovered.c_str());
    RAD_INFO("mem: weights executor: %d park groups, %d parkable (%s: %s from the layout cache, %s from the container)%s%s",
             (int)groups_.size(), parkable, gib(pb).c_str(), gib(lc).c_str(), gib(ct).c_str(),
             rebuild > 0 ? fmt("; %s in groups with no restore source never park", gib(rebuild).c_str()).c_str() : "",
             names.empty() ? "" : ("; weights with no source: " + names).c_str());
    /* The RAM copies are an image of the parkable tail, deepest group at 0: parks take the deepest
     * first, so a pool short of room still holds the groups that park first. */
    std::vector<Group*> by_depth;
    for (Group& g : groups_) if (g.parkable) by_depth.push_back(&g);
    std::sort(by_depth.begin(), by_depth.end(), [](const Group* a, const Group* b) { return a->off > b->off; });
    int64_t at = 0;
    for (Group* g : by_depth) { g->ram_off = at; at += g->bytes; }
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
    for (int w = 0; w < n; ++w) {
        RadEvent e = nullptr;
        if (rad_event_create(&e) < 0) return RAD_E_STATE;
        win_ev_.push_back(e);
    }
    if (!stream_) {
        RadStream s = nullptr;
        if (rad_stream_create(&s, 0) < 0) return RAD_E_STATE;
        stream_ = s;
    }
    return RAD_OK;
}

uint64_t XWeights::checksum(Group& g, std::string* why, bool per_run, bool compare) {
    /* Over the weights' bytes only (the runs, in order): a group's padding is whatever a fresh
     * commit holds. `per_run`: each run's own sum too, kept at park and (`compare`) checked at
     * restore, naming the first runs that differ. */
    uint64_t h = 1469598103934665603ull;
    if (ensure_windows() < 0) { if (why) *why = "no pinned window"; return 0; }
    uint8_t* w = (uint8_t*)windows_;
    int named = 0;
    for (WeightRun& r : g.runs) {
        uint64_t rh = 1469598103934665603ull;
        for (int64_t off = 0; off < r.bytes; off += window_bytes_) {
            const int64_t n = std::min(window_bytes_, r.bytes - off);
            if (rad_memcpy_async(w, (char*)pool_->base() + r.dst + off, n, (RadStream)stream_) < 0 ||
                rad_stream_sync((RadStream)stream_) < 0) {
                if (why) *why = "a device copy failed";
                return 0;
            }
            for (int64_t i = 0; i < n; ++i) { h ^= w[i]; h *= 1099511628211ull; rh ^= w[i]; rh *= 1099511628211ull; }
        }
        if (per_run && compare && r.fnv && r.fnv != rh && named++ < 8)
            RAD_ERR("mem: weights verify: layer %d: '%s' (%s, %s at +%lld) came back different", g.layer,
                    r.name ? r.name : "?", name(r.src), humanb(r.bytes).c_str(), (long long)r.dst);
        if (per_run && !compare) r.fnv = rh;
    }
    return h;
}

/* The group's fingerprint as the pool holds it now: a 64-bit sum of every 1 MiB piece of its runs,
 * computed on the card (rad_dev_sum_ranges_async), or, on a backend without that, 64 bytes every
 * `sample_stride`. */
int XWeights::sample(const Group& g, std::vector<uint8_t>* out) {
    constexpr int64_t kPiece = 1ll << 20;
    if (sums_ok_) {
        std::vector<RadCopyRange> rs;
        for (const WeightRun& r : g.runs)
            for (int64_t at = 0; at + 4 <= r.bytes; at += kPiece) {
                const int64_t n = std::min(kPiece, r.bytes - at) / 4 * 4;
                rs.push_back({r.dst + at, 0, n});
            }
        const int64_t need = (int64_t)rs.size() * (int64_t)(sizeof(RadCopyRange) + sizeof(uint64_t));
        if (need > samples_bytes_) {
            if (samples_) unpin(samples_, RAD_MEM_HOST_PINNED);
            samples_bytes_ = std::max<int64_t>(need, 1 << 20);
            samples_ = pin("weights restore check", samples_bytes_, RAD_MEM_HOST_PINNED);
            if (!samples_) { samples_bytes_ = 0; return RAD_E_NOMEM; }
        }
        RadCopyRange* rp = (RadCopyRange*)samples_;
        uint64_t* sums = (uint64_t*)(rp + rs.size());
        std::memcpy(rp, rs.data(), rs.size() * sizeof(RadCopyRange));
        rad_dev_host_wrote();
        const int st = rad_dev_sum_ranges_async(pool_->base(), rp, (int)rs.size(), sums, (RadStream)stream_);
        if (st == RAD_E_UNSUPPORTED) {
            sums_ok_ = false;
        } else {
            RAD_TRY(st);
            RAD_TRY(rad_stream_sync((RadStream)stream_));
            out->assign((const uint8_t*)sums, (const uint8_t*)(sums + rs.size()));
            return RAD_OK;
        }
    }
    constexpr int64_t W = 64;
    const int64_t S = std::max<int64_t>(cfg_.sample_stride, W);
    int64_t n = 0;
    for (const WeightRun& r : g.runs) n += r.bytes >= W ? (r.bytes - W) / S + 1 : 0;
    if (n * W > samples_bytes_) {
        if (samples_) unpin(samples_, RAD_MEM_HOST_PINNED);
        samples_bytes_ = std::max<int64_t>(n * W, 1 << 20);
        samples_ = pin("weights restore check", samples_bytes_, RAD_MEM_HOST_PINNED);
        if (!samples_) { samples_bytes_ = 0; return RAD_E_NOMEM; }
    }
    /* One strided copy a run: 64 bytes every S. */
    int64_t at = 0;
    for (const WeightRun& r : g.runs) {
        if (r.bytes < W) continue;
        const int64_t rows = (r.bytes - W) / S + 1;
        RAD_TRY(rad_memcpy_2d_async((uint8_t*)samples_ + at * W, W, (char*)pool_->base() + r.dst, S, W, rows,
                                    (RadStream)stream_));
        at += rows;
    }
    RAD_TRY(rad_stream_sync((RadStream)stream_));
    out->assign((const uint8_t*)samples_, (const uint8_t*)samples_ + n * W);
    return RAD_OK;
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
    /* Every read of the groups (the restore check's samples, the debug sums) before the first
     * unmap: a GPU read of a mapped range right after an unmap beside it can come back zero on this
     * driver (seen as samples of zeros), so nothing is read between unmaps. */
    VMem::settle(true);   /* and nothing right after a mapping changed elsewhere (a KV chunk) */
    size_t ready = 0;
    for (; ready < todo.size(); ++ready) {
        Group* g = todo[ready];
        if (cfg_.verify) {
            std::string w;
            g->fnv = checksum(*g, &w, true, false);
            if (!w.empty()) RAD_WARN("mem: weights verify: layer %d's sum could not be taken: %s", g->layer, w.c_str());
        }
        if (cfg_.check_rounds > 0 && sample(*g, &g->samples) < 0) {
            res.refused = fmt("layer %d's restore-check samples could not be read", g->layer);
            break;
        }
    }
    todo.resize(ready);
    /* The RAM copies (§7.2): every group without one is copied to host before the first unmap
     * (a read, like the samples above); a group whose copy is still good needs nothing. */
    std::unique_lock<std::mutex> ram_lk(ram_mu_);
    if (cfg_.ram && !todo.empty()) {
        const auto tc = std::chrono::steady_clock::now();
        int64_t copied = 0;
        std::vector<Group*> copying;
        std::vector<RadCopySeg> segs;
        for (Group* g : todo) {
            if (g->ram || g->ram_off < 0) continue;
            if (!ram_room(g->ram_off + g->bytes)) continue;   /* deeper groups first: a shallower one may not fit */
            ram_segs(*g, true, &segs);
            copying.push_back(g);
            copied += g->bytes;
        }
        if (!copying.empty()) {
            if (rad_memcpy_list_async(segs.data(), (int)segs.size(), 0, (RadStream)stream_) < 0 ||
                rad_stream_sync((RadStream)stream_) < 0) {
                RAD_WARN("mem: weights RAM copy failed on the stream; these layers restore from the file");
            } else {
                for (Group* g : copying) g->ram = true;
                ++ram_copies_;
                ram_copy_bytes_ += copied;
                const double ms = ms_since(tc);
                ram_copy_ms_ += ms;
                RAD_INFO("mem: weights RAM copy: %zu groups, %s to host in %.1f ms (%.1f GiB/s)", copying.size(),
                         gib(copied).c_str(), ms, ms > 0 ? (double)copied / (double)(1ll << 30) / (ms / 1000.0) : 0.0);
            }
        }
    }
    size_t backed = 0;
    for (; backed < todo.size(); ++backed) {
        Group& g = *todo[backed];
        if (g.ram_only && !g.ram && !spill_group(g, false)) {
            res.refused = fmt("layer %d has neither RAM room nor disk fallback capacity", g.layer);
            break;
        }
    }
    todo.resize(backed);
    for (Group* g : todo) {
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
    for (Group* g : todo) if (!g->parked) g->spill.reset();
    parks_ += res.groups > 0;
    park_bytes_ += res.bytes;
    park_groups_ += res.groups;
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

/* Reader threads only read files into pinned windows; every device call (the copies to the card,
 * the events that free a window again, the final wait) is made by this, the calling thread, so
 * the stream is never used from two threads. */
int XWeights::read_runs(const std::vector<const WeightRun*>& runs, int64_t* read_bytes, std::string* why) {
    /* Pieces of at most one window, in the given (ascending layer) order. */
    struct Piece { const WeightRun* r; int64_t at, n; };
    std::vector<Piece> pieces;
    for (const WeightRun* r : runs)
        for (int64_t at = 0; at < r->bytes; at += window_bytes_)
            pieces.push_back({r, at, std::min(window_bytes_, r->bytes - at)});
    if (pieces.empty()) { if (read_bytes) *read_bytes = 0; return RAD_OK; }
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
    auto read_piece = [&](const Piece& p, uint8_t* w, std::string* err) -> bool {
        if (p.r->src == Source::LayoutCache) {
            if (const uint8_t* m = lc_->data((size_t)p.r->entry)) {
                std::memcpy(w, m + p.r->foff + p.at, (size_t)p.n);
                return true;
            }
            /* Entry offsets are window multiples, so a direct read stays aligned. */
            if (lc_->read((size_t)p.r->entry, p.r->foff + p.at, w, p.n, (p.r->foff + p.at) % kPage == 0)) return true;
            *err = fmt("a read of the layout cache's entry %d at %lld failed: %s", p.r->entry, (long long)(p.r->foff + p.at),
                       std::strerror(errno));
            return false;
        }
        const int64_t off = p.r->foff + p.at;
        const int64_t lo = off / kPage * kPage, hi = align_up(off + p.n, kPage);
        if (cdirect >= 0 && off == lo && hi - lo <= window_bytes_) {
            /* A read past EOF comes back short; read what is there. */
            bool ok = true;
            for (int64_t g = 0; g < p.n;) {
                const ssize_t r = ::pread(cdirect, w + g, (size_t)(hi - lo - g), (off_t)(lo + g));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) { ok = false; break; }
                g += r;
            }
            if (ok) return true;
        }
        if (pread_all(cfd, w, p.n, off)) return true;
        *err = fmt("a read of the container at %lld failed: %s", (long long)off, std::strerror(errno));
        return false;
    };

    /* The reader pool: jobs (piece, window) in, completions out. */
    struct Done { size_t piece; int win; bool ok; };
    std::mutex mu;
    std::condition_variable cv_job, cv_done;
    std::deque<std::pair<size_t, int>> jobs;
    std::deque<Done> done;
    bool quit = false;
    std::string err;
    const int threads = std::min<int>(cfg_.threads, (int)pieces.size());
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (;;) {
                std::pair<size_t, int> j;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_job.wait(lk, [&] { return quit || !jobs.empty(); });
                    if (jobs.empty()) return;
                    j = jobs.front();
                    jobs.pop_front();
                }
                std::string e;
                const bool ok = read_piece(pieces[j.first], (uint8_t*)windows_ + (int64_t)j.second * window_bytes_, &e);
                std::lock_guard<std::mutex> lk(mu);
                if (!ok && err.empty()) err = e;
                done.push_back({j.first, j.second, ok});
                cv_done.notify_one();
            }
        });

    std::vector<int> free_w;
    for (int w = n_windows_ - 1; w >= 0; --w) free_w.push_back(w);
    std::deque<int> copying;                 /* windows whose copy is queued, oldest first */
    size_t next = 0, finished = 0, reading = 0;
    int64_t got = 0;
    int st = RAD_OK;
    while (finished < pieces.size() && st == RAD_OK) {
        /* Windows whose copies have landed are free again. */
        while (!copying.empty() && rad_event_query((RadEvent)win_ev_[(size_t)copying.front()]) == 1) {
            free_w.push_back(copying.front());
            copying.pop_front();
        }
        if (free_w.empty() && reading == 0) {
            if (rad_event_sync((RadEvent)win_ev_[(size_t)copying.front()]) < 0) { st = RAD_E_DEVICE; err = "a copy to the card failed"; break; }
            free_w.push_back(copying.front());
            copying.pop_front();
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            while (!free_w.empty() && next < pieces.size()) {
                jobs.push_back({next++, free_w.back()});
                free_w.pop_back();
                ++reading;
            }
        }
        cv_job.notify_all();
        Done d{};
        {
            std::unique_lock<std::mutex> lk(mu);
            /* Wake now and then to recycle windows whose copies landed meanwhile. */
            cv_done.wait_for(lk, std::chrono::milliseconds(2), [&] { return !done.empty(); });
            if (done.empty()) continue;
            d = done.front();
            done.pop_front();
        }
        --reading;
        if (!d.ok) { st = RAD_E_IO; break; }
        const Piece& p = pieces[d.piece];
        if (rad_memcpy_async((char*)pool_->base() + p.r->dst + p.at, (uint8_t*)windows_ + (int64_t)d.win * window_bytes_, p.n,
                             (RadStream)stream_) < 0 ||
            rad_event_record((RadEvent)win_ev_[(size_t)d.win], (RadStream)stream_) < 0) {
            st = RAD_E_DEVICE;
            err = "queueing a copy to the card failed";
            break;
        }
        copying.push_back(d.win);
        got += p.n;
        ++finished;
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        quit = true;
        jobs.clear();
    }
    cv_job.notify_all();
    for (std::thread& th : pool) th.join();
    if (cfd >= 0) ::close(cfd);
    if (cdirect >= 0) ::close(cdirect);
    if (rad_stream_sync((RadStream)stream_) < 0 && st == RAD_OK) { st = RAD_E_DEVICE; err = "the copy stream failed"; }
    if (read_bytes) *read_bytes = got;
    if (st < 0 && why) *why = err;
    return st;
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
        if (backer_) (void)backer_(todo[i]->off, todo[i]->bytes);   /* what it backed, the commit skips */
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
    /* Nothing is written into a range just mapped until the driver has settled it (the same wait
     * a commit makes after a release, VMem::set_commit_settle_ns). */
    VMem::settle(true);
    /* E5 (2-4): the RAM copies back (H2D, §7.2), and the reads of the rest from the file,
     * ascending layer order, then wait for every copy. */
    std::unique_lock<std::mutex> ram_lk(ram_mu_);
    std::vector<const WeightRun*> runs;
    {
        const auto tr = std::chrono::steady_clock::now();
        int64_t from_ram = 0;
        std::vector<RadCopySeg> segs;
        for (Group* g : todo) {
            if (g->ram && g->ram_off >= 0 && g->ram_off + g->bytes <= ram_cap_) {
                ram_segs(*g, false, &segs);
                from_ram += g->bytes;
                continue;
            }
            g->ram = false;
            if (g->ram_only) {
                if (restore_spill(*g, &res.read_bytes) < 0) {
                    for (Group* x : todo) (void)pool_->decommit(x->off, x->bytes);
                    res.st = RAD_E_IO; res.why = "parked weight spill could not be restored"; return res;
                }
            } else for (const WeightRun& r : g->runs) runs.push_back(&r);
        }
        if (from_ram > 0) {
            /* Two engines at once (ram_streams 2): about half the bytes to an SDMA list on the
             * executor's stream, the rest to blits on a second stream. */
            std::vector<RadCopySeg> blit;
            if (cfg_.ram_streams >= 2) {
                if (!stream2_) {
                    RadStream s2 = nullptr;
                    if (rad_stream_create(&s2, 0) == RAD_OK) stream2_ = s2;
                }
                if (stream2_) {
                    std::vector<RadCopySeg> dma;
                    int64_t a = 0, b = 0;
                    for (const RadCopySeg& c : segs) {
                        if (a <= b) { dma.push_back(c); a += c.bytes; }
                        else { blit.push_back(c); b += c.bytes; }
                    }
                    segs.swap(dma);
                }
            }
            bool ok = true;
            for (const RadCopySeg& c : blit) ok = ok && rad_memcpy_async(c.dst, c.src, c.bytes, (RadStream)stream2_) == RAD_OK;
            ok = ok && rad_memcpy_list_async(segs.data(), (int)segs.size(), 0, (RadStream)stream_) == RAD_OK;
            ok = rad_stream_sync((RadStream)stream_) == RAD_OK && ok;
            if (!blit.empty()) ok = rad_stream_sync((RadStream)stream2_) == RAD_OK && ok;
            if (!ok && std::any_of(todo.begin(), todo.end(), [](const Group* g) { return g->ram_only; })) {
                for (Group* g : todo) (void)pool_->decommit(g->off, g->bytes);
                res.st = RAD_E_DEVICE; res.why = "RAM-only weight restore failed; backing copies retained"; return res;
            }
            if (!ok) {
                /* Nothing trusted from the stream: every group from the file. */
                runs.clear();
                for (Group* g : todo) { g->ram = false; for (const WeightRun& r : g->runs) runs.push_back(&r); }
                from_ram = 0;
            }
            res.ram_bytes = from_ram;
            res.ram_ms = ms_since(tr);
            ram_restore_bytes_ += from_ram;
            ram_restore_ms_ += res.ram_ms;
        }
    }
    // Hold RAM copies through the restore checks; a concurrent reclaim cannot remove the only backing.
    std::string err;
    int64_t read_bytes = 0;
    const int st = runs.empty() ? RAD_OK : read_runs(runs, &read_bytes, &err);
    res.read_bytes += read_bytes;
    if (st < 0) {
        for (Group* g : todo) (void)pool_->decommit(g->off, g->bytes);
        res.st = st;
        res.why = err;
        RAD_ERR("mem: weights restore for %s failed: %s; the layers stay parked", why ? why : "a request", err.c_str());
        return res;
    }
    if (after_write_) after_write_();
    if (probe_ms_ > 0) {
        std::vector<uint8_t> now_s;
        std::string line;
        int last = -1;
        while (ms_since(t0) < (double)probe_ms_) {
            int bad = 0;
            for (Group* g : todo) if (!g->samples.empty() && (sample(*g, &now_s) < 0 || now_s != g->samples)) ++bad;
            if (bad != last) line += fmt(" t=%.0f ms: %d;", ms_since(t0), bad);
            last = bad;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        RAD_WARN("mem: weights restore probe (groups differing, from the first commit):%s", line.c_str());
        probe_ms_ = 0;
    }
    /* The restore check: what was read must still be there once the driver has settled every
     * block the commit handed over (a block can be wiped after it was mapped, see
     * VMem::set_commit_settle_ns); a group that differs is read again. */
    for (int round = 0; round < cfg_.check_rounds; ++round) {
        if (cfg_.check_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.check_ms));
        std::vector<const WeightRun*> again;
        std::vector<Group*> bad;
        std::vector<uint8_t> now_s;
        for (Group* g : todo) {
            if (g->samples.empty()) continue;
            if (sample(*g, &now_s) < 0) { bad.push_back(g); continue; }
            if (now_s != g->samples) {
                bad.push_back(g);
            }
        }
        ++checks_;
        res.check += fmt("%sround %d: %zu of %zu groups differ", res.check.empty() ? "" : "; ", round + 1, bad.size(), todo.size());
        if (bad.empty()) break;
        std::string names;
        for (size_t i = 0; i < bad.size() && i < 8; ++i) names += fmt("%s%d", i ? "," : "", bad[i]->layer);
        RAD_WARN("mem: weights restore check, round %d: %zu group(s) (layers %s%s) differ from what was parked %lld ms "
                 "after the restore wrote them; reading them again", round + 1, bad.size(), names.c_str(),
                 bad.size() > 8 ? ",..." : "", (long long)cfg_.check_ms);
        res.reread_groups += (int)bad.size();
        check_rereads_ += (int64_t)bad.size();
        for (Group* g : bad) {
            if (g->ram_only) {
                if (g->ram) {
                    std::vector<RadCopySeg> segs; ram_segs(*g, false, &segs);
                    if (rad_memcpy_list_async(segs.data(), (int)segs.size(), 0, (RadStream)stream_) < 0 ||
                        rad_stream_sync((RadStream)stream_) < 0) {
                        for (Group* x : todo) (void)pool_->decommit(x->off, x->bytes);
                        res.st = RAD_E_DEVICE; res.why = "RAM-only weight check repair failed"; return res;
                    }
                } else if (restore_spill(*g, &res.read_bytes) < 0) {
                    for (Group* x : todo) (void)pool_->decommit(x->off, x->bytes);
                    res.st = RAD_E_IO; res.why = "weight spill check repair failed"; return res;
                }
            } else {
                g->ram = false;   /* persistent source can replace an untrusted RAM copy */
                for (const WeightRun& r : g->runs) again.push_back(&r);
            }
        }
        int64_t rb = 0;
        std::string e2;
        if (read_runs(again, &rb, &e2) < 0) {
            for (Group* g : todo) (void)pool_->decommit(g->off, g->bytes);
            res.st = RAD_E_IO;
            res.why = e2;
            return res;
        }
        res.read_bytes += rb;
        if (round + 1 == cfg_.check_rounds) {
            /* Checked once more: still different after the last read is a failure. */
            if (cfg_.check_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.check_ms));
            int still = 0;
            for (Group* g : bad) if (sample(*g, &now_s) < 0 || now_s != g->samples) ++still;
            if (still) {
                for (Group* g : todo) (void)pool_->decommit(g->off, g->bytes);
                res.st = RAD_E_STATE;
                res.why = fmt("%d group(s) still differ after %d reads", still, cfg_.check_rounds + 1);
                RAD_ERR("mem: weights restore for %s: %s; the layers stay parked", why ? why : "a request", res.why.c_str());
                return res;
            }
        }
    }
    const uint64_t now = rad_mono_ns();
    for (Group* g : todo) {
        if (cfg_.verify && g->fnv) {
            std::string w;
            const uint64_t h = checksum(*g, &w, true, true);
            if (h != g->fnv) {
                ++verify_fail_;
                RAD_ERR("mem: weights verify: layer %d came back different (FNV %016llx, was %016llx)%s", g->layer,
                        (unsigned long long)h, (unsigned long long)g->fnv, w.empty() ? "" : (": " + w).c_str());
                res.st = RAD_E_STATE;
                res.why = fmt("layer %d failed its checksum", g->layer);
            }
        }
        g->parked = false;
        g->spill.reset();    // a disk fallback is not retained as a prepared-weight cache
        g->last_restore_mono = now;
        parked_bytes_ -= g->bytes;
        res.bytes += g->bytes;
        ++res.groups;
    }
    res.ms = ms_since(t0);
    ++restores_;
    restore_bytes_ += res.bytes;
    restore_groups_ += res.groups;
    restore_ms_total_ += res.ms;
    last_restore_ms_ = res.ms;
    last_restore_gibps_ = res.ms > 0 ? (double)(res.read_bytes + res.ram_bytes) / (double)(1ll << 30) / (res.ms / 1000.0) : 0;
    last_restore_ = fmt("%d groups, %s (%s from RAM in %.0f ms, %s read from the file) in %.0f ms (commit %.0f ms), %.2f GiB/s, "
                        "for %s; check: %s", res.groups, gib(res.bytes).c_str(), gib(res.ram_bytes).c_str(), res.ram_ms,
                        gib(res.read_bytes).c_str(), res.ms, res.commit_ms, last_restore_gibps_,
                        why ? why : "a request", res.check.empty() ? "off" : res.check.c_str());
    RAD_INFO("mem: weights restored: %s", last_restore_.c_str());
    if (res.st == RAD_OK && restored_) restored_();
    return res;
}

/* ------------------------------------------------------------------ the RAM copies (§7.2) */

bool XWeights::spill_group(Group& g, bool from_ram) {
    if (g.spill) return true;
    std::string why;
    auto spill = WeightSpill::reserve(cfg_.spill_dir, g.bytes, cfg_.spill_cap, cfg_.disk_reserve, &why);
    if (!spill) { RAD_WARN("mem: weight disk fallback refused: %s", why.c_str()); return false; }
    int64_t at = 0;
    if (from_ram) {
        std::vector<RadCopySeg> segs; ram_segs(g, false, &segs);
        for (const auto& c : segs) {
            if (!spill->write(c.src, c.bytes, at)) return false;
            at += c.bytes;
        }
    } else {
        for (; at < g.bytes;) {
            const int64_t n = std::min(window_bytes_, g.bytes - at);
            if (rad_memcpy_async(windows_, (char*)pool_->base() + g.off + at, n, (RadStream)stream_) < 0 ||
                rad_stream_sync((RadStream)stream_) < 0 || !spill->write(windows_, n, at)) return false;
            at += n;
        }
    }
    if (at != g.bytes || !spill->seal()) return false;
    g.spill = std::move(spill);
    RAD_INFO("mem: parked weight disk fallback: layer %d, %s (RAM unavailable or reclaimed)", g.layer, gib(g.bytes).c_str());
    return true;
}

int XWeights::restore_spill(Group& g, int64_t* bytes) {
    if (!g.spill || ensure_windows() < 0) return RAD_E_NOTFOUND;
    for (int64_t at = 0; at < g.bytes;) {
        const int64_t n = std::min(window_bytes_, g.bytes - at);
        if (!g.spill->read(windows_, n, at) ||
            rad_memcpy_async((char*)pool_->base() + g.off + at, windows_, n, (RadStream)stream_) < 0 ||
            rad_stream_sync((RadStream)stream_) < 0) return RAD_E_IO;
        at += n; *bytes += n;
    }
    return RAD_OK;
}

bool XWeights::ram_room(int64_t end) {
    if (end <= ram_cap_) return true;
    if (!ram_ask_) return false;
    std::shared_ptr<ChunkList> got = ram_ask_(end - ram_cap_);
    if (!got || got->count() == 0) return false;
    if (ram_chunk_ == 0) ram_chunk_ = (int64_t)got->chunk_bytes();
    if ((int64_t)got->chunk_bytes() != ram_chunk_) return false;
    /* Each chunk pinned for the card once, kept while the engine lives (pinning pre-faulted pool
     * pages costs ~0.04 s/GiB; H2D from them runs ~40 GiB/s against ~9.5 pageable). */
    const auto tp = std::chrono::steady_clock::now();
    for (size_t k = 0; k < got->count(); ++k) {
        void* p = ram_map_ ? ram_map_(got->fd(k), ram_chunk_) : rad_dev_map_file(got->fd(k), 0, ram_chunk_);
        if (!p) {
            RAD_WARN("mem: weights RAM copy: pinning a %s chunk failed (%s); the copies stay at %s", gib(ram_chunk_).c_str(),
                     rad_dev_last_error(), gib(ram_cap_).c_str());
            break;
        }
        ram_maps_.push_back(p);
        ram_cap_ += ram_chunk_;
    }
    ram_pin_ms_ += ms_since(tp);
    ram_lists_.push_back(std::move(got));
    return end <= ram_cap_;
}

void XWeights::ram_segs(const Group& g, bool to_host, std::vector<RadCopySeg>* segs) {
    char* dev = (char*)pool_->base() + g.off;
    for (int64_t done = 0; done < g.bytes;) {
        const int64_t at = g.ram_off + done, k = at / ram_chunk_, in = at % ram_chunk_;
        const int64_t n = std::min(g.bytes - done, ram_chunk_ - in);
        char* host = (char*)ram_maps_[(size_t)k] + in;
        if (to_host) segs->push_back({ dev + done, host, n });
        else segs->push_back({ host, dev + done, n });
        done += n;
    }
}

int64_t XWeights::drop_ram(const char* why) {
    std::lock_guard<std::mutex> lk(ram_mu_);
    if (ram_maps_.empty() && ram_lists_.empty()) return ram_last_drop_;
    // Save every sole parked backing before releasing any chunks. Refusal is all-or-nothing.
    std::vector<Group*> created;
    for (Group& g : groups_) if (g.parked && g.ram_only && g.ram && !g.spill) {
        if (!spill_group(g, true)) {
            for (Group* p : created) p->spill.reset();
            RAD_WARN("mem: RAM reclaim refused: layer %d has no disk fallback capacity", g.layer);
            return 0;
        }
        created.push_back(&g);
    }
    const int64_t bytes = ram_cap_;
    for (void* p : ram_maps_) {   /* unpinned and unmapped first */
        if (ram_unmap_) ram_unmap_(p, ram_chunk_);
        else rad_dev_free(p, RAD_MEM_HOST_MAPPED);
    }
    ram_maps_.clear();
    ram_lists_.clear();   /* closes the descriptors */
    ram_cap_ = 0;
    for (Group& g : groups_) g.ram = false;
    ram_last_drop_ = bytes;
    ++ram_drops_;
    RAD_INFO("mem: weights RAM copies dropped (%s, %s): parked layers restore from the file", gib(bytes).c_str(),
             why ? why : "asked");
    return bytes;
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
        parked.push_back({{"first", first->layer}, {"last", last->layer}, {"bytes", run}, {"source", name(first->spill ? Source::SpillFile : first->source)}});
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
                {"parks", parks_}, {"park_bytes", park_bytes_}, {"park_groups", park_groups_},
                {"restores", restores_}, {"restore_bytes", restore_bytes_}, {"restore_groups", restore_groups_},
                {"restore_ms_total", restore_ms_total_},
                {"last_park", last_park_}, {"last_restore", last_restore_}, {"last_restore_ms", last_restore_ms_},
                {"last_restore_gibps", last_restore_gibps_}, {"verify", cfg_.verify}, {"verify_failures", verify_fail_},
                {"windows_pinned", (int64_t)n_windows_ * window_bytes_}, {"checks", checks_},
                {"check_rereads", check_rereads_},
                {"ram", Json{{"on", cfg_.ram}, {"bytes", ram_cap_}, {"chunks", (int64_t)ram_maps_.size()},
                             {"copies", ram_copies_}, {"copied_bytes", ram_copy_bytes_}, {"copy_ms", ram_copy_ms_},
                             {"restored_bytes", ram_restore_bytes_}, {"restore_ms", ram_restore_ms_},
                             {"pin_ms", ram_pin_ms_}, {"drops", ram_drops_}}}};
}

}  /* namespace rad::mp */
