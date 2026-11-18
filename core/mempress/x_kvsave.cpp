/* x_kvsave.cpp -- the KV executor's save at exit and adoption at start (kvsave.h, x_kv.h). */
#include "mempress/x_kv.h"

#include "engine_hostmem.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/prefix.h"
#include "mempress/hoststore.h"
#include "runtime/tierexec.h"

#include "rad_internal.h"

#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <unordered_set>

namespace rad::mp {

namespace {

constexpr uint64_t kPage = 4096;
uint64_t page_up(uint64_t n) { return (n + kPage - 1) / kPage * kPage; }

uint64_t unix_now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

int64_t disk_room(const std::string& dir) {
    struct statvfs v {};
    if (dir.empty() || ::statvfs(dir.c_str(), &v) != 0) return -1;
    return (int64_t)v.f_bavail * (int64_t)v.f_frsize;
}

/* Leaves of the written chains: entries no other written entry names as its parent. */
int64_t leaves(const std::vector<SavedEntryMeta>& em) {
    std::unordered_set<BlockHash, BlockHashHash> parents;
    for (const SavedEntryMeta& e : em) if (e.parent.valid()) parents.insert(e.parent);
    int64_t n = 0;
    for (const SavedEntryMeta& e : em) n += parents.count(e.key) ? 0 : 1;
    return n;
}

std::string gib(int64_t b) { return fmt("%.2f GiB", (double)b / (double)(1ull << 30)); }

}  /* namespace */

/* ------------------------------------------------------------------ save at exit */

SaveResult XKv::save(const SaveOptions& o, const SaveIdentity& id) {
    SaveResult r;
    const uint64_t t0 = rad_mono_ns();
    PrefixCache* pc = d_.prefix;
    if (!pc || !pc->enabled() || !d_.tiers) { r.why = "no prefix cache"; return r; }
    if (!host_on()) { r.why = "the host tier is off (no host slots to copy through)"; return r; }
    IdleTiers& T = *d_.tiers;
    const int64_t eb = T.entry_bytes();
    const int64_t sb = d_.snapshots ? d_.snapshots->slot_bytes() : 0;
    if (eb != id.entry_bytes || sb != id.snapshot_bytes || pc->block_size() != id.block_tokens) {
        r.why = fmt("the identity does not describe this cache (entry %lld/%lld, snapshot %lld/%lld)",
                    (long long)eb, (long long)id.entry_bytes, (long long)sb, (long long)id.snapshot_bytes);
        return r;
    }

    /* Nothing may still write a block or a slot: land the copy in flight, drain every stream. */
    land_pump();
    for (const Rank& rk : d_.ranks) {
        if (d_.ranks.size() > 1) (void)rad_dev_set(rk.device);
        if (rk.compute) (void)rad_stream_sync(rk.compute());
        if (rk.tierx) rk.tierx->quiesce();
    }
    if (!d_.ranks.empty()) (void)rad_dev_set(d_.ranks[0].device);

    /* ---- what there is, most recently used first; a parent always before its children ---- */
    std::vector<PrefixCache::SaveItem> items;
    pc->save_items(&items);
    std::sort(items.begin(), items.end(), [](const PrefixCache::SaveItem& a, const PrefixCache::SaveItem& b) {
        return a.used_ns != b.used_ns ? a.used_ns > b.used_ns : a.depth < b.depth;
    });
    struct SnapSrc {
        int64_t  pos = 0;
        int32_t  slot = -1;          /* in the store, or -1: still in a save file (saved_) */
        uint64_t used_ns = 0;
        BlockHash key;
    };
    std::unordered_map<BlockHash, std::vector<SnapSrc>, BlockHashHash> snaps_at;
    if (sb > 0) {
        std::vector<PrefixCache::SnapItem> si;
        pc->snapshot_items(&si);
        for (const auto& s : si) {
            snaps_at[s.key].push_back({ s.pos, s.slot, s.used_ns, s.key });
            ++r.snap_candidates;
        }
        if (saved_)
            for (const auto& kv : saved_->snaps())
                if (!snaps_at.count(kv.first)) {
                    snaps_at[kv.first].push_back({ kv.second.pos, -1, kv.second.used_ns, kv.first });
                    ++r.snap_candidates;
                }
    }
    r.candidates = (int64_t)items.size();
    if (items.empty()) { r.why = "nothing is cached"; return r; }

    /* ---- where: tmpfs if it takes everything, else disk, else as much as tmpfs takes ---- */
    const int64_t per_entry = (int64_t)page_up((uint64_t)eb);
    const int64_t per_snap = sb > 0 ? (int64_t)page_up((uint64_t)sb) : 0;
    const int64_t idx_entry = 72 + id.block_tokens * 4, idx_snap = 56;
    const int64_t est = 4096 + r.candidates * (per_entry + idx_entry) + r.snap_candidates * (per_snap + idx_snap);
    const int64_t avail = o.host_available ? o.host_available() : available_host_ram();
    int64_t shm_limit = -1;
    if (!o.shm_dir.empty()) {
        const int64_t room = avail < 0 ? -1 : avail - o.host_reserve_bytes;
        const int64_t cap = o.shm_cap_bytes - kvsave_dir_bytes(o.shm_dir);
        shm_limit = std::max<int64_t>(0, std::min(room, cap));
    }
    int64_t disk_limit = -1;
    if (!o.disk_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(o.disk_dir, ec);
        const int64_t free = disk_room(o.disk_dir);
        if (free >= 0) disk_limit = std::max<int64_t>(0, free - o.disk_reserve_bytes);
    }
    std::string dir;
    int64_t limit = 0;
    bool disk = false;
    const int64_t least = 4096 + per_entry + idx_entry;
    /* radiance manager's hot cache first (docs/MANAGER.md §7): its pool's pre-faulted chunks, as
     * many as the estimate needs. No room there, or no manager to answer: the directories. */
    std::shared_ptr<ChunkList> chunks = o.ask_chunks ? o.ask_chunks(est) : nullptr;
    const bool to_chunks = chunks && (int64_t)chunks->capacity() >= least;
    if (to_chunks) { limit = (int64_t)chunks->capacity(); }
    else if (shm_limit >= est) { dir = o.shm_dir; limit = shm_limit; }
    else if (disk_limit >= least) { dir = o.disk_dir; limit = disk_limit; disk = true; }
    else if (shm_limit >= least) { dir = o.shm_dir; limit = shm_limit; }
    else {
        r.why = fmt("no room: %s needed; tmpfs takes %s (host RAM beyond --mem-host-reserve-mib, the "
                    "--mem-kv-save-shm-cap-mib cap), disk %s", gib(est).c_str(),
                    gib(std::max<int64_t>(shm_limit, 0)).c_str(), gib(std::max<int64_t>(disk_limit, 0)).c_str());
        return r;
    }
    r.tier = to_chunks ? "pool" : disk ? "disk" : "shm";
    const std::string name = kvsave_prefix(id.served) + std::to_string((long long)::getpid()) + "." +
                             std::to_string((unsigned long long)unix_now_ns()) + ".rkv";
    const uint64_t setup_ns = rad_mono_ns() - t0;   /* streams drained, items listed, room asked */
    SaveWriter w;
    if (to_chunks) {
        const std::string label = fmt("the manager's hot cache (%zu chunks of %s)", chunks->count(),
                                      gib((int64_t)chunks->chunk_bytes()).c_str());
        if (!w.open_chunks(chunks, label, &r.why)) return r;
    } else if (!w.open(dir, name, disk, &r.why)) {
        return r;
    }

    /* ---- the records, a slice of one copy pass at a time ---- */
    const uint64_t deadline = o.budget_ms > 0 ? t0 + (uint64_t)o.budget_ms * 1000000ull : UINT64_MAX;
    const size_t step = (size_t)std::max<int64_t>(1, d_.pump ? d_.pump->max_copy : 64);
    std::vector<SavedEntryMeta> em;
    std::vector<SavedSnapMeta> sm;
    std::unordered_set<BlockHash, BlockHashHash> written;
    std::vector<char> bounce;
    uint64_t copy_ns = 0, read_ns = 0, drop_ns = 0;   /* the loop's own time, for the log line */
    /* The slice before this one: dropped once its records are written (a fence on the writer), so
     * the writer goes on with this slice's records meanwhile instead of draining at each slice. */
    std::vector<BlockHash> pending_drop;
    uint64_t pending_fence = 0;
    auto drop_pending = [&]() -> bool {
        if (pending_drop.empty()) return true;
        if (!w.wait_written(pending_fence)) return false;
        const uint64_t td = rad_mono_ns();
        (void)pc->drop(pending_drop);
        drop_ns += rad_mono_ns() - td;
        pending_drop.clear();
        return true;
    };
    int64_t index_bytes = 0;
    bool stop = false;
    const uint64_t now = rad_mono_ns();
    auto age_of = [now](uint64_t used) { return used > 0 && used < now ? now - used : 0; };
    auto fits = [&](int64_t rec, int64_t idx) {
        return (int64_t)w.size() + rec + index_bytes + idx + 4096 <= limit;
    };
    size_t at = 0;
    while (at < items.size() && !stop) {
        if (at > 0 && rad_mono_ns() >= deadline) { r.budget_hit = true; break; }
        const size_t end = std::min(items.size(), at + step);
        /* A targeted write-back of the resident entries with no host copy yet. */
        std::vector<BlockHash> wb, slice;
        for (size_t i = at; i < end; ++i) {
            slice.push_back(items[i].key);
            if (items[i].resident && items[i].reachable && T.host_slot_of(items[i].key) < 0)
                wb.push_back(items[i].key);
        }
        if (!wb.empty()) {
            /* Copies from VRAM need host slots: give the previous slice's back first. */
            if (!drop_pending()) {
                r.why = fmt("writing %s failed", w.path().c_str());
                w.abort();
                return r;
            }
            std::vector<TierJob> jobs;
            std::vector<BlockHash> refused;
            T.plan_writeback_for(wb, &jobs, &refused);
            r.copied += (int64_t)jobs.size();
            const uint64_t tc = rad_mono_ns();
            (void)copy_now(jobs);
            copy_ns += rad_mono_ns() - tc;
        }
        for (size_t i = at; i < end && !stop; ++i) {
            const PrefixCache::SaveItem& it = items[i];
            /* Without every entry above it, no lookup reaches it. */
            if (!it.reachable || (it.parent.valid() && !written.count(it.parent))) { ++r.skipped; continue; }
            const void* src = nullptr;
            SavedEntryMeta m;
            bool known = false;   /* m.sum checked as the entry was read back */
            const int32_t slot = T.host_slot_of(it.key);
            if (slot >= 0) src = T.arena().at(slot);
            else if (saved_) {
                SavedKv::Ref ref;
                std::string why;
                if (saved_->entry(it.key, &ref)) {
                    bounce.resize((size_t)eb);
                    (void)w.drain();   /* the bounce buffer may still be in the writer's queue */
                    const uint64_t tr = rad_mono_ns();
                    const bool got = saved_->read(ref, bounce.data(), &why);
                    read_ns += rad_mono_ns() - tr;
                    if (got) { src = bounce.data(); m.sum = ref.sum; known = ref.bytes == (uint64_t)eb; }
                    else RAD_WARN("kv save: %s; the entry is left out", why.c_str());
                }
            }
            if (!src) { ++r.skipped; continue; }
            if (!fits(per_entry, idx_entry)) { r.bytes_hit = true; stop = true; break; }
            if (!w.add(src, (uint64_t)eb, &m.off, &m.sum, known)) {
                r.why = fmt("writing %s failed", w.path().c_str());
                w.abort();
                return r;
            }
            m.key = it.key;
            m.parent = it.parent;
            m.age_ns = age_of(it.used_ns);
            m.depth = (uint32_t)it.depth;
            m.bytes = (uint64_t)eb;
            m.tokens = it.tokens;
            em.push_back(std::move(m));
            index_bytes += idx_entry;
            written.insert(it.key);
            r.tokens += id.block_tokens;
            /* The snapshots that resume at this entry follow it. */
            auto sp = snaps_at.find(it.key);
            if (sp == snaps_at.end()) continue;
            for (const SnapSrc& s : sp->second) {
                const void* ssrc = nullptr;
                SavedSnapMeta q;
                bool sknown = false;
                if (s.slot >= 0) ssrc = d_.snapshots->at(s.slot);
                else if (saved_) {
                    SavedKv::Snap ss;
                    std::string why;
                    if (saved_->snap(s.key, &ss)) {
                        bounce.resize((size_t)std::max<int64_t>(sb, eb));
                        (void)w.drain();
                        if (saved_->read(ss.ref, bounce.data(), &why)) {
                            ssrc = bounce.data();
                            q.sum = ss.ref.sum;
                            sknown = ss.ref.bytes == (uint64_t)sb;
                        }
                        else RAD_WARN("kv save: %s; the snapshot is left out", why.c_str());
                    }
                }
                if (!ssrc) continue;
                if (!fits(per_snap, idx_snap)) { r.bytes_hit = true; stop = true; break; }
                if (!w.add(ssrc, (uint64_t)sb, &q.off, &q.sum, sknown)) {
                    r.why = fmt("writing %s failed", w.path().c_str());
                    w.abort();
                    return r;
                }
                q.key = s.key;
                q.pos = s.pos;
                q.age_ns = age_of(s.used_ns);
                q.bytes = (uint64_t)sb;
                sm.push_back(q);
                index_bytes += idx_snap;
            }
        }
        /* The slice is written (or left out): its host slots go back for the next slice, which so
         * reuses the segments pinned for this one. The engine is exiting; nothing reads the cache
         * again. */
        /* The writer may still read this slice's host slots: the previous slice goes back now
         * (its records are written by the time the fence passes), this one at the next. */
        if (!drop_pending()) {
            r.why = fmt("writing %s failed", w.path().c_str());
            w.abort();
            return r;
        }
        pending_drop = std::move(slice);
        pending_fence = w.queued();
        at = end;
    }
    /* The last slice goes back too, once the writer has its records (it was left in the cache,
     * mem_test's saved-conversation case). */
    if (!drop_pending()) {
        r.why = fmt("writing %s failed", w.path().c_str());
        w.abort();
        return r;
    }
    if (at < items.size() && !r.budget_hit && !r.bytes_hit) r.skipped += (int64_t)(items.size() - at);
    if (em.empty()) {
        w.abort();
        if (r.why.empty()) r.why = "no entry could be written";
        return r;
    }
    if (!w.finish(id, em, sm, &r.why)) return r;
    r.written = true;
    r.path = w.path();
    r.entries = (int64_t)em.size();
    r.snaps = (int64_t)sm.size();
    r.conversations = leaves(em);
    struct stat st {};
    if (to_chunks) r.bytes = (int64_t)w.size();
    else if (::stat(r.path.c_str(), &st) == 0) r.bytes = (int64_t)st.st_size;
    /* Older saves of this model are superseded by this one. */
    for (const std::string& d : { o.shm_dir, o.disk_dir })
        for (const std::string& f : kvsave_files(d, id.served))
            if (f != r.path) ::unlink(f.c_str());
    r.ms = (double)(rad_mono_ns() - t0) / 1e6;
    const int64_t left = r.candidates - r.entries;
    RAD_INFO("kv save: %lld conversations (%lld entries, %lld tokens, %lld snapshots, %s) saved to %s (%s%s) "
             "in %.0f ms (setup %.0f ms, checksums %.0f ms, writes %.0f ms beside them, waits for the writer %.0f ms, copies "
             "from VRAM %.0f ms, reads of the last save %.0f ms, drops %.0f ms); %lld copied from VRAM%s%s",
             (long long)r.conversations, (long long)r.entries, (long long)r.tokens, (long long)r.snaps,
             gib(r.bytes).c_str(), r.path.c_str(), r.tier.c_str(), w.direct() ? ", O_DIRECT" : "", r.ms,
             setup_ns / 1e6, w.timing().sum_ns / 1e6, w.timing().write_ns / 1e6, w.timing().wait_ns / 1e6, copy_ns / 1e6,
             read_ns / 1e6, drop_ns / 1e6, (long long)r.copied,
             r.budget_hit ? fmt("; --mem-kv-save-budget-ms (%lld) ran out, %lld older entries not saved",
                                (long long)o.budget_ms, (long long)left).c_str() : "",
             r.bytes_hit ? fmt("; room ran out at %s, %lld older entries not saved", gib(limit).c_str(),
                               (long long)left).c_str() : "");
    return r;
}

/* ------------------------------------------------------------------ adoption at start */

int64_t XKv::adopt(const SaveOptions& o, const SaveIdentity& id) {
    const uint64_t t0 = rad_mono_ns();
    PrefixCache* pc = d_.prefix;
    if (!pc || !pc->enabled() || !d_.tiers || !host_on()) return 0;
    if (!saved_) saved_ = std::make_unique<SavedKv>();
    int64_t pruned_bytes = 0;
    int pruned = 0;
    /* Where the time goes, for the line below (as the save's line has it). */
    double t_prune = 0, t_list = 0, t_header = 0, t_index = 0, t_parse = 0, t_holes = 0, t_cache = 0, t_close = 0;
    uint64_t tl = t0;
    auto lap = [&tl](double* into) { const uint64_t n = rad_mono_ns(); *into += (double)(n - tl) / 1e6; tl = n; };
    for (const std::string& d : { o.shm_dir, o.disk_dir }) pruned += kvsave_prune(d, o.max_age_s, &pruned_bytes);
    lap(&t_prune);

    std::vector<std::pair<int64_t, std::string>> files;
    for (const std::string& d : { o.shm_dir, o.disk_dir })
        for (const std::string& f : kvsave_files(d, id.served)) {
            struct stat st {};
            files.push_back({ ::stat(f.c_str(), &st) == 0 ? (int64_t)st.st_mtim.tv_sec * 1000000000ll + st.st_mtim.tv_nsec : 0, f });
        }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    /* The manager's hot cache is the newest of all (docs/MANAGER.md §7): "" names it below. */
    if (o.adopt) files.insert(files.begin(), { INT64_MAX, std::string() });
    lap(&t_list);

    int64_t n_entries = 0, n_snaps = 0, bytes = 0, rejected = 0, conversations = 0;
    double age_s = 0;
    std::string from, tier;
    const uint64_t now = rad_mono_ns(), unow = unix_now_ns();
    const uint64_t ttl = cfg_.ttl_s > 0 ? (uint64_t)cfg_.ttl_s * 1000000000ull : 0;
    for (const auto& fp : files) {
        const bool from_fd = fp.second.empty();
        const std::string path = from_fd ? fmt("the manager's hot cache (%zu chunks)", o.adopt->count()) : fp.second;
        std::vector<SavedEntryMeta> em;
        std::vector<SavedSnapMeta> sm;
        bool mismatch = false;
        std::string why;
        std::unique_ptr<SavedFile> f = from_fd ? SavedFile::open_chunks(o.adopt, path, id, &em, &sm, &mismatch, &why)
                                               : SavedFile::open(path, id, &em, &sm, &mismatch, &why);
        if (f) {
            const SavedFile::OpenTimes& ot = f->open_times();
            t_header += ot.header_ms;
            t_index += ot.index_ms;
            t_parse += ot.parse_ms;
            t_holes += ot.holes_ms;
        }
        tl = rad_mono_ns();
        if (!f) {
            if (from_fd) {
                /* An empty hot cache (the first start) is the common case; the manager owns the
                 * file and replaces it at the next save. */
                if (mismatch && why != "shorter than a header")
                    RAD_WARN("kv save: %s not adopted: %s", path.c_str(), why.c_str());
            } else if (mismatch) {
                ::unlink(path.c_str());
                ++rejected;
                RAD_WARN("kv save: %s deleted, not adopted: %s", path.c_str(), why.c_str());
            } else {
                RAD_WARN("kv save: %s not adopted: %s", path.c_str(), why.c_str());
            }
            continue;
        }
        const uint64_t since = unow > f->created_unix_ns() ? unow - f->created_unix_ns() : 0;
        const bool shm = f->shm();
        if (f->consumed_entries() > 0 || f->consumed_snaps() > 0)
            RAD_WARN("kv save: %s is what is left of a save an earlier process adopted and never replaced (it ended "
                     "without a complete save of its own): %lld entries and %lld snapshots it had loaded are gone "
                     "with it and are not adopted; %zu entries and %zu snapshots remain",
                     path.c_str(), (long long)f->consumed_entries(), (long long)f->consumed_snaps(), em.size(), sm.size());
        SavedFile* sf = f.get();
        const int32_t idx = saved_->add_file(std::move(f));
        int64_t got = 0;
        std::vector<SavedEntryMeta> adopted;
        for (const SavedEntryMeta& e : em) {
            const uint64_t age = e.age_ns + since;
            if (ttl > 0 && age >= ttl) continue;   /* it would expire at once */
            const uint64_t used = age < now ? now - age : 1;
            if (pc->adopt_saved(e.key, e.parent, e.tokens, used, (int64_t)e.depth) != RAD_OK) continue;
            saved_->add_entry(e.key, { idx, e.off, e.bytes, e.sum });
            adopted.push_back(e);
            ++got;
            bytes += (int64_t)e.bytes;
        }
        for (const SavedSnapMeta& s : sm) {
            const uint64_t age = s.age_ns + since;
            if (ttl > 0 && age >= ttl) continue;
            if (saved_->snap(s.key, nullptr)) continue;
            saved_->add_snap(s.key, { { idx, s.off, s.bytes, s.sum }, s.pos, age < now ? now - age : 1 });
            ++n_snaps;
            bytes += (int64_t)s.bytes;
        }
        lap(&t_cache);
        n_entries += got;
        conversations += leaves(adopted);
        if (from.empty()) {
            from = path;
            tier = from_fd ? "pool" : shm ? "shm" : "disk";
            age_s = (double)since / 1e9;
        }
        /* The data lives in the engine now: the name goes, and the open file with its pages stays
         * until the process ends, however it ends. */
        sf->unlink_now();
        lap(&t_close);
    }
    const double ms = (double)(rad_mono_ns() - t0) / 1e6;
    saved_->update([&](SavedKv::Stats& s) {
        s.adopted_entries += n_entries;
        s.adopted_snaps += n_snaps;
        s.adopted_bytes += bytes;
        s.adopted_conversations += conversations;
        s.adopt_ms = ms;
        s.saved_age_s = age_s;
        s.adopted_from = from;
        s.adopted_tier = tier;
        s.rejected_files += rejected;
        s.pruned_files += pruned;
        s.pruned_bytes += pruned_bytes;
    });
    if (n_entries > 0 || n_snaps > 0)
        RAD_INFO("kv save: adopted %lld conversations (%lld entries, %lld tokens, %lld snapshots, %s) from %s "
                 "(%s, saved %.0f s ago) in %.1f ms (prune %.1f ms, listing %.1f ms, headers %.1f ms, index reads "
                 "and checksums %.1f ms, index parse %.1f ms, hole scan %.1f ms, prefix cache %.1f ms, unlink "
                 "%.1f ms); each is restored on its next turn",
                 (long long)conversations, (long long)n_entries, (long long)(n_entries * id.block_tokens),
                 (long long)n_snaps, gib(bytes).c_str(), from.c_str(), tier.c_str(), age_s, ms, t_prune, t_list,
                 t_header, t_index, t_parse, t_holes, t_cache, t_close);
    return n_entries;
}

/* ------------------------------------------------------------------ loads on a hit */

int64_t XKv::load_saved(const std::vector<BlockHash>& want) {
    if (!saved_ || saved_->entries_held() == 0 || !d_.tiers || want.empty()) return 0;
    IdleTiers& T = *d_.tiers;
    const uint64_t t0 = rad_mono_ns();
    int64_t n = 0, bytes = 0, corrupt = 0, refused = 0;
    std::string err;
    for (const BlockHash& key : want) {
        if (!T.is_saved(key)) continue;
        SavedKv::Ref ref;
        if (!saved_->entry(key, &ref)) {
            ++corrupt;
            err = "a saved entry's record is missing";
            (void)drop({ key }, "corrupt");
            break;
        }
        const int32_t slot = T.alloc_slot();
        if (slot < 0) { ++refused; break; }
        std::string why;
        if (!saved_->read(ref, T.arena().at(slot), &why)) {
            T.free_slot(slot);
            ++corrupt;
            err = why;
            RAD_WARN("kv save: %s; the entry is dropped and the request prefills from there", why.c_str());
            (void)drop({ key }, "corrupt");
            break;
        }
        T.fill_saved(key, slot);
        saved_->release_entry(key);
        ++n;
        bytes += (int64_t)ref.bytes;
    }
    if (n == 0 && corrupt == 0 && refused == 0) return 0;
    const double ms = (double)(rad_mono_ns() - t0) / 1e6;
    saved_->update([&](SavedKv::Stats& s) {
        s.loaded_entries += n;
        s.loaded_bytes += bytes;
        s.corrupt_entries += corrupt;
        s.load_refused += refused;
        ++s.load_calls;
        s.load_ms += ms;
        if (!err.empty()) s.last_error = err;
    });
    if (n > 0)
        RAD_INFO("kv save: %lld entries (%lld tokens, %s) loaded from the save in %.1f ms for a restore%s",
                 (long long)n, (long long)(n * (d_.prefix ? d_.prefix->block_size() : 0)), gib(bytes).c_str(),
                 ms, refused ? "; the host store refused a slot, the rest prefills" : "");
    return n;
}

bool XKv::load_saved_snapshot(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm) {
    PrefixCache* pc = d_.prefix;
    if (!saved_ || saved_->snaps_held() == 0 || !d_.snapshots || !pc || tokens.size() < 2) return false;
    const int64_t bs = pc->block_size();
    const int64_t n_full = ((int64_t)tokens.size() - 1) / bs;
    if (n_full <= 0) return false;
    const std::vector<BlockHash> hs = pc->chain(tokens, mm, n_full);
    const int64_t reach = pc->reachable(hs, tokens);
    if (reach <= 0) return false;
    const int64_t have = pc->deepest_snapshot(hs, reach * bs);
    BlockHash key;
    SavedKv::Snap s;
    bool found = false;
    for (int64_t b = reach - 1; b >= 0 && (b + 1) * bs > have; --b)
        if (saved_->snap(hs[(size_t)b], &s) && s.pos == (b + 1) * bs) { key = hs[(size_t)b]; found = true; break; }
    if (!found) return false;
    const uint64_t t0 = rad_mono_ns();
    int32_t slot = -1;
    /* Its own session, so retention over another loaded snapshot's never weighs this one; the
     * admission's lookup takes it over. */
    const uint64_t session = (1ull << 62) + ++saved_sessions_;
    if (pc->reserve_checkpoint(session, s.pos, key, &slot) != RAD_OK || slot < 0) {
        saved_->update([](SavedKv::Stats& st) { ++st.load_refused; });
        return false;
    }
    std::string why;
    if (!saved_->read(s.ref, d_.snapshots->at(slot), &why)) {
        pc->discard_checkpoint(key);
        saved_->release_snap(key);
        RAD_WARN("kv save: %s; the snapshot is dropped and the hit resumes lower", why.c_str());
        saved_->update([&](SavedKv::Stats& st) { ++st.corrupt_snaps; st.last_error = why; });
        return false;
    }
    pc->commit_checkpoint(key);
    saved_->release_snap(key);
    const double ms = (double)(rad_mono_ns() - t0) / 1e6;
    saved_->update([&](SavedKv::Stats& st) {
        ++st.loaded_snaps;
        st.loaded_snap_bytes += (int64_t)s.ref.bytes;
        st.load_ms += ms;
    });
    RAD_INFO("kv save: the snapshot at token %lld (%s) loaded from the save in %.1f ms", (long long)s.pos,
             gib((int64_t)s.ref.bytes).c_str(), ms);
    return true;
}

}  /* namespace rad::mp */
