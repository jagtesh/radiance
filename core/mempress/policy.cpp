/* policy.cpp -- see policy.h. Pure: no I/O, no clock, no globals. */
#include "mempress/policy.h"

#include <algorithm>
#include <limits>
#include <map>
#include <utility>

namespace rad::mp {
namespace {

/* A candidate on the current rung: an extent with what is still available of it. */
struct Cand {
    const EngineView* eng;
    const Extent*     e;
    Rung              rung;
    int64_t           avail;
};

using Key = std::pair<int, uint64_t>;   /* engine, extent */

struct Builder {
    Plan* plan;
    int64_t remaining;
    std::map<Key, int64_t> taken;       /* bytes already planned per extent */

    int64_t left_of(const EngineView& g, const Extent& e) const {
        auto it = taken.find({g.id, e.id});
        return e.vram_bytes - (it == taken.end() ? 0 : it->second);
    }
    /* What taking `c` frees now: all of it, or for a divisible extent the units still needed. */
    int64_t portion(const Cand& c) const {
        if (c.e->unit > 0 && c.avail > remaining) {
            const int64_t u = c.e->unit;
            return std::min(c.avail, (remaining + u - 1) / u * u);
        }
        return c.avail;
    }
    void take(const Cand& c) {
        const int64_t b = portion(c);
        if (b <= 0) return;
        PlanItem it;
        it.engine = c.eng->id;
        it.extent = c.e->id;
        it.cls = c.e->cls;
        it.rung = c.rung;
        it.bytes = b;
        it.partial = b < c.e->vram_bytes;
        plan->items.push_back(it);
        taken[{c.eng->id, c.e->id}] += b;
        plan->freed += b;
        remaining -= b;
    }
};

bool active(const EngineView& g) { return g.in_flight > 0; }

std::vector<Cand> gather(const std::vector<EngineView>& engines, const Builder& b, Rung rung,
                         bool (*eng_ok)(const EngineView&, int), int demander, bool (*ext_ok)(const Extent&)) {
    std::vector<Cand> out;
    for (const EngineView& g : engines) {
        if (!eng_ok(g, demander)) continue;
        for (const Extent& e : g.extents) {
            if (!parkable(e) || !ext_ok(e)) continue;
            const int64_t avail = b.left_of(g, e);
            if (avail > 0) out.push_back({&g, &e, rung, avail});
        }
    }
    return out;
}

/* Engines other than the demander with nothing in flight. */
bool is_other(const EngineView& g, int d) { return g.id != d && !active(g); }
bool is_demander(const EngineView& g, int d) { return g.id == d; }
bool is_demander_or_active(const EngineView& g, int d) { return g.id == d || active(g); }
bool is_active_other(const EngineView& g, int d) { return g.id != d && active(g); }

bool any_slack(const Extent& e) { return e.cls == Class::Slack; }
bool pool_slack(const Extent& e) {
    return e.cls == Class::Slack && (e.slack == SlackKind::KvChunks || e.slack == SlackKind::StateSlots);
}
bool kv_idle(const Extent& e) { return e.cls == Class::KvIdle; }
bool cond(const Extent& e) { return e.cls == Class::Cond; }
bool clean_weights(const Extent& e) { return e.cls == Class::Weights && e.clean; }
bool dirty_weights(const Extent& e) { return e.cls == Class::Weights && !e.clean; }

/* Largest first, with the best-fit tail. */
void rung_largest(Builder& b, std::vector<Cand> cs) {
    std::stable_sort(cs.begin(), cs.end(), [](const Cand& x, const Cand& y) {
        if (x.avail != y.avail) return x.avail > y.avail;
        if (x.eng->id != y.eng->id) return x.eng->id < y.eng->id;
        return x.e->id < y.e->id;
    });
    while (b.remaining > 0 && !cs.empty()) {
        /* The smallest candidate that covers what is left, if any: it ends the rung. */
        int fit = -1;
        for (int i = (int)cs.size() - 1; i >= 0; --i)
            if (cs[(size_t)i].avail >= b.remaining) { fit = i; break; }
        const size_t pick = fit >= 0 ? (size_t)fit : 0;
        b.take(cs[pick]);
        cs.erase(cs.begin() + (long)pick);
    }
}

/* Global LRU by conversation; deeper first inside one. */
void rung_lru(Builder& b, std::vector<Cand> cs) {
    std::map<std::pair<int, uint64_t>, uint64_t> conv_recency;   /* (engine, chain root) -> latest use */
    for (const Cand& c : cs) {
        auto& r = conv_recency[{c.eng->id, c.e->owner_sub}];
        r = std::max(r, c.e->last_use_ns);
    }
    std::stable_sort(cs.begin(), cs.end(), [&](const Cand& x, const Cand& y) {
        const uint64_t rx = conv_recency[{x.eng->id, x.e->owner_sub}], ry = conv_recency[{y.eng->id, y.e->owner_sub}];
        if (rx != ry) return rx < ry;
        if (x.eng->id != y.eng->id) return x.eng->id < y.eng->id;
        if (x.e->owner_sub != y.e->owner_sub) return x.e->owner_sub < y.e->owner_sub;
        if (x.e->depth != y.e->depth) return x.e->depth > y.e->depth;
        return x.e->id < y.e->id;
    });
    for (const Cand& c : cs) {
        if (b.remaining <= 0) break;
        b.take(c);
    }
}

int weight_rank(const Extent& e) {
    switch (e.weight) {
    case WeightKind::LoraDelta: return 0;
    case WeightKind::LoraSlots: return 1;
    case WeightKind::Layer: return 2;
    case WeightKind::ModelGroup: return 3;
    case WeightKind::None: return 4;
    }
    return 4;
}

/* Victims by score; inside a model the delta, then the deepest layers as a tail, then the model
 * group. The score of a victim is the score of its next extent. */
void rung_weights(Builder& b, std::vector<Cand> cs, const Calib& cal, const PolicyParams& prm, uint64_t now) {
    std::map<int, std::vector<Cand>> per;
    for (const Cand& c : cs) per[c.eng->id].push_back(c);
    for (auto& [id, v] : per)
        std::stable_sort(v.begin(), v.end(), [](const Cand& x, const Cand& y) {
            const int rx = weight_rank(*x.e), ry = weight_rank(*y.e);
            if (rx != ry) return rx < ry;
            if (x.e->owner_sub != y.e->owner_sub) return x.e->owner_sub > y.e->owner_sub;   /* deepest first */
            return x.e->id < y.e->id;
        });
    std::map<int, size_t> next;
    while (b.remaining > 0) {
        const Cand* best = nullptr;
        double best_v = -1;
        for (auto& [id, v] : per) {
            const size_t i = next[id];
            if (i >= v.size()) continue;
            const Cand& c = v[i];
            ScoreInput s;
            s.bytes = c.avail;
            s.clean = c.e->clean;
            s.source = c.e->source;
            s.model_last_active_ns = c.eng->last_active_ns;
            s.last_restore_ns = c.e->last_restore_ns;
            s.claim_queued = c.eng->claim_queued;
            const double val = score(s, cal, prm, now);
            const bool better = !best || val > best_v ||
                                (val == best_v && (c.eng->last_active_ns < best->eng->last_active_ns ||
                                                   (c.eng->last_active_ns == best->eng->last_active_ns && c.eng->id < best->eng->id)));
            if (better) { best = &c; best_v = val; }
        }
        if (!best) break;
        const int id = best->eng->id;
        b.take(*best);
        ++next[id];
    }
}

}  /* namespace */

const char* name(Level l) {
    switch (l) {
    case Level::None: return "none";
    case Level::Low: return "low";
    case Level::High: return "high";
    case Level::Critical: return "critical";
    }
    return "?";
}

const char* name(Rung r) {
    static const char* n[] = { "0a", "0b", "1a", "1b", "1c", "2", "3a", "3b", "4" };
    return (size_t)r < sizeof n / sizeof *n ? n[(size_t)r] : "?";
}

const char* name(HostAction a) {
    switch (a) {
    case HostAction::Free: return "free";
    case HostAction::Spill: return "spill";
    case HostAction::Drop: return "drop";
    case HostAction::Stop: return "stop";
    }
    return "?";
}

Pressure pressure(const TierInput& t, int64_t demand, int64_t parkable, bool claim_exists, const PolicyParams& prm) {
    Pressure p;
    p.headroom = t.free - t.reserve - t.claims;
    p.watermark = std::max<int64_t>(t.watermark_floor, (int64_t)(prm.watermark_fraction * (double)t.capacity));
    p.need = std::max<int64_t>(0, demand) - p.headroom;
    p.parkable = parkable;
    if (p.need > 0) p.level = p.need <= parkable ? Level::High : Level::Critical;
    else if (p.headroom >= p.watermark && !claim_exists) p.level = Level::None;
    else p.level = Level::Low;
    return p;
}

int64_t claim_slack(int64_t watermark, const PolicyParams& p) {
    return std::min<int64_t>((int64_t)(p.slack_fraction * (double)std::max<int64_t>(watermark, 0)), p.slack_cap);
}

double t_hold_s(const Calib& c, const PolicyParams& p, Source s, int64_t bytes) {
    return std::max(p.hold_min_s, p.hold_multiple * restore_s(c, s, bytes));
}

double score(const ScoreInput& in, const Calib& c, const PolicyParams& p, uint64_t now_ns) {
    if (in.claim_queued) return 0.0;
    const double rs = restore_s(c, in.source, in.bytes);
    if (in.last_restore_ns > 0 && now_ns >= in.last_restore_ns &&
        (double)(now_ns - in.last_restore_ns) / 1e9 < std::max(p.hold_min_s, p.hold_multiple * rs))
        return 0.0;
    const double idle = now_ns > in.model_last_active_ns ? (double)(now_ns - in.model_last_active_ns) / 1e9 : 0.0;
    return idle / (rs + park_s(c, in.clean, in.bytes) + p.score_epsilon_s);
}

Plan plan_vram(int64_t need, int demander, const std::vector<EngineView>& engines, const Calib& c,
               const PolicyParams& prm, uint64_t now_ns, bool allow_stop) {
    Plan plan;
    plan.need = need;
    if (need <= 0) return plan;
    Builder b{&plan, need, {}};
    if (b.remaining > 0) rung_largest(b, gather(engines, b, Rung::R0a, is_other, demander, any_slack));
    if (b.remaining > 0) rung_largest(b, gather(engines, b, Rung::R0b, is_demander_or_active, demander, pool_slack));
    if (b.remaining > 0) rung_lru(b, gather(engines, b, Rung::R1a, is_other, demander, kv_idle));
    if (b.remaining > 0) rung_lru(b, gather(engines, b, Rung::R1b, is_demander, demander, kv_idle));
    if (b.remaining > 0) rung_lru(b, gather(engines, b, Rung::R1c, is_active_other, demander, kv_idle));
    if (b.remaining > 0) rung_largest(b, gather(engines, b, Rung::R2, is_other, demander, cond));
    if (b.remaining > 0) rung_weights(b, gather(engines, b, Rung::R3a, is_other, demander, clean_weights), c, prm, now_ns);
    if (b.remaining > 0) rung_weights(b, gather(engines, b, Rung::R3b, is_other, demander, dirty_weights), c, prm, now_ns);
    if (b.remaining > 0 && allow_stop) {
        std::vector<const EngineView*> idle;
        for (const EngineView& g : engines) if (is_other(g, demander)) idle.push_back(&g);
        std::stable_sort(idle.begin(), idle.end(), [](const EngineView* x, const EngineView* y) {
            return x->last_active_ns != y->last_active_ns ? x->last_active_ns < y->last_active_ns : x->id < y->id;
        });
        for (const EngineView* g : idle) {
            if (b.remaining <= 0) break;
            int64_t planned = 0;
            for (const PlanItem& it : plan.items) if (it.engine == g->id) planned += it.bytes;
            const int64_t more = std::max<int64_t>(0, g->committed - planned);
            plan.stop.push_back(g->id);
            plan.freed += more;
            b.remaining -= more;
        }
    }
    plan.shortfall = std::max<int64_t>(0, b.remaining);
    return plan;
}

int64_t parkable_vram(int demander, const std::vector<EngineView>& engines) {
    /* The order inside a rung does not change the total, so no calibration or tunables enter. */
    int64_t n = 0;
    for (const EngineView& g : engines)
        for (const Extent& e : g.extents) {
            if (!parkable(e)) continue;
            const bool other = is_other(g, demander);
            const bool mine_or_active = is_demander_or_active(g, demander);
            if ((e.cls == Class::Slack && (other || (mine_or_active && pool_slack(e)))) ||
                e.cls == Class::KvIdle ||
                ((e.cls == Class::Cond || e.cls == Class::Weights) && other))
                n += e.vram_bytes;
        }
    return n;
}

HostPlan plan_host(int64_t need, const std::vector<HostCand>& cands, const std::vector<HostEngine>& engines,
                   const DiskInput& disk) {
    HostPlan plan;
    plan.need = need;
    if (need <= 0) return plan;
    int64_t remaining = need;
    const int64_t disk_room = std::max<int64_t>(0, disk.free - disk.reserve);
    plan.disk_critical = disk_room <= 0;
    std::vector<bool> used(cands.size(), false);
    auto add = [&](size_t i, HostAction a, int rung) {
        const HostCand& c = cands[i];
        plan.items.push_back({c.engine, c.extent, a, c.bytes, rung});
        plan.freed += c.bytes;
        remaining -= c.bytes;
        used[i] = true;
    };
    auto of_kind = [&](HostKind k) {
        std::vector<size_t> v;
        for (size_t i = 0; i < cands.size(); ++i) if (cands[i].kind == k && !used[i] && cands[i].bytes > 0) v.push_back(i);
        return v;
    };
    auto by_size = [&](std::vector<size_t> v) {
        std::stable_sort(v.begin(), v.end(), [&](size_t x, size_t y) { return cands[x].bytes > cands[y].bytes; });
        return v;
    };
    auto by_lru = [&](std::vector<size_t> v) {
        std::stable_sort(v.begin(), v.end(), [&](size_t x, size_t y) {
            if (cands[x].last_use_ns != cands[y].last_use_ns) return cands[x].last_use_ns < cands[y].last_use_ns;
            return cands[x].depth > cands[y].depth;
        });
        return v;
    };
    /* H0, H1: freeing only. */
    for (size_t i : by_size(of_kind(HostKind::CleanCopy))) { if (remaining <= 0) break; add(i, HostAction::Free, 0); }
    for (size_t i : by_size(of_kind(HostKind::EmptySegment))) { if (remaining <= 0) break; add(i, HostAction::Free, 1); }
    /* H2: host copies of KV still in VRAM, LRU. */
    for (size_t i : by_lru(of_kind(HostKind::ResidentKvCopy))) { if (remaining <= 0) break; add(i, HostAction::Free, 2); }
    /* H3, H4: spills while the disk keeps its reserve; the first that does not fit makes the disk
     * CRITICAL and every further spill is refused. */
    auto spill = [&](const std::vector<size_t>& order, int rung) {
        for (size_t i : order) {
            if (remaining <= 0 || plan.disk_critical) break;
            if (plan.disk_used + cands[i].bytes > disk_room) { plan.disk_critical = true; break; }
            plan.disk_used += cands[i].bytes;
            add(i, HostAction::Spill, rung);
        }
    };
    spill(by_lru(of_kind(HostKind::ParkedKv)), 3);
    {
        std::vector<size_t> snaps = of_kind(HostKind::Snapshot);
        std::stable_sort(snaps.begin(), snaps.end(), [&](size_t x, size_t y) {
            return cands[x].retention != cands[y].retention ? cands[x].retention < cands[y].retention
                                                            : cands[x].last_use_ns < cands[y].last_use_ns;
        });
        spill(snaps, 4);
    }
    /* H5: only with the disk CRITICAL: drop the oldest parked KV and snapshots. */
    if (remaining > 0 && plan.disk_critical) {
        std::vector<size_t> v = of_kind(HostKind::ParkedKv);
        for (size_t i : of_kind(HostKind::Snapshot)) v.push_back(i);
        for (size_t i : by_lru(v)) { if (remaining <= 0) break; add(i, HostAction::Drop, 5); }
    }
    /* H6: park fully, then stop, the least recently used engine with nothing in flight. */
    if (remaining > 0) {
        std::vector<const HostEngine*> idle;
        for (const HostEngine& e : engines) if (e.in_flight == 0) idle.push_back(&e);
        std::stable_sort(idle.begin(), idle.end(), [](const HostEngine* x, const HostEngine* y) {
            return x->last_active_ns != y->last_active_ns ? x->last_active_ns < y->last_active_ns : x->id < y->id;
        });
        for (const HostEngine* e : idle) {
            if (remaining <= 0) break;
            int64_t planned = 0;
            for (const HostItem& it : plan.items) if (it.engine == e->id) planned += it.bytes;
            const int64_t more = std::max<int64_t>(0, e->host_bytes - planned);
            plan.items.push_back({e->id, 0, HostAction::Stop, more, 6});
            plan.freed += more;
            remaining -= more;
        }
    }
    plan.shortfall = std::max<int64_t>(0, remaining);
    return plan;
}

}  /* namespace rad::mp */
