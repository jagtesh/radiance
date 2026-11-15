/* engine_mem.cpp -- the engine's side of the memory pressure manager, Stage 2: shadow mode
 * (docs/MEMORY_PRESSURE.md §13, core/mempress/agent.h).
 *
 * mem_account() turns what this engine holds into extents, on the loop thread, from the objects
 * that own the memory: the pools, the activation arena, the KV manager's counters and the prefix
 * cache's chains. The VRAM side sums exactly to the allocation ledger (rad_dev_alloc_totals plus
 * rad_dev_vmem_committed): what the named owners do not explain is one Working extent, "staging
 * and other buffers" (step staging, weight tables, LoRA slots). Nothing here moves memory.
 *
 * Classes (§2.2):
 *   weights pool                           Weights, clean (the layout cache or the container)
 *   activation arena                       Slack (arena) while idle; pinned while a request runs
 *   KV blocks a running sequence holds     Working
 *   KV only the prefix cache holds         KvIdle, one extent per chain segment (a conversation's
 *                                          private tail, or a prefix several share)
 *   committed KV holding nothing           Slack (free chunks, unheld state slots)
 *   KV blocks lent to the expert slab      Weights (clean copies of experts)
 *   an image engine's KV pool (kv_cond)    Cond; pinned while a request runs
 *   linear-state snapshots (pinned host)   KvIdle, host only
 */
#include "engine.h"
#include "engine_priv.h"
#include "device/device.h"
#include "gen/pass.h"
#include "mem/gpu_lease.h"
#include "mempress/agent.h"
#include "mempress/calib.h"
#include "mempress/exec.h"
#include "mempress/params.h"

namespace rad {

namespace {

const char* generator_kind(bool image, bool audio, bool video, bool shape) {
    return image ? "image" : audio ? "audio" : video ? "video" : shape ? "shape" : "generator";
}

}  /* namespace */

void Engine::mem_open() {
    mem_jobs_ = std::make_unique<mp::JobQueue>((size_t)std::max<int64_t>(cfg_.mem_job_queue, 1));
    if (cfg_.mem_manager == "off") {
        RAD_INFO("mem: the memory pressure manager is off (--mem-manager off): no accounting, /admin/mem is 501");
        return;
    }
    mp::AgentConfig ac;
    ac.model = cfg_.served_model_name.empty() ? cfg_.model : cfg_.served_model_name;
    ac.kind = gen_ ? generator_kind(img_gen_, aud_gen_, vid_gen_, shp_gen_) : embedding_ ? "embed" : "text";
    std::string device = cfg_.mem_device;
    if (device.empty() && !ranks_.empty()) {
        const std::string pci = dev_pci_address(ranks_[0]->device);
        if (!pci.empty()) device = "/sys/bus/pci/devices/" + pci;
    }
    ac.roots.device = device;
    ac.spill_dir = cfg_.mem_spill_dir;
    ac.params = mp::policy_params(cfg_);
    std::string why;
    if (mp::load(cfg_.mem_calib, &ac.calib, &why)) ac.calib_source = cfg_.mem_calib;
    else ac.calib_source = "defaults (" + why + ")";
    ac.account_ms = cfg_.mem_account_ms;
    ac.probe_ms = cfg_.mem_probe_ms;
    ac.report_timeout_ms = cfg_.mem_report_timeout_ms;
    ac.job_queue = (size_t)std::max<int64_t>(cfg_.mem_job_queue, 1);
    ac.report_conversations = (size_t)std::max<int64_t>(cfg_.mem_report_conversations, 0);
    mp::AgentHooks hooks;
    hooks.account = [this] { return mem_account(); };
    /* The other engines on the card, until Stage 4's board: GpuLease's ledger. */
    hooks.peers = [this] {
        std::vector<mp::Peer> out;
        if (!gpu_lease_) return out;
        for (const auto& l : gpu_lease_->ledger()) {
            if (!l.is_object()) continue;
            mp::Peer p;
            p.model = l.value("model", std::string());
            p.kind = l.value("kind", std::string());
            p.port = l.value("port", 0);
            p.pid = l.value("pid", (int64_t)0);
            p.peak_bytes = l.value("peak_mib", (int64_t)0) << 20;
            out.push_back(std::move(p));
        }
        return out;
    };
    const std::string calib = ac.calib_source;
    mem_agent_ = std::make_unique<mp::Agent>(std::move(ac), std::move(hooks), mem_jobs_.get());
    mem_agent_->start();
    RAD_INFO("mem: agent in shadow mode (Stage 2): extents refreshed every %lld ms, tiers measured every "
             "%lld ms on %s, GET /admin/mem; calibration from %s. Nothing is parked or restored.",
             (long long)cfg_.mem_account_ms, (long long)cfg_.mem_probe_ms,
             device.empty() ? "(no card found)" : device.c_str(), calib.c_str());
}

void Engine::mem_close() {
    if (mem_agent_) mem_agent_->stop();
    mem_agent_.reset();
    if (mem_jobs_) mem_jobs_->close();
}

void Engine::mem_tick(bool quiescent) {
    if (quiescent && mem_jobs_) mem_jobs_->run();
    if (mem_agent_) mem_agent_->tick();
}

mp::Snapshot Engine::mem_account() {
    using mp::Class;
    using mp::Extent;
    mp::Snapshot s;
    const uint64_t now = rad_mono_ns();

    int64_t in_flight = 0;
    if (gen_) in_flight = gen_->queued() + gen_->running();
    else {
        const SchedMetrics m = sched_.observed_metrics();   /* the published copy: no step lock */
        in_flight = m.running + m.queue_depth;
    }
    if (in_flight > 0) mem_last_active_ = now;
    s.in_flight = (int)in_flight;
    s.state = in_flight > 0 ? "active" : "warm";
    s.last_active_mono = mem_last_active_;
    s.supported = ranks_.size() == 1;

    int64_t dev = 0, vmem = rad_dev_vmem_committed();
    rad_dev_alloc_totals(RAD_MEM_DEVICE, &dev, nullptr);
    s.device_bytes = dev + vmem;

    const uint32_t busy = in_flight > 0 ? 1u : 0u;
    auto add = [&](std::string key, const char* kind, Class cls, int64_t vram, auto&& edit) {
        mp::Item it;
        it.key = std::move(key);
        it.kind = kind;
        it.e.cls = cls;
        it.e.state = mp::State::Resident;
        it.e.tier = mp::Tier::Vram;
        it.e.bytes = vram;
        it.e.vram_bytes = vram;
        it.e.last_use_ns = mem_last_active_;
        edit(it);
        s.items.push_back(std::move(it));
    };
    auto none = [](mp::Item&) {};

    int64_t named = 0;
    const int64_t granule = std::max<int64_t>(VMem::granularity(), 1);
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Rank& r = *ranks_[ri];
        const std::string pre = ranks_.size() > 1 ? "r" + std::to_string(ri) + "/" : std::string();

        /* Weights: one extent per pool until Stage 5 lays it out in park groups. */
        const Pool& w = r.pools.weights();
        add(pre + "weights", "weights", Class::Weights, w.committed(), [&](mp::Item& it) {
            it.e.weight = mp::WeightKind::ModelGroup;
            it.e.clean = true;
            it.e.source = cfg_.layout_cache == "off" ? mp::Source::Container : mp::Source::LayoutCache;
            it.e.pins = busy;
        });
        named += w.committed();
        if (w.elastic()) s.va_reserved += std::max<int64_t>(0, w.bytes() - w.committed());
        ++s.weight_groups;

        /* The activation arena. Image engines size it for --image-gen-max-pixels and commit it at
         * start (Stage 0 §8); Stage 6 commits it per request. */
        const int64_t arena = r.ctx.arena_bytes();
        add(pre + "arena", "arena", Class::Slack, arena, [&](mp::Item& it) {
            it.e.slack = mp::SlackKind::Arena;
            it.e.pins = busy;
        });
        named += arena;

        const Pool& kp = r.pools.kv();
        const int64_t committed = kp.committed();
        named += committed;
        /* A commit rounds out to the granule, so it can pass the reservation by a granule. */
        if (kp.elastic()) s.va_reserved += std::max<int64_t>(0, kp.bytes() - committed);
        s.kv_chunks.block_bytes = granule;
        s.kv_chunks.total += kp.bytes() / granule;
        s.kv_chunks.committed += committed / granule;
        if (committed <= 0) continue;

        if (gen_) {
            /* A generator's KV groups are request-scoped conditioning (qwen's kv_cond); Stage 6
             * confirms nothing is reused across requests. */
            add(pre + "kv", "cond", Class::Cond, committed, [&](mp::Item& it) { it.e.pins = busy; });
            continue;
        }

        KVManager& kv = r.kv;
        int64_t used = 0, idle_agg = 0, lent = 0, state_free = 0;
        for (int32_t g = 0; g < kv.n_groups(); ++g) {
            const KVGroupPlan* p = kv.plan(g);
            if (!p) continue;
            used += kv.pool_bytes_used(g);
            if (p->paged()) {
                idle_agg += kv.cache_only_blocks(g) * p->bytes_per_block;
                lent += std::max<int64_t>(0, kv.pool_bytes_carved(g) - kv.pool_bytes(g));
            } else if (p->stateful()) {
                state_free += std::max<int64_t>(0, kv.pool_bytes(g) - kv.pool_bytes_used(g));
            }
        }

        /* Conversations: rank 0's cache indexes the chains (a follower rank holds the same block
         * ids of its own shard, and is reported in aggregate). */
        int64_t idle_conv = 0;
        if (ri == 0 && ranks_.size() == 1 && r.prefix.enabled()) {
            const int64_t bs = r.prefix.block_size();
            for (const PrefixCache::Segment& sg : r.prefix.segments()) {
                const int64_t off = sg.entries - sg.resident;
                if (sg.idle_bytes <= 0 && off <= 0) continue;
                const std::string id = sg.head.str();
                add(pre + "kv/" + id, "kv", Class::KvIdle, sg.idle_bytes, [&](mp::Item& it) {
                    it.e.state = sg.resident > 0 ? mp::State::Resident : mp::State::ParkedHost;
                    it.e.host_bytes = off * sg.entry_bytes;
                    it.e.last_use_ns = sg.used_ns;
                    it.e.source = off > 0 ? mp::Source::HostStore : mp::Source::Rebuild;
                    it.e.owner_sub = sg.head.lo;
                    it.e.depth = sg.depth;
                    it.e.unit = sg.entry_bytes;
                    it.tokens = sg.entries * bs;
                    it.conv = id;
                });
                idle_conv += sg.idle_bytes;
            }
        }
        /* What the chains did not attribute (a follower rank, or cache-only blocks outside an
         * entry) stays one idle extent, so the classes still sum to the pool. */
        const int64_t idle_rest = std::max<int64_t>(0, idle_agg - idle_conv);
        if (idle_rest > 0)
            add(pre + "kv/idle", "kv", Class::KvIdle, idle_rest, [&](mp::Item& it) { it.e.unit = 0; });
        const int64_t working = std::max<int64_t>(0, used - idle_conv - idle_rest);
        add(pre + "kv/working", "kv", Class::Working, working, none);
        if (lent > 0)
            add(pre + "kv/lent", "kv lent to experts", Class::Weights, lent, [&](mp::Item& it) {
                it.e.weight = mp::WeightKind::Layer;
                it.e.clean = true;
                it.e.source = mp::Source::Container;
            });
        /* Committed and holding nothing. Free state slots first, the rest free chunks; both
         * bounded by what is committed, since a resized pool's free blocks above its commit line
         * cost nothing. */
        const int64_t empty = std::max<int64_t>(0, committed - working - idle_conv - idle_rest - lent);
        const int64_t slots = std::min(state_free, empty);
        if (slots > 0)
            add(pre + "kv/free_states", "kv", Class::Slack, slots, [&](mp::Item& it) { it.e.slack = mp::SlackKind::StateSlots; });
        add(pre + "kv/free_chunks", "kv", Class::Slack, empty - slots, [&](mp::Item& it) { it.e.slack = mp::SlackKind::KvChunks; });
        s.kv_chunks.free += (empty - slots) / granule;

        /* Linear-state snapshots: pinned host memory, no VRAM. */
        const int64_t ck = kv.checkpoint_slots() * kv.checkpoint_bytes();
        if (ri == 0 && ck > 0)
            add(pre + "snapshots", "snapshots", Class::KvIdle, 0, [&](mp::Item& it) {
                it.e.tier = mp::Tier::HostPinned;
                it.e.host_bytes = ck;
                it.e.bytes = ck;
                it.e.source = mp::Source::Rebuild;
            });
    }
    /* Everything else the ledger holds: step staging, weight tables, LoRA slots, drafter buffers.
     * Accounted, not parkable in v1 (§6.7). */
    const int64_t rest = std::max<int64_t>(0, s.device_bytes - named);
    add("staging", "staging and other buffers", Class::Working, rest, none);
    return s;
}

}  /* namespace rad */
