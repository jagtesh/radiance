/* engine_mem.cpp -- the engine's side of the memory pressure manager (docs/MEMORY_PRESSURE.md
 * §13, core/mempress/agent.h): Stage 2's accounting and shadow plans, and Stage 3's KV executor
 * (core/mempress/x_kv.h), which parks idle conversations to the elastic host store.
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
#include "mempress/agent.h"
#include "mempress/calib.h"
#include "mempress/exec.h"
#include "mempress/hoststore.h"
#include "mempress/hostbudget.h"
#include "mempress/kvsave.h"
#include "mempress/mlink.h"
#include "manager_protocol.h"
#include "mempress/params.h"
#include "mempress/x_kv.h"
#include "server/server.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <cstdio>
#include <mutex>
#include <set>

namespace rad {

namespace {

const char* generator_kind(bool image, bool audio, bool video, bool shape) {
    return image ? "image" : audio ? "audio" : video ? "video" : shape ? "shape" : "generator";
}

}  /* namespace */

void Engine::mem_open() {
    if (mem_jobs_) return;   /* opened already (plan()'s startup claim) */
    mem_jobs_ = std::make_unique<mp::JobQueue>((size_t)std::max<int64_t>(cfg_.mem_job_queue, 1));
    mp::AgentConfig ac;
    ac.model = cfg_.served_model_name.empty() ? cfg_.model : cfg_.served_model_name;
    {
        /* serve() builds the generator; plan() only has the program. */
        const Program* pg = ranks_.empty() ? nullptr : &ranks_[0]->program;
        const bool img = gen_ ? img_gen_ != nullptr : pg && pg->is_generator();
        const bool aud = gen_ ? aud_gen_ != nullptr : pg && pg->is_audio_generator();
        const bool vid = gen_ ? vid_gen_ != nullptr : pg && pg->is_video_generator();
        const bool shp = gen_ ? shp_gen_ != nullptr : pg && pg->is_shape_generator();
        const bool emb = embedding_ || (pg && pg->pooled_buf != RAD_NULL_HANDLE);
        ac.kind = (img || aud || vid || shp) ? generator_kind(img, aud, vid, shp) : emb ? "embed" : "text";
    }
    std::string device = cfg_.mem_device;
    const std::string pci = ranks_.empty() ? std::string() : dev_pci_address(ranks_[0]->device);
    if (device.empty() && !pci.empty()) device = "/sys/bus/pci/devices/" + pci;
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
    /* Stage 4: the board. Only an engine on a card the manager measures joins it: a host backend
     * (no PCI address) or a card other than --mem-device stays standalone, so a test engine never
     * enters production's ledger. */
    std::string board_why;
    if (pci.empty()) board_why = "this engine has no PCI card";
    else if (!device.empty() && std::filesystem::path(device).filename().string() != pci)
        board_why = "this engine runs on " + pci + ", not on --mem-device " + device;
    else if (ranks_.size() != 1) board_why = "a tensor-parallel engine is not on the board in v1 (docs/MEMORY_PRESSURE.md §1)";
    if (board_why.empty()) ac.board_dir = cfg_.mem_state_dir;
    ac.port = cfg_.port;
    ac.board_poll_ms = cfg_.mem_board_poll_ms;
    ac.board_update_ms = cfg_.mem_board_update_ms;
    ac.arbitration_rounds = (int)cfg_.mem_arbitration_rounds;
    ac.park_deadline_ms = cfg_.mem_park_deadline_ms;
    ac.credit_wait_multiple = cfg_.mem_credit_wait_multiple;
    ac.credit_wait_extra_ms = cfg_.mem_credit_wait_extra_ms;
    ac.claim_timeout_ms = cfg_.mem_claim_timeout_s * 1000;
    ac.yield_after_ms = cfg_.mem_yield_after_ms;
    ac.order_history = (size_t)std::max<int64_t>(cfg_.mem_order_history, 1);
    ac.max_body = cfg_.mem_max_body_kib << 10;
    ac.exit_wait_ms = cfg_.mem_exit_wait_ms;
    ac.activate_hold_ms = cfg_.mem_activate_hold_ms;
    ac.free_poll_ms = cfg_.mem_free_poll_ms;
    ac.overhead_weight = cfg_.mem_overhead_weight;
    ac.commit_settle_ms = cfg_.mem_commit_settle_ms;
    /* The KV executor exists for a text engine with a prefix cache (mem_open_kv); its parks and
     * chunk decommits are the only reclaim before Stage 5. */
    /* --mem-vram-decommit off: nothing this engine parks gives VRAM back to the card, so it
     * advertises no executor and a foreign claim plans rung 4 (an exit) for it. Its own
     * scheduler still parks idle KV to host for blocks (reclaim_local). */
    const bool decommit = cfg_.mem_vram_decommit != "off";
    if (ac.kind == "text" && decommit) ac.executors.push_back("kv");
    /* Stage 5: the weights executor, for an engine plan() gave an elastic weights pool (a dense
     * text engine on one card). Decided before the pools exist; if the mover does not lay them out
     * in groups after all, no layer extent is ever reported and nothing parks. */
    if (elastic_weights_ && decommit) ac.executors.push_back("weights");
    /* Stage 6: the idle arena, a generator's conditioning pool, its LoRA delta. */
    {
        const Program* pg = ranks_.empty() ? nullptr : &ranks_[0]->program;
        const bool image = pg && pg->is_generator();
        /* plan() opens the agent before the arena exists: the same predicate bring-up uses
         * (engine_bringup.cpp, before Ctx::init); a park finds it not elastic and frees nothing. */
        const bool arena_ok = cfg_.mem_arena_park == "on" && ranks_.size() == 1 && VMem::supported();
        if ((mem_arena_elastic_ || arena_ok) && decommit) ac.executors.push_back("arena");
        if (image && decommit && cfg_.mem_cond_park == "on" && !pg->kv_groups.empty() && ranks_.size() == 1)
            ac.executors.push_back("cond");
        bool planes = false;
        if (pg) for (const LoraPool& lp : pg->lora_pools) planes = planes || lp.d_plane[0];
        if (image && planes && (mem_arena_elastic_ || arena_ok) && decommit && cfg_.mem_lora_park == "on")
            ac.executors.push_back("lora");
    }
    mp::AgentHooks hooks;
    hooks.account = [this] { return mem_account(); };
    /* Rung 1b: this engine's own idle KV, parked to host (x_kv). Loop thread, scheduler lock held. */
    hooks.reclaim = [this](int64_t bytes, const char* why) -> int64_t {
        if (!xkv_) return 0;
        return xkv_->park(rad_mono_ns(), bytes, why).bytes;
    };
    /* A park order (§5.4), on the loop thread: idle KV to host, then free chunks back to the card
     * once every stream has drained (I6). */
    hooks.park = [this](const mp::ParkWork& w) {
        mp::ParkDone d;
        if (!xkv_) {
            /* Stage 6 (rungs 0a, 2, 3a/3b) before layers. */
            if (w.arena_bytes > 0 || w.cond_bytes > 0 || w.delta_bytes > 0) {
                mem_park_regions(w, &d);
                d.vram_freed += d.arena_freed + d.cond_freed + d.delta_freed;
            }
            if (!w.weight_layers.empty()) {
                int64_t freed = 0;
                d.weights_groups = mem_weights_park(w.weight_layers, w.why.c_str(), &freed, &d.weights_refused);
                d.weights_freed = freed;
                d.vram_freed += freed;
            }
            return d;
        }
        auto committed = [this] {
            int64_t c = 0;
            for (auto& r : ranks_) c += r->pools.kv().committed();
            return c;
        };
        const int64_t before = committed();
        if (w.kv_bytes > 0) {
            const auto lk = sched_.hold();
            const mp::XKv::ParkResult r = xkv_->park(w.kv_cutoff_mono ? w.kv_cutoff_mono : rad_mono_ns(), w.kv_bytes,
                                                     w.why.c_str());
            d.kv_entries = r.entries;
            d.kv_bytes = r.bytes;
            d.kv_dropped = r.dropped;
            d.kv_deferred = r.deferred;
        }
        for (auto& r : ranks_) {
            if (ranks_.size() > 1) (void)rad_dev_set(r->device);
            (void)rad_stream_sync(r->ctx.stream());
            r->tierx.quiesce();
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
        {
            const auto lk = sched_.hold();
            const int64_t want = w.slack_bytes == INT64_MAX || w.kv_bytes > INT64_MAX - std::max<int64_t>(w.slack_bytes, 0)
                                     ? INT64_MAX : std::max<int64_t>(1, w.kv_bytes + w.slack_bytes);
            d.decommitted = xkv_->decommit_slack(want, 0, w.why.c_str());
        }
        if (w.state_bytes > 0) {
            const int64_t got = mem_release_states(w.state_bytes, w.why.c_str(), &d.seqs);
            d.state_released = std::max<int64_t>(0, got);
        }
        d.vram_freed = std::max<int64_t>(0, before - committed());
        /* Stage 6: the idle arena (rung 0a) after the KV (a text engine has no pool or delta). */
        if (w.arena_bytes > 0 || w.cond_bytes > 0 || w.delta_bytes > 0) {
            mem_park_regions(w, &d);
            d.vram_freed += d.arena_freed + d.cond_freed + d.delta_freed;
        }
        /* Rung 3a last (I5: every idle KV byte goes before a layer). */
        if (!w.weight_layers.empty()) {
            int64_t freed = 0;
            if (w.weight_verify && xw_) xw_->set_verify(true);
            if (w.weight_probe_ms > 0 && xw_) xw_->set_probe_ms(w.weight_probe_ms);
            d.weights_groups = mem_weights_park(w.weight_layers, w.why.c_str(), &freed, &d.weights_refused);
            d.weights_freed = freed;
            d.vram_freed += freed;
        }
        return d;
    };
    hooks.evict = [this](double idle_s) -> int64_t {
        if (!xkv_ || ranks_.empty() || !ranks_[0]->prefix.enabled()) return 0;
        const auto lk = sched_.hold();
        std::vector<BlockHash> keys;
        const uint64_t now = rad_mono_ns();
        const uint64_t cut = idle_s < 0 ? now : now - std::min<uint64_t>(now, (uint64_t)(idle_s * 1e9));
        ranks_[0]->prefix.expired_keys(cut, &keys);
        return xkv_->drop(keys, "admin");
    };
    hooks.load = [this] {
        mp::Load l;
        if (server::Server* s = mem_srv_.load()) {
            l.admitted = s->in_flight();
            l.waiting = s->waiting();
        }
        return l;
    };
    hooks.hold = [this](bool on) {
        if (server::Server* s = mem_srv_.load()) s->hold_admission(on);
    };
    hooks.try_exit = [this] {
        server::Server* s = mem_srv_.load();
        return s ? s->try_exit() : true;
    };
    hooks.exit = [this] { request_stop(); };
    /* radiance manager's event stream (docs/MANAGER.md §12, phase 3b): this engine's extents and
     * its arbiter's plans, for the manager's shadow plans. */
    if (cfg_.mem_kv_hot_cache)
        if (mp::ManagerLink* link = mp::ManagerLink::get()) {
            hooks.manager_event = [link](const std::string& line) { (void)link->send(line); };
            /* Large pinned host allocations claim host RAM from the manager first (the pool gives
             * back before the engine allocates; a 1536^2 krea2 render was OOM-killed otherwise). */
            /* --mem-arbiter manager (phase 3c): VRAM claims decided by the manager, not the board. */
            /* Only for an engine the board would have taken (one rank, on --mem-device): any other
             * claims from nobody, as before. */
            if (cfg_.mem_arbiter == "manager" && board_why.empty()) {
                hooks.manager_claim = [link](const std::string& id, int64_t bytes, const std::string& why,
                                             int64_t timeout_ms, mp::ClaimResult* res) -> bool {
                    std::string w = why;
                    for (char& c : w) if (c == '\n' || c == '\r') c = ' ';
                    const std::string ans = link->request(fmt("%s %s %lld %s\n", RAD_MANAGER_CLAIM, id.c_str(),
                                                              (long long)bytes, w.c_str()), id, timeout_ms + 5000);
                    if (ans.empty()) {
                        if (!link->alive()) return false;   /* the link is dead: only its own budget (claim_sync) */
                        res->granted = false;
                        res->why = "the manager did not answer within the claim timeout";
                        return true;
                    }
                    char word[16] = {}, idb[64] = {};
                    long long a = 0, b = 0, c = 0, d = 0;
                    int pos = 0;
                    if (std::sscanf(ans.c_str(), "%15s %63s %lld %lld %lld %lld %n", word, idb, &a, &b, &c, &d, &pos) >= 6 &&
                        !std::strcmp(word, RAD_MANAGER_GRANT)) {
                        res->granted = true;
                        res->rounds = (int)b;
                        res->exits = (int)c;
                        res->freed = d;
                        res->why = pos > 0 ? ans.substr((size_t)pos) : std::string("granted");
                    } else {
                        res->granted = false;
                        std::sscanf(ans.c_str(), "%15s %63s %lld %n", word, idb, &a, &pos);
                        res->shortfall = a;
                        res->why = pos > 0 ? ans.substr((size_t)pos) : ans;
                    }
                    while (!res->why.empty() && (res->why.back() == '\n' || res->why.back() == ' ')) res->why.pop_back();
                    return true;
                };
                hooks.manager_claim_done = [link](const std::string& id) {
                    (void)link->send(fmt("%s %s\n", RAD_MANAGER_DONE, id.c_str()));
                };
            }
            mp::host_budget().set_claim(
                [link](int64_t bytes, const char*) { (void)link->ask(RAD_MANAGER_PURPOSE_HOST, bytes, 3000); },
                cfg_.mem_host_claim_min_mib << 20);
        }
    const std::string calib = ac.calib_source;
    const std::string board_dir = ac.board_dir;
    mem_agent_ = std::make_unique<mp::Agent>(std::move(ac), std::move(hooks), mem_jobs_.get());
    std::string jerr;
    /* A worker whose claims radiance manager decides does not join the board (docs/MANAGER.md §14:
     * one arbiter): its claims, its reports (EVENT extents) and its orders use the control socket
     * and its loopback port only. --mem-arbiter board is the rollback of the whole worker. */
    const bool managed = mem_agent_->arbitrated();
    if (managed) {
        board_why = "radiance manager arbitrates";
    } else if (!board_dir.empty() && !mem_agent_->join(&jerr)) {
        RAD_ERR("mem: %s", jerr.c_str());
        mem_board_error_ = jerr;
    }
    mem_agent_->start();
    /* A KV chunk the card refuses is claimed (§6.3). */
    for (auto& r : ranks_)
        r->kv.set_commit_short_hook([this](int64_t bytes) {
            if (mem_agent_) mem_agent_->claim_async(bytes, "a KV chunk the card refused");
        });
    if (managed)
        RAD_INFO("mem: agent: claims arbitrated by radiance manager (no board); extents pushed to it and refreshed every "
                 "%lld ms, GET /admin/mem; tiers measured every %lld ms on %s; calibration from %s",
                 (long long)cfg_.mem_account_ms, (long long)cfg_.mem_probe_ms, device.c_str(), calib.c_str());
    else if (mem_agent_->on_board())
        RAD_INFO("mem: agent (Stage 4): on the board %s; claims arbitrate across engines (idle KV parks, free KV "
                 "chunks decommit, the least recently used idle engine stops when that is not enough); tiers measured "
                 "every %lld ms on %s; calibration from %s",
                 board_dir.c_str(), (long long)cfg_.mem_probe_ms, device.c_str(), calib.c_str());
    else
        RAD_INFO("mem: agent (Stage 4, standalone: %s): extents refreshed every %lld ms, GET /admin/mem; idle KV is "
                 "parked to the host store and restored on a hit; calibration from %s",
                 board_why.empty() ? (jerr.empty() ? "no board" : jerr.c_str()) : board_why.c_str(),
                 (long long)cfg_.mem_account_ms, calib.c_str());
}

int Engine::mem_startup_claim(int64_t demand, const std::string& detail) {
    mem_open();
    if (!mem_board_error_.empty()) {
        RAD_ERR("startup stopped: the memory board refuses this engine: %s", mem_board_error_.c_str());
        return RAD_E_STATE;
    }
    if (!mem_agent_ || !mem_agent_->arbitrated()) return RAD_OK;
    const int64_t learned = mem_agent_->observed_overhead();
    mem_startup_demand_ = demand;
    const int64_t want = demand + learned;
    const mp::ClaimResult r = mem_agent_->claim_sync(want, "the startup of " + (cfg_.served_model_name.empty() ? cfg_.model : cfg_.served_model_name),
                                                     cfg_.mem_claim_timeout_s * 1000);
    if (!r.granted) {
        RAD_ERR("startup stopped: the memory manager could not make room for this engine (M8): %s.\n"
                "  startup demand  %s (%s)\n  learned overhead %s\n  short by        %s",
                r.why.c_str(), humanb(demand).c_str(), detail.c_str(), humanb(learned).c_str(), humanb(r.shortfall).c_str());
        return RAD_E_NOMEM;
    }
    mem_startup_id_ = r.id;
    {
        int64_t dev = 0;
        rad_dev_alloc_totals(RAD_MEM_DEVICE, &dev, nullptr);
        mem_startup_base_ = dev + rad_dev_vmem_committed();
    }
    decide("startup claim",
           fmt("%s granted in %lld ms (%s)", humanb(want).c_str(), (long long)r.waited_ms, r.why.c_str()),
           fmt("demand %s: %s; learned overhead %s", humanb(demand).c_str(), detail.c_str(), humanb(learned).c_str()));
    return RAD_OK;
}

/* The KV carve's share of the startup claim (M8): what the carve is about to back. Committing
 * until serve(), like the startup claim. */
int Engine::mem_carve_claim(int64_t bytes) {
    if (!mem_agent_ || !mem_agent_->arbitrated() || bytes <= 0) return RAD_OK;
    /* The startup claim's part not committed yet (the arena is allocated after the carve, at
     * Ctx::init): an engine's own committing claim is not counted against its next claim, so the
     * carve would otherwise be granted the room the arena was promised, and the arena's commit
     * would then fail. */
    int64_t pending = 0;
    if (!mem_startup_id_.empty()) {
        int64_t dev = 0;
        rad_dev_alloc_totals(RAD_MEM_DEVICE, &dev, nullptr);
        pending = std::max<int64_t>(0, mem_startup_demand_ - (dev + rad_dev_vmem_committed() - mem_startup_base_));
    }
    const mp::ClaimResult r = mem_agent_->claim_sync(bytes + pending, "the KV carve of " + (cfg_.served_model_name.empty() ? cfg_.model : cfg_.served_model_name) +
                                                     (pending > 0 ? " (with " + humanb(pending) + " of the startup claim still to commit)" : std::string()),
                                                     cfg_.mem_claim_timeout_s * 1000);
    if (!r.granted) {
        RAD_ERR("startup stopped: the memory manager could not make room for this engine's KV cache (%s): %s; short by %s",
                humanb(bytes).c_str(), r.why.c_str(), humanb(r.shortfall).c_str());
        return RAD_E_NOMEM;
    }
    mem_carve_id_ = r.id;
    mem_startup_demand_ += bytes;
    return RAD_OK;
}

void Engine::mem_serving(server::Server* srv) {
    mem_srv_.store(srv);
    if (!mem_agent_) return;
    if (!mem_startup_id_.empty()) {
        /* Everything the startup claim covered is committed by now: learn the overhead, and let
         * the next claim count this engine's memory as spent rather than claimed. */
        int64_t dev = 0;
        rad_dev_alloc_totals(RAD_MEM_DEVICE, &dev, nullptr);
        mem_agent_->record_startup(mem_startup_demand_, dev + rad_dev_vmem_committed());
        mem_agent_->claim_done(mem_startup_id_);
        mem_startup_id_.clear();
    }
    if (!mem_carve_id_.empty()) {
        mem_agent_->claim_done(mem_carve_id_);
        mem_carve_id_.clear();
    }
    if (srv) mem_agent_->set_ready();
}

void Engine::mem_close() {
    mem_srv_.store(nullptr);
    if (mem_agent_) mem_agent_->stop();
    mem_agent_.reset();
    if (mem_jobs_) mem_jobs_->close();
}

/* One sequence's linear-state backing (every stateful group, every copy), 0 for a model with no
 * per-sequence state. */
int64_t Engine::mem_state_slot_bytes(Rank& r) {
    KVManager& kv = r.kv;
    const int64_t n = std::max<int64_t>(cfg_.max_seqs, 1);   /* the slots' size, whatever the limit now */
    if (n < 2 || !r.pools.kv().elastic()) return 0;
    return std::max<int64_t>(0, (kv.bytes_for(0, n) - kv.bytes_for(0, 1)) / (n - 1));
}

/* The runtime sequence limit: KVManager::resize at the cache's standing capacity with `want`
 * sequences, and the scheduler told. Lowering it takes the backing from the state slots above it
 * (rung 0a); raising it commits them again, and a commit the card refuses is the caller's claim.
 * Nothing changes while running requests hold a slot above the new limit. Loop thread. */
Engine::SeqResize Engine::mem_resize_sequences(int64_t want) {
    SeqResize out;
    const auto guard = sched_.hold();
    auto& rank = *ranks_[0];
    auto& kv = rank.kv;
    auto& pool = rank.pools.kv();
    const int64_t model_context = cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train;
    int64_t maximum = INT64_MAX, granularity = 1;
    for (const auto& p : kv.plans()) {
        if (p.kind == RAD_KV_FULL && !p.zero) maximum = std::min(maximum, p.n_blocks * p.block_size);
        if (p.paged()) granularity = std::max(granularity, p.block_size);
    }
    if (ranks_.size() != 1 || !pool.elastic() || maximum == INT64_MAX) {
        out.status = 501;
        out.error = "requires single-rank elastic KV";
        return out;
    }
    const int64_t max_seqs = std::max<int64_t>(cfg_.max_seqs, 1);
    if (want <= 0 || want > max_seqs) {
        out.status = 400;
        out.error = "a sequence limit outside 1.." + std::to_string(max_seqs);
        return out;
    }
    const int64_t capacity = sched_.runtime_capacity() > 0 ? sched_.runtime_capacity() : maximum;
    const int64_t context = std::min<int64_t>(model_context, capacity - granularity);
    if (context <= 0) {
        out.status = 400;
        out.error = "the context limit exceeds the shared cache capacity";
        return out;
    }
    if (sched_.runtime_reserved() > capacity || sched_.runtime_longest() > context) {
        out.status = 409;
        out.error = "active request reservations prevent resize; retry after they finish";
        return out;
    }
    if (rad_stream_sync(rank.ctx.stream()) < 0) {
        out.status = 400;
        out.error = "compute stream failed to synchronize";
        return out;
    }
    int result = kv.resize(capacity, want);
    /* With no request waiting, running or preempted, a slot above the count is a leftover (the
     * scheduler's own rule for an idle engine); put it back and try once more. */
    if (result == RAD_E_FULL && want < kv.runtime_seqs() && sched_.runtime_reserved() == 0 &&
        kv.release_idle_states() > 0)
        result = kv.resize(capacity, want);
    if (result == RAD_E_FULL && want < kv.runtime_seqs()) {
        /* Nothing was changed: a live sequence holds a state slot above the new count. */
        out.status = 409;
        out.error = "active sequences hold state above the new sequence limit; retry after they finish";
        return out;
    }
    if (result < 0) {
        out.status = 409;
        out.error = rad_strerror(result);
        /* If an unmap failed after lowering logical limits, publish the smaller admission policy
         * too. Never advertise a larger cap than the allocator. */
        if (kv.runtime_tokens() > 0)
            sched_.runtime_policy(std::min<int64_t>(context, kv.runtime_tokens() - granularity), kv.runtime_tokens(),
                                  granularity, false, std::min(sched_.runtime_seqs(), kv.runtime_seqs()));
        memory_context_limit_.store(sched_.runtime_context());
        return out;
    }
    sched_.runtime_policy(context, capacity, granularity, false, want);
    memory_context_limit_.store(context);
    return out;
}

/* Rung 0a for state slots (docs/MEMORY_PRESSURE.md §2.2): an idle engine lowers its sequence
 * limit so the slots above it lose their backing (mem_resize_sequences), keeping at least one. Loop thread. Returns bytes released. */
int64_t Engine::mem_release_states(int64_t bytes, const char* why, int64_t* seqs_out) {
    if (ranks_.size() != 1 || bytes <= 0) return 0;
    Rank& r = *ranks_[0];
    const int64_t per = mem_state_slot_bytes(r);
    const int64_t n = r.kv.runtime_seqs();
    if (per <= 0 || n <= 1) return 0;
    const int64_t drop = std::min<int64_t>(n - 1, (bytes + per - 1) / per);
    const int64_t want = n - drop;
    const int64_t before = r.pools.kv().committed();
    const SeqResize res = mem_resize_sequences(want);
    const int64_t got = std::max<int64_t>(0, before - r.pools.kv().committed());
    if (res.status >= 400) {
        RAD_INFO("mem: state slots for %s not released: %s", why ? why : "a park order", res.error.c_str());
        return got;
    }
    if (seqs_out) *seqs_out = r.kv.runtime_seqs();
    RAD_INFO("mem: park slack state_slots %s: sequence limit %lld -> %lld for %s [rung 0a]", humanb(got).c_str(),
             (long long)n, (long long)r.kv.runtime_seqs(), why ? why : "a park order");
    return got;
}

/* The sequence limit comes back when requests wait for it: the slots are recommitted, and a
 * commit the card refuses becomes a claim (§6.3), retried at most once a second. Loop thread. */
void Engine::mem_regrow_states() {
    if (!mem_agent_ || ranks_.size() != 1 || gen_) return;
    Rank& r = *ranks_[0];
    const int64_t max_seqs = std::max<int64_t>(cfg_.max_seqs, 1);
    const int64_t n = r.kv.runtime_seqs();
    if (n >= max_seqs) return;
    const SchedMetrics m = sched_.observed_metrics();
    if (m.queue_depth <= 0 || m.running < sched_.runtime_seqs()) return;
    const uint64_t now = rad_mono_ns();
    if (now - mem_regrow_ns_ < 1000000000ull) return;
    mem_regrow_ns_ = now;
    const int64_t want = std::min<int64_t>(max_seqs, n + std::max<int64_t>(1, m.queue_depth));
    if (mem_resize_sequences(want).status < 400) {
        RAD_INFO("mem: sequence limit %lld -> %lld: %lld requests were waiting", (long long)n,
                 (long long)r.kv.runtime_seqs(), (long long)m.queue_depth);
        return;
    }
    const int64_t per = std::max<int64_t>(mem_state_slot_bytes(r), 1 << 20);
    mem_agent_->claim_async(per * (want - n), "state slots for waiting requests");
}

/* Rung 3a on this engine (M1/M2), on the loop thread with nothing issued ahead: refused if a
 * request is admitted, waiting or just arrived (I1); otherwise the scheduler stops planning
 * (atomically with submissions), every stream that could read a weight drains (I6), and the named
 * groups are decommitted deepest first. Returns the groups parked. */
/* Parked layers keep a RAM copy in radiance manager's pool (docs/MANAGER.md §7.2): room asked for on
 * the control socket at a park; the manager takes it back with RECLAIM layers. Wired at the first
 * park (the weights executor exists only after the load, the board before it). */
static void wire_weights_ram(mp::XWeights* xw, const Config& cfg) {
    if (!xw || xw->ram_on() || !xw->enabled() || !cfg.mem_weights_ram || !cfg.mem_kv_hot_cache) return;
    mp::ManagerLink* link = mp::ManagerLink::get();
    if (!link) return;
    xw->enable_ram((int)cfg.mem_weights_ram_streams);
    xw->set_ram_source([link](int64_t bytes) { return link->ask(RAD_MANAGER_PURPOSE_LAYERS, bytes, 1000); });
    link->on_reclaim([xw](const std::string& purpose) -> int64_t {
        return purpose == RAD_MANAGER_PURPOSE_LAYERS ? xw->drop_ram("the manager reclaimed it") : 0;
    });
    RAD_INFO("mem: parked layers keep a RAM copy in the manager's pool (--mem-weights-ram on)");
}

int Engine::mem_weights_park(const std::vector<int32_t>& layers, const char* why, int64_t* freed, std::string* refused) {
    if (freed) *freed = 0;
    if (!xw_ || !xw_->enabled()) { if (refused) *refused = "unsupported"; return 0; }
    wire_weights_ram(xw_.get(), cfg_);
    std::string why_not;
    if (!mem_quiesce_for_park(why, &why_not)) {
        if (refused) *refused = why_not;
        RAD_INFO("mem: weights park for %s refused: this engine has a request (I1)", why ? why : "a park order");
        return 0;
    }
    if (mem_agent_) mem_agent_->set_weights_state(mp::Agent::Weights::Parking);
    const mp::XWeights::ParkResult pr = xw_->park(layers, why);
    if (refused) *refused = pr.refused;
    if (freed) *freed = pr.bytes;
    mem_after_park();
    return pr.groups;
}

/* ------------------------------------------------------------------ Stage 6: arena, cond, delta
 *
 * docs/MEMORY_PRESSURE.md §6.7 and §7. What parks, all while the engine is idle (I1):
 *   arena  the activation arena's transient region and scratch (Arena::park_from above the fixed
 *          region): nothing in it outlives a step, so it comes back by commit alone (rung 0a);
 *   cond   a generator's KV pool, its request-scoped conditioning (qwen's kv_cond: the driver
 *          adds a sequence per request and frees it at the end, and generators have no prefix
 *          cache, so nothing is reused across requests): dropped, never copied (rung 2);
 *   delta  a generator's LoRA delta planes, PERSIST buffers in the arena's fixed region: the stack
 *          is unpublished so no pass can name it, the planes are decommitted, and the next request
 *          naming the stack composes it again, reading the delta cache (clean, rung 3a) or
 *          rebuilding it (rung 3b; no D2H copy: host RAM is the scarcer tier here).
 * The arena and the pool come back with any parked layers in mem_weights_tick, under one claim;
 * nothing runs (the scheduler's runnable_ gate, the generator loop's gate) until they have. */

bool Engine::mem_quiesce_for_park(const char* why, std::string* refused) {
    (void)why;
    server::Server* srv = mem_srv_.load();
    const bool requests = srv && (srv->in_flight() > 0 || srv->waiting() > 0);
    const bool gen_busy = gen_ && gen_->queued() + gen_->running() > 0;
    if (requests || gen_busy || (mem_agent_ && mem_agent_->activated_recently()) || (!gen_ && !sched_.pause_if_idle())) {
        if (refused) *refused = "activated";
        return false;
    }
    for (auto& r : ranks_) {
        if (ranks_.size() > 1) (void)rad_dev_set(r->device);
        (void)rad_stream_sync(r->ctx.stream());
        if (RadStream ms = r->mover.transfer_stream()) (void)rad_stream_sync(ms);
        r->tierx.quiesce();
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    return true;
}

bool Engine::mem_any_parked() const {
    return (xw_ && xw_->any_parked()) || mem_arena_parked_ || mem_arena_short_ > 0 || mem_cond_parked_ || mem_state_parked_;
}

void Engine::mem_after_park() {
    const bool parked = mem_any_parked();
    if (!gen_) sched_.set_runnable(!parked);
    if (mem_agent_)
        mem_agent_->set_weights_state(parked ? mp::Agent::Weights::Parked : mp::Agent::Weights::Resident);
}

int64_t Engine::mem_regions_parked() const {
    int64_t arena = mem_arena_parked_ ? mem_arena_freed_ : 0;
    /* Stage 6b: with per-request levels, only what the live requests' level needs (nothing while
     * none is queued: the level is not known yet). */
    if (gen_levels_ && gen_ && (mem_arena_parked_ || mem_arena_short_ > 0)) {
        const int64_t need = gen_->rows_needed();
        arena = need > 0 ? gen_level_shortfall(gen_level_for(need)) : 0;
    }
    return arena + (mem_cond_parked_ ? mem_cond_freed_ : 0) + (mem_state_parked_ ? mem_state_freed_ : 0);
}

void Engine::mem_find_delta_runs() {
    mem_delta_runs_.clear();
    if (ranks_.size() != 1 || !mem_arena_elastic_) return;
    const Program& P = ranks_[0]->program;
    std::set<rad_buf> planes;
    for (const LoraPool& lp : P.lora_pools)
        for (rad_buf b : lp.d_plane) if (b) planes.insert(b);
    if (planes.empty()) return;
    /* The fixed region's buffers by offset: a run is consecutive delta planes with no other
     * buffer between them, so decommitting it (rounded inward) never touches another buffer. */
    std::vector<std::pair<int64_t, size_t>> fixed;
    for (size_t i = 1; i < P.buffers.size(); ++i) {
        const BufferInfo& bi = P.buffers[i];
        if (bi.decl.domain == RAD_DOMAIN_HOST || bi.decl.kind == RAD_BUF_TRANSIENT || bi.arena_offset < 0) continue;
        fixed.push_back({ bi.arena_offset, i });
    }
    std::sort(fixed.begin(), fixed.end());
    bool prev_plane = false;
    for (const auto& [off, i] : fixed) {
        const BufferInfo& bi = P.buffers[i];
        const bool plane = planes.count((rad_buf)i) > 0;
        if (plane && prev_plane) mem_delta_runs_.back().second = off + bi.bytes - mem_delta_runs_.back().first;
        else if (plane) mem_delta_runs_.push_back({ off, bi.bytes });
        prev_plane = plane;
    }
    int64_t total = 0;
    for (const auto& r : mem_delta_runs_) total += r.second;
    RAD_INFO("mem: the LoRA delta planes are %s in %zu run%s of the arena's fixed region; they park under another "
             "engine's claim (--mem-lora-park %s)", humanb(total).c_str(), mem_delta_runs_.size(),
             mem_delta_runs_.size() == 1 ? "" : "s", cfg_.mem_lora_park.c_str());
}

int64_t Engine::mem_park_delta_locked(const char* why, std::string* refused) {
    if (mem_delta_runs_.empty() || mem_delta_parked_ || !mem_arena_elastic_) return 0;
    Rank& r = *ranks_[0];
    std::string key;
    bool keep_published = false;
    {
        std::lock_guard<std::mutex> lk(mem_delta_mu_);
        key = mem_delta_key_;
        /* A clean delta keeps its stack published: marked parked here, with no hold on it, in one
         * step under mem_delta_mu_, so gen_lora_acquire either sees the mark (and reads the planes
         * back first) or its hold is seen here. */
        if (!key.empty() && mem_delta_clean_ && mem_delta_slot_ >= 0) {
            if (lora_table_.in_flight(key) > 0) {
                if (refused) *refused = "a request holds the LoRA stack";
                return 0;
            }
            mem_delta_parked_ = true;
            mem_delta_parked_stack_ = key;
            mem_delta_parked_slot_ = mem_delta_slot_;
            keep_published = true;
        }
    }
    if (!key.empty() && !keep_published) {
        if (lora_table_.in_flight(key) > 0) {
            if (refused) *refused = "a request holds the LoRA stack";
            return 0;
        }
        int in_flight = 0;
        std::string err;
        if (lora_table_.unload(key, &in_flight, &err) == RAD_OK && in_flight > 0) {
            /* A request took a hold between the check and the unload: it keeps the planes (the
             * slot drains), and nothing parks. */
            if (refused) *refused = "a request holds the LoRA stack";
            return 0;
        }
    }
    for (LoraPool& lp : r.program.lora_pools) lp.delta_slot = -1;
    int64_t got = 0;
    for (const auto& [off, bytes] : mem_delta_runs_) got += r.ctx.arena().decommit_range(off, bytes);
    bool clean = false;
    {
        std::lock_guard<std::mutex> lk(mem_delta_mu_);
        clean = mem_delta_clean_;
        mem_delta_key_.clear();
        mem_delta_parked_ = true;
        mem_delta_freed_ = got;
    }
    ++mem_delta_parks_;
    RAD_INFO("mem: park lora delta %s%s for %s [rung %s]", humanb(got).c_str(),
             key.empty() ? " (no stack loaded)" : clean ? " (the next request reads the delta cache)" : " (the next request rebuilds it)",
             why ? why : "a park order", key.empty() ? "0a" : clean ? "3a" : "3b");
    return got;
}

/* HTTP thread, lora_mu_ held, before a delta is written into the planes: commit them again, under
 * a claim when the engine is on the board. */
int Engine::mem_ensure_delta_locked(std::string* err, bool keep_mark) {
    bool parked;
    {
        std::lock_guard<std::mutex> lk(mem_delta_mu_);
        parked = mem_delta_parked_;
    }
    if (!parked || ranks_.empty()) return RAD_OK;
    Rank& r = *ranks_[0];
    int64_t need = 0;
    for (const auto& run : mem_delta_runs_) need += run.second;
    std::string claim;
    if (mem_agent_ && mem_agent_->arbitrated()) {
        const mp::ClaimResult cr = mem_agent_->claim_sync(need, "the LoRA delta planes of " +
                                                              (cfg_.served_model_name.empty() ? cfg_.model : cfg_.served_model_name),
                                                          cfg_.mem_claim_timeout_s * 1000);
        if (!cr.granted) {
            if (err) *err = "no memory for the LoRA delta: " + cr.why;
            return RAD_E_NOMEM;
        }
        claim = cr.id;
    }
    int rc = RAD_OK;
    for (const auto& [off, bytes] : mem_delta_runs_)
        if (rc == RAD_OK) rc = r.ctx.arena().commit_range(off, bytes);
    if (!claim.empty()) mem_agent_->claim_done(claim);
    if (rc < 0) {
        if (err) *err = std::string("committing the LoRA delta planes failed: ") + rad_strerror(rc);
        return rc;
    }
    if (keep_mark) return RAD_OK;   /* the caller clears the mark once the planes are read back */
    std::lock_guard<std::mutex> lk(mem_delta_mu_);
    mem_delta_parked_ = false;
    mem_delta_freed_ = 0;
    /* A stack parked published whose planes are now being written by another load is gone. */
    if (!mem_delta_parked_stack_.empty()) {
        mem_delta_parked_stack_.clear();
        mem_delta_parked_slot_ = -1;
    }
    return RAD_OK;
}

void Engine::mem_park_regions(const mp::ParkWork& w, mp::ParkDone* d) {
    if (ranks_.size() != 1) { d->regions_refused = "unsupported"; return; }
    std::string refused;
    if (!mem_quiesce_for_park(w.why.c_str(), &refused)) {
        d->regions_refused = refused;
        RAD_INFO("mem: arena/cond/delta park for %s refused: this engine has a request (I1)", w.why.c_str());
        return;
    }
    Rank& r = *ranks_[0];
    if (w.arena_bytes > 0 && mem_arena_elastic_) {
        if (r.mover.loan(Mover::kLendArena) > 0 || r.stager.enabled()) {
            refused = "the arena is lent or stages experts";
        } else {
            const int64_t got = r.ctx.arena().park_from(r.program.arena_fixed_bytes);
            mem_arena_short_ = 0;   /* Stage 6b: the restore picks the level again */
            if (got > 0) {
                mem_arena_parked_ = true;
                mem_arena_freed_ += got;
                ++mem_arena_parks_;
                RAD_INFO("mem: park arena %s (the transient region above %s of fixed buffers) for %s [rung 0a]",
                         humanb(got).c_str(), humanb(r.program.arena_fixed_bytes).c_str(), w.why.c_str());
            }
            d->arena_freed += got;
            /* --mem-gen-park-state: a generator with no request holds nothing in its fixed region
             * but the LoRA delta planes (their own park): the latents, the conditioning store and
             * the references are written by each request before they are read. */
            if (gen_ && gen_->queued() + gen_->running() == 0 && cfg_.mem_gen_park_state == "on" && !mem_state_parked_) {
                Arena& A = r.ctx.arena();
                const int64_t g = Arena::granule();
                /* Kept: the granules of every buffer an adapter owns, which outlive a request: the
                 * delta planes (their own park), the runtime LoRA factors and scales, the LoKr
                 * operands (krea2's stack: parking its LoKr operands changed the next image). */
                std::vector<std::pair<int64_t, int64_t>> keep;
                auto keep_buf = [&](rad_buf bf) {
                    if (!bf || (size_t)bf >= r.program.buffers.size()) return;
                    const BufferInfo& bi = r.program.buffers[(size_t)bf];
                    if (bi.arena_offset < 0 || bi.decl.domain == RAD_DOMAIN_HOST) return;
                    keep.push_back({ bi.arena_offset / g * g, (bi.arena_offset + bi.bytes + g - 1) / g * g });
                };
                for (const LoraPool& lp : r.program.lora_pools) {
                    keep_buf(lp.a); keep_buf(lp.b); keep_buf(lp.scale);
                    for (rad_buf d : lp.d_plane) keep_buf(d);
                }
                for (const LokrPool& kp : r.program.lokr_pools) { keep_buf(kp.w1); keep_buf(kp.w2); }
                std::sort(keep.begin(), keep.end());
                const int64_t end = r.program.arena_fixed_bytes / g * g;
                int64_t at = 0, freed = 0;
                mem_state_ranges_.clear();
                auto drop = [&](int64_t lo, int64_t hi) {
                    if (hi <= lo) return;
                    const int64_t f = A.decommit_range(lo, hi - lo);
                    if (f > 0) { freed += f; mem_state_ranges_.push_back({ lo, hi - lo }); }
                };
                for (const auto& [lo, hi] : keep) {
                    drop(at, std::min(lo, end));
                    at = std::max(at, hi);
                }
                drop(at, end);
                if (freed > 0) {
                    mem_state_parked_ = true;
                    mem_state_freed_ = freed;
                    d->arena_freed += freed;
                    RAD_INFO("mem: park generator state %s (the fixed region's request-scoped buffers; no request is in "
                             "flight) for %s [rung 0a]", humanb(freed).c_str(), w.why.c_str());
                }
            }
            /* Delta planes that hold no stack are contentless arena pages too. */
            if (!mem_delta_runs_.empty() && cfg_.mem_lora_park == "on") {
                std::unique_lock<std::mutex> lk(lora_mu_, std::try_to_lock);
                bool empty = false;
                {
                    std::lock_guard<std::mutex> dk(mem_delta_mu_);
                    empty = mem_delta_key_.empty() && !mem_delta_parked_;
                }
                if (lk.owns_lock() && empty) d->arena_freed += mem_park_delta_locked(w.why.c_str(), nullptr);
            }
        }
    }
    if (w.cond_bytes > 0 && gen_ && cfg_.mem_cond_park == "on") {
        Pool& kp = r.pools.kv();
        if (kp.elastic() && kp.committed() > 0) {
            if (!mem_cond_parked_) mem_cond_used_ = kp.used();
            const int64_t before = kp.committed();
            const int st = kp.decommit(0, kp.bytes());
            const int64_t got = std::max<int64_t>(0, before - kp.committed());
            if (st < 0) RAD_WARN("mem: dropping the conditioning pool failed part way: %s", rad_strerror(st));
            if (got > 0) {
                mem_cond_parked_ = true;
                mem_cond_freed_ += got;
                ++mem_cond_parks_;
                RAD_INFO("mem: drop cond %s (request-scoped conditioning, nothing copied) for %s [rung 2]", humanb(got).c_str(),
                         w.why.c_str());
            }
            d->cond_freed += got;
        }
    }
    if (w.delta_bytes > 0 && cfg_.mem_lora_park == "on" && !mem_delta_runs_.empty()) {
        /* A delta build holds lora_mu_ for seconds; it is a request, so this engine is not idle
         * then anyway. */
        std::unique_lock<std::mutex> lk(lora_mu_, std::try_to_lock);
        if (!lk.owns_lock()) refused = "a LoRA stack is loading";
        else d->delta_freed += mem_park_delta_locked(w.why.c_str(), &refused);
    }
    if (w.arena_bytes > 0 && d->arena_freed == 0)
        RAD_INFO("mem: the arena gave nothing back for %s: %s", w.why.c_str(),
                 !mem_arena_elastic_ ? "it is not elastic" : mem_arena_parked_ ? "it is parked already"
                 : !refused.empty() ? refused.c_str() : "no whole granule above the fixed region");
    d->regions_refused = refused;
    mem_after_park();
}

int Engine::mem_restore_regions(const char* why) {
    if (!mem_arena_parked_ && !mem_cond_parked_ && mem_arena_short_ == 0 && !mem_state_parked_) return RAD_OK;
    const uint64_t t0 = rad_mono_ns();
    Rank& r = *ranks_[0];
    const int64_t bytes = mem_regions_parked();
    if (mem_state_parked_) {
        for (const auto& [o, n] : mem_state_ranges_)
            if (const int rc = r.ctx.arena().commit_range(o, n); rc < 0) {
                RAD_WARN("mem: committing the generator's state again failed: %s", rad_strerror(rc));
                return rc;
            }
        mem_state_parked_ = false;
        mem_state_freed_ = 0;
        mem_state_ranges_.clear();
    }
    if (gen_levels_ && gen_ && (mem_arena_parked_ || mem_arena_short_ > 0)) {
        /* Stage 6b: the level the live requests need, committed alone. With none queued yet (a
         * request line was parsed) the arena waits parked for the request. */
        const int64_t need = gen_->rows_needed();
        if (need > 0) {
            const int rc = gen_level_apply(gen_level_for(need), why ? why : "a request");
            if (rc < 0) return rc;
            mem_arena_parked_ = false;
            mem_arena_freed_ = 0;
        }
    } else if (mem_arena_parked_) {
        const int64_t off = r.program.arena_fixed_bytes;
        const int rc = r.ctx.arena().commit_range(off, r.ctx.arena().bytes() - off);
        if (rc < 0) {
            RAD_WARN("mem: committing the arena again failed: %s", rad_strerror(rc));
            return rc;
        }
        mem_arena_parked_ = false;
        mem_arena_freed_ = 0;
    }
    if (mem_cond_parked_) {
        const int rc = r.pools.kv().commit(0, mem_cond_used_);
        if (rc < 0) {
            RAD_WARN("mem: committing the conditioning pool again failed: %s", rad_strerror(rc));
            return rc;
        }
        VMem::settle(true);
        mem_cond_parked_ = false;
        mem_cond_freed_ = 0;
    }
    ++mem_region_restores_;
    mem_region_restore_us_ = (int64_t)((rad_mono_ns() - t0) / 1000);
    RAD_INFO("mem: restored %s of arena and conditioning pool in %.1f ms for %s", humanb(bytes).c_str(),
             mem_region_restore_us_ / 1000.0, why ? why : "a request");
    return RAD_OK;
}

/* M3/M4: parked layers come back when a request waits (or a request line was just parsed, so the
 * read overlaps the body and tokenisation, §8.3). The claim for their bytes arbitrates on the
 * agent's own thread; once granted, the groups are committed and read here, in ascending layer
 * order, and the scheduler plans again. A restore that fails leaves them parked and is retried
 * after a pause; three in a row stop the engine (llama-swap starts it afresh on its next request). */
void Engine::mem_weights_tick() {
    const bool layers = xw_ && xw_->any_parked();
    if (!layers && !mem_arena_parked_ && !mem_cond_parked_ && mem_arena_short_ == 0 && !mem_state_parked_) return;
    server::Server* srv = mem_srv_.load();
    const bool want = (srv && (srv->in_flight() > 0 || srv->waiting() > 0)) ||
                      (mem_agent_ && mem_agent_->activated_recently()) ||
                      (gen_ ? gen_->queued() > 0 : sched_.observed_metrics().queue_depth > 0);
    const uint64_t now = rad_mono_ns();
    /* One claim for everything that parked: the layers, the arena and the conditioning pool. */
    const int64_t regions = mem_regions_parked();
    const int64_t bytes = (layers ? xw_->parked_bytes() : 0) + regions;
    if (!mem_restore_claiming_) {
        if (!want || now < mem_restore_retry_ns_) return;
        /* Stage 6b: only a parked arena whose level is not known yet (no request queued): wait. */
        if (bytes == 0 && !layers && !mem_cond_parked_) return;
        if (mem_agent_ && mem_agent_->arbitrated()) {
            const std::string what = layers && regions > 0 ? "parked layers, arena and conditioning"
                                   : layers ? "parked layers" : "the parked arena and conditioning";
            if (mem_agent_->claim_restore(bytes, "restoring " + humanb(bytes) + " of " + what))
                mem_restore_claiming_ = true;
            if (mem_agent_) mem_agent_->set_weights_state(mp::Agent::Weights::Restoring);
            return;
        }
    }
    std::string claim_id;
    if (mem_restore_claiming_) {
        mp::ClaimResult r;
        if (!mem_agent_->restore_claim(&r)) return;   /* still arbitrating */
        mem_restore_claiming_ = false;
        claim_id = r.id;
        if (!r.granted) {
            RAD_WARN("mem: the claim for parked layers was refused (%s); retried in %lld ms", r.why.c_str(),
                     (long long)cfg_.mem_board_poll_ms);
            mem_restore_retry_ns_ = now + (uint64_t)std::max<int64_t>(cfg_.mem_board_poll_ms, 1) * 1000000ull;
            mem_agent_->set_weights_state(mp::Agent::Weights::Parked);
            return;
        }
    }
    if (mem_agent_) mem_agent_->set_weights_state(mp::Agent::Weights::Restoring);
    const char* for_what = srv && srv->waiting() + srv->in_flight() > 0 ? "a request" : "a request line";
    /* The arena and the pool first: a commit, no copy. */
    if (const int rs = mem_restore_regions(for_what); rs < 0) {
        if (mem_agent_ && !claim_id.empty()) mem_agent_->claim_done(claim_id);
        ++mem_restore_failures_;
        mem_restore_retry_ns_ = now + (uint64_t)std::max<int64_t>(cfg_.mem_board_poll_ms, 1) * 1000000ull;
        if (mem_agent_) mem_agent_->set_weights_state(mp::Agent::Weights::Parked);
        return;
    }
    if (!layers) {
        if (mem_agent_ && !claim_id.empty()) mem_agent_->claim_done(claim_id);
        mem_restore_failures_ = 0;
        mem_after_park();
        if (mem_agent_) mem_agent_->account_now();
        return;
    }
    const mp::XWeights::RestoreResult rr = xw_->restore(for_what);
    if (mem_agent_ && !claim_id.empty()) mem_agent_->claim_done(claim_id);
    if (rr.st < 0 || xw_->any_parked()) {
        ++mem_restore_failures_;
        mem_restore_retry_ns_ = now + (uint64_t)std::max<int64_t>(cfg_.mem_board_poll_ms, 1) * 1000000ull;
        if (mem_agent_) mem_agent_->set_weights_state(xw_->any_parked() ? mp::Agent::Weights::Parked : mp::Agent::Weights::Resident);
        if (!xw_->any_parked()) {
            /* Restored but failed its checksum: never run on it. */
            RAD_ERR("mem: restored layers failed verification (%s); this engine stops", rr.why.c_str());
            request_stop();
            return;
        }
        if (mem_restore_failures_ >= 3 && rr.st != RAD_E_NOMEM && rr.st != RAD_E_FULL) {
            RAD_ERR("mem: parked layers could not be restored %d times (%s); this engine stops so llama-swap starts it "
                    "afresh", mem_restore_failures_, rr.why.c_str());
            request_stop();
        }
        return;
    }
    mem_restore_failures_ = 0;
    mem_after_park();
    if (mem_agent_) mem_agent_->account_now();
}

void Engine::mem_tick(bool quiescent) {
    if (quiescent && mem_jobs_) mem_jobs_->run();
    if (quiescent) mem_weights_tick();
    /* The host store gives back idle segments, at most once per --mem-account-ms. */
    if (quiescent) {
        const uint64_t now = rad_mono_ns();
        if (now - mem_store_tick_ns_ >= (uint64_t)std::max<int64_t>(cfg_.mem_account_ms, 1) * 1000000ull) {
            mem_store_tick_ns_ = now;
            (void)mp::host_store().tick();
        }
    }
    if (mem_agent_) mem_agent_->tick();
    if (quiescent && mem_agent_ && mem_agent_->arbitrated()) mem_regrow_states();
}

/* The KV executor (core/mempress/x_kv.h), after the tiers are configured. `max_copy` and
 * `slot_bytes` are the tiers' pass size and slot, 0 when the host tier is off. */
int Engine::mem_open_kv(int64_t max_copy, int64_t slot_bytes) {
    mp::XKv::Config c;
    c.ttl_s = cfg_.prefix_cache_ttl;
    c.max_tok = cfg_.max_tok;
    c.slack_idle_ms = cfg_.mem_slack_idle_ms;
    c.shadow_always = cfg_.mem_kv_shadow == "always";
    c.park_deadline_ms = cfg_.mem_park_deadline_ms;
    mp::XKv::Deps d;
    for (auto& r : ranks_)
        d.ranks.push_back({ &r->kv, &r->tierx, &r->mover, &r->heat,
                            [rk = r.get()] { return rk->ctx.stream(); }, r->device });
    d.prefix = &ranks_[0]->prefix;
    d.tiers = &ranks_[0]->tiers;
    if (max_copy > 0 && ranks_[0]->tierx.enabled()) {
        d.pump = std::make_unique<mp::TierPump>();
        d.pump->max_copy = max_copy;
        /* A host-full plan drops up to 512 MiB of the oldest host-only entries. */
        d.pump->slow_budget = (int)std::min<int64_t>(
            1 << 20, std::max<int64_t>(64, (512ll << 20) / std::max<int64_t>(1, slot_bytes)));
    }
    d.lending = &lending_;
    d.hold = [this] { return sched_.hold(); };
    /* The agent is opened after the KV (mem_open, from serve()), so the level is read through it
     * lazily. */
    d.vram_level = [this] { return mem_agent_ ? mem_agent_->vram_level() : mp::Level::Low; };
    d.snapshots = ck_store_.get();
    xkv_ = std::make_unique<mp::XKv>();
    xkv_->configure(c, std::move(d));
    /* A saved entry that goes without being loaded gives its save's pages back. */
    if (ranks_[0]->tiers.host_on())
        ranks_[0]->tiers.set_saved_sink([this](const BlockHash& h) {
            if (xkv_ && xkv_->saved()) xkv_->saved()->release_entry(h);
        });
    /* The tiers can drop an entry on their own (a failed restore that had started); the cache
     * must hear of it or it would serve block ids it no longer owns, and the executor counts it. */
    if (ranks_[0]->tiers.host_on())
        ranks_[0]->tiers.set_drop_sink([this](const BlockHash& h) {
            ranks_[0]->prefix.drop_offdevice(h);
            if (xkv_) xkv_->note_dropped("restore_failed", 1);
        });
    return RAD_OK;
}

/* ------------------------------------------------------------------ saved KV across exit
 *
 * docs/MEMORY_PRESSURE.md O-9 and core/mempress/kvsave.h. The identity a save must match: the
 * served name, the weights (the container's path, size and modification time, and the ranks) and
 * a description of everything that decides what a slot's bytes mean. */
namespace {

std::string weights_lineage(const Config& cfg) {
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&h](const std::string& v) { for (unsigned char c : v) h = (h ^ c) * 0x100000001b3ull; h = (h ^ 0xff) * 0x100000001b3ull; };
    char real[PATH_MAX];
    struct stat st {};
    if (::realpath(cfg.model.c_str(), real) && ::stat(real, &st) == 0) {
        mix(real);
        mix(std::to_string((long long)st.st_size));
        mix(std::to_string((long long)st.st_mtim.tv_sec) + "." + std::to_string((long long)st.st_mtim.tv_nsec));
    } else {
        mix(cfg.model);
    }
    for (const auto& kv : cfg.model_meta) mix(kv.first + "=" + kv.second);
    mix("tp=" + std::to_string(cfg.tp));
    return fmt("%016llx", (unsigned long long)h);
}

/* The parent at startup, for the hot cache's check in save_options. */
pid_t g_kv_parent = ::getppid();

/* radiance manager's hot cache (core/manager_protocol.h, docs/MANAGER.md §7): room for the save
 * at exit from the manager's pool, through the control socket (mempress/mlink.h). Null (the
 * directories) when the manager has no room, does not answer within a second (crashed or dying:
 * a PDEATHSIG stop arrives while the dying manager's other threads still hold the parent pid), or
 * the parent is gone. */
std::shared_ptr<mp::ChunkList> ask_manager_chunks(int64_t bytes) {
    mp::ManagerLink* link = mp::ManagerLink::get();
    if (!link || g_kv_parent <= 1 || ::getppid() != g_kv_parent) return nullptr;
    auto c = link->ask(RAD_MANAGER_PURPOSE_KV, bytes, 1000);
    if (!c)
        RAD_INFO("kv save: no room from the manager for %s (or no answer); the save goes to the directories",
                 humanb(bytes).c_str());
    return c;
}

/* The last save's chunks, inherited from RAD_MANAGER_FD_CHUNK0 on: taken once, kept for the
 * process's life (adoption reads from them, and so does a save of what is still unloaded). */
std::shared_ptr<mp::ChunkList> adopt_chunks(const Config& cfg) {
    static std::once_flag once;
    static std::shared_ptr<mp::ChunkList> held;
    std::call_once(once, [&cfg] {
        if (!cfg.mem_kv_hot_cache || cfg.mem_kv_adopt_chunks <= 0) return;
        std::vector<int> fds;
        for (int64_t k = 0; k < cfg.mem_kv_adopt_chunks; ++k) {
            const int fd = RAD_MANAGER_FD_CHUNK0 + (int)k;
            if (::fcntl(fd, F_GETFD) < 0) {
                RAD_WARN("kv save: --mem-kv-adopt-chunks %lld, but descriptor %d is not open; nothing adopted from the "
                         "manager", (long long)cfg.mem_kv_adopt_chunks, fd);
                return;
            }
            (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
            fds.push_back(fd);
        }
        held = std::make_shared<mp::ChunkList>(std::move(fds), (uint64_t)cfg.mem_kv_chunk_mib << 20);
    });
    return held;
}

mp::SaveOptions save_options(const Config& cfg) {
    mp::SaveOptions o;
    o.budget_ms = cfg.mem_kv_save_budget_ms;
    o.shm_dir = cfg.mem_kv_save_dir;
    o.shm_cap_bytes = cfg.mem_kv_save_shm_cap_mib << 20;
    o.disk_dir = cfg.mem_spill_dir.empty() ? std::string() : cfg.mem_spill_dir + "/kv";
    o.host_reserve_bytes = cfg.mem_host_reserve_mib << 20;
    o.disk_reserve_bytes = cfg.mem_disk_reserve_gib << 30;
    o.max_age_s = cfg.mem_kv_save_max_age_s;
    /* radiance manager's hot cache (docs/MANAGER.md §7): adopt from its chunks, save into the ones
     * it gives at the exit. A manager that crashed answers nothing, so an orphan saves to the
     * directories. */
    if (cfg.mem_kv_hot_cache) {
        o.adopt = adopt_chunks(cfg);
        o.ask_chunks = [](int64_t bytes) { return ask_manager_chunks(bytes); };
    }
    return o;
}

}  /* namespace */

bool Engine::mem_kv_identity(void* id_out, std::string* why) const {
    auto* id = static_cast<mp::SaveIdentity*>(id_out);
    if (ranks_.empty() || !ranks_[0]->prefix.enabled()) { *why = "no prefix cache"; return false; }
    const PrefixCache& pc = ranks_[0]->prefix;
    const IdleTiers& T = ranks_[0]->tiers;
    if (!T.host_on()) { *why = "no host tier"; return false; }
    id->served = cfg_.served_model_name.empty() ? cfg_.model : cfg_.served_model_name;
    id->lineage = weights_lineage(cfg_);
    id->entry_bytes = T.entry_bytes();
    id->block_tokens = pc.block_size();
    id->snapshot_bytes = ck_store_ ? ck_store_->slot_bytes() : 0;
    std::string L = fmt("v1 arch=%s kv=%s tp=%d ranks=%zu block=%lld cvec=%016llx entry_groups=",
                        plugins_.arch_plugin.c_str(), cfg_.kv_cache_dtype.c_str(), cfg_.tp, ranks_.size(),
                        (long long)pc.block_size(), (unsigned long long)cvec_salt_);
    for (int32_t g : pc.entry_groups()) L += fmt("%d,", g);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const KVManager& kv = ranks_[r]->kv;
        L += fmt(" | rank %zu ck=%lld win=%lld", r, (long long)kv.checkpoint_bytes(),
                 (long long)(kv.has_window_snapshot() ? 1 : 0));
        for (const KVGroupPlan& p : kv.plans())
            L += fmt("; %s k%d L%lld B%lld bpb%lld bps%lld cv%lld w%lld%s%s%s%s", p.name.c_str(), p.kind,
                     (long long)p.n_layers, (long long)p.block_size, (long long)p.bytes_per_block,
                     (long long)p.bytes_per_state, (long long)p.conv_slots, (long long)p.window_blocks,
                     p.win_snap ? " ws" : "", p.zero ? " z" : "", p.replicated ? " rep" : "",
                     p.drafter ? " d" : "");
    }
    id->layout = L;
    return true;
}

void Engine::mem_adopt_kv() {
    mem_kv_save_on_ = false;
    if (!xkv_ || cfg_.mem_kv_save == "off" || ranks_.empty() || !ranks_[0]->prefix.enabled()) return;
    if (cfg_.mem_kv_save == "on" && !(mem_agent_ && mem_agent_->arbitrated())) {
        RAD_INFO("kv save: off for this engine (--mem-kv-save on saves only an engine on the memory board; "
                 "always saves any)");
        return;
    }
    mp::SaveIdentity id;
    std::string why;
    if (!mem_kv_identity(&id, &why)) {
        RAD_INFO("kv save: off for this engine: %s", why.c_str());
        return;
    }
    mem_kv_save_on_ = true;
    const auto lk = sched_.hold();
    (void)xkv_->adopt(save_options(cfg_), id);
}

void Engine::mem_save_kv() {
    if (!mem_kv_save_on_ || !xkv_) return;
    if (lora_table_.ever_published()) {
        RAD_INFO("kv save: not saved: a LoRA adapter was loaded, and its cache keys name this process's "
                 "adapter numbering");
        return;
    }
    mp::SaveIdentity id;
    std::string why;
    if (!mem_kv_identity(&id, &why)) return;
    const mp::SaveResult r = xkv_->save(save_options(cfg_), id);
    if (!r.written && r.why != "nothing is cached")
        RAD_WARN("kv save: nothing saved at exit: %s", r.why.c_str());
}

/* The scheduler's trim and evict give back blocks by parking idle KV to host through the agent
 * (Agent::reclaim_local, rung 1b), and a restore's room parks other conversations sparing its own
 * chain (docs/MEMORY_PRESSURE.md §6.6). */
void Engine::mem_install_park(void* binding) {
    auto* b = static_cast<PCBinding<PrefixCache>*>(binding);
    if (!b || !xkv_ || !ranks_[0]->prefix.enabled()) return;
    const int64_t eb = std::max<int64_t>(ranks_[0]->prefix.entry_pool_bytes(), 1);
    b->park_fn = [this, eb](int64_t n) -> int64_t {
        if (n <= 0) return 0;
        const int64_t bytes = n > INT64_MAX / eb ? INT64_MAX : n * eb;
        const int64_t got = mem_agent_ ? mem_agent_->reclaim_local(bytes, "the scheduler's KV reserve")
                                       : xkv_->park(rad_mono_ns(), bytes, "the scheduler's KV reserve").bytes;
        return got / eb;
    };
    b->park_spare_fn = [this, eb](int64_t n, const std::unordered_set<BlockHash, BlockHashHash>* spare) -> int64_t {
        if (n <= 0) return 0;
        const int64_t bytes = n > INT64_MAX / eb ? INT64_MAX : n * eb;
        return xkv_->park(rad_mono_ns(), bytes, "room for a restore", spare).entries;
    };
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

        const Pool& w = r.pools.weights();
        if (ri == 0 && xw_ && xw_->enabled()) {
            /* Stage 5: one extent a park group (x_weights). A group in the parkable tail is a clean
             * Weights extent (rung 3a); one above a group with no restore source cannot park and
             * joins the rest of the pool as Working. */
            int64_t groups_committed = 0;
            bool tail = true;
            const auto& gs = xw_->groups();
            for (auto it = gs.rbegin(); it != gs.rend(); ++it) {
                const mp::XWeights::Group& g = *it;
                if (!g.parkable) tail = false;
                const int64_t vb = g.parked ? 0 : g.bytes;
                groups_committed += vb;
                if (!tail) {
                    add(pre + "weights/L" + std::to_string(g.layer), "weights (no restore source)", Class::Working, vb, none);
                    ++s.weight_groups;
                    continue;
                }
                add(pre + "weights/L" + std::to_string(g.layer), "weights", Class::Weights, vb, [&](mp::Item& item) {
                    item.e.weight = g.layer < 0 ? mp::WeightKind::ModelGroup : mp::WeightKind::Layer;
                    item.e.owner_sub = g.layer < 0 ? (uint64_t)-1 : (uint64_t)g.layer;
                    item.e.clean = true;
                    item.e.bytes = g.bytes;
                    item.e.source = g.source;
                    item.e.state = g.parked ? mp::State::SpilledDisk : mp::State::Resident;
                    item.e.tier = g.parked ? mp::Tier::Disk : mp::Tier::Vram;
                    item.e.pins = busy;
                    item.e.last_restore_ns = g.last_restore_mono;
                });
                ++s.weight_groups;
            }
            /* Whatever else the pool committed (nothing, for a dense static plan). */
            const int64_t rest = std::max<int64_t>(0, w.committed() - groups_committed);
            if (rest > 0) add(pre + "weights/rest", "weights", Class::Working, rest, none);
            s.weights = xw_->report();
        } else {
            /* One extent for the pool: an engine whose weights do not park. */
            add(pre + "weights", "weights", Class::Weights, w.committed(), [&](mp::Item& it) {
                it.e.weight = mp::WeightKind::ModelGroup;
                it.e.clean = true;
                it.e.source = cfg_.layout_cache == "off" ? mp::Source::Container : mp::Source::LayoutCache;
                it.e.pins = busy;
            });
            ++s.weight_groups;
        }
        named += w.committed();
        if (w.elastic()) s.va_reserved += std::max<int64_t>(0, w.bytes() - w.committed());

        /* The activation arena (Stage 6, §6.7): the transient region and scratch are Slack (rung 0a)
         * while idle; the fixed region is Working, but for a generator's LoRA delta planes, which
         * are their own extent (rung 3a with a cache file, else 3b), or Slack when they hold no
         * stack. Image engines size the arena for --image-gen-max-pixels (Stage 0 §8). */
        {
            const Arena& A = r.ctx.arena();
            const int64_t total = A.committed();
            const int64_t fixed = std::min<int64_t>(std::max<int64_t>(r.program.arena_fixed_bytes, 0), A.bytes());
            std::string dkey;
            bool dclean = false, dparked = false;
            int64_t dfreed = 0;
            if (ri == 0) {
                std::lock_guard<std::mutex> lk(mem_delta_mu_);
                dkey = mem_delta_key_;
                dclean = mem_delta_clean_;
                dparked = mem_delta_parked_;
                dfreed = mem_delta_freed_;
            }
            int64_t runs = 0;
            if (ri == 0) for (const auto& run : mem_delta_runs_) runs += run.second;
            const int64_t fixed_c = std::max<int64_t>(0, std::min(total, fixed - (dparked ? dfreed : 0)));
            const int64_t delta = dparked ? 0 : std::min(runs, fixed_c);
            const int64_t transient = std::max<int64_t>(0, total - fixed_c);
            add(pre + "arena", "arena", Class::Slack, transient, [&](mp::Item& it) {
                it.e.slack = mp::SlackKind::Arena;
                it.e.pins = busy;
                it.e.source = mp::Source::None;
                it.e.state = mem_arena_parked_ ? mp::State::Absent : mp::State::Resident;
            });
            if (ri == 0 && runs > 0) {
                if (!dkey.empty())
                    add(pre + "lora/delta", "lora delta", Class::Weights, delta, [&](mp::Item& it) {
                        it.e.weight = mp::WeightKind::LoraDelta;
                        it.e.clean = dclean;
                        it.e.source = dclean ? mp::Source::LayoutCache : mp::Source::Rebuild;
                        it.e.bytes = runs;
                        it.e.pins = busy;
                    });
                else
                    add(pre + "lora/delta", "lora delta (no stack)", Class::Slack, delta, [&](mp::Item& it) {
                        it.e.slack = mp::SlackKind::Arena;
                        it.e.pins = busy;
                        it.e.state = dparked ? mp::State::Absent : mp::State::Resident;
                    });
            }
            add(pre + "arena/fixed", "arena (fixed buffers)", Class::Working, fixed_c - delta, none);
            named += total;
        }

        const Pool& kp = r.pools.kv();
        const int64_t committed = kp.committed();
        named += committed;
        /* A commit rounds out to the granule, so it can pass the reservation by a granule. */
        if (kp.elastic()) s.va_reserved += std::max<int64_t>(0, kp.bytes() - committed);
        const KVManager::ChunkStats cs = r.kv.chunk_stats();
        if (cs.total > 0) {
            /* Elastic chunks (Stage 3): the chunked groups' own count. */
            s.kv_chunks.block_bytes = cs.chunk_bytes;
            s.kv_chunks.total += cs.total;
            s.kv_chunks.committed += cs.committed;
            s.kv_chunks.free += cs.free;
        } else {
            s.kv_chunks.block_bytes = granule;
            s.kv_chunks.total += kp.bytes() / granule;
            s.kv_chunks.committed += committed / granule;
        }
        if (committed <= 0) continue;

        if (gen_) {
            /* A generator's KV groups are request-scoped conditioning (qwen's kv_cond): the driver
             * adds a sequence per request and frees it at the end, and there is no prefix cache, so
             * nothing is reused across requests (Stage 6): dropped at rung 2, never copied. */
            add(pre + "kv", "cond", Class::Cond, committed, [&](mp::Item& it) {
                it.e.pins = busy;
                it.e.source = mp::Source::Rebuild;
            });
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
                it.e.weight = mp::WeightKind::None;   /* not a layer group: no executor takes it */
                it.e.clean = true;
                it.e.source = mp::Source::Container;
            });
        /* Committed and holding nothing. Free state slots first, the rest free chunks; both
         * bounded by what is committed, since a resized pool's free blocks above its commit line
         * cost nothing. */
        const int64_t empty = std::max<int64_t>(0, committed - working - idle_conv - idle_rest - lent);
        int64_t slots = std::min(state_free, empty);
        /* One sequence's state is the floor a park order leaves (mem_release_states): Working.
         * Only a single-rank elastic pool can lower its sequence limit at all. */
        const int64_t per_slot = ranks_.size() == 1 ? mem_state_slot_bytes(r) : 0;
        /* Slots above the sequence limit are already given back: what is free beyond the limit's
         * slots is free chunks (a state_slots order could not release it, and the claim would ask
         * for it round after round). */
        if (per_slot > 0) slots = std::min(slots, per_slot * std::max<int64_t>(kv.runtime_seqs(), 1));
        const int64_t floor = per_slot > 0 ? std::min(slots, per_slot) : slots;
        if (floor > 0) add(pre + "kv/state_floor", "kv", Class::Working, floor, none);
        slots -= floor;
        if (slots > 0)
            add(pre + "kv/free_states", "kv", Class::Slack, slots, [&](mp::Item& it) { it.e.slack = mp::SlackKind::StateSlots; });
        add(pre + "kv/free_chunks", "kv", Class::Slack, empty - slots - floor, [&](mp::Item& it) { it.e.slack = mp::SlackKind::KvChunks; });
        if (cs.total <= 0) s.kv_chunks.free += (empty - slots - floor) / granule;

        /* Linear-state snapshots: pinned host memory as taken (the host store), no VRAM. */
        const int64_t ck = kv.checkpoint_held_bytes();
        if (ri == 0 && ck > 0)
            add(pre + "snapshots", "snapshots", Class::KvIdle, 0, [&](mp::Item& it) {
                it.e.tier = mp::Tier::HostPinned;
                it.e.host_bytes = ck;
                it.e.bytes = ck;
                it.e.source = mp::Source::Rebuild;
            });
    }
    if (mem_arena_elastic_ || mem_cond_parks_ > 0) {
        std::lock_guard<std::mutex> lk(mem_delta_mu_);
        s.regions = {{"arena", {{"elastic", mem_arena_elastic_}, {"parked", mem_arena_parked_}, {"parked_bytes", mem_arena_parked_ ? mem_arena_freed_ : 0},
                                {"parks", mem_arena_parks_}}},
                     {"cond", {{"parked", mem_cond_parked_}, {"parked_bytes", mem_cond_parked_ ? mem_cond_freed_ : 0}, {"parks", mem_cond_parks_}}},
                     {"lora_delta", {{"stack", mem_delta_key_}, {"clean", mem_delta_clean_}, {"parked", mem_delta_parked_},
                                     {"parked_bytes", mem_delta_parked_ ? mem_delta_freed_ : 0}, {"parks", mem_delta_parks_}}},
                     {"restores", mem_region_restores_}, {"last_restore_ms", mem_region_restore_us_ / 1000.0}};
        if (gen_levels_ && !ranks_.empty())
            s.regions["arena"]["levels"] = {{"level", gen_level_}, {"rows", gen_level_rows_[(size_t)gen_level_]},
                                            {"committed", ranks_[0]->ctx.arena().committed()},
                                            {"short", mem_arena_short_}, {"switches", gen_level_switches_},
                                            {"grows", gen_level_grows_}, {"level_rows", gen_level_rows_}};
    }
    /* Everything else the ledger holds: step staging, weight tables, LoRA slots, drafter buffers.
     * Accounted, not parkable in v1 (§6.7). */
    const int64_t rest = std::max<int64_t>(0, s.device_bytes - named);
    add("staging", "staging and other buffers", Class::Working, rest, none);
    /* Stage 3: the KV executor and the host store. */
    if (xkv_) s.exec = xkv_->report();
    const mp::HostStore::Stats hs = mp::host_store().stats();
    s.store_pinned = hs.pinned_bytes;
    for (const auto& c : hs.classes) {
        if (c.name == "kv_entry") s.store_kv += c.used_bytes;
        else if (c.name == "snapshot") s.store_snapshot += c.used_bytes;
    }
    if (s.exec.is_object())
        s.exec["store"] = {{"pinned_bytes", hs.pinned_bytes}, {"used_bytes", hs.used_bytes},
                           {"segments", hs.segments}, {"pins", hs.pins}, {"unpins", hs.unpins},
                           {"refusals", hs.refusals}, {"trims", hs.trims}};
    return s;
}

/* ------------------------------------------------------------------ phase 3e: VRAM blocks */

/* The weights pool on the manager's VRAM blocks (docs/MANAGER.md §12, phase 3e). The worker cuts
 * the pool: one block a park group (`cuts`: the groups' (offset, bytes) in the pool), one for each
 * run between them, so a park of a group unmaps whole blocks. A block is imported as one handle and
 * mapped as one piece (the runtime cannot map part of a handle, and keeps a descriptor a handle).
 * The key names this exact layout (the model file, the pool's size, the granule, the cut); the
 * manager adds the worker's options and binary. Blocks that already hold it (a restart) come back
 * marked filled (the reply's low bit) and the load skips their bytes. Unsupported (no manager, the
 * manager's blocks off, a failed import): nothing stays imported, the manager is told so, and the
 * caller commits as before. */
int Engine::mem_import_weights(Pool& wp, const std::vector<std::pair<int64_t, int64_t>>& cuts) {
    mem_vram_key_.clear();
    mem_vram_filled_ = false;
    if (cfg_.mem_vram_blocks != "on" || ranks_.size() != 1 || !wp.elastic() || !cfg_.mem_kv_hot_cache) return RAD_E_UNSUPPORTED;
    mp::ManagerLink* link = mp::ManagerLink::get();
    const int64_t g = VMem::granularity();
    if (!link || g <= 0 || wp.used() <= 0) return RAD_E_UNSUPPORTED;
    if (!VMem::decommit_enabled()) {
        /* A failed import could not be undone, and a park could never give a block back. */
        RAD_WARN("mem: --mem-vram-blocks needs --mem-vram-decommit on; the weights pool is committed as before");
        return RAD_E_UNSUPPORTED;
    }
    struct stat st {};
    if (::stat(cfg_.model.c_str(), &st) != 0) return RAD_E_UNSUPPORTED;
    const int64_t total = (wp.used() + g - 1) / g * g;
    /* The block boundaries: every group's two ends, on granules, inside the pool. */
    std::vector<int64_t> edge{ 0, total };
    for (const auto& c : cuts) {
        if (c.first % g || c.second % g) return RAD_E_UNSUPPORTED;   /* groups are granule-aligned */
        if (c.first > 0 && c.first < total) edge.push_back(c.first);
        if (c.first + c.second > 0 && c.first + c.second < total) edge.push_back(c.first + c.second);
    }
    std::sort(edge.begin(), edge.end());
    edge.erase(std::unique(edge.begin(), edge.end()), edge.end());
    /* More blocks than the protocol allows a key: neighbours are joined (those groups then park
     * only together; a park of one of them leaves its block on the card). */
    bool joined = false;
    while ((int64_t)edge.size() - 1 > RAD_MANAGER_MAX_VRAM_BLOCKS) {
        std::vector<int64_t> e2;
        for (size_t i = 0; i < edge.size(); ++i)
            if (i % 2 == 0 || i + 1 == edge.size()) e2.push_back(edge[i]);
        edge.swap(e2);
        joined = true;
    }
    const int64_t n = (int64_t)edge.size() - 1;
    std::string id = fmt("%s|%lld|%lld|%lld|%lld", cfg_.model.c_str(), (long long)st.st_size,
                         (long long)st.st_mtim.tv_sec * 1000000000ll + st.st_mtim.tv_nsec, (long long)wp.used(), (long long)g);
    for (const int64_t e : edge) id += fmt("|%lld", (long long)e);
    const std::string key = fmt("w%016llx", (unsigned long long)std::hash<std::string>{}(id));
    /* Before the first import: whatever is unmapped from here on (a failed import's undo, a park)
     * is reported after its flush, and only then may the manager release it. */
    const VMem* vm = &wp.vmem();
    mem_vram_missing_ = std::make_shared<std::atomic<int64_t>>(0);
    std::shared_ptr<std::atomic<int64_t>> missing = mem_vram_missing_;
    VMem::set_unmap_hook([link, key, vm, edge, missing](const VMem* v, const std::vector<int64_t>& offs) {
        if (v != vm || offs.empty()) return;
        /* Block indices, as ranges: "a-b,c,...". A restore commits this process's own memory there. */
        std::vector<int64_t> idx;
        for (const int64_t o : offs) {
            const auto it = std::lower_bound(edge.begin(), edge.end(), o);
            if (it != edge.end() && *it == o) idx.push_back(it - edge.begin());
        }
        std::sort(idx.begin(), idx.end());
        missing->fetch_add((int64_t)idx.size());
        std::string list;
        for (size_t i = 0; i < idx.size();) {
            size_t j = i;
            while (j + 1 < idx.size() && idx[j + 1] == idx[j] + 1) ++j;
            list += fmt("%s%lld", list.empty() ? "" : ",", (long long)idx[i]);
            if (j > i) list += fmt("-%lld", (long long)idx[j]);
            i = j + 1;
        }
        if (!list.empty()) (void)link->send(fmt("%s %s %s\n", RAD_MANAGER_UNMAPPED, key.c_str(), list.c_str()));
    });
    const uint64_t t0 = rad_mono_ns();
    bool filled = true;
    int64_t done = 0;   /* blocks imported */
    auto undo = [&](const std::string& why) {
        if (done > 0) (void)wp.decommit(0, edge[(size_t)done]);   /* unmapped, flushed, then reported UNMAPPED */
        RAD_WARN("mem: the weights pool's VRAM blocks: %s; committing it as before", why.c_str());
        return RAD_E_UNSUPPORTED;
    };
    while (done < n) {
        const int64_t count = std::min<int64_t>(RAD_MANAGER_MAX_CHUNKS, n - done);
        std::string sizes;   /* in granules */
        for (int64_t k = done; k < done + count; ++k)
            sizes += fmt("%s%lld", k == done ? "" : ",", (long long)((edge[(size_t)k + 1] - edge[(size_t)k]) / g));
        std::shared_ptr<mp::ChunkList> cl =
            link->ask(fmt("vram/%s/%lld/%s", key.c_str(), (long long)done, sizes.c_str()).c_str(), g, 20000);
        if (!cl || (int64_t)cl->count() != count) {
            if (done == 0 && !cl) { VMem::set_unmap_hook(nullptr); return RAD_E_UNSUPPORTED; }   /* the manager's blocks are off */
            return undo("a batch was not given");
        }
        filled = filled && (cl->chunk_bytes() & 1);
        for (int64_t k = 0; k < count; ++k) {
            const int64_t off = edge[(size_t)done], len = edge[(size_t)done + 1] - off;
            if (wp.import(off, len, cl->fd((size_t)k)) < 0) return undo(rad_dev_last_error());
            ++done;
        }
    }
    mem_vram_key_ = key;
    mem_vram_filled_ = filled;
    mem_vram_edge_ = edge;
    RAD_INFO("mem: the weights pool (%s) on %lld of the manager's VRAM blocks (one a park group%s), %s, imported in %.1f ms",
             humanb(wp.used()).c_str(), (long long)n, joined ? ", neighbours joined to stay under the limit" : "",
             filled ? "already holding this layout's weights: the load skips them" : "fresh: the load fills them",
             (double)(rad_mono_ns() - t0) / 1e6);
    return RAD_OK;
}

/* A restore's commit of [off, off + bytes), a run of whole blocks the worker unmapped at a park:
 * the manager's blocks again (made afresh: the restore writes them), so the key is whole once every
 * parked block is back and the next start maps it. Anything else (no key, a range that is not whole
 * blocks, a refusal) is left to the pool's own commit, and the key stays partial. */
int Engine::mem_reimport_weights(Pool& wp, int64_t off, int64_t bytes) {
    if (mem_vram_key_.empty() || !mem_vram_missing_) return RAD_E_UNSUPPORTED;
    mp::ManagerLink* link = mp::ManagerLink::get();
    const int64_t g = VMem::granularity();
    if (!link || g <= 0) return RAD_E_UNSUPPORTED;
    const std::vector<int64_t>& edge = mem_vram_edge_;
    const auto it = std::lower_bound(edge.begin(), edge.end(), off);
    if (it == edge.end() || *it != off) return RAD_E_UNSUPPORTED;
    const size_t i = (size_t)(it - edge.begin());
    size_t j = i;
    while (j + 1 < edge.size() && edge[j + 1] <= off + bytes) ++j;
    if (j == i || edge[j] != off + bytes || j - i > (size_t)RAD_MANAGER_MAX_CHUNKS) return RAD_E_UNSUPPORTED;
    for (size_t k = i; k < j; ++k)
        if (wp.is_committed(edge[k], edge[k + 1] - edge[k])) return RAD_E_UNSUPPORTED;   /* its own memory already */
    std::string sizes;
    for (size_t k = i; k < j; ++k) sizes += fmt("%s%lld", k == i ? "" : ",", (long long)((edge[k + 1] - edge[k]) / g));
    std::shared_ptr<mp::ChunkList> cl =
        link->ask(fmt("vram/%s/%zu/%s", mem_vram_key_.c_str(), i, sizes.c_str()).c_str(), g, 5000);
    if (!cl || cl->count() != j - i) return RAD_E_UNSUPPORTED;
    for (size_t k = i; k < j; ++k) {
        if (wp.import(edge[k], edge[k + 1] - edge[k], cl->fd(k - i)) < 0) {
            /* What this call imported goes back (reported, counted missing again by the hook); the
             * blocks it never mapped are reported too, so the manager releases them. */
            if (k > i) (void)wp.decommit(edge[i], edge[k] - edge[i]);
            std::string rest = fmt("%zu", k);
            if (j - 1 > k) rest += fmt("-%zu", j - 1);
            (void)link->send(fmt("%s %s %s\n", RAD_MANAGER_UNMAPPED, mem_vram_key_.c_str(), rest.c_str()));
            return RAD_E_UNSUPPORTED;
        }
        mem_vram_missing_->fetch_sub(1);
    }
    return RAD_OK;
}

}  /* namespace rad */
