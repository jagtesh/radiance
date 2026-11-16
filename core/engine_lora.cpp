/* engine_lora.cpp -- runtime LoRA on the engine side: which modules adapters may target (fixed
 * before declare), and loading an adapter into a slot of every rank's pools.
 *
 * A load packs the adapter for each rank (lora::load_adapter, host only), refuses a module no rank
 * placed, copies each rank's bytes into the slot on a stream of its own, waits, and only then
 * publishes the name. A request can name the adapter only after the publish, so no step reads a
 * slot while it is written.
 *
 * A generator keeps its adapter files in a library instead (--lora, --lora-dir, the load
 * endpoint), and a slot holds one combination of them at given strengths, named by the
 * combination: the first request that asks for it composes it (lora/adapter.h) into a free slot,
 * or the least recently used one no request holds, and later ones find it there. */
#include "engine_priv.h"
#include "lora/lora.h"
#include "lora/delta.h"
#include "lora/delta_gpu.h"
#include "format/layout_cache.h"
#include "rad_plugin.h"
#include "lora/lokr.h"
#include "lora/mix.h"
#include "mempress/agent.h"
#include "mempress/hostbudget.h"

#include <cinttypes>
#include <malloc.h>
#include <cstdio>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <thread>

namespace rad {

namespace {

/* adapter_config.json's target_modules as leaf names. PEFT also accepts a regex string and
 * "all-linear"; neither names leaves this engine can check before declare, so both are refused
 * with the flag that does. */
int read_targets(const std::string& dir, std::set<std::string>* out, std::string* err) {
    const std::string path = dir + "/adapter_config.json";
    std::ifstream f(path);
    if (!f) { *err = "cannot read " + path; return RAD_E_NOTFOUND; }
    nlohmann::json j;
    try { f >> j; } catch (const std::exception& e) {
        *err = path + ": " + e.what();
        return RAD_E_INVAL;
    }
    const auto it = j.find("target_modules");
    if (it == j.end() || it->is_null()) { *err = path + " names no target_modules"; return RAD_E_INVAL; }
    if (it->is_string()) {
        *err = path + ": target_modules is '" + it->get<std::string>() +
               "', not a list of module names; give them with --lora-target-modules";
        return RAD_E_UNSUPPORTED;
    }
    if (!it->is_array()) { *err = path + ": target_modules is not a list"; return RAD_E_INVAL; }
    for (const auto& m : *it) {
        if (!m.is_string()) { *err = path + ": a target_modules entry is not a string"; return RAD_E_INVAL; }
        std::string s = m.get<std::string>();
        const size_t dot = s.rfind('.');
        if (dot != std::string::npos) s = s.substr(dot + 1);
        if (!s.empty()) out->insert(s);
    }
    return RAD_OK;
}

/* A generator's adapter name: a file stem under --lora-dir, possibly in a subdirectory, never
 * leaving it. */
bool valid_name(const std::string& n) {
    if (n.empty() || n.size() > 200 || n[0] == '/' || n[0] == '.') return false;
    if (n.find("..") != std::string::npos || n.find("//") != std::string::npos) return false;
    for (char c : n)
        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.' || c == '/' ||
              c == ' ' || c == '(' || c == ')' || c == '+' || c == ','))
            return false;
    return true;
}

bool is_file(const std::string& p) {
    struct stat sb{};
    return stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode);
}

/* The combination's slot name: the adapters sorted by name, each at its strength. */
std::string combo_key(const std::vector<Engine::LoraUse>& uses) {
    std::string k;
    for (const Engine::LoraUse& u : uses) k += fmt("%s%s*%.6g", k.empty() ? "" : "+", u.name.c_str(), u.weight);
    return k;
}

}  /* namespace */

int Engine::lora_targets() {
    if (!cfg_.lora.enabled()) return RAD_OK;
    lora_targets_ = std::set<std::string>(cfg_.lora.targets.begin(), cfg_.lora.targets.end());
    if (lora_targets_.empty()) {
        /* A PEFT directory names its targets; an adapter file (a generator's) and a directory of
         * them do not, and a generator's default is every plain GEMM under its declared roots. A
         * text model refuses "*" at declare. */
        for (const auto& [name, dir] : cfg_.lora.adapters) {
            if (is_file(dir)) { lora_targets_.insert("*"); continue; }
            std::string err;
            const int s = read_targets(dir, &lora_targets_, &err);
            if (s < 0) {
                RAD_ERR("lora: adapter '%s': %s", name.c_str(), err.c_str());
                return s;
            }
        }
        if (cfg_.lora.adapters.empty()) lora_targets_.insert("*");
    }
    lora_table_.reset(cfg_.lora.slots(), &lora_epoch_);
    return RAD_OK;
}

int Engine::lora_start() {
    if (!cfg_.lora.enabled()) return RAD_OK;
    lora_gen_ = ranks_[0]->program.is_pass_driven();
    if (!lora_gen_ && cfg_.lora.slots() < (int)cfg_.lora.adapters.size()) {
        RAD_ERR("lora: --max-loras %d holds fewer adapters than the %zu that --lora names",
                cfg_.lora.slots(), cfg_.lora.adapters.size());
        return RAD_E_INVAL;
    }
    size_t n_sites = 0;
    for (const auto& r : ranks_) n_sites += r->program.lora_sites.size();
    if (n_sites == 0) {
        std::string t;
        for (const std::string& x : lora_targets_) t += (t.empty() ? "" : ",") + x;
        RAD_ERR("lora: no GEMM of this model multiplies a weight of the targeted modules (%s)",
                t.c_str());
        return RAD_E_UNSUPPORTED;
    }
    /* Every target is a module some rank carries adapters on. A leaf the model lacks, or holds
     * only outside the trunk (embedding, lm_head, a tower, the drafter), would target nothing. */
    if (!lora_targets_.count("*")) {
        std::set<std::string> carried;
        for (const auto& r : ranks_)
            for (const lora::Site& site : r->lora_sites)
                for (const lora::SiteSource& src : site.sources)
                    if (src.targeted) carried.insert(src.module.substr(src.module.rfind('.') + 1));
        for (const std::string& x : lora_targets_)
            if (!carried.count(x)) {
                RAD_ERR("lora: the target module '%s' is no trunk linear of this model, so no "
                        "adapter could land on it; leave it out of --lora-target-modules (or of "
                        "the adapters' target_modules)", x.c_str());
                return RAD_E_UNSUPPORTED;
            }
    }
    /* The adapter ops run in their GEMM's domain and read the pools on the card, so a targeted
     * GEMM placed on the host could serve no adapter request. On the host backend every op and
     * the pools are in host memory. */
    if (!device_is_host())
        for (const auto& r : ranks_)
            for (const LoraIssueSite& site : r->program.lora_sites)
                if (r->ctx.op_domain((rad_op)site.gemm) != RAD_DOMAIN_DEVICE) {
                    RAD_ERR("lora: rank %d: the GEMM over '%s' is placed on the host, and its "
                            "adapter ops read pools on the card; keep the targeted weights in "
                            "VRAM or leave the module out of --lora-target-modules", r->index,
                            r->program.lora_pools[(size_t)site.pool].weight.c_str());
                    return RAD_E_UNSUPPORTED;
                }
    {
        const Program& P = ranks_[0]->program;
        int64_t slot_bytes = 0;
        for (const LoraPool& p : P.lora_pools) slot_bytes += 2 * p.R * p.K + 2 * p.N * p.R + 4 * p.N;
        std::string t;
        for (const std::string& x : lora_targets_) t += (t.empty() ? "" : ",") + x;
        RAD_INFO("lora: %zu GEMMs over %zu weights carry adapters on rank 0 (%s); %d slots of rank "
                 "%d, %s a slot, %s on the card", P.lora_sites.size(), P.lora_pools.size(), t.c_str(),
                 cfg_.lora.slots(), cfg_.lora.rank(lora_gen_), humanb(slot_bytes).c_str(),
                 humanb(slot_bytes * cfg_.lora.slots()).c_str());
    }
    if (lora_gen_) return gen_lora_start();
    for (const auto& [name, dir] : cfg_.lora.adapters) {
        std::string err;
        const int s = lora_load(name, dir, &err);
        if (s < 0) {
            RAD_ERR("lora: adapter '%s' (%s): %s", name.c_str(), dir.c_str(), err.c_str());
            return s;
        }
    }
    return RAD_OK;
}

int Engine::lora_load(const std::string& name, const std::string& dir, std::string* err) {
    std::lock_guard<std::mutex> lk(lora_mu_);
    if (!cfg_.lora.enabled()) { *err = "the engine was started without adapters"; return RAD_E_STATE; }
    if (name.empty()) { *err = "an adapter needs a name"; return RAD_E_INVAL; }
    if (lora_gen_) {
        /* A generator's adapter goes into the library; a slot takes it when a request asks. */
        if (!valid_name(name)) { *err = "'" + name + "' is not an adapter name"; return RAD_E_INVAL; }
        {
            std::lock_guard<std::mutex> lk2(lora_lib_mu_);
            if (lora_lib_.count(name)) { *err = "an adapter named '" + name + "' is already loaded"; return RAD_E_INVAL; }
        }
        auto f = std::make_shared<lora::AdapterFile>();
        RAD_TRY(f->open(dir, err));
        int placed = 0, rank = 0;
        std::string first;
        for (const lora::FileModule& m : f->modules()) {
            std::string why;
            if (!lora_keys_->resolve(m.key, &why).empty()) { ++placed; continue; }
            if (first.empty()) first = m.key + ": " + why;
        }
        for (const lora::FileModule& m : f->modules())
            if (m.kind == lora::FileModule::LORA && m.t[0]) rank = std::max(rank, (int)m.t[0]->shape[0]);
        if (placed == 0) {
            *err = fmt("none of its %zu modules is a module of this model (%s)", f->modules().size(),
                       first.c_str());
            return RAD_E_NOTFOUND;
        }
        RAD_INFO("lora: '%s' -- %s, %d of %zu modules on this model%s%s%s", name.c_str(),
                 f->kind_name(), placed, f->modules().size(),
                 rank ? fmt(", rank %d", rank).c_str() : "", first.empty() ? "" : "; not placed: ",
                 first.c_str());
        std::lock_guard<std::mutex> lk2(lora_lib_mu_);
        lora_lib_[name] = { dir, f };
        return RAD_OK;
    }
    /* A slot that is still cooling (lora/slots.h) is waited for here rather than answered with a
     * retry: the step loop goes round idle or busy, so the wait is milliseconds, and a hot swap
     * (unload, then load at once) would otherwise fail under traffic. Only other loads wait on
     * lora_mu_ meanwhile; requests and unloads use the table alone. */
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    int slot = -1;
    for (;;) {
        bool cooling = false;
        const int s = lora_table_.reserve(name, &slot, &cooling, err);
        if (s >= 0) break;
        if (s != RAD_E_FULL || !cooling || stopping_.load(std::memory_order_acquire) ||
            std::chrono::steady_clock::now() >= give_up)
            return s;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    /* ---- pack, per rank (host only) */
    std::vector<lora::AdapterInfo> infos(ranks_.size());
    std::vector<std::vector<lora::PackedSite>> packed(ranks_.size());
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        const int s = lora::load_adapter(dir, ranks_[ri]->lora_sites, cfg_.lora.rank(false), &infos[ri],
                                         &packed[ri], err);
        if (s < 0) {
            if (ranks_.size() > 1) *err = fmt("rank %zu: ", ri) + *err;
            return s;
        }
    }
    {
        const int s = lora::check_placed(infos, err, &ranks_[0]->program, &lora_targets_);
        if (s < 0) return s;
    }

    RAD_TRY(lora_copy(slot, packed, err));

    lora_table_.publish(slot, name, dir);
    const lora::AdapterInfo& a = infos[0];
    RAD_INFO("lora: '%s' in slot %d -- %zu modules, rank %lld, alpha %g%s, base %s", name.c_str(),
             slot, a.modules.size(), (long long)a.max_module_rank, a.alpha, a.rslora ? " (rsLoRA)" : "",
             a.base_model.empty() ? "(unnamed)" : a.base_model.c_str());
    return RAD_OK;
}

int Engine::lora_copy(int slot, const std::vector<std::vector<lora::PackedSite>>& packed,
                      std::string* err) {
    /* Each rank on a stream of its own: the compute stream may be recording a pass. */
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Rank& r = *ranks_[ri];
        const Program& P = r.program;
        if (packed[ri].size() != P.lora_pools.size()) {
            *err = fmt("rank %zu: the adapter was packed for %zu pools, the program has %zu", ri,
                       packed[ri].size(), P.lora_pools.size());
            return RAD_E_STATE;
        }
        if (rad_dev_set(r.device) < 0) { *err = fmt("rank %zu: cannot bind its device", ri); return RAD_E_DEVICE; }
        RadStream st{};
        if (rad_stream_create(&st, 0) < 0) { *err = fmt("rank %zu: no copy stream", ri); return RAD_E_DEVICE; }
        int rc = RAD_OK;
        for (size_t p = 0; p < P.lora_pools.size() && rc >= 0; ++p) {
            const LoraPool& lp = P.lora_pools[p];
            if (lp.delta_only) continue;   /* its adapters are delta weights (lora_delta_load) */
            const lora::PackedSite& ps = packed[ri][p];
            const int64_t ab = 2 * lp.R * lp.K, bb = 2 * lp.N * lp.R, sb = 4 * lp.N;
            char* da = (char*)P.buffers[lp.a].ptr;
            char* db = (char*)P.buffers[lp.b].ptr;
            char* ds = (char*)P.buffers[lp.scale].ptr;
            if (!da || !db || !ds) {
                rc = RAD_E_STATE;
                *err = "the adapter pool of '" + lp.weight + "' has no buffer address";
                break;
            }
            da += (int64_t)slot * ab; db += (int64_t)slot * bb; ds += (int64_t)slot * sb;
            /* A pool this adapter does not touch is zeroed, not left as it was: the bytes are what
             * the slot's last adapter or the arena held, and a scale of 0 times a NaN is a NaN. */
            if (ps.empty) {
                if (rad_memset_async(da, 0, ab, st) < 0 || rad_memset_async(db, 0, bb, st) < 0 ||
                    rad_memset_async(ds, 0, sb, st) < 0)
                    rc = RAD_E_DEVICE;
                continue;
            }
            if ((int64_t)ps.a.size() * 2 != ab || (int64_t)ps.b.size() * 2 != bb ||
                (int64_t)ps.scale.size() * 4 != sb) {
                *err = fmt("rank %zu: pool '%s' was packed as %zu/%zu/%zu elements, its slot holds "
                           "%lld/%lld/%lld", ri, lp.weight.c_str(), ps.a.size(), ps.b.size(),
                           ps.scale.size(), (long long)(ab / 2), (long long)(bb / 2), (long long)(sb / 4));
                rc = RAD_E_STATE;
                break;
            }
            if (rad_memcpy_async(da, ps.a.data(), ab, st) < 0 ||
                rad_memcpy_async(db, ps.b.data(), bb, st) < 0 ||
                rad_memcpy_async(ds, ps.scale.data(), sb, st) < 0)
                rc = RAD_E_DEVICE;
        }
        const int sy = rad_stream_sync(st);
        rad_stream_destroy(st);
        if (rc >= 0 && sy < 0) rc = RAD_E_DEVICE;
        if (rc < 0) {
            if (err->empty()) *err = fmt("rank %zu: the copy into slot %d failed", ri, slot);
            return rc;
        }
    }
    return RAD_OK;
}

int Engine::lora_delta_load(int slot, const std::vector<lora::PackedSite>& packed,
                            const std::vector<lora::Strength>& ss, int64_t* n_out, double* worst_out,
                            std::string* err, bool cache_only) {
    *n_out = 0;
    *worst_out = 0.0;
    delta_kept_ = false;
    Rank& r = *ranks_[0];
    Program& P = r.program;
    std::vector<size_t> pools;
    for (size_t p = 0; p < P.lora_pools.size(); ++p) {
        P.lora_pools[p].delta_slot = -1;
        if (P.lora_pools[p].d_plane[0]) pools.push_back(p);
    }
    if (pools.empty() || ranks_.size() != 1) return RAD_OK;
    std::vector<lora::LokrTerm> terms;
    RAD_TRY(lora::full_lokr_terms(P, ss, &terms, err));
    std::map<size_t, std::vector<const lora::LokrTerm*>> kron;   /* by LoRA pool */
    for (const lora::LokrTerm& t : terms) {
        const int32_t lp = P.lokr_pools[t.pool].lora_pool;
        if (lp >= 0) kron[(size_t)lp].push_back(&t);
    }

    /* One pool's stored planes: the dense delta, its canonical MXFP4 planes, then each operand's
     * stored form through the layout hook the base weight's own load used. */
    struct Out { std::vector<uint8_t> plane[3]; double rel = 0.0; std::string err; bool zero = false; };
    std::atomic<int64_t> ns_dense{ 0 }, ns_encode{ 0 }, ns_layout{ 0 };
    std::atomic<int64_t> ns_up{ 0 }, ns_kernel{ 0 }, ns_down{ 0 }, ns_prep{ 0 }, n_host{ 0 };
    const auto tick = [] { return std::chrono::steady_clock::now(); };
    const auto since = [](std::chrono::steady_clock::time_point t) {
        return (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count();
    };
    /* On a card the sum and its encoding are one launch a pool (lora/delta_gpu.h), over scratch
     * sized for the largest pool; the workers take turns at it and lay the planes out in parallel. */
    struct Gpu {
        bool on = false;
        std::mutex mu;
        RadStream st{};
        void *bs = nullptr, *a = nullptr, *w1 = nullptr, *w2 = nullptr, *codes = nullptr, *exps = nullptr,
             *stats = nullptr;
    } gpu;
    auto build = [&](size_t p, Out* o) {
        auto t0 = tick();
        const LoraPool& lp = P.lora_pools[p];
        const int64_t N = lp.N, K = lp.K;
        static const lora::PackedSite none;
        const lora::PackedSite& ps = p < packed.size() ? packed[p] : none;
        const auto kt = kron.find(p);
        const size_t n_kron = kt != kron.end() ? kt->second.size() : 0;
        std::vector<std::vector<float>> w1s(n_kron);
        for (size_t t = 0; t < n_kron; ++t) {
            const lora::LokrTerm* term = kt->second[t];
            const LokrPool& kp = P.lokr_pools[term->pool];
            w1s[t].resize((size_t)(kp.A * kp.B));
            for (size_t i = 0; i < w1s[t].size(); ++i)
                w1s[t][i] = (float)(term->strength * (double)rad_load_f32(term->module->t[0]->data,
                                                                          term->module->t[0]->dtype, (int64_t)i));
        }
        std::vector<uint8_t> codes((size_t)(N * K / 2)), exps((size_t)(N * (K / 32)));
        const int64_t r = ps.empty ? 0 : (ps.r_used > 0 && ps.r_used < lp.R ? ps.r_used : lp.R);
        if (gpu.on && r <= lora::kDeltaRankMax && n_kron <= (size_t)lora::kDeltaKronMax) {
            std::vector<float> bs((size_t)(N * r));
            for (int64_t y = 0; y < N && r > 0; ++y) {
                const float s = ps.scale[(size_t)y];
                for (int64_t j = 0; j < r; ++j)
                    bs[(size_t)(y * r + j)] = rad_bf16_to_f32(ps.b[(size_t)(y * lp.R + j)]) * s;
            }
            const int64_t groups = lora::delta_build_groups(N, K);
            std::vector<float> stats((size_t)(2 * groups));
            lora::DeltaBuildArgs a{};
            a.bs = (const float*)gpu.bs; a.a = (const uint16_t*)gpu.a;
            a.N = (int32_t)N; a.K = (int32_t)K; a.r = (int32_t)r; a.a_stride = (int32_t)K;
            a.n_kron = (int32_t)n_kron;
            a.codes = (uint8_t*)gpu.codes; a.exps = (uint8_t*)gpu.exps; a.stats = (float*)gpu.stats;
            int rc = RAD_OK;
            ns_prep += since(t0);
            {
                std::lock_guard<std::mutex> lk(gpu.mu);
                auto tg = tick();
                if (r > 0 && (rad_memcpy_async(gpu.bs, bs.data(), (int64_t)bs.size() * 4, gpu.st) < 0 ||
                              rad_memcpy_async(gpu.a, ps.a.data(), r * K * 2, gpu.st) < 0))
                    rc = RAD_E_DEVICE;
                int64_t o1 = 0, o2 = 0;
                for (size_t t = 0; t < n_kron && rc >= 0; ++t) {
                    const lora::LokrTerm* term = kt->second[t];
                    const LokrPool& kp = P.lokr_pools[term->pool];
                    lora::DeltaKron& q = a.kron[t];
                    q.w1 = (const float*)((char*)gpu.w1 + o1);
                    q.w2 = (const uint16_t*)((char*)gpu.w2 + o2);
                    q.A = (int32_t)kp.A; q.B = (int32_t)kp.B; q.C = (int32_t)kp.C; q.E = (int32_t)kp.E;
                    q.y_col = (int32_t)kp.y_col;
                    if (rad_memcpy_async((char*)gpu.w1 + o1, w1s[t].data(), kp.A * kp.B * 4, gpu.st) < 0 ||
                        rad_memcpy_async((char*)gpu.w2 + o2, term->module->t[3]->data, kp.C * kp.E * 2, gpu.st) < 0)
                        rc = RAD_E_DEVICE;
                    o1 += kp.A * kp.B * 4;
                    o2 += kp.C * kp.E * 2;
                }
                rad_stream_sync(gpu.st);
                ns_up += since(tg); tg = tick();
                if (rc >= 0 && rad_lora_delta_build_launch(&a, (void*)gpu.st) < 0) rc = RAD_E_DEVICE;
                rad_stream_sync(gpu.st);
                ns_kernel += since(tg); tg = tick();
                if (rc >= 0 && (rad_memcpy_async(codes.data(), gpu.codes, (int64_t)codes.size(), gpu.st) < 0 ||
                                rad_memcpy_async(exps.data(), gpu.exps, (int64_t)exps.size(), gpu.st) < 0 ||
                                rad_memcpy_async(stats.data(), gpu.stats, (int64_t)stats.size() * 4, gpu.st) < 0))
                    rc = RAD_E_DEVICE;
                if (rad_stream_sync(gpu.st) < 0) rc = RAD_E_DEVICE;
                ns_down += since(tg);
            }
            if (rc < 0) { o->err = "the delta build on the card failed"; return; }
            double e = 0.0, tot = 0.0;
            for (int64_t g = 0; g < groups; ++g) { e += stats[(size_t)(2 * g)]; tot += stats[(size_t)(2 * g + 1)]; }
            o->rel = tot > 0.0 ? e / tot : 0.0;
            ns_dense += since(t0);
        } else {
            if (n_host++ < 6)
                RAD_DEBUG("lora: delta pool '%s' built on the host: rank %lld, %zu LoKr terms, N %lld K %lld",
                          lp.weight.c_str(), (long long)r, n_kron, (long long)N, (long long)K);
            std::vector<float> d;
            lora::dense_delta(ps, N, K, lp.R, &d);
            for (size_t t = 0; t < n_kron; ++t) {
                const lora::LokrTerm* term = kt->second[t];
                const LokrPool& kp = P.lokr_pools[term->pool];
                lora::add_kron(&d, K, kp.y_col, w1s[t].data(), kp.A, kp.B,
                               (const uint16_t*)term->module->t[3]->data, kp.C, kp.E, 1.0);
            }
            ns_dense += since(t0);
            t0 = tick();
            o->rel = lora::mxfp4_encode(d.data(), N, K, codes.data(), exps.data());
            ns_encode += since(t0);
        }
        t0 = tick();
        for (int i = 0; i < 3; ++i) {
            const WeightInfo& w = P.weights[lp.d_base[i]];
            RadTensor pt[RAD_ENC_MAX_PLANES];
            weight_planes(w, pt);
            for (int k = 0; k < w.n_sel; ++k) {
                const uint32_t dt = w.enc.plane[w.sel[k]].dtype;
                if (dt == RAD_FP4E2M1 && w.sel_rows[k] == N && w.sel_cols[k] == K) pt[k].data = codes.data();
                else if (dt == RAD_E8M0 && w.sel_rows[k] == N && w.sel_cols[k] == K / 32) pt[k].data = exps.data();
                else { o->err = "the base weight '" + w.name + "' is not an [N, K] MXFP4 weight"; return; }
            }
            if (w.stored_bytes <= 0 || w.stored_bytes > lp.d_bytes[i]) {
                o->err = fmt("the base weight '%s' stores %lld bytes, the delta plane holds %lld",
                             w.name.c_str(), (long long)w.stored_bytes, (long long)lp.d_bytes[i]);
                return;
            }
            o->plane[i].assign((size_t)lp.d_bytes[i], 0);
            if (w.identity && !w.widen && !w.narrow) {
                if (w.n_sel != 1) { o->err = "an identity MXFP4 plane of more than one plane"; return; }
                std::memcpy(o->plane[i].data(), pt[0].data, (size_t)w.stored_bytes);
                continue;
            }
            if (w.lay_op < 0 || (size_t)w.lay_op >= P.ops.size()) { o->err = "the base weight has no layout op"; return; }
            const Resolved& rs = P.ops[(size_t)w.lay_op].bands[(size_t)w.lay_band].dom[w.lay_dom];
            const RadKernelInfo* ki = rs.row ? rs.row->info : nullptr;
            const int st = ki && ki->relayout
                               ? ki->relayout(rs.geom.params(), rs.geom.n_params(), w.lay_operand, &w.enc,
                                              w.sel, pt, w.n_sel, o->plane[i].data(), w.stored_bytes)
                               : RAD_E_UNSUPPORTED;
            if (st < 0) { o->err = fmt("the layout of '%s' failed: %s", w.name.c_str(), rad_strerror(st)); return; }
        }
        ns_layout += since(t0);
    };

    /* The stored planes are kept between loads, one file per (container, adapter files, strengths,
     * stored forms), beside the layout cache and under its eviction. The key leaves the engine
     * binary out: a rebuild that changes what a delta is bumps kDeltaVersion. */
    static const char* const kDeltaVersion = "delta v1";
    std::string stack;
    std::vector<std::string> files{};
    for (const lora::Strength& a : ss) {
        stack += fmt("%s%s*%.9g", stack.empty() ? "" : "+", a.name.c_str(), a.weight);
        files.push_back(a.file->path());
    }
    std::vector<LayoutCacheEntry> entries;
    for (size_t p : pools) {
        const LoraPool& lp = P.lora_pools[p];
        static const char* const part[3] = { "codes", "exp", "ref" };
        for (int i = 0; i < 3; ++i) {
            const WeightInfo& w = P.weights[lp.d_base[i]];
            LayoutCacheEntry e;
            e.name = "lora.delta." + lp.weight + "." + part[i];
            e.bytes = lp.d_bytes[i];
            e.form = fmt("%s|%s|%s|stored %lld|R %lld", kDeltaVersion, stack.c_str(), w.layout_tag.c_str(),
                         (long long)w.stored_bytes, (long long)lp.R);
            if (w.lay_op >= 0 && (size_t)w.lay_op < P.ops.size()) {
                const Resolved& rs = P.ops[(size_t)w.lay_op].bands[(size_t)w.lay_band].dom[w.lay_dom];
                if (rs.row) e.form += fmt("|%s operand %d", rs.row->info->name, (int)w.lay_operand);
            }
            entries.push_back(std::move(e));
        }
    }
    // LoRA combinations have their own bounded disk cache, independent of model weight layouts.
    const std::string cache_root = cfg_.radiance_home + "/cache";
    (void)::mkdir(cache_root.c_str(), 0700);
    const std::string cache_dir = cache_root + "/lora";
    const int64_t cache_cap = cfg_.lora.cache_max_gib << 30;
    const std::string cache_key = !cfg_.lora.delta_cache || cache_cap == 0 ? std::string()
                                             : layout_cache_key(file_->path(), files, cfg_.tp, entries);

    if (rad_dev_set(r.device) < 0) { *err = "cannot bind the device"; return RAD_E_DEVICE; }
    RadStream st{};
    if (rad_stream_create(&st, 0) < 0) { *err = "no copy stream"; return RAD_E_DEVICE; }
    LayoutCache cache;
    std::string why;
    if (!cache_key.empty() && cache.open(cache_dir, cache_key, entries, &why, cache_cap)) {
        /* A hit: every plane is a read and an upload. */
        int64_t cap = 0;
        for (const LayoutCacheEntry& e : entries) cap = std::max(cap, e.bytes);
        std::vector<uint8_t> buf((size_t)cap);
        int rc = RAD_OK;
        for (size_t i = 0; i < entries.size() && rc >= 0; ++i) {
            const LoraPool& lp = P.lora_pools[pools[i / 3]];
            const uint8_t* src = cache.data(i);
            if (!src) {
                if (!cache.read(i, 0, buf.data(), entries[i].bytes, false)) { rc = RAD_E_IO; break; }
                src = buf.data();
            }
            void* dst = P.buffers[lp.d_plane[i % 3]].ptr;
            if (!dst || rad_memcpy_async(dst, src, (size_t)entries[i].bytes, st) < 0 || rad_stream_sync(st) < 0)
                rc = RAD_E_DEVICE;
        }
        rad_stream_destroy(st);
        if (rc >= 0) {
            for (size_t p : pools) P.lora_pools[p].delta_slot = slot;
            *n_out = (int64_t)pools.size();
            *worst_out = -1.0;   /* from the cache: the build's error was reported when it was made */
            delta_kept_ = true;  /* clean (Stage 6): a park reads it back from the cache */
            RAD_INFO("lora: delta weights of %s read from %s", stack.c_str(), cache.path().c_str());
            return RAD_OK;
        }
        if (cache_only) {
            *err = "the cached delta weights could not be read";
            return RAD_E_NOTFOUND;
        }
        RAD_WARN("lora: the cached delta weights at %s could not be read; building them", cache.path().c_str());
        if (rad_stream_create(&st, 0) < 0) { *err = "no copy stream"; return RAD_E_DEVICE; }
    }
    if (cache_only) {
        rad_stream_destroy(st);
        *err = "no cached delta weights for " + stack;
        return RAD_E_NOTFOUND;
    }
    const bool fill = !cache_key.empty() && cache.begin(cache_dir, cache_key, entries, cache_cap, &why);
    if (!cache_key.empty() && !fill)
        RAD_INFO("lora: the delta weights of %s will not be kept between loads: %s", stack.c_str(), why.c_str());
    std::map<size_t, size_t> pool_at;
    for (size_t i = 0; i < pools.size(); ++i) pool_at[pools[i]] = i;
    std::string scratch_claim;
    bool skip_gpu = false;
    if (!device_is_host()) {
        int64_t mbs = 0, ma = 0, mw1 = 0, mw2 = 0, mcodes = 0, mexps = 0, mstats = 0;
        for (size_t p : pools) {
            const LoraPool& lp = P.lora_pools[p];
            mbs = std::max(mbs, lp.N * lp.R * 4);
            ma = std::max(ma, lp.R * lp.K * 2);
            mcodes = std::max(mcodes, lp.N * lp.K / 2);
            mexps = std::max(mexps, lp.N * (lp.K / 32));
            mstats = std::max(mstats, 8 * lora::delta_build_groups(lp.N, lp.K));
            int64_t s1 = 0, s2 = 0;
            const auto kt = kron.find(p);
            if (kt != kron.end())
                for (const lora::LokrTerm* t : kt->second) {
                    const LokrPool& kp = P.lokr_pools[t->pool];
                    s1 += kp.A * kp.B * 4;
                    s2 += kp.C * kp.E * 2;
                }
            mw1 = std::max(mw1, s1);
            mw2 = std::max(mw2, s2);
        }
        /* Stage 6: the build's scratch is taken by a claim when radiance manager arbitrates the engine
         * (§4.1), so it never takes memory another engine's claim counted on. */
        if (mem_agent_ && mem_agent_->arbitrated() && cfg_.mem_lora_park == "on") {
            const int64_t want = mbs + ma + mw1 + mw2 + mcodes + mexps + mstats + 7 * 256;
            const mp::ClaimResult cr = mem_agent_->claim_sync(want, "the LoRA delta build's scratch",
                                                              cfg_.mem_claim_timeout_s * 1000, mem_srv_.load() != nullptr);
            if (!cr.granted && cr.why.rfind("request_cancelled", 0) == 0) return RAD_E_CANCELLED;
            if (cr.granted) scratch_claim = cr.id;
            else RAD_WARN("lora: no claim for the delta build's scratch (%s); building on the host", cr.why.c_str());
            skip_gpu = !cr.granted;
        }
        const auto get = [&](int64_t n) { return skip_gpu ? nullptr : rad_dev_alloc(std::max<int64_t>(n, 256), RAD_MEM_DEVICE); };
        gpu.bs = get(mbs); gpu.a = get(ma); gpu.w1 = get(mw1); gpu.w2 = get(mw2);
        gpu.codes = get(mcodes); gpu.exps = get(mexps); gpu.stats = get(mstats);
        gpu.on = gpu.bs && gpu.a && gpu.w1 && gpu.w2 && gpu.codes && gpu.exps && gpu.stats &&
                 rad_stream_create(&gpu.st, 0) >= 0;
        if (!gpu.on) RAD_WARN("lora: no card memory for the delta build's scratch; building on the host");
    }
    const auto gpu_free = [&] {
        for (void* q : { gpu.bs, gpu.a, gpu.w1, gpu.w2, gpu.codes, gpu.exps, gpu.stats })
            if (q) rad_dev_free(q, RAD_MEM_DEVICE);
        if (gpu.on) rad_stream_destroy(gpu.st);
        if (!scratch_claim.empty() && mem_agent_) mem_agent_->claim_done(scratch_claim);
        scratch_claim.clear();
    };
    /* Workers build; this thread uploads each pool as it is ready and frees it, so the host
     * holds a few pools' planes at a time and never the whole delta. */
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<size_t, std::unique_ptr<Out>>> ready;
    std::atomic<size_t> next{ 0 };
    unsigned hw = std::max(1u, std::min(12u, std::thread::hardware_concurrency()));
    /* Host RAM for the workers: a pool's planes (about 0.6 N K bytes) a worker on the card, and on
     * the host its dense float delta and encoding besides (about 5.2 N K), plus the 4 pools waiting
     * for upload. The manager makes room first (a host claim); then only as many workers as
     * MemAvailable less mem-host-reserve-mib holds (a host build of 12 at once got krea2
     * OOM-killed). */
    {
        int64_t nk = 0;
        for (size_t p : pools) nk = std::max(nk, P.lora_pools[p].N * P.lora_pools[p].K);
        const int64_t per = gpu.on ? nk * 6 / 10 : nk * 52 / 10, queued = 4 * nk * 6 / 10;
        mp::host_budget().claim_room(per * (int64_t)hw + queued, "the LoRA delta build");
        int64_t avail = -1;
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof line, f))
                if (std::sscanf(line, "MemAvailable: %" SCNd64, &avail) == 1) { avail *= 1024; break; }
            std::fclose(f);
        }
        if (avail >= 0 && per > 0) {
            const int64_t room = avail - (cfg_.mem_host_reserve_mib << 20) - queued;
            const unsigned fit = (unsigned)std::clamp<int64_t>(room / per, 1, (int64_t)hw);
            if (fit < hw)
                RAD_INFO("lora: the delta build of %s on %u workers, not %u: %s of host memory available, %s a worker %s",
                         stack.c_str(), fit, hw, humanb(avail).c_str(), humanb(per).c_str(), gpu.on ? "on the card" : "on the host");
            hw = fit;
        }
    }
    std::vector<std::thread> th;
    for (unsigned t = 0; t < hw && t < pools.size(); ++t)
        th.emplace_back([&] {
            rad_dev_set(r.device);
            for (size_t i; (i = next.fetch_add(1)) < pools.size();) {
                auto o = std::make_unique<Out>();
                build(pools[i], o.get());
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return ready.size() < 4; });
                ready.emplace_back(pools[i], std::move(o));
                cv.notify_all();
            }
        });
    int rc = RAD_OK;
    for (size_t done = 0; done < pools.size(); ++done) {
        std::pair<size_t, std::unique_ptr<Out>> item;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return !ready.empty(); });
            item = std::move(ready.front());
            ready.pop_front();
            cv.notify_all();
        }
        if (rc < 0) continue;   /* drain the workers */
        const LoraPool& lp = P.lora_pools[item.first];
        Out& o = *item.second;
        if (!o.err.empty()) { rc = RAD_E_STATE; *err = "delta weights of '" + lp.weight + "': " + o.err; continue; }
        for (int i = 0; i < 3 && rc >= 0; ++i) {
            void* dst = P.buffers[lp.d_plane[i]].ptr;
            if (!dst || rad_memcpy_async(dst, o.plane[i].data(), o.plane[i].size(), st) < 0) rc = RAD_E_DEVICE;
        }
        /* The planes are pageable host memory: the copy is done before they are freed. */
        if (rc >= 0 && rad_stream_sync(st) < 0) rc = RAD_E_DEVICE;
        if (rc >= 0 && fill)
            for (int i = 0; i < 3; ++i) cache.put(pool_at[item.first] * 3 + (size_t)i, o.plane[i].data());
        if (rc < 0 && err->empty()) *err = "delta weights of '" + lp.weight + "': the device copy failed";
        *worst_out = std::max(*worst_out, std::sqrt(o.rel));
    }
    for (std::thread& t : th) t.join();
    rad_stream_destroy(st);
    gpu_free();
    /* The workers' per-thread malloc arenas keep what they freed (krea2 held 10.6 GiB of them
     * while resident): give it back to the host. */
    (void)malloc_trim(0);
    if (rc < 0) return rc;
    if (fill) {
        if (cache.commit(&why)) {
            delta_kept_ = true;
            RAD_INFO("lora: delta weights of %s kept at %s (%s)", stack.c_str(), cache.path().c_str(),
                     humanb(cache.file_bytes()).c_str());
        }
        else RAD_WARN("lora: the delta weights of %s were not kept: %s", stack.c_str(), why.c_str());
    }
    RAD_DEBUG("lora: delta build %s over %u threads, summed across them: %.1f s summing adapters, "
              "%.1f s encoding, %.1f s laying out; card: prep %.1f s, upload %.1f s, kernel %.1f s, "
              "download %.1f s; %lld pools on the host", gpu.on ? "on the card" : "on the host", hw, ns_dense.load() * 1e-9, ns_encode.load() * 1e-9,
              ns_layout.load() * 1e-9, ns_prep.load() * 1e-9, ns_up.load() * 1e-9, ns_kernel.load() * 1e-9,
              ns_down.load() * 1e-9, (long long)n_host.load());
    for (size_t p : pools) P.lora_pools[p].delta_slot = slot;
    *n_out = (int64_t)pools.size();
    return RAD_OK;
}

int Engine::lora_acquire(const std::string& name, int32_t* slot, uint64_t* uid,
                         std::shared_ptr<void>* hold) {
    return lora_table_.acquire(name, slot, uid, hold);
}

int Engine::lora_unload(const std::string& name, std::string* err, int* in_flight) {
    if (!lora_gen_) return lora_table_.unload(name, in_flight, err);
    /* A generator's adapter leaves the library, and every combination holding it its slot (at
     * once when idle, after its requests otherwise). */
    {
        std::lock_guard<std::mutex> lk(lora_lib_mu_);
        if (!lora_lib_.erase(name)) {
            *err = "no adapter named '" + name + "' is loaded";
            return RAD_E_NOTFOUND;
        }
    }
    *in_flight = 0;
    for (const std::string& k : lora_table_.names()) {
        bool uses = false;
        size_t at = 0;
        while (at <= k.size()) {
            const size_t plus = std::min(k.find('+', at), k.size());
            const std::string part = k.substr(at, plus - at);
            if (part.substr(0, part.rfind('*')) == name) uses = true;
            at = plus + 1;
        }
        if (!uses) continue;
        int n = 0;
        std::string e;
        lora_table_.unload(k, &n, &e);
        *in_flight += n;
    }
    return RAD_OK;
}

std::vector<std::string> Engine::lora_names() const {
    return lora_gen_ ? gen_lora_names() : lora_table_.names();
}

/* ================================================================== generator adapters */
int Engine::gen_lora_start() {
    /* Every slot's run of the slot-row table holds its own index (Program::lora_rows). */
    for (auto& rp : ranks_) {
        Rank& r = *rp;
        const Program& P = r.program;
        if (!P.lora_rows || P.lora_rows_n <= 0) continue;
        const int S = cfg_.lora.slots();
        std::vector<int32_t> v((size_t)(S * P.lora_rows_n));
        for (int s = 0; s < S; ++s)
            std::fill(v.begin() + (int64_t)s * P.lora_rows_n, v.begin() + (int64_t)(s + 1) * P.lora_rows_n, s);
        void* d = P.buffers[P.lora_rows].ptr;
        if (!d || rad_dev_set(r.device) < 0) {
            RAD_ERR("lora: rank %d: the slot-row table has no address", r.index);
            return RAD_E_STATE;
        }
        RadStream st{};
        if (rad_stream_create(&st, 0) < 0) return RAD_E_DEVICE;
        const int rc = rad_memcpy_async(d, v.data(), (int64_t)v.size() * 4, st);
        const int sy = rad_stream_sync(st);
        rad_stream_destroy(st);
        if (rc < 0 || sy < 0) return RAD_E_DEVICE;
    }
    lora_keys_ = std::make_unique<lora::KeyMap>(ranks_[0]->program, ranks_[0]->lora_sites);
    for (const auto& [name, path] : cfg_.lora.adapters) {
        std::string err;
        const int s = lora_load(name, path, &err);
        if (s < 0) {
            RAD_ERR("lora: adapter '%s' (%s): %s", name.c_str(), path.c_str(), err.c_str());
            return s;
        }
    }
    if (!cfg_.lora.dir.empty())
        RAD_INFO("lora: requests may name the %zu adapter files under %s", gen_lora_names().size(),
                 cfg_.lora.dir.c_str());
    return RAD_OK;
}

int Engine::gen_lora_open(const std::string& name, std::shared_ptr<const lora::AdapterFile>* out,
                          std::string* err) {
    {
        std::lock_guard<std::mutex> lk(lora_lib_mu_);
        auto it = lora_lib_.find(name);
        if (it != lora_lib_.end()) { *out = it->second.second; return RAD_OK; }
    }
    const std::string path = cfg_.lora.dir + "/" + name + ".safetensors";
    if (cfg_.lora.dir.empty() || !valid_name(name) || !is_file(path)) {
        *err = "no adapter named '" + name + "'" +
               (cfg_.lora.dir.empty() ? std::string(" is loaded")
                                      : " is loaded or under --lora-dir (GET /v1/loras lists them)");
        return RAD_E_NOTFOUND;
    }
    /* lora_load takes lora_mu_, which the caller holds: open here, as lora_load would. */
    auto f = std::make_shared<lora::AdapterFile>();
    RAD_TRY(f->open(path, err));
    RAD_INFO("lora: '%s' opened from --lora-dir -- %s, %zu modules", name.c_str(), f->kind_name(),
             f->modules().size());
    std::lock_guard<std::mutex> lk(lora_lib_mu_);
    lora_lib_[name] = { path, f };
    *out = f;
    return RAD_OK;
}

std::vector<std::string> Engine::gen_lora_names() const {
    std::set<std::string> n;
    {
        std::lock_guard<std::mutex> lk(lora_lib_mu_);
        for (const auto& [k, v] : lora_lib_) n.insert(k);
    }
    if (!cfg_.lora.dir.empty()) {
        /* Two levels: the directory and its subdirectories, as a UI's lora folder is laid out. */
        std::vector<std::string> dirs{ "" };
        for (size_t i = 0; i < dirs.size(); ++i) {
            const std::string rel = dirs[i];
            DIR* d = opendir((cfg_.lora.dir + "/" + rel).c_str());
            if (!d) continue;
            while (dirent* e = readdir(d)) {
                const std::string fn = e->d_name;
                if (fn.empty() || fn[0] == '.') continue;
                const std::string p = rel + fn;
                struct stat sb{};
                if (stat((cfg_.lora.dir + "/" + p).c_str(), &sb) != 0) continue;
                if (S_ISDIR(sb.st_mode)) { if (rel.empty()) dirs.push_back(p + "/"); continue; }
                const size_t k = fn.size();
                if (k > 12 && fn.compare(k - 12, 12, ".safetensors") == 0) {
                    const std::string stem = p.substr(0, p.size() - 12);
                    if (valid_name(stem)) n.insert(stem);
                }
            }
            closedir(d);
        }
    }
    return std::vector<std::string>(n.begin(), n.end());
}

int Engine::gen_lora_acquire(const std::vector<LoraUse>& uses_in, int32_t* slot,
                             std::shared_ptr<void>* hold, std::string* note, std::string* err) {
    *slot = -1;
    hold->reset();
    if (note) note->clear();
    if (!lora_gen_) { *err = "this model takes no adapters (start it with --lora or --lora-dir)"; return RAD_E_STATE; }
    /* One entry per adapter, strengths of a repeated name summed; strength 0 is no adapter. */
    std::map<std::string, double> by;
    for (const LoraUse& u : uses_in) {
        if (!std::isfinite(u.weight) || std::fabs(u.weight) > 16.0) {
            *err = fmt("adapter '%s': strength %g is outside [-16, 16]", u.name.c_str(), u.weight);
            return RAD_E_INVAL;
        }
        by[u.name] += u.weight;
    }
    std::vector<LoraUse> uses;
    for (const auto& [n, w] : by) if (w != 0.0) uses.push_back({ n, w });
    if (uses.empty()) return RAD_OK;
    if (uses.size() > 16) { *err = fmt("%zu adapters in one request; at most 16", uses.size()); return RAD_E_INVAL; }
    const std::string key = combo_key(uses);
    uint64_t uid = 0;
    /* Stage 6: a clean delta parked with its stack published comes back from the cache before any
     * request may hold the slot. The check and the fast acquire are one step under mem_delta_mu_,
     * which the park also holds while it marks the stack parked and checks for holds. */
    {
        bool reload = false;
        {
            std::lock_guard<std::mutex> dk(mem_delta_mu_);
            reload = mem_delta_parked_ && mem_delta_parked_stack_ == key;
            if (!reload && lora_table_.acquire(key, slot, &uid, hold) == RAD_OK) return RAD_OK;
        }
        if (reload) {
            std::lock_guard<std::mutex> lk(lora_mu_);
            int psl = -1;
            {
                std::lock_guard<std::mutex> dk(mem_delta_mu_);
                reload = mem_delta_parked_ && mem_delta_parked_stack_ == key;
                psl = mem_delta_parked_slot_;
            }
            if (reload) {
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<lora::Strength> ss;
                int rc = RAD_OK;
                for (const LoraUse& u : uses) {
                    lora::Strength st;
                    st.name = u.name;
                    st.weight = u.weight;
                    if (rc == RAD_OK) rc = gen_lora_open(u.name, &st.file, err);
                    ss.push_back(std::move(st));
                }
                int64_t pools = 0;
                double worst = 0.0;
                if (rc == RAD_OK) rc = mem_ensure_delta_locked(err, /*keep_mark=*/true);
                if (rc == RAD_E_CANCELLED) return rc; // Retain the parked stack; do not recompose for a dead request.
                if (rc == RAD_OK) rc = lora_delta_load(psl, {}, ss, &pools, &worst, err, /*cache_only=*/true);
                {
                    std::lock_guard<std::mutex> dk(mem_delta_mu_);
                    mem_delta_parked_stack_.clear();
                    mem_delta_parked_slot_ = -1;
                    /* The planes are committed whenever the commit succeeded, whatever the read did. */
                    bool committed = true;
                    for (const auto& run : mem_delta_runs_)
                        committed = committed && ranks_[0]->ctx.arena().is_committed(run.first, run.second);
                    if (committed) {
                        mem_delta_parked_ = false;
                        mem_delta_freed_ = 0;
                    }
                    if (rc == RAD_OK && pools > 0) {
                        mem_delta_key_ = key;
                        mem_delta_clean_ = true;
                        mem_delta_slot_ = psl;
                    }
                }
                if (rc == RAD_OK && pools > 0) {
                    RAD_INFO("lora: slot %d: the parked delta of %s came back from the cache in %.0f ms", psl, key.c_str(),
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                } else {
                    /* No cache after all: compose the stack again below. */
                    RAD_WARN("lora: the parked delta of %s could not be read back (%s); composing the stack again", key.c_str(),
                             err && !err->empty() ? err->c_str() : "no pools");
                    int in_flight = 0;
                    std::string ue;
                    (void)lora_table_.unload(key, &in_flight, &ue);
                    if (err) err->clear();
                }
            }
        }
        if (lora_table_.acquire(key, slot, &uid, hold) == RAD_OK) return RAD_OK;
    }

    std::lock_guard<std::mutex> lk(lora_mu_);
    if (lora_table_.acquire(key, slot, &uid, hold) == RAD_OK) return RAD_OK;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<lora::Strength> ss;
    for (const LoraUse& u : uses) {
        lora::Strength s;
        s.name = u.name;
        s.weight = u.weight;
        RAD_TRY(gen_lora_open(u.name, &s.file, err));
        ss.push_back(std::move(s));
    }
    for (const auto& r : ranks_) RAD_TRY(lora::validate_full_lokr(r->program, ss, err));
    /* A slot: free, or freed from the least recently used combination no request holds. */
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    int sl = -1;
    for (;;) {
        bool cooling = false;
        const int s = lora_table_.reserve(key, &sl, &cooling, err);
        if (s >= 0) break;
        if (s == RAD_E_FULL && !cooling) {
            std::string ev;
            if (lora_table_.evict_idle(&ev) == RAD_OK) continue;
            *err = fmt("all %d adapter slots are held by running requests with other adapters "
                       "(--max-loras); retry when one finishes", cfg_.lora.slots());
            return RAD_E_FULL;
        }
        if (s != RAD_E_FULL || stopping_.load(std::memory_order_acquire) ||
            std::chrono::steady_clock::now() >= give_up)
            return s;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    /* The composition below holds gigabytes on the host in pieces the allocator keeps once freed
     * (krea2 grew 1.5-3 GiB a stack switch while resident): handed back when this returns, after
     * `packed` and the composites are gone. */
    struct TrimAtExit { ~TrimAtExit() { (void)malloc_trim(0); } } trim_after_compose;
    const int rank = cfg_.lora.rank(true);
    std::map<std::string, lora::Composite> comp;
    lora::ComposeReport rep;
    RAD_TRY(lora::compose(*lora_keys_, ss, rank, &comp, &rep, err, true));
    const bool has_full_lokr = std::any_of(ss.begin(), ss.end(), [](const lora::Strength& a) {
        return std::any_of(a.file->modules().begin(), a.file->modules().end(), [](const lora::FileModule& m) {
            return m.kind == lora::FileModule::LOKR && m.t[0] && m.t[3];
        });
    });
    if (rep.modules == 0 && !has_full_lokr &&
        !lora::has_mix_loras(*lora_keys_, ss, ranks_[0]->program.lora_mix_pools)) {
        *err = "none of the adapters' modules is a module of this model" +
               (rep.unplaced.empty() ? std::string() : " (" + rep.unplaced[0] + ")");
        return RAD_E_NOTFOUND;
    }
    std::map<std::string, lora::AdModule> mods = lora::as_modules(comp, *lora_keys_);
    std::vector<std::vector<lora::PackedSite>> packed(ranks_.size());
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        lora::AdapterInfo info;
        const int s = lora::pack_modules(ranks_[ri]->lora_sites, rank, mods, &info, &packed[ri], err,
                                         /*compact=*/true);
        if (s < 0) {
            if (ranks_.size() > 1) *err = fmt("rank %zu: ", ri) + *err;
            return s;
        }
        /* Pools past the last one a site names hold nothing (lora_declare's dropped GEMMs). */
        packed[ri].resize(ranks_[ri]->program.lora_pools.size());
    }
    /* The composition is in `packed` now; a stack of high ranks holds gigabytes here, and the
     * delta build below needs the room. */
    mods.clear();
    comp.clear();
    RAD_TRY(lora_copy(sl, packed, err));
    /* The ranks each pool takes in this slot, before a pass can name the slot (the publish). */
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Program& P = ranks_[ri]->program;
        const size_t S = (size_t)cfg_.lora.slots();
        for (size_t p = 0; p < P.lora_pools.size() && p < packed[ri].size(); ++p)
            if (p * S + (size_t)sl < P.lora_rused.size())
                P.lora_rused[p * S + (size_t)sl] = packed[ri][p].empty ? 0 : (int32_t)packed[ri][p].r_used;
    }
    for (auto& rank_ptr : ranks_) {
        Rank& r = *rank_ptr;
        if (rad_dev_set(r.device) < 0) return RAD_E_DEVICE;
        RadStream stream{};
        if (rad_stream_create(&stream, 0) < 0) return RAD_E_DEVICE;
        int rc = lora::copy_full_lokr(r.program, sl, ss, stream, err);
        if (rc >= 0) rc = lora::copy_mix_loras(r.program, *lora_keys_, sl, ss, stream, err);
        rad_stream_destroy(stream);
        if (rc < 0) return rc;
    }
    int64_t full_lokr_modules = 0;
    for (const auto& lp : ranks_[0]->program.lokr_pools) full_lokr_modules += lp.active[sl] != 0;
    int64_t delta_pools = 0;
    double delta_worst = 0.0;
    const auto td = std::chrono::steady_clock::now();
    if (cfg_.lora.delta) {
        /* Stage 6: the planes may be parked (decommitted); commit them, under a claim, before a
         * byte is written. Until the load ends they hold no stack. */
        RAD_TRY(mem_ensure_delta_locked(err));
        {
            std::lock_guard<std::mutex> dk(mem_delta_mu_);
            mem_delta_key_.clear();
            mem_delta_clean_ = false;
        }
        RAD_TRY(lora_delta_load(sl, packed[0], ss, &delta_pools, &delta_worst, err));
        if (delta_pools) {
            std::lock_guard<std::mutex> dk(mem_delta_mu_);
            mem_delta_key_ = key;
            mem_delta_clean_ = delta_kept_;
            mem_delta_slot_ = sl;
        }
    }
    if (delta_pools) {
        const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
        if (delta_worst < 0.0)
            RAD_INFO("lora: slot %d: delta weights for %lld pools in %.0f ms, from the cache", sl,
                     (long long)delta_pools, dms);
        else
            RAD_INFO("lora: slot %d: delta weights for %lld pools built in %.0f ms; a stored delta is "
                     "within %.1f%% of the exact one at worst", sl, (long long)delta_pools, dms,
                     100.0 * delta_worst);
    }
    lora_table_.publish(sl, key, "");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::string n;
    if (!rep.unplaced.empty())
        n += fmt("%zu adapter module%s not on this model (%s)", rep.unplaced.size(),
                 rep.unplaced.size() == 1 ? "" : "s", rep.unplaced[0].c_str());
    if (rep.exact < rep.modules)
        n += fmt("%s%lld module%s past rank %d were truncated to it, keeping at worst %.1f%% of the "
                 "delta (%s)", n.empty() ? "" : "; ", (long long)(rep.modules - rep.exact),
                 rep.modules - rep.exact == 1 ? "" : "s", rank, 100.0 * rep.worst_kept,
                 rep.worst_module.c_str());
    RAD_INFO("lora: slot %d <- %s: %lld lowrank modules (%lld exact), %lld exact full-LoKr modules in %.0f ms%s%s",
             sl, key.c_str(), (long long)rep.modules, (long long)rep.exact,
             (long long)full_lokr_modules, ms, n.empty() ? "" : "; ", n.c_str());
    if (note) *note = n;
    if (lora_table_.acquire(key, slot, &uid, hold) != RAD_OK) {
        *err = "the combination's slot was taken back before the request could hold it; retry";
        return RAD_E_STATE;
    }
    return RAD_OK;
}

}  /* namespace rad */
