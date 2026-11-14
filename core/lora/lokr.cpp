/* Exact full-factor LoKr for generators. A request's low-rank adapters still use the
 * ordinary pools. A full Kronecker delta is kept separately as W1[A,B], W2[C,E]:
 *
 *   U[m,j,c] = sum_e X[m,j*E+e] W2[c,e]
 *   Y[m,i*C+c] += sum_j strength*W1[i,j] U[m,j,c]
 *
 * Inventory happens before arena planning, so every resident factor and the shared
 * scratch are budgeted. Only a complete unsharded source module is admitted; fused
 * checkpoint weights keep each source's y offset. Unsupported shapes never silently
 * fall back to rank truncation. The actual Krea realism adapter stores BF16 W2; a
 * different storage precision is refused rather than narrowed during loading.
 */
#include "lokr.h"
#include "build/rad_build.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include <filesystem>
#include <algorithm>

namespace rad::lora {
namespace {
std::string canonical(const std::string& s) {
    std::error_code ec;
    const auto p = std::filesystem::weakly_canonical(s, ec);
    return ec ? s : p.string();
}
rad_buf persist(Builder& b, const std::string& name, uint32_t dt, std::initializer_list<int64_t> sh) {
    RadBufDecl d{};
    d.dtype = dt;
    d.rank = sh.size();
    d.domain = RAD_DOMAIN_DEVICE;
    d.kind = RAD_BUF_PERSIST;
    std::copy(sh.begin(), sh.end(), d.shape);
    return b.decl_buffer(name.c_str(), &d);
}
int fail(std::string* e, const std::string& s) { *e = s; return RAD_E_UNSUPPORTED; }
}

int declare_full_lokr(Builder& b, const LoraConfig& cfg, const std::vector<Site>& sites,
                      int64_t rows, const std::vector<char>& delta_pools, std::string* err) {
    Program& p = b.program();
    p.lokr_pools.clear();
    p.lokr_t = 0;
    p.lokr_width = 0;
    p.lokr_rows = std::min<int64_t>(256, rows);
    std::set<std::string> paths;
    for (const auto& v : cfg.adapters) if (std::filesystem::is_regular_file(v.second)) paths.insert(canonical(v.second));
    if (!cfg.dir.empty()) {
        std::error_code ec;
        for (std::filesystem::recursive_directory_iterator it(cfg.dir, ec), end; !ec && it != end; it.increment(ec))
            if (it->is_regular_file() && it->path().extension() == ".safetensors") paths.insert(canonical(it->path().string()));
    }
    KeyMap km(p, sites);
    for (const auto& path : paths) {
        AdapterFile f; std::string why;
        if (f.open(path, &why) < 0) continue; // Other architectures' files may share the library.
        for (const auto& m : f.modules()) {
            if (m.kind != FileModule::LOKR || !m.t[0] || !m.t[3]) continue;
            for (const auto& target : km.resolve(m.key, &why)) {
                if (m.t[0]->shape.size() != 2 || m.t[3]->shape.size() != 2 || m.t[3]->dtype != RAD_BF16 ||
                    (m.t[0]->dtype != RAD_BF16 && m.t[0]->dtype != RAD_F16 && m.t[0]->dtype != RAD_F32))
                    return fail(err, path + ": exact full LoKr requires matrix factors and BF16 w2");
                const int64_t A=m.t[0]->shape[0], B=m.t[0]->shape[1], C=m.t[3]->shape[0], E=m.t[3]->shape[1];
                if (target.from_lo || target.from_hi || target.to_lo)
                    return fail(err, path + ": sliced LoKr aliases are unsupported");
                bool placed = false;
                std::set<int> pools;
                for (const auto& s : sites) for (const auto& part : s.parts) {
                    if (part.module != target.module || !pools.insert(s.pool).second) continue;
                    if (p.ctx.world_size != 1 || part.src_lo != 0 || part.src_hi != A*C || s.K_r != B*E)
                        return fail(err, path + ": full LoKr requires an unsharded complete module site");
                    LokrPool lp; lp.path=path; lp.key=m.key; lp.module=target.module; lp.lora_pool=s.pool;
                    lp.A=A; lp.B=B; lp.C=C; lp.E=E; lp.y_col=part.y_col; lp.active.assign(cfg.slots(), 0);
                    const bool delta = s.pool >= 0 && (size_t)s.pool < delta_pools.size() && delta_pools[(size_t)s.pool];
                    if (!delta) {
                        const std::string stem="lokr."+std::to_string(p.lokr_pools.size());
                        lp.w1=persist(b,stem+".w1",RAD_F32,{cfg.slots(),A,B});
                        lp.w2=persist(b,stem+".w2",RAD_BF16,{cfg.slots(),C,E});
                        if (!lp.w1 || !lp.w2) return fail(err,"cannot declare full LoKr factors");
                        p.lokr_width=std::max(p.lokr_width,B*C);
                    }
                    p.lokr_pools.push_back(std::move(lp)); placed=true;
                }
                if (!placed) return fail(err,path+": full LoKr module has no complete resolved site: "+target.module);
            }
        }
    }
    if (p.lokr_width > 0) {
        int64_t bytes=0;
        for (const auto& lp:p.lokr_pools) if (lp.w1) bytes+=cfg.slots()*(4*lp.A*lp.B+2*lp.C*lp.E);
        RAD_INFO("lokr: %zu exact full-factor sites, %s factors, %s shared scratch",
                 p.lokr_pools.size(), humanb(bytes).c_str(),
                 humanb(8*p.lokr_rows*p.lokr_width).c_str());
        p.lokr_t=persist(b,"lokr.t",RAD_F32,{2*p.lokr_rows,p.lokr_width});
        if (!p.lokr_t) return fail(err,"cannot declare full LoKr scratch");
    }
    return RAD_OK;
}

int declare_lokr_site(Builder& b, const Site& s, uint32_t ad, uint32_t yd, int64_t group,
                      int64_t lo, int64_t hi, LoraIssueSite* is, std::string* err) {
    Program& p=b.program();
    for (size_t k=0;k<p.lokr_pools.size();++k) {
        const auto& lp=p.lokr_pools[k]; if (lp.lora_pool!=s.pool) continue;
        RadParam mp[]={RAD_RANGE("M",lo,hi),RAD_INT("A",lp.A),RAD_INT("B",lp.B),RAD_INT("C",lp.C),RAD_INT("S",p.lora_pools[s.pool].S),RAD_STR("dtype",rad_dtype_name(yd))};
        const auto mix = b.decl_op("lokr_mix",mp,6,nullptr,0);
        if (!mix) return fail(err,"exact LoKr mixing kernel did not resolve");
        p.ops[mix].anchor=s.gemm;
        // Consecutive B entries describe one factorized LoKr site. This keeps the
        // internal issue record unchanged while each column slice has its own scale origin.
        for (int64_t j=0; j<lp.B; ++j) {
            std::vector<RadParam> sp={RAD_RANGE("M",lo,hi),RAD_INT("K",lp.E),RAD_INT("R",lp.C),
                RAD_INT("S",p.lora_pools[s.pool].S),RAD_INT("group",group),RAD_STR("dtype",rad_dtype_name(ad))};
            if (group>0) sp.push_back(RAD_INT("group_offset", (j*lp.E)%group));
            LokrIssue li; li.pool=k; li.group=group; li.mix=mix;
            li.shrink=b.decl_op(group>0 ? "lora_shrink_offset" : "lora_shrink",sp.data(),sp.size(),nullptr,0);
            if (!li.shrink) return fail(err,"exact LoKr factor multiplication kernel did not resolve");
            p.ops[li.shrink].anchor=s.gemm;
            is->lokr.push_back(li);
        }
    }
    return RAD_OK;
}

int validate_full_lokr(const Program& p, const std::vector<Strength>& ads, std::string* err) {
    for (const auto& ad : ads) for (const auto& m : ad.file->modules()) {
        if (m.kind!=FileModule::LOKR || !m.t[0] || !m.t[3] || ad.weight==0) continue;
        const std::string path=canonical(ad.file->path()); bool found=false;
        for (const auto& lp:p.lokr_pools) if(lp.path==path && lp.key==m.key) {
            found=true;
            if (m.t[0]->shape!=std::vector<int64_t>{lp.A,lp.B} || m.t[3]->shape!=std::vector<int64_t>{lp.C,lp.E} || m.t[3]->dtype!=RAD_BF16)
                return fail(err,"full LoKr changed shape or dtype since model declaration");
        }
        if (!found) return fail(err,"full LoKr was not present in the declared adapter inventory: "+path+": "+m.key);
    }
    return RAD_OK;
}

int full_lokr_terms(const Program& p, const std::vector<Strength>& ads, std::vector<LokrTerm>* out,
                    std::string* err) {
    out->clear();
    std::map<size_t, LokrTerm> terms;
    for (const auto& ad : ads) for (const auto& m : ad.file->modules()) {
        if (m.kind!=FileModule::LOKR || !m.t[0] || !m.t[3] || ad.weight==0) continue;
        const std::string path=canonical(ad.file->path()); bool found=false;
        for (size_t k=0;k<p.lokr_pools.size();++k) {
            const auto& lp=p.lokr_pools[k]; if(lp.path!=path || lp.key!=m.key) continue;
            if (m.t[0]->shape!=std::vector<int64_t>{lp.A,lp.B} || m.t[3]->shape!=std::vector<int64_t>{lp.C,lp.E} || m.t[3]->dtype!=RAD_BF16)
                return fail(err,"full LoKr changed shape or dtype since model declaration");
            auto [it, inserted] = terms.emplace(k, LokrTerm{k, &m, ad.weight});
            if (!inserted) it->second.strength += ad.weight;
            found=true;
        }
        if (!found) return fail(err,"full LoKr was not present in the declared adapter inventory: "+path+": "+m.key);
    }
    for (const auto& [k, t] : terms) out->push_back(t);
    return RAD_OK;
}

int copy_full_lokr(Program& p, int slot, const std::vector<Strength>& ads, RadStream stream, std::string* err) {
    RAD_TRY(validate_full_lokr(p, ads, err));
    // Validate the entire request before copying anything; a newly added file needs a model reload.
    struct Copy { size_t pool; const FileModule* module; double strength; };
    std::map<size_t, Copy> copies;
    for (const auto& ad : ads) for (const auto& m : ad.file->modules()) {
        if (m.kind!=FileModule::LOKR || !m.t[0] || !m.t[3] || ad.weight==0) continue;
        const std::string path=canonical(ad.file->path()); bool found=false;
        for (size_t k=0;k<p.lokr_pools.size();++k) {
            const auto& lp=p.lokr_pools[k]; if(lp.path==path && lp.key==m.key) {
                auto [it, inserted] = copies.emplace(k, Copy{k, &m, ad.weight});
                if (!inserted) it->second.strength += ad.weight;
                found=true;
            }
        }
        if (!found) return fail(err,"full LoKr was not present in the declared adapter inventory: "+path+": "+m.key);
    }
    for(auto& lp:p.lokr_pools) lp.active[slot]=0;
    for(const auto& [key, cp]:copies) {
        auto& lp=p.lokr_pools[cp.pool]; const auto& m=*cp.module;
        if (!lp.w1) continue;   // a delta-weights pool: the delta holds this module
        if (m.t[0]->shape!=std::vector<int64_t>{lp.A,lp.B} || m.t[3]->shape!=std::vector<int64_t>{lp.C,lp.E} || m.t[3]->dtype!=RAD_BF16)
            return fail(err,"full LoKr changed shape or dtype since model declaration");
        std::vector<float> w1(lp.A*lp.B);
        for(size_t i=0;i<w1.size();++i) w1[i]=float(cp.strength*rad_load_f32(m.t[0]->data,m.t[0]->dtype,i));
        char* dst1=(char*)p.buffers[lp.w1].ptr+slot*w1.size()*4;
        char* dst2=(char*)p.buffers[lp.w2].ptr+slot*lp.C*lp.E*2;
        // Sync before temporary host factors die. W2 remains owned by the adapter library.
        if(rad_memcpy_async(dst1,w1.data(),w1.size()*4,stream)<0 || rad_memcpy_async(dst2,m.t[3]->data,lp.C*lp.E*2,stream)<0 || rad_stream_sync(stream)<0)
            return fail(err,"full LoKr device copy failed");
        lp.active[slot]=1;
    }
    return RAD_OK;
}
}
