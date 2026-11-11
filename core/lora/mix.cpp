/* Krea's twelve-tap scalar projector is a learned weight vector read by mix_rows.
 * Its adapter is a [1,r]@[r,12] linear delta. Each request slot receives its own
 * effective F32 vector; a base request keeps the original immutable base weight. */
#include "mix.h"
#include "build/rad_build.h"
#include "rad_plugin.h"
#include <algorithm>
#include <cstring>

namespace rad::lora {
namespace {
int fail(std::string* err, const std::string& why) { *err=why; return RAD_E_UNSUPPORTED; }
}
int declare_mix_loras(Builder& b, const LoraConfig& cfg, std::string* err) {
    Program& p=b.program(); p.lora_mix_pools.clear();
    if (!p.meta.arch_id || std::strcmp(p.meta.arch_id,"krea2")) return RAD_OK;
    for (size_t i=1; i<p.ops.size(); ++i) {
        const auto& op=p.ops[i];
        if (op.op!="mix_rows" || op.weights.size()!=1) continue;
        long long k=0;
        if (!op.base.get_i("k",&k) || k!=12) continue;
        const auto wh=op.weights[0]; const auto& w=p.weights[wh];
        std::string module;
        for (const auto& map:p.name_map) {
            if (!map.declared || map.declared!=w.source || map.mode!=RAD_MAP_COPY || map.n_src!=1 || !map.src[0]) continue;
            const std::string name=map.src[0];
            if (name=="transformer.txtfusion.projector.weight" || name=="transformer.text_fusion.projector.weight")
                module=name.substr(0,name.size()-7);
        }
        if (module.empty()) continue;
        if (w.decl.shard!=RAD_SHARD_NONE || (w.decl.dtype!=RAD_BF16 && w.decl.dtype!=RAD_F16 && w.decl.dtype!=RAD_F32) || w.logical_bytes!=12*rad_dtype_bits(w.decl.dtype)/8)
            return fail(err,"Krea mix_rows adapters require twelve plain unsharded weights");
        LoraMixPool pool;pool.module=module;pool.op=i;pool.weight=wh;
        pool.operand=op.weight_opd.size()==1 ? op.weight_opd[0] : 1;
        if(pool.operand!=1)return fail(err,"mix_rows projector requires its declared weight operand at index one");
        pool.width=12;pool.active.assign(cfg.slots(),0);
        RadBufDecl d{};d.dtype=RAD_F32;d.rank=2;d.shape[0]=cfg.slots();d.shape[1]=12;
        d.kind=RAD_BUF_PERSIST;d.domain=RAD_DOMAIN_DEVICE;
        pool.values=b.decl_buffer("lora.mix_rows.projector",&d);
        if (!pool.values) return fail(err,"cannot declare mix_rows adapter slot values");
        p.lora_mix_pools.push_back(std::move(pool));
    }
    return RAD_OK;
}

bool has_mix_loras(const KeyMap& km, const std::vector<Strength>& ads, const std::vector<LoraMixPool>& pools) {
    for (const auto& ad:ads) for (const auto& m:ad.file->modules()) {
        std::string why;
        for (const auto& t:km.resolve(m.key,&why)) for (const auto& pool:pools)
            if (t.module==pool.module) return true;
    }
    return false;
}

int mix_lora_delta(const KeyMap& km, const std::vector<Strength>& ads, const std::string& module,
                   int64_t width, std::vector<float>* out, bool* active, std::string* err) {
    out->assign(width,0.f);*active=false;
    for (const auto& ad:ads) for (const auto& m:ad.file->modules()) {
        std::string why;
        for (const auto& t:km.resolve(m.key,&why)) {
            if (t.module!=module || ad.weight==0) continue;
            if (t.from_lo || t.from_hi || t.to_lo) return fail(err,"sliced mix_rows adapter alias is unsupported");
            Delta delta;
            const int rc=module_delta(m,ad.weight,&delta,err);if(rc<0)return rc;
            if(delta.N!=1 || delta.K!=width) return fail(err,"mix_rows adapter must produce one row over twelve taps");
            if(delta.low_rank) {
                for(int64_t k=0;k<width;++k) for(int64_t r=0;r<delta.r;++r)
                    (*out)[k]+=delta.B[r]*delta.A[r*width+k];
            } else {
                std::vector<float> eye(width*width,0.f),dense(width);
                for(int64_t k=0;k<width;++k)eye[k*width+k]=1.f;
                delta.apply(eye.data(),width,dense.data());
                for(int64_t k=0;k<width;++k)(*out)[k]+=dense[k];
            }
            *active=true;
        }
    }
    return RAD_OK;
}

int copy_mix_loras(Program& p, const KeyMap& km, int slot, const std::vector<Strength>& ads,
                   RadStream stream, std::string* err) {
    for(auto& pool:p.lora_mix_pools) {
        pool.active[slot]=0;
        std::vector<float> delta;bool active=false;
        int rc=mix_lora_delta(km,ads,pool.module,pool.width,&delta,&active,err);
        if(rc<0)return rc;
        if(!active)continue;
        if(pool.base.empty()) {
            const auto& w=p.weights[pool.weight];
            std::vector<uint8_t> raw(w.logical_bytes);
            if(!w.ptr || rad_memcpy_async(raw.data(),w.ptr,raw.size(),stream)<0 || rad_stream_sync(stream)<0)
                return fail(err,"cannot read immutable mix_rows base weights");
            pool.base.resize(pool.width);
            for(int64_t k=0;k<pool.width;++k)pool.base[k]=rad_load_f32(raw.data(),w.decl.dtype,k);
        }
        for(int64_t k=0;k<pool.width;++k)delta[k]+=pool.base[k];
        void* values=p.buffers[pool.values].ptr;
        if(!values)return fail(err,"mix_rows adapter values have no device address");
        char* dst=(char*)values+slot*pool.width*4;
        if(rad_memcpy_async(dst,delta.data(),pool.width*4,stream)<0 || rad_stream_sync(stream)<0)
            return fail(err,"cannot copy effective mix_rows adapter weights");
        pool.active[slot]=1;
        RAD_INFO("lora: slot %d effective mix_rows weights: %s (%lld taps)", slot,
                 pool.module.c_str(), (long long)pool.width);
    }
    return RAD_OK;
}
}
