// Selector reconstructed from MegaCapybara v1.38 Qwen38 selector_walk PTX.
// Derived from MegaCapybara, Copyright (c) 2026 Perkel's Software Corner.
// MIT: ../recovered-v1.38/LICENSE.MegaCapybara.txt
// Verifier: linear acceptance/residual formula observed at host 0x143470.
// Not original verifier bytes, not the separate forest RRS algorithm.
#include <hip/hip_runtime.h>
#include "mcproto.h"
#include "r4d_emit.h"
#include "../ptx-port/selector_walk_body.hpp"
#include <cmath>

const void** r4d_dispatch_log=nullptr;
int r4d_dispatch_cap=0,r4d_dispatch_n=0;

namespace {
struct RadianceWalkIO {
    const int32_t *ids,*anchors;const float* base;const uint16_t *hp,*predecessor,*candidate;
    int32_t* out;const uint32_t* draws;uint32_t* states;
    int steps,cand_ld,hp_ld,astride,out_ld,draw_ld,st_round,st_row,hp_f32;
    static constexpr bool has_mass=false;
    __device__ const RadDflashCoupleDraw& draw(int s)const{
        return *reinterpret_cast<const RadDflashCoupleDraw*>(draws+s*draw_ld);
    }
    __device__ RadDflashCoupleState* state(int s,int p)const{
        return reinterpret_cast<RadDflashCoupleState*>(states+p*st_round+s*st_row);
    }
    __device__ WalkSettings config(int s)const{
        const auto& d=draw(s);
        // Controlled experiment: the original benchmark uses draft top_p=1.
        // Upstream host routing of this knob is not recovered; do not silently
        // equate target top_p with draft top_p when comparing kernel numbers.
#ifdef MC_FULL_SUPPORT
        const float top_p=1.0f;
#else
        const float top_p=d.top_p;
#endif
        return {d.draw.mode==1?d.temperature:0.0f,top_p,
                d.draw.seed^(d.draw.base*0x9e3779b97f4a7c15ULL),0,0};
    }
    __device__ int anchor(int s)const{return anchors[s*astride];}
    __device__ int id(int s,int p,int k)const{return ids[(s*steps+p)*cand_ld+k];}
    __device__ int map(int token)const{return token;} // producer already uses global IDs
    __device__ float feature(int s,int p,int r)const{
        const int at=(s*steps+p)*hp_ld+r;
        return hp?(hp_f32?((const float*)hp)[at]:walk_expand(hp[at])):1.0f;
    }
    __device__ float unary(int s,int p,int k)const{return base[(s*steps+p)*cand_ld+k];}
    __device__ void write_mapped(int,int,int,int)const{} // global IDs already present
    __device__ void write_q(int s,int p,int k,float q)const{state(s,p)->q[k]=q;}
    __device__ void write_mass(int,int,float)const{}
    __device__ void bypass(int,int)const{}
    __device__ void finish(int s,int p,int token)const{
        RadDflashCoupleState result{};const auto& d=draw(s);
        result.draw=d.draw;result.round=p+1;result.x=token;
        for(int k=0;k<16;++k)result.ids[k]=-1;
        if(d.draw.mode==1){
            for(int k=0;k<16;++k){
                const float q=state(s,p)->q[k];
                if(q>0){result.ids[result.count]=id(s,p,k);result.q[result.count++]=q;}
            }
            // Source-FP32 Q is supported by the rebuilt existing verifier too.
            result.status=1;
            if(!result.count)result.status=-1;
        }
        *state(s,p)=result;out[s*out_ld+p]=token;
    }
};
__global__ __launch_bounds__(256) void mcproto_selector_kernel(
    const int32_t* ids,const float* unary,const uint16_t* hp,const int32_t* anchors,
    const uint16_t* pred,const uint16_t* succ,int32_t* out,const uint32_t* draws,uint32_t* states,
    int M,int steps,int V,int cand_ld,int hp_ld,int astride,int out_ld,int draw_ld,int st_round,int st_row,int hp_f32){
    if(blockIdx.x>=M)return;
    RadianceWalkIO io{ids,anchors,unary,hp,pred,succ,out,draws,states,
                      steps,cand_ld,hp_ld,astride,out_ld,draw_ld,st_round,st_row,hp_f32};
    __shared__ int bad;
    if(threadIdx.x==0)bad=io.anchor(blockIdx.x)<0||io.anchor(blockIdx.x)>=V;
    __syncthreads();
    if(threadIdx.x<steps*16){
        const int token=io.id(blockIdx.x,threadIdx.x/16,threadIdx.x%16);
        if(token<0||token>=V)atomicOr(&bad,1);
    }
    __syncthreads();if(bad)return;
    reconstructed_walk_body(io);
}

constexpr int limit=1024;
__global__ __launch_bounds__(128) void mcproto_verify_kernel(
    const int32_t* ids0,const float* val0,const uint32_t* params0,const uint32_t* state0,int32_t* token,
    int64_t M,int64_t n,int64_t vocab,int64_t ld0,int64_t ld1,int64_t ld2,int64_t ld3,int64_t ld4,
    const int32_t* block_owned,int64_t owned_ld){
    const int64_t row=blockIdx.x;if(row>=M)return;
    if(block_owned&&block_owned[row*owned_ld]!=-1)return;
    const auto& s=*reinterpret_cast<const RadDflashCoupleState*>(state0+row*ld3);
    const auto& p=*reinterpret_cast<const RadSampleParams*>(params0+row*ld2);
    const int32_t* ids=ids0+row*ld0;const float* val=val0+row*ld1;
    __shared__ double w[limit],residual[limit],pq[16],normalization;
    __shared__ float top;
    __shared__ int eligible,accepted,first[16],active[limit],count;
    if(threadIdx.x==0){
        eligible=(s.status==1||s.status==RAD_DFLASH_MC_STATUS)&&!(p.flags&RAD_SP_GREEDY)&&
            s.draw.seed==p.seed&&s.pos==p.pos&&rad_mtp_couple_state_valid(s,vocab);
        top=-INFINITY;accepted=0;count=0;
        if(eligible)for(int j=0;j<n;++j){
            if(ids[j]<0)continue;
            if(ids[j]>=vocab||val[j]!=val[j]||val[j]==INFINITY){eligible=0;break;}
            if(val[j]>top)top=val[j];
            // Radiance's top-k plane is padded to 1024. Compact only padding /
            // -inf, retaining target order and duplicates; no probability math
            // or summation of nonzero terms is reordered.
            if(val[j]!=-INFINITY)active[count++]=j;
        }
        if(top==-INFINITY)eligible=0;
    }
    __syncthreads();if(!eligible)return;
    for(int j=threadIdx.x;j<count;j+=blockDim.x)
        w[j]=::exp((double)val[active[j]]-top);
    __syncthreads();
    if(threadIdx.x==0){
        // MC accepts before constructing the residual. Only P(x), not P at
        // every Q token, is needed on the accepted path.
        normalization=0;double px=0;
        for(int j=0;j<count;++j){
            normalization+=w[j];if(ids[active[j]]==s.x)px+=w[j];
        }
        int ix=-1;for(int k=0;k<s.count;++k)if(s.ids[k]==s.x)ix=k;
        if(!(normalization>0)||!rad_spechub_finite(normalization)||ix<0)eligible=0;
        else if(px/normalization>rad_spechub_uniform(p.seed,p.pos,RAD_SAMPLE_KEY_ACCEPT)*s.q[ix]){
            token[row*ld4]=s.x;accepted=1;
        }
    }
    __syncthreads();if(!eligible||accepted)return; // MC: residual work only after rejection
    // Preserve duplicate-ID aggregation, but defer it until rejection and
    // parallelize across Q tokens. Each per-token sum keeps ascending order.
    if(threadIdx.x<s.count){
        const int k=threadIdx.x;double sum=0;int at=-1;
        for(int j=0;j<count;++j)if(ids[active[j]]==s.ids[k]&&w[j]>0){
            sum+=w[j];if(at<0)at=j;
        }
        pq[k]=sum/normalization;first[k]=at;
    }
    __syncthreads();
    for(int j=threadIdx.x;j<count;j+=blockDim.x){
        double m=w[j]/normalization;
        for(int k=0;k<s.count;++k)if(ids[active[j]]==s.ids[k]){
            m=first[k]==j?rad_spechub_positive(pq[k]-s.q[k]):0;break;
        }
        residual[j]=m;
    }
    __syncthreads();
    if(threadIdx.x==0){
        double sum=0;for(int j=0;j<count;++j)sum+=residual[j];
        const bool fallback=!(sum>0&&rad_spechub_finite(sum));
        double cut=rad_spechub_uniform(p.seed,p.pos,RAD_SAMPLE_KEY_RESID)*(fallback?normalization:sum);
        int last=-1;
        for(int j=0;j<count;++j){
            const double m=fallback?w[j]:residual[j];
            if(m>0){last=ids[active[j]];cut-=m;if(cut<=0)break;}
        }
        if(last>=0)token[row*ld4]=last;
    }
}
}

int mcproto_select_launch(const RadArgs* a,RadStream stream){
    if(!a||!a->t||a->n_t!=9)return RAD_E_INVAL;
    if(a->world_size!=1)return RAD_E_UNSUPPORTED;
    auto integer=[&](const char* key,int fallback){long long value;return rad_args_geti(a,key,&value)?int(value):fallback;};
    const auto* t=a->t;
    if(t[6].rank!=2||t[6].shape[0]<1||t[6].shape[0]>INT32_MAX)return RAD_E_SHAPE;
    const int M=t[6].shape[0],steps=integer("steps",0),V=integer("n_vocab",0);
    if(M<1||steps<1||steps>8||integer("top_k",0)!=16||integer("rank",0)!=256||V<1)return RAD_E_SHAPE;
    const uint32_t types[]={RAD_I32,RAD_F32,RAD_BF16,RAD_I32,RAD_BF16,RAD_BF16,RAD_I32,RAD_U32,RAD_U32};
    for(int i=0;i<9;++i)if((i!=2&&!t[i].data)||(i!=2&&t[i].dtype!=types[i]))return RAD_E_DTYPE;
    if(t[2].dtype!=RAD_BF16&&t[2].dtype!=RAD_F32)return RAD_E_DTYPE;
    auto plane=[&](int i,int64_t rows,int width){return t[i].rank==2&&t[i].shape[0]>=rows&&
        t[i].shape[1]>=width&&t[i].stride[1]==1&&t[i].stride[0]>=t[i].shape[1]&&
        t[i].stride[0]<=INT32_MAX;};
    const int astride=integer("anchor_stride",1);
    if(!plane(0,(int64_t)M*steps,16)||!plane(1,(int64_t)M*steps,16)||
       !plane(6,M,steps)||(t[2].data&&!plane(2,(int64_t)M*steps,256))||
       !plane(7,M,RAD_DFLASH_COUPLE_DRAW_WORDS)||astride<1||
       !rad_tensor_is_contiguous(&t[3])||rad_tensor_numel(&t[3])<(int64_t)(M-1)*astride+1||
       !rad_tensor_is_contiguous(&t[4])||!rad_tensor_is_contiguous(&t[5])||
       rad_tensor_numel(&t[4])<(int64_t)V*256||rad_tensor_numel(&t[5])<(int64_t)V*256||
       uintptr_t(t[7].data)%8||uintptr_t(t[8].data)%8||t[7].stride[0]%2||
       t[8].shape[2]!=RAD_DFLASH_COUPLE_STATE_WORDS||t[8].stride[2]!=1||
       t[8].stride[0]%2||t[8].stride[1]%2||t[8].stride[0]>INT32_MAX||t[8].stride[1]>INT32_MAX)
        return RAD_E_SHAPE;
    if(t[0].stride[0]<16||t[0].stride[0]!=t[1].stride[0]||t[6].stride[0]<steps||
       (t[2].data&&t[2].stride[0]<256)||t[0].shape[0]<M*steps||t[1].shape[0]<M*steps||
       t[7].stride[0]<(int)RAD_DFLASH_COUPLE_DRAW_WORDS||t[8].rank!=3||t[8].shape[0]<steps||
       t[8].shape[1]<M||t[8].stride[1]<(int)RAD_DFLASH_COUPLE_STATE_WORDS||
       t[8].stride[0]<M*t[8].stride[1])return RAD_E_SHAPE;
    return R4D_EMIT(stream,mcproto_selector_kernel,dim3(M),dim3(256),0,
        (const int32_t*)t[0].data,(const float*)t[1].data,(const uint16_t*)t[2].data,
        (const int32_t*)t[3].data,(const uint16_t*)t[4].data,(const uint16_t*)t[5].data,
        (int32_t*)t[6].data,(const uint32_t*)t[7].data,(uint32_t*)t[8].data,
        M,steps,V,(int)t[0].stride[0],(int)t[2].stride[0],astride,
        (int)t[6].stride[0],(int)t[7].stride[0],(int)t[8].stride[0],(int)t[8].stride[1],t[2].dtype==RAD_F32);
}
int mcproto_verify_launch(const RadArgs* a,RadStream stream){
    return mcproto_verify_masked_launch(a,stream,nullptr,0);
}
int mcproto_verify_masked_launch(const RadArgs* a,RadStream stream,const int32_t* owned,int64_t owned_ld){
    RadMtpCoupleVerifyCall c{};const int rc=rad_mtp_couple_verify_args(a,&c,2);
    if(rc<0)return rc;if(c.n_cand>limit)return RAD_E_UNSUPPORTED;
    return R4D_EMIT(stream,mcproto_verify_kernel,dim3(c.M),dim3(128),0,
        c.idx,c.val,c.params,c.state,c.token,c.M,c.n_cand,c.vocab,c.ld[0],c.ld[1],c.ld[2],c.ld[3],c.ld[4],owned,owned_ld);
}
