// Selector reconstructed from MegaCapybara v1.38 Qwen38 selector_walk PTX.
// Derived from MegaCapybara, Copyright (c) 2026 Perkel's Software Corner.
// MIT: ../recovered-v1.38/LICENSE.MegaCapybara.txt
// Verifier: linear acceptance/residual formula observed at host 0x143470.
// Not original verifier bytes, not the separate forest RRS algorithm.
#include <hip/hip_runtime.h>
#include "mcproto.h"
#include "r4d_emit.h"
#include <cmath>

const void** r4d_dispatch_log=nullptr;
int r4d_dispatch_cap=0,r4d_dispatch_n=0;

namespace {
__device__ float bf(uint16_t b){return __uint_as_float(unsigned(b)<<16);}
__device__ float mc_uniform(uint64_t key,int round){
    uint64_t v=(key^(uint64_t(round)*uint64_t(-3335678366873096957LL)))+uint64_t(-7046029254386353131LL);
    v=(v^(v>>30))*uint64_t(-4658895280553007687LL);
    v=(v^(v>>27))*uint64_t(-7723592293110705685LL);
    return float(v>>40)*0x1p-24f;
}
__global__ __launch_bounds__(256) void mcproto_selector_kernel(
    const int32_t* ids,const float* unary,const uint16_t* hp,const int32_t* anchors,
    const uint16_t* pred,const uint16_t* succ,int32_t* out,const uint32_t* draws,uint32_t* states,
    int M,int steps,int V,int cand_ld,int hp_ld,int astride,int out_ld,int draw_ld,int st_round,int st_row){
    const int seq=blockIdx.x,tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    if(seq>=M)return;
    __shared__ float products[256],score[16];
    __shared__ int previous;
    if(tid==0)previous=anchors[seq*astride];
    __syncthreads();
    for(int pos=0;pos<steps;++pos){
        const int row=seq*steps+pos;
        const int predecessor=previous;
        products[tid]=predecessor>=0&&predecessor<V?
            bf(pred[predecessor*256+tid])*(hp?bf(hp[row*hp_ld+tid]):1.0f):0.0f;
        __syncthreads();
        for(int k=wave;k<16;k+=8){
            const int token=ids[row*cand_ld+k];float acc=0;
            if(token>=0&&token<V){
                #pragma unroll
                for(int j=0;j<8;++j)acc=__fmaf_rn(products[lane+j*32],bf(succ[token*256+lane+j*32]),acc);
            }
            #pragma unroll
            for(int mask=16;mask;mask>>=1)acc+=__shfl_xor(acc,mask,32);
            if(lane==0)score[k]=acc+unary[row*cand_ld+k];
        }
        __syncthreads();
        if(tid==0){
            const auto& draw=*reinterpret_cast<const RadDflashCoupleDraw*>(draws+seq*draw_ld);
            RadDflashCoupleState state{};state.draw=draw.draw;state.round=pos+1;
            for(int k=0;k<16;++k)state.ids[k]=-1;
            int best=0;for(int k=1;k<16;++k)if(score[k]>score[best])best=k;
            int picked=best;
            if(draw.draw.mode==1){
                state.status=-1;
                bool valid=draw.temperature>0&&::isfinite(draw.temperature)&&
                    (float)draw.temperature>0&&::isfinite((float)draw.temperature)&&::isfinite(score[best]);
                float w[16],total=0;
                for(int k=0;k<16;++k){
                    valid=valid&&ids[row*cand_ld+k]>=0&&ids[row*cand_ld+k]<V&&
                        score[k]==score[k]&&score[k]!=INFINITY;
                    for(int j=0;j<k;++j)valid=valid&&ids[row*cand_ld+j]!=ids[row*cand_ld+k];
                    const float delta=__fdiv_rn(score[k]-score[best],(float)draw.temperature);
                    w[k]=__builtin_amdgcn_exp2f(delta*__uint_as_float(0x3fb8aa3b));total+=w[k];
                }
                if(valid&&total>0&&::isfinite(total)){
                    // Key binding is Radiance-specific; kernel mixer/CDF are recovered MC.
                    const uint64_t key=draw.draw.seed^(draw.draw.base*0x9e3779b97f4a7c15ULL);
                    const float cut=total*mc_uniform(key,pos+1);float sum=0;bool found=false;
                    picked=15;
                    for(int k=0;k<16;++k){
                        sum+=w[k];if(!found&&cut<sum){picked=k;found=true;}
                        const float q=__fdiv_rn(w[k],total);
                        if(q>0){state.ids[state.count]=ids[row*cand_ld+k];state.q[state.count++]=q;}
                    }
                    state.status=RAD_DFLASH_MC_STATUS;
                }
            }
            state.x=ids[row*cand_ld+picked];previous=state.x;
            *reinterpret_cast<RadDflashCoupleState*>(states+pos*st_round+seq*st_row)=state;
            out[seq*out_ld+pos]=state.x;
        }
        __syncthreads();
    }
}

constexpr int limit=1024;
__global__ __launch_bounds__(128) void mcproto_verify_kernel(
    const int32_t* ids0,const float* val0,const uint32_t* params0,const uint32_t* state0,int32_t* token,
    int64_t M,int64_t n,int64_t vocab,int64_t ld0,int64_t ld1,int64_t ld2,int64_t ld3,int64_t ld4){
    const int64_t row=blockIdx.x;if(row>=M)return;
    const auto& s=*reinterpret_cast<const RadDflashCoupleState*>(state0+row*ld3);
    const auto& p=*reinterpret_cast<const RadSampleParams*>(params0+row*ld2);
    const int32_t* ids=ids0+row*ld0;const float* val=val0+row*ld1;
    __shared__ double w[limit],residual[limit],pq[16],normalization;
    __shared__ float top;
    __shared__ int eligible,accepted,first[16];
    if(threadIdx.x==0){
        eligible=(s.status==1||s.status==RAD_DFLASH_MC_STATUS)&&!(p.flags&RAD_SP_GREEDY)&&
            s.draw.seed==p.seed&&s.pos==p.pos&&rad_mtp_couple_state_valid(s,vocab);
        top=-INFINITY;accepted=0;
        if(eligible)for(int j=0;j<n;++j){
            if(ids[j]<0)continue;
            if(ids[j]>=vocab||val[j]!=val[j]||val[j]==INFINITY){eligible=0;break;}
            if(val[j]>top)top=val[j];
        }
        if(top==-INFINITY)eligible=0;
    }
    __syncthreads();if(!eligible)return;
    for(int j=threadIdx.x;j<n;j+=blockDim.x)
        w[j]=ids[j]>=0&&val[j]!=-INFINITY?::exp((double)val[j]-top):0;
    __syncthreads();
    if(threadIdx.x==0){
        normalization=0;for(int k=0;k<s.count;++k){pq[k]=0;first[k]=-1;}
        for(int j=0;j<n;++j){
            normalization+=w[j];if(!w[j])continue;
            for(int k=0;k<s.count;++k)if(ids[j]==s.ids[k]){
                pq[k]+=w[j];if(first[k]<0)first[k]=j;break;
            }
        }
        int ix=-1;for(int k=0;k<s.count;++k){pq[k]/=normalization;if(s.ids[k]==s.x)ix=k;}
        if(!(normalization>0)||!rad_spechub_finite(normalization)||ix<0)eligible=0;
        else if(pq[ix]>rad_spechub_uniform(p.seed,p.pos,RAD_SAMPLE_KEY_ACCEPT)*s.q[ix]){
            token[row*ld4]=s.x;accepted=1;
        }
    }
    __syncthreads();if(!eligible||accepted)return; // MC: residual work only after rejection
    for(int j=threadIdx.x;j<n;j+=blockDim.x){
        double m=w[j]/normalization;
        for(int k=0;k<s.count;++k)if(ids[j]==s.ids[k]){
            m=first[k]==j?rad_spechub_positive(pq[k]-s.q[k]):0;break;
        }
        residual[j]=m;
    }
    __syncthreads();
    if(threadIdx.x==0){
        double sum=0;for(int j=0;j<n;++j)sum+=residual[j];
        const bool fallback=!(sum>0&&rad_spechub_finite(sum));
        double cut=rad_spechub_uniform(p.seed,p.pos,RAD_SAMPLE_KEY_RESID)*(fallback?normalization:sum);
        int last=-1;
        for(int j=0;j<n;++j){
            const double m=fallback?w[j]:residual[j];
            if(m>0){last=ids[j];cut-=m;if(cut<=0)break;}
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
    for(int i=0;i<9;++i)if((i!=2&&!t[i].data)||t[i].dtype!=types[i])return RAD_E_DTYPE;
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
        (int)t[6].stride[0],(int)t[7].stride[0],(int)t[8].stride[0],(int)t[8].stride[1]);
}
int mcproto_verify_launch(const RadArgs* a,RadStream stream){
    RadMtpCoupleVerifyCall c{};const int rc=rad_mtp_couple_verify_args(a,&c,2);
    if(rc<0)return rc;if(c.n_cand>limit)return RAD_E_UNSUPPORTED;
    return R4D_EMIT(stream,mcproto_verify_kernel,dim3(c.M),dim3(128),0,
        c.idx,c.val,c.params,c.state,c.token,c.M,c.n_cand,c.vocab,c.ld[0],c.ld[1],c.ld[2],c.ld[3],c.ld[4]);
}
