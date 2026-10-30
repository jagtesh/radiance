// Shared arithmetic of the reconstructed MC v1.38 selector_walk, not upstream source.
// Derived from MegaCapybara, Copyright (c) 2026 Perkel's Software Corner.
// MIT: ../recovered-v1.38/LICENSE.MegaCapybara.txt
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
struct alignas(8) WalkSettings {
    float temperature,top_p;std::uint64_t key;std::uint32_t bypass,unobserved;
};
static_assert(sizeof(WalkSettings)==24);
static_assert(offsetof(WalkSettings,key)==8);
static_assert(offsetof(WalkSettings,bypass)==16);
static __device__ float walk_uniform(std::uint64_t key,int round) {
    std::uint64_t v=(key^(std::uint64_t(round)*std::uint64_t(-3335678366873096957LL)))+std::uint64_t(-7046029254386353131LL);
    v=(v^(v>>30))*std::uint64_t(-4658895280553007687LL);
    v=(v^(v>>27))*std::uint64_t(-7723592293110705685LL);
    return float(v>>40)*0x1p-24f;
}
static __device__ float walk_expand(std::uint16_t b){return __uint_as_float(unsigned(b)<<16);}
// IO adapts layouts and bookkeeping only. Standalone and integrated kernels
// instantiate this SAME arithmetic, including nucleus, normalization, CDF and RNG.
template<class IO>
__device__ __forceinline__ void reconstructed_walk_body(IO io) {
    const int seq=blockIdx.x,tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    const auto cfg=io.config(seq);
    if(cfg.bypass){io.bypass(seq,tid);return;}
    __shared__ float products[256],scores[16];__shared__ int prev;
    if(tid==0)prev=io.anchor(seq);
    __syncthreads();
    for(int pos=0;pos<io.steps;++pos){
        products[tid]=io.feature(seq,pos,tid)*walk_expand(io.predecessor[prev*256+tid]);
        __syncthreads();
        for(int k=wave;k<16;k+=8){
            const int token=io.id(seq,pos,k);float v=0;
            #pragma unroll
            for(int j=0;j<8;++j)v=__fmaf_rn(products[lane+32*j],walk_expand(io.candidate[token*256+lane+32*j]),v);
            #pragma unroll
            for(int mask=16;mask;mask>>=1)v+=__shfl_xor(v,mask,32);
            if(lane==0)scores[k]=v+io.unary(seq,pos,k);
        }
        __syncthreads();
        if(tid<16)io.write_mapped(seq,pos,tid,io.map(io.id(seq,pos,tid)));
        if(tid==0){
            int best=0;for(int k=1;k<16;++k)if(scores[k]>scores[best])best=k;
            if(!(cfg.temperature>0)){
                for(int k=0;k<16;++k)io.write_q(seq,pos,k,float(k==best));
            }else{
                float w[16],total=0;
                for(int k=0;k<16;++k){
                    const float delta=__fdiv_rn(scores[k]-scores[best],cfg.temperature);
                    w[k]=__builtin_amdgcn_exp2f(delta*__uint_as_float(0x3fb8aa3b));total+=w[k];
                }
                if(cfg.top_p<1){
                    bool used[16]={};const float threshold=total*cfg.top_p;total=0;
                    while(total<threshold){
                        int next=-1;
                        for(int k=0;k<16;++k)if(!used[k]&&(next<0||w[k]>w[next]))next=k;
                        if(next<0)break;
                        used[next]=true;total+=w[next];
                    }
                    for(int k=0;k<16;++k)if(!used[k])w[k]=0;
                }
                const float cut=total*walk_uniform(cfg.key,pos+1);float sum=0;best=15;bool found=false;
                for(int k=0;k<16;++k){
                    sum+=w[k];if(!found&&cut<sum){best=k;found=true;}
                    io.write_q(seq,pos,k,w[k]/total);
                }
            }
            if(io.has_mass){
                float total=0;
                for(int k=0;k<16;++k)total+=__builtin_amdgcn_exp2f((scores[k]-scores[best])*__uint_as_float(0x3fb8aa3b));
                io.write_mass(seq,pos,1.0f/total);
            }
            prev=io.map(io.id(seq,pos,best));io.finish(seq,pos,prev);
        }
        __syncthreads();
    }
}
