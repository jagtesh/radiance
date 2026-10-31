#include "forest_proposal.h"
#include "../../experiments/megacapybara/ptx-port/selector_pairs_body.hpp"
#include <cmath>
namespace {
__device__ float bf(uint16_t x) { return __uint_as_float(uint32_t(x)<<16); }
struct IO {
    rad::ForestProposalArgs a;
    __device__ int predecessor_id(int,int p,int c)const{return p?a.ids[(p-1)*a.cand_ld+c]:a.anchor[0];}
    __device__ float feature(int,int p,int r)const{
        return a.hp_f32?((const float*)a.hp)[p*a.hp_ld+r]:bf(((const uint16_t*)a.hp)[p*a.hp_ld+r]);
    }
    __device__ float predecessor_value(int t,int r)const{return bf(a.pred[(size_t)t*256+r]);}
    __device__ int candidate_id(int,int p,int c)const{return a.ids[p*a.cand_ld+c];}
    __device__ float candidate_value(int t,int r)const{return bf(a.succ[(size_t)t*256+r]);}
    __device__ float unary(int,int p,int c)const{return a.unary[p*a.cand_ld+c];}
    __device__ void write(int,int p,int prev,int c,float v)const{a.lattice[p*256+prev*16+c]=v;}
};
__global__ void pairs(IO io) {
    if(blockIdx.x==0&&blockIdx.y)return;
    __shared__ int bad;
    if(!threadIdx.x){int id=io.predecessor_id(0,blockIdx.x,blockIdx.y);bad=id<0||id>=io.a.vocab;}
    __syncthreads();
    if(threadIdx.x<16){int id=io.candidate_id(0,blockIdx.x,threadIdx.x);if(id<0||id>=io.a.vocab)atomicOr(&bad,1);}
    __syncthreads();
    if(bad){if(!threadIdx.x)atomicOr(io.a.status,1);return;}
    reconstructed_pairs_body(io);
}
__global__ void select_tree(rad::ForestProposalArgs a) {
    if(*a.status)return;
    int result[7],previous=0;
    for(int p=0;p<6;++p){
        int first=-1,second=-1;const float* scores=a.lattice+p*256+previous*16;
        for(int j=0;j<16;++j){
            if(!isfinite(scores[j])){*a.status=2;return;}
            for(int k=0;k<j;++k)if(a.ids[p*a.cand_ld+j]==a.ids[p*a.cand_ld+k]){*a.status=3;return;}
            if(first<0||scores[j]>scores[first]||(scores[j]==scores[first]&&a.ids[p*a.cand_ld+j]<a.ids[p*a.cand_ld+first])){
                second=first;first=j;
            }else if(second<0||scores[j]>scores[second]||(scores[j]==scores[second]&&a.ids[p*a.cand_ld+j]<a.ids[p*a.cand_ld+second]))second=j;
        }
        result[p]=a.ids[p*a.cand_ld+first];
        if(p==5)result[6]=a.ids[p*a.cand_ld+second];
        previous=first;
    }
    for(int i=0;i<7;++i)a.output[i]=result[i];
    a.parents[0]=-1;for(int i=1;i<7;++i)a.parents[i]=i-1;a.parents[7]=5;
}
}
extern "C" int rad_forest_proposal_launch(const rad::ForestProposalArgs* a,void* stream) {
    if(!a||!a->ids||!a->unary||!a->hp||!a->anchor||!a->pred||!a->succ||!a->lattice||
       !a->status||!a->output||!a->parents||a->vocab<1||a->cand_ld<16||a->hp_ld!=256||
       (a->hp_f32!=0&&a->hp_f32!=1))return -1;
    const auto s=(hipStream_t)stream;
    if(hipMemsetAsync(a->status,0,4,s)!=hipSuccess)return -1;
    hipLaunchKernelGGL(pairs,dim3(7,16),dim3(256),0,s,IO{*a});
    if(hipGetLastError()!=hipSuccess)return -1;
    hipLaunchKernelGGL(select_tree,dim3(1),dim3(1),0,s,*a);
    return hipGetLastError()==hipSuccess?0:-1;
}
