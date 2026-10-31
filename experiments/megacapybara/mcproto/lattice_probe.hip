// Radiance layouts adapted to the shared recovered proposal-lattice arithmetic.
#include "../ptx-port/selector_pairs_body.hpp"
#include <cstdint>

static __device__ float pair_bf16(uint16_t x){return __uint_as_float(uint32_t(x)<<16);}
struct NativePairsIO {
    const int *ids,*anchors;
    const float* base;
    const void* hp;
    const uint16_t *pred,*succ;
    float* out;
    int steps,cand_ld,hp_ld,hp_f32,anchor_stride;
    __device__ int predecessor_id(int s,int p,int c)const {
        return p==0?anchors[s*anchor_stride]:ids[(s*steps+p-1)*cand_ld+c];
    }
    __device__ float feature(int s,int p,int r)const {
        const int at=(s*steps+p)*hp_ld+r;
        return hp_f32 ? ((const float*)hp)[at] : pair_bf16(((const uint16_t*)hp)[at]);
    }
    __device__ float predecessor_value(int token,int r)const{return pair_bf16(pred[(size_t)token*256+r]);}
    __device__ int candidate_id(int s,int p,int c)const{return ids[(s*steps+p)*cand_ld+c];}
    __device__ float candidate_value(int token,int r)const{return pair_bf16(succ[(size_t)token*256+r]);}
    __device__ float unary(int s,int p,int c)const{return base[(s*steps+p)*cand_ld+c];}
    __device__ void write(int s,int p,int previous,int c,float value)const {
        out[((size_t)s*steps+p)*256+previous*16+c]=value;
    }
};
__global__ __launch_bounds__(256) void native_pairs(NativePairsIO io,int vocab,int* status) {
    if(blockIdx.x==0&&blockIdx.y!=0)return;
    __shared__ int bad;
    if(!threadIdx.x) {
        const int predecessor=io.predecessor_id(blockIdx.z,blockIdx.x,blockIdx.y);
        bad=predecessor<0||predecessor>=vocab;
    }
    __syncthreads();
    if(threadIdx.x<16) {
        const int token=io.candidate_id(blockIdx.z,blockIdx.x,threadIdx.x);
        if(token<0||token>=vocab)atomicOr(&bad,1);
    }
    __syncthreads();
    if(bad){if(!threadIdx.x)atomicOr(status+blockIdx.z,1);return;}
    reconstructed_pairs_body(io);
}
extern "C" int mc_native_pairs_launch(const uint64_t* p,int sequences,int steps,int vocab,
    int cand_ld,int hp_ld,int hp_f32,int anchor_stride,void* stream) {
    if(!p||sequences<1||steps<1||steps>7||vocab<1||cand_ld<16||hp_ld<256||
       (hp_f32!=0&&hp_f32!=1)||anchor_stride<1)return -1;
    for(int i=0;i<8;++i)if(!p[i])return -1;
    const hipStream_t s=(hipStream_t)stream;
    if(auto rc=hipMemsetAsync((void*)p[7],0,(size_t)sequences*sizeof(int),s);rc!=hipSuccess)return (int)rc;
    NativePairsIO io{(const int*)p[0],(const int*)p[3],(const float*)p[1],(const void*)p[2],
        (const uint16_t*)p[4],(const uint16_t*)p[5],(float*)p[6],steps,cand_ld,hp_ld,hp_f32,anchor_stride};
    hipLaunchKernelGGL(native_pairs,dim3(steps,16,sequences),dim3(256),0,s,io,vocab,(int*)p[7]);
    return (int)hipGetLastError();
}
