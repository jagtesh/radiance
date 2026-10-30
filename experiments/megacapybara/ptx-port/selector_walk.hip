// Manual semantic reconstruction of MC v1.38 selector_walk PTX, not original source.
// Derived from MegaCapybara, Copyright (c) 2026 Perkel's Software Corner.
// MIT: ../recovered-v1.38/LICENSE.MegaCapybara.txt
#include "selector_pairs.hip"
#include "selector_walk_body.hpp"

struct McWalkIO {
    const float *base,*features;const std::uint16_t *predecessor,*candidate;
    const int *ids,*mapping,*anchors;const WalkSettings* settings;
    int *path,*mapped;float *q,*mass;int steps;bool has_mass;
    __device__ WalkSettings config(int s)const{return settings[s];}
    __device__ int anchor(int s)const{return anchors[s];}
    __device__ int id(int s,int p,int k)const{return ids[s*112+p*16+k];}
    __device__ int map(int token)const{return mapping[token];}
    __device__ float feature(int s,int p,int r)const{return features[s*2048+(p+1)*256+r];}
    __device__ float unary(int s,int p,int k)const{return base[s*112+p*16+k];}
    __device__ void write_mapped(int s,int p,int k,int token)const{mapped[s*112+p*16+k]=token;}
    __device__ void write_q(int s,int p,int k,float value)const{q[s*112+p*16+k]=value;}
    __device__ void write_mass(int s,int p,float value)const{mass[s*7+p]=value;}
    __device__ void finish(int s,int p,int token)const{path[s*8+p]=token;}
    __device__ void bypass(int s,int tid)const{if(tid<112)mapped[s*112+tid]=map(ids[s*112+tid]);}
};
__global__ __launch_bounds__(256) void walk(
    const float* base,const int* ids,const float* features,
    const std::uint16_t* predecessor,const std::uint16_t* candidate,
    const int* mapping,const int* anchors,const WalkSettings* settings,
    int* path,float* q,int* mapped,float* mass) {
    reconstructed_walk_body(McWalkIO{base,features,predecessor,candidate,ids,mapping,anchors,
                                    settings,path,mapped,q,mass,7,mass!=nullptr});
}
extern "C" int mc_walk_launch(const std::uint64_t* p,unsigned sequences,void* stream) {
    hipLaunchKernelGGL(walk,dim3(sequences),dim3(256),0,reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const float*>(p[0]),reinterpret_cast<const int*>(p[1]),
        reinterpret_cast<const float*>(p[2]),reinterpret_cast<const std::uint16_t*>(p[3]),
        reinterpret_cast<const std::uint16_t*>(p[4]),reinterpret_cast<const int*>(p[5]),
        reinterpret_cast<const int*>(p[6]),reinterpret_cast<const WalkSettings*>(p[7]),
        reinterpret_cast<int*>(p[8]),reinterpret_cast<float*>(p[9]),
        reinterpret_cast<int*>(p[10]),reinterpret_cast<float*>(p[11]));
    return static_cast<int>(hipGetLastError());
}
