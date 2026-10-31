// Manual semantic reconstruction of MC 1.38 selector_pairs PTX, NOT original source.
// Derived from MegaCapybara, Copyright (c) 2026 Perkel's Software Corner.
// MIT: ../recovered-v1.38/LICENSE.MegaCapybara.txt
#include <hip/hip_runtime.h>
#include <cstdint>
#include "selector_pairs_body.hpp"

static __device__ __forceinline__ float expand(std::uint16_t b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16);
}

struct RecoveredPairsIO {
    const float *base,*features;
    const int *ids,*mapping,*anchors;
    const std::uint16_t *predecessor,*candidate;
    float* out;
    __device__ int predecessor_id(int s,int p,int c)const {
        return p==0?anchors[s]:mapping[ids[s*112+(p-1)*16+c]];
    }
    __device__ float feature(int s,int p,int r)const{return features[s*2048+(p+1)*256+r];}
    __device__ float predecessor_value(int token,int r)const{return expand(predecessor[token*256+r]);}
    __device__ int candidate_id(int s,int p,int c)const{return ids[s*112+p*16+c];}
    __device__ float candidate_value(int token,int r)const{return expand(candidate[token*256+r]);}
    __device__ float unary(int s,int p,int c)const{return base[s*112+p*16+c];}
    __device__ void write(int s,int p,int previous,int c,float value)const {
        out[s*1792+p*256+previous*16+c]=value;
    }
};
__global__ __launch_bounds__(256) void pairs(
    const float* base, const int* ids, const float* features,
    const std::uint16_t* predecessor, const std::uint16_t* candidate,
    const int* mapping, const int* anchors, float* out) {
    reconstructed_pairs_body(RecoveredPairsIO{base,features,ids,mapping,anchors,predecessor,candidate,out});
}

extern "C" int mc_pairs_launch(const std::uint64_t* p, unsigned sequences, void* stream) {
    hipLaunchKernelGGL(pairs, dim3(7,16,sequences), dim3(256), 0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const float*>(p[0]), reinterpret_cast<const int*>(p[1]),
        reinterpret_cast<const float*>(p[2]), reinterpret_cast<const std::uint16_t*>(p[3]),
        reinterpret_cast<const std::uint16_t*>(p[4]), reinterpret_cast<const int*>(p[5]),
        reinterpret_cast<const int*>(p[6]), reinterpret_cast<float*>(p[7]));
    return static_cast<int>(hipGetLastError());
}
