// Manual semantic reconstruction of MC 1.38 selector_pairs PTX, NOT original source.
// Derived from MegaCapybara, Copyright (c) 2026 Perkel's Software Corner.
// MIT: ../recovered-v1.38/LICENSE.MegaCapybara.txt
#include <hip/hip_runtime.h>
#include <cstdint>

static __device__ __forceinline__ float expand(std::uint16_t b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16);
}

__global__ __launch_bounds__(256) void pairs(
    const float* base, const int* ids, const float* features,
    const std::uint16_t* predecessor, const std::uint16_t* candidate,
    const int* mapping, const int* anchors, float* out) {
    const int x = blockIdx.x, y = blockIdx.y, seq = blockIdx.z;
    if (x == 0 && y != 0) return;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int row = x == 0 ? anchors[seq] : mapping[ids[seq*112+(x-1)*16+y]];
    __shared__ float products[256];
    products[tid] = features[seq*2048+(x+1)*256+tid]*expand(predecessor[row*256+tid]);
    __syncthreads();
    // Exactly two candidates per warp, matching PTX's eight FMAs then XOR tree.
    for (int k = wave; k < 16; k += 8) {
        const int token = ids[seq*112+x*16+k];
        float v = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            v = __fmaf_rn(products[lane+32*j], expand(candidate[token*256+lane+32*j]), v);
        #pragma unroll
        for (int mask = 16; mask; mask >>= 1) v += __shfl_xor(v, mask, 32);
        if (lane == 0) out[seq*1792+x*256+y*16+k] = v+base[seq*112+x*16+k];
    }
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
