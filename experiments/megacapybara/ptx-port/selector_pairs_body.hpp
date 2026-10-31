// Shared recovered MC selector-pairs arithmetic; adapters supply layout only.
// Derived from MegaCapybara, Copyright (c) 2026 Perkel's Software Corner.
// MIT: ../recovered-v1.38/LICENSE.MegaCapybara.txt
#pragma once
#include <hip/hip_runtime.h>

template<class IO>
__device__ __forceinline__ void reconstructed_pairs_body(IO io) {
    const int pos=blockIdx.x, previous=blockIdx.y, seq=blockIdx.z;
    if(pos==0&&previous!=0)return;
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    const int row=io.predecessor_id(seq,pos,previous);
    __shared__ float products[256];
    products[tid]=io.feature(seq,pos,tid)*io.predecessor_value(row,tid);
    __syncthreads();
    for(int k=wave;k<16;k+=8) {
        const int token=io.candidate_id(seq,pos,k);
        float value=0;
#pragma unroll
        for(int j=0;j<8;++j)
            value=__fmaf_rn(products[lane+32*j],io.candidate_value(token,lane+32*j),value);
#pragma unroll
        for(int mask=16;mask;mask>>=1)value+=__shfl_xor(value,mask,32);
        if(lane==0)io.write(seq,pos,previous,k,value+io.unary(seq,pos,k));
    }
}
