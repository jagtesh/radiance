// Native gfx1201 kernels for MegaCapybara's unchanged packed matrix ABI.
// FP16 holds every finite FP4/FP6/FP8 code exactly. Apply E8M0 scales in
// FP32 after each 32-K matrix product: no checkpoint conversion/requantization.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>

using h8 = _Float16 __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));
using i2 = int __attribute__((ext_vector_type(2)));

__device__ float e8(unsigned c) {
    return __uint_as_float(c == 0 ? 0x00400000u : c == 255 ? 0x7fc00000u : c << 23);
}
template<int F> __device__ float decode(unsigned c) {
    constexpr int mb = F == 1 ? 1 : F == 2 ? 3 : F == 3 ? 2 : 3;
    constexpr int bias = F == 1 || F == 2 ? 1 : F == 3 ? 3 : 7;
    constexpr int sign = F == 1 ? 8 : F == 4 ? 128 : 32;
    const int mant = c & ((1 << mb)-1), ex = (c & (sign-1)) >> mb;
    float v = ex ? __uint_as_float((ex-bias+127) << 23) * (1.f + mant * (1.f/(1<<mb)))
                 : mant * __uint_as_float((1-bias-mb+127) << 23);
    if constexpr(F == 4) if ((c & 127) == 127) v = __uint_as_float(0x7fc00000u);
    return (c & sign) ? -v : v;
}
template<int F> __device__ unsigned weight_code(const uint8_t* w, int n, int k, int K) {
    const int lane = (n & 7)*4 + (k & 15)/4, half = (n & 15)/8;
    size_t off; unsigned code;
    if constexpr(F == 1) {
        int nib = half*4 + (k & 3);
        off = (size_t(n/16)*(K/64)+k/64)*512 + lane*16 + ((k & 63)/16)*4 + nib/2;
        code = (w[off] >> ((nib & 1)*4)) & 15;
    } else if constexpr(F == 2 || F == 3) {
        int bit = ((k & 127)/32*16 + (2*((k & 31)/16)+half)*4 + (k & 3))*6;
        off = (size_t(n/16)*(K/128)+k/128)*1536 + lane*48 + bit/8;
        code = w[off];
        if ((bit & 7)>2) code |= unsigned(w[off+1]) << 8;
        code = (code >> (bit & 7)) & 63;
    } else {
        off = (size_t(n/16)*(K/64)+k/64)*1024 + lane*32 + (k & 63)/32*16
            + (2*((k & 31)/16)+half)*4 + (k & 3);
        code = w[off];
    }
    return code;
}
template<int F> __device__ float weight(const uint8_t* w,int n,int k,int K) {
    return decode<F>(weight_code<F>(w,n,k,K));
}
template<int F> __device__ unsigned weight_fp8(const uint8_t* w,int n,int k,int K) {
    unsigned code=weight_code<F>(w,n,k,K);
    if constexpr(F==4) return code;
    // Exact bit mapping, including signed zero. Native byte permutations handle
    // the short subnormal tables; normal FP6 codes need just exponent rebiasing.
    // Every nonzero FP4/FP6 value is a NORMAL E4M3, so no underflow is introduced.
    if constexpr(F==1)
        return (__builtin_amdgcn_perm(0x4c484440u,0x3c383000u,code&7)&255) | ((code&8)<<4);
    if constexpr(F==2) {
        unsigned mag=code&31;
        unsigned sub=__builtin_amdgcn_perm(0x36343230u,0x2c282000u,mag&7)&255;
        return (mag<8?sub:mag+48) | ((code&32)<<2);
    }
    if constexpr(F==3) {
        unsigned mag=code&31;
        unsigned sub=__builtin_amdgcn_perm(0u,0x24201800u,mag&3)&255;
        return (mag<4?sub:mag*2+32) | ((code&32)<<2);
    }
    return code;
}
__device__ float wscale(const uint8_t* s, int n, int k, int K) {
    size_t off = (size_t(n/16)*(K/256)+k/256)*128
        + ((n & 7)*4 + (k & 255)/128*2 + (n & 15)/8)*4 + (k/32 & 3);
    return e8(s[off]);
}

// One wave per 16-N tile, eight waves per CTA. Explicit split-K uses exactly
// the caller's original segment and atomic destination; no private allocation.
template<int F, bool FP8=false> __global__ void matrix(const uint8_t* w, const uint8_t* ws,
    const uint8_t* x, const uint8_t* xs, float* y,
    int M, int N, int K, int split, int atomic, int extra) {
    const int lane = threadIdx.x & 31, n = blockIdx.x*128 + (threadIdx.x/32)*16 + (lane & 15);
    const int arow = lane & 15, half = lane/16;
    const int begin = blockIdx.y*split, end = min(begin+split,K);
    if (n >= N) return; // N is a multiple of 16, so this is wave-uniform.
    f8 total = {};
    for (int k = begin; k < end; k += 32) {
        f8 part = {};
        #pragma unroll
        for (int step = 0; step < 32; step += 16) {
            h8 a, b; i2 ai={},bi={};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                // RDNA4 f16 fragments: groups of four K alternate lane halves.
                int kk = k + step + (j/4)*8 + half*4 + (j & 3);
                if constexpr(FP8) {
                    unsigned ac=arow<M ? x[size_t(arow)*K+kk] : 0;
                    unsigned bc=weight_fp8<F>(w,n,kk,K);
                    ai[j/4] |= ac << (8*(j&3));bi[j/4] |= bc << (8*(j&3));
                } else {
                    a[j] = arow < M ? (_Float16)decode<4>(x[size_t(arow)*K+kk]) : (_Float16)0;
                    b[j] = (_Float16)weight<F>(w,n,kk,K);
                }
            }
            if constexpr(FP8)part=__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(ai,bi,part);
            else part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,part);
        }
        float sw = wscale(ws,n,k,K);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m = half*8+j;
            if (m < M) total[j] += (part[j]*sw)*e8(xs[size_t(m)*(K/32)+k/32]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int m = half*8+j;
        if (m < M) {
            if (atomic) atomicAdd(y+size_t(m)*N+n,total[j]);
            else y[size_t(m)*N+n] = total[j];
        }
    }
}

// Strict FP6 oracle: preserve the scalar reference's FMA and 256-K sum order.
// For one/two rows use native FP8 DOT4 rather than padding a 16-row matrix.
// Four adjacent lanes cooperate on each N, matching the original weight-lane
// packing. No LDS, no scratch, no new weight representation.
template<int F> __global__ void dot4(const uint8_t* w,const uint8_t* ws,
    const uint8_t* x,const uint8_t* xs,float* y,
    int M,int N,int K,int split,int atomic,int extra) {
    int lane=threadIdx.x&31;
    int n0=blockIdx.x*128+(threadIdx.x/32)*16+lane/4;
    int begin=blockIdx.y*split,end=min(begin+split,K);
    float acc[2][2]={};
    for(int k=begin;k<end;k+=32) {
        unsigned wp[2][2]={};
        #pragma unroll
        for(int h=0;h<2;++h) {
            int n=n0+h*8;
            if(n<N) {
                #pragma unroll
                for(int step=0;step<2;++step)
                    #pragma unroll
                    for(int j=0;j<4;++j)
                        wp[h][step] |= weight_fp8<F>(w,n,k+step*16+(lane&3)*4+j,K) << (8*j);
            }
        }
        #pragma unroll
        for(int m=0;m<2;++m) if(m<M) {
            unsigned a0=*reinterpret_cast<const unsigned*>(x+size_t(m)*K+k+(lane&3)*4);
            unsigned a1=*reinterpret_cast<const unsigned*>(x+size_t(m)*K+k+16+(lane&3)*4);
            float sx=e8(xs[size_t(m)*(K/32)+k/32]);
            #pragma unroll
            for(int h=0;h<2;++h) if(n0+h*8<N) {
                float v=__builtin_amdgcn_dot4_f32_fp8_fp8(wp[h][0],a0,0.f);
                v=__builtin_amdgcn_dot4_f32_fp8_fp8(wp[h][1],a1,v);
                acc[m][h] += (v*wscale(ws,n0+h*8,k,K))*sx;
            }
        }
    }
    #pragma unroll
    for(int m=0;m<2;++m) if(m<M) {
        #pragma unroll
        for(int h=0;h<2;++h) {
            float v=acc[m][h];v+=__shfl_xor(v,1,32);v+=__shfl_xor(v,2,32);
            if(!(lane&3)&&n0+h*8<N) {
                float* dest=y+size_t(m)*N+n0+h*8;
                if(atomic)atomicAdd(dest,v);else *dest=v;
            }
        }
    }
}

// Preserve the scalar reference's FMA and 256-K sum order for strict FP6 tests.
template<int F> __global__ void scalar(const uint8_t* w, const uint8_t* ws,
    const uint8_t* x, const uint8_t* xs, float* y,
    int M, int N, int K, int split, int atomic, int extra) {
    int n = blockIdx.x*128 + (threadIdx.x & 127);
    if (n >= N) return;
    int begin=blockIdx.y*split, end=min(begin+split,K);
    for (int m=threadIdx.x/128; m<M; m+=2) {
        float total=0,part=0;
        for (int k=begin;k<end;++k) {
            float a=weight<F>(w,n,k,K)*wscale(ws,n,k,K);
            float b=decode<4>(x[size_t(m)*K+k])*e8(xs[size_t(m)*(K/32)+k/32]);
            part=fmaf(a,b,part);
            if ((k & 255)==255) {total+=part;part=0;}
        }
        total+=part;
        if (atomic) atomicAdd(y+size_t(m)*N+n,total); else y[size_t(m)*N+n]=total;
    }
}

extern "C" int mc_native_gemv(int fmt, int policy, void** params, void* stream) {
    if (!params || fmt<1 || fmt>4 || policy<0 || policy>3 || (policy==1 && fmt!=2 && fmt!=3)) return hipErrorInvalidValue;
    const uint8_t *p[4]; float* out; int v[6];
    for(int i=0;i<11;++i) if(!params[i]) return hipErrorInvalidValue;
    for(int i=0;i<4;++i) std::memcpy(&p[i],params[i],8);
    std::memcpy(&out,params[4],8);
    for(int i=0;i<6;++i) std::memcpy(&v[i],params[i+5],4);
    if(v[0]<1 || v[0]>16 || v[1]<16 || v[1]%16 || v[2]<256 || v[2]%256 ||
       v[3]<256 || v[3]%256 || v[3]>v[2] || v[2]%v[3] || (v[4]!=0 && v[4]!=1) || v[5])
        return hipErrorInvalidValue;
    for(int i=0;i<4;++i) if(!p[i]) return hipErrorInvalidValue;
    if(!out) return hipErrorInvalidValue;
    dim3 grid((v[1]+127)/128, v[2]/v[3]);
    #define ARGS p[0],p[1],p[2],p[3],out,v[0],v[1],v[2],v[3],v[4],v[5]
    #define RUN(F) do { if(policy==1) hipLaunchKernelGGL(scalar<F>,grid,dim3(256),0,(hipStream_t)stream,ARGS); else if(policy==3 && v[0]<=2) hipLaunchKernelGGL(dot4<F>,grid,dim3(256),0,(hipStream_t)stream,ARGS); else if(policy>=2) hipLaunchKernelGGL((matrix<F,true>),grid,dim3(256),0,(hipStream_t)stream,ARGS); else hipLaunchKernelGGL(matrix<F>,grid,dim3(256),0,(hipStream_t)stream,ARGS); } while(0)
    switch(fmt) {case 1:RUN(1);break;case 2:RUN(2);break;case 3:RUN(3);break;case 4:RUN(4);break;}
    return hipGetLastError();
}
