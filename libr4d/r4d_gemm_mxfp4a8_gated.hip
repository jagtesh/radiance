// Experimental exact MXFP4 gate/up + SwiGLU + group128 E4M3 quantization.
// M<=8, K%128, N%256. Each CTA computes the gate and up rows for the
// SAME 128 output channels. It preserves decode1's unsplit WMMA order and
// scale-carry arithmetic; only the BF16 intermediate moves from VRAM to LDS.
// No split-K or heuristic substitution is hidden in this prototype.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_mxfp4.h"
#include "r4d_q8.h"
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>

typedef int mxd_v2i __attribute__((ext_vector_type(2)));
typedef unsigned mxd_u2 __attribute__((ext_vector_type(2)));
typedef unsigned mxd_u4 __attribute__((ext_vector_type(4)));
#define R4D_MXD_DWN 8
#define R4D_MXD_MTILE 16
#define R4D_MXD_PAD 8

template <bool NT, typename T>
static __device__ __forceinline__ T mxd_ld(const T* p) {
  if constexpr (NT) return __builtin_nontemporal_load(p); else return *p;
}
static __device__ __forceinline__ float mxd_ratio(float ns,float np,const float* row,int kb) {
  return ns>0.f ? (np>0.f?np:r4d_mxfp4_carried(row,kb-2))/ns : 1.f;
}
template<int DTM>
static __device__ __forceinline__ void mxd_rescale(v8f (&acc)[DTM],const float* r,int col) {
#pragma unroll
  for(int i=0;i<DTM;++i) {
    const float ratio=r[i*16+col];
#pragma unroll
    for(int e=0;e<8;++e)acc[i][e]*=ratio;
  }
}
static __device__ __forceinline__ uint16_t f2bf(float f) {
  const uint32_t u=__float_as_uint(f); return (uint16_t)((u+0x7fffu+((u>>16)&1u))>>16);
}
static __device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float((uint32_t)v<<16); }

template<int DBK,bool NT,int RMT>
__global__ __launch_bounds__(256) void r4d_mxfp4_gated_kernel(
 const unsigned char* __restrict__ A,const float* __restrict__ As,
 const unsigned char* __restrict__ W,const unsigned char* __restrict__ Ws,
 const unsigned char* __restrict__ Wref,unsigned char* __restrict__ Q,float* __restrict__ Scale,
 int M,int K,int N,int as_rs) {
 const int row0=blockIdx.x*RMT;
 M=min(RMT,M-row0);
 A+=(size_t)row0*K; As+=(size_t)row0*as_rs;
 Q+=(size_t)row0*(N/2); Scale+=(size_t)row0*(N/256);
 constexpr int DTM=1,DKS=1,VEC=4;
 constexpr bool ABLK=true;
 constexpr int DWN=R4D_MXD_DWN,BND=DWN*16,NTHR=DWN*32;
 constexpr int ROWS=16,STR=DBK+8,KSTEPS_T=DBK/16,NTILES_T=BND/16;
 constexpr int W_IT=NTILES_T*KSTEPS_T*32/(NTHR*VEC);
 constexpr int A_IT=(ROWS*DBK+NTHR*16-1)/(NTHR*16);
 __shared__ unsigned char sA[ROWS*STR];
 __shared__ unsigned char sW[BND*STR];
 __shared__ float sR[ROWS];
 __shared__ uint16_t gu[2*RMT*128];
 for(int part=0;part<2;++part) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int col = lane & 15, kb8 = (lane >> 4) * 8;
  const int n0 = blockIdx.y * BND + part * (N / 2);
  const int ks = blockIdx.z;
  const int slabs = (K + DBK - 1) / DBK;
  const int spb = (slabs + DKS - 1) / DKS;
  const int s_lo = ks * spb, s_hi = min(slabs, s_lo + spb);
  const int k_hi = (s_hi * DBK < K ? s_hi * DBK : K);

  v8f acc[DTM];
#pragma unroll
  for (int i = 0; i < DTM; ++i) acc[i] = (v8f)(0.f);
  const float* __restrict__ asrow = As + (size_t)(tid < M ? tid : M - 1) * as_rs;
  float ns = 0.f, np = 0.f;
  if constexpr (ABLK) {
    const int kb = ((s_lo * DBK) >> 7) + 1;
    if (tid < ROWS && ((s_lo * DBK) & 127) && kb * 128 < k_hi) { ns = asrow[kb]; np = asrow[kb - 1]; }
  }
  const unsigned int* __restrict__ Wp = (const unsigned int*)W;
  const int ksteps_g = K / 16;

  // per-thread slot geometry, fixed across slabs
  int s_r[W_IT], s_kst[W_IT], s_kloc[W_IT], s_gc[W_IT], s_lanec[W_IT];
  int s_ref[W_IT][VEC];
#pragma unroll
  for (int it = 0; it < W_IT; ++it) {
    const int sl = it * NTHR * VEC + tid * VEC;
    const int lane_ = sl & 31, rest = sl >> 5;
    const int kst = rest % KSTEPS_T, ntl = rest / KSTEPS_T;
    const int r = ntl * 16 + (lane_ & 15);
    const int gn = n0 + r;
    const int gc = gn < N - VEC ? gn : N - VEC;
    s_r[it] = r; s_kst[it] = kst; s_kloc[it] = kst * 16 + (lane_ >> 4) * 8;
    s_gc[it] = gc; s_lanec[it] = (lane_ & 16) | (gc & 15);
#pragma unroll
    for (int q = 0; q < VEC; ++q) s_ref[it][q] = (int)Wref[gc + q];
  }
  typedef unsigned wv_t __attribute__((ext_vector_type(VEC)));
  wv_t rw[W_IT];
  int rd[W_IT][VEC];
  mxd_u4 ra[A_IT];

  auto load = [&](int s) {
    const int k0 = s * DBK;
#pragma unroll
    for (int j = 0; j < A_IT; ++j) {
      const int idx = j * NTHR * 16 + tid * 16;
      if (idx < ROWS * DBK) {
        const int r = idx / DBK, c = idx % DBK;
        const int rc = r < M - 1 ? r : M - 1;
        ra[j] = *(const mxd_u4*)(A + (size_t)rc * K + k0 + c);
      }
    }
    const int kstep0 = k0 / 16;
#pragma unroll
    for (int it = 0; it < W_IT; ++it) {
      const size_t slot =
          ((size_t)(s_gc[it] >> 4) * ksteps_g + kstep0 + s_kst[it]) * 32 + s_lanec[it];
      rw[it] = mxd_ld<NT>((const wv_t*)&Wp[slot]);
      const int blk = (k0 + s_kst[it] * 16) / R4D_MXFP4_GROUP;
#pragma unroll
      for (int q = 0; q < VEC; ++q) rd[it][q] = (int)Ws[(size_t)blk * N + s_gc[it] + q];
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int j = 0; j < A_IT; ++j) {
      const int idx = j * NTHR * 16 + tid * 16;
      if (idx < ROWS * DBK) {
        const int r = idx / DBK, c = idx % DBK;
        *(mxd_u4*)(&sA[r * STR + c]) = ra[j];
      }
    }
#pragma unroll
    for (int it = 0; it < W_IT; ++it) {
#pragma unroll
      for (int q = 0; q < VEC; ++q) {
        unsigned int lo, hi;
        r4d_mxfp4_unpack8(rw[it][q], r4d_mxfp4_fold_d(s_ref[it][q], rd[it][q]), &lo, &hi);
        *(mxd_u2*)(&sW[(s_r[it] + q) * STR + s_kloc[it]]) = mxd_u2{lo, hi};
      }
    }
  };

  if (s_lo < s_hi) load(s_lo);
  for (int s = s_lo; s < s_hi; ++s) {
    const int k0 = s * DBK;
    const bool bnd = ABLK && s > s_lo && (k0 & 127) == 0;
    if constexpr (ABLK) {
      if (bnd && tid < ROWS) sR[tid] = mxd_ratio(ns, np, asrow, k0 >> 7);
    }
    store();
    __syncthreads();
    if (s + 1 < s_hi) load(s + 1);           // the next slab's loads fly across this slab's WMMAs
    if constexpr (ABLK) {
      if (bnd) mxd_rescale(acc, sR, col);
      if (tid < ROWS && (k0 & 127) == 0 && k0 + 128 < k_hi) {
        ns = asrow[(k0 >> 7) + 1];
        np = asrow[k0 >> 7];
      }
    }
#pragma unroll
    for (int step = 0; step < DBK / 16; ++step) {
      const int kk = step * 16 + kb8;
      mxd_v2i af[DTM], wf;
#pragma unroll
      for (int i = 0; i < DTM; ++i) {
        const unsigned char* pa = &sA[(i * 16 + col) * STR + kk];
        af[i][0] = *(const int*)pa; af[i][1] = *(const int*)(pa + 4);
      }
      const unsigned char* pw = &sW[(wave * 16 + col) * STR + kk];
      wf[0] = *(const int*)pw; wf[1] = *(const int*)(pw + 4);
#pragma unroll
      for (int i = 0; i < DTM; ++i)
        acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(wf, af[i], acc[i]);
    }
    __syncthreads();
  }
  const int kb_end=(K-1)>>7;
  const int nb=wave*16+kb8;
  const float sc=r4d_mxfp4_carried(As+(size_t)(col<M?col:M-1)*as_rs,kb_end);
  if(col<M) {
#pragma unroll
    for(int e=0;e<8;++e) {
      const float rf=__int_as_float((int)Wref[n0+nb+e]<<23);
      // Exactly decode1's ABLK unsplit ordering: acc * scale * ref.
      gu[(part*RMT+col)*128+nb+e]=f2bf(acc[0][e]*sc*rf);
    }
  }
  __syncthreads();
 }
 const int lane=threadIdx.x&31,wave=threadIdx.x>>5;
 for(int row=wave;row<M;row+=8) {
   float v[4];
#pragma unroll
   for(int j=0;j<4;++j) {
     const int c=lane*4+j;
     const float gate=bf2f(gu[row*128+c]),up=bf2f(gu[(RMT+row)*128+c]);
     v[j]=bf2f(f2bf((gate/(1.0f+expf(-gate)))*up));
   }
   float mx=fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3])));
   mx=fmaxf(mx,r4d_xor_lane<16>(mx));mx=fmaxf(mx,r4d_xor_lane<8>(mx));
   mx=fmaxf(mx,r4d_xor_lane<4>(mx));mx=fmaxf(mx,r4d_xor_lane<2>(mx));mx=fmaxf(mx,r4d_xor_lane<1>(mx));
   const float sc=mx>0.f?mx*(1.0f/448.0f):1.0f;
   if(lane==0)Scale[(size_t)row*(N/256)+blockIdx.y]=sc;
   const unsigned pk=q8_pack4<false>(v[0],v[1],v[2],v[3],1.0f/sc);
   *(unsigned*)(Q+(size_t)row*(N/2)+blockIdx.y*128+lane*4)=pk;
 }
}

template<int DBK,bool NT,int RMT>
__global__ __launch_bounds__(256) void r4d_mxfp4_gated_dual_kernel(
 const unsigned char* __restrict__ A,const float* __restrict__ As,
 const unsigned char* __restrict__ W,const unsigned char* __restrict__ Ws,
 const unsigned char* __restrict__ Wref,unsigned char* __restrict__ Q,float* __restrict__ Scale,
 int M,int K,int N,int as_rs) {
 const int row0=blockIdx.x*RMT;
 M=min(RMT,M-row0);
 A+=(size_t)row0*K; As+=(size_t)row0*as_rs;
 Q+=(size_t)row0*(N/2); Scale+=(size_t)row0*(N/256);
 constexpr int DTM=1,DKS=1,VEC=4;
 constexpr bool ABLK=true;
 constexpr int DWN=R4D_MXD_DWN,BND=DWN*16,NTHR=DWN*32;
 constexpr int ROWS=16,STR=DBK+8,KSTEPS_T=DBK/16,NTILES_T=BND/16;
 constexpr int W_IT=NTILES_T*KSTEPS_T*32/(NTHR*VEC);
 constexpr int A_IT=(ROWS*DBK+NTHR*16-1)/(NTHR*16);
 __shared__ unsigned char sA[ROWS*STR];
 __shared__ unsigned char sW[BND*STR];
 __shared__ float sR[ROWS];
 __shared__ uint16_t gu[2*RMT*128];

 const int tid=threadIdx.x,lane=tid&31,wave=tid>>5,col=lane&15,kb8=(lane>>4)*8;
 const int tile=blockIdx.y*128;
 const float* asrow=As+(size_t)(tid<M?tid:M-1)*as_rs;
 v8f acc[2];acc[0]=(v8f)(0.f);acc[1]=(v8f)(0.f);
 float ns=0.f,np=0.f;

 typedef unsigned wv_t __attribute__((ext_vector_type(VEC)));
 wv_t codes[W_IT];int refs[W_IT][VEC],exps[W_IT][VEC];
 auto prefetch=[&](int k0,int part) {
   const int n0=tile+part*(N/2);
#pragma unroll
   for(int it=0;it<W_IT;++it) {
     const int sl=it*NTHR*VEC+tid*VEC,l=sl&31,rest=sl>>5;
     const int kst=rest%KSTEPS_T,ntl=rest/KSTEPS_T;
     const int gn=n0+ntl*16+(l&15);
     const size_t slot=((size_t)(gn>>4)*(K/16)+k0/16+kst)*32+(l&16)+(gn&15);
     codes[it]=mxd_ld<NT>((const wv_t*)((const unsigned*)W+slot));
#pragma unroll
     for(int q=0;q<VEC;++q) {
       refs[it][q]=Wref[gn+q];
       exps[it][q]=Ws[(size_t)((k0+kst*16)/32)*N+gn+q];
     }
   }
 };
 prefetch(0,0);
 for(int k0=0;k0<K;k0+=DBK) {
   // A is common to both projections. Keep this slab alive in LDS until
   // both independent accumulators have consumed it; W reuses one LDS tile.
   for(int idx=tid*16;idx<ROWS*DBK;idx+=NTHR*16) {
     const int r=idx/DBK,c=idx%DBK,rc=r<M?r:M-1;
     *(mxd_u4*)(&sA[r*STR+c])=*(const mxd_u4*)(A+(size_t)rc*K+k0+c);
   }
   const bool bnd=k0>0;
   if(bnd&&tid<ROWS)sR[tid]=mxd_ratio(ns,np,asrow,k0>>7);
   __syncthreads();
   if(bnd) {
     const float ratio=sR[col];
#pragma unroll
     for(int part=0;part<2;++part)
#pragma unroll
       for(int e=0;e<8;++e)acc[part][e]*=ratio;
   }
   if(tid<ROWS&&k0+128<K){ns=asrow[(k0>>7)+1];np=asrow[k0>>7];}
#pragma unroll
   for(int part=0;part<2;++part) {
#pragma unroll
     for(int it=0;it<W_IT;++it) {
       const int sl=it*NTHR*VEC+tid*VEC,l=sl&31,rest=sl>>5;
       const int kst=rest%KSTEPS_T,ntl=rest/KSTEPS_T,r=ntl*16+(l&15);
#pragma unroll
       for(int q=0;q<VEC;++q) {
         unsigned lo,hi;
         r4d_mxfp4_unpack8(codes[it][q],r4d_mxfp4_fold_d(refs[it][q],exps[it][q]),&lo,&hi);
         *(mxd_u2*)(&sW[(r+q)*STR+kst*16+(l>>4)*8])=mxd_u2{lo,hi};
       }
     }
     __syncthreads();
     // Prefetch the next projection/slab while this tile executes WMMAs.
     if(part==0)prefetch(k0,1);
     else if(k0+DBK<K)prefetch(k0+DBK,0);
#pragma unroll
     for(int step=0;step<DBK/16;++step) {
       const int kk=step*16+kb8;
       const unsigned char* pa=&sA[col*STR+kk];
       const unsigned char* pw=&sW[(wave*16+col)*STR+kk];
       mxd_v2i af,wf;af[0]=*(const int*)pa;af[1]=*(const int*)(pa+4);
       wf[0]=*(const int*)pw;wf[1]=*(const int*)(pw+4);
       acc[part]=__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(wf,af,acc[part]);
     }
     __syncthreads();
   }
 }
 const float sc=r4d_mxfp4_carried(As+(size_t)(col<M?col:M-1)*as_rs,(K-1)>>7);
 if(col<M) {
#pragma unroll
   for(int part=0;part<2;++part)
#pragma unroll
     for(int e=0;e<8;++e) {
       const float rf=__int_as_float((int)Wref[tile+part*(N/2)+wave*16+kb8+e]<<23);
       gu[(part*RMT+col)*128+wave*16+kb8+e]=f2bf(acc[part][e]*sc*rf);
     }
 }
 __syncthreads();
 for(int row=wave;row<M;row+=8) {
   float v[4];
#pragma unroll
   for(int j=0;j<4;++j) {
     const int c=lane*4+j;
     const float gate=bf2f(gu[row*128+c]),up=bf2f(gu[(RMT+row)*128+c]);
     v[j]=bf2f(f2bf((gate/(1.0f+expf(-gate)))*up));
   }
   float mx=fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3])));
   mx=fmaxf(mx,r4d_xor_lane<16>(mx));mx=fmaxf(mx,r4d_xor_lane<8>(mx));
   mx=fmaxf(mx,r4d_xor_lane<4>(mx));mx=fmaxf(mx,r4d_xor_lane<2>(mx));mx=fmaxf(mx,r4d_xor_lane<1>(mx));
   const float sc=mx>0.f?mx*(1.0f/448.0f):1.0f;
   if(lane==0)Scale[(size_t)row*(N/256)+blockIdx.y]=sc;
   const unsigned pk=q8_pack4<false>(v[0],v[1],v[2],v[3],1.0f/sc);
   *(unsigned*)(Q+(size_t)row*(N/2)+blockIdx.y*128+lane*4)=pk;
 }
}


extern "C" int r4d_rad_gemm_mxfp4a8_gated(const RadArgs* a,RadStream s) {
 if(!a||a->n_t!=7)return RAD_E_INVAL;
 if(a->t[0].rank!=2)return RAD_E_SHAPE;
 const int M=(int)a->t[0].shape[0],N=(int)r4d_geti_or(a,"N",0),K=(int)r4d_geti_or(a,"K",0);
 if(M<1||M>8||N<256||N%256||N>36864||K<128||K%128||K>=8192)return RAD_E_SHAPE;
 // K<8192 and N>=6144 preserve production decode's unsplit planner.
 if(N<6144)return RAD_E_UNSUPPORTED;
 const auto A=&a->t[0],AS=&a->t[1],W=&a->t[2],WS=&a->t[3],Q=&a->t[4],SC=&a->t[5],R=&a->t[6];
 if(!A->data||!AS->data||!W->data||!WS->data||!Q->data||!SC->data||!R->data)return RAD_E_INVAL;
 if(A->dtype!=RAD_F8E4M3||AS->dtype!=RAD_F32||W->dtype!=R4D_DT_MXFP4_FRAG||WS->dtype!=R4D_DT_E8M0||R->dtype!=R4D_DT_E8M0||Q->dtype!=RAD_F8E4M3||SC->dtype!=RAD_F32)return RAD_E_DTYPE;
 for(int i=0;i<7;++i)if(!r4d_contig(&a->t[i]))return RAD_E_STRIDE;
 // The runtime keeps the declared reference-plane shape [N,K/32], even
 // though the selected layout stores only N reference exponents. A direct
 // native caller may instead expose the stored [N,1] view. Neither changes
 // the N bytes addressed by the kernel; other planes retain exact extents.
 if(r4d_numel(A)!=(long long)M*K||r4d_numel(AS)!=(long long)M*K/128||r4d_numel(W)!=(long long)N*K||r4d_numel(WS)!=(long long)N*K/32||(R->rank!=2||R->shape[0]!=N||(R->shape[1]!=1&&R->shape[1]!=K/32))||r4d_numel(Q)!=(long long)M*N/2||r4d_numel(SC)!=(long long)M*N/256)return RAD_E_SHAPE;
 const int row_tile=(int)r4d_geti_or(a,"row_tile",8),nt=(int)r4d_geti_or(a,"nt",1),dual=(int)r4d_geti_or(a,"dual",0);
 if((row_tile!=2&&row_tile!=4&&row_tile!=8)||(nt!=0&&nt!=1)||(dual!=0&&dual!=1))return RAD_E_INVAL;
 // Row groups are the fastest grid dimension so adjacent CTAs consume the
 // same real weight tile. Each computes an independent subset of output rows.
 const dim3 grid((M+row_tile-1)/row_tile,N/256),block(256);
#define MXG_L(R_,NT_) hipLaunchKernelGGL((r4d_mxfp4_gated_kernel<128,NT_,R_>),grid,block,0,(hipStream_t)s, \
  (const unsigned char*)A->data,(const float*)AS->data,(const unsigned char*)W->data, \
  (const unsigned char*)WS->data,(const unsigned char*)R->data,(unsigned char*)Q->data,(float*)SC->data,M,K,N,K/128)
#define MXG_NT(R_) { if(nt) MXG_L(R_,true); else MXG_L(R_,false); }
 if(dual) {
#define MXGD_L(R_,NT_) hipLaunchKernelGGL((r4d_mxfp4_gated_dual_kernel<128,NT_,R_>),grid,block,0,(hipStream_t)s, \
  (const unsigned char*)A->data,(const float*)AS->data,(const unsigned char*)W->data, \
  (const unsigned char*)WS->data,(const unsigned char*)R->data,(unsigned char*)Q->data,(float*)SC->data,M,K,N,K/128)
#define MXGD_NT(R_) { if(nt) MXGD_L(R_,true); else MXGD_L(R_,false); }
   if(row_tile==2) MXGD_NT(2) else if(row_tile==4) MXGD_NT(4) else MXGD_NT(8)
#undef MXGD_NT
#undef MXGD_L
 } else { if(row_tile==2) MXG_NT(2) else if(row_tile==4) MXG_NT(4) else MXG_NT(8) }
#undef MXG_NT
#undef MXG_L
 return hipGetLastError()==hipSuccess?RAD_OK:RAD_E_DEVICE;
}
