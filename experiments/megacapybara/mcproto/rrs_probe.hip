// Isolated AMD reconstruction of original MC 1.38 Sampler::rrs.
// MIT upstream license: ../recovered-v1.38/LICENSE.MegaCapybara.txt.
// Inputs are ordered target logits, FP64 Q, ordered children, optional forced
// token, and explicit tempered random words. Forest execution/state is separate.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

namespace {
__device__ double next_uniform(const uint64_t* words,int& used) {
    const uint64_t word=words[used++];
    const double value=word>>63?double((word>>1)|(word&1))*2.0:double(word);
    const double u=value*0x1p-64;
    return u>=1?0x1.fffffffffffffp-1:u;
}
__device__ double positive(double x){return x>0?x:0;}
__device__ double lookup(const int* ids,const double* p,int n,int token) {
    for(int i=0;i<n;++i)if(ids[i]==token)return p[i];
    return 0;
}
__global__ __launch_bounds__(128) void rrs_kernel(const float* logits0,const int* ids0,
    const double* q0,const int* qi0,const int* children0,const int* meta0,
    const uint64_t* words0,int* out0,double* remaining0,int rows) {
    const int row=blockIdx.x;if(row>=rows)return;
    const auto* meta=meta0+row*4;
    const int n=meta[0],nq=meta[1],nc=meta[2],forced=meta[3];
    const auto* logits=logits0+row*128;const auto* ids=ids0+row*128;
    const auto* qi=qi0+row*16;const auto* children=children0+row*16;
    const auto* words=words0+row*18;auto* out=out0+row*3;
    auto* remaining=remaining0+row*128;
    __shared__ double p[128],q[16];
    if(n<1||n>128||nq<0||nq>16||nc<0||nc>16)return;
    if(threadIdx.x<n)p[threadIdx.x]=::exp(double(logits[threadIdx.x])-double(logits[0]));
    if(threadIdx.x<nq)q[threadIdx.x]=q0[row*16+threadIdx.x];
    __syncthreads();
    if(threadIdx.x==0) {
        int used=0,index=-1,bonus=-991;bool done=false;
        double sum=0;for(int j=0;j<n;++j)sum+=p[j];
        double sum2=0;for(int j=0;j<n;++j){p[j]/=sum;sum2+=p[j];}
        for(int j=0;j<n;++j)p[j]/=sum2;
        if(forced>=0) {
            const double mass=lookup(ids,p,n,forced);
            if(mass>0) {
                if(mass>next_uniform(words,used)){index=-2;done=true;}
                else {
                    for(int j=0;j<n;++j)if(ids[j]==forced)p[j]=0;
                    for(int j=0;j<n;++j)p[j]/=(1-mass);
                }
            }
        }
        for(int child=0;child<nc&&!done;++child) {
            const int token=children[child];
            const double px=lookup(ids,p,n,token),qx=lookup(qi,q,nq,token);
            if(qx>0 && px>next_uniform(words,used)*qx){index=child;done=true;break;}
            double residual[128];sum=0;
            for(int j=0;j<n;++j){residual[j]=positive(p[j]-lookup(qi,q,nq,ids[j]));sum+=residual[j];}
            if(!(sum>0))break;
            for(int j=0;j<n;++j)p[j]=residual[j]/sum;
            double qsum=0;
            for(int j=0;j<nq;++j){if(qi[j]==token)q[j]=0;qsum+=q[j];}
            if(!(qsum>0))break;
            for(int j=0;j<nq;++j)q[j]/=qsum;
        }
        if(!done) {
            double cut=next_uniform(words,used);bonus=ids[0];
            for(int j=0;j<n;++j)if(p[j]>0) {
                bonus=ids[j];cut-=p[j];if(cut<=0)break;
            }
        }
        out[0]=index;out[1]=bonus;out[2]=used;
        for(int j=0;j<n;++j)remaining[j]=p[j];
    }
}
}
extern "C" int mcrrs_launch(const uint64_t* pointers,int rows,void* stream) {
    if(!pointers||rows<1)return -1;
    hipLaunchKernelGGL(rrs_kernel,dim3(rows),dim3(128),0,static_cast<hipStream_t>(stream),
        reinterpret_cast<const float*>(pointers[0]),reinterpret_cast<const int*>(pointers[1]),
        reinterpret_cast<const double*>(pointers[2]),reinterpret_cast<const int*>(pointers[3]),
        reinterpret_cast<const int*>(pointers[4]),reinterpret_cast<const int*>(pointers[5]),
        reinterpret_cast<const uint64_t*>(pointers[6]),reinterpret_cast<int*>(pointers[7]),
        reinterpret_cast<double*>(pointers[8]),rows);
    return int(hipGetLastError());
}
