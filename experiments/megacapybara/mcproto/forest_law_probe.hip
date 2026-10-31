#include "rrs_probe.hip"
#include "../ptx-port/forest_proposal.h"

// Two alternatives from the actual conditional proposal logits. Q uses the
// same logits and factor as ranking. Both proposal and RRS stay on device.
__global__ void mc_law_proposal(const float* logits, const uint64_t* seeds,
    double* q, int* children, int rows, int width) {
  const int row=blockIdx.x;
  if(row>=rows || threadIdx.x)return;
  float rank[16];double weight[16],sum=0;float largest=logits[row*16];
  for(int c=1;c<16;++c)largest=fmaxf(largest,logits[row*16+c]);
  for(int c=0;c<16;++c) {
    rank[c]=mc_forest_rank(logits[row*16+c],1.f,seeds[row],0,c);
    weight[c]=::exp(double(logits[row*16+c])-double(largest));sum+=weight[c];
  }
  for(int c=0;c<16;++c)q[row*16+c]=weight[c]/sum;
  for(int i=0;i<width;++i) {
    int best=0;for(int c=1;c<16;++c)if(rank[c]>rank[best])best=c;
    children[row*16+i]=best;rank[best]=-INFINITY;
  }
}
extern "C" int mc_law_propose(const uint64_t* p,int rows,int width,void* stream) {
  if(rows<1||width<1||width>16)return -1;
  hipLaunchKernelGGL(mc_law_proposal,dim3(rows),dim3(32),0,(hipStream_t)stream,
      (const float*)p[0],(const uint64_t*)p[1],(double*)p[2],(int*)p[3],rows,width);
  return (int)hipGetLastError();
}
