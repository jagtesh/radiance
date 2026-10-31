// Completed finite-horizon law for the actual recovered tree builder plus RRS.
// No model or serving scheduler: this is a joint proposal/verifier gate.
#include "rrs_probe.hip"
#include "../ptx-port/forest_support.hip"
#include "../../../core/sched/forest.h"

struct ForestLawArgs {
  const float* lattice;
  const int* candidates;
  const uint64_t* seeds;
  int *table, *tokens, *triplets;
  float* logits;
  int* ids;
  double* q;
  int *qi, *children, *meta;
  const uint64_t* words;
  int* out;
  double* remaining;
  const float* target_logits;
  const int* target_ids;
  int* result;
};
static ForestLawArgs forest_law_args(const uint64_t* p) {
  return {(const float*)p[0],(const int*)p[1],(const uint64_t*)p[2],
          (int*)p[3],(int*)p[4],(int*)p[5],(float*)p[6],(int*)p[7],
          (double*)p[8],(int*)p[9],(int*)p[10],(int*)p[11],
          (const uint64_t*)p[12],(int*)p[13],(double*)p[14],
          (const float*)p[15],(const int*)p[16],(int*)p[17]};
}
__global__ void forest_law_build(ForestLawArgs a,int nodes) {
  if(threadIdx.x)return;
  const int row=blockIdx.x;
  int* table=a.table+row*700;
  for(int j=0;j<700;++j)table[j]=0;
  table[661]=1;table[662]=__float_as_int(1.f);
  table[663]=(uint32_t)a.seeds[row];table[664]=(uint32_t)(a.seeds[row]>>32);
  table[665]=__float_as_int(1.f);
  a.tokens[row*16]=0;
  mc_tree_build_body(a.lattice,a.candidates,nodes-1,a.tokens+row*16,table,a.triplets+row*48);
  // Exercise the scheduler metadata contract on the actual admitted topology.
  // Physical slots deliberately differ from logical RoPE depth positions.
  int count=1;
  while(count<nodes&&a.triplets[row*48+16+count]>=0)++count;
  int slots[16];for(int j=0;j<count;++j)slots[j]=17+3*j;
  rad::ForestLayout layout;
  bool valid=rad::forest_layout(a.triplets+row*48+16,slots,count,nodes,2048,
                                (uint64_t)row+1,7,&layout);
  if(valid)for(int j=0;j<count;++j)
    valid=valid&&layout.depth[j]==table[61+j]&&layout.parent[j]==table[181+j]&&
          layout.ancestry[j]==(unsigned)table[301+j]&&layout.kv_slot[j]==slots[j];
  rad::ForestSelection selection;
  if(valid)valid=rad::forest_select(layout,count-1,nodes,(uint64_t)row+1,7,&selection)&&
      selection.mask==layout.ancestry[count-1]&&selection.count==layout.depth[count-1]+1;
  if(valid)valid=!rad::forest_select(layout,count-1,nodes,(uint64_t)row+2,7,&selection)&&
                 !rad::forest_select(layout,count-1,nodes,(uint64_t)row+1,8,&selection);
  table[698]=count;
  table[699]=valid ? 1 : -1;
}
__global__ void forest_law_prepare(ForestLawArgs a,int stage) {
  if(threadIdx.x)return;
  const int row=blockIdx.x;
  const int first=a.result[row*4];
  const int node=stage ? a.result[row*4+2] : 0;
  const int distribution=stage ? first+1 : 0;
  const float* scores=a.lattice+(stage ? 256+first*16 : 0);
  double weight[16],sum=0;
  float largest=scores[0];for(int j=1;j<16;++j)largest=fmaxf(largest,scores[j]);
  for(int j=0;j<16;++j){weight[j]=::exp(double(scores[j])-largest);sum+=weight[j];}
  for(int j=0;j<128;++j) {
    a.logits[row*128+j]=a.target_logits[distribution*128+j];
    a.ids[row*128+j]=a.target_ids[distribution*128+j];
  }
  int count=0;
  for(int j=0;j<16;++j) {
    a.q[row*16+j]=weight[j]/sum;a.qi[row*16+j]=j;
    a.children[row*16+j]=-991;
  }
  if(node>=0) for(int j=1;j<16;++j)
    if(a.triplets[row*48+16+j]==node)
      a.children[row*16+count++]=a.triplets[row*48+j];
  a.meta[row*4]=16;a.meta[row*4+1]=16;a.meta[row*4+2]=count;a.meta[row*4+3]=-1;
  if(!stage)a.result[row*4+3]=count;
}
__global__ void forest_law_finish(ForestLawArgs a,int stage) {
  if(threadIdx.x)return;
  const int row=blockIdx.x,index=a.out[row*3];
  const int token=index>=0 ? a.children[row*16+index] : a.out[row*3+1];
  if(stage){a.result[row*4+1]=token;return;}
  a.result[row*4]=token;a.result[row*4+2]=-1;
  if(index>=0) {
    int child=0;
    for(int j=1;j<16;++j)if(a.triplets[row*48+16+j]==0)
      if(child++==index){a.result[row*4+2]=j;break;}
  }
}
extern "C" int mc_forest_law_build(const uint64_t* p,int rows,int nodes,void* stream) {
  if(!p||rows<1||(nodes!=8&&nodes!=16))return -1;
  hipLaunchKernelGGL(forest_law_build,dim3(rows),dim3(32),0,(hipStream_t)stream,forest_law_args(p),nodes);
  return (int)hipGetLastError();
}
extern "C" int mc_forest_law_prepare(const uint64_t* p,int rows,int stage,void* stream) {
  if(!p||rows<1||stage<0||stage>1)return -1;
  hipLaunchKernelGGL(forest_law_prepare,dim3(rows),dim3(32),0,(hipStream_t)stream,forest_law_args(p),stage);
  return (int)hipGetLastError();
}
extern "C" int mc_forest_law_finish(const uint64_t* p,int rows,int stage,void* stream) {
  if(!p||rows<1||stage<0||stage>1)return -1;
  hipLaunchKernelGGL(forest_law_finish,dim3(rows),dim3(32),0,(hipStream_t)stream,forest_law_args(p),stage);
  return (int)hipGetLastError();
}
