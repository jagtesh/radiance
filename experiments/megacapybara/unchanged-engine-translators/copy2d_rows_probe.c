/* Real pitched multirow copy + capture regression, with host oracle and guard bytes. */
#define _GNU_SOURCE
#include <cuda.h>
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define LOAD(n) __typeof__(&n) p_##n=(__typeof__(&n))dlsym(lib,#n);assert(p_##n)
#define CHECK(c) do{CUresult rc=(c);if(rc){fprintf(stderr,"%s returned%d\n",#c,rc);abort();}}while(0)
int main(void){
 void *lib=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);assert(lib);
 LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuDevicePrimaryCtxRetain);LOAD(cuCtxSetCurrent);LOAD(cuStreamCreate);LOAD(cuMemAlloc_v2);LOAD(cuMemFree_v2);LOAD(cuMemcpyHtoD_v2);LOAD(cuMemcpyDtoH_v2);LOAD(cuMemcpy2DAsync_v2);LOAD(cuStreamSynchronize);LOAD(cuStreamBeginCapture_v2);LOAD(cuStreamEndCapture);LOAD(cuGraphInstantiateWithFlags);LOAD(cuGraphLaunch);LOAD(cuGraphExecDestroy);LOAD(cuGraphDestroy);LOAD(cuStreamDestroy_v2);LOAD(cuDevicePrimaryCtxRelease);
 typedef CUresult(CUDAAPI *get_t)(const char*,void**,int,cuuint64_t,CUdriverProcAddressQueryResult*);
 get_t get=(get_t)dlsym(lib,"cuGetProcAddress_v2");assert(get);
 CUdriverProcAddressQueryResult query;CHECK(get("cuMemcpy2DAsync",(void**)&p_cuMemcpy2DAsync_v2,3020,0,&query));
 CHECK(p_cuInit(0));CUdevice dev;CHECK(p_cuDeviceGet(&dev,0));CUcontext ctx;CHECK(p_cuDevicePrimaryCtxRetain(&ctx,dev));CHECK(p_cuCtxSetCurrent(ctx));CUstream stream;CHECK(p_cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
 size_t allocation=102400*24;CUdeviceptr src,dst;CHECK(p_cuMemAlloc_v2(&src,allocation));CHECK(p_cuMemAlloc_v2(&dst,allocation));
 unsigned char *input=malloc(allocation),*initial=malloc(allocation),*actual=malloc(allocation),*expected=malloc(allocation);assert(input&&initial&&actual&&expected);for(size_t i=0;i<allocation;++i){input[i]=(unsigned char)(i*17+(i>>8)*31+(i>>15)*7+3);initial[i]=0xa5;}
 CHECK(p_cuMemcpyHtoD_v2(src,input,allocation));
 unsigned tested=0;
 for(unsigned capture=0;capture<2;++capture)for(unsigned variant=0;variant<17;++variant){
  CHECK(p_cuMemcpyHtoD_v2(dst,initial,allocation));memcpy(expected,initial,allocation);
  CUDA_MEMCPY2D p={0};p.srcMemoryType=p.dstMemoryType=CU_MEMORYTYPE_DEVICE;p.srcDevice=src;p.dstDevice=dst;
  if(variant<2){p.srcPitch=32;p.dstPitch=64;p.srcXInBytes=8;p.dstXInBytes=4;p.srcY=3;p.dstY=5;p.WidthInBytes=17;p.Height=variant+1;}
  else{unsigned heights[]={1,2,16};p.srcPitch=20480;p.dstPitch=102400;p.WidthInBytes=20480;p.Height=heights[(variant-2)/5];p.srcY=1;p.dstY=3;p.dstXInBytes=((variant-2)%5)*20480;}
  for(size_t row=0;row<p.Height;++row)memcpy(expected+(p.dstY+row)*p.dstPitch+p.dstXInBytes,input+(p.srcY+row)*p.srcPitch+p.srcXInBytes,p.WidthInBytes);
  if(capture)CHECK(p_cuStreamBeginCapture_v2(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  CHECK(p_cuMemcpy2DAsync_v2(&p,stream));
  if(capture){CUgraph graph;CHECK(p_cuStreamEndCapture(stream,&graph));CUgraphExec exec;CHECK(p_cuGraphInstantiateWithFlags(&exec,graph,0));CHECK(p_cuGraphLaunch(exec,stream));CHECK(p_cuStreamSynchronize(stream));CHECK(p_cuGraphExecDestroy(exec));CHECK(p_cuGraphDestroy(graph));}
  else CHECK(p_cuStreamSynchronize(stream));
  CHECK(p_cuMemcpyDtoH_v2(actual,dst,allocation));assert(!memcmp(actual,expected,allocation));CHECK(p_cuMemcpyDtoH_v2(actual,src,allocation));assert(!memcmp(actual,input,allocation));++tested;
 }
 CHECK(p_cuMemFree_v2(src));CHECK(p_cuMemFree_v2(dst));CHECK(p_cuStreamDestroy_v2(stream));CHECK(p_cuDevicePrimaryCtxRelease(dev));
 printf("pitched-copy GPU checks passed: %u cases, direct/captured, all five native taps and heights1/2/16, source/row-gap/allocation guards exact\n",tested);
}
