/* Real one-row copy + capture regression, with host oracle and guard bytes. */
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
 CUdeviceptr src,dst;CHECK(p_cuMemAlloc_v2(&src,4096));CHECK(p_cuMemAlloc_v2(&dst,4096));
 unsigned char input[4096],initial[4096],actual[4096],expected[4096];for(unsigned i=0;i<4096;++i){input[i]=(unsigned char)(i*17+3);initial[i]=0xa5;}
 CHECK(p_cuMemcpyHtoD_v2(src,input,4096));
 unsigned tested=0;
 for(unsigned capture=0;capture<2;++capture)for(unsigned variant=0;variant<3;++variant){
  CHECK(p_cuMemcpyHtoD_v2(dst,initial,4096));memcpy(expected,initial,4096);
  CUDA_MEMCPY2D p={0};p.srcMemoryType=p.dstMemoryType=CU_MEMORYTYPE_DEVICE;p.srcDevice=src;p.dstDevice=dst;p.srcPitch=32;p.dstPitch=64;p.srcXInBytes=variant?8:0;p.dstXInBytes=variant?4:0;p.srcY=variant?3:0;p.dstY=variant?5:0;p.WidthInBytes=variant==2?17:4;p.Height=1;
  memcpy(expected+p.dstY*p.dstPitch+p.dstXInBytes,input+p.srcY*p.srcPitch+p.srcXInBytes,p.WidthInBytes);
  if(capture)CHECK(p_cuStreamBeginCapture_v2(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  CHECK(p_cuMemcpy2DAsync_v2(&p,stream));
  if(capture){CUgraph graph;CHECK(p_cuStreamEndCapture(stream,&graph));CUgraphExec exec;CHECK(p_cuGraphInstantiateWithFlags(&exec,graph,0));CHECK(p_cuGraphLaunch(exec,stream));CHECK(p_cuStreamSynchronize(stream));CHECK(p_cuGraphExecDestroy(exec));CHECK(p_cuGraphDestroy(graph));}
  else CHECK(p_cuStreamSynchronize(stream));
  CHECK(p_cuMemcpyDtoH_v2(actual,dst,4096));assert(!memcmp(actual,expected,4096));CHECK(p_cuMemcpyDtoH_v2(actual,src,4096));assert(!memcmp(actual,input,4096));++tested;
 }
 CHECK(p_cuMemFree_v2(src));CHECK(p_cuMemFree_v2(dst));CHECK(p_cuStreamDestroy_v2(stream));CHECK(p_cuDevicePrimaryCtxRelease(dev));
 printf("one-row copy GPU checks passed: %u cases, direct/captured, offsets and source/destination guards exact\n",tested);
}
