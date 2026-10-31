#define _GNU_SOURCE
#include <assert.h>
static void *fake_symbol(const char*);
#define MC_TEST_BASE_SYMBOL(n) fake_symbol(n)
#include "tensor_audit.c"
static unsigned calls;static int fail_at=-1;
static CUresult CUDAAPI original_mock(const CUDA_MEMCPY2D*p,CUstream s){(void)p;assert(s==(CUstream)77);return CUDA_ERROR_NOT_SUPPORTED;}
static CUresult CUDAAPI copy_mock(CUdeviceptr dst,CUdeviceptr src,size_t width,CUstream s){assert(dst==2000+(5+calls)*64+4&&src==1000+(3+calls)*32+8&&width==17&&s==(CUstream)77);unsigned i=calls++;return (int)i==fail_at?CUDA_ERROR_LAUNCH_FAILED:CUDA_SUCCESS;}
static void *fake_symbol(const char*n){assert(!strcmp(n,"cuMemcpyDtoDAsync_v2"));return copy_mock;}
int main(void){
 setenv("MC_COPY2D_ROWS","1",1);CUDA_MEMCPY2D p={0};p.srcMemoryType=p.dstMemoryType=CU_MEMORYTYPE_DEVICE;p.srcDevice=1000;p.dstDevice=2000;p.srcPitch=32;p.dstPitch=64;p.srcXInBytes=8;p.dstXInBytes=4;p.srcY=3;p.dstY=5;p.WidthInBytes=17;p.Height=16;
 assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==0&&calls==16);
 calls=0;fail_at=3;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==CUDA_ERROR_LAUNCH_FAILED&&calls==4);fail_at=-1;
 calls=0;p.srcY=SIZE_MAX-8;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==CUDA_ERROR_NOT_SUPPORTED&&!calls);p.srcY=3;
 p.dstDevice=UINT64_MAX-600;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==CUDA_ERROR_NOT_SUPPORTED&&!calls);p.dstDevice=2000;
 p.Height=4097;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==CUDA_ERROR_NOT_SUPPORTED&&!calls);p.Height=16;
 unsetenv("MC_COPY2D_ROWS");assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==CUDA_ERROR_NOT_SUPPORTED&&!calls);
 puts("multirow copy CPU checks PASS: allrows/pitches/offsets, firstrealerrorstop, prevalidatedlastrowoverflow, boundedheight and explicitoptin");
}
