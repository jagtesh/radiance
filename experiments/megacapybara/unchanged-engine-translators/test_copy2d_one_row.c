#define _GNU_SOURCE
#include <assert.h>
static void *fake_symbol(const char *);
#define MC_TEST_BASE_SYMBOL(name) fake_symbol(name)
#include "tensor_audit.c"
static CUresult original_rc=CUDA_ERROR_NOT_SUPPORTED,copy_rc;
static unsigned copies,originals;
static int expected_ptsz;
static CUresult CUDAAPI original_mock(const CUDA_MEMCPY2D *p,CUstream s){(void)p;assert(s==(CUstream)77);++originals;return original_rc;}
static CUresult CUDAAPI copy_mock(CUdeviceptr dst,CUdeviceptr src,size_t bytes,CUstream s){assert(dst==2000+5*64+4&&src==1000+3*32+8&&bytes==4&&s==(CUstream)77);++copies;return copy_rc;}
static void *fake_symbol(const char *name){assert(!strcmp(name,expected_ptsz?"cuMemcpyDtoDAsync_v2_ptsz":"cuMemcpyDtoDAsync_v2"));return copy_mock;}
int main(void){
 CUDA_MEMCPY2D p={0};p.srcMemoryType=p.dstMemoryType=CU_MEMORYTYPE_DEVICE;p.srcDevice=1000;p.dstDevice=2000;p.srcPitch=32;p.dstPitch=64;p.srcXInBytes=8;p.dstXInBytes=4;p.srcY=3;p.dstY=5;p.WidthInBytes=4;p.Height=1;
 setenv("MC_COPY2D_ONE_ROW","1",1);assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==CUDA_SUCCESS&&copies==1);
 copy_rc=CUDA_ERROR_LAUNCH_FAILED;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==copy_rc&&copies==2);
 original_rc=CUDA_ERROR_INVALID_VALUE;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==original_rc&&copies==2);
 original_rc=CUDA_SUCCESS;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==original_rc&&copies==2);
 original_rc=CUDA_ERROR_NOT_SUPPORTED;p.Height=2;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==original_rc&&copies==2);p.Height=1;
 p.srcMemoryType=CU_MEMORYTYPE_HOST;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==original_rc&&copies==2);p.srcMemoryType=CU_MEMORYTYPE_DEVICE;
 p.srcXInBytes=31;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==original_rc&&copies==2);p.srcXInBytes=8;
 p.srcY=SIZE_MAX;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==original_rc&&copies==2);p.srcY=3;
 unsetenv("MC_COPY2D_ONE_ROW");assert(mc_copy2d_common(original_mock,&p,(CUstream)77,0)==original_rc&&copies==2);setenv("MC_COPY2D_ONE_ROW","1",1);
 expected_ptsz=1;copy_rc=CUDA_SUCCESS;assert(mc_copy2d_common(original_mock,&p,(CUstream)77,1)==CUDA_SUCCESS&&copies==3);
 assert(replace_versioned_proc("cuMemcpy2DAsync",(uintptr_t)original_mock,3020,0)==(uintptr_t)mc_copy2d);
 assert(replace_versioned_proc("cuMemcpy2DAsync",(uintptr_t)original_mock,7000,2)==(uintptr_t)mc_copy2d_ptsz);
 assert(replace_versioned_proc("cuMemcpy2DAsync",(uintptr_t)original_mock,2010,0)==(uintptr_t)original_mock);
 puts("one-row copy CPU checks passed: offsets/pitches/overflow/opt-in/ABI versions/flags and real first-error propagation");
}
