#define _GNU_SOURCE
#include <assert.h>
static void *fake_symbol(const char *);
#define MC_TEST_BASE_SYMBOL(name) fake_symbol(name)
#include "tensor_audit.c"
static unsigned calls,converts;static CUresult kernel_rc=CUDA_ERROR_INVALID_VALUE,function_rc;
static CUresult CUDAAPI attr_mock(CUfunction_attribute attr,int value,CUkernel k,CUdevice d){assert(attr==8&&value==65536&&k==(CUkernel)11&&d==0);return kernel_rc;}
static CUresult CUDAAPI convert_mock(CUfunction *out,CUkernel k){assert(k==(CUkernel)11);*out=(CUfunction)22;++converts;return CUDA_SUCCESS;}
static CUresult CUDAAPI function_mock(CUfunction f,CUfunction_attribute attr,int value){assert(f==(CUfunction)22&&attr==8&&value==65536);++calls;return function_rc;}
static void *fake_symbol(const char *name){if(!strcmp(name,"cuKernelGetFunction"))return convert_mock;if(!strcmp(name,"cuFuncSetAttribute"))return function_mock;return NULL;}
int main(void){
 setenv("MC_ATTN_COMPACT_LDS","1",1);symbol_count=1;symbols[0].kernel=(CUkernel)11;symbols[0].function=(CUfunction)22;symbols[0].library=(CUlibrary)33;strcpy(symbols[0].name,mc_attn_name);
 image_count=1;images[0].loaded_library=(CUlibrary)33;images[0].loaded_ok=1;strcpy(images[0].original_hash,MC_ATTN_ORIGINAL_SHA);strcpy(images[0].replacement_hash,MC_ATTN_REPLACEMENT_SHA);real_kernel_attr=attr_mock;
 function_rc=CUDA_SUCCESS;assert(set_kernel_attr(8,67584,(CUkernel)11,0)==CUDA_SUCCESS&&calls==1&&converts==1);
 function_rc=CUDA_ERROR_LAUNCH_FAILED;assert(set_kernel_attr(8,67584,(CUkernel)11,0)==CUDA_ERROR_LAUNCH_FAILED&&calls==2&&converts==2);
 kernel_rc=CUDA_ERROR_NOT_SUPPORTED;assert(set_kernel_attr(8,67584,(CUkernel)11,0)==CUDA_ERROR_NOT_SUPPORTED&&calls==2&&converts==2);
 puts("selected canonical attribute fallback CPU checks passed: real result, correct mapping, first INVALID_VALUE only; other errors unchanged");
}
