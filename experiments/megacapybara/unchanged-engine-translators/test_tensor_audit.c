#define _GNU_SOURCE
#include <assert.h>
#include "tensor_audit.c"
static unsigned ordinary_calls,original_calls;
static CUresult actual;
static CUresult CUDAAPI ordinary(LAUNCH_ARGS) {
    assert(f==(CUfunction)(uintptr_t)0x1234 && gx==7 && gy==8 && gz==9);
    assert(bx==32 && by==2 && bz==3 && shared==256);
    assert((uintptr_t)stream==0x4567 && params==(void**)(uintptr_t)0x123 && extra==(void**)(uintptr_t)0x456);
    ++ordinary_calls;return actual;
}
static CUresult CUDAAPI original(LAUNCH_ARGS) {
    assert((uintptr_t)stream<=2);++original_calls;return CUDA_ERROR_NOT_SUPPORTED;
}
static const CUlaunchConfig *expected_config;
static CUresult CUDAAPI ex_mock(const CUlaunchConfig *config,CUfunction f,void **params,void **extra) {
    assert(config==expected_config && f==(CUfunction)(uintptr_t)0x1234);
    assert(params==(void**)(uintptr_t)0x123 && extra==(void**)(uintptr_t)0x456);return actual;
}
int main(void) {
    unsetenv("MC_TENSOR_SENTINEL");direct_launch=ordinary;
    for(unsigned s=0;s<3;++s)
        assert(launch_common(original,(CUfunction)(uintptr_t)0x1234,7,8,9,32,2,3,256,(CUstream)(uintptr_t)s,(void**)(uintptr_t)0x123,(void**)(uintptr_t)0x456)==CUDA_ERROR_NOT_SUPPORTED);
    assert(original_calls==3 && !ordinary_calls);
    actual=CUDA_ERROR_INVALID_VALUE;
    assert(launch_common(original,(CUfunction)(uintptr_t)0x1234,7,8,9,32,2,3,256,(CUstream)(uintptr_t)0x4567,(void**)(uintptr_t)0x123,(void**)(uintptr_t)0x456)==actual);
    actual=CUDA_SUCCESS;
    assert(launch_common(original,(CUfunction)(uintptr_t)0x1234,7,8,9,32,2,3,256,(CUstream)(uintptr_t)0x4567,(void**)(uintptr_t)0x123,(void**)(uintptr_t)0x456)==actual);
    assert(ordinary_calls==2 && original_calls==3);
    CUlaunchAttribute attr={0};attr.id=(CUlaunchAttributeID)12345;
    CUlaunchConfig config={7,8,9,32,2,3,256,(CUstream)(uintptr_t)0x4567,&attr,1};expected_config=&config;
    actual=CUDA_ERROR_NOT_SUPPORTED;
    assert(extended_common(ex_mock,&config,(CUfunction)(uintptr_t)0x1234,(void**)(uintptr_t)0x123,(void**)(uintptr_t)0x456)==actual);
    assert(config.attrs==&attr && config.numAttrs==1 && attr.id==12345);
    assert(replace_proc("cuLaunchKernel",(uintptr_t)ordinary,0)==(uintptr_t)launch);
    assert(replace_proc("cuLaunchKernel",(uintptr_t)original,2)==(uintptr_t)launch_ptsz);
    assert(real_launch==ordinary && real_launch_ptsz==original);
    assert(replace_proc("cuLaunchKernelEx",(uintptr_t)ex_mock,0)==(uintptr_t)extended);
    assert(replace_proc("cuLaunchKernelEx",(uintptr_t)ex_mock,2)==(uintptr_t)extended_ptsz);
    puts("tensor audit CPU checks passed: launch shape/arguments/default sentinels/real errors");
}
