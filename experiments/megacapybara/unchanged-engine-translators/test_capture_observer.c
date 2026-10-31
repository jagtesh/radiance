#define _GNU_SOURCE
#include <assert.h>
static void *fake_symbol(const char *);
#define MC_TEST_BASE_SYMBOL(name) fake_symbol(name)
#include "tensor_audit.c"
static CUstreamCaptureStatus wanted_status;
static CUresult wanted_rc;
static unsigned queries;
static CUresult CUDAAPI query_mock(CUstream stream,CUstreamCaptureStatus *status){assert(stream==(CUstream)0x12345);++queries;*status=wanted_status;return wanted_rc;}
static void *fake_symbol(const char *name){assert(!strcmp(name,"cuStreamIsCapturing"));return query_mock;}
int main(void){
 symbol_count=1;symbols[0].kernel=(CUkernel)11;symbols[0].function=(CUfunction)22;strcpy(symbols[0].name,"unrelated_stage_kernel");
 int dummy=0;void *params[]={&dummy};
 wanted_status=CU_STREAM_CAPTURE_STATUS_ACTIVE;inspect((CUfunction)22,(CUstream)0x12345,params);assert(!executed[0]&&!scans);
 wanted_status=CU_STREAM_CAPTURE_STATUS_INVALIDATED;inspect((CUfunction)22,(CUstream)0x12345,params);assert(!executed[0]&&!scans);
 wanted_status=CU_STREAM_CAPTURE_STATUS_NONE;wanted_rc=CUDA_ERROR_INVALID_VALUE;inspect((CUfunction)22,(CUstream)0x12345,params);assert(!executed[0]&&!scans);
 wanted_rc=CUDA_SUCCESS;inspect((CUfunction)22,(CUstream)0x12345,params);assert(executed[0]==1&&!scans&&queries==4);
 assert(capture_skips==2&&capture_status_errors==1);
 puts("capture observer CPU checks passed: active/invalidated/error skip observation and execution counts; NONE alone records successful launch");
}
