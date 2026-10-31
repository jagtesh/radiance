/* CPU driver stand-in verifies observer extents only, not kernel math. */
#define _GNU_SOURCE
#include <assert.h>
static void *fake_symbol(const char *);
#define MC_TEST_BASE_SYMBOL(name) fake_symbol(name)
#include "tensor_audit.c"
static unsigned char weights[6144],wscale[256],x[4096],xs[128];static uint32_t y[512];
static CUresult CUDAAPI query(CUstream s,CUstreamCaptureStatus *status){assert(s==(CUstream)77);*status=CU_STREAM_CAPTURE_STATUS_NONE;return CUDA_SUCCESS;}
static CUresult CUDAAPI sync_stream(CUstream s){assert(s==(CUstream)77);return CUDA_SUCCESS;}
static CUresult CUDAAPI read_device(void *dst,CUdeviceptr src,size_t bytes){
 struct {void *p;size_t n;}allowed[]={{weights,sizeof(weights)},{wscale,sizeof(wscale)},{x,sizeof(x)},{xs,sizeof(xs)},{y,sizeof(y)}};
 int valid=0;for(unsigned i=0;i<5;++i){uintptr_t lo=(uintptr_t)allowed[i].p,hi=lo+allowed[i].n;if(src>=lo&&src<=hi&&bytes<=hi-src)valid=1;}assert(valid);memcpy(dst,(void*)(uintptr_t)src,bytes);return CUDA_SUCCESS;
}
static void *fake_symbol(const char *s){if(!strcmp(s,"cuStreamIsCapturing"))return query;if(!strcmp(s,"cuStreamSynchronize"))return sync_stream;if(!strcmp(s,"cuMemcpyDtoH_v2"))return read_device;assert(0);return NULL;}
int main(int argc,char **argv){
 assert(argc==2);setenv("MC_TENSOR_OUTPUT_DIR",argv[1],1);char sentinel[4096];snprintf(sentinel,sizeof(sentinel),"%s/enabled",argv[1]);FILE *f=fopen(sentinel,"w");assert(f);fclose(f);setenv("MC_TENSOR_SENTINEL",sentinel,1);
 for(unsigned i=0;i<sizeof(weights);++i)weights[i]=(unsigned char)i;
 CUdeviceptr p[]={(uintptr_t)weights,(uintptr_t)wscale,(uintptr_t)x,(uintptr_t)xs,(uintptr_t)y};int shape[]={16,32,256,256,0,0};void *args[11];for(unsigned i=0;i<5;++i)args[i]=&p[i];for(unsigned i=0;i<6;++i)args[i+5]=&shape[i];
 symbol_count=1;symbols[0].function=(CUfunction)22;
 for(unsigned fmt=2;fmt<=3;++fmt){
  atomic_store(&stopped,0);memset(y,0,sizeof(y));y[15*32+20]=0x7fc00001;
  snprintf(symbols[0].name,sizeof(symbols[0].name),"diagnostic14mx_gemv_kernel8MxFormatE%u",fmt);inspect((CUfunction)22,(CUstream)77,args);assert(stopped&&nonfinite==fmt-1);
  char path[4096];snprintf(path,sizeof(path),"%s/scan-%u-weight-rowgroup.bin",argv[1],fmt-1);f=fopen(path,"rb");assert(f);unsigned char captured[3073];assert(fread(captured,1,sizeof(captured),f)==3072);fclose(f);assert(!memcmp(captured,weights+3072,3072));
  assert(y[15*32+20]==0x7fc00001);
 }
 puts("tensor extent CPU checks passed: M16 full-output scan, format2/3 exact16-row FP6group offsets/bytes, bounded copies and immutable inputs");
}
