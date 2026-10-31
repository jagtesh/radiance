/* Capture-aware real GPU check for the opt-in tensor diagnostic: disabled during startup,
 * finite output accepted, first non-finite output captured without changing
 * the actual launch result or device data. */
#define _GNU_SOURCE
#include <cuda.h>
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define LOAD(symbol) __typeof__(&symbol) p_##symbol=(__typeof__(&symbol))dlsym(lib,#symbol);assert(p_##symbol)
#define CHECK(call) assert((call)==CUDA_SUCCESS)
static const char ptx[]=
".version 8.0\n.target sm_80\n.address_size 64\n"
".visible .entry diagnostic14mx_gemv_kernel8MxFormatE1(.param .u64 w,.param .u64 ws,.param .u64 x,.param .u64 xs,.param .u64 y,"
".param .u32 rows,.param .u32 n,.param .u32 k,.param .u32 split,.param .u32 atomic,.param .u32 bad) {\n"
".reg .pred %p; .reg .b32 %r<8>; .reg .b64 %rd<4>;\n"
"ld.param .u64 %rd0,[y];ld.param .u32 %r0,[n];ld.param .u32 %r1,[bad];"
"mov.u32 %r2,%tid.x;setp.ge.u32 %p,%r2,%r0;@%p bra done;"
"setp.ne.u32 %p,%r1,0;selp.u32 %r3,0x7fc00001,0x40500000,%p;"
"mul.wide.u32 %rd1,%r2,4;add.u64 %rd2,%rd0,%rd1;st.global.u32 [%rd2],%r3;done:ret;}\n";
int main(int argc,char **argv) {
    const char *sentinel=getenv("MC_TENSOR_SENTINEL"),*directory=getenv("MC_TENSOR_OUTPUT_DIR");assert(sentinel&&directory);
    unlink(sentinel);
    void *lib=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);assert(lib);
    LOAD(cuInit);LOAD(cuDeviceGet);LOAD(cuDevicePrimaryCtxRetain);LOAD(cuCtxSetCurrent);LOAD(cuStreamCreate);
    LOAD(cuLibraryLoadData);LOAD(cuLibraryGetKernel);LOAD(cuKernelGetFunction);LOAD(cuMemAlloc_v2);
    LOAD(cuMemcpyHtoD_v2);LOAD(cuMemcpyDtoH_v2);LOAD(cuLaunchKernel);LOAD(cuStreamSynchronize);
    LOAD(cuLaunchKernelEx);
    LOAD(cuStreamBeginCapture_v2);LOAD(cuStreamEndCapture);LOAD(cuGraphInstantiateWithFlags);LOAD(cuGraphLaunch);LOAD(cuGraphExecDestroy);LOAD(cuGraphDestroy);
    __typeof__(&cuLaunchKernel) p_ptsz=(__typeof__(&cuLaunchKernel))dlsym(lib,"cuLaunchKernel_ptsz");assert(p_ptsz);
    if (argc==2 && !strcmp(argv[1],"--native-proc")) {
        typedef CUresult (CUDAAPI *proc_t)(const char*,void**,int,cuuint64_t,CUdriverProcAddressQueryResult*);
        proc_t get_proc=(proc_t)dlsym(lib,"cuGetProcAddress_v2");assert(get_proc);
        CUdriverProcAddressQueryResult status;
        CHECK(get_proc("cuLibraryGetKernel",(void**)&p_cuLibraryGetKernel,12000,0,&status));
        CHECK(get_proc("cuLaunchKernel",(void**)&p_cuLaunchKernel,4000,0,&status));
        CHECK(get_proc("cuLaunchKernel",(void**)&p_ptsz,7000,2,&status));
        CHECK(get_proc("cuLaunchKernelEx",(void**)&p_cuLaunchKernelEx,11060,0,&status));
    }
    LOAD(cuMemFree_v2);LOAD(cuLibraryUnload);LOAD(cuStreamDestroy_v2);LOAD(cuDevicePrimaryCtxRelease);
    CHECK(p_cuInit(0));CUdevice dev;CHECK(p_cuDeviceGet(&dev,0));CUcontext ctx;
    CHECK(p_cuDevicePrimaryCtxRetain(&ctx,dev));CHECK(p_cuCtxSetCurrent(ctx));CUstream stream;
    CHECK(p_cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));CUlibrary library;CUlibraryOption option=CU_LIBRARY_BINARY_IS_PRESERVED;
    CHECK(p_cuLibraryLoadData(&library,ptx,NULL,NULL,0,&option,NULL,1));CUkernel kernel;CUfunction function;
    CHECK(p_cuLibraryGetKernel(&kernel,library,"diagnostic14mx_gemv_kernel8MxFormatE1"));CHECK(p_cuKernelGetFunction(&function,kernel));
    CUdeviceptr ptrs[5];unsigned char input[4096];memset(input,0x38,sizeof(input));
    for(unsigned i=0;i<5;++i) {CHECK(p_cuMemAlloc_v2(&ptrs[i],4096));CHECK(p_cuMemcpyHtoD_v2(ptrs[i],input,4096));}
    int values[]={1,128,256,256,0,1};void *params[11];
    for(unsigned i=0;i<5;++i)params[i]=&ptrs[i];for(unsigned i=0;i<6;++i)params[i+5]=&values[i];
    FILE *capture_flag=fopen(sentinel,"w");assert(capture_flag);fclose(capture_flag);
    CHECK(p_cuStreamBeginCapture_v2(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    CHECK(p_cuLaunchKernel(function,1,1,1,128,1,1,0,stream,params,NULL));
    CUgraph graph;CHECK(p_cuStreamEndCapture(stream,&graph));
    CUgraphExec graph_exec;CHECK(p_cuGraphInstantiateWithFlags(&graph_exec,graph,0));
    CHECK(p_cuGraphLaunch(graph_exec,stream));CHECK(p_cuStreamSynchronize(stream));
    CHECK(p_cuGraphExecDestroy(graph_exec));CHECK(p_cuGraphDestroy(graph));
    unlink(sentinel);
    CHECK(p_cuLaunchKernel(function,1,1,1,128,1,1,0,stream,params,NULL));CHECK(p_cuStreamSynchronize(stream));
    char path[4096];snprintf(path,sizeof(path),"%s/scan-1-output-f32.bin",directory);assert(access(path,F_OK));
    FILE *flag=fopen(sentinel,"w");assert(flag);fclose(flag);
    CUlaunchConfig config={1,1,1,128,1,1,0,stream,NULL,0};
    values[5]=0;CHECK(p_cuLaunchKernelEx(&config,function,params,NULL));
    values[5]=1;CHECK(p_ptsz(function,1,1,1,128,1,1,0,stream,params,NULL));
    CHECK(p_cuStreamSynchronize(stream));uint32_t actual[128];CHECK(p_cuMemcpyDtoH_v2(actual,ptrs[4],sizeof(actual)));
    for(unsigned i=0;i<128;++i)assert(actual[i]==0x7fc00001);
    uint32_t guarded[1024];CHECK(p_cuMemcpyDtoH_v2(guarded,ptrs[4],sizeof(guarded)));
    for(unsigned i=128;i<1024;++i)assert(guarded[i]==0x38383838);
    snprintf(path,sizeof(path),"%s/scan-2-output-f32.bin",directory);FILE *capture=fopen(path,"rb");assert(capture);
    uint32_t saved[128];assert(fread(saved,1,sizeof(saved),capture)==sizeof(saved));fclose(capture);assert(!memcmp(actual,saved,sizeof(saved)));
    const char *suffixes[]={"weight-rowgroup","weight-scale-rowgroup"};size_t sizes[]={2048,128};
    for(unsigned part=0;part<2;++part) {
        snprintf(path,sizeof(path),"%s/scan-2-%s.bin",directory,suffixes[part]);capture=fopen(path,"rb");assert(capture);
        unsigned char data[2048];assert(fread(data,1,sizeof(data),capture)==sizes[part]);fclose(capture);
        for(size_t i=0;i<sizes[part];++i)assert(data[i]==0x38);
    }
    for(unsigned i=0;i<4;++i){unsigned char copied[4096];CHECK(p_cuMemcpyDtoH_v2(copied,ptrs[i],4096));assert(!memcmp(copied,input,4096));}
    for(unsigned i=0;i<5;++i)CHECK(p_cuMemFree_v2(ptrs[i]));
    CHECK(p_cuLibraryUnload(library));CHECK(p_cuStreamDestroy_v2(stream));CHECK(p_cuDevicePrimaryCtxRelease(dev));
    puts("tensor audit GPU checks passed: sentinel/finite/nonfinite capture/real launch result/input immutability");
}
