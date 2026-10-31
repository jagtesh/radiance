#define _GNU_SOURCE
#include <cuda.h>
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LOAD(symbol) __typeof__(&symbol) p_##symbol = (__typeof__(&symbol))dlsym(lib, #symbol); assert(p_##symbol)
#define CHECK(call) do { CUresult rc_ = (call); if (rc_) { fprintf(stderr, "%s returned %d\n", #call, (int)rc_); return 2; } } while (0)
static const char ptx[] =
".version 8.0\n.target sm_80\n.address_size 64\n"
".visible .entry transform(.param .u64 out,.param .u64 in,.param .u32 n,.param .u32 mul,.param .u32 add) {\n"
".reg .pred %p; .reg .b32 %r<8>; .reg .b64 %rd<6>;\n"
"ld.param.u64 %rd0,[out]; ld.param.u64 %rd1,[in]; ld.param.u32 %r0,[n];\n"
"ld.param.u32 %r6,[mul]; ld.param.u32 %r7,[add];\n"
"mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ntid.x; mov.u32 %r3,%tid.x;\n"
"mad.lo.u32 %r4,%r1,%r2,%r3; setp.ge.u32 %p,%r4,%r0; @%p bra done;\n"
"mul.wide.u32 %rd2,%r4,4; add.u64 %rd3,%rd1,%rd2; ld.global.u32 %r5,[%rd3];\n"
"mad.lo.u32 %r5,%r5,%r6,%r7; add.u64 %rd4,%rd0,%rd2; st.global.u32 [%rd4],%r5;\n"
"done: ret; }\n";

int main(int argc, char **argv) {
    if (argc==3 && !strcmp(argv[1],"--dump-ptx")) {
        FILE *out=fopen(argv[2],"w");assert(out);fputs(ptx,out);fclose(out);return 0;
    }
    int expect_fail = argc == 2 && !strcmp(argv[1], "--expect-extended-fail");
    const char *image_path=argc==3 && !strcmp(argv[1],"--library-image") ? argv[2] : NULL;
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr,"%s\n",dlerror()); return 2; }
    LOAD(cuInit); LOAD(cuDeviceGet); LOAD(cuDevicePrimaryCtxRetain); LOAD(cuCtxSetCurrent);
    LOAD(cuStreamCreate); LOAD(cuModuleLoadData); LOAD(cuModuleGetFunction);
    LOAD(cuLibraryLoadData);LOAD(cuLibraryGetKernel);LOAD(cuKernelGetFunction);LOAD(cuLibraryUnload);
    LOAD(cuMemAlloc_v2); LOAD(cuMemcpyHtoD_v2); LOAD(cuMemcpyDtoH_v2);
    LOAD(cuLaunchKernel); LOAD(cuLaunchKernelEx);
    /* The header hides the per-thread export behind its stream-mode macro;
     * its documented signature is identical to cuLaunchKernelEx. */
    __typeof__(&cuLaunchKernelEx) p_cuLaunchKernelEx_ptsz =
        (__typeof__(&cuLaunchKernelEx))dlsym(lib,"cuLaunchKernelEx_ptsz");
    assert(p_cuLaunchKernelEx_ptsz);
    LOAD(cuStreamSynchronize); LOAD(cuMemFree_v2); LOAD(cuModuleUnload);
    LOAD(cuStreamDestroy_v2); LOAD(cuDevicePrimaryCtxRelease);
    CHECK(p_cuInit(0)); CUdevice dev; CHECK(p_cuDeviceGet(&dev,0));
    CUcontext ctx; CHECK(p_cuDevicePrimaryCtxRetain(&ctx,dev)); CHECK(p_cuCtxSetCurrent(ctx));
    CUstream stream; CHECK(p_cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    CUmodule module=NULL;CUlibrary library=NULL;CUfunction fn;
    if (image_path) {
        FILE *source=fopen(image_path,"rb");assert(source);assert(!fseek(source,0,SEEK_END));
        long bytes=ftell(source);assert(bytes>0 && bytes<2*1024*1024);rewind(source);
        char *image=malloc((size_t)bytes);assert(image);assert(fread(image,1,(size_t)bytes,source)==(size_t)bytes);fclose(source);
        CUlibraryOption option=CU_LIBRARY_BINARY_IS_PRESERVED;
        CHECK(p_cuLibraryLoadData(&library,image,NULL,NULL,0,&option,NULL,1));
        CUkernel kernel;CHECK(p_cuLibraryGetKernel(&kernel,library,"transform"));
        CHECK(p_cuKernelGetFunction(&fn,kernel));
    } else {
        CHECK(p_cuModuleLoadData(&module,ptx));CHECK(p_cuModuleGetFunction(&fn,module,"transform"));
    }
    enum {N=257, GUARD=64, TOTAL=N+2*GUARD};
    uint32_t input[TOTAL], output[TOTAL], check[TOTAL], middle[TOTAL];
    for (unsigned i=0;i<TOTAL;++i) {input[i]=i*i+19;output[i]=0xfeedface;middle[i]=0xfeedface;}
    CUdeviceptr di,dm,do_; CHECK(p_cuMemAlloc_v2(&di,sizeof(input)));
    CHECK(p_cuMemAlloc_v2(&dm,sizeof(middle))); CHECK(p_cuMemAlloc_v2(&do_,sizeof(output)));
    CHECK(p_cuMemcpyHtoD_v2(di,input,sizeof(input)));
    unsigned n=N,one=1,seventeen=17,three=3,seven=7;
    CUdeviceptr ip=di+GUARD*4,mp=dm+GUARD*4,op=do_+GUARD*4;
    CUlaunchAttribute attr={0}; attr.id=CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmaticStreamSerializationAllowed=1;
    CUlaunchConfig config={5,1,1,64,1,1,0,stream,&attr,1};
    for (unsigned mode=0;mode<3;++mode) {
        CHECK(p_cuMemcpyHtoD_v2(dm,middle,sizeof(middle))); CHECK(p_cuMemcpyHtoD_v2(do_,output,sizeof(output)));
        void *prepare[]={&mp,&ip,&n,&one,&seventeen};
        CHECK(p_cuLaunchKernel(fn,5,1,1,64,1,1,0,stream,prepare,NULL));
        void *parameters[]={&op,&mp,&n,&three,&seven};
        CUresult rc=mode==0 ? p_cuLaunchKernel(fn,5,1,1,64,1,1,0,stream,parameters,NULL)
                   : mode==1 ? p_cuLaunchKernelEx(&config,fn,parameters,NULL)
                   : p_cuLaunchKernelEx_ptsz(&config,fn,parameters,NULL);
        CHECK(p_cuStreamSynchronize(stream)); CHECK(p_cuMemcpyDtoH_v2(check,do_,sizeof(check)));
        assert(config.attrs==&attr && config.numAttrs==1 && attr.value.programmaticStreamSerializationAllowed==1);
        if (expect_fail && mode) {
            assert(rc==CUDA_ERROR_NOT_SUPPORTED);
            assert(!memcmp(check,output,sizeof(check)));
        } else {
            assert(rc==CUDA_SUCCESS);
            for (unsigned i=0;i<TOTAL;++i)
                assert(check[i]==(i>=GUARD && i<GUARD+N ? 3*(input[i]+17)+7 : output[i]));
        }
        CHECK(p_cuMemcpyDtoH_v2(check,di,sizeof(check))); assert(!memcmp(check,input,sizeof(check)));
        CHECK(p_cuMemcpyDtoH_v2(check,dm,sizeof(check)));
        for (unsigned i=0;i<TOTAL;++i)
            assert(check[i]==(i>=GUARD && i<GUARD+N ? input[i]+17 : middle[i]));
        printf("mode=%u return=%d guarded_values=%u sequential_stream_dependency=passed\n",mode,(int)rc,TOTAL);
    }
    CHECK(p_cuMemFree_v2(di));CHECK(p_cuMemFree_v2(dm));CHECK(p_cuMemFree_v2(do_));
    if (library) CHECK(p_cuLibraryUnload(library)); else CHECK(p_cuModuleUnload(module));
    CHECK(p_cuStreamDestroy_v2(stream));CHECK(p_cuDevicePrimaryCtxRelease(dev));
    puts("GPU launch compatibility checks passed");return 0;
}
