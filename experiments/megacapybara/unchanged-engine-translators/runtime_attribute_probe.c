/* Bounded official CUDA Runtime countercheck: exact native multi2 attribute
 * calls followed by real cudaGetLastError. No inference or ignored errors. */
#define _GNU_SOURCE
#include <cuda.h>
/* Exact C ABI declarations; enum values are pinned by official13.4 driver_types.h.
 * The cudart redistribution omits crt/host_defines.h used by its umbrella header. */
typedef int cudaError_t;
enum {cudaSuccess=0,cudaFuncAttributeMaxDynamicSharedMemorySize=8,cudaFuncAttributePreferredSharedMemoryCarveout=9};
extern cudaError_t cudaSetDevice(int);
extern cudaError_t cudaGetLastError(void);
extern cudaError_t cudaFuncSetAttribute(const void*,int,int);
extern cudaError_t cudaMalloc(void**,size_t);
extern cudaError_t cudaFree(void*);
extern cudaError_t cudaMemcpy(void*,const void*,size_t,int);
extern cudaError_t cudaStreamCreateWithFlags(void**,unsigned);
extern cudaError_t cudaStreamSynchronize(void*);
extern cudaError_t cudaStreamDestroy(void*);
extern cudaError_t cudaMemcpy2DAsync(void*,size_t,const void*,size_t,size_t,size_t,int,void*);
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <dlfcn.h>
static void host_stub(void){}
int main(int argc,char**argv){
 assert(argc==2);FILE*f=fopen(argv[1],"rb");assert(f);fseek(f,0,SEEK_END);long n=ftell(f);rewind(f);void *data=malloc(n);assert(data&&fread(data,1,n,f)==(size_t)n);fclose(f);
 void *runtime=dlopen("libcudart.so.13",RTLD_NOW|RTLD_LOCAL);assert(runtime);
 void**(*register_fat)(void*)=dlsym(runtime,"__cudaRegisterFatBinary");
 void(*register_end)(void**)=dlsym(runtime,"__cudaRegisterFatBinaryEnd");
 void(*register_fn)(void**,const char*,char*,const char*,int,void*,void*,void*,void*,int*)=dlsym(runtime,"__cudaRegisterFunction");
 void(*unregister_fat)(void**)=dlsym(runtime,"__cudaUnregisterFatBinary");assert(register_fat&&register_end&&register_fn&&unregister_fat);
 struct {uint32_t magic,version;const void *data,*unused;}wrapper={0x466243b1,1,data,NULL};
 const char *symbol="_ZN12megacapybara7kernels46_GLOBAL__N__e3f59836_13_decode_ops_cu_da3d7e0c28deltanet_verify_multi_kernelILi2ELb0EEEvPKfS4_S4_S4_S4_S4_P6__halfPfS7_PhS8_PKiiimm";
 void **handle=register_fat(&wrapper);assert(handle);register_fn(handle,(const char*)host_stub,(char*)symbol,symbol,-1,NULL,NULL,NULL,NULL,NULL);register_end(handle);
 cudaError_t init=cudaSetDevice(0),last=cudaGetLastError();printf("initialization=%d last_error=%d\n",init,last);fflush(stdout);assert(init==cudaSuccess);
 cudaError_t shared=cudaFuncSetAttribute((const void*)host_stub,cudaFuncAttributeMaxDynamicSharedMemorySize,32768);last=cudaGetLastError();printf("shared_attr=%d last_error=%d\n",shared,last);fflush(stdout);
 cudaError_t carve=cudaFuncSetAttribute((const void*)host_stub,cudaFuncAttributePreferredSharedMemoryCarveout,100);last=cudaGetLastError();printf("carveout_attr=%d last_error=%d\n",carve,last);fflush(stdout);
 void *src=NULL,*dst=NULL,*stream=NULL;unsigned char input[128],actual[128];for(unsigned i=0;i<128;++i)input[i]=(unsigned char)i;
 assert(cudaMalloc(&src,128)==0&&cudaMalloc(&dst,128)==0&&cudaStreamCreateWithFlags(&stream,1)==0);
 assert(cudaMemcpy(src,input,128,1)==0);assert(cudaGetLastError()==0);
 cudaError_t copy=cudaMemcpy2DAsync(dst,8,src,32,4,1,3,stream);last=cudaGetLastError();printf("copy2d=%d last_error=%d\n",copy,last);fflush(stdout);
 cudaError_t sync=cudaStreamSynchronize(stream);last=cudaGetLastError();printf("copy2d_sync=%d last_error=%d\n",sync,last);fflush(stdout);
 if(!copy&&!sync){assert(cudaMemcpy(actual,dst,128,2)==0);assert(!memcmp(actual,input,4));}
 cudaFree(src);cudaFree(dst);cudaStreamDestroy(stream);
 unregister_fat(handle);free(data);return 0;
}
