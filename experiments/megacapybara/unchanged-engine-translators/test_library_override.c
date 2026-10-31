#define _GNU_SOURCE
#include <assert.h>
#include "library_override_audit.c"
static unsigned real_calls;
static const void *last_code;
static CUresult rc;
static CUresult CUDAAPI loader(CUlibrary *library,const void *code,CUjit_option *jit,
                               void **jit_values,unsigned n_jit,CUlibraryOption *options,
                               void **values,unsigned n_options) {
    assert(library==(CUlibrary *)(uintptr_t)0x1234 && !jit && !jit_values && !n_jit);
    assert(!options && !values && !n_options);
    ++real_calls;last_code=code;return rc;
}
static void files(const char *directory,const unsigned char *image,const char *body,int corrupt) {
    char digest[65],path[4096];digest_hex(image,48,digest);
    snprintf(path,sizeof(path),"%s/%s.ptx",directory,digest);
    FILE *f=fopen(path,"w");assert(f);fputs(body,f);fclose(f);
    snprintf(path,sizeof(path),"%s/%s.ptx.sha256",directory,digest);
    f=fopen(path,"w");assert(f);digest_hex(body,strlen(body),digest);
    if (corrupt) memset(digest,'0',64);
    fprintf(f,"%s\n",digest);fclose(f);
}
int main(void) {
    char known[65];digest_hex("abc",3,known);
    assert(!strcmp(known,"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    uintptr_t wrapped=replace_library("cuLibraryLoadData",(uintptr_t)loader);
    assert(wrapped==(uintptr_t)load_library);
    assert(replace_library("cuLibraryLoadData",wrapped)==wrapped);
    assert(original_library_load==loader);
    char directory[]="/tmp/mc-ptx-hook-test-XXXXXX";assert(mkdtemp(directory));
    assert(!setenv("MC_PTX_OVERRIDE_DIR",directory,1));original_library_load=loader;
    unsigned char image[48]={0},bad[48],unmapped[48];
    uint32_t magic=0xba55ed50;uint16_t version=1,header=16;uint64_t size=32;
    memcpy(image,&magic,4);memcpy(image+4,&version,2);memcpy(image+6,&header,2);memcpy(image+8,&size,8);
    unsigned char before[48];memcpy(before,image,sizeof(image));
    const char *ptx=".version 8.0\n.target sm_80\n.address_size 64\n";
    files(directory,image,ptx,0);rc=CUDA_ERROR_NOT_FOUND;
    assert(load_library((CUlibrary *)(uintptr_t)0x1234,image,NULL,NULL,0,NULL,NULL,0)==rc);
    assert(real_calls==1 && !strcmp(last_code,ptx) && last_code!=(void *)image);
    const void *retained=last_code;rc=CUDA_ERROR_INVALID_VALUE;
    assert(load_library((CUlibrary *)(uintptr_t)0x1234,image,NULL,NULL,0,NULL,NULL,0)==rc);
    assert(real_calls==2 && last_code==retained && !memcmp(image,before,sizeof(image)));
    memcpy(bad,image,sizeof(bad));bad[20]=1;files(directory,bad,ptx,1);
    assert(load_library((CUlibrary *)(uintptr_t)0x1234,bad,NULL,NULL,0,NULL,NULL,0)==CUDA_ERROR_INVALID_PTX);
    assert(real_calls==2);
    memcpy(unmapped,image,sizeof(unmapped));unmapped[20]=2;
    assert(load_library((CUlibrary *)(uintptr_t)0x1234,unmapped,NULL,NULL,0,NULL,NULL,0)==rc);
    assert(real_calls==3 && last_code==unmapped);
    assert(load_library((CUlibrary *)(uintptr_t)0x1234,ptx,NULL,NULL,0,NULL,NULL,0)==rc);
    assert(real_calls==4 && last_code==ptx);
    puts("library override CPU checks passed: hashes/lifetime/input immutability/real errors/untouched modules");
    return 0;
}
