/* Explicit transformed-PTX compatibility experiment. Original engine bytes
 * stay unchanged; only a hash-selected CUDA library image is substituted.
 * Replacement files require SHA256 sidecars; real load errors propagate. */
#define _GNU_SOURCE
#include <cuda.h>
#include <openssl/sha.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef CUresult (CUDAAPI *library_load_t)(CUlibrary *, const void *, CUjit_option *,
                                          void **, unsigned, CUlibraryOption *, void **, unsigned);
static library_load_t original_library_load;
static pthread_mutex_t image_lock = PTHREAD_MUTEX_INITIALIZER;
struct image_entry {
    const void *image;
    char original_hash[65], replacement_hash[65];
    char *replacement;
    size_t original_bytes, replacement_bytes;
    int invalid;
    CUlibrary loaded_library;
    int loaded_ok;
};
static struct image_entry images[32];
static unsigned image_count;

static void digest_hex(const void *data, size_t bytes, char hex[65]) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    /* SHA256() uses EVP provider discovery in OpenSSL 3. Loading providers
     * from an LD_AUDIT namespace crashed in native startup. The direct
     * primitives have no provider lookup and compute the identical SHA256. */
    SHA256_CTX context;
    SHA256_Init(&context);
    SHA256_Update(&context, data, bytes);
    SHA256_Final(digest, &context);
    static const char digits[]="0123456789abcdef";
    for (unsigned i=0;i<SHA256_DIGEST_LENGTH;++i) {
        hex[2*i]=digits[digest[i]>>4]; hex[2*i+1]=digits[digest[i]&15];
    }
    hex[64]=0;
}
static int image_span(const void *code, const void **start, size_t *bytes) {
    const unsigned char *p=code;
    if (!p) return 0;
    for (unsigned depth=0;depth<2;++depth) {
        uint32_t magic; memcpy(&magic,p,sizeof(magic));
        if (magic==0x466243b1) { memcpy(&p,p+8,sizeof(p)); if (!p) return 0; continue; }
        if (magic==0xba55ed50) {
            uint16_t header; uint64_t size;
            memcpy(&header,p+6,sizeof(header));memcpy(&size,p+8,sizeof(size));
            if (header<16 || header>4096 || size>128*1024*1024) return 0;
            *start=p;*bytes=header+(size_t)size;return 1;
        }
        return 0;
    }
    return 0;
}
static struct image_entry *lookup_image(const void *code) {
    const void *start;size_t bytes;
    if (!image_span(code,&start,&bytes)) return NULL;
    pthread_mutex_lock(&image_lock);
    for (unsigned i=0;i<image_count;++i) {
        if (images[i].image==start) { pthread_mutex_unlock(&image_lock);return &images[i]; }
    }
    if (image_count==32) { pthread_mutex_unlock(&image_lock);return NULL; }
    struct image_entry *entry=&images[image_count++];
    entry->image=start;entry->original_bytes=bytes;
    digest_hex(start,bytes,entry->original_hash);
    const char *directory=getenv("MC_PTX_OVERRIDE_DIR");
    if (directory) {
        char path[4096], sidecar[4104], expected[65]={0};
        int n=snprintf(path,sizeof(path),"%s/%s.ptx",directory,entry->original_hash);
        if (n>0 && (size_t)n<sizeof(path)) {
            FILE *source=fopen(path,"rb");
            if (source) {
                snprintf(sidecar,sizeof(sidecar),"%s.sha256",path);
                FILE *hash=fopen(sidecar,"r");
                if (!hash || fscanf(hash,"%64[0-9a-f]",expected)!=1 || strlen(expected)!=64)
                    entry->invalid=1;
                if (hash) fclose(hash);
                if (fseek(source,0,SEEK_END)) entry->invalid=1;
                long length=ftell(source);
                if (length<=0 || length>256*1024*1024 || fseek(source,0,SEEK_SET)) entry->invalid=1;
                if (!entry->invalid) {
                    entry->replacement=malloc((size_t)length+1);
                    if (!entry->replacement) entry->invalid=1;
                    else if (fread(entry->replacement,1,(size_t)length,source)!=(size_t)length)
                        entry->invalid=1;
                    else {
                        entry->replacement[length]=0;entry->replacement_bytes=(size_t)length;
                        digest_hex(entry->replacement,(size_t)length,entry->replacement_hash);
                        if (strcmp(expected,entry->replacement_hash)) entry->invalid=1;
                    }
                }
                fclose(source);
            }
        } else entry->invalid=1;
    }
    /* Keep replacement storage until process exit: CUDA's preserved-binary
     * option and lazy library loading may retain the pointer after load. */
    char message[512];
    int n=snprintf(message,sizeof(message),
        "[MC_PTX_OVERRIDE] original_sha256=%s bytes=%zu replacement_sha256=%s replacement_bytes=%zu invalid=%d\n",
        entry->original_hash,bytes,entry->replacement ? entry->replacement_hash : "none",
        entry->replacement_bytes,entry->invalid);
    if (n>0) { ssize_t result=write(2,message,(size_t)n<sizeof(message)?(size_t)n:sizeof(message)-1);(void)result; }
    pthread_mutex_unlock(&image_lock);return entry;
}
static CUresult CUDAAPI load_library(CUlibrary *library, const void *code, CUjit_option *jit,
                                     void **jit_values, unsigned n_jit, CUlibraryOption *options,
                                     void **values, unsigned n_options) {
    struct image_entry *entry=lookup_image(code);
    if (entry && entry->invalid) return CUDA_ERROR_INVALID_PTX;
    const void *selected=entry && entry->replacement ? entry->replacement : code;
    CUresult rc=original_library_load(library,selected,jit,jit_values,n_jit,options,values,n_options);
    if(entry&&!rc){pthread_mutex_lock(&image_lock);entry->loaded_library=*library;entry->loaded_ok=1;pthread_mutex_unlock(&image_lock);}
    return rc;
}
static uintptr_t replace_library(const char *name, uintptr_t address) {
    if (!strcmp(name,"cuLibraryLoadData")) {
        if (address==(uintptr_t)load_library) return address;
        original_library_load=(library_load_t)address;return (uintptr_t)load_library;
    }
#ifdef MC_TENSOR_REPLACE
    return MC_TENSOR_REPLACE(name,address);
#else
    return address;
#endif
}
#ifdef MC_NATIVE_NO_PDL
/* Separate experiment: let the engine's own NO_PDL flag choose launches. */
#define MC_EXTRA_REPLACE(symbol,address) replace_library(symbol,address)
#include "identity_audit.c"
#else
#define MC_LIBRARY_REPLACE(symbol,address) replace_library(symbol,address)
#include "launch_compat_audit.c"
#endif
