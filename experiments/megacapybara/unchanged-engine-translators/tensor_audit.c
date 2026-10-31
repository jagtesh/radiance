/* Diagnostic only: use the engine's own NO_PDL path, synchronize real small
 * GEMV launches after a sentinel appears, inspect output, never alter tensors
 * or turn failed CUDA calls into success. */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <link.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef CUresult (CUDAAPI *get_kernel_t)(CUkernel*,CUlibrary,const char*);
typedef CUresult (CUDAAPI *get_function_t)(CUfunction*,CUkernel);
typedef CUresult (CUDAAPI *launch_t)(CUfunction,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,CUstream,void**,void**);
typedef CUresult (CUDAAPI *launch_ex_t)(const CUlaunchConfig*,CUfunction,void**,void**);
static get_kernel_t real_get_kernel;
static get_function_t real_get_function;
static launch_t real_launch,real_launch_ptsz;
static launch_ex_t real_ex,real_ex_ptsz;
static launch_t direct_launch;
static _Thread_local unsigned diagnostic_depth __attribute__((tls_model("initial-exec")));
static struct { CUkernel kernel;CUfunction function;CUlibrary library;char name[512]; } symbols[4096];
static unsigned long long executed[4096];
static unsigned symbol_count;
static pthread_mutex_t symbol_lock=PTHREAD_MUTEX_INITIALIZER;
static _Atomic unsigned long long scans,nonfinite;
static _Atomic unsigned long long mapped_launches;
static _Atomic int stopped;
static void *base_symbol(const char *name);
static CUresult CUDAAPI get_kernel(CUkernel *out,CUlibrary library,const char *name) {
    CUresult rc=real_get_kernel(out,library,name);
    if (!rc && name) {
        CUfunction function=(CUfunction)*out;
        get_function_t convert=(get_function_t)base_symbol("cuKernelGetFunction");
        if (convert) {CUfunction actual;if (!convert(&actual,*out)) function=actual;}
        pthread_mutex_lock(&symbol_lock);
        if (symbol_count<4096) {
            unsigned i=symbol_count++;
            symbols[i].kernel=*out;symbols[i].function=function;symbols[i].library=library;
            snprintf(symbols[i].name,sizeof(symbols[i].name),"%s",name);
        }
        pthread_mutex_unlock(&symbol_lock);
        fprintf(stderr,"[MC_KERNEL_LOOKUP] rc=0 kernel=%p function=%p symbol=%s\n",(void*)*out,(void*)function,name);
    } else if (name) {
        fprintf(stderr,"[MC_KERNEL_LOOKUP] rc=%d symbol=%s\n",rc,name);
    }
    return rc;
}
static CUresult CUDAAPI get_function(CUfunction *out,CUkernel kernel) {
    CUresult rc=real_get_function(out,kernel);
    if (!rc) {
        pthread_mutex_lock(&symbol_lock);
        for (unsigned i=0;i<symbol_count;++i) if (symbols[i].kernel==kernel) symbols[i].function=*out;
        pthread_mutex_unlock(&symbol_lock);
    }
    return rc;
}
static int function_name(CUfunction function,char name[512]) {
    int found=0;
    pthread_mutex_lock(&symbol_lock);
    for (unsigned i=0;i<symbol_count;++i) if (symbols[i].function==function || symbols[i].kernel==(CUkernel)function) {
        memcpy(name,symbols[i].name,512);found=1;
        break;
    }
    pthread_mutex_unlock(&symbol_lock);return found;
}
static void record_execution(CUfunction function,const char *name) {
    unsigned long long count=0;
    pthread_mutex_lock(&symbol_lock);
    for(unsigned i=0;i<symbol_count;++i)if(symbols[i].function==function || symbols[i].kernel==(CUkernel)function){count=++executed[i];break;}
    pthread_mutex_unlock(&symbol_lock);
    if(count==1)fprintf(stderr,"[MC_KERNEL_EXEC] real_rc=0 function=%p symbol=%s\n",(void*)function,name);
}
static void *base_symbol(const char *name) {
#ifdef MC_TEST_BASE_SYMBOL
    return MC_TEST_BASE_SYMBOL(name);
#endif
    const char *path=getenv("MC_REAL_CUDA_LIB");if (!path || path[0]!='/') return NULL;
    void *handle=dlmopen(LM_ID_BASE,path,RTLD_NOLOAD|RTLD_NOW);
    if (!handle) return NULL;
    /* dlsym may return a previously audited wrapper, even from this namespace.
     * Resolve unversioned exports from the existing object's GNU hash
     * table instead. No second runtime is loaded, and no code bytes change. */
    struct link_map *map=NULL;
    if (dlinfo(handle,RTLD_DI_LINKMAP,&map) || !map) return NULL;
    const Elf64_Sym *symbols_=NULL;const char *strings=NULL;const uint32_t *gnu=NULL;
    for (const Elf64_Dyn *d=map->l_ld;d->d_tag!=DT_NULL;++d) {
        if (d->d_tag==DT_SYMTAB) symbols_=(const Elf64_Sym*)d->d_un.d_ptr;
        if (d->d_tag==DT_STRTAB) strings=(const char*)d->d_un.d_ptr;
        if (d->d_tag==DT_GNU_HASH) gnu=(const uint32_t*)d->d_un.d_ptr;
    }
    if (!symbols_ || !strings || !gnu || !gnu[0] || !gnu[2]) return NULL;
    uint32_t hash=5381;for (const unsigned char *s=(const unsigned char*)name;*s;++s) hash=hash*33+*s;
    const uint32_t *buckets=(const uint32_t*)((const Elf64_Xword*)(gnu+4)+gnu[2]);
    const uint32_t *chains=buckets+gnu[0];uint32_t index=buckets[hash%gnu[0]];
    if (index<gnu[1]) return NULL;
    for (unsigned checked=0;checked<1048576;++checked,++index) {
        uint32_t chain=chains[index-gnu[1]];
        if ((chain|1)==(hash|1) && !strcmp(strings+symbols_[index].st_name,name))
            return (void*)(map->l_addr+symbols_[index].st_value);
        if (chain&1) break;
    }
    return NULL;
}
static void dump_device(const char *directory,unsigned long long scan,const char *suffix,
                        CUdeviceptr address,size_t bytes,
                        CUresult (CUDAAPI *copy)(void*,CUdeviceptr,size_t)) {
    void *buffer=malloc(bytes);if (!buffer) return;
    CUresult rc=copy(buffer,address,bytes);
    if (!rc) {
        char path[4096];snprintf(path,sizeof(path),"%s/scan-%llu-%s.bin",directory,scan,suffix);
        FILE *out=fopen(path,"wb");if (out) {fwrite(buffer,1,bytes,out);fclose(out);}
    }
    free(buffer);
}
#include "producer_audit.h"
#include "proposal_audit.h"
static int mc_payload_function_ready(CUfunction,const char*,const char*);
#define MC_FOREST_DEVICE_OBSERVER
#include "forest_metadata_observer.h"
/* Successful submission during capture records a node; it does not execute
 * the kernel. Never synchronize or inspect its buffers in that state. */
static _Atomic unsigned long long capture_skips,capture_status_errors;
static int mc_observer_may_inspect(CUstream stream) {
    CUresult (CUDAAPI *query)(CUstream,CUstreamCaptureStatus*)=base_symbol("cuStreamIsCapturing");
    CUstreamCaptureStatus status=CU_STREAM_CAPTURE_STATUS_INVALIDATED;
    CUresult rc=query?query(stream,&status):CUDA_ERROR_NOT_SUPPORTED;
    if(rc){
        if(atomic_fetch_add(&capture_status_errors,1)<4)
            fprintf(stderr,"[MC_CAPTURE_OBSERVER] skip=query_error real_rc=%d stream=%p\n",rc,(void*)stream);
        return 0;
    }
    if(status!=CU_STREAM_CAPTURE_STATUS_NONE){
        if(atomic_fetch_add(&capture_skips,1)<4)
            fprintf(stderr,"[MC_CAPTURE_OBSERVER] skip=recording status=%d stream=%p\n",status,(void*)stream);
        return 0;
    }
    return 1;
}
static void inspect(CUfunction function,CUstream stream,void **params) {
    char name[512];if (!params || !function_name(function,name)) return;
    if(!mc_observer_may_inspect(stream))return;
    record_execution(function,name);
    if (inspect_proposal(name,stream,params))return;
    if (inspect_forest_metadata(function,name,stream,params))return;
    if (inspect_producer(name,stream,params)) return;
    if (!strstr(name,"14mx_gemv_kernel")) return;
    unsigned long long mapped=atomic_fetch_add(&mapped_launches,1)+1;
    if (mapped<=4) fprintf(stderr,"[MC_TENSOR_MAP] launch=%llu function=%p symbol=%s\n",mapped,(void*)function,name);
    const char *sentinel=getenv("MC_TENSOR_SENTINEL");
    if (!sentinel || atomic_load(&stopped) || access(sentinel,F_OK)) return;
    int shape[6];CUdeviceptr pointers[5];
    for (unsigned i=0;i<5;++i) memcpy(&pointers[i],params[i],sizeof(pointers[i]));
    for (unsigned i=0;i<6;++i) memcpy(&shape[i],params[i+5],sizeof(shape[i]));
    int rows=shape[0],N=shape[1],K=shape[2];
    if (rows<1 || rows>16 || N<1 || N>1048576 || K<32 || K>1048576 || K%32) return;
    CUresult (CUDAAPI *sync)(CUstream)=base_symbol("cuStreamSynchronize");
    CUresult (CUDAAPI *copy)(void*,CUdeviceptr,size_t)=base_symbol("cuMemcpyDtoH_v2");
    if (!sync || !copy) return;
    unsigned long long scan=atomic_fetch_add(&scans,1)+1;
    CUresult sync_rc=sync(stream);
    size_t count=(size_t)rows*N,bytes=count*sizeof(uint32_t);
    uint32_t *output=malloc(bytes);if (!output) return;
    CUresult copy_rc=sync_rc ? sync_rc : copy(output,pointers[4],bytes);
    size_t bad=0,first=count;uint32_t first_bits=0;
    if (!copy_rc) for (size_t i=0;i<count;++i) {
        if ((output[i]&0x7f800000u)==0x7f800000u) {
            if (!bad) {first=i;first_bits=output[i];}++bad;
        }
    }
    free(output);
    if (scan<=8 || bad || copy_rc) {
        char message[1024];int n=snprintf(message,sizeof(message),
            "[MC_TENSOR] scan=%llu symbol=%s rows=%d N=%d K=%d split=%d atomic=%d extra=%d sync_rc=%d copy_rc=%d nonfinite=%zu first=%zu bits=%08x\n",
            scan,name,rows,N,K,shape[3],shape[4],shape[5],sync_rc,copy_rc,bad,first,first_bits);
        if (n>0) {ssize_t written=write(2,message,(size_t)n<sizeof(message)?(size_t)n:sizeof(message)-1);(void)written;}
    }
    if (bad || copy_rc) {
        atomic_fetch_add(&nonfinite,bad);atomic_store(&stopped,1);
        const char *directory=getenv("MC_TENSOR_OUTPUT_DIR");
        if (directory && !copy_rc) {
            dump_device(directory,scan,"output-f32",pointers[4],bytes,copy);
            dump_device(directory,scan,"x-fp8",pointers[2],(size_t)rows*K,copy);
            dump_device(directory,scan,"x-scale-ue8m0",pointers[3],(size_t)rows*K/32,copy);
            /* Exact native matrix packing groups16 output rows. Capture the
             * first bad row's whole K group for an independent dense dot. */
            unsigned format=0;const char *tag=strstr(name,"8MxFormatE");
            if (tag) format=(unsigned)strtoul(tag+10,NULL,10);
            if (format>=1 && format<=4 && first<count && N%16==0) {
                size_t group=(first%(size_t)N)/16;
                size_t weight_bytes=format==1?8*(size_t)K:
                    (format==2 || format==3)?12*(size_t)K:16*(size_t)K;
                size_t scale_bytes=16*(size_t)K/32;
                dump_device(directory,scan,"weight-rowgroup",pointers[0]+group*weight_bytes,weight_bytes,copy);
                dump_device(directory,scan,"weight-scale-rowgroup",pointers[1]+group*scale_bytes,scale_bytes,copy);
            }
            char marker[4096];snprintf(marker,sizeof(marker),"%s/scan-%llu-capture-complete",directory,scan);
            FILE *complete=fopen(marker,"w");if(complete){fputs("complete\n",complete);fclose(complete);}
        }
    }
}
static int mc_payload_function_ready(CUfunction,const char*,const char*);
#include "fused_sequence_adapter.h"
#include "attention_resource_adapter.h"
#include "copy2d_one_row_adapter.h"
typedef CUresult(CUDAAPI *function_attr_t)(CUfunction,CUfunction_attribute,int);
typedef CUresult(CUDAAPI *kernel_attr_t)(CUfunction_attribute,int,CUkernel,CUdevice);
static function_attr_t real_function_attr;static kernel_attr_t real_kernel_attr;
static CUresult CUDAAPI set_function_attr(CUfunction f,CUfunction_attribute attr,int value){
    unsigned bytes=(unsigned)value;
    if(attr==CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES && mc_attn_shared(f,&bytes)<0)return CUDA_ERROR_INVALID_VALUE;
    CUresult rc=real_function_attr(f,attr,(int)bytes);
    if(rc){char name[512]="unmapped";function_name(f,name);fprintf(stderr,"[MC_ATTRIBUTE_ERROR] api=function attr=%d value=%d real_rc=%d symbol=%s\n",attr,(int)bytes,rc,name);}
    return rc;
}
static CUresult CUDAAPI set_kernel_attr(CUfunction_attribute attr,int value,CUkernel kernel,CUdevice dev){
    unsigned bytes=(unsigned)value;int selected=0;
    if(attr==CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)selected=mc_attn_shared((CUfunction)kernel,&bytes);
    if(selected<0)return CUDA_ERROR_INVALID_VALUE;
    CUresult rc=real_kernel_attr(attr,(int)bytes,kernel,dev);
    if(rc){char name[512]="unmapped";function_name((CUfunction)kernel,name);fprintf(stderr,"[MC_ATTRIBUTE_ERROR] api=kernel attr=%d value=%d device=%d real_rc=%d symbol=%s\n",attr,(int)bytes,dev,rc,name);}
    /* This release rejects the CUkernel attribute API even though its real
     * device-specific CUfunction setter accepts the same legal request.
     * Resolve the actual function and propagate the real setter's result. */
    if(rc==CUDA_ERROR_INVALID_VALUE && selected==1 && dev==0){
        get_function_t convert=(get_function_t)base_symbol("cuKernelGetFunction");
        function_attr_t set=(function_attr_t)base_symbol("cuFuncSetAttribute");
        CUfunction function=NULL;CUresult convert_rc=convert?convert(&function,kernel):CUDA_ERROR_NOT_SUPPORTED;
        if(!convert_rc && set){CUresult actual=set(function,attr,(int)bytes);
            fprintf(stderr,"[MC_ATTN_ATTRIBUTE] original_kernel_rc=%d canonical_function_rc=%d bytes=%u device=%d\n",rc,actual,bytes,dev);return actual;}
    }
    return rc;
}
#ifdef MC_NATIVE_GEMV_HOOK
#include "native_gemv_adapter.h"
#else
#define mc_native_try(f,c,p,e,r) 0
#endif
static CUresult launch_common(launch_t launch,CUfunction f,unsigned gx,unsigned gy,unsigned gz,
                             unsigned bx,unsigned by,unsigned bz,unsigned shared,CUstream stream,
                             void **params,void **extra) {
    /* ZLUDA's _ptsz ordinary API is also unsupported. CUDA's explicit streams
     * have identical ordering in both APIs. Preserve every default sentinel. */
    launch_t selected=launch;
    if ((uintptr_t)stream>2) {
        if (!direct_launch) direct_launch=(launch_t)base_symbol("cuLaunchKernel");
        if (direct_launch) selected=direct_launch;
    }
    ++diagnostic_depth;
    CUlaunchConfig config={gx,gy,gz,bx,by,bz,shared,stream,NULL,0};
    if(mc_attn_shared(f,&config.sharedMemBytes)<0){--diagnostic_depth;return CUDA_ERROR_INVALID_VALUE;}
    shared=config.sharedMemBytes;
    CUresult rc;
    if(!mc_native_try(f,&config,params,extra,&rc) && !mc_fused_try(selected,f,&config,params,extra,&rc))rc=selected(f,gx,gy,gz,bx,by,bz,shared,stream,params,extra);
    --diagnostic_depth;
    if (rc && !diagnostic_depth) {char name[512]="unmapped";function_name(f,name);fprintf(stderr,"[MC_LAUNCH_ERROR] api=ordinary rc=%d function=%p symbol=%s\n",rc,(void*)f,name);}
    if (!rc && !diagnostic_depth) inspect(f,stream,params);
    return rc;
}
#define LAUNCH_ARGS CUfunction f,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,unsigned shared,CUstream stream,void **params,void **extra
#define LAUNCH_VALUES f,gx,gy,gz,bx,by,bz,shared,stream,params,extra
static CUresult CUDAAPI launch(LAUNCH_ARGS) {return launch_common(real_launch,LAUNCH_VALUES);}
static CUresult CUDAAPI launch_ptsz(LAUNCH_ARGS) {return launch_common(real_launch_ptsz,LAUNCH_VALUES);}
static CUresult extended_common(launch_ex_t original,const CUlaunchConfig *config,
                               CUfunction function,void **params,void **extra) {
    ++diagnostic_depth;
    CUlaunchConfig adapted;
    if(config){adapted=*config;int selected=mc_attn_shared(function,&adapted.sharedMemBytes);if(selected<0){--diagnostic_depth;return CUDA_ERROR_INVALID_VALUE;}if(selected)config=&adapted;}
    if(!direct_launch)direct_launch=(launch_t)base_symbol("cuLaunchKernel");
    CUresult rc;
    if(!mc_native_try(function,config,params,extra,&rc) && !mc_fused_try(direct_launch,function,config,params,extra,&rc))rc=original(config,function,params,extra);
    --diagnostic_depth;
    if (rc && !diagnostic_depth) {char name[512]="unmapped";function_name(function,name);fprintf(stderr,"[MC_LAUNCH_ERROR] api=extended rc=%d function=%p attrs=%u symbol=%s\n",rc,(void*)function,config?config->numAttrs:0,name);}
    if (!rc && config && !diagnostic_depth) inspect(function,config->hStream,params);
    return rc;
}
static CUresult CUDAAPI extended(const CUlaunchConfig *config,CUfunction function,void **params,void **extra) {
    return extended_common(real_ex,config,function,params,extra);
}
static CUresult CUDAAPI extended_ptsz(const CUlaunchConfig *config,CUfunction function,void **params,void **extra) {
    return extended_common(real_ex_ptsz,config,function,params,extra);
}
static uintptr_t tensor_replace(const char *name,uintptr_t address) {
#define WRAP(symbol,real,wrapper,type) if (!strcmp(name,symbol)) {if(address!=(uintptr_t)wrapper)real=(type)address;return(uintptr_t)wrapper;}
    WRAP("cuMemcpy2DAsync_v2",real_copy2d,mc_copy2d,copy2d_async_t)
    WRAP("cuMemcpy2DAsync_v2_ptsz",real_copy2d_ptsz,mc_copy2d_ptsz,copy2d_async_t)
    WRAP("cuFuncSetAttribute",real_function_attr,set_function_attr,function_attr_t)
    WRAP("cuKernelSetAttribute",real_kernel_attr,set_kernel_attr,kernel_attr_t)
    WRAP("cuLibraryGetKernel",real_get_kernel,get_kernel,get_kernel_t)
    WRAP("cuKernelGetFunction",real_get_function,get_function,get_function_t)
    WRAP("cuLaunchKernel",real_launch,launch,launch_t)
    WRAP("cuLaunchKernel_ptsz",real_launch_ptsz,launch_ptsz,launch_t)
    WRAP("cuLaunchKernelEx",real_ex,extended,launch_ex_t)
    WRAP("cuLaunchKernelEx_ptsz",real_ex_ptsz,extended_ptsz,launch_ex_t)
#undef WRAP
    return address;
}
#define MC_TENSOR_REPLACE(symbol,address) tensor_replace(symbol,address)
#define MC_NATIVE_NO_PDL
#include "library_override_audit.c"
static int mc_payload_function_ready(CUfunction function,const char *original,const char *replacement) {
    CUlibrary library=NULL;
    pthread_mutex_lock(&symbol_lock);
    for(unsigned i=0;i<symbol_count;++i)if(symbols[i].function==function || symbols[i].kernel==(CUkernel)function){library=symbols[i].library;break;}
    pthread_mutex_unlock(&symbol_lock);
    if(!library)return 0;
    int ready=0;pthread_mutex_lock(&image_lock);
    for(unsigned i=0;i<image_count;++i)if(images[i].loaded_library==library && images[i].loaded_ok && !images[i].invalid &&
        !strcmp(images[i].original_hash,original)&&!strcmp(images[i].replacement_hash,replacement)){ready=1;break;}
    pthread_mutex_unlock(&image_lock);return ready;
}
__attribute__((destructor)) static void report_tensor_scans(void) {
#ifdef MC_NATIVE_GEMV_HOOK
    fprintf(stderr,"[MC_NATIVE_GEMV] total_calls=%llu\n",atomic_load(&mc_native_calls));
#endif
    fprintf(stderr,"[MC_FUSED_SEQUENCE] sequences=%llu tokens=%llu\n",atomic_load(&fused_sequences),atomic_load(&fused_tokens));
    fprintf(stderr,"[MC_TENSOR] scans=%llu nonfinite=%llu symbols=%u\n",atomic_load(&scans),atomic_load(&nonfinite),symbol_count);
    fprintf(stderr,"[MC_CAPTURE_OBSERVER] recording_skips=%llu query_errors=%llu\n",atomic_load(&capture_skips),atomic_load(&capture_status_errors));
    fprintf(stderr,"[MC_PROPOSAL] nonbypass_walks=%llu bypasses=%llu first_sequence_only=1\n",atomic_load(&proposal_walks),atomic_load(&proposal_bypasses));
}
