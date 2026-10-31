/* Explicit native short-prefill replacement. Requires hash-matched PTX bodies
 * cloned from the original fused kernel and exactly recovered native ABI.
 * No unsupported launches are ignored; first real error stops the sequence. */
#include "fused_sequence_payload.h"
/* Independently whole-module tested capacity16 Q/K padding repair; all fused bodies unchanged. */
#define MC_FUSED_FOREST16_REPLACEMENT_SHA "7b1af6193b9be16e0928e8a27bd6cfb48a672b2f68d09549b4d40bbc0000c489"

static _Atomic unsigned long long fused_sequences,fused_tokens,fused_contracts;
static int mc_fused_capacity(const char *name) {
    static const char prefix[]="_ZN12megacapybara7kernels46_GLOBAL__N__e3f59836_13_decode_ops_cu_da3d7e0c28deltanet_verify_chunk_kernelILi";
    static const char suffix[]="ELb1EEEvPKfS4_S4_S4_S4_S4_P6__halfPfS7_PhS8_PKiiimm";
    if (strncmp(name,prefix,sizeof(prefix)-1)) return 0;
    const char *s=name+sizeof(prefix)-1;unsigned n=0;
    while(*s>='0'&&*s<='9'){n=n*10+(*s++-'0');if(n>16)return 0;}
    return !strcmp(s,suffix)&&(n==1||n==2||n==4||n==8||n==16)?(int)n:0;
}
static int mc_fused_try(launch_t original,CUfunction f,const CUlaunchConfig *config,
                        void **params,void **extra,CUresult *result) {
    char name[512];if(!function_name(f,name))return 0;
    int capacity=mc_fused_capacity(name);if(!capacity)return 0;
    if(!mc_payload_function_ready(f,MC_FUSED_ORIGINAL_SHA,MC_FUSED_REPLACEMENT_SHA)&&
       !mc_payload_function_ready(f,MC_FUSED_ORIGINAL_SHA,MC_FUSED_FOREST16_REPLACEMENT_SHA))return 0;
    *result=CUDA_ERROR_INVALID_VALUE;
    const char *enabled=getenv("MC_FUSED_SEQUENCE");
    if(!enabled||strcmp(enabled,"1")||!config||!params||extra||!original ||
        (uintptr_t)config->hStream<=2 || config->numAttrs ||
        config->gridDimX!=(capacity==16?96u:192u)||config->gridDimY!=1||config->gridDimZ!=1||
        config->blockDimX!=(capacity==16?512u:256u)||config->blockDimY!=1||config->blockDimZ!=1||
        config->sharedMemBytes)goto reject;
    CUdeviceptr p[12];int first,rows;uint64_t stride,extra_offset;
    for(unsigned i=0;i<16;++i)if(!params[i])goto reject;
    for(unsigned i=0;i<12;++i)memcpy(&p[i],params[i],8);
    memcpy(&rows,params[12],4);memcpy(&first,params[13],4);
    memcpy(&stride,params[14],8);memcpy(&extra_offset,params[15],8);
    unsigned nulls=0;for(unsigned i=0;i<12;++i)if(!p[i])nulls|=1u<<i;
    if(atomic_fetch_add(&fused_contracts,1)<4)fprintf(stderr,"[MC_FUSED_CONTRACT] param12_rows=%d param13_first=%d stride=%llu extra=%llu null_bitmap=0x%x attrs_count=%u attrs_ptr=%p\n",rows,first,(unsigned long long)stride,(unsigned long long)extra_offset,nulls,config->numAttrs,(void*)config->attrs);
    if(first||stride||p[7]||p[8]||rows<1||rows>capacity ||
        (capacity>1&&rows<=capacity/2)||
        (extra_offset && extra_offset!=(uint64_t)rows*6144))goto reject;
    for(unsigned i=0;i<12;++i)if(i!=7&&i!=8&&!p[i])goto reject;
    void *mapped[14];for(unsigned i=0;i<7;++i)mapped[i]=params[i];
    mapped[7]=params[9];mapped[8]=params[10];mapped[9]=params[11];
    int count_execution=mc_observer_may_inspect(config->hStream);
    int token=0;mapped[10]=&token;mapped[11]=params[12];mapped[12]=params[14];mapped[13]=params[15];
    for(token=0;token<rows;++token){
        *result=original(f,48,1,1,512,1,1,0,config->hStream,mapped,NULL);
        if(*result){fprintf(stderr,"[MC_FUSED_SEQUENCE] real_rc=%d token=%d rows=%d symbol=%s\n",*result,token,rows,name);return 1;}
        if(count_execution)atomic_fetch_add(&fused_tokens,1);
    }
    if(!count_execution)return 1;
    unsigned long long count=atomic_fetch_add(&fused_sequences,1)+1;
    if(count<=4)fprintf(stderr,"[MC_FUSED_SEQUENCE] real_rc=0 count=%llu rows=%d capacity=%d tokens=%d grid=48,1,1 block=512,1,1 shared=0 symbol=%s\n",count,rows,capacity,rows,name);
    return 1;
reject:
    fprintf(stderr,"[MC_FUSED_SEQUENCE] rejected=unsupported_contract grid=%u,%u,%u block=%u,%u,%u shared=%u attrs_count=%u attrs_ptr=%p stream=%p symbol=%s\n",
        config?config->gridDimX:0,config?config->gridDimY:0,config?config->gridDimZ:0,config?config->blockDimX:0,config?config->blockDimY:0,config?config->blockDimZ:0,
        config?config->sharedMemBytes:0,config?config->numAttrs:0,config?(void*)config->attrs:NULL,config?(void*)config->hStream:NULL,name);return 1;
}
