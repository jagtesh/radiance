/* Hash-selected attention00 rowpadding compaction: both host resource requests
 * must match the independently tested 67584->65536-byte layout transformation. */
#include "attention_resource_payload.h"
static const char mc_attn_name[]="_ZN12megacapybara7kernels48_GLOBAL__N__560de44d_15_attn_prefill_cu_c43bcc4218attn_verify_kernelILi0ELi0EEEvPKfPKvPKhS6_S8_PKiiiiPfim";
static _Atomic unsigned long long attn_resources;
static int mc_attn_selected(CUfunction f){char name[512];return function_name(f,name)&&!strcmp(name,mc_attn_name)&&mc_payload_function_ready(f,MC_ATTN_ORIGINAL_SHA,MC_ATTN_REPLACEMENT_SHA);}
static int mc_attn_shared(CUfunction f,unsigned *bytes){
 if(!mc_attn_selected(f))return 0;
 const char *enabled=getenv("MC_ATTN_COMPACT_LDS");
 if(!enabled||strcmp(enabled,"1")||*bytes!=67584)return -1;
 *bytes=65536;unsigned long long n=atomic_fetch_add(&attn_resources,1)+1;
 if(n<=4)fprintf(stderr,"[MC_ATTN_RESOURCE] request=%llu original_bytes=67584 replacement_bytes=65536 symbol=%s\n",n,mc_attn_name);
 return 1;
}
