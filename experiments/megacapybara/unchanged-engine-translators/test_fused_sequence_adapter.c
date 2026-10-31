#define _GNU_SOURCE
#include <cuda.h>
#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef CUresult (CUDAAPI *launch_t)(CUfunction,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,CUstream,void**,void**);
static const char *ready_hash;
static char selected[512];static int ready=1,calls,fail_at=-1;static void **native_params;
static int function_name(CUfunction f,char name[512]){(void)f;strcpy(name,selected);return 1;}
static int mc_payload_function_ready(CUfunction f,const char*a,const char*b){(void)f;(void)a;return ready&&(!ready_hash||!strcmp(b,ready_hash));}
static int mc_observer_may_inspect(CUstream stream){(void)stream;return 1;}
#include "fused_sequence_adapter.h"
static CUresult CUDAAPI record(CUfunction f,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,unsigned shared,CUstream stream,void **p,void **extra){
 assert(f==(CUfunction)0x1234&&gx==48&&gy==1&&gz==1&&bx==512&&by==1&&bz==1&&!shared&&stream==(CUstream)0x123456&&!extra);
 for(int i=0;i<7;++i)assert(p[i]==native_params[i]);
 assert(p[7]==native_params[9]&&p[8]==native_params[10]&&p[9]==native_params[11]);
 assert(*(int*)p[10]==calls&&p[11]==native_params[12]&&p[12]==native_params[14]&&p[13]==native_params[15]);
 return calls++==fail_at?CUDA_ERROR_LAUNCH_FAILED:CUDA_SUCCESS;
}
int main(void){
 setenv("MC_FUSED_SEQUENCE","1",1);CUdeviceptr pointers[12];for(int i=0;i<12;++i)pointers[i]=0x10000+i*0x100;pointers[7]=pointers[8]=0;
 int first=0,rows;uint64_t stride=0,offset=0;void *params[16];for(int i=0;i<12;++i)params[i]=&pointers[i];params[12]=&rows;params[13]=&first;params[14]=&stride;params[15]=&offset;native_params=params;
 int tested=0;for(int phase=0;phase<2;++phase){ready_hash=phase?MC_FUSED_FOREST16_REPLACEMENT_SHA:MC_FUSED_REPLACEMENT_SHA;for(int capacity=1;capacity<=16;capacity*=2){
 snprintf(selected,sizeof(selected),"_ZN12megacapybara7kernels46_GLOBAL__N__e3f59836_13_decode_ops_cu_da3d7e0c28deltanet_verify_chunk_kernelILi%dELb1EEEvPKfS4_S4_S4_S4_S4_P6__halfPfS7_PhS8_PKiiimm",capacity);
 for(rows=capacity/2+1;rows<=capacity;++rows){
 CUlaunchAttribute ignored_attribute={0};CUlaunchConfig cfg={capacity==16?96:192,1,1,capacity==16?512:256,1,1,0,(CUstream)0x123456,&ignored_attribute,0};CUresult rc;
 calls=0;assert(mc_fused_try(record,(CUfunction)0x1234,&cfg,params,NULL,&rc)&&rc==0&&calls==rows);++tested;
 offset=(uint64_t)rows*6144;calls=0;assert(mc_fused_try(record,(CUfunction)0x1234,&cfg,params,NULL,&rc)&&rc==0&&calls==rows);offset=0;
 fail_at=rows/2;calls=0;assert(mc_fused_try(record,(CUfunction)0x1234,&cfg,params,NULL,&rc)&&rc==CUDA_ERROR_LAUNCH_FAILED&&calls==fail_at+1);fail_at=-1;
 cfg.gridDimY=2;calls=0;assert(mc_fused_try(record,(CUfunction)0x1234,&cfg,params,NULL,&rc)&&rc==CUDA_ERROR_INVALID_VALUE&&!calls);cfg.gridDimY=1;
 cfg.numAttrs=1;assert(mc_fused_try(record,(CUfunction)0x1234,&cfg,params,NULL,&rc)&&rc==CUDA_ERROR_INVALID_VALUE);cfg.numAttrs=0;
 pointers[7]=1;assert(mc_fused_try(record,(CUfunction)0x1234,&cfg,params,NULL,&rc)&&rc==CUDA_ERROR_INVALID_VALUE);pointers[7]=0;
 ready=0;assert(!mc_fused_try(record,(CUfunction)0x1234,&cfg,params,NULL,&rc));ready=1;
 unsetenv("MC_FUSED_SEQUENCE");assert(mc_fused_try(record,(CUfunction)0x1234,&cfg,params,NULL,&rc)&&rc==CUDA_ERROR_INVALID_VALUE);setenv("MC_FUSED_SEQUENCE","1",1);
 }}}
 strcpy(selected,"arbitrary_other_kernel");CUresult rc;assert(!mc_fused_try(record,(CUfunction)0x1234,NULL,NULL,NULL,&rc));
 printf("fused adapter CPU contract passed: %d length/payload cases, five variants, exact argument/order/geometry, real first error, unsupported contracts rejected\n",tested);
}
