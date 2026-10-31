#define _GNU_SOURCE
#include <cuda.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <assert.h>
static _Atomic int stopped;static int ready=1,sync_calls,copy_calls;static CUresult read_rc;
static int mc_payload_function_ready(CUfunction f,const char *original,const char *replacement){assert(f==(CUfunction)123);assert(!strcmp(original,"e6639843179ebfd9c43d01a4b85d56202db9fd97de63fcb75b1f432f7300032f"));return ready&&!strcmp(replacement,"7b1af6193b9be16e0928e8a27bd6cfb48a672b2f68d09549b4d40bbc0000c489");}
static CUresult CUDAAPI sync_mock(CUstream stream){assert(stream==(CUstream)456);++sync_calls;return 0;}
static CUresult CUDAAPI copy_mock(void *out,CUdeviceptr ptr,size_t bytes){++copy_calls;if(read_rc)return read_rc;memcpy(out,(void*)(uintptr_t)ptr,bytes);return 0;}
static void *base_symbol(const char *name){if(!strcmp(name,"cuStreamSynchronize"))return sync_mock;if(!strcmp(name,"cuMemcpyDtoH_v2"))return copy_mock;abort();}
#define MC_FOREST_DEVICE_OBSERVER
#include "forest_metadata_observer.h"
int main(void){
 char sentinel[]="/tmp/mc-forest-observer-test-XXXXXX";int fd=mkstemp(sentinel);assert(fd>=0);close(fd);setenv("MC_TENSOR_SENTINEL",sentinel,1);setenv("MC_FOREST_AUDIT","1",1);
 int32_t table[900]={0};table[60]=1;table[667]=4;int parents[]={-1,0,0,1},path[]={0,1,3};for(int i=0;i<4;++i){table[181+i]=parents[i];table[61+i]=parents[i]<0?0:table[61+parents[i]]+1;table[301+i]=(1<<i)|(parents[i]<0?0:table[301+parents[i]]);}memcpy(table+421,path,sizeof(path));
 CUdeviceptr table_ptr=(uintptr_t)table;int rows=4,other=0,keep=3;uint64_t stride=60000,extra=0;void *verify[16]={0};verify[11]=&table_ptr;verify[12]=&rows;verify[13]=&other;verify[14]=&stride;verify[15]=&extra;
 const char *multi="_ZN12megacapybara7kernels46_GLOBAL__N__e3f59836_13_decode_ops_cu_da3d7e0c28deltanet_verify_multi_kernelILi4ELb0EEEvPKfS4_S4_S4_S4_S4_P6__halfPfS7_PhS8_PKiiimm";
 const char *commit="_ZN12megacapybara7kernels46_GLOBAL__N__e3f59836_13_decode_ops_cu_da3d7e0c22deltanet_commit_kernelEPKfS3_PfP6__halfPKiiiim";
 ready=0;assert(inspect_forest_metadata((CUfunction)123,multi,(CUstream)456,verify)&&!sync_calls);ready=1;
 assert(inspect_forest_metadata((CUfunction)123,multi,(CUstream)456,verify)&&!stopped&&forest_verify_events==1&&sync_calls==1&&copy_calls==6);
 void *p[9]={0};p[4]=&table_ptr;p[5]=&keep;p[6]=&rows;p[7]=&rows;p[8]=&stride;assert(inspect_forest_metadata((CUfunction)123,commit,(CUstream)456,p)&&!stopped&&forest_commit_events==1);
 table[666]=table[667]=-717;assert(inspect_forest_metadata((CUfunction)123,multi,(CUstream)456,verify)&&!stopped);assert(inspect_forest_metadata((CUfunction)123,commit,(CUstream)456,p)&&!stopped);table[666]=0;table[667]=4;
 rows=0;assert(inspect_forest_metadata((CUfunction)123,multi,(CUstream)456,verify)&&!stopped);rows=4;
 table[421+1]=2;assert(inspect_forest_metadata((CUfunction)123,commit,(CUstream)456,p)&&stopped);atomic_store(&stopped,0);memcpy(table+421,path,sizeof(path));
 read_rc=CUDA_ERROR_LAUNCH_FAILED;assert(inspect_forest_metadata((CUfunction)123,multi,(CUstream)456,verify)&&stopped);unlink(sentinel);
 puts("forest device observer CPU PASS: new exact provider hash, real sync/read results, fixed/packed rowcount, actual branch/path, badpath and readerror fail closed");
}
