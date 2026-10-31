/* CPU contract test for disconnected replay-observer prototype. */
#define _GNU_SOURCE
#include <cuda.h>
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned diagnostic_depth,inspected,capture_checked;static int capture_none=1;static CUresult result;static CUdeviceptr expected[12];
static int mc_observer_may_inspect(CUstream stream){assert(stream==(CUstream)9);++capture_checked;return capture_none;}
static int inspect_proposal(const char *name,CUstream stream,void **params){assert(strstr(name,"20selector_walk_kernel"));assert(stream==(CUstream)9&&diagnostic_depth);for(unsigned i=0;i<12;++i)assert(*(CUdeviceptr*)params[i]==expected[i]);++inspected;return 1;}
#include "graph_proposal_observer.h"
static CUresult CUDAAPI end_mock(CUstream stream,CUgraph *out){assert(stream==(CUstream)9);*out=(CUgraph)10;return result;}
static CUresult CUDAAPI instantiate_mock(CUgraphExec *out,CUgraph graph,unsigned long long flags){assert(graph==(CUgraph)10&&!flags);*out=(CUgraphExec)11;return result;}
static CUresult CUDAAPI launch_mock(CUgraphExec exec,CUstream stream){assert(exec==(CUgraphExec)11&&stream==(CUstream)9);return result;}
static CUresult CUDAAPI destroy_mock(CUgraph graph){assert(graph==(CUgraph)10);return result;}
static CUresult CUDAAPI exec_destroy_mock(CUgraphExec exec){assert(exec==(CUgraphExec)11);return result;}
int main(void){
 setenv("MC_GRAPH_PROPOSAL","1",1);real_graph_end=end_mock;real_graph_instantiate=instantiate_mock;real_graph_launch=launch_mock;real_graph_destroy=destroy_mock;real_graph_exec_destroy=exec_destroy_mock;
 void *args[12];for(unsigned i=0;i<12;++i){expected[i]=100+i;args[i]=expected+i;}
 mc_graph_proposal_record("20selector_walk_kernel",(CUstream)9,args);assert(!inspected&&!capture_checked);CUgraph graph;assert(!mc_graph_end((CUstream)9,&graph));CUgraphExec exec;assert(!mc_graph_instantiate(&exec,graph,0));assert(!mc_graph_destroy(graph));assert(!inspected);assert(!mc_graph_launch(exec,(CUstream)9));assert(inspected==1&&capture_checked==1);
 result=CUDA_ERROR_LAUNCH_FAILED;assert(mc_graph_launch(exec,(CUstream)9)==result&&inspected==1&&capture_checked==1);result=0;capture_none=0;assert(!mc_graph_launch(exec,(CUstream)9)&&inspected==1&&capture_checked==2);capture_none=1;assert(!mc_graph_exec_destroy(exec));assert(!mc_graph_launch(exec,(CUstream)9)&&inspected==1);
 mc_graph_proposal_record("20selector_walk_kernel",(CUstream)9,args);mc_graph_proposal_record("20selector_walk_kernel",(CUstream)9,args);assert(!mc_graph_end((CUstream)9,&graph));assert(!mc_graph_instantiate(&exec,graph,0));assert(!mc_graph_launch(exec,(CUstream)9)&&inspected==1);
 puts("staged replay observer CPU PASS: capture never inspects, exact argument snapshot, successful real replay only, captureNONE, error preserved, graph destruction retains executable, executable destruction invalidates, duplicate walk fails closed");
}
