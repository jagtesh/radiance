/* Staged opt-in diagnostic, NOT connected to the active v23 runtime.
 * Capture snapshots arguments, never tensor data; replay reads only after a
 * real successful launch on a stream whose actual capture state is NONE.
 * All graph mutations must invalidate mappings before this can be activated.
 */
typedef CUresult(CUDAAPI *graph_end_t)(CUstream,CUgraph*);
typedef CUresult(CUDAAPI *graph_instantiate_t)(CUgraphExec*,CUgraph,unsigned long long);
typedef CUresult(CUDAAPI *graph_launch_t)(CUgraphExec,CUstream);
typedef CUresult(CUDAAPI *graph_destroy_t)(CUgraph);
typedef CUresult(CUDAAPI *graph_exec_destroy_t)(CUgraphExec);
static graph_end_t real_graph_end,real_graph_end_ptsz;
static graph_instantiate_t real_graph_instantiate;
static graph_launch_t real_graph_launch,real_graph_launch_ptsz;
static graph_destroy_t real_graph_destroy;
static graph_exec_destroy_t real_graph_exec_destroy;
struct mc_graph_proposal {CUstream stream;CUgraph graph;CUgraphExec exec;CUdeviceptr p[12];char name[512];int live,recording,invalid;};
static struct mc_graph_proposal graph_proposals[128];
static pthread_mutex_t graph_proposal_lock=PTHREAD_MUTEX_INITIALIZER;
static unsigned long long graph_proposal_replays;
static int mc_graph_proposal_enabled(void){const char *v=getenv("MC_GRAPH_PROPOSAL");return v&&!strcmp(v,"1");}
static void mc_graph_proposal_record(const char *name,CUstream stream,void **params){
 if(!mc_graph_proposal_enabled()||!strstr(name,"20selector_walk_kernel")||!params)return;
 pthread_mutex_lock(&graph_proposal_lock);struct mc_graph_proposal *selected=NULL;
 for(unsigned i=0;i<128;++i)if(graph_proposals[i].live&&graph_proposals[i].recording&&graph_proposals[i].stream==stream){graph_proposals[i].invalid=1;goto done;}
 for(unsigned i=0;i<128;++i)if(!graph_proposals[i].live){selected=graph_proposals+i;break;}
 if(selected){memset(selected,0,sizeof(*selected));selected->live=selected->recording=1;selected->stream=stream;snprintf(selected->name,sizeof(selected->name),"%s",name);for(unsigned i=0;i<12;++i){if(!params[i]){selected->invalid=1;break;}memcpy(&selected->p[i],params[i],sizeof(CUdeviceptr));}}
 done:pthread_mutex_unlock(&graph_proposal_lock);
}
static CUresult mc_graph_end_common(graph_end_t original,CUstream stream,CUgraph *graph){
 CUresult rc=original(stream,graph);pthread_mutex_lock(&graph_proposal_lock);
 for(unsigned i=0;i<128;++i){struct mc_graph_proposal *p=graph_proposals+i;if(p->live&&p->recording&&p->stream==stream){p->recording=0;if(!rc&&graph)p->graph=*graph;else p->live=0;}}
 pthread_mutex_unlock(&graph_proposal_lock);return rc;
}
static CUresult CUDAAPI mc_graph_end(CUstream stream,CUgraph *graph){return mc_graph_end_common(real_graph_end,stream,graph);}
static CUresult CUDAAPI mc_graph_end_ptsz(CUstream stream,CUgraph *graph){return mc_graph_end_common(real_graph_end_ptsz,stream,graph);}
static CUresult CUDAAPI mc_graph_instantiate(CUgraphExec *exec,CUgraph graph,unsigned long long flags){
 CUresult rc=real_graph_instantiate(exec,graph,flags);if(rc)return rc;pthread_mutex_lock(&graph_proposal_lock);
 for(unsigned i=0;i<128;++i){struct mc_graph_proposal *p=graph_proposals+i;if(p->live&&!p->invalid&&p->graph==graph&&!p->exec){p->exec=*exec;break;}}
 pthread_mutex_unlock(&graph_proposal_lock);return rc;
}
static CUresult mc_graph_launch_common(graph_launch_t original,CUgraphExec exec,CUstream stream){
 CUresult rc=original(exec,stream);if(rc||diagnostic_depth||!mc_graph_proposal_enabled())return rc;
 struct mc_graph_proposal saved={0};pthread_mutex_lock(&graph_proposal_lock);
 for(unsigned i=0;i<128;++i)if(graph_proposals[i].live&&!graph_proposals[i].invalid&&graph_proposals[i].exec==exec){saved=graph_proposals[i];break;}
 pthread_mutex_unlock(&graph_proposal_lock);
 if(saved.live&&mc_observer_may_inspect(stream)){
  void *params[12];for(unsigned i=0;i<12;++i)params[i]=saved.p+i;
  ++diagnostic_depth;inspect_proposal(saved.name,stream,params);--diagnostic_depth;
  fprintf(stderr,"[MC_GRAPH_PROPOSAL] successful_real_replay=%llu exec=%p capture_none=1 original_rc=0\n",++graph_proposal_replays,(void*)exec);
 }
 return rc;
}
static CUresult CUDAAPI mc_graph_launch(CUgraphExec exec,CUstream stream){return mc_graph_launch_common(real_graph_launch,exec,stream);}
static CUresult CUDAAPI mc_graph_launch_ptsz(CUgraphExec exec,CUstream stream){return mc_graph_launch_common(real_graph_launch_ptsz,exec,stream);}
static CUresult CUDAAPI mc_graph_destroy(CUgraph graph){CUresult rc=real_graph_destroy(graph);if(!rc){pthread_mutex_lock(&graph_proposal_lock);for(unsigned i=0;i<128;++i)if(graph_proposals[i].live&&graph_proposals[i].graph==graph){graph_proposals[i].graph=NULL;if(!graph_proposals[i].exec)graph_proposals[i].live=0;}pthread_mutex_unlock(&graph_proposal_lock);}return rc;}
static CUresult CUDAAPI mc_graph_exec_destroy(CUgraphExec exec){CUresult rc=real_graph_exec_destroy(exec);if(!rc){pthread_mutex_lock(&graph_proposal_lock);for(unsigned i=0;i<128;++i)if(graph_proposals[i].live&&graph_proposals[i].exec==exec)graph_proposals[i].live=0;pthread_mutex_unlock(&graph_proposal_lock);}return rc;}
