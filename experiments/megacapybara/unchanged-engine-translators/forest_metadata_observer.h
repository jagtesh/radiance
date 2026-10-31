/* Staged first-sequence metadata validator. Not connected to active auditv23.
 * Native DraftTable offsets derive from recovered host and PTX, not flags.
 * This validates topology/path data; it does not prove branch arithmetic.
 */
struct mc_forest_metadata {
 int rows,keep;int32_t depths[16],parents[16],masks[16],path[16];
 unsigned invalid,branches,off_chain,path_noncontiguous;
};
static void mc_validate_forest_metadata(struct mc_forest_metadata *m,int commit){
 m->invalid=m->branches=m->off_chain=m->path_noncontiguous=0;
 if(m->rows<1||m->rows>16||(commit&&(m->keep<0||m->keep>m->rows))){++m->invalid;return;}
 unsigned children[16]={0};
 for(int i=0;i<m->rows;++i){int parent=m->parents[i];if((i==0&&parent!=-1)||(i>0&&(parent<0||parent>=i))){++m->invalid;continue;}
  int depth=parent<0?0:m->depths[parent]+1;uint32_t mask=(1u<<i)|(parent<0?0:(uint32_t)m->masks[parent]);
  if(m->depths[i]!=depth||(uint32_t)m->masks[i]!=mask)++m->invalid;
  if(i&&parent!=i-1)++m->off_chain;if(parent>=0&&++children[parent]==2)++m->branches;
 }
 if(commit)for(int i=0;i<m->keep;++i){int node=m->path[i];if(node<0||node>=m->rows){++m->invalid;continue;}if((i==0&&node!=0)||(i>0&&m->parents[node]!=m->path[i-1]))++m->invalid;if(i&&node!=m->path[i-1]+1)++m->path_noncontiguous;}
}
#ifdef MC_FOREST_DEVICE_OBSERVER
/* Only standalone multi/commit submissions reach this observer after captureNONE.
 * Fixed/packed first-sequence row count is recovered from the same table fields
 * used by original PTX. Slot and state stride remain separate from tree bits. */
static pthread_mutex_t forest_observer_lock=PTHREAD_MUTEX_INITIALIZER;
static struct {CUdeviceptr table;int rows;} forest_verified_tables[32];
static uint64_t forest_last_verify_hash,forest_last_commit_hash;
static _Atomic unsigned long long forest_verify_events,forest_commit_events;
static const char mc_forest_original_sha[]="e6639843179ebfd9c43d01a4b85d56202db9fd97de63fcb75b1f432f7300032f";
static int mc_forest_capacity(const char *name){
 static const char prefix[]="_ZN12megacapybara7kernels46_GLOBAL__N__e3f59836_13_decode_ops_cu_da3d7e0c28deltanet_verify_multi_kernelILi";
 static const char suffix[]="ELb0EEEvPKfS4_S4_S4_S4_S4_P6__halfPfS7_PhS8_PKiiimm";
 if(strncmp(name,prefix,sizeof(prefix)-1))return 0;const char *s=name+sizeof(prefix)-1;unsigned n=0;while(*s>='0'&&*s<='9'){n=n*10+*s++-'0';if(n>16)return 0;}return !strcmp(s,suffix)&&(n==1||n==2||n==4||n==8||n==16)?n:0;
}
static int mc_forest_payload_ready(CUfunction f){return mc_payload_function_ready(f,mc_forest_original_sha,"77a51e66e788b686dc515158280e8fdc3f5237690dfca99c2b45597e837ce22c")||mc_payload_function_ready(f,mc_forest_original_sha,"7b1af6193b9be16e0928e8a27bd6cfb48a672b2f68d09549b4d40bbc0000c489");}
static int inspect_forest_metadata(CUfunction function,const char *name,CUstream stream,void **params){
 static const char commit_name[]="_ZN12megacapybara7kernels46_GLOBAL__N__e3f59836_13_decode_ops_cu_da3d7e0c22deltanet_commit_kernelEPKfS3_PfP6__halfPKiiiim";
 int capacity=mc_forest_capacity(name),commit=!strcmp(name,commit_name);if(!capacity&&!commit)return 0;
 const char *enable=getenv("MC_FOREST_AUDIT"),*sentinel=getenv("MC_TENSOR_SENTINEL");if(!enable||strcmp(enable,"1")||!sentinel||access(sentinel,F_OK)||atomic_load(&stopped)||!params||!mc_forest_payload_ready(function))return 1;
 CUdeviceptr table;uint64_t stride;int count=0,fixed_rows=0;memcpy(&table,params[commit?4:11],8);memcpy(&stride,params[commit?8:14],8);memcpy(&count,params[commit?5:12],4);if(commit)memcpy(&fixed_rows,params[7],4);else fixed_rows=count;if(!table)return 1;
 CUresult(CUDAAPI *sync)(CUstream)=base_symbol("cuStreamSynchronize");CUresult(CUDAAPI *copy)(void*,CUdeviceptr,size_t)=base_symbol("cuMemcpyDtoH_v2");if(!sync||!copy)return 1;
 CUresult rc=sync(stream);int32_t tree_bits=0,slot=0,offsets[2]={0},metadata_keep=0;struct mc_forest_metadata m={0};
 #define READ(out,at,bytes) do{if(!rc)rc=copy((out),table+(at),(bytes));}while(0)
 READ(&slot,60,4);READ(&tree_bits,240,4);READ(offsets,2664,8);if(commit)READ(&metadata_keep,120,4);
 int forest=stride&&((uint32_t)tree_bits&1);if(!rc&&(!forest||slot!=0)){return 1;}
 if(!commit){m.rows=count>0?count:offsets[1]-offsets[0];if(m.rows>0&&m.rows<=capacity&&(fixed_rows>0||offsets[0]==0)){pthread_mutex_lock(&forest_observer_lock);for(unsigned i=0;i<32;++i)if(!forest_verified_tables[i].table||forest_verified_tables[i].table==table){forest_verified_tables[i].table=table;forest_verified_tables[i].rows=m.rows;break;}pthread_mutex_unlock(&forest_observer_lock);}}
 else{pthread_mutex_lock(&forest_observer_lock);for(unsigned i=0;i<32;++i)if(forest_verified_tables[i].table==table){m.rows=forest_verified_tables[i].rows;break;}pthread_mutex_unlock(&forest_observer_lock);m.keep=count>0?count:metadata_keep;}
 if(!rc&&(m.rows<1||m.rows>16||(!commit&&m.rows>capacity)||(fixed_rows<=0&&offsets[0]!=0))){fprintf(stderr,"[MC_FOREST_AUDIT] skipped=unsupported_first_sequence_contract rows=%d cap=%d packed_offset=%d slot=%d stride=%llu\n",m.rows,capacity,offsets[0],slot,(unsigned long long)stride);return 1;}
 READ(m.depths,244,m.rows*4);READ(m.parents,724,m.rows*4);READ(m.masks,1204,m.rows*4);if(commit)READ(m.path,1684,(m.keep>=0&&m.keep<=16?m.keep:0)*4);
 #undef READ
 if(!rc)mc_validate_forest_metadata(&m,commit);
 uint64_t hash=1469598103934665603ull;const unsigned char *bytes=(const unsigned char*)&m;for(size_t i=0;i<sizeof(m);++i)hash=(hash^bytes[i])*1099511628211ull;
 unsigned long long n=atomic_fetch_add(commit?&forest_commit_events:&forest_verify_events,1)+1;uint64_t *previous=commit?&forest_last_commit_hash:&forest_last_verify_hash;
 if(n<=2||hash!=*previous||rc||m.invalid){*previous=hash;fprintf(stderr,"[MC_FOREST_AUDIT] phase=%s first_sequence=1 slot=%d rows=%d keep=%d stride=%llu table_tree_bit=1 branches=%u off_chain=%u selected_noncontiguous=%u invalid=%u real_rc=%d\n",commit?"commit":"verify",slot,m.rows,m.keep,(unsigned long long)stride,m.branches,m.off_chain,m.path_noncontiguous,m.invalid,rc);
  const char *directory=getenv("MC_TENSOR_OUTPUT_DIR");if(directory){char path[4096];snprintf(path,sizeof(path),"%s/forest-%s-%llu.json",directory,commit?"commit":"verify",n);FILE *out=fopen(path,"w");if(out){fprintf(out,"{\"phase\":\"%s\",\"rows\":%d,\"keep\":%d,\"branches\":%u,\"off_chain\":%u,\"selected_noncontiguous\":%u,\"invalid\":%u,\"real_rc\":%d,\"parents\":[",commit?"commit":"verify",m.rows,m.keep,m.branches,m.off_chain,m.path_noncontiguous,m.invalid,rc);for(int i=0;i<m.rows&&i<16;++i)fprintf(out,"%s%d",i?",":"",m.parents[i]);fputs("],\"selected_path\":[",out);for(int i=0;commit&&i<m.keep&&i<16;++i)fprintf(out,"%s%d",i?",":"",m.path[i]);fputs("]}\n",out);fclose(out);}}}
 if(rc||m.invalid){atomic_store(&stopped,1);const char *directory=getenv("MC_TENSOR_OUTPUT_DIR");if(directory){char path[4096];snprintf(path,sizeof(path),"%s/forest-capture-complete",directory);FILE *out=fopen(path,"w");if(out){fputs("real metadata read error or invalid topology/path\n",out);fclose(out);}}}
 return 1;
}
#endif
