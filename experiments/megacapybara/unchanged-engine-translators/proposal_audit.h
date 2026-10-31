/* Original generic selector-walk ABI. Observe only the FIRST sequence:
 * path[8],conditional Q[7,16],mapped IDs[7,16],optional selected mass[7].
 * Bypass leaves path/Q/mass unwritten; it is logged without inspecting them.
 * inspect() has already excluded active/invalidated/unknown captures. */
static _Atomic unsigned long long proposal_walks,proposal_bypasses;
static int inspect_proposal(const char *name,CUstream stream,void **params){
 static const char exact[]="_ZN12megacapybara7kernels6dflash43_GLOBAL__N__d8575def_10_drafter_cu_398654b820selector_walk_kernelEPKfPKiS4_PKtS8_S6_PKNS0_13dflash_common10DraftTableEPKNS9_10WalkParamsEPiPfSG_SH_";
 if(strcmp(name,exact))return 0;
 const char *sentinel=getenv("MC_TENSOR_SENTINEL");if(!sentinel||atomic_load(&stopped)||access(sentinel,F_OK))return 1;
 CUdeviceptr p[12];for(unsigned i=0;i<12;++i){if(!params[i])return 1;memcpy(&p[i],params[i],8);}
 if(!p[7]||!p[8]||!p[9]||!p[10])return 1;
 CUresult(CUDAAPI *sync)(CUstream)=base_symbol("cuStreamSynchronize");
 CUresult(CUDAAPI *copy)(void*,CUdeviceptr,size_t)=base_symbol("cuMemcpyDtoH_v2");if(!sync||!copy)return 1;
 unsigned long long scan=atomic_fetch_add(&scans,1)+1;CUresult rc=sync(stream);
 unsigned char settings[24]={0};if(!rc)rc=copy(settings,p[7],sizeof(settings));uint32_t bypass=0;memcpy(&bypass,settings+16,4);
 if(!rc&&bypass){unsigned long long n=atomic_fetch_add(&proposal_bypasses,1)+1;if(n<=4)fprintf(stderr,"[MC_PROPOSAL] first_sequence_only=1 bypass=1 unwritten_outputs_skipped=1 real_rc=0\n");return 1;}
 int32_t path[8]={0},ids[112]={0};float q[112]={0},mass[7]={0};
 if(!rc)rc=copy(path,p[8],sizeof(path));if(!rc)rc=copy(q,p[9],sizeof(q));if(!rc)rc=copy(ids,p[10],sizeof(ids));if(!rc&&p[11])rc=copy(mass,p[11],sizeof(mass));
 size_t invalid=0;if(!rc){for(unsigned row=0;row<7;++row){double sum=0;for(unsigned col=0;col<16;++col){float v=q[row*16+col];if(!(v>=0&&v<=1))++invalid;sum+=v;}if(!(sum>=.9999&&sum<=1.0001))++invalid;if(p[11]&&!(mass[row]>=0&&mass[row]<=1))++invalid;}}
 unsigned long long n=atomic_fetch_add(&proposal_walks,1)+1;
 if(n<=4||invalid||rc)fprintf(stderr,"[MC_PROPOSAL] first_sequence_only=1 bypass=%u conditional_rows=7 finite_normalized=%d optional_mass=%d real_rc=%d invalid=%zu path=%d,%d,%d,%d,%d,%d,%d\n",bypass,!rc&&!invalid,!!p[11],rc,invalid,path[0],path[1],path[2],path[3],path[4],path[5],path[6]);
 const char *directory=getenv("MC_TENSOR_OUTPUT_DIR");
 if(directory&&(n==1||invalid||rc)){
  char filename[4096];snprintf(filename,sizeof(filename),"%s/proposal-%llu.json",directory,n);FILE *out=fopen(filename,"w");if(out){
   fprintf(out,"{\"scope\":\"first sequence of actual generic selector-walk only\",\"real_rc\":%d,\"invalid\":%zu,\"bypass\":%u,\"optional_mass\":%s,\"path\":[",rc,invalid,bypass,p[11]?"true":"false");
   for(unsigned i=0;i<7;++i)fprintf(out,"%s%d",i?",":"",path[i]);fputs("],\"conditional_probabilities\":[",out);
   for(unsigned i=0;i<112;++i){float v=q[i];fprintf(out,"%s",i?",":"");if(v>=0&&v<=1)fprintf(out,"%.9g",(double)v);else fputs("null",out);}fputs("],\"candidate_ids\":[",out);
   for(unsigned i=0;i<112;++i)fprintf(out,"%s%d",i?",":"",ids[i]);fputs("],\"selected_unit_temperature_mass\":[",out);
   for(unsigned i=0;i<(p[11]?7u:0u);++i){float v=mass[i];fprintf(out,"%s",i?",":"");if(v>=0&&v<=1)fprintf(out,"%.9g",(double)v);else fputs("null",out);}fputs("]}\n",out);fclose(out);
  }
 }
 if(invalid||rc){atomic_store(&stopped,1);atomic_fetch_add(&nonfinite,invalid);if(directory){char filename[4096];snprintf(filename,sizeof(filename),"%s/scan-%llu-capture-complete",directory,scan);FILE *done=fopen(filename,"w");if(done){fputs("proposal invalid or real readback error\n",done);fclose(done);}}}
 return 1;
}
