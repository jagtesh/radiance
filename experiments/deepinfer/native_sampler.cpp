// Native AQL candidate/chain parity and component timing. No model throughput claim.
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_sample.h"
#include "device/device.h"
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
static void ck(int x){if(x<0)throw std::runtime_error(std::string("status ")+std::to_string(x)+" "+rad_dev_last_error());}
static void* alloc(size_t n){void*p=rad_dev_alloc(n,RAD_MEM_DEVICE);if(!p)throw std::runtime_error("allocation");return p;}
static RadTensor tensor(void*p,uint32_t dt,int64_t m,int64_t n,int64_t ld=0){RadTensor t{};t.data=p;t.dtype=dt;t.rank=2;t.shape[0]=m;t.shape[1]=n;t.stride[0]=ld?ld:n;t.stride[1]=1;return t;}
static RadParam pi(const char*k,long long v){RadParam p{};p.key=k;p.kind=RAD_P_INT;p.ival=v;return p;}
static void invoke(const RadKernelInfo*r,std::vector<RadTensor>&t,std::vector<RadParam>&p,RadStream s){RadArgs a{};a.t=t.data();a.n_t=t.size();a.p=p.data();a.n_p=p.size();a.world_size=1;ck(r->launch(&a,s));}
struct Kernels {const RadKernelInfo *temp,*mask,*topk,*prepared,*temp_mask,*topp,*minp,*pick;};
struct Snapshot {std::vector<int32_t> ids,tokens;std::vector<float> values;std::vector<uint32_t> pairs;};
struct Case {
 Kernels k;RadStream stream;int M,V,C,LD,words;bool masked,late;
 void *base,*storage,*lg,*pr,*bm,*ci,*cv,*pairs,*tok,*late_pr;
 std::vector<RadTensor> tt,mt,kt,ft,cuts,pt,lt;
 std::vector<RadParam> vp,cp;
 std::vector<RadSampleParams> par;
 Case(Kernels kernels,RadStream st,int m,int v,bool mask,bool temp_last=false,bool edge=false,bool strided=false,int top_k=40,float production_temp=.6f)
 :k(kernels),stream(st),M(m),V(v),C(v>1024?1024:64),LD(v+(strided?3:0)),words((v+31)/32),masked(mask),late(temp_last){
  size_t bytes=(size_t)M*LD*4;
  std::vector<float> host((size_t)M*LD,-876.0f);
  for(int r=0;r<M;++r)for(int j=0;j<V;++j)host[(size_t)r*LD+j]=6*sinf((r*V+j)*.13f);
  if(edge)for(int r=0;r<M;++r){float values[]={0.f,-0.f,1.f,1.f,std::nextafter(1.f,2.f),-1.f,
    std::numeric_limits<float>::quiet_NaN(),INFINITY,-INFINITY,1e-37f,-1e-37f};
    for(int j=0;j<11&&j<V;++j)host[(size_t)r*LD+j]=values[j];}
  par.resize(M);std::vector<RadSampleParams> latepar(M);
  for(int i=0;i<M;++i){auto&p=par[i];p.seed=77;p.pos=i;p.temp=temp_last?1.f:(!edge?production_temp:(i%4==0?.6f:i%4==1?1.f:i%4==2?2.f:0.f));
   p.top_k=top_k;p.top_p=.9f;p.min_p=.02f;p.typical_p=1;p.rep_penalty=1;
   p.flags=mask?RAD_SP_MASK:0;p.mask_row=mask?i:-1;
   // A flagged but invalid mask row must follow the separate mask's no-op rule.
   if(edge&&i%3==1) p.mask_row=-1;
   if(edge&&i%3==2) p.mask_row=M;
   latepar[i]=p;latepar[i].temp=.7f;}
  std::vector<uint32_t> mh((size_t)M*words,0xdddddddd);
  base=alloc(bytes);storage=alloc(bytes+16);lg=(char*)storage+(strided?4:0);
  pr=alloc(M*sizeof(par[0]));late_pr=alloc(M*sizeof(par[0]));bm=alloc(mh.size()*4);
  ci=alloc((size_t)M*C*4);cv=alloc((size_t)M*C*4);pairs=alloc((size_t)M*C*8);tok=alloc(M*4);
  ck(rad_memcpy_async(base,host.data(),bytes,stream));ck(rad_memcpy_async(pr,par.data(),M*sizeof(par[0]),stream));
  ck(rad_memcpy_async(late_pr,latepar.data(),M*sizeof(par[0]),stream));ck(rad_memcpy_async(bm,mh.data(),mh.size()*4,stream));ck(rad_stream_sync(stream));
  vp={pi("M",M),pi("n_vocab",V),pi("vocab_off",17)};cp={pi("M",M),pi("n_cand",C)};
  tt={tensor(lg,RAD_F32,M,V,LD),tensor(pr,RAD_U32,M,sizeof(RadSampleParams)/4)};
  mt=tt;mt.push_back(tensor(bm,RAD_U32,M,words));
  kt=tt;kt.push_back(tensor(ci,RAD_I32,M,C));kt.push_back(tensor(cv,RAD_F32,M,C));kt.push_back(tensor(pairs,RAD_U32,M,2*C));
  ft=kt;ft.push_back(mask?tensor(bm,RAD_U32,M,words):RadTensor{});
  cuts={tensor(ci,RAD_I32,M,C),tensor(cv,RAD_F32,M,C),tt[1]};pt=cuts;pt.push_back(tensor(tok,RAD_I32,M,1));
  lt={cuts[1],tensor(late_pr,RAD_U32,M,sizeof(RadSampleParams)/4)};
 }
 ~Case(){for(void*p:{base,storage,pr,late_pr,bm,ci,cv,pairs,tok})rad_dev_free(p,RAD_MEM_DEVICE);}
 void reset(){ck(rad_memcpy_async(lg,base,(size_t)M*LD*4,stream));}
 void run(int mode,bool finish=true){
  reset();
  if(mode==1) invoke(k.prepared,ft,vp,stream);
  else {
   if(mode==3) invoke(k.temp_mask,mt,vp,stream);
   else {invoke(k.temp,tt,vp,stream);if(masked)invoke(k.mask,mt,vp,stream);}
   invoke(k.topk,kt,vp,stream);
  }
  if(finish){invoke(k.topp,cuts,cp,stream);invoke(k.minp,cuts,cp,stream);if(late)invoke(k.temp,lt,cp,stream);invoke(k.pick,pt,cp,stream);}}
 Snapshot snapshot(bool finish){Snapshot a;a.ids.resize((size_t)M*C);a.values.resize(a.ids.size());a.pairs.resize(a.ids.size()*2);a.tokens.resize(finish?M:0);
  ck(rad_memcpy_async(a.ids.data(),ci,a.ids.size()*4,stream));ck(rad_memcpy_async(a.values.data(),cv,a.values.size()*4,stream));ck(rad_memcpy_async(a.pairs.data(),pairs,a.pairs.size()*4,stream));
  if(finish) ck(rad_memcpy_async(a.tokens.data(),tok,M*4,stream));
  ck(rad_stream_sync(stream));
  return a;
 }
 void parity(){
  for(bool finish:{false,true}) for(int variant:{1,3}) {
   run(0,finish);auto a=snapshot(finish);
   run(variant,finish);auto b=snapshot(finish);
   auto fail=[&](const char* array,size_t index,uint32_t expected,uint32_t actual,int width,bool floats=false){
    const size_t row=index/(size_t)width,column=index%(size_t)width;
    fprintf(stderr,"PARITY stage=%s variant=%s M=%d V=%d LD=%d masked=%d temp_last=%d array=%s "
                   "index=%zu row=%zu column=%zu expected_bits=0x%08x actual_bits=0x%08x "
                   "temp=%.9g top_k=%d mask_row=%d\n",
            finish?"fullchain":"topk",variant==1?"topk_prepared":"temp_mask_fused",M,V,LD,(int)masked,(int)late,array,index,row,column,
            expected,actual,(double)par[row].temp,par[row].top_k,par[row].mask_row);
    if(floats){float x,y;memcpy(&x,&expected,4);memcpy(&y,&actual,4);
     fprintf(stderr,"PARITY values expected_f32=%.9g actual_f32=%.9g\n",(double)x,(double)y);}
    throw std::runtime_error("fused sampler parity failed; first difference printed above");
   };
   for(size_t i=0;i<a.ids.size();++i)
    if(a.ids[i]!=b.ids[i]) fail("candidate_ids",i,(uint32_t)a.ids[i],(uint32_t)b.ids[i],C);
   for(size_t i=0;i<a.values.size();++i){uint32_t x,y;memcpy(&x,&a.values[i],4);memcpy(&y,&b.values[i],4);
    if(x!=y) fail("candidate_values",i,x,y,C,true);}
   for(size_t i=0;i<a.pairs.size();++i)
    if(a.pairs[i]!=b.pairs[i]) fail("global_id_value_pairs",i,a.pairs[i],b.pairs[i],2*C,(i&1)!=0);
   for(size_t i=0;i<a.tokens.size();++i)
    if(a.tokens[i]!=b.tokens[i]) fail("sampled_tokens",i,(uint32_t)a.tokens[i],(uint32_t)b.tokens[i],1);
  }
 }
 void time(int replays,int mode){constexpr int packed=32;auto body=[&]{if(mode==2)reset();else run(mode);};
  for(int i=0;i<5;++i) body();
  ck(rad_stream_sync(stream));
  ck(rad::tape_begin());
  for(int i=0;i<packed;++i) body();
  auto tape=rad::tape_end(true);if(!tape)throw std::runtime_error("AQL capture failed");ck(rad_stream_sync(stream));int records=rad::tape_len(tape);
  RadEvent a=nullptr,b=nullptr;ck(rad_event_create(&a));ck(rad_event_create(&b));ck(rad_event_record(a,stream));
  for(int i=0;i<replays;++i) ck(rad::tape_play(tape,0,records));
  ck(rad_event_record(b,stream));
  ck(rad_event_sync(b));
  float ms=0;
  ck(rad_event_elapsed_ms(a,b,&ms));
  printf("{\"kind\":\"native_sampler_tape\",\"M\":%d,\"vocab\":%d,\"masked\":%s,\"temperature\":%.6f,\"candidate_width\":%d,\"mode\":\"%s\",\"us_per_chain\":%.6f,\"tape_records\":%d,\"candidate_and_token_parity\":true}\n",
    M,V,masked?"true":"false",(double)par[0].temp,C,mode==0?"split":mode==1?"topk_prepared":mode==3?"temp_mask_fused":"reset_copy_only",ms*1000/(packed*replays),records);
  rad_event_destroy(a);rad_event_destroy(b);rad::tape_destroy(tape);}
};
int main(int argc,char**argv){try{
 if(argc<2){fprintf(stderr,"usage: rad-native-sampler PLUGIN [tape_replays=20] [repeat_index=0]\n");return 2;}
 int replays=argc>2?atoi(argv[2]):20;if(replays<1)throw std::runtime_error("positive replay count required");
 int repeat_index=argc>3?atoi(argv[3]):0;if(repeat_index<0)throw std::runtime_error("nonnegative repeat index required");
 ck(rad_dev_set(0));if(rad::device_is_host()||std::string(rad::device_backend_name())!="aql")throw std::runtime_error("native AQL backend required");
 void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());
 auto count=(int(*)())dlsym(h,"rad_kernel_count");auto at=(const RadKernelInfo*(*)(int))dlsym(h,"rad_kernel_at");if(!count||!at)throw std::runtime_error("plugin catalogue missing");
 auto find=[&](const char*n){for(int i=0;i<count();++i)if(!strcmp(at(i)->name,n))return at(i);throw std::runtime_error(n);};
 Kernels k{find("sample_temp_f32"),find("sample_mask_f32"),find("sample_topk_f32"),find("sample_topk_prepared_f32"),find("sample_temp_mask_f32"),find("sample_topp_f32"),find("sample_minp_f32"),find("sample_pick_f32")};
 RadStream stream=nullptr;ck(rad_stream_create(&stream,0));int cases=0;
 for(int M:{1,8})for(int V:{33,257})for(bool mask:{false,true})for(bool late:{false,true})for(int topk:{1,20,0}){
  Case c(k,stream,M,V,mask,late,true,true,topk);c.parity();++cases;}
 printf("{\"kind\":\"native_sampler_correctness\",\"cases\":%d,\"candidate_pair_value_token_mismatches\":0,\"coverage\":\"odd-vocab,strides,offsets,top1,topk0,ties,near-ties,NaN,Inf,signed-zero,temps0-.6-1-2,temp-last,valid-invalid-mask-rows\"}\n",cases);
 printf("{\"kind\":\"metadata\",\"backend\":\"aql\",\"scope\":\"native_full_sampler_chain_synthetic_logits\",\"reset_copy_included\":true,\"replays\":%d,\"repeat_index\":%d,\"warning\":\"component latency is not model throughput; event intervals can include CPU launch gaps\"}\n",replays,repeat_index);
 for(int M:{1,2,4,8})for(bool mask:{false,true})for(float temperature:{.6f,1.f}){
  Case c(k,stream,M,248320,mask,false,false,false,40,temperature);
  c.parity();
  // Rotate and reverse independent repeats so no compared chain always times first.
  const int modes[4]={0,1,3,2};
  for(int order=0;order<4;++order){
   const int slot=(repeat_index%2==0?order:(4-order)%4);
   c.time(replays,modes[(slot+repeat_index)%4]);
  }
 }
 rad_stream_destroy(stream);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
