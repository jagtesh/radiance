// Native AQL real-weight MXFP4 gate/up + SwiGLU + quantization experiment.
// Sources are real container planes; activations are explicitly synthetic BF16.
#include "rad_abi.h"
#include "rad_device.h"
#include "device/device.h"
#include "format/radfile.h"
#include "r4d_args.h"
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
static void ck(int rc){if(rc<0)throw std::runtime_error("status="+std::to_string(rc)+" "+rad_dev_last_error());}
static void* alloc(size_t n){void*p=rad_dev_alloc(n,RAD_MEM_DEVICE);if(!p)throw std::runtime_error("device allocation");return p;}
static RadParam pi(const char*k,long long v){RadParam p{};p.key=k;p.kind=RAD_P_INT;p.ival=v;return p;}
static RadParam ps(const char*k,const char*v){RadParam p{};p.key=k;p.kind=RAD_P_STR;p.sval=v;return p;}
static RadTensor tensor(void*p,unsigned dt,int64_t m,int64_t n){RadTensor t{};t.data=p;t.dtype=dt;t.rank=2;t.shape[0]=m;t.shape[1]=n;t.stride[0]=n;t.stride[1]=1;return t;}
static void launch(const RadKernelInfo*r,std::vector<RadTensor>&t,std::vector<RadParam>&p,RadStream s,void*scratch=nullptr,int64_t bytes=0){RadArgs a{};a.t=t.data();a.n_t=t.size();a.p=p.data();a.n_p=p.size();a.world_size=1;a.scratch=scratch;a.scratch_bytes=bytes;ck(r->launch(&a,s));}
struct Stored{RadTensor t{};size_t bytes=0;};
struct Weight{std::string name;int N=0,K=0;Stored w,scale,ref;};
static Stored stored(const rad::RadFile&file,const RadFileEntry&e,int operand,const RadKernelInfo*row,RadStream s){
 const auto&enc=file.encoding(e);const char*role=operand==2?"codes":"scale";int index=-1;
 for(int i=0;i<enc.n_planes;++i)if(!strcmp(enc.plane[i].role,role))index=i;
 if(index<0||e.rank!=2)throw std::runtime_error("expected affine 2D MXFP4 plane");
 const int N=e.shape[0],K=e.shape[1];const auto&fp=file.plane(e,index);
 RadTensor canonical=tensor((void*)file.data(fp),enc.plane[index].dtype,N,operand==2?K:K/32);
 std::vector<RadParam>p={pi("M",8),pi("N",N),pi("K",K),pi("group",32),ps("dtype","mxfp4a8")};
 RadLayout layout{};ck(row->layout(p.data(),p.size(),operand,&enc,&index,&canonical,1,&layout));
 std::vector<unsigned char>host(layout.bytes);ck(row->relayout(p.data(),p.size(),operand,&enc,&index,&canonical,1,host.data(),host.size()));
 Stored result;result.bytes=layout.bytes;result.t.data=alloc(result.bytes);result.t=tensor(result.t.data,layout.dtype,N,operand==2?K:K/32);
 // Match Ctx::bind_weights: stored dtype/pointer, DECLARED logical shape.
 // In particular the reference allocation is N bytes but its declaration
 // remains [N,K/32]; exposing layout.shape here concealed a serving ABI bug.
 ck(rad_memcpy_async(result.t.data,host.data(),host.size(),s));ck(rad_stream_sync(s));return result;
}
static Weight weight(const rad::RadFile&file,const std::string&name,const RadKernelInfo*r,RadStream s){
 const auto*e=file.find(name);if(!e)throw std::runtime_error("container weight missing: "+name);
 Weight w;w.name=name;w.N=e->shape[0];w.K=e->shape[1];w.w=stored(file,*e,2,r,s);w.scale=stored(file,*e,3,r,s);w.ref=stored(file,*e,6,r,s);return w;
}
static uint16_t bf(float v){uint32_t u;memcpy(&u,&v,4);return (u+0x7fffu+((u>>16)&1u))>>16;}
static std::vector<unsigned char> readback(void*p,size_t bytes,RadStream s){std::vector<unsigned char>out(bytes);ck(rad_memcpy_async(out.data(),p,bytes,s));ck(rad_stream_sync(s));return out;}
int main(int argc,char**argv){try{
 if(argc<3){fprintf(stderr,"usage: rad-native-mxfp4 PLUGIN MODEL [real_layers=4] [replays=20] [--sweep|--dual] [--include-draft]\n");return 2;}
 int nl=argc>3?atoi(argv[3]):4;const int replays=argc>4?atoi(argv[4]):20;
 bool sweep=false,dual=false,include_draft=false;
 for(int i=5;i<argc;++i) {
  if(!strcmp(argv[i],"--sweep"))sweep=true;
  else if(!strcmp(argv[i],"--dual"))dual=true;
  else if(!strcmp(argv[i],"--include-draft"))include_draft=true;
  else throw std::runtime_error("unknown fixture option");
 }
 if(sweep&&dual)throw std::runtime_error("--sweep and --dual are mutually exclusive");
 struct Variant{int rows,nt;const char*name;int dual=0;};
 std::vector<Variant>variants={{8,1,"fused"}};
 if(dual)variants.push_back({8,1,"fused_dual",1});
 if(sweep)variants.insert(variants.end(),{{8,0,"fused_r8_nt0"},{4,1,"fused_r4_nt1"},
   {4,0,"fused_r4_nt0"},{2,1,"fused_r2_nt1"},{2,0,"fused_r2_nt0"}});
 const char* order_env=std::getenv("RADIANCE_MXFP4_FIXTURE_ORDER");
 int order_index=0;
 if(order_env) {
  if(order_env[0]<'0'||order_env[0]>'2'||order_env[1]!='\0')
   throw std::runtime_error("RADIANCE_MXFP4_FIXTURE_ORDER must be 0, 1 or 2");
  order_index=order_env[0]-'0';
 }
 std::vector<int> timing_order={-1};
 for(int i=0;i<(int)variants.size();++i)timing_order.push_back(i);
 if(order_index==1)std::reverse(timing_order.begin(),timing_order.end());
 if(order_index==2)std::rotate(timing_order.begin(),timing_order.begin()+timing_order.size()/2,timing_order.end());
 if(nl<1||nl>64||replays<1)throw std::runtime_error("layers 1..64 and positive replays required");
 ck(rad_dev_set(0));if(rad::device_is_host()||strcmp(rad::device_backend_name(),"aql"))throw std::runtime_error("native AQL backend required");
 void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());
 auto count=(int(*)())dlsym(h,"rad_kernel_count");auto at=(const RadKernelInfo*(*)(int))dlsym(h,"rad_kernel_at");if(!count||!at)throw std::runtime_error("plugin catalogue");
 auto find=[&](const char*n){for(int i=0;i<count();++i)if(!strcmp(at(i)->name,n))return at(i);throw std::runtime_error(n);};
 auto gemm=find("gemm_mxfp4a8_decode"),fused=find("gemm_mxfp4a8_gated"),gate=find("gated_quant_fp8"),quant=find("quant_act_fp8"),silu=find("silu_mul_bf16");
 RadStream stream=nullptr;ck(rad_stream_create(&stream,0));rad::RadFile model;ck(model.open(argv[2]));
 std::vector<Weight> gu,dn;size_t wbytes=0;
 for(int layer=0;layer<nl;++layer){const auto prefix="blk."+std::to_string(layer);gu.push_back(weight(model,prefix+".ffn_gate_up.weight",gemm,stream));dn.push_back(weight(model,prefix+".ffn_down.weight",gemm,stream));
  for(const Weight*w:{&gu.back(),&dn.back()})wbytes+=w->w.bytes+w->scale.bytes+w->ref.bytes;
 }
 const int target_layers=nl;
 if(include_draft) {
  for(int layer=0;layer<5;++layer) {
   const auto prefix="dflash.blk."+std::to_string(layer);
   if(!model.find(prefix+".ffn_gate_up.weight")||!model.find(prefix+".ffn_down.weight"))
    throw std::runtime_error("--include-draft requires five canonical dflash.blk.L MLP pairs");
   gu.push_back(weight(model,prefix+".ffn_gate_up.weight",gemm,stream));
   dn.push_back(weight(model,prefix+".ffn_down.weight",gemm,stream));
   for(const Weight*w:{&gu.back(),&dn.back()})wbytes+=w->w.bytes+w->scale.bytes+w->ref.bytes;
  }
  nl=(int)gu.size();
 }
 const int N=gu[0].N,K=gu[0].K,F=N/2;
 if(N%256||K%128||K>=8192||N<6144||N>36864)throw std::runtime_error("gateup outside exact unsplit prototype geometry");
 for(int l=0;l<nl;++l)if(gu[l].N!=N||gu[l].K!=K||dn[l].N!=K||dn[l].K!=F)throw std::runtime_error("MLP geometry mismatch");
 printf("{\"kind\":\"metadata\",\"backend\":\"aql\",\"model\":\"%s\",\"layers\":%d,\"weight_bytes\":%zu,\"gate_N\":%d,\"gate_K\":%d,\"down_N\":%d,\"down_K\":%d,\"activation_source\":\"synthetic_bf16_via_actual_quant_act_fp8\",\"scope\":\"real_weights_native_round_robin\",\"weight_metadata\":\"declared_logical_shape_stored_dtype\",\"fused_band_M\":8,\"baseline_policy\":\"target_gemm_gated_quant__draft_gemm_silu_mul_quant_act\",\"replays\":%d,\"fixture_order\":%d,\"variant_count\":%zu}\n",argv[2],nl,wbytes,N,K,K,F,replays,order_index,variants.size());
 printf("{\"kind\":\"layer_ids\",\"target_layers\":%d,\"draft_layers\":%d,\"gate_weights\":[",target_layers,nl-target_layers);
 for(int l=0;l<nl;++l)printf("%s\"%s\"",l?",":"",gu[l].name.c_str());
 printf("]}\n");
 printf("{\"kind\":\"timing_order\",\"fixture_order\":%d,\"modes\":[",order_index);
 for(size_t i=0;i<timing_order.size();++i)
  printf("%s\"%s\"",i?",":"",timing_order[i]<0?"baseline":variants[timing_order[i]].name);
 printf("]}\n");
 const std::vector<int> tested_rows=dual?std::vector<int>{1,2,3,4,5,6,7,8}:std::vector<int>{1,2,4,8};
 for(int M:tested_rows){
  void*x=alloc((size_t)M*K*2),*aq=alloc((size_t)M*K),*as=alloc((size_t)M*K/128*4),*g=alloc((size_t)M*N*2),*fq=alloc((size_t)M*F),*fs=alloc((size_t)M*F/128*4),*out=alloc((size_t)M*K*2),*ff=alloc((size_t)M*F*2);
  std::vector<RadParam>gp={pi("M",M),pi("N",N),pi("K",K),pi("group",32),ps("dtype","mxfp4a8")};auto fp=gp;fp[0].ival=8;fp.push_back(ps("act","silu"));fp.push_back(pi("row_tile",8));fp.push_back(pi("nt",1));fp.push_back(pi("dual",0));
  std::vector<RadParam>dp={pi("M",M),pi("N",K),pi("K",F),pi("group",32),ps("dtype","mxfp4a8")};
  std::vector<RadParam>qp={pi("M",M),pi("n",K),pi("group",128),ps("dtype","bf16")};
  std::vector<RadParam>ap={pi("M",M),pi("n",F),pi("group",128),ps("dtype","bf16"),ps("act","silu")};
  std::vector<RadTensor>qt={tensor(x,RAD_BF16,M,K),tensor(aq,RAD_F8E4M3,M,K),tensor(as,RAD_F32,M,K/128)};
  std::vector<RadTensor>gt={qt[1],qt[2],gu[0].w.t,gu[0].scale.t,tensor(g,RAD_BF16,M,N),RadTensor{},gu[0].ref.t};
  std::vector<RadTensor>ft={qt[1],qt[2],gu[0].w.t,gu[0].scale.t,tensor(fq,RAD_F8E4M3,M,F),tensor(fs,RAD_F32,M,F/128),gu[0].ref.t};
  std::vector<RadTensor>act={tensor(g,RAD_BF16,M,N),ft[4],ft[5]};
  std::vector<RadTensor>draft_act={act[0],tensor(ff,RAD_BF16,M,F)};
  std::vector<RadTensor>draft_quant={draft_act[1],ft[4],ft[5]};
  std::vector<RadParam>draft_ap={pi("M",M),pi("n",F),ps("dtype","bf16")};
  std::vector<RadParam>draft_qp={pi("M",M),pi("n",F),pi("group",128),ps("dtype","bf16")};
  std::vector<RadTensor>dt={ft[4],ft[5],dn[0].w.t,dn[0].scale.t,tensor(out,RAD_BF16,M,K),RadTensor{},dn[0].ref.t};
  RadArgs da{};da.t=dt.data();da.n_t=dt.size();da.p=dp.data();da.n_p=dp.size();da.world_size=1;
  const int64_t scratchbytes=gemm->scratch?gemm->scratch(&da):0;void*scratch=scratchbytes?alloc(scratchbytes):nullptr;
  int active_layer=0;
  auto set_layer=[&](int l){active_layer=l;gt[2]=ft[2]=gu[l].w.t;gt[3]=ft[3]=gu[l].scale.t;gt[6]=ft[6]=gu[l].ref.t;dt[2]=dn[l].w.t;dt[3]=dn[l].scale.t;dt[6]=dn[l].ref.t;};
  auto stage=[&](bool fold){if(fold)launch(fused,ft,fp,stream);else{launch(gemm,gt,gp,stream);if(active_layer>=target_layers){launch(silu,draft_act,draft_ap,stream);launch(quant,draft_quant,draft_qp,stream);}else launch(gate,act,ap,stream);}};
  auto full=[&](bool fold){stage(fold);launch(gemm,dt,dp,stream,scratch,scratchbytes);};
  auto select=[&](const Variant&v){fp[fp.size()-3].ival=v.rows;fp[fp.size()-2].ival=v.nt;fp.back().ival=v.dual;};
  for(int pattern=0;pattern<3;++pattern){std::vector<uint16_t>hx((size_t)M*K);for(size_t j=0;j<hx.size();++j)hx[j]=bf(pattern==0?sinf(j*.019f):pattern==1?0.f:20.f*sinf(j*.13f));
   ck(rad_memcpy_async(x,hx.data(),hx.size()*2,stream));launch(quant,qt,qp,stream);ck(rad_stream_sync(stream));
   for(int l=0;l<nl;++l){set_layer(l);full(false);ck(rad_stream_sync(stream));auto bq=readback(fq,(size_t)M*F,stream),bs=readback(fs,(size_t)M*F/128*4,stream),by=readback(out,(size_t)M*K*2,stream);
    for(const auto&v:variants){select(v);full(true);ck(rad_stream_sync(stream));
     if(bq!=readback(fq,bq.size(),stream)||bs!=readback(fs,bs.size(),stream)||by!=readback(out,by.size(),stream))
      throw std::runtime_error("byte parity M="+std::to_string(M)+" layer="+std::to_string(l)+" pattern="+std::to_string(pattern)+" mode="+v.name);
    }
   }
  }
  // Reset to ordinary bounded BF16 input; quantization is common and precomputed.
  std::vector<uint16_t>hx((size_t)M*K);for(size_t j=0;j<hx.size();++j)hx[j]=bf(sinf(j*.019f));ck(rad_memcpy_async(x,hx.data(),hx.size()*2,stream));launch(quant,qt,qp,stream);ck(rad_stream_sync(stream));
  for(const auto&v:variants)
   printf("{\"kind\":\"correctness\",\"M\":%d,\"real_layers\":%d,\"patterns\":3,\"mode\":\"%s\",\"row_tile\":%d,\"nt\":%d,\"q_scale_and_down_bf16_byte_parity\":true}\n",M,nl,v.name,v.rows,v.nt);
  for(int scope=0;scope<2;++scope)for(int variant:timing_order){
   const bool fold=variant>=0;
   if(fold)select(variants[variant]);
   const Variant v=fold?variants[variant]:Variant{8,1,"baseline"};
   auto body=[&]{for(int l=0;l<nl;++l){set_layer(l);if(scope)full(fold);else stage(fold);}};
   for(int i=0;i<2;++i) { body(); }
   ck(rad_stream_sync(stream));ck(rad::tape_begin());body();auto tape=rad::tape_end(true);if(!tape)throw std::runtime_error("native tape capture");ck(rad_stream_sync(stream));
   const int records=rad::tape_len(tape);RadEvent a=nullptr,b=nullptr;ck(rad_event_create(&a));ck(rad_event_create(&b));ck(rad_event_record(a,stream));
   for(int i=0;i<replays;++i) { ck(rad::tape_play(tape,0,records)); }
   ck(rad_event_record(b,stream));ck(rad_event_sync(b));float ms=0;ck(rad_event_elapsed_ms(a,b,&ms));
   printf("{\"kind\":\"native_mxfp4_timing\",\"M\":%d,\"scope\":\"%s\",\"mode\":\"%s\",\"row_tile\":%d,\"nt\":%d,\"us_per_layer\":%.6f,\"round_robin_layers\":%d,\"weight_bytes\":%zu,\"tape_records\":%d}\n",M,scope?"gate_up_through_down":"gate_up_through_quant",v.name,v.rows,v.nt,ms*1000/(replays*nl),nl,wbytes,records);
   rad_event_destroy(a);rad_event_destroy(b);rad::tape_destroy(tape);
  }
  if(scratch) { rad_dev_free(scratch,RAD_MEM_DEVICE); }
  for(void*p:{x,aq,as,g,fq,fs,out,ff})rad_dev_free(p,RAD_MEM_DEVICE);
 }
 for(auto*list:{&gu,&dn})for(auto&w:*list)for(auto*p:{&w.w,&w.scale,&w.ref})rad_dev_free(p->t.data,RAD_MEM_DEVICE);
 rad_stream_destroy(stream);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
