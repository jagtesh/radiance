// Native AQL real-weight MXFP4 projection LDS-table experiment.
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
#include <set>
struct Projection {
 Weight w; void *x=nullptr,*q=nullptr,*sc=nullptr,*y=nullptr,*scratch=nullptr;
 int64_t scratchbytes=0; std::vector<RadTensor> qt,t; std::vector<RadParam> qp,p;
};
int main(int argc,char**argv){try{
 if(argc<3){fprintf(stderr,"usage: rad-native-mxfp4-projection PLUGIN MODEL [max_weights=8;0=all] [replays=20] [order=0|1|2] [--sweep]\n");return 2;}
 const int limit=argc>3?atoi(argv[3]):8,replays=argc>4?atoi(argv[4]):20,order=argc>5?atoi(argv[5]):0;
 const bool sweep=argc>6&&!strcmp(argv[6],"--sweep");
 if(argc>6&&!sweep)throw std::runtime_error("unknown fixture option");
 struct Mode{std::string name;int lds,bk,nt;};
 std::vector<Mode>modes={{"baseline",0,0,0},{"lds",1,0,0}};
 if(sweep)for(int bk:{64,128})for(int nt:{1,2})for(int lds:{0,1})modes.push_back({"bk"+std::to_string(bk)+"_nt"+std::to_string(nt)+"_lds"+std::to_string(lds),lds,bk,nt});
 if(limit<0||replays<1||order<0||order>2)throw std::runtime_error("invalid fixture arguments");
 ck(rad_dev_set(0));if(rad::device_is_host()||strcmp(rad::device_backend_name(),"aql"))throw std::runtime_error("native AQL required");
 void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());
 auto count=(int(*)())dlsym(h,"rad_kernel_count");auto at=(const RadKernelInfo*(*)(int))dlsym(h,"rad_kernel_at");if(!count||!at)throw std::runtime_error("plugin catalogue");
 auto find=[&](const char*n){for(int i=0;i<count();++i)if(!strcmp(at(i)->name,n))return at(i);throw std::runtime_error(n);};
 auto gemm=find("gemm_mxfp4a8_decode"),quant=find("quant_act_fp8");RadStream stream=nullptr;ck(rad_stream_create(&stream,0));
 rad::RadFile model;ck(model.open(argv[2]));std::vector<Projection> cases;std::set<std::pair<int,int>>shapes;size_t bytes=0;
 for(int64_t i=0;i<model.entry_count();++i){const auto&e=model.entry(i);const std::string name=model.str(e.name);
  if(e.rank!=2||e.shape[0]<16||e.shape[0]>36864||e.shape[0]%16||e.shape[1]%128||name.find("ffn_gate_up")!=std::string::npos)continue;
  if(name.rfind("blk.",0)!=0&&name.rfind("dflash.blk.",0)!=0)continue;
  const auto&enc=model.encoding(e);bool codes=false,scales=false;
  for(int j=0;j<enc.n_planes;++j){codes|=!strcmp(enc.plane[j].role,"codes")&&enc.plane[j].dtype==RAD_FP4E2M1;scales|=!strcmp(enc.plane[j].role,"scale")&&enc.plane[j].dtype==RAD_E8M0;}
  if(!codes||!scales)continue;
  if(limit&&shapes.count({(int)e.shape[0],(int)e.shape[1]}))continue;
  shapes.insert({(int)e.shape[0],(int)e.shape[1]});Projection c;c.w=weight(model,name,gemm,stream);bytes+=c.w.w.bytes+c.w.scale.bytes+c.w.ref.bytes;cases.push_back(std::move(c));
  if(limit&&(int)cases.size()>=limit)break;
 }
 if(cases.empty())throw std::runtime_error("no eligible real MXFP4 projection weights");
 printf("{\"kind\":\"metadata\",\"backend\":\"aql\",\"fixture_order\":%d,\"weights\":%zu,\"weight_bytes\":%zu,\"all_weights\":%s,\"weight_metadata\":\"declared_logical_shape_stored_dtype\",\"activation_source\":\"synthetic_bf16_actual_quant\",\"scope\":\"remaining_projections_without_gate_up\",\"replays\":%d}\n",order,cases.size(),bytes,limit?"false":"true",replays);
 printf("{\"kind\":\"sweep_metadata\",\"enabled\":%s,\"modes\":%zu,\"ks_policy\":\"original_auto_unchanged\",\"nonexact_policy\":\"record_and_exclude_timings\"}\n",sweep?"true":"false",modes.size());
 for(auto&c:cases)printf("{\"kind\":\"weight\",\"name\":\"%s\",\"N\":%d,\"K\":%d,\"weight_bytes\":%zu}\n",c.w.name.c_str(),c.w.N,c.w.K,c.w.w.bytes+c.w.scale.bytes+c.w.ref.bytes);
 for(int M=1;M<=8;++M){
  std::vector<std::vector<bool>> exact(cases.size(),std::vector<bool>(modes.size(),true));
  auto select=[&](Projection&c,size_t mode){c.p[5].ival=modes[mode].lds;c.p[6].ival=modes[mode].bk;c.p[7].ival=modes[mode].nt;};
  size_t weight_index=0;
  for(auto&c:cases){const int K=c.w.K,N=c.w.N;
   c.x=alloc((size_t)M*K*2);c.q=alloc((size_t)M*K);c.sc=alloc((size_t)M*K/128*4);c.y=alloc((size_t)M*N*2);
   c.qt={tensor(c.x,RAD_BF16,M,K),tensor(c.q,RAD_F8E4M3,M,K),tensor(c.sc,RAD_F32,M,K/128)};
   c.t={c.qt[1],c.qt[2],c.w.w.t,c.w.scale.t,tensor(c.y,RAD_BF16,M,N),RadTensor{},c.w.ref.t};
   c.qp={pi("M",M),pi("n",K),pi("group",128),ps("dtype","bf16")};
   c.p={pi("M",8),pi("N",N),pi("K",K),pi("group",32),ps("dtype","mxfp4a8"),pi("lut_lds",0),pi("bk",0),pi("nt",0),pi("ks",0)};
   RadArgs a{};a.t=c.t.data();a.n_t=c.t.size();a.p=c.p.data();a.n_p=c.p.size();a.world_size=1;
   c.scratchbytes=gemm->scratch?gemm->scratch(&a):0;c.scratch=c.scratchbytes?alloc(c.scratchbytes):nullptr;
   for(int pattern=0;pattern<4;++pattern){std::vector<uint16_t>x((size_t)M*K);for(size_t j=0;j<x.size();++j)x[j]=bf(pattern==0?sinf(j*.019f):pattern==1?0.f:pattern==2?20.f*sinf(j*.13f):((j/128)%3==0?0.f:ldexpf(sinf(j*.037f),(int)((j/128)%11)-5)));
    ck(rad_memcpy_async(c.x,x.data(),x.size()*2,stream));launch(quant,c.qt,c.qp,stream);
    select(c,0);launch(gemm,c.t,c.p,stream,c.scratch,c.scratchbytes);auto baseline=readback(c.y,(size_t)M*N*2,stream);
    for(size_t mode=1;mode<modes.size();++mode){select(c,mode);launch(gemm,c.t,c.p,stream,c.scratch,c.scratchbytes);
     if(baseline!=readback(c.y,baseline.size(),stream))exact[weight_index][mode]=false;
    }
   }
   printf("{\"kind\":\"correctness\",\"weight\":\"%s\",\"M\":%d,\"patterns\":4,\"bf16_byte_parity\":%s}\n",c.w.name.c_str(),M,exact[weight_index][1]?"true":"false");
   if(sweep)for(size_t mode=1;mode<modes.size();++mode)printf("{\"kind\":\"sweep_correctness\",\"weight\":\"%s\",\"M\":%d,\"mode\":\"%s\",\"bk\":%d,\"nt\":%d,\"lut_lds\":%d,\"ks\":\"original_auto\",\"patterns\":4,\"bf16_byte_parity\":%s}\n",c.w.name.c_str(),M,modes[mode].name.c_str(),modes[mode].bk,modes[mode].nt,modes[mode].lds,exact[weight_index][mode]?"true":"false");
   ++weight_index;
   std::vector<uint16_t>x((size_t)M*K);for(size_t j=0;j<x.size();++j)x[j]=bf(sinf(j*.019f));ck(rad_memcpy_async(c.x,x.data(),x.size()*2,stream));launch(quant,c.qt,c.qp,stream);
  }
  // Aggregate round-robin timing preserves the old JSON fields. Per-weight
  // sweep timings are separately labelled hot; they do not mimic model cache.
  const bool reverse=order==1||(order==2&&(M%2));
  for(size_t position=0;position<modes.size();++position){const size_t mode=reverse?modes.size()-1-position:position;
   const auto&v=modes[mode];bool all_exact=true;for(const auto&e:exact)all_exact=all_exact&&e[mode];
   if(!all_exact)printf("{\"kind\":\"rejected\",\"M\":%d,\"mode\":\"%s\",\"scope\":\"aggregate\",\"reason\":\"BF16_byte_parity_failed\"}\n",M,v.name.c_str());
   for(int which=-1;which<(sweep?(int)cases.size():0);++which){
    if(which<0&&!all_exact)continue;
    if(which>=0&&!exact[which][mode])continue;
    auto body=[&]{for(size_t i=0;i<cases.size();++i)if(which<0||i==(size_t)which){auto&c=cases[i];select(c,mode);launch(gemm,c.t,c.p,stream,c.scratch,c.scratchbytes);}};
    for(int i=0;i<2;++i){body();}ck(rad_stream_sync(stream));ck(rad::tape_begin());body();auto tape=rad::tape_end(true);if(!tape)throw std::runtime_error("native tape capture");ck(rad_stream_sync(stream));
    const int records=rad::tape_len(tape);RadEvent a=nullptr,b=nullptr;ck(rad_event_create(&a));ck(rad_event_create(&b));ck(rad_event_record(a,stream));
    for(int i=0;i<replays;++i){ck(rad::tape_play(tape,0,records));}ck(rad_event_record(b,stream));ck(rad_event_sync(b));float ms=0;ck(rad_event_elapsed_ms(a,b,&ms));
    if(which<0)printf("{\"kind\":\"timing\",\"M\":%d,\"mode\":\"%s\",\"lut_lds\":%d,\"order_position\":%zu,\"us_per_round\":%.6f,\"us_per_projection\":%.6f,\"tape_records\":%d,\"weight_bytes\":%zu,\"bk\":%d,\"nt\":%d,\"ks\":\"original_auto\",\"exact\":true}\n",M,v.name.c_str(),v.lds,position,ms*1000/replays,ms*1000/replays/cases.size(),records,bytes,v.bk,v.nt);
    else printf("{\"kind\":\"per_weight_timing\",\"scope\":\"hot_repeated_projection\",\"weight\":\"%s\",\"N\":%d,\"K\":%d,\"M\":%d,\"mode\":\"%s\",\"us_per_projection\":%.6f,\"bk\":%d,\"nt\":%d,\"lut_lds\":%d,\"ks\":\"original_auto\",\"exact\":true,\"tape_records\":%d}\n",cases[which].w.name.c_str(),cases[which].w.N,cases[which].w.K,M,v.name.c_str(),ms*1000/replays,v.bk,v.nt,v.lds,records);
    rad_event_destroy(a);rad_event_destroy(b);rad::tape_destroy(tape);
   }
  }
  for(auto&c:cases){for(void*p:{c.x,c.q,c.sc,c.y,c.scratch})if(p)rad_dev_free(p,RAD_MEM_DEVICE);c.scratch=nullptr;}
 }
 for(auto&c:cases)for(auto*p:{&c.w.w,&c.w.scale,&c.w.ref})rad_dev_free(p->t.data,RAD_MEM_DEVICE);
 rad_stream_destroy(stream);return 0;
}catch(const std::exception&e){fprintf(stderr,"native MXFP4 projection failure: %s\n",e.what());return 1;}}
