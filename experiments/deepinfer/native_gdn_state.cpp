// Synthetic actual-shape anchored C1 GDN fused-convolution state-cache policy fixture.
#include "rad_abi.h"
#include "rad_device.h"
#include "device/device.h"
#include "format/radfile.h"
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
static void ck(int x) { if(x<0) throw std::runtime_error("status="+std::to_string(x)+" "+rad_dev_last_error()); }
static RadParam pi(const char*k,int v) { RadParam p{};p.key=k;p.kind=RAD_P_INT;p.ival=v;return p; }
static RadParam ps(const char*k,const char*v) { RadParam p{};p.key=k;p.kind=RAD_P_STR;p.sval=v;return p; }
static RadTensor tensor(void*p,int m,int n) { RadTensor t{};t.data=p;t.dtype=RAD_BF16;t.rank=2;t.shape[0]=m;t.shape[1]=n;t.stride[0]=n;t.stride[1]=1;return t; }
static uint16_t bf(float x) { uint32_t u;memcpy(&u,&x,4);return (u+0x7fff+((u>>16)&1))>>16; }
struct Guard {
 void* base;void* data;size_t bytes;std::vector<unsigned char> initial;
 Guard(size_t n):bytes(n),initial(n+128,0xa5) { base=rad_dev_alloc(n+128,RAD_MEM_DEVICE);if(!base)throw std::runtime_error("allocation");data=(char*)base+64; }
 ~Guard(){rad_dev_free(base,RAD_MEM_DEVICE);}
 void upload(RadStream s){ck(rad_memcpy_async(base,initial.data(),initial.size(),s));}
 std::vector<unsigned char> read(RadStream s){std::vector<unsigned char> v(initial.size());ck(rad_memcpy_async(v.data(),base,v.size(),s));ck(rad_stream_sync(s));return v;}
 void check(const std::vector<unsigned char>&v,bool readonly) { for(size_t i=0;i<v.size();++i)if((readonly||i<64||i>=64+bytes)&&v[i]!=initial[i])throw std::runtime_error("input/output canary changed at byte "+std::to_string(i)); }
};
static RadParam pf(const char*k,double v){RadParam p{};p.key=k;p.kind=RAD_P_F64;p.dval=v;return p;}
static RadTensor view(void*p,int dt,std::initializer_list<int64_t>shape){RadTensor t{};t.data=p;t.dtype=dt;t.rank=shape.size();int i=0;for(auto n:shape)t.shape[i++]=n;int64_t stride=1;for(i=t.rank-1;i>=0;--i){t.stride[i]=stride;stride*=t.shape[i];}return t;}
struct Layer {
 static constexpr int H=48,HG=16,T=8,D=10240,V=6144,SH=16384;
 std::vector<Guard*>f;std::vector<RadTensor> t;
 Layer(RadStream s,int layer){
  auto add=[&](int dt,std::initializer_list<int64_t>shape){size_t n=1;for(auto x:shape)n*=x;size_t width=dt==RAD_BF16?2:dt==RAD_F8E4M3?1:4;auto*g=new Guard(n*width);std::fill(g->initial.begin()+64,g->initial.end()-64,0);f.push_back(g);t.push_back(view(g->data,dt,shape));};
  add(RAD_BF16,{T,D});add(RAD_BF16,{D,4});t.push_back({});f.push_back(nullptr);
  add(RAD_BF16,{1,D,10});add(RAD_I32,{1});add(RAD_BF16,{T,H});add(RAD_BF16,{T,H});
  add(RAD_F32,{H});add(RAD_F32,{H});add(RAD_F32,{2,H,SH});add(RAD_I32,{1,8});add(RAD_I32,{1});add(RAD_I32,{2});
  add(RAD_BF16,{T,H,128});add(RAD_F32,{128});add(RAD_BF16,{T,H,128});add(RAD_F8E4M3,{T,V});add(RAD_F32,{T,H});
  for(int field:{0,1,3,5,6,13})for(size_t j=0;j<f[field]->bytes/2;++j){float v=.1f*std::sin((float)(j+layer)*.017f);auto x=bf(v);memcpy(f[field]->initial.data()+64+j*2,&x,2);}
  for(int field:{7,8,14})for(size_t j=0;j<f[field]->bytes/4;++j){float x=field==14?1.f:field==7?-2.f:0.f;memcpy(f[field]->initial.data()+64+j*4,&x,4);}
  int idx[8]={0,0,0,1,1,1,1,1},cu[2]={0,T},acc=1;memcpy(f[10]->initial.data()+64,idx,sizeof(idx));memcpy(f[11]->initial.data()+64,&acc,4);memcpy(f[12]->initial.data()+64,cu,8);
  reset(s);
 }
 ~Layer(){for(auto*g:f)delete g;}
 void reset(RadStream s){for(auto*g:f)if(g)g->upload(s);}
 void accepted(int n,RadStream s){memcpy(f[11]->initial.data()+64,&n,4);f[11]->upload(s);}
 std::vector<std::vector<unsigned char>>snapshot(RadStream s){std::vector<std::vector<unsigned char>>r;for(int i:{3,9,15,16,17}){auto v=f[i]->read(s);f[i]->check(v,false);r.push_back(std::move(v));}return r;}
 void readonly(RadStream s){for(int i:{0,1,4,5,6,7,8,10,11,12,13,14})f[i]->check(f[i]->read(s),true);}
};
int main(int argc,char**argv){try{
 if(argc<2){fprintf(stderr,"usage: rad-native-gdn-state PLUGIN [layers=48] [replays=20] [repeat=0]\n");return 2;}
 int nl=argc>2?atoi(argv[2]):48,replays=argc>3?atoi(argv[3]):20,repeat=argc>4?atoi(argv[4]):0;if(nl<1||nl>48||replays<1||repeat<0)throw std::runtime_error("invalid arguments");
 setenv("RADIANCE_GDN_ANCHOR","1",1);ck(rad_dev_set(0));if(rad::device_is_host()||strcmp(rad::device_backend_name(),"aql"))throw std::runtime_error("native AQL required");
 void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());auto count=(int(*)())dlsym(h,"rad_kernel_count");auto at=(const RadKernelInfo*(*)(int))dlsym(h,"rad_kernel_at");if(!count||!at)throw std::runtime_error("catalogue missing");
 const RadKernelInfo*row=nullptr;for(int i=0;i<count();++i)if(!strcmp(at(i)->op,"gdn_conv_recurrent_update"))row=at(i);if(!row)throw std::runtime_error("fused GDN row missing");
 RadStream s=nullptr;ck(rad_stream_create(&s,0));std::vector<Layer*>layers;for(int l=0;l<nl;++l)layers.push_back(new Layer(s,l));ck(rad_stream_sync(s));
 std::vector<RadParam>p={pi("q_len",8),pi("head_k",128),pi("head_v",128),pi("conv_width",4),pi("n_head_v",48),pf("scale",1./std::sqrt(128.)),pf("eps",1e-6),ps("act","silu"),ps("state_form","anchor"),pi("store_nt",0)};
 auto invoke=[&](Layer*l,int mode){p.back().ival=mode;RadArgs a{};a.t=l->t.data();a.n_t=l->t.size();a.p=p.data();a.n_p=p.size();a.world_size=1;ck(row->launch(&a,s));};
 printf("{\"kind\":\"metadata\",\"scope\":\"synthetic_actual_shape_C1_anchor_conv_norm_quant\",\"layers\":%d,\"heads\":48,\"key_heads\":16,\"tokens\":8,\"state_fp32\":true,\"state_slots_per_layer\":2,\"replays\":%d,\"repeat\":%d,\"caveat\":\"component only; following GEMM cache effects not measured, no page-moving caller tested\"}\n",nl,replays,repeat);
 for(int l=0;l<nl;++l){std::vector<std::vector<std::vector<unsigned char>>>ref;
  for(int mode=0;mode<3;++mode){layers[l]->reset(s);for(int acc=1;acc<=8;++acc){layers[l]->accepted(acc,s);invoke(layers[l],mode);auto got=layers[l]->snapshot(s);if(mode==0)ref.push_back(std::move(got));else if(got!=ref[acc-1])throw std::runtime_error("state/conv/output/quant byte mismatch layer="+std::to_string(l)+" accepted="+std::to_string(acc)+" mode="+std::to_string(mode));}layers[l]->readonly(s);}
 }
 printf("{\"kind\":\"correctness\",\"layers\":%d,\"accepted_offsets\":8,\"modes\":3,\"full_state_factors_convstate_bf16_fp8_scales_byte_mismatches\":0,\"canaries\":true}\n",nl);
 for(int order=0;order<3;++order){int mode=(order+repeat)%3;if(repeat%2)mode=(3-mode)%3;for(auto*l:layers)l->reset(s);for(auto*l:layers)invoke(l,mode);ck(rad_stream_sync(s));
  ck(rad::tape_begin());for(auto*l:layers)invoke(l,mode);auto tape=rad::tape_end(true);if(!tape)throw std::runtime_error("capture failed");ck(rad_stream_sync(s));RadEvent a=nullptr,b=nullptr;ck(rad_event_create(&a));ck(rad_event_create(&b));ck(rad_event_record(a,s));for(int r=0;r<replays;++r)ck(rad::tape_play(tape,0,rad::tape_len(tape)));ck(rad_event_record(b,s));ck(rad_event_sync(b));float ms=0;ck(rad_event_elapsed_ms(a,b,&ms));printf("{\"kind\":\"native_gdn_state_timing\",\"store_nt\":%d,\"layers\":%d,\"us_per_layer\":%.6f,\"tape_records\":%d}\n",mode,nl,ms*1000/(nl*replays),rad::tape_len(tape));rad_event_destroy(a);rad_event_destroy(b);rad::tape_destroy(tape);
 }
 for(auto*l:layers)delete l;rad_stream_destroy(s);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
