// Actual BF16 GDN a|b weights, synthetic BF16 activations; component-only timings.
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
int main(int argc,char**argv){try {
 if(argc<3){fprintf(stderr,"usage: rad-native-bf16-side PLUGIN MODEL [layers=48] [replays=20] [repeat=0]\n");return 2;}
 int limit=argc>3?atoi(argv[3]):48,replays=argc>4?atoi(argv[4]):20,repeat=argc>5?atoi(argv[5]):0;
 if(limit<1||replays<1||repeat<0)throw std::runtime_error("invalid positive layers/replays or repeat");
 ck(rad_dev_set(0));if(rad::device_is_host()||strcmp(rad::device_backend_name(),"aql"))throw std::runtime_error("native AQL required");
 void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());
 auto count=(int(*)())dlsym(h,"rad_kernel_count");auto at=(const RadKernelInfo*(*)(int))dlsym(h,"rad_kernel_at");
 if(!count||!at)throw std::runtime_error("plugin catalogue missing");
 const RadKernelInfo*row=nullptr;for(int i=0;i<count();++i)if(!strcmp(at(i)->name,"gemm_bf16_nt_m16"))row=at(i);
 if(!row)throw std::runtime_error("gemm_bf16_nt_m16 missing");
 rad::RadFile model;ck(model.open(argv[2]));std::vector<const RadFileEntry*> entries;
 for(int64_t i=0;i<model.entry_count();++i){const auto&e=model.entry(i);std::string n=model.str(e.name);if(n.find(".ssm_ab.weight")!=std::string::npos){
  if(e.rank!=2||e.shape[0]!=96||e.shape[1]!=5120)throw std::runtime_error("expected actual N96 K5120 side projection: "+n);
  const auto&enc=model.encoding(e);if(enc.n_planes!=1||enc.plane[0].dtype!=RAD_BF16)throw std::runtime_error("expected plain BF16 weights");entries.push_back(&e);
 }}
 if(entries.empty())throw std::runtime_error("no ssm_ab weights");
 if((int)entries.size()>limit)entries.resize(limit);
 RadStream s=nullptr;ck(rad_stream_create(&s,0));std::vector<Guard*>weights;
 for(auto*e:entries){auto*w=new Guard(96*5120*2);memcpy(w->initial.data()+64,model.data(model.plane(*e,0)),w->bytes);w->upload(s);weights.push_back(w);}
 ck(rad_stream_sync(s));
 printf("{\"kind\":\"metadata\",\"scope\":\"actual_side_weights_synthetic_bf16_activations\",\"layers\":%zu,\"N\":96,\"K\":5120,\"WV\":1,\"SK\":20,\"MB\":1,\"replays\":%d,\"repeat\":%d,\"warning\":\"component timing is not model gain; events may include host submission gaps\"}\n",entries.size(),replays,repeat);
 for(int M: {1,2,3,4,5,6,7,8,9,16}){Guard a((size_t)M*5120*2),out((size_t)M*96*2);
  std::vector<RadParam>p={pi("M",M),pi("N",96),pi("K",5120),ps("dtype","bf16"),pi("side_specialized",0)};
  auto invoke=[&](int mode,size_t layer){p.back().ival=mode;std::vector<RadTensor>t={tensor(a.data,M,5120),tensor(weights[layer]->data,96,5120),tensor(out.data,M,96)};RadArgs args{};args.t=t.data();args.n_t=t.size();args.p=p.data();args.n_p=p.size();args.world_size=1;ck(row->launch(&args,s));};
  for(int pattern=0;pattern<3;++pattern){for(size_t i=0;i<a.bytes/2;++i){float v=pattern==0?0.f:pattern==1?std::sin((float)i*.037f):((i&1)?-1.f:1.f)*std::ldexp(1.f,(int)(i%15)-7);auto x=bf(v);memcpy(a.initial.data()+64+i*2,&x,2);}a.upload(s);
   for(size_t l=0;l<weights.size();++l){out.upload(s);invoke(0,l);auto base=out.read(s);out.check(base,false);out.upload(s);invoke(1,l);auto candidate=out.read(s);out.check(candidate,false);
    if(base!=candidate){for(size_t i=64;i<64+out.bytes;++i)if(base[i]!=candidate[i]){fprintf(stderr,"first mismatch M=%d pattern=%d layer=%s byte=%zu baseline=%u candidate=%u\n",M,pattern,model.str(entries[l]->name),i-64,base[i],candidate[i]);break;}throw std::runtime_error("byte parity failure");}
   }a.check(a.read(s),true);
  }
  printf("{\"kind\":\"correctness\",\"M\":%d,\"layers\":%zu,\"patterns\":3,\"bf16_byte_mismatches\":0,\"input_output_canaries\":true}\n",M,entries.size());
  if(M>8)continue; // Exercise fallback correctness without calling it a specialization timing.
  for(int order=0;order<2;++order){int mode=(order+repeat)%2;for(size_t l=0;l<weights.size();++l)invoke(mode,l);ck(rad_stream_sync(s));
   ck(rad::tape_begin());for(size_t l=0;l<weights.size();++l)invoke(mode,l);auto tape=rad::tape_end(true);if(!tape)throw std::runtime_error("capture failed");ck(rad_stream_sync(s));
   RadEvent begin=nullptr,end=nullptr;ck(rad_event_create(&begin));ck(rad_event_create(&end));ck(rad_event_record(begin,s));for(int r=0;r<replays;++r)ck(rad::tape_play(tape,0,rad::tape_len(tape)));ck(rad_event_record(end,s));ck(rad_event_sync(end));float ms=0;ck(rad_event_elapsed_ms(begin,end,&ms));
   printf("{\"kind\":\"native_bf16_side_timing\",\"M\":%d,\"mode\":\"%s\",\"layers\":%zu,\"us_per_layer\":%.6f,\"tape_records\":%d}\n",M,mode?"specialized":"baseline",entries.size(),ms*1000/(replays*weights.size()),rad::tape_len(tape));rad_event_destroy(begin);rad_event_destroy(end);rad::tape_destroy(tape);
  }
 }
 for(auto*w:weights){w->check(w->read(s),true);delete w;}rad_stream_destroy(s);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
