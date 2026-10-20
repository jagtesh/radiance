// Native AQL actual block-FP8 output.weight full-F32-logit experiment.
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
static uint16_t bf(float v){uint32_t u;memcpy(&u,&v,4);return (u+0x7fffu+((u>>16)&1u))>>16;}
static std::vector<unsigned char> readback(void*p,size_t bytes,RadStream s){std::vector<unsigned char>out(bytes);ck(rad_memcpy_async(out.data(),p,bytes,s));ck(rad_stream_sync(s));return out;}
int main(int argc,char**argv){try{
 if(argc<3){fprintf(stderr,"usage: rad-native-fp8-head PLUGIN MODEL [replays=10] [--aligned]\n");return 2;}
 const int replays=argc>3?atoi(argv[3]):10;const bool aligned=argc>4&&!strcmp(argv[4],"--aligned");
 if(replays<1||(argc>4&&!aligned))throw std::runtime_error("invalid fixture args");
 ck(rad_dev_set(0));if(rad::device_is_host()||strcmp(rad::device_backend_name(),"aql"))throw std::runtime_error("native AQL required");
 void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());
 auto count=(int(*)())dlsym(h,"rad_kernel_count");auto at=(const RadKernelInfo*(*)(int))dlsym(h,"rad_kernel_at");
 using Head=int(*)(long,long,long,int,int,int,int,int,int,long);
 auto head=(Head)dlsym(h,"r4d_logits_gemm_fp8");if(!count||!at||!head)throw std::runtime_error("plugin exports");
 const RadKernelInfo*row=nullptr;for(int i=0;i<count();++i)if(!strcmp(at(i)->name,"logits_gemm_fp8"))row=at(i);
 if(!row||!row->layout||!row->relayout)throw std::runtime_error("FP8 logits layout missing");
 RadStream stream=nullptr;ck(rad_stream_create(&stream,0));rad::RadFile file;ck(file.open(argv[2]));const auto*e=file.find("output.weight");
 if(!e||e->rank!=2){throw std::runtime_error("actual output.weight missing");}
 const int N=e->shape[0],K=e->shape[1];
 const auto&enc=file.encoding(*e);int ci=-1,si=-1;for(int i=0;i<enc.n_planes;++i){if(!strcmp(enc.plane[i].role,"codes"))ci=i;if(!strcmp(enc.plane[i].role,"scale"))si=i;}
 if(ci<0||si<0||enc.plane[ci].dtype!=RAD_F8E4M3||enc.plane[si].dtype!=RAD_BF16||K%128)throw std::runtime_error("head must be block128 FP8 with BF16 scales");
 RadTensor planes[]={tensor((void*)file.data(file.plane(*e,ci)),RAD_F8E4M3,N,K),tensor((void*)file.data(file.plane(*e,si)),RAD_BF16,(N+127)/128,(K+127)/128)};int selected[]={ci,si};
 std::vector<RadParam>p={pi("M",8),pi("n_vocab",N),pi("n_embd",K),ps("dtype","bf16")};RadLayout layout{};
 ck(row->layout(p.data(),p.size(),1,&enc,selected,planes,2,&layout));const int stride=layout.shape[1];const int padded=(stride+127)/128*128;
 std::vector<unsigned char>host(layout.bytes);ck(row->relayout(p.data(),p.size(),1,&enc,selected,planes,2,host.data(),host.size()));
 void*w=alloc(host.size());ck(rad_memcpy_async(w,host.data(),host.size(),stream));void*wa=nullptr;
 if(aligned){std::vector<unsigned char>pad((size_t)N*padded);for(int r=0;r<N;++r)memcpy(pad.data()+(size_t)r*padded,host.data()+(size_t)r*stride,stride);wa=alloc(pad.size());ck(rad_memcpy_async(wa,pad.data(),pad.size(),stream));}
 ck(rad_stream_sync(stream));host.clear();host.shrink_to_fit();
 printf("{\"kind\":\"metadata\",\"backend\":\"aql\",\"weight\":\"output.weight\",\"N\":%d,\"K\":%d,\"stride\":%d,\"padded_stride\":%d,\"aligned_variant\":%s,\"weight_bytes\":%lld,\"scale_encoding\":\"FP8_block128x128_BF16\",\"replays\":%d,\"correctness_layout\":\"padded_A_Kplus8_C_Nplus16_with_guards\",\"timing_layout\":\"production_contiguous_A_K_C_N\",\"timing_order\":\"baseline_then_scale_lds_then_aligned_then_combined\"}\n",N,K,stride,padded,aligned?"true":"false",(long long)N*stride,replays);
 // Clear unrelated pins so both paths use production default matvec/WMMA/FKB rules.
 unsetenv("R4D_LM_WMMA");unsetenv("R4D_LM_FKB");unsetenv("R4D_LM_RB");
 struct Mode{const char*name;bool lds,pad;};std::vector<Mode>modes; modes.reserve(4); modes.push_back({"baseline",false,false}); modes.push_back({"scale_lds",true,false});
 if(aligned){modes.push_back({"aligned",false,true});modes.push_back({"aligned_scale_lds",true,true});}
 for(int M=1;M<=8;++M){int ald=K+8,cld=N+16;const size_t outbytes=((size_t)M*cld+128)*4;
  void*a=alloc((size_t)M*ald*2),*c=alloc(outbytes);std::vector<unsigned char>sentinel(outbytes,0xA5);
  auto run=[&](const Mode&mode,int nr){setenv("RADIANCE_EXP_FP8_HEAD_SCALE_LDS",mode.lds?"1":"0",1);if(head((long)(uintptr_t)a,(long)(uintptr_t)(mode.pad?wa:w),(long)(uintptr_t)c,M,K,nr,ald,cld,mode.pad?padded:stride,(long)(uintptr_t)stream)!=0)throw std::runtime_error("head launch refused");};
  for(int pattern=0;pattern<3;++pattern){std::vector<uint16_t>x((size_t)M*ald);for(int m=0;m<M;++m)for(int k=0;k<K;++k)x[(size_t)m*ald+k]=bf(pattern==0?sinf((m*K+k)*.019f):pattern==1?0.f:20.f*sinf((m*K+k)*.13f));ck(rad_memcpy_async(a,x.data(),x.size()*2,stream));
   for(int nr:{N,N-1,N-127}){if(nr<1)continue;ck(rad_memcpy_async(c,sentinel.data(),outbytes,stream));run(modes[0],nr);auto baseline=readback(c,outbytes,stream);
    // Verify row-tail and allocation guards independently before byte comparison.
    auto guard=[&](const std::vector<unsigned char>&v){for(size_t i=0;i<v.size();++i){const size_t f=i/4;if((f>=(size_t)M*cld||f%cld>=(size_t)nr)&&v[i]!=0xA5)throw std::runtime_error("logits guard overwritten");}};guard(baseline);
    for(size_t j=1;j<modes.size();++j){ck(rad_memcpy_async(c,sentinel.data(),outbytes,stream));run(modes[j],nr);auto candidate=readback(c,outbytes,stream);guard(candidate);if(candidate!=baseline)throw std::runtime_error("F32 byte parity M="+std::to_string(M)+" N="+std::to_string(nr)+" pattern="+std::to_string(pattern)+" mode="+modes[j].name);}
   }
  }
  printf("{\"kind\":\"correctness\",\"M\":%d,\"patterns\":3,\"N_cases\":3,\"candidate_modes\":%zu,\"full_F32_byte_parity_and_guards\":true}\n",M,modes.size()-1);
  // Correctness deliberately covers strided rows and guards. Performance
  // must instead use the exact serving activation/logit strides.
  rad_dev_free(a,RAD_MEM_DEVICE);rad_dev_free(c,RAD_MEM_DEVICE);
  ald=K;cld=N;a=alloc((size_t)M*ald*2);c=alloc((size_t)M*cld*4);
  std::vector<uint16_t>x((size_t)M*ald);for(int m=0;m<M;++m)for(int k=0;k<K;++k)x[(size_t)m*ald+k]=bf(sinf((m*K+k)*.019f));ck(rad_memcpy_async(a,x.data(),x.size()*2,stream));
  for(const auto&mode:modes){run(mode,N);run(mode,N);ck(rad_stream_sync(stream));ck(rad::tape_begin());run(mode,N);auto tape=rad::tape_end(true);if(!tape)throw std::runtime_error("native capture failed");ck(rad_stream_sync(stream));const int records=rad::tape_len(tape);
   RadEvent begin=nullptr,end=nullptr;ck(rad_event_create(&begin));ck(rad_event_create(&end));ck(rad_event_record(begin,stream));for(int i=0;i<replays;++i){ck(rad::tape_play(tape,0,records));}ck(rad_event_record(end,stream));ck(rad_event_sync(end));float ms=0;ck(rad_event_elapsed_ms(begin,end,&ms));
   printf("{\"kind\":\"timing\",\"M\":%d,\"mode\":\"%s\",\"us_per_head\":%.6f,\"tape_records\":%d,\"stride\":%d,\"a_stride_elements\":%d,\"c_stride_elements\":%d,\"timing_layout\":\"production_contiguous\"}\n",M,mode.name,ms*1000/replays,records,mode.pad?padded:stride,ald,cld);
   rad_event_destroy(begin);rad_event_destroy(end);rad::tape_destroy(tape);
  }
  rad_dev_free(a,RAD_MEM_DEVICE);rad_dev_free(c,RAD_MEM_DEVICE);
 }
 rad_dev_free(w,RAD_MEM_DEVICE);if(wa)rad_dev_free(wa,RAD_MEM_DEVICE);rad_stream_destroy(stream);return 0;
}catch(const std::exception&e){fprintf(stderr,"native FP8 head failure: %s\n",e.what());return 1;}}
