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
static void launch(const RadKernelInfo*r,std::vector<RadTensor>&t,std::vector<RadParam>&p,RadStream stream){RadArgs a{};a.t=t.data();a.n_t=t.size();a.p=p.data();a.n_p=p.size();a.world_size=1;ck(r->launch(&a,stream));}
int main(int argc,char**argv){try{
 if(argc<3){fprintf(stderr,"usage: rad-native-fp8-layout PLUGIN MODEL [--old-proof]\n");return 2;}
 const bool oldproof=argc>3&&!strcmp(argv[3],"--old-proof");
 if(argc>3&&!oldproof)throw std::runtime_error("unknown layout fixture option");
 setenv("RADIANCE_EXP_FP8_HEAD_ALIGN",oldproof?"0":"1",1);
 unsetenv("RADIANCE_EXP_FP8_HEAD_SCALE_LDS");
 ck(rad_dev_set(0));if(rad::device_is_host()||strcmp(rad::device_backend_name(),"aql"))throw std::runtime_error("native AQL required");
 void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());
 auto count=(int(*)())dlsym(h,"rad_kernel_count");auto at=(const RadKernelInfo*(*)(int))dlsym(h,"rad_kernel_at");
 using Head=int(*)(long,long,long,int,int,int,int,int,int,long);
 auto head=(Head)dlsym(h,"r4d_logits_gemm_fp8");if(!count||!at||!head)throw std::runtime_error("plugin exports");
 const RadKernelInfo*row=nullptr;for(int i=0;i<count();++i)if(!strcmp(at(i)->name,"logits_gemm_fp8"))row=at(i);
 if(!row||!row->layout||!row->relayout||!row->unrelayout)throw std::runtime_error("FP8 logits layout missing");
 RadStream stream=nullptr;ck(rad_stream_create(&stream,0));rad::RadFile file;ck(file.open(argv[2]));const auto*e=file.find("output.weight");
 if(!e||e->rank!=2){throw std::runtime_error("actual output.weight missing");}
 const int N=e->shape[0],K=e->shape[1];
 const auto&enc=file.encoding(*e);int ci=-1,si=-1;for(int i=0;i<enc.n_planes;++i){if(!strcmp(enc.plane[i].role,"codes"))ci=i;if(!strcmp(enc.plane[i].role,"scale"))si=i;}
 if(ci<0||si<0||enc.plane[ci].dtype!=RAD_F8E4M3||enc.plane[si].dtype!=RAD_BF16||K%128)throw std::runtime_error("head must be block128 FP8 with BF16 scales");
 RadTensor planes[]={tensor((void*)file.data(file.plane(*e,ci)),RAD_F8E4M3,N,K),tensor((void*)file.data(file.plane(*e,si)),RAD_BF16,(N+127)/128,(K+127)/128)};int selected[]={ci,si};
 std::vector<RadParam>p={pi("M",8),pi("n_vocab",N),pi("n_embd",K),ps("dtype","bf16")};RadLayout layout{};
 ck(row->layout(p.data(),p.size(),1,&enc,selected,planes,2,&layout));const int stride=layout.shape[1];
 if(oldproof){const int expected=(K+2*(K/128)+15)/16*16;
  if(strcmp(layout.tag,"r4d.fp8lm.b128")||stride!=expected)throw std::runtime_error("old layout identity mismatch");
  printf("{\"kind\":\"old_layout_proof\",\"tag\":\"%s\",\"stride\":%d,\"N\":%d,\"K\":%d,\"bytes\":%lld}\n",layout.tag,stride,N,K,(long long)layout.bytes);rad_stream_destroy(stream);return 0;
 }
 std::vector<unsigned char>host(layout.bytes);ck(row->relayout(p.data(),p.size(),1,&enc,selected,planes,2,host.data(),host.size()));
 const int oldstride=(K+2*(K/128)+15)/16*16;
 if(strcmp(layout.tag,"r4d.fp8lm.b128.a128")||stride!=(oldstride+127)/128*128)throw std::runtime_error("new layout tag/stride mismatch");
 // Full canonical roundtrip, not a sample of rows or FP32 reconstruction.
 std::vector<unsigned char>codes((size_t)N*K),scales((size_t)((N+127)/128)*((K+127)/128)*2);
 RadTensor canonical_out[]={tensor(codes.data(),RAD_F8E4M3,N,K),tensor(scales.data(),RAD_BF16,(N+127)/128,(K+127)/128)};
 ck(row->unrelayout(p.data(),p.size(),1,&enc,selected,host.data(),host.size(),canonical_out,2));
 if(memcmp(codes.data(),planes[0].data,codes.size())||memcmp(scales.data(),planes[1].data,scales.size()))throw std::runtime_error("canonical plane roundtrip mismatch");
 codes.clear();codes.shrink_to_fit();scales.clear();scales.shrink_to_fit();
 std::vector<unsigned char>oldhost((size_t)N*oldstride);
 // Build the old-format oracle directly from canonical planes, independently
 // of the new layout's output and inverse mapping.
 for(int r=0;r<N;++r){
  memcpy(oldhost.data()+(size_t)r*oldstride,(const unsigned char*)planes[0].data+(size_t)r*K,K);
  memcpy(oldhost.data()+(size_t)r*oldstride+K,(const unsigned char*)planes[1].data+(size_t)(r/128)*(K/128)*2,(K/128)*2);
 }
 void*w=alloc(host.size()),*oldw=alloc(oldhost.size());ck(rad_memcpy_async(w,host.data(),host.size(),stream));ck(rad_memcpy_async(oldw,oldhost.data(),oldhost.size(),stream));ck(rad_stream_sync(stream));
 host.clear();host.shrink_to_fit();oldhost.clear();oldhost.shrink_to_fit();
 const RadKernelInfo*rerank=nullptr;for(int i=0;i<count();++i)if(!strcmp(at(i)->name,"logit_rerank"))rerank=at(i);
 using Explicit=int(*)(long,long,long,long,long,long,int,int,long,long,long,long,long);
 auto reference=(Explicit)dlsym(h,"r4d_logit_rerank_explicit_stride");if(!rerank||!reference)throw std::runtime_error("rerank fixture entrypoints missing");
 RadLayout rl{};ck(rerank->layout(p.data(),p.size(),1,&enc,selected,planes,2,&rl));
 if(strcmp(rl.tag,layout.tag)||rl.bytes!=layout.bytes)throw std::runtime_error("head/rerank layout identity disagrees");
 printf("{\"kind\":\"layout\",\"old_tag\":\"r4d.fp8lm.b128\",\"new_tag\":\"%s\",\"N\":%d,\"K\":%d,\"old_stride\":%d,\"new_stride\":%d,\"canonical_codes_and_scales_byte_roundtrip\":true,\"head_rerank_layout_identity_matches\":true}\n",layout.tag,N,K,oldstride,stride);
 unsetenv("R4D_LM_WMMA");unsetenv("R4D_LM_FKB");unsetenv("R4D_LM_RB");
 for(int M=1;M<=8;++M){void*x=alloc((size_t)M*K*2);std::vector<uint16_t>hx((size_t)M*K);
  for(int pattern=0;pattern<3;++pattern){for(size_t j=0;j<hx.size();++j)hx[j]=bf(pattern==0?sinf(j*.019f):pattern==1?0.f:20.f*sinf(j*.13f));ck(rad_memcpy_async(x,hx.data(),hx.size()*2,stream));
   // Full logit arithmetic is identical; only the stored row pitch changes.
   void*logits=alloc((size_t)M*N*4);
   if(head((long)x,(long)oldw,(long)logits,M,K,N,K,N,oldstride,(long)stream))throw std::runtime_error("old head launch");
   auto fullref=readback(logits,(size_t)M*N*4,stream);
   std::vector<RadTensor>ht={tensor(x,RAD_BF16,M,K),tensor(w,RAD_F8E4M3,N,K),tensor(logits,RAD_F32,M,N)};
   launch(row,ht,p,stream);if(fullref!=readback(logits,fullref.size(),stream))throw std::runtime_error("new layout full-F32 logits mismatch");rad_dev_free(logits,RAD_MEM_DEVICE);
   for(int R:{1,8,32}){std::vector<int>ids((size_t)M*R);for(int m=0;m<M;++m)for(int r=0;r<R;++r){int id=(int)(((size_t)m*7853+r*127)%N);if(r==0)id=0;if(r==1)id=127;if(r==2)id=128;if(r==3)id=N-1;if(r==4)id=-1;if(r==5)id=N;if(r==6)id=128;ids[(size_t)m*R+r]=id;}
    void*in=alloc(ids.size()*4),*oi=alloc(ids.size()*4),*ov=alloc(ids.size()*4),*op=alloc(ids.size()*8);ck(rad_memcpy_async(in,ids.data(),ids.size()*4,stream));
    ck(reference((long)x,(long)in,(long)oldw,(long)oi,(long)ov,(long)op,M,R,K,0,N,oldstride,(long)stream));
    auto bi=readback(oi,ids.size()*4,stream),bv=readback(ov,ids.size()*4,stream),bp=readback(op,ids.size()*8,stream);
    std::vector<RadTensor>rt={tensor(x,RAD_BF16,M,K),tensor(w,RAD_F8E4M3,N,K),tensor(in,RAD_I32,M,R),tensor(oi,RAD_I32,M,R),tensor(ov,RAD_F32,M,R),tensor(op,RAD_F32,M,R*2)};
    std::vector<RadParam>rp={pi("M",8),pi("R",R),pi("n_embd",K),pi("n_vocab",N),pi("vocab_off",0)};launch(rerank,rt,rp,stream);
    if(bi!=readback(oi,bi.size(),stream)||bv!=readback(ov,bv.size(),stream)||bp!=readback(op,bp.size(),stream))throw std::runtime_error("rerank scores/indices/pairs byte mismatch");
    printf("{\"kind\":\"rerank_correctness\",\"M\":%d,\"R\":%d,\"pattern\":%d,\"score_index_pair_byte_parity\":true}\n",M,R,pattern);
    for(void*q:{in,oi,ov,op})rad_dev_free(q,RAD_MEM_DEVICE);
   }
  }
  printf("{\"kind\":\"head_correctness\",\"M\":%d,\"patterns\":3,\"full_F32_byte_parity\":true}\n",M);rad_dev_free(x,RAD_MEM_DEVICE);
 }
 rad_dev_free(w,RAD_MEM_DEVICE);rad_dev_free(oldw,RAD_MEM_DEVICE);rad_stream_destroy(stream);return 0;
}catch(const std::exception&e){fprintf(stderr,"native FP8 layout failure: %s\n",e.what());return 1;}}
