#include "rad_abi.h"
#include "rad_device.h"
#include "device/device.h"
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <string>
static void ck(int r){if(r<0)throw std::runtime_error(std::to_string(r)+" "+rad_dev_last_error());}
static RadParam pi(const char*k,long long v){RadParam p{};p.key=k;p.kind=RAD_P_INT;p.ival=v;return p;}
static RadParam pf(const char*k,double v){RadParam p{};p.key=k;p.kind=RAD_P_F64;p.dval=v;return p;}
static RadParam ps(const char*k,const char*v){RadParam p{};p.key=k;p.kind=RAD_P_STR;p.sval=v;return p;}
static RadTensor t(void*p,unsigned dt,int m,int n,int ld){RadTensor r{};r.data=p;r.dtype=dt;r.rank=2;r.shape[0]=m;r.shape[1]=n;r.stride[0]=ld;r.stride[1]=1;return r;}
static uint16_t bf(float v){uint32_t u;memcpy(&u,&v,4);return (u+0x7fff+((u>>16)&1))>>16;}
int main(int argc,char**argv){try{
 if(argc!=2 && (argc!=3 || strcmp(argv[2],"--check-only")))return 2; const bool check_only=argc==3;ck(rad_dev_set(0));if(rad::device_is_host())throw std::runtime_error("GPU required");void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());auto count=(int(*)())dlsym(h,"rad_kernel_count");auto at=(const RadKernelInfo*(*)(int))dlsym(h,"rad_kernel_at");
 auto find=[&](const char*n){for(int i=0;i<count();++i)if(!strcmp(at(i)->name,n))return at(i);throw std::runtime_error(n);};auto norm=find("rmsnorm_bf16"),gather=find("gather_rows_bf16"),fused=find("rmsnorm_gather_bf16");RadStream s{};ck(rad_stream_create(&s,0));int checks=0;
 std::vector<RadParam> sp={pi("M",8),pi("n",5120),pf("eps",1e-6),ps("dtype","bf16")};
 if(!fused->opd_shape)throw std::runtime_error("missing operand shape callback");
 RadOpdDesc sx{},sw{},si{},sy{};ck(fused->opd_shape(sp.data(),sp.size(),0,&sx));ck(fused->opd_shape(sp.data(),sp.size(),1,&sw));ck(fused->opd_shape(sp.data(),sp.size(),2,&si));ck(fused->opd_shape(sp.data(),sp.size(),3,&sy));
 if(sx.shape[0]!=32 || sx.shape[1]!=5120 || sw.dtype!=RAD_F32 || sw.shape[0]!=5120 || si.dtype!=RAD_I32 || si.shape[0]!=8 || si.idx_max!=32 || sy.shape[0]!=8 || sy.shape[1]!=5120)throw std::runtime_error("operand shape/index contract");
 for(int n:{256,5120})for(int src:{1,8,64,256,2048})for(int out:{1,8})for(int wf:{0,1})for(int padded:{0,1}){
 const int ld=n+(padded?16:0),yl=n+(padded?32:0);std::vector<uint16_t>x(src*ld),gain(n);std::vector<float>fg(n);std::vector<int32_t>ix(out);
 for(size_t i=0;i<x.size();++i)x[i]=bf(sinf(i*.019f)*3.f);for(int j=0;j<n;++j){fg[j]=1.f+sinf(j*.01f)*.25f;gain[j]=bf(fg[j]);}for(int j=0;j<out;++j)ix[j]=j%4==0?-1:j%4==1?src:j%4==2?src-1:0;
 auto al=[&](size_t z){void*p=rad_dev_alloc(z,RAD_MEM_DEVICE);if(!p)throw std::runtime_error("alloc");return p;};void*dx=al(x.size()*2),*dw=al(n*4),*di=al(out*4),*tmp=al(x.size()*2),*dy=al(out*yl*2),*dz=al(out*yl*2);std::vector<uint16_t>can(out*yl,0x1234);
 ck(rad_memcpy_async(dx,x.data(),x.size()*2,s));ck(rad_memcpy_async(dw,wf?(void*)fg.data():(void*)gain.data(),n*(wf?4:2),s));ck(rad_memcpy_async(di,ix.data(),out*4,s));ck(rad_memcpy_async(dy,can.data(),can.size()*2,s));ck(rad_memcpy_async(dz,can.data(),can.size()*2,s));ck(rad_stream_sync(s));
 auto X=t(dx,RAD_BF16,src,n,ld),W=t(dw,wf?RAD_F32:RAD_BF16,1,n,n),I=t(di,RAD_I32,out,1,1),Y=t(dy,RAD_BF16,out,n,yl),Z=t(dz,RAD_BF16,out,n,yl),T=t(tmp,RAD_BF16,src,n,ld);
 std::vector<RadParam>p={pi("M",src),pi("n",n),pf("eps",1e-6),pf("wadd",.125),pf("mult",.75),ps("dtype","bf16")},q=p;q[0].ival=out;
 auto launch=[&](const RadKernelInfo*r,std::vector<RadTensor>v,std::vector<RadParam>&p){RadArgs a{};a.t=v.data();a.n_t=v.size();a.p=p.data();a.n_p=p.size();a.world_size=1;ck(r->launch(&a,s));};
 auto body=[&](bool f){if(f)launch(fused,{X,W,I,Z},q);else{launch(norm,{X,W,T},p);launch(gather,{T,I,Y},q);}};
 body(false);body(true);ck(rad_stream_sync(s));std::vector<uint16_t>a(can.size()),b(can.size());ck(rad_memcpy_async(a.data(),dy,a.size()*2,s));ck(rad_memcpy_async(b.data(),dz,b.size()*2,s));ck(rad_stream_sync(s));if(a!=b)throw std::runtime_error("bitwise norm/gather mismatch src="+std::to_string(src)+" n="+std::to_string(n));++checks;
 // Time representative serving width with one selected valid row; invalid-index tests stay above.
 if(!check_only && n==5120 && out==1 && wf==1 && !padded){ix[0]=src-1;ck(rad_memcpy_async(di,ix.data(),4,s));ck(rad_stream_sync(s));for(bool f:{false,true}){body(f);ck(rad_stream_sync(s));ck(rad::tape_begin());for(int j=0;j<16;++j)body(f);auto tape=rad::tape_end(true);if(!tape)throw std::runtime_error("capture");ck(rad_stream_sync(s));RadEvent e{},z{};ck(rad_event_create(&e));ck(rad_event_create(&z));ck(rad_event_record(e,s));for(int j=0;j<20;++j)ck(rad::tape_play(tape,0,rad::tape_len(tape)));ck(rad_event_record(z,s));ck(rad_event_sync(z));float ms=0;ck(rad_event_elapsed_ms(e,z,&ms));printf("{\"kind\":\"timing\",\"source_rows\":%d,\"out_rows\":1,\"mode\":\"%s\",\"us\":%.6f}\n",src,f?"fused":"baseline",ms*1000/320);rad_event_destroy(e);rad_event_destroy(z);rad::tape_destroy(tape);}}
 for(void*p:{dx,dw,di,tmp,dy,dz})rad_dev_free(p,RAD_MEM_DEVICE);
 }
 printf("{\"kind\":\"correctness\",\"cases\":%d,\"bitwise_and_padding_parity\":true,\"operand_shape_contract\":true}\n",checks);rad_stream_destroy(s);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
