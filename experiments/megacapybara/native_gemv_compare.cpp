// Real-weight gemv parity and bounded, synchronous dispatch timing. GPU execution is external.
#include "rad_abi.h"
#include "rad_device.h"
#include "device/device.h"
#include "format/radfile.h"
#include <dlfcn.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static size_t device_bytes = 0;
static void ck(int rc) { if (rc < 0) throw std::runtime_error(std::string("status ") + std::to_string(rc) + " " + rad_dev_last_error()); }
static void* alloc(size_t n) {
  if (n > (size_t(512) << 20) - device_bytes) throw std::runtime_error("512 MiB device allocation cap");
  void* p = rad_dev_alloc(n, RAD_MEM_DEVICE); if (!p) throw std::runtime_error("allocation failed");
  device_bytes += n; return p;
}
static RadParam pi(const char* k, long long v) { RadParam p{}; p.key=k; p.kind=RAD_P_INT; p.ival=v; return p; }
static RadParam ps(const char* k, const char* v) { RadParam p{}; p.key=k; p.kind=RAD_P_STR; p.sval=v; return p; }
static RadTensor tensor(void* p, unsigned dt, int64_t m, int64_t n) {
  RadTensor t{}; t.data=p; t.dtype=dt; t.rank=2; t.shape[0]=m; t.shape[1]=n; t.stride[0]=n; t.stride[1]=1; return t;
}
static void launch(const RadKernelInfo* r, std::vector<RadTensor>& t, std::vector<RadParam>& p, RadStream s) {
  RadArgs a{}; a.t=t.data(); a.n_t=t.size(); a.p=p.data(); a.n_p=p.size(); a.world_size=1; ck(r->launch(&a,s));
}
struct Plugin {
  void* handle; int (*count)(); const RadKernelInfo* (*at)(int);
  explicit Plugin(const char* path) {
    handle=dlopen(path, RTLD_NOW|RTLD_LOCAL); if (!handle) throw std::runtime_error(dlerror());
    count=(int(*)())dlsym(handle,"rad_kernel_count"); at=(const RadKernelInfo*(*)(int))dlsym(handle,"rad_kernel_at");
    if (!count || !at) throw std::runtime_error("plugin catalogue missing");
  }
  const RadKernelInfo* find(const char* name) const {
    for (int i=0; i<count(); ++i) if (!strcmp(at(i)->name,name)) return at(i);
    throw std::runtime_error(std::string("missing row ")+name);
  }
};
struct Stored { RadTensor t{}; size_t bytes=0; };
struct Case { std::string name; int n,k; bool tail=false; Stored w,sc,ref; void *x,*q,*as,*y; };
static Stored stored(const rad::RadFile& file, const RadFileEntry& e, int operand, const RadKernelInfo* row, RadStream s, int n_override=0, int k_override=0) {
  const auto& enc=file.encoding(e); const char* role=operand==2 ? "codes" : "scale"; int index=-1;
  for (int i=0;i<enc.n_planes;++i) if (!strcmp(enc.plane[i].role,role)) index=i;
  if (index<0 || e.rank!=2) throw std::runtime_error("missing MXFP4 plane");
  const int n=n_override?n_override:e.shape[0], k=k_override?k_override:e.shape[1]; const auto& fp=file.plane(e,index);
  const size_t row_bytes=operand==2?k/2:k/32, source_row_bytes=operand==2?e.shape[1]/2:e.shape[1]/32;
  std::vector<unsigned char> subset;
  const unsigned char* source=(const unsigned char*)file.data(fp);
  if (n_override || k_override) { subset.resize(size_t(n)*row_bytes); for (int r=0;r<n;++r) memcpy(subset.data()+r*row_bytes,source+r*source_row_bytes,row_bytes); source=subset.data(); }
  RadTensor canonical=tensor((void*)source,enc.plane[index].dtype,n,operand==2?k:k/32);
  std::vector<RadParam> p={pi("M",8),pi("N",n),pi("K",k),pi("group",32),ps("dtype","mxfp4a8")};
  RadLayout layout{}; ck(row->layout(p.data(),p.size(),operand,&enc,&index,&canonical,1,&layout));
  std::vector<unsigned char> host(layout.bytes); ck(row->relayout(p.data(),p.size(),operand,&enc,&index,&canonical,1,host.data(),host.size()));
  Stored out; out.bytes=layout.bytes; out.t=tensor(alloc(out.bytes),layout.dtype,n,operand==2?k:k/32);
  ck(rad_memcpy_async(out.t.data,host.data(),host.size(),s)); ck(rad_stream_sync(s)); return out;
}
static uint16_t bf(float v) { uint32_t u; memcpy(&u,&v,4); return (u+0x7fffu+((u>>16)&1u))>>16; }
static std::vector<unsigned char> readback(void* p,size_t n,RadStream s) {
  std::vector<unsigned char> v(n); ck(rad_memcpy_async(v.data(),p,n,s)); ck(rad_stream_sync(s)); return v;
}
static std::vector<RadTensor> args(Case& c,int m) {
  return {tensor(c.q,RAD_F8E4M3,m,c.k),tensor(c.as,RAD_F32,m,c.k/128),c.w.t,c.sc.t,
          tensor(c.y,RAD_BF16,m,c.n),RadTensor{},c.ref.t};
}
static std::vector<RadParam> params(Case& c,int m) {
  return {pi("M",m),pi("N",c.n),pi("K",c.k),pi("group",32),ps("dtype","mxfp4a8")};
}
int main(int argc,char** argv) { try {
  if (argc!=4) { fprintf(stderr,"usage: native_gemv_compare BASELINE_PLUGIN CANDIDATE_PLUGIN MODEL\n"); return 2; }
  ck(rad_dev_set(0)); if (rad::device_is_host() || strcmp(rad::device_backend_name(),"aql")) throw std::runtime_error("native AQL required");
  Plugin base(argv[1]), candidate(argv[2]); auto bg=base.find("gemm_mxfp4a8_gemv"), cg=candidate.find("gemm_mxfp4a8_gemv");
  auto quant=base.find("quant_act_fp8"); RadStream stream=nullptr; ck(rad_stream_create(&stream,0));
  rad::RadFile file; ck(file.open(argv[3])); std::vector<Case> cases;
  for (int layer=0; layer<2; ++layer) for (const char* suffix : {"ffn_gate_up.weight","ffn_down.weight"}) {
    Case c{}; c.name="blk."+std::to_string(layer)+"."+suffix; const auto* e=file.find(c.name); if (!e) throw std::runtime_error("missing "+c.name);
    c.n=e->shape[0]; c.k=e->shape[1];
    if (!((c.n==34816 && c.k==5120) || (c.n==5120 && c.k==17408))) throw std::runtime_error("unexpected weight shape");
    c.w=stored(file,*e,2,bg,stream); c.sc=stored(file,*e,3,bg,stream); c.ref=stored(file,*e,6,bg,stream);
    c.x=alloc(size_t(16)*c.k*2); c.q=alloc(size_t(16)*c.k); c.as=alloc(size_t(16)*(c.k/128)*4); c.y=alloc(size_t(16)*c.n*2);
    cases.push_back(c);
  }
  size_t weight_bytes=0; for (const auto& c:cases) weight_bytes+=c.w.bytes+c.sc.bytes+c.ref.bytes;
  if (weight_bytes <= (size_t(64)<<20) || cases.size()<3) throw std::runtime_error("weight stream too small");
  const auto* tail_source=file.find("blk.0.ffn_gate_up.weight");
  for (int k : {128,256,1024,1152}) {
    Case c{}; c.name="tail_k"+std::to_string(k); c.n=16; c.k=k; c.tail=true;
    c.w=stored(file,*tail_source,2,bg,stream,c.n,k); c.sc=stored(file,*tail_source,3,bg,stream,c.n,k); c.ref=stored(file,*tail_source,6,bg,stream,c.n,k);
    c.x=alloc(size_t(16)*k*2); c.q=alloc(size_t(16)*k); c.as=alloc(size_t(16)*(k/128)*4); c.y=alloc(size_t(16)*c.n*2); cases.push_back(c);
  }
  printf("{\"kind\":\"metadata\",\"weights\":%zu,\"weight_bytes\":%zu,\"device_allocation_bytes\":%zu,\"device_allocation_cap\":536870912,\"layout\":\"production_logical_shape_stored_dtype\"}\n",cases.size(),weight_bytes,device_bytes);
  for (const auto& c:cases) printf("{\"kind\":\"weight\",\"name\":\"%s\",\"N\":%d,\"K\":%d}\n",c.name.c_str(),c.n,c.k);
  bool exact=true;
  for (int m : {1,4,8,16}) for (auto& c:cases) for (int pattern=0;pattern<4;++pattern) {
    // Per-row-scale inputs use finite E4M3 bytes directly, with some whole
    // zero rows and zero scales. This specialization is separate from the
    // production per-128 activation quantizer below.
    std::vector<unsigned char> row_q(size_t(m)*c.k);
    std::vector<float> row_sc(m);
    for (int row=0;row<m;++row) {
      const bool zero=pattern==1 || (pattern==3 && row%2==0);
      row_sc[row]=zero ? 0.f : ldexpf(1.f, (row+pattern)%7-3);
      for (int k=0;k<c.k;++k) row_q[size_t(row)*c.k+k]=zero ? 0 :
        (unsigned char)((0x28 + ((k+row+pattern)%24)) | (((k+row)&1)?0x80:0));
    }
    ck(rad_memcpy_async(c.q,row_q.data(),row_q.size(),stream));
    ck(rad_memcpy_async(c.as,row_sc.data(),row_sc.size()*sizeof(float),stream));
    auto row_t=args(c,m); row_t[1]=tensor(c.as,RAD_F32,m,1); auto row_p=params(c,m);
    launch(bg,row_t,row_p,stream); auto row_a=readback(c.y,size_t(m)*c.n*2,stream);
    launch(cg,row_t,row_p,stream); auto row_b=readback(c.y,row_a.size(),stream);
    const bool row_eq=row_a==row_b; exact &= row_eq;
    printf("{\"kind\":\"parity\",\"scale\":\"row\",\"weight\":\"%s\",\"M\":%d,\"pattern\":%d,\"exact\":%s}\n",c.name.c_str(),m,pattern,row_eq?"true":"false");
    std::vector<uint16_t> x(size_t(m)*c.k);
    for (size_t i=0;i<x.size();++i) x[i]=bf(pattern==0 ? sinf(i*.019f) : pattern==1 ? 0.f : pattern==2 ? 20.f*sinf(i*.13f) : ((i/128)%3==0 ? 0.f : ldexpf(sinf(i*.037f),int((i/128)%11)-5)));
    ck(rad_memcpy_async(c.x,x.data(),x.size()*2,stream));
    std::vector<RadTensor> qt={tensor(c.x,RAD_BF16,m,c.k),tensor(c.q,RAD_F8E4M3,m,c.k),tensor(c.as,RAD_F32,m,c.k/128)};
    std::vector<RadParam> qp={pi("M",m),pi("n",c.k),pi("group",128),ps("dtype","bf16")}; launch(quant,qt,qp,stream);
    auto t=args(c,m); auto p=params(c,m); launch(bg,t,p,stream); auto a=readback(c.y,size_t(m)*c.n*2,stream);
    launch(cg,t,p,stream); auto b=readback(c.y,a.size(),stream); const bool eq=a==b; exact &= eq;
    printf("{\"kind\":\"parity\",\"scale\":\"block128\",\"weight\":\"%s\",\"M\":%d,\"pattern\":%d,\"exact\":%s}\n",c.name.c_str(),m,pattern,eq?"true":"false");
  }
  if (!exact) { fprintf(stderr,"parity failed; timing skipped\n"); return 1; }
  // Each sample is a full four-matrix sweep repeated 32 times, then one
  // synchronization. AB/BA pairs form ABBA blocks; alternating block order
  // removes a fixed first-variant bias. Times include host dispatch and sync.
  constexpr int samples=12, sweeps=32;
  for (int m : {1,4,8}) {
    auto sweep=[&](const RadKernelInfo* gemv) {
      for (auto& c:cases) if (!c.tail) { auto t=args(c,m); auto p=params(c,m); launch(gemv,t,p,stream); }
    };
    sweep(bg); sweep(cg); ck(rad_stream_sync(stream));
    for (int sample=0;sample<samples;++sample) {
      const int first=((sample/2)&1) ^ (sample&1);
      for (int position=0;position<2;++position) {
        const int variant=first ^ position;
        ck(rad_stream_sync(stream)); auto begin=std::chrono::steady_clock::now();
        for (int sweep_index=0;sweep_index<sweeps;++sweep_index) sweep(variant?cg:bg);
        ck(rad_stream_sync(stream)); auto end=std::chrono::steady_clock::now();
        double us=std::chrono::duration<double,std::micro>(end-begin).count();
        printf("{\"kind\":\"timing_sample\",\"M\":%d,\"sample\":%d,\"position\":%d,\"variant\":\"%s\",\"sweeps\":%d,\"weight_bytes_per_sweep\":%zu,\"scope\":\"host_dispatch_and_sync\",\"us\":%.3f}\n",m,sample,position,variant?"candidate":"baseline",sweeps,weight_bytes,us);
      }
    }
  }
  for (auto& c:cases) for (void* p : {c.w.t.data,c.sc.t.data,c.ref.t.data,c.x,c.q,c.as,c.y}) rad_dev_free(p,RAD_MEM_DEVICE);
  rad_stream_destroy(stream); return 0;
} catch (const std::exception& e) { fprintf(stderr,"native gemv compare: %s\n",e.what()); return 1; } }
