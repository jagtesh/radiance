// Component measurements only: HIP events exclude parameter copies and serving costs.
// Host submission can leave GPU queue gaps inside event timing.
#include "rad_abi.h"
#include "rad_sample.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
static RadTensor tensor(void* p, uint32_t dt, int64_t m, int64_t n) {
    RadTensor t{}; t.data=p; t.dtype=dt; t.rank=2;
    t.shape[0]=m; t.shape[1]=n; t.stride[0]=n; t.stride[1]=1; return t;
}
static void* alloc(size_t n) { void* p=nullptr; ck(hipMalloc(&p,n)); ck(hipMemset(p,0,n)); return p; }
static RadParam pi(const char* k,int64_t v) { RadParam p{};p.key=k;p.kind=RAD_P_INT;p.ival=v;return p; }
static RadParam ps(const char* k,const char* v) { RadParam p{};p.key=k;p.kind=RAD_P_STR;p.sval=v;return p; }
static void run(const RadKernelInfo* row, std::vector<RadTensor>& ts, std::vector<RadParam>& ps) {
    RadArgs a{};a.t=ts.data();a.n_t=ts.size();a.p=ps.data();a.n_p=ps.size();a.world_size=1;
    const int e=row->launch(&a,nullptr);if(e) throw std::runtime_error(std::string(row->name)+": "+std::to_string(e));
}
template<class F> static float time_us(F fn,int iters) {
    for(int i=0;i<10;++i)fn();ck(hipDeviceSynchronize());
    hipEvent_t a,b;ck(hipEventCreate(&a));ck(hipEventCreate(&b));ck(hipEventRecord(a));
    for(int i=0;i<iters;++i)fn();ck(hipEventRecord(b));ck(hipEventSynchronize(b));
    float ms=0;ck(hipEventElapsedTime(&ms,a,b));ck(hipEventDestroy(a));ck(hipEventDestroy(b));return ms*1000/iters;
}
// Synthetic signed INT4, GROUP=32, f32 scales. This is not DeepSeek's KV
// format, and is not connected to Radiance attention. It measures a feasibility
// prototype's packing cost and reconstruction error; it cannot establish quality.
__global__ void kv_pack(const float* x,unsigned char* q,float* s,int groups) {
    int g=blockIdx.x*blockDim.x+threadIdx.x;if(g>=groups)return;
    float mx=0;for(int j=0;j<32;++j)mx=fmaxf(mx,fabsf(x[g*32+j]));
    float sc=mx>0?mx/7:1;s[g]=sc;
    for(int j=0;j<16;++j){int a=(int)roundf(x[g*32+2*j]/sc),b=(int)roundf(x[g*32+2*j+1]/sc);
        q[g*16+j]=(unsigned char)((a&15)|((b&15)<<4));}
}
__global__ void kv_unpack(const unsigned char* q,const float* s,float* x,int groups) {
    int g=blockIdx.x*blockDim.x+threadIdx.x;if(g>=groups)return;
    for(int j=0;j<16;++j){unsigned v=q[g*16+j];int a=v&15,b=v>>4;if(a>7)a-=16;if(b>7)b-=16;
        x[g*32+2*j]=a*s[g];x[g*32+2*j+1]=b*s[g];}
}
int main(int argc,char**argv) { try {
    if(argc<2){fprintf(stderr,"usage: kernel_components PLUGIN [vocab=248320] [ffn=17408] [iters=200]\n");return 2;}
    int V=argc>2?atoi(argv[2]):248320,N=argc>3?atoi(argv[3]):17408,it=argc>4?atoi(argv[4]):200;
    if(V<=0||N<=0||N%128||it<=0)throw std::runtime_error("positive dimensions, ffn divisible by 128 required");
    void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());
    auto count=(int(*)())dlsym(h,"rad_kernel_count");
    auto at=(const RadKernelInfo*(*)(int))dlsym(h,"rad_kernel_at");
    if(!count||!at)throw std::runtime_error("plugin catalogue missing");
    auto find=[&](const char* name){for(int i=0;i<count();++i)if(!strcmp(at(i)->name,name))return at(i);throw std::runtime_error(name);};
    auto temp=find("sample_temp_f32"),mask=find("sample_mask_f32"),fused=find("sample_temp_mask_f32");
    auto gate=find("gated_quant_fp8");
    puts("{\"kind\":\"metadata\",\"scope\":\"component_only\",\"kv_format\":\"synthetic_int4_not_production\"}");
    for(int M:{1,8,32,128}) {
        size_t elems=(size_t)M*V,bytes=elems*4;int words=(V+31)/32;
        std::vector<float> host(elems);for(size_t i=0;i<elems;++i)host[i]=sinf(i*.13f)*6;
        std::vector<RadSampleParams> par(M);
        for(int i=0;i<M;++i){par[i].temp=(i%4==0)?.6f:(i%4==1?1.f:(i%4==2?0.f:1.5f));
            par[i].flags=(i==0 || i%3)?RAD_SP_MASK:0;
            par[i].mask_row=i==0?0:(i%5==0?-1:(i%7==0?M:i));}
        std::vector<uint32_t> masks((size_t)M*words,0xdddddddd);
        void *lg=alloc(bytes),*fg=alloc(bytes),*pr=alloc(M*sizeof(par[0])),*bm=alloc(masks.size()*4);
        ck(hipMemcpy(lg,host.data(),bytes,hipMemcpyHostToDevice));ck(hipMemcpy(fg,host.data(),bytes,hipMemcpyHostToDevice));
        ck(hipMemcpy(pr,par.data(),M*sizeof(par[0]),hipMemcpyHostToDevice));ck(hipMemcpy(bm,masks.data(),masks.size()*4,hipMemcpyHostToDevice));
        std::vector<RadParam> p={pi("M",M),pi("n_vocab",V)};
        std::vector<RadTensor> t={tensor(lg,RAD_F32,M,V),tensor(pr,RAD_U32,M,sizeof(RadSampleParams)/4)};
        auto mt=t;mt.push_back(tensor(bm,RAD_U32,M,words));auto ft=mt;ft[0].data=fg;
        run(temp,t,p);run(mask,mt,p);run(fused,ft,p);ck(hipDeviceSynchronize());
        std::vector<float>a(elems),b(elems);ck(hipMemcpy(a.data(),lg,bytes,hipMemcpyDeviceToHost));ck(hipMemcpy(b.data(),fg,bytes,hipMemcpyDeviceToHost));
        size_t mismatch=0;for(size_t j=0;j<elems;++j)if(memcmp(&a[j],&b[j],4))++mismatch;
        if(mismatch)throw std::runtime_error("temp-mask byte mismatch: "+std::to_string(mismatch));
        // Keep scaled logits finite through warmup and repeated launches. The
        // kernel has no value-dependent branch; 1.001 exercises real scaling.
        for(int i=0;i<M;++i)par[i].temp=1.001f;
        ck(hipMemcpy(pr,par.data(),M*sizeof(par[0]),hipMemcpyHostToDevice));
        float split=time_us([&]{run(temp,t,p);run(mask,mt,p);},it);
        float fuse=time_us([&]{run(fused,ft,p);},it);
        for(auto &q:par)q.temp=1.f;ck(hipMemcpy(pr,par.data(),M*sizeof(par[0]),hipMemcpyHostToDevice));
        float identity=time_us([&]{run(temp,t,p);},it);
        printf("{\"kind\":\"sampler\",\"M\":%d,\"vocab\":%d,\"byte_mismatches\":%zu,\"split_us\":%.4f,\"fused_us\":%.4f,\"identity_temp_launch_us\":%.4f}\n",M,V,mismatch,split,fuse,identity);
        for(void*q:{lg,fg,pr,bm})ck(hipFree(q));
        // Current MXFP4 gate-up writes bf16[2*N]; this exact existing activation
        // stage is the upper bound on time saved by eliminating that launch alone.
        size_t gn=(size_t)M*2*N;std::vector<__hip_bfloat16> gh(gn);
        for(size_t i=0;i<gn;++i)gh[i]=__hip_bfloat16(sinf(i*.07f));
        void *gu=alloc(gn*2),*codes=alloc((size_t)M*N),*scales=alloc((size_t)M*N/128*4);
        ck(hipMemcpy(gu,gh.data(),gn*2,hipMemcpyHostToDevice));
        std::vector<RadTensor> gt={tensor(gu,RAD_BF16,M,2*N),tensor(codes,RAD_F8E4M3,M,N),tensor(scales,RAD_F32,M,N/128)};
        std::vector<RadParam> gp={pi("M",M),pi("n",N),pi("group",128),ps("dtype","bf16"),ps("act","silu")};
        float gu_us=time_us([&]{run(gate,gt,gp);},it);
        printf("{\"kind\":\"mxfp4_gate_activation_upper_bound\",\"M\":%d,\"ffn\":%d,\"activation_us\":%.4f,\"avoidable_intermediate_write_read_bytes\":%zu,\"fused_gemm_implemented\":false}\n",M,N,gu_us,gn*4);
        for(void*q:{gu,codes,scales})ck(hipFree(q));
    }
    int groups=32768;size_t ne=(size_t)groups*32;std::vector<float>x(ne),y(ne);
    for(size_t i=0;i<ne;++i)x[i]=sinf(i*.123f)*cosf(i*.003f);
    auto in=(float*)alloc(ne*4),out=(float*)alloc(ne*4),scale=(float*)alloc(groups*4);auto q=(unsigned char*)alloc(ne/2);
    ck(hipMemcpy(in,x.data(),ne*4,hipMemcpyHostToDevice));
    auto pack=[&]{hipLaunchKernelGGL(kv_pack,dim3((groups+255)/256),dim3(256),0,0,in,q,scale,groups);ck(hipGetLastError());};
    auto unpack=[&]{hipLaunchKernelGGL(kv_unpack,dim3((groups+255)/256),dim3(256),0,0,q,scale,out,groups);ck(hipGetLastError());};
    float pu=time_us(pack,it),uu=time_us(unpack,it);ck(hipMemcpy(y.data(),out,ne*4,hipMemcpyDeviceToHost));
    double sq=0,orig=0;float maxe=0;for(size_t i=0;i<ne;++i){double d=x[i]-y[i];sq+=d*d;orig+=x[i]*x[i];maxe=std::max(maxe,(float)fabs(d));}
    printf("{\"kind\":\"synthetic_kv_int4\",\"elements\":%zu,\"pack_us\":%.4f,\"unpack_us\":%.4f,\"relative_l2\":%.8f,\"max_abs_error\":%.8f,\"stored_bytes_per_element\":0.625,\"attention_integrated\":false}\n",ne,pu,uu,sqrt(sq/orig),maxe);
    for(void*p:{(void*)in,(void*)out,(void*)scale,(void*)q})ck(hipFree(p));
    return 0;
} catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;} }
