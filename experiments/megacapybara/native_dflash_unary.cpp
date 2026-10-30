// Model-free selector K=1 fixture. Execution belongs to the serialized GPU worker.
#include "rad_abi.h"
#include "rad_device.h"
#include "device/device.h"
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void check(int rc) {
    if (rc < 0) throw std::runtime_error(std::string("device error: ") + rad_dev_last_error());
}
static RadParam integer(const char* k, int v) { RadParam p{}; p.key=k; p.kind=RAD_P_INT; p.ival=v; return p; }
static RadParam string(const char* k, const char* v) { RadParam p{}; p.key=k; p.kind=RAD_P_STR; p.sval=v; return p; }
static RadTensor matrix(void* p, uint32_t type, int rows, int cols, int pitch) {
    RadTensor t{}; t.data=p; t.dtype=type; t.rank=2; t.shape[0]=rows; t.shape[1]=cols;
    t.stride[0]=pitch; t.stride[1]=1; return t;
}
static RadTensor vector(void* p, uint32_t type, int n) {
    RadTensor t{}; t.data=p; t.dtype=type; t.rank=1; t.shape[0]=n; t.stride[0]=1; return t;
}
static void run(const RadKernelInfo* row, RadStream stream, int steps, bool ties) {
    constexpr int m=2, k=1, rank=256, vocab=64, pitch=32, visible=16, out_pitch=7;
    const int rows=m*steps, astride=steps+1;
    std::vector<int32_t> cand(rows*pitch, -1), anchor(m*astride, 7), out(m*out_pitch, -99);
    std::vector<float> unary(rows*pitch, -100.f);
    std::vector<uint16_t> hp(rows*rank, 0x3f80), pred(vocab*rank, 0x3f00), succ(vocab*rank, 0x3f80);
    for (int s=0;s<m;++s) anchor[s*astride]=2+s;
    for (int r=0;r<rows;++r) for (int c=0;c<visible;++c) {
        cand[r*pitch+c]=(r*7+c*3)%vocab;
        unary[r*pitch+c]=ties ? 1.f : (c==1 ? 20.f : -static_cast<float>(c));
    }
    std::vector<void*> allocated;
    auto upload=[&](const void* src,size_t bytes) {
        void* dst=rad_dev_alloc(bytes,RAD_MEM_DEVICE);
        if (!dst) throw std::runtime_error("device allocation failed");
        allocated.push_back(dst); check(rad_memcpy_async(dst,src,bytes,stream)); return dst;
    };
    void* dc=upload(cand.data(),cand.size()*4);
    void* du=upload(unary.data(),unary.size()*4);
    void* dh=upload(hp.data(),hp.size()*2);
    void* da=upload(anchor.data(),anchor.size()*4);
    void* dp=upload(pred.data(),pred.size()*2);
    void* ds=upload(succ.data(),succ.size()*2);
    void* dout=upload(out.data(),out.size()*4);
    RadTensor t[]={matrix(dc,RAD_I32,rows,visible,pitch), matrix(du,RAD_F32,rows,visible,pitch),
                   matrix(dh,RAD_BF16,rows,rank,rank), vector(da,RAD_I32,m*astride),
                   matrix(dp,RAD_BF16,vocab,rank,rank), matrix(ds,RAD_BF16,vocab,rank,rank),
                   matrix(dout,RAD_I32,m,out_pitch,out_pitch)};
    RadParam p[]={integer("M",m),integer("steps",steps),integer("top_k",k),integer("rank",rank),
                  integer("n_vocab",vocab),integer("anchor_stride",astride),string("dtype","bf16")};
    RadArgs args{}; args.t=t; args.n_t=7; args.p=p; args.n_p=7; args.world_size=1;
    check(row->launch(&args,stream));
    check(rad_memcpy_async(out.data(),dout,out.size()*4,stream));
    check(rad_stream_sync(stream));
    bool ok=true;
    for (int s=0;s<m;++s) for (int l=0;l<out_pitch;++l) {
        const int32_t expected=l<steps ? cand[(s*steps+l)*pitch] : -99;
        if (out[s*out_pitch+l]!=expected) {
            std::fprintf(stderr,"steps=%d ties=%d seq=%d pos=%d got=%d expected=%d\n",
                         steps,(int)ties,s,l,out[s*out_pitch+l],expected); ok=false;
        }
    }
    for (void* p:allocated) rad_dev_free(p,RAD_MEM_DEVICE);
    if (!ok) throw std::runtime_error("selector result differs from first-candidate reference");
    std::printf("PASS steps=%d M=%d candidate_pitch=%d output_pitch=%d ties=%d\n",
                steps,m,pitch,out_pitch,(int)ties);
}
int main(int argc,char** argv) {
    try {
        if (argc!=2) { std::fprintf(stderr,"usage: native_dflash_unary LIBR4D\n"); return 2; }
        void* plugin=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
        if (!plugin) throw std::runtime_error(dlerror());
        auto count=(int (*)())dlsym(plugin,"rad_kernel_count");
        auto at=(const RadKernelInfo* (*)(int))dlsym(plugin,"rad_kernel_at");
        if (!count || !at) throw std::runtime_error("missing catalogue");
        const RadKernelInfo* row=nullptr;
        for (int i=0;i<count();++i) {
            const auto* r=at(i);
            if (r && r->name && !std::strcmp(r->name,"dflash_select_bf16")) {
                if (row) throw std::runtime_error("duplicate selector row");
                row=r;
            }
        }
        if (!row || !row->launch || !row->op || std::strcmp(row->op,"dflash_select") ||
            row->domain!=RAD_DOMAIN_DEVICE) throw std::runtime_error("selector row unavailable");
        check(rad_dev_set(0));
        if (rad::device_is_host() || std::strcmp(rad::device_backend_name(),"aql"))
            throw std::runtime_error("native AQL required");
        RadStream stream=nullptr; check(rad_stream_create(&stream,0));
        for (int steps : {7,3}) for (bool ties : {false,true}) run(row,stream,steps,ties);
        rad_stream_destroy(stream); return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"native_dflash_unary: %s\n",e.what()); return 1; }
}
