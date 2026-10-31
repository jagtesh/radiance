// Benchmark adapter only: calls the existing production plugin's catalogue row.
// No selector math or replacement device kernel lives here.
#include "rad_abi.h"
#include "rad_spechub.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>

static const RadKernelInfo* coupled;
static const RadKernelInfo* verifier;
static const RadKernelInfo* block_verifier;
static const RadKernelInfo* project_f32;
static const RadKernelInfo* project_bf16;
static const char* error;
static RadTensor matrix(std::uint64_t,std::uint32_t,int,int);
static RadParam integer(const char*,int);
extern "C" const char* radbench_error() { return error ? error : "unknown adapter error"; }
extern "C" const char* radbench_select_name() { return coupled?coupled->name:""; }
extern "C" const char* radbench_verify_name() { return verifier?verifier->name:""; }
extern "C" const char* radbench_block_name() { return block_verifier?block_verifier->name:""; }
extern "C" int radbench_state_bytes() { return sizeof(RadDflashCoupleState); }
extern "C" int radbench_feature_bytes() { return sizeof(float); }
extern "C" int radbench_load(const char* path) {
    coupled=nullptr;verifier=nullptr;block_verifier=nullptr;project_f32=nullptr;project_bf16=nullptr;
    void* library = dlopen(path,RTLD_NOW|RTLD_LOCAL);
    if (!library) { error=dlerror(); return -1; }
    auto abi = reinterpret_cast<std::uint32_t(*)()>(dlsym(library,"rad_plugin_abi_version"));
    auto count = reinterpret_cast<int(*)()>(dlsym(library,"rad_kernel_count"));
    auto at = reinterpret_cast<const RadKernelInfo*(*)(int)>(dlsym(library,"rad_kernel_at"));
    if (!abi || !count || !at || abi()!=RAD_ABI_VERSION) { error="plugin ABI mismatch"; return -1; }
    for (int i=0;i<count();++i) {
        const auto* row=at(i);
        if (row && row->op && row->domain==RAD_DOMAIN_DEVICE) {
            if (!std::strcmp(row->op,"dflash_select_coupled")) coupled=row;
            if (!std::strcmp(row->op,"dflash_couple_verify")) verifier=row;
            if (!std::strcmp(row->op,"dflash_block_verify")) block_verifier=row;
            if (!std::strcmp(row->op,"gemm_nt_bf16_f32")) project_f32=row;
            if (!std::strcmp(row->name,"gemm_bf16_nt_m64")) project_bf16=row;
        }
    }
    if ((!coupled||!coupled->launch)&&(!verifier||!verifier->launch)) {
        error="DFlash device rows missing";return -1;
    }
    return 0;
}
extern "C" int radbench_project(const std::uint64_t* p,int rows,int columns,int width,
                                 int fp32,void* stream) {
    const auto* kernel=fp32?project_f32:project_bf16;
    if (!kernel) return -1;
    std::array<RadTensor,3> tensors{matrix(p[0],RAD_BF16,rows,width),
        matrix(p[1],RAD_BF16,columns,width),matrix(p[2],fp32?RAD_F32:RAD_BF16,rows,columns)};
    std::array<RadParam,5> params{integer("M",rows),integer("N",columns),integer("K",width),
                                integer("chain",0),{}};
    params[4].key="dtype";params[4].kind=RAD_P_STR;params[4].sval="bf16";
    RadArgs args{};args.t=tensors.data();args.n_t=3;args.p=params.data();args.n_p=params.size();args.world_size=1;
    return kernel->launch(&args,stream);
}
extern "C" int radbench_verify(const std::uint64_t* p,int rows,int candidates,int vocab,void* stream) {
    if (!verifier) return -1;
    std::array<RadTensor,5> tensors{
        matrix(p[0],RAD_I32,rows,candidates),matrix(p[1],RAD_F32,rows,candidates),
        matrix(p[2],RAD_U32,rows,24),matrix(p[3],RAD_U32,rows,RAD_DFLASH_COUPLE_STATE_WORDS),
        matrix(p[4],RAD_I32,rows,1)};
    std::array<RadParam,3> params{integer("M",rows),integer("n_cand",candidates),integer("n_vocab",vocab)};
    RadArgs args{};args.t=tensors.data();args.n_t=5;args.p=params.data();args.n_p=3;args.world_size=1;
    return verifier->launch(&args,stream);
}
static RadTensor matrix(std::uint64_t pointer,std::uint32_t dtype,int rows,int cols) {
    RadTensor t{}; t.data=reinterpret_cast<void*>(pointer); t.dtype=dtype; t.rank=2;
    t.shape[0]=rows; t.shape[1]=cols; t.stride[0]=cols; t.stride[1]=1;
    return t;
}
extern "C" int radbench_block_verify(const std::uint64_t* p,int rows,int candidates,int vocab,void* stream) {
    if(!block_verifier)return -1;
    std::array<RadTensor,6> tensors{
        matrix(p[0],RAD_I32,rows,candidates),matrix(p[1],RAD_F32,rows,candidates),
        matrix(p[2],RAD_U32,rows,24),matrix(p[3],RAD_U32,rows,RAD_DFLASH_COUPLE_STATE_WORDS),
        matrix(p[4],RAD_I32,rows,1),matrix(p[5],RAD_I32,rows,1)};
    std::array<RadParam,3> params{integer("M",rows),integer("n_cand",candidates),integer("n_vocab",vocab)};
    RadArgs args{};args.t=tensors.data();args.n_t=6;args.p=params.data();args.n_p=3;args.world_size=1;
    return block_verifier->launch(&args,stream);
}
static RadParam integer(const char* key,int value) {
    RadParam p{}; p.key=key; p.kind=RAD_P_INT; p.ival=value; return p;
}
extern "C" int radbench_launch(const std::uint64_t* p,int sequences,void* stream) {
    if (!coupled) return -1;
    std::array<RadTensor,9> tensors{
        matrix(p[0],RAD_I32,sequences*7,16),matrix(p[1],RAD_F32,sequences*7,16),
        matrix(p[2],RAD_F32,sequences*7,256),matrix(p[3],RAD_I32,sequences,8),
        matrix(p[4],RAD_BF16,257,256),matrix(p[5],RAD_BF16,257,256),
        matrix(p[6],RAD_I32,sequences,8),
        matrix(p[7],RAD_U32,sequences,RAD_DFLASH_COUPLE_DRAW_WORDS),
        {}};
    auto& states=tensors[8];
    states.data=reinterpret_cast<void*>(p[8]); states.dtype=RAD_U32; states.rank=3;
    states.shape[0]=7; states.shape[1]=sequences; states.shape[2]=RAD_DFLASH_COUPLE_STATE_WORDS;
    states.stride[0]=sequences*RAD_DFLASH_COUPLE_STATE_WORDS;
    states.stride[1]=RAD_DFLASH_COUPLE_STATE_WORDS; states.stride[2]=1;
    std::array<RadParam,9> params{
        integer("M",sequences),integer("steps",7),integer("top_k",16),integer("rank",256),
        integer("n_vocab",257),integer("anchor_stride",8),integer("chain",0),{}, {}};
    params[7].key="dtype"; params[7].kind=RAD_P_STR; params[7].sval="bf16";
    params[8].key="hp_dtype"; params[8].kind=RAD_P_STR; params[8].sval="f32";
    RadArgs args{}; args.t=tensors.data(); args.n_t=tensors.size();
    args.p=params.data(); args.n_p=params.size(); args.world_size=1;
    return coupled->launch(&args,stream);
}
