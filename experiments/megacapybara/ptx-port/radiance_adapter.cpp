// Benchmark adapter only: calls the existing production plugin's catalogue row.
// No selector math or replacement device kernel lives here.
#include "rad_abi.h"
#include "rad_spechub.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>

static const RadKernelInfo* coupled;
static const char* error;
extern "C" const char* radbench_error() { return error ? error : "unknown adapter error"; }
extern "C" int radbench_load(const char* path) {
    void* library = dlopen(path,RTLD_NOW|RTLD_LOCAL);
    if (!library) { error=dlerror(); return -1; }
    auto abi = reinterpret_cast<std::uint32_t(*)()>(dlsym(library,"rad_plugin_abi_version"));
    auto count = reinterpret_cast<int(*)()>(dlsym(library,"rad_kernel_count"));
    auto at = reinterpret_cast<const RadKernelInfo*(*)(int)>(dlsym(library,"rad_kernel_at"));
    if (!abi || !count || !at || abi()!=RAD_ABI_VERSION) { error="plugin ABI mismatch"; return -1; }
    for (int i=0;i<count();++i) {
        const auto* row=at(i);
        if (row && row->name && !std::strcmp(row->name,"dflash_select_coupled_bf16")) coupled=row;
    }
    if (!coupled || !coupled->launch || std::strcmp(coupled->op,"dflash_select_coupled") ||
        coupled->domain!=RAD_DOMAIN_DEVICE) { error="updated device selector row missing"; return -1; }
    return 0;
}
static RadTensor matrix(std::uint64_t pointer,std::uint32_t dtype,int rows,int cols) {
    RadTensor t{}; t.data=reinterpret_cast<void*>(pointer); t.dtype=dtype; t.rank=2;
    t.shape[0]=rows; t.shape[1]=cols; t.stride[0]=cols; t.stride[1]=1;
    return t;
}
static RadParam integer(const char* key,int value) {
    RadParam p{}; p.key=key; p.kind=RAD_P_INT; p.ival=value; return p;
}
extern "C" int radbench_launch(const std::uint64_t* p,int sequences,void* stream) {
    if (!coupled) return -1;
    std::array<RadTensor,9> tensors{
        matrix(p[0],RAD_I32,sequences*7,16),matrix(p[1],RAD_F32,sequences*7,16),
        matrix(p[2],RAD_BF16,sequences*7,256),matrix(p[3],RAD_I32,sequences,8),
        matrix(p[4],RAD_BF16,257,256),matrix(p[5],RAD_BF16,257,256),
        matrix(p[6],RAD_I32,sequences,8),
        matrix(p[7],RAD_U32,sequences,RAD_DFLASH_COUPLE_DRAW_WORDS),
        {}};
    auto& states=tensors[8];
    states.data=reinterpret_cast<void*>(p[8]); states.dtype=RAD_U32; states.rank=3;
    states.shape[0]=7; states.shape[1]=sequences; states.shape[2]=RAD_DFLASH_COUPLE_STATE_WORDS;
    states.stride[0]=sequences*RAD_DFLASH_COUPLE_STATE_WORDS;
    states.stride[1]=RAD_DFLASH_COUPLE_STATE_WORDS; states.stride[2]=1;
    std::array<RadParam,8> params{
        integer("M",sequences),integer("steps",7),integer("top_k",16),integer("rank",256),
        integer("n_vocab",257),integer("anchor_stride",8),integer("chain",0),{}};
    params[7].key="dtype"; params[7].kind=RAD_P_STR; params[7].sval="bf16";
    RadArgs args{}; args.t=tensors.data(); args.n_t=tensors.size();
    args.p=params.data(); args.n_p=params.size(); args.world_size=1;
    return coupled->launch(&args,stream);
}
