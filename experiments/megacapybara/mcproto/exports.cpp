// Out-of-tree prototype plugin. Base schemas/shapes are borrowed, not redefined.
#include "mcproto.h"
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>

namespace {
const RadOpSchema* schema;
RadKernelInfo rows[3]{};
bool opened=false;
#ifdef MCSELECTOR_ONLY
constexpr int exported_rows=1;
#ifdef MC_FULL_SUPPORT
constexpr const char* plugin_name="mcselector_full";
#else
constexpr const char* plugin_name="mcselector";
#endif
#else
#ifdef MC_BLOCK_VERIFY
constexpr int exported_rows=3;
constexpr const char* plugin_name="mcblock";
#else
constexpr int exported_rows=2;
#ifdef MC_FULL_SUPPORT
constexpr const char* plugin_name="mcproto_full";
#else
constexpr const char* plugin_name="mcproto";
#endif
#endif
#endif
const RadPluginInfo info{RAD_PLUGIN_KERNEL,plugin_name,"0.2.0",
    "MC PTX-derived FP32 DFlash selector and binary-observed linear speculative verifier","gfx1201"};
const RadConstraint select_constraints[]={RAD_CEQ("rank",256),RAD_CEQ("top_k",16),
    RAD_CGE("steps",1),RAD_CLE("steps",8),RAD_CIN("dtype","bf16")};
const RadConstraint verify_constraints[]={RAD_CLE("n_cand",1024)};
#ifdef MC_BLOCK_VERIFY
const RadParamSpec block_params[]={{"M",RAD_P_INT,RAD_REQUIRED,0},
    {"n_cand",RAD_P_INT,RAD_REQUIRED,0},{"n_vocab",RAD_P_INT,RAD_REQUIRED,0}};
const RadOperandSpec block_operands[]={
    {"cand_idx",RAD_OPD_IN,0},{"cand_val",RAD_OPD_IN,0},{"params",RAD_OPD_IN,0},
    {"state",RAD_OPD_IN,0},{"token",RAD_OPD_INOUT,0},{"accepted",RAD_OPD_OUT,0}};
const RadOpSchema block_schema{"dflash_block_verify",block_params,3,block_operands,6,
    "Recovered MC block verification on ordered unique filtered targets; explicit accepted prefix and bonus. "
    "Radiance coordinate RNG adaptation. Wider than 128 active targets retains per-position coupling."};
#endif
int load_base() {
    if(opened)return RAD_OK;
    const char* root=std::getenv("RADIANCE_MCPROTO_BASE_HOME");
    const std::string path=std::string(root?root:"/opt/radiance/build/mcproto-integration/radiance_home")+"/kernels/libr4d.so";
    void* library=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
    if(!library)return RAD_E_IO;
    auto abi=reinterpret_cast<uint32_t(*)()>(dlsym(library,"rad_plugin_abi_version"));
    auto count=reinterpret_cast<int(*)()>(dlsym(library,"rad_kernel_count"));
    auto at=reinterpret_cast<const RadKernelInfo*(*)(int)>(dlsym(library,"rad_kernel_at"));
    auto sc=reinterpret_cast<int(*)()>(dlsym(library,"rad_kernel_schema_count"));
    auto sa=reinterpret_cast<const RadOpSchema*(*)(int)>(dlsym(library,"rad_kernel_schema_at"));
    if(!abi||abi()!=RAD_ABI_VERSION||!count||!at||!sc||!sa)return RAD_E_ABI;
    for(int i=0;i<sc();++i)if(!std::strcmp(sa(i)->op,"dflash_select_coupled"))schema=sa(i);
    bool found=false;
    for(int i=0;i<count();++i)if(!std::strcmp(at(i)->name,"dflash_select_coupled_bf16")){
        rows[0]=*at(i);found=true;break;
    }
    if(!found||!schema)return RAD_E_NOTFOUND;
    rows[0].name="mc_reconstructed_dflash_select";rows[0].launch=mcproto_select_launch;
    rows[0].constraints=select_constraints;rows[0].n_constraints=sizeof(select_constraints)/sizeof(select_constraints[0]);
    rows[0].computes="Shared reconstructed HIP walk body; FP32 Q/nucleus/CDF and 24-bit keyed RNG; source-FP32 status-1 state";
    rows[1]=rad_spechub_row(2,mcproto_verify_launch);
    rows[1].name="mcproto_dflash_verify_observed";
    rows[1].constraints=verify_constraints;rows[1].n_constraints=1;
    rows[1].computes="MC-observed accept-first FP64 P(x); Q-overlap and positive residual only on rejection; filtered target plane retained";
#ifdef MC_BLOCK_VERIFY
    rows[2]=rows[1];rows[2].name="mc_block_verify_observed";rows[2].op="dflash_block_verify";
    rows[2].launch=mcproto_block_launch;rows[2].opd_shape=mcproto_block_shape;
    rows[2].computes="Original-byte-checked block recurrence and bonus residual, explicit commit length; Radiance RNG adapter";
#endif
    opened=true;return RAD_OK;
}
}
extern "C" uint32_t rad_plugin_abi_version(){return RAD_ABI_VERSION;}
extern "C" const RadPluginInfo* rad_plugin_info(){return &info;}
extern "C" int rad_plugin_reference(){return 0;}
extern "C" int rad_kernel_reference(int){return 0;}
extern "C" int rad_kernel_concurrent(int){return 1;}
extern "C" int rad_kernel_chain(int){return 0;}
extern "C" int rad_plugin_open(){return load_base();}
extern "C" int rad_kernel_schema_count(){return load_base()==RAD_OK?exported_rows:0;}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i){
    if(load_base()!=RAD_OK||i<0||i>=exported_rows)return nullptr;
    if(i==0)return schema;
    if(i==1)return rad_spechub_schema_at(2);
#ifdef MC_BLOCK_VERIFY
    if(i==2)return &block_schema;
#endif
    return nullptr;
}
extern "C" int rad_kernel_count(){return load_base()==RAD_OK?exported_rows:0;}
extern "C" const RadKernelInfo* rad_kernel_at(int i){
    return load_base()==RAD_OK&&i>=0&&i<exported_rows?&rows[i]:nullptr;
}
