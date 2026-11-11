#include "build/startup.h"
#include "lora/adapter.h"
#include "lora/declare.h"
#include "lora/lokr.h"
#include "lora/mix.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
using namespace rad;
int main(int argc,char** argv) {
    if(argc!=5){std::cerr<<"usage: key-audit MODEL.rad PROFILES.json LORA_DIRECTORY HOST_PLUGIN_HOME\n";return 1;}
    RadFile file;
    if(file.open(argv[1])<0) return 4;
    MetaOwn mo;mo.arch=file.str(file.header().arch_id);mo.name=file.str(file.header().model_name);mo.quant="";
    auto geti=[&](const char* k,int64_t def){int64_t v=def;file.get_i(k,&v);return v;};
    mo.m.n_layers=geti("n_layers",0);mo.m.n_embd=geti("n_embd",0);mo.m.n_head=geti("n_head",0);
    mo.m.n_head_kv=geti("n_head_kv",0);mo.m.head_dim=geti("head_dim",0);mo.m.n_ff=geti("n_ff",0);
    mo.m.n_vocab=geti("n_vocab",0);mo.m.n_ctx_train=geti("n_ctx_train",0);mo.m.rms_eps=1e-6;mo.m.rope_scale=1;mo.m.rope_theta=5000000;
    for(int64_t i=0;i<file.meta_count();++i){const auto& kv=file.meta_at(i);std::string v;
        if(kv.type==RAD_P_INT)v=fmt("%lld",(long long)kv.v.i);
        else if(kv.type==RAD_KV_F64)v=fmt("%.17g",kv.v.f);
        else v=file.str(kv.v.s);
        mo.kv(file.str(kv.key),v);
    }
    mo.finish();
    LoadedPlugins plugins;
    if(rad_tools_load_plugins(argv[4], {"libref"}, "krea2", "", &plugins)<0) return 3;
    LoraConfig cfg;cfg.max_loras=1;cfg.max_rank=320;
    std::ifstream profiles_file(argv[2]);
    nlohmann::json profiles;profiles_file>>profiles;
    std::set<std::string> names;
    for(const auto& profile:profiles) for(const auto& entry:profile) names.insert(entry.at("filename").get<std::string>());
    for(const auto& name:names) cfg.adapters.emplace_back(name,std::string(argv[3])+"/"+name);
    std::vector<lora::Site> sites;
    LoraDeclare ld;ld.cfg=&cfg;ld.targets={"*"};ld.sites_out=&sites;
    RadBuildCtx ctx{};ctx.world_size=1;ctx.max_tok=12288;ctx.max_seqs=1;
    Builder builder(rad_tools_registry(),mo.m,ctx);
    builder.set_instances(false);builder.set_sources(rad_container_sources(file));builder.set_lora_targets(&ld.targets);
    const auto* ap=rad_tools_registry().plugin(plugins.arch_plugin);
    if(!ap || ap->arch_declare(&builder,&mo.m,&ctx)<0)return 5;
    std::string site_error;
    if(lora::declare_mix_loras(builder,cfg,&site_error)<0){std::cerr<<site_error<<"\n";return 5;}
    if(lora::build_sites(builder.program(),ld.targets,320,&sites,&site_error)<0){std::cerr<<site_error<<"\n";return 5;}
    if(lora::declare_full_lokr(builder,cfg,sites,8192,&site_error)<0){std::cerr<<site_error<<"\n";return 5;}
    Program p=std::move(builder.program());
    const lora::KeyMap km(p,sites);
    nlohmann::json report={{"status","host-declaration-and-key-coverage-only"},{"model",argv[1]},{"profiles",argv[2]},{"lora_directory",argv[3]},{"plugin_home",argv[4]},{"kernel_hierarchy","libref"},{"instances_initialized",false},{"max_rows",12288},{"rank",320},{"slots",1},{"sites",sites.size()},{"exact_full_lokr_sites",p.lokr_pools.size()},{"mix_rows_override_sites",p.lora_mix_pools.size()},{"adapters",nlohmann::json::array()}};
    bool failed=false;
    for(const auto& entry:cfg.adapters) {
        lora::AdapterFile f;std::string err;
        if(f.open(entry.second,&err)<0){std::cerr<<err<<"\n";return 6;}
        nlohmann::json item={{"filename",entry.first},{"modules",f.modules().size()},{"unplaced",nlohmann::json::array()},{"skipped",f.skipped().size()}};
        for(const auto& m:f.modules()) {
            auto ts=km.resolve(m.key,&err);
            if(ts.empty()){failed=true;item["unplaced"].push_back({{"key",m.key},{"reason",err}});}
            for(const auto& t:ts) if(t.module.find("first")!=std::string::npos || t.module.find("last.linear")!=std::string::npos || t.module.find("img_in")!=std::string::npos || t.module.find("final_layer.linear")!=std::string::npos || t.module.find("projector")!=std::string::npos) item["image_projections"].push_back({{"key",m.key},{"target",t.module}});
        }
        report["adapters"].push_back(item);
    }
    std::cout<<report.dump(2)<<"\n";return failed?7:0;
}
