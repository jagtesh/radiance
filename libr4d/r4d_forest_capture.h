#pragma once
// Optional one-layer, serving-shape capture for native forest numerical replay.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <cerrno>
static int forest_capture_attention(const RadArgs* a,const R4DArgs& r,hipStream_t stream,int splits){
    static int captured=0;
    const char* root=std::getenv("RADIANCE_DEBUG_FOREST_ATTN_DIR");
    const char* count=std::getenv("RADIANCE_DEBUG_FOREST_ATTN_COUNT");
    const int limit=count?std::max(1,std::min(16,std::atoi(count))):1;
    if(!root||!stream||captured>=limit||r.num_seqs!=1||(r.total_q!=8&&r.total_q!=9)||a->t[1].dtype!=RAD_F8E4M3)return RAD_OK;
    const std::string dir=std::string(root)+(limit>1?"/layer-"+std::to_string(captured):"");
    auto read=[&](void* dst,const void* src,size_t size){
        return hipMemcpyAsync(dst,src,size,hipMemcpyDeviceToHost,stream)==hipSuccess &&
               hipStreamSynchronize(stream)==hipSuccess;
    };
    auto save=[&](const char* name,const void* data,size_t size){
        const auto path=std::string(dir)+"/"+name;
        FILE* f=std::fopen(path.c_str(),"wb");if(!f)return false;
        const bool ok=std::fwrite(data,1,size,f)==size;return std::fclose(f)==0&&ok;
    };
    int ctx=0;if(!read(&ctx,r.seqused_k,4)||ctx<r.total_q)return RAD_E_DEVICE;
    if(const char* prefix=std::getenv("RADIANCE_DEBUG_FOREST_ATTN_PREFIX"))
        if(ctx-r.total_q!=std::atoi(prefix))return RAD_OK;
    if(limit>1 && ::mkdir(dir.c_str(),0755)!=0 && errno!=EEXIST)return RAD_E_IO;
    const int blocks=(ctx+15)/16;
    std::vector<int> bt(blocks),parents(r.total_q);
    if(!read(bt.data(),r.block_table,blocks*4))return RAD_E_DEVICE;
    if(a->n_t>8&&a->t[8].data){if(!read(parents.data(),a->t[8].data,r.total_q*4))return RAD_E_DEVICE;}
    else for(int i=0;i<r.total_q;++i)parents[i]=i-1;
    std::vector<char> q(r.total_q*r.q_heads*256*2),cache((size_t)blocks*r.kv_heads*16*512);
    std::vector<float> kd(r.kv_heads,1.f),vd(r.kv_heads,1.f);
    if(!read(q.data(),r.q,q.size())||(r.k_descale&&!read(kd.data(),r.k_descale,kd.size()*4))||
       (r.v_descale&&!read(vd.data(),r.v_descale,vd.size()*4)))return RAD_E_DEVICE;
    const auto& kv=a->t[1];
    for(int b=0;b<blocks;++b)for(int h=0;h<r.kv_heads;++h){
        if(bt[b]<0||bt[b]>=kv.shape[0])return RAD_E_SHAPE;
        const char* src=(const char*)kv.data+bt[b]*kv.stride[0]+h*kv.stride[1];
        if(!read(cache.data()+((size_t)b*r.kv_heads+h)*16*512,src,16*512))return RAD_E_DEVICE;
    }
    if(!save("q.bin",q.data(),q.size())||!save("kv.bin",cache.data(),cache.size())||
       !save("kd.bin",kd.data(),kd.size()*4)||!save("vd.bin",vd.data(),vd.size()*4)||
       !save("parents.bin",parents.data(),parents.size()*4)||
       !save("source_block_table.bin",bt.data(),bt.size()*4))return RAD_E_IO;
    const auto path=std::string(dir)+"/shape.json";FILE* f=std::fopen(path.c_str(),"wb");if(!f)return RAD_E_IO;
    const int written=std::fprintf(f,"{\"context\":%d,\"rows\":%d,\"kv_heads\":%d,\"query_heads\":%d,\"blocks\":%d,\"splits\":%d}\n",
        ctx,r.total_q,r.kv_heads,r.q_heads,blocks,splits);
    const int closed=std::fclose(f);if(written<0||closed)return RAD_E_IO;
    ++captured;return RAD_OK;
}
