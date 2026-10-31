// Native GPU joint proposal/RRS probe. No model or server required.
#include "sched/forest_proposal.h"
#include "sched/forest_sampling.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
using namespace rad;
#define HIP(x) do { auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(e));exit(1);} } while(0)
#define CHECK(x) do {if(!(x)){fprintf(stderr,"check failed line %d: %s\n",__LINE__,#x);exit(2);}}while(0)
template<class T>T* device(size_t n){T* p;HIP(hipMalloc(&p,n*sizeof(T)));return p;}
template<class T>void upload(T* to,const T* from,size_t n){HIP(hipMemcpy(to,from,n*sizeof(T),hipMemcpyHostToDevice));}
template<class T>void download(T* to,const T* from,size_t n){HIP(hipMemcpy(to,from,n*sizeof(T),hipMemcpyDeviceToHost));}
static double uniform(uint64_t seed,uint64_t base,int node,int ordinal,uint64_t domain){
    uint64_t x=seed^(base*0x9e3779b97f4a7c15ULL)^domain^
        (uint64_t(node+1)*0xd1b54a32d192ed03ULL)^(uint64_t(ordinal+1)*0x94d049bb133111ebULL);
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;
    return double((x^(x>>31))>>11)*0x1p-53;
}
int main(){
    ForestProposalArgs a;
    std::vector<int32_t> ids(7*16);std::vector<float> unary(7*16),zero(7*256);
    std::vector<uint16_t> weights(16*256);
    for(int r=0;r<7;++r)for(int k=0;k<16;++k){ids[r*16+k]=k;unary[r*16+k]=std::log(k==0?.4:k==1?.3:k==2?.2:.1/13);}
    a.ids=device<int32_t>(ids.size());upload((int32_t*)a.ids,ids.data(),ids.size());
    a.unary=device<float>(unary.size());upload((float*)a.unary,unary.data(),unary.size());
    a.hp=device<float>(zero.size());upload((float*)a.hp,zero.data(),zero.size());
    a.pred=device<uint16_t>(weights.size());upload((uint16_t*)a.pred,weights.data(),weights.size());a.succ=a.pred;
    a.anchor=device<int32_t>(1);int32_t anchor=0;upload((int32_t*)a.anchor,&anchor,1);
    a.packet=device<ForestDevicePacket>(1);a.status=device<int32_t>(9);a.parents=device<int32_t>(8);a.output=device<int32_t>(8);
    a.hp_f32=1;a.vocab=16;a.cand_ld=16;a.temperature=1;a.sequence=33;
    ForestVerifyArgs v;
    v.packet=a.packet;v.status=a.status;v.output=a.output;
    v.accepted=device<int32_t>(1);v.selected=device<int32_t>(1);v.ids=device<int32_t>(8*16);v.logits=device<float>(8*16);
    v.sequence=a.sequence;v.calibrate=true;v.rows=8;v.width=16;v.vocab=16;
    int32_t eos=2;v.eos=device<int32_t>(1);upload((int32_t*)v.eos,&eos,1);v.n_eos=1;
    int alternate=0,bonus=0,matched=0;
    std::vector<int32_t> target_ids(8*16);std::vector<float> logits(8*16);
    for(int sample=0;sample<4096;++sample){
        a.policy_fork=sample%5;
        a.seed=v.seed=sample+123;a.base=v.draw_base=sample*17;v.base=a.base+3;v.cap=1+sample%8;
        CHECK(rad_forest_proposal_launch(&a,nullptr)==0);
        int32_t status;download(&status,a.status,1);CHECK(status==1);
        ForestDevicePacket packet;download(&packet,a.packet,1);
        for(int c=1;c<8;++c)for(int j=1;j<c;++j)
            if(packet.parent[c]==packet.parent[j])CHECK(packet.token[c]!=packet.token[j]);
        ForestSampleTree<16> tree;
        tree.sequence=v.sequence;tree.generation=v.draw_base;tree.count=8;
        for(int n=0;n<8;++n){
            tree.parent[n]=packet.parent[n];tree.depth[n]=packet.depth[n];tree.token[n]=packet.token[n];
            for(int k=0;k<16;++k){
                tree.q[n][k]=packet.q[n][k];target_ids[n*16+k]=k;
                logits[n*16+k]=float(std::log(k==(packet.token[n]+1)%3?.65:k==15?.12:.23/14));
            }
        }
        upload((int32_t*)v.ids,target_ids.data(),target_ids.size());upload((float*)v.logits,logits.data(),logits.size());
        ForestSampleDecision<> expected;
        auto target=[&](int n,const auto&,ForestMass<16>* p){
            for(int k=0;k<16;++k)(*p)[k]=std::exp(double(logits[n*16+k]));return true;};
        auto rng=[&](int n,int ordinal,int domain){
            const uint64_t keys[]={0x4641434345505421ULL,0x4652455349445541ULL,0x46424c4f434b4143ULL,0x46424c4f434b5245ULL};
            return uniform(v.seed,v.base,n,ordinal,keys[domain]);};
        CHECK((forest_primary_block_rrs<16,8>(tree,v.sequence,v.draw_base,v.cap,target,rng,[](int x){return x==2;},&expected)));
        CHECK(rad_forest_verify_launch(&v,nullptr)==0);
        int32_t output[8],accepted,leaf;
        download(&status,v.status,1);download(output,v.output,8);download(&accepted,v.accepted,1);download(&leaf,v.selected,1);
        CHECK(status==0);CHECK(accepted==expected.count-1);CHECK(leaf==expected.leaf);
        for(int k=0;k<expected.count;++k)CHECK(output[k]==expected.tokens[k]);
        alternate+=leaf==6||leaf==7;bonus+=accepted==0;++matched;
    }
    // No admitted tree must leave the proven chain proposal byte-identical.
    int32_t sentinel[8];for(int& x:sentinel)x=918273;
    upload(a.output,sentinel,8);a.branch_threshold=0;a.policy_fork=-1;
    CHECK(rad_forest_proposal_launch(&a,nullptr)==0);
    int32_t out[8],status;download(out,a.output,8);download(&status,a.status,1);CHECK(status==0);
    for(int x:out)CHECK(x==918273);
    // Stale binding fails closed before publishing output.
    v.sequence++;upload(v.output,sentinel,8);CHECK(rad_forest_verify_launch(&v,nullptr)==0);
    download(out,v.output,8);download(&status,v.status,1);CHECK(status<0);
    for(int x:out)CHECK(x==918273);
    CHECK(alternate>0&&bonus>0);
    printf("{\"passed\":true,\"gpu_cpu_decisions\":%d,\"alternate_commits\":%d,\"anchor_only\":%d}\n",matched,alternate,bonus);
}
