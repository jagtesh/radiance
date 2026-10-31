#include "rad_test.h"
#include "sched/forest_sampling.h"
#include "sched/forest_policy.h"
#include <array>
#include <random>
#include <map>
#include <vector>
using namespace rad;
namespace {
using Mass=ForestMass<3>;
using Tree=ForestSampleTree<3>;
constexpr std::array<int,8> chain={-1,0,1,2,3,4,5,6};
constexpr std::array<int,8> fork_shape={-1,0,1,2,3,4,5,1};
// Includes target mass outside Q, and conditionals that change with ancestry.
Mass target_mass(int previous) {
    if(previous==0)return {.17,.59,.24};
    if(previous==1)return {.63,.11,.26};
    return {.29,.43,.28};
}
Mass proposal_mass(int previous) {
    if(previous==0)return {.73,.27,0};
    if(previous==1)return {.08,.67,.25};
    return {.41,.36,.23};
}
}
TEST(forest_policy_measures_rescue_instead_of_uncertainty) {
    const double diffuse[]={.25,.25,.25,.25};
    CHECK_EQ(forest_second_rescue<4>(diffuse,diffuse),0.);
    const double p[]={.1,.9},q[]={.9,.1},outside[]={0.,0.};
    CHECK(std::abs(forest_second_rescue<2>(p,q)-.8)<1e-12);
    CHECK_EQ(forest_second_rescue<2>(outside,q),0.);
}
TEST(forest_sampling_rejects_malformed_packets_without_publication) {
    auto conditional=[](int n,const Tree& t,Mass* p){*p=proposal_mass(t.token[n]);return true;};
    auto random=[](int,int){return .4;};
    Tree tree;tree.sequence=77;
    auto bad=fork_shape;bad[3]=3;
    CHECK((!forest_propose<3,8>(bad,8,0,1,2,conditional,random,&tree)));
    CHECK_EQ(tree.sequence,77u);
    REQUIRE((forest_propose<3,8>(fork_shape,8,0,1,2,conditional,random,&tree)));
    CHECK(tree.token[2]!=tree.token[7]);
    auto target=[](int n,const Tree& t,Mass* p){*p=target_mass(t.token[n]);return true;};
    auto verify_random=[](int,int,bool){return .9;};
    ForestSampleDecision<> out;out.count=99;
    CHECK((!forest_rrs<3,8>(tree,2,2,8,target,verify_random,[](int){return false;},&out)));
    CHECK_EQ(out.count,99);
    tree.token[7]=tree.token[2];
    CHECK((!forest_rrs<3,8>(tree,1,2,8,target,verify_random,[](int){return false;},&out)));
    CHECK_EQ(out.count,99);
}
TEST(forest_joint_completed_sequence_law_with_adaptive_topology_eos_and_rounds) {
    // Exercise the combined proposal/verifier, not preselected synthetic children.
    // Completed outputs include EOS, cap completion, every residual/rejection
    // depth, target-only support, and topology changes between rounds.
    std::map<std::vector<int>,double> expected;
    auto enumerate=[&](auto&& self,std::vector<int> path,int previous,double mass)->void {
        Mass p=target_mass(previous);
        for(int x=0;x<3;++x){auto next=path;next.push_back(x);
            if(x==2 || next.size()==5)expected[next]+=mass*p[x];
            else self(self,std::move(next),x,mass*p[x]);}
    };
    enumerate(enumerate,{},0,1.);
    constexpr int samples=300000;
    std::map<std::vector<int>,int> observed;
    std::mt19937_64 proposal_rng(918737),verify_rng(811923);
    auto uniform=[](std::mt19937_64& r){return double(r()>>11)*0x1p-53;};
    int chain_rounds=0,tree_rounds=0,alternate=0;
    for(int sample=0;sample<samples;++sample){
        std::vector<int> answer;int previous=0;uint64_t generation=0;
        while(answer.size()<5){
            // Pre-draw policy uses committed context only.
            const bool branch=previous==0 && answer.size()%2==0;
            branch?++tree_rounds:++chain_rounds;
            Tree tree;
            auto conditional=[](int n,const Tree& t,Mass* p){*p=proposal_mass(t.token[n]);return true;};
            REQUIRE((forest_propose<3,8>(branch?fork_shape:chain,8,previous,sample,generation,conditional,
                [&](int,int){return uniform(proposal_rng);},&tree)));
            ForestSampleDecision<> decision;
            auto target=[](int n,const Tree& t,Mass* p){*p=target_mass(t.token[n]);return true;};
            REQUIRE((forest_rrs<3,8>(tree,sample,generation,5-answer.size(),target,
                [&](int,int,bool){return uniform(verify_rng);},[](int x){return x==2;},&decision)));
            CHECK_EQ(tree.depth[decision.leaf],decision.count-1);
            if(branch && decision.leaf==7)++alternate;
            answer.insert(answer.end(),decision.tokens.begin(),decision.tokens.begin()+decision.count);
            previous=answer.back();++generation;
            if(previous==2)break;
        }
        ++observed[answer];
    }
    CHECK(chain_rounds>0);CHECK(tree_rounds>0);CHECK(alternate>0);
    for(const auto& [sequence,count]:observed)CHECK(expected.count(sequence)==1);
    double total_variation=0;
    for(const auto& [sequence,p]:expected){
        const double actual=double(observed[sequence])/samples;
        total_variation+=std::abs(actual-p);
        // Conservative deterministic-seed bound across all completed outcomes.
        CHECK(std::abs(actual-p)<7*std::sqrt(p*(1-p)/samples)+10./samples);
    }
    CHECK(total_variation/2<.012);
}
TEST(forest_block_and_fork_joint_completed_sequence_law) {
    // Exercise the combined proposal/verifier, not preselected synthetic children.
    // Completed outputs include EOS, cap completion, every residual/rejection
    // depth, target-only support, and topology changes between rounds.
    std::map<std::vector<int>,double> expected;
    auto enumerate=[&](auto&& self,std::vector<int> path,int previous,double mass)->void {
        Mass p=target_mass(previous);
        for(int x=0;x<3;++x){auto next=path;next.push_back(x);
            if(x==2 || next.size()==7)expected[next]+=mass*p[x];
            else self(self,std::move(next),x,mass*p[x]);}
    };
    enumerate(enumerate,{},0,1.);
    for(int alternate_length=1;alternate_length<=2;++alternate_length)
    for(int fork_parent=0;fork_parent<5;++fork_parent){
    auto shape=fork_shape;shape[7]=fork_parent;
    if(alternate_length==2){shape[6]=fork_parent;shape[7]=6;}
    constexpr int samples=300000;
    std::map<std::vector<int>,int> observed;
    std::mt19937_64 proposal_rng(918737),verify_rng(811923);
    auto uniform=[](std::mt19937_64& r){return double(r()>>11)*0x1p-53;};
    int chain_rounds=0,tree_rounds=0,alternate=0;
    for(int sample=0;sample<samples;++sample){
        std::vector<int> answer;int previous=0;uint64_t generation=0;
        while(answer.size()<7){
            // Pre-draw policy uses committed context only.
            const bool branch=previous==0 && answer.size()%2==0;
            branch?++tree_rounds:++chain_rounds;
            Tree tree;
            auto conditional=[](int n,const Tree& t,Mass* p){*p=proposal_mass(t.token[n]);return true;};
            REQUIRE((forest_propose<3,8>(branch?shape:chain,8,previous,sample,generation,conditional,
                [&](int,int){return uniform(proposal_rng);},&tree)));
            ForestSampleDecision<> decision;
            auto target=[](int n,const Tree& t,Mass* p){*p=target_mass(t.token[n]);return true;};
            REQUIRE((forest_block_rrs<3,8>(tree,sample,generation,7-answer.size(),target,
                [&](int,int,int){return uniform(verify_rng);},[](int x){return x==2;},&decision)));
            CHECK_EQ(tree.depth[decision.leaf],decision.count-1);
            if(branch && decision.leaf==7)++alternate;
            answer.insert(answer.end(),decision.tokens.begin(),decision.tokens.begin()+decision.count);
            previous=answer.back();++generation;
            if(previous==2)break;
        }
        ++observed[answer];
    }
    CHECK(chain_rounds>0);CHECK(tree_rounds>0);CHECK(alternate>0);
    for(const auto& [sequence,count]:observed)CHECK(expected.count(sequence)==1);
    double total_variation=0;
    for(const auto& [sequence,p]:expected){
        const double actual=double(observed[sequence])/samples;
        total_variation+=std::abs(actual-p);
        // Conservative deterministic-seed bound across all completed outcomes.
        CHECK(std::abs(actual-p)<7*std::sqrt(p*(1-p)/samples)+10./samples);
    }
    CHECK(total_variation/2<.012);
    }
}
TEST(forest_primary_block_joint_completed_sequence_law) {
    // Exercise the combined proposal/verifier, not preselected synthetic children.
    // Completed outputs include EOS, cap completion, every residual/rejection
    // depth, target-only support, and topology changes between rounds.
    std::map<std::vector<int>,double> expected;
    auto enumerate=[&](auto&& self,std::vector<int> path,int previous,double mass)->void {
        Mass p=target_mass(previous);
        for(int x=0;x<3;++x){auto next=path;next.push_back(x);
            if(x==2 || next.size()==7)expected[next]+=mass*p[x];
            else self(self,std::move(next),x,mass*p[x]);}
    };
    enumerate(enumerate,{},0,1.);
    for(int alternate_length=1;alternate_length<=2;++alternate_length)
    for(int fork_parent=0;fork_parent<5;++fork_parent){
    auto shape=fork_shape;shape[7]=fork_parent;
    if(alternate_length==2){shape[6]=fork_parent;shape[7]=6;}
    constexpr int samples=300000;
    std::map<std::vector<int>,int> observed;
    std::mt19937_64 proposal_rng(918737),verify_rng(811923);
    auto uniform=[](std::mt19937_64& r){return double(r()>>11)*0x1p-53;};
    int chain_rounds=0,tree_rounds=0,alternate=0;
    for(int sample=0;sample<samples;++sample){
        std::vector<int> answer;int previous=0;uint64_t generation=0;
        while(answer.size()<7){
            // Pre-draw policy uses committed context only.
            const bool branch=previous==0 && answer.size()%2==0;
            branch?++tree_rounds:++chain_rounds;
            Tree tree;
            auto conditional=[](int n,const Tree& t,Mass* p){*p=proposal_mass(t.token[n]);return true;};
            REQUIRE((forest_propose<3,8>(branch?shape:chain,8,previous,sample,generation,conditional,
                [&](int,int){return uniform(proposal_rng);},&tree)));
            ForestSampleDecision<> decision;
            auto target=[](int n,const Tree& t,Mass* p){*p=target_mass(t.token[n]);return true;};
            REQUIRE((forest_primary_block_rrs<3,8>(tree,sample,generation,7-answer.size(),target,
                [&](int,int,int){return uniform(verify_rng);},[](int x){return x==2;},&decision)));
            CHECK_EQ(tree.depth[decision.leaf],decision.count-1);
            if(branch && decision.leaf==7)++alternate;
            answer.insert(answer.end(),decision.tokens.begin(),decision.tokens.begin()+decision.count);
            previous=answer.back();++generation;
            if(previous==2)break;
        }
        ++observed[answer];
    }
    CHECK(chain_rounds>0);CHECK(tree_rounds>0);CHECK(alternate>0);
    for(const auto& [sequence,count]:observed)CHECK(expected.count(sequence)==1);
    double total_variation=0;
    for(const auto& [sequence,p]:expected){
        const double actual=double(observed[sequence])/samples;
        total_variation+=std::abs(actual-p);
        // Conservative deterministic-seed bound across all completed outcomes.
        CHECK(std::abs(actual-p)<7*std::sqrt(p*(1-p)/samples)+10./samples);
    }
    CHECK(total_variation/2<.012);
    }
}

RAD_TEST_MAIN()
