/* Joint proposal/RRS reference for adaptive forest validation.
 * This is a host oracle, not a serving kernel. Topology is fixed before any
 * proposal draws. Siblings draw without replacement from the parent's actual
 * conditional Q; verification subtracts that SAME remaining Q after rejection.
 * No target or proposal probability may be silently replaced on malformed input.
 */
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace rad {
template<int V> using ForestMass = std::array<double,V>;

template<int V> bool forest_normalize(ForestMass<V>& p) {
    double sum=0;
    for (double x:p) { if (!std::isfinite(x) || x<0) return false; sum+=x; }
    if (!(sum>0) || !std::isfinite(sum)) return false;
    for (double& x:p) x/=sum;
    return true;
}
template<int V> int forest_draw(const ForestMass<V>& p,double u) {
    if (!(u>=0 && u<1)) return -1;
    double sum=0;int last=-1;
    for (int i=0;i<V;++i) if (p[i]>0) { last=i;sum+=p[i];if (u<sum) return i; }
    return last;
}

template<int V,int N=8> struct ForestSampleTree {
    uint64_t sequence=0,generation=0;
    int count=0;
    std::array<int,N> parent{},depth{},token{};
    // Original parent Q, never the Q after removing a sibling.
    std::array<ForestMass<V>,N> q{};
};

// Conditional(node, tree, &Q) uses only that node's ancestry and context.
// Random(parent, sibling_ordinal) is a separate proposal RNG domain.
// Publish nothing on malformed topology, unsupported Q or exhausted support.
template<int V,int N,class Conditional,class Random>
bool forest_propose(const std::array<int,N>& parents,int count,int anchor,
        uint64_t sequence,uint64_t generation,Conditional conditional,Random random,
        ForestSampleTree<V,N>* out) {
    if (!out || count<1 || count>N || parents[0]!=-1 || anchor<0 || anchor>=V) return false;
    ForestSampleTree<V,N> tree{};
    tree.sequence=sequence;tree.generation=generation;tree.count=count;
    tree.parent=parents;tree.token[0]=anchor;
    std::array<ForestMass<V>,N> remaining{};
    std::array<int,N> children{};
    for (int i=1;i<count;++i) {
        const int p=parents[i];if (p<0 || p>=i) return false;
        tree.depth[i]=tree.depth[p]+1;
        if (!children[p]) {
            if (!conditional(p,tree,&tree.q[p]) || !forest_normalize<V>(tree.q[p])) return false;
            remaining[p]=tree.q[p];
        } else if (!forest_normalize<V>(remaining[p])) return false;
        const int x=forest_draw<V>(remaining[p],random(p,children[p]++));
        if (x<0) return false;
        tree.token[i]=x;remaining[p][x]=0;
    }
    *out=tree;return true;
}

template<int N=8> struct ForestSampleDecision {
    int leaf=0,count=0;
    std::array<int,N> tokens{};
};

// Target(node, tree, &P) supplies the filtered conditional target distribution.
// Random(node, sibling_ordinal, residual) MUST be independent of proposal draws.
// EOS/cap output is terminal: its child input state is never committed.
template<int V,int N,class Target,class Random,class Stop>
bool forest_rrs(const ForestSampleTree<V,N>& tree,uint64_t sequence,uint64_t generation,
        int cap,Target target,Random random,Stop stop,ForestSampleDecision<N>* out) {
    if (!out || tree.sequence!=sequence || tree.generation!=generation ||
        tree.count<1 || tree.count>N || cap<1 || tree.parent[0]!=-1 || tree.depth[0]!=0 ||
        tree.token[0]<0 || tree.token[0]>=V) return false;
    for (int i=1;i<tree.count;++i) {
        int p=tree.parent[i];
        if(p<0 || p>=i || tree.depth[i]!=tree.depth[p]+1 || tree.token[i]<0 || tree.token[i]>=V) return false;
        for(int j=1;j<i;++j) if(tree.parent[j]==p && tree.token[j]==tree.token[i]) return false;
    }
    ForestSampleDecision<N> next{};int node=0;
    while (next.count<N) {
        ForestMass<V> p{};
        if (!target(node,tree,&p) || !forest_normalize<V>(p)) return false;
        ForestMass<V> q=tree.q[node];
        int selected=-1,ordinal=0;
        for (int child=1;child<tree.count;++child) if (tree.parent[child]==node) {
            if (!forest_normalize<V>(q)) return false;
            const int x=tree.token[child];
            const double u=random(node,ordinal++,false);
            if (!(u>=0 && u<1) || !(q[x]>0)) return false;
            if (u*q[x]<p[x]) { selected=child;break; }
            // Sequential RRS: after each rejection both P and Q change.
            for (int k=0;k<V;++k) p[k]=p[k]>q[k] ? p[k]-q[k] : 0;
            if (!forest_normalize<V>(p)) return false;
            q[x]=0;
        }
        const int token=selected>=0 ? tree.token[selected] : forest_draw<V>(p,random(node,ordinal,true));
        if (token<0) return false;
        next.tokens[next.count++]=token;next.leaf=node;
        if (selected<0 || stop(token) || next.count>=cap) { *out=next;return true; }
        node=selected;
    }
    return false;
}
} // namespace rad

namespace rad {
// Hybrid oracle: preserve maximal block verification on contiguous stems, use
// RRS only at a fork. A completely accepted stem delegates its next-token draw
// to the fork/leaf verifier; a partially accepted stem terminates in its residual.
template<int V,int N,class Target,class Random,class Stop>
bool forest_block_rrs(const ForestSampleTree<V,N>& tree,uint64_t sequence,uint64_t generation,
        int cap,Target target,Random random,Stop stop,ForestSampleDecision<N>* out) {
    if(!out || tree.sequence!=sequence || tree.generation!=generation || tree.count<1 ||
       tree.count>N || cap<1 || tree.parent[0]!=-1 || tree.depth[0]!=0) return false;
    for(int c=1;c<tree.count;++c){int p=tree.parent[c];
        if(p<0||p>=c||tree.depth[c]!=tree.depth[p]+1||tree.token[c]<0||tree.token[c]>=V)return false;
        for(int j=1;j<c;++j)if(tree.parent[j]==p&&tree.token[j]==tree.token[c])return false;
    }
    auto children=[&](int n,int* only){int count=0;for(int c=1;c<tree.count;++c)
        if(tree.parent[c]==n){++count;*only=c;}return count;};
    auto load=[&](int n,ForestMass<V>* p){return target(n,tree,p)&&forest_normalize<V>(*p);};
    auto uniform=[&](int n,int ordinal,int domain){return random(n,ordinal,domain);};
    ForestSampleDecision<N> result{};int node=0;
    auto emit=[&](int token,int leaf){result.tokens[result.count++]=token;result.leaf=leaf;
        return stop(token)||result.count>=cap;};
    while(result.count<N){
        int child=-1;
        if(children(node,&child)==1){
            int path[N],length=0;path[0]=node;
            while(length+1<N&&children(path[length],&child)==1)path[++length]=child;
            std::array<ForestMass<V>,N> p{},q{};
            for(int i=0;i<=length;++i){if(!load(path[i],&p[i]))return false;
                if(i<length){q[i]=tree.q[path[i]];if(!forest_normalize<V>(q[i]))return false;}}
            double a[N]={1};int selected=0;
            for(int i=1;i<=length;++i){
                int x=tree.token[path[i]];if(!(q[i-1][x]>0))return false;
                a[i]=std::min(1.,a[i-1]*p[i-1][x]/q[i-1][x]);if(!(a[i]>0))break;
                double rho=a[i];
                if(i<length){double mass=0;for(int k=0;k<V;++k)mass+=std::max(0.,a[i]*p[i][k]-q[i][k]);
                    double denominator=mass+1-a[i];rho=denominator>0?mass/denominator:0;}
                double u=uniform(path[i-1],0,2);if(!(u>=0&&u<1))return false;
                if(u<rho)selected=i;
            }
            for(int i=1;i<=selected;++i)if(emit(tree.token[path[i]],path[i-1])){*out=result;return true;}
            node=path[selected];
            if(selected==length)continue;
            ForestMass<V> residual{};
            for(int k=0;k<V;++k)residual[k]=std::max(0.,a[selected]*p[selected][k]-q[selected][k]);
            if(!forest_normalize<V>(residual))residual=p[selected];
            int token=forest_draw<V>(residual,uniform(node,0,3));if(token<0)return false;
            emit(token,node);*out=result;return true;
        }
        ForestMass<V> p{},q=tree.q[node];if(!load(node,&p))return false;
        int selected=-1,ordinal=0;
        for(int c=1;c<tree.count;++c)if(tree.parent[c]==node){
            if(!forest_normalize<V>(q))return false;
            int x=tree.token[c];double u=uniform(node,ordinal++,0);
            if(!(q[x]>0)||!(u>=0&&u<1))return false;
            if(u*q[x]<p[x]){selected=c;break;}
            for(int k=0;k<V;++k)p[k]=std::max(0.,p[k]-q[k]);
            if(!forest_normalize<V>(p))return false;q[x]=0;
        }
        int token=selected>=0?tree.token[selected]:forest_draw<V>(p,uniform(node,ordinal,1));
        if(token<0)return false;
        const bool end=emit(token,node);
        if(selected<0||end){*out=result;return true;}
        node=selected;
    }
    return false;
}
}

namespace rad {
// Preserve the entire first-child block. At its rejection point, speculate
// directly from that block residual with remaining without-replacement siblings.
template<int V,int N,class Target,class Random,class Stop>
bool forest_primary_block_rrs(const ForestSampleTree<V,N>& tree,uint64_t sequence,uint64_t generation,
        int cap,Target target,Random random,Stop stop,ForestSampleDecision<N>* out) {
    if(!out || tree.sequence!=sequence || tree.generation!=generation || tree.count<1 ||
       tree.count>N || cap<1 || tree.parent[0]!=-1 || tree.depth[0]!=0) return false;
    for(int c=1;c<tree.count;++c){int p=tree.parent[c];
        if(p<0||p>=c||tree.depth[c]!=tree.depth[p]+1||tree.token[c]<0||tree.token[c]>=V)return false;
        for(int j=1;j<c;++j)if(tree.parent[j]==p&&tree.token[j]==tree.token[c])return false;
    }
    auto children=[&](int n,int* only){int count=0;for(int c=1;c<tree.count;++c)
        if(tree.parent[c]==n){if(!count)*only=c;++count;}return count;};
    auto load=[&](int n,ForestMass<V>* p){return target(n,tree,p)&&forest_normalize<V>(*p);};
    auto uniform=[&](int n,int ordinal,int domain){return random(n,ordinal,domain);};
    ForestSampleDecision<N> result{};int node=0;
    auto emit=[&](int token,int leaf){result.tokens[result.count++]=token;result.leaf=leaf;
        return stop(token)||result.count>=cap;};
    while(result.count<N){
        int child=-1;
        if(children(node,&child)>0){
            int path[N],length=0;path[0]=node;
            while(length+1<N&&children(path[length],&child)>0)path[++length]=child;
            std::array<ForestMass<V>,N> p{},q{};
            for(int i=0;i<=length;++i){if(!load(path[i],&p[i]))return false;
                if(i<length){q[i]=tree.q[path[i]];if(!forest_normalize<V>(q[i]))return false;}}
            double a[N]={1};int selected=0;
            for(int i=1;i<=length;++i){
                int x=tree.token[path[i]];if(!(q[i-1][x]>0))return false;
                a[i]=std::min(1.,a[i-1]*p[i-1][x]/q[i-1][x]);if(!(a[i]>0))break;
                double rho=a[i];
                if(i<length){double mass=0;for(int k=0;k<V;++k)mass+=std::max(0.,a[i]*p[i][k]-q[i][k]);
                    double denominator=mass+1-a[i];rho=denominator>0?mass/denominator:0;}
                double u=uniform(path[i-1],0,2);if(!(u>=0&&u<1))return false;
                if(u<rho)selected=i;
            }
            for(int i=1;i<=selected;++i)if(emit(tree.token[path[i]],path[i-1])){*out=result;return true;}
            node=path[selected];
            if(selected==length)continue;
            ForestMass<V> residual{};
            for(int k=0;k<V;++k)residual[k]=std::max(0.,a[selected]*p[selected][k]-q[selected][k]);
            if(!forest_normalize<V>(residual))residual=p[selected];
            // The block selection depends only on the primary path, never on
            // these independently drawn siblings. Replacing its residual draw
            // with an exact speculative sampler preserves the joint output law.
            ForestMass<V> remaining=q[selected];
            const int primary=path[selected+1];remaining[tree.token[primary]]=0;
            int alternate=-1,ordinal=1;
            for(int c=1;c<tree.count;++c)if(tree.parent[c]==node && c!=primary){
                if(!forest_normalize<V>(remaining))return false;
                const int x=tree.token[c];const double u=uniform(node,ordinal++,0);
                if(!(remaining[x]>0)||!(u>=0&&u<1))return false;
                if(u*remaining[x]<residual[x]){alternate=c;break;}
                for(int k=0;k<V;++k)residual[k]=std::max(0.,residual[k]-remaining[k]);
                if(!forest_normalize<V>(residual))return false;
                remaining[x]=0;
            }
            if(alternate>=0){
                if(emit(tree.token[alternate],node)){*out=result;return true;}
                node=alternate;continue;
            }
            int token=forest_draw<V>(residual,uniform(node,0,3));if(token<0)return false;
            emit(token,node);*out=result;return true;
        }
        ForestMass<V> p{},q=tree.q[node];if(!load(node,&p))return false;
        int selected=-1,ordinal=0;
        for(int c=1;c<tree.count;++c)if(tree.parent[c]==node){
            if(!forest_normalize<V>(q))return false;
            int x=tree.token[c];double u=uniform(node,ordinal++,0);
            if(!(q[x]>0)||!(u>=0&&u<1))return false;
            if(u*q[x]<p[x]){selected=c;break;}
            for(int k=0;k<V;++k)p[k]=std::max(0.,p[k]-q[k]);
            if(!forest_normalize<V>(p))return false;q[x]=0;
        }
        int token=selected>=0?tree.token[selected]:forest_draw<V>(p,uniform(node,ordinal,1));
        if(token<0)return false;
        const bool end=emit(token,node);
        if(selected<0||end){*out=result;return true;}
        node=selected;
    }
    return false;
}
}
