#include "forest_proposal.h"
#include <hip/hip_runtime.h>
#include <cmath>
namespace {
__device__ float bf(uint16_t x){return __uint_as_float(uint32_t(x)<<16);}
// Three disjoint domains. No reusable KV address enters semantic randomness.
__device__ double uniform(uint64_t seed,uint64_t base,int node,int ordinal,uint64_t domain){
    uint64_t x=seed^(base*0x9e3779b97f4a7c15ULL)^domain^
        (uint64_t(node+1)*0xd1b54a32d192ed03ULL)^(uint64_t(ordinal+1)*0x94d049bb133111ebULL);
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;
    return double((x^(x>>31))>>11)*0x1p-53;
}
constexpr uint64_t proposal_key=0x4650524f504f5345ULL;
constexpr uint64_t accept_key=0x4641434345505421ULL;
constexpr uint64_t residual_key=0x4652455349445541ULL;
constexpr uint64_t block_accept_key=0x46424c4f434b4143ULL;
constexpr uint64_t block_residual_key=0x46424c4f434b5245ULL;
// Only context-derived scores admit the tree. The existing chain output is never read:
// topology cannot depend on a proposal realization. Admission precedes all
// tree-domain draws. Unused chain draws are stateless and in a separate domain.
__global__ __launch_bounds__(256) void propose(rad::ForestProposalArgs a){
    const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
    __shared__ float products[256],scores[16];
    __shared__ int bad,admitted;
    auto& tree=*a.packet;
    if(!tid){
        *a.status=0;bad=0;admitted=0;tree={};
        tree.sequence=a.sequence;tree.seed=a.seed;tree.draw_base=a.base;tree.temperature=a.temperature>0?a.temperature:1.f;
        tree.count=8;tree.parent[0]=-1;tree.token[0]=a.anchor[0];
        // Five-node primary continuation plus a two-node alternate at the root.
        for(int i=1;i<6;++i)tree.parent[i]=i-1;
        tree.parent[6]=0;tree.parent[7]=6;
        for(int i=1;i<8;++i)tree.depth[i]=tree.depth[tree.parent[i]]+1;
        if(tree.token[0]<0||tree.token[0]>=a.vocab)bad=1;
    }
    __syncthreads();
    if(bad){if(!tid)*a.status=-1;return;}
    // Context-only greedy lookahead chooses a fork depth BEFORE any tree
    // proposal draw. The sampled primary path may differ; its Q is recomputed
    // below with the actual sampled predecessor. This is an admission heuristic,
    // not a claim that proposal confidence equals target agreement.
    __shared__ int policy_previous,fork_parent;
    __shared__ double reach,best_gain;
    if(!tid){policy_previous=tree.token[0];fork_parent=0;reach=1.;best_gain=0.;}
    __syncthreads();
    for(int pos=0;pos<5 && a.policy_fork<0;++pos){
        const int at=pos*a.hp_ld+tid;
        const float feature=a.hp_f32?((const float*)a.hp)[at]:bf(((const uint16_t*)a.hp)[at]);
        products[tid]=feature*bf(a.pred[(size_t)policy_previous*256+tid]);
        __syncthreads();
        for(int k=wave;k<16;k+=8){
            const int token=a.ids[pos*a.cand_ld+k];float v=0;
            if(token<0||token>=a.vocab){atomicOr(&bad,1);continue;}
            #pragma unroll
            for(int j=0;j<8;++j)v=__fmaf_rn(products[lane+32*j],bf(a.succ[(size_t)token*256+lane+32*j]),v);
            #pragma unroll
            for(int mask=16;mask;mask>>=1)v+=__shfl_xor(v,mask,32);
            if(!lane)scores[k]=v+a.unary[pos*a.cand_ld+k];
        }
        __syncthreads();
        if(!tid&&!bad){
            int best=0;
            for(int k=0;k<16;++k){if(!isfinite(scores[k]))bad=1;if(scores[k]>scores[best])best=k;}
            double sum=0;const double temp=a.temperature>0?a.temperature:1.;
            for(int k=0;k<16;++k)sum+=::exp((double(scores[k])-scores[best])/temp);
            const double confidence=1./sum,gain=reach*(1.-confidence);
            if(gain>best_gain){best_gain=gain;fork_parent=pos;}
            reach*=confidence;policy_previous=a.ids[pos*a.cand_ld+best];
        }
        __syncthreads();if(bad){if(!tid)*a.status=-1;return;}
    }
    if(!tid){
        admitted=a.policy_fork>=0 || best_gain>1.-a.branch_threshold;
        if(a.policy_fork>=0)fork_parent=a.policy_fork;
        for(int i=1;i<7;++i)tree.parent[i]=i-1;
        tree.parent[7]=fork_parent;
        for(int i=1;i<8;++i)tree.depth[i]=tree.depth[tree.parent[i]]+1;
    }
    __syncthreads();if(!admitted)return;
    // A parent's Q is computed once, with its actual sampled predecessor.
    // Six primary proposals plus one alternate at the pre-draw policy depth.
    for(int parent=0;parent<8;++parent){
        int child_count=0;for(int c=1;c<8;++c)child_count+=tree.parent[c]==parent;
        // Leaf 7 continuation Q supports the alternate-extension diagnostic.
        if(!child_count && parent!=7)continue;
        const int pos=tree.depth[parent],previous=tree.token[parent];
        const int at=pos*a.hp_ld+tid;
        const float feature=a.hp_f32?((const float*)a.hp)[at]:bf(((const uint16_t*)a.hp)[at]);
        products[tid]=feature*bf(a.pred[(size_t)previous*256+tid]);
        __syncthreads();
        for(int k=wave;k<16;k+=8){
            const int token=a.ids[pos*a.cand_ld+k];float v=0;
            if(token<0||token>=a.vocab){atomicOr(&bad,1);continue;}
            #pragma unroll
            for(int j=0;j<8;++j)v=__fmaf_rn(products[lane+32*j],bf(a.succ[(size_t)token*256+lane+32*j]),v);
            #pragma unroll
            for(int mask=16;mask;mask>>=1)v+=__shfl_xor(v,mask,32);
            if(!lane)scores[k]=v+a.unary[pos*a.cand_ld+k];
        }
        __syncthreads();
        if(!tid&&!bad){
            int best=0;
            for(int k=0;k<16;++k){
                tree.ids[parent][k]=a.ids[pos*a.cand_ld+k];
                tree.logits[parent][k]=scores[k];tree.unary[parent][k]=a.unary[pos*a.cand_ld+k];
                if(!isfinite(scores[k]))bad=1;
                for(int j=0;j<k;++j)if(tree.ids[parent][j]==tree.ids[parent][k])bad=1;
                if(scores[k]>scores[best])best=k;
            }
            double sum=0,remaining[16];
            const double temperature=a.temperature>0?a.temperature:1.;
            for(int k=0;k<16;++k){remaining[k]=::exp((double(scores[k])-scores[best])/temperature);sum+=remaining[k];}
            for(int k=0;k<16;++k)tree.q[parent][k]=remaining[k]/sum;
            if(admitted&&!bad){
                sum=0;for(int k=0;k<16;++k){remaining[k]=tree.q[parent][k];sum+=remaining[k];}
                int ordinal=0;
                for(int child=1;child<8;++child)if(tree.parent[child]==parent){
                    int pick=-1;
                    if(a.temperature>0){
                        double cut=uniform(a.seed,a.base,parent,ordinal,proposal_key)*sum;
                        for(int k=0;k<16;++k)if(remaining[k]>0){pick=k;cut-=remaining[k];if(cut<0)break;}
                    }else{
                        for(int k=0;k<16;++k)if(remaining[k]>0&&(pick<0||scores[k]>scores[pick]))pick=k;
                    }
                    if(pick<0){bad=1;break;}
                    tree.token[child]=tree.ids[parent][pick];remaining[pick]=0;
                    sum=0;for(int k=0;k<16;++k)sum+=remaining[k];
                    ++ordinal;
                }
            }
        }
        __syncthreads();
        if(bad){if(!tid)*a.status=-1;return;}
        if(!admitted)return;
    }
    if(!tid){
        for(int i=1;i<8;++i)a.output[i-1]=tree.token[i];
        for(int i=0;i<8;++i)a.parents[i]=tree.parent[i];
        *a.status=1;
    }
}
__device__ int load_target(const rad::ForestVerifyArgs& a,int node,int* ids,double* p){
    const auto* target=a.logits+node*a.width;const auto* target_ids=a.ids+node*a.width;
    float top=-INFINITY;int n=0;
    for(int k=0;k<a.width;++k){
        if(target_ids[k]<0)continue;
        if(target_ids[k]>=a.vocab||isnan(target[k])||target[k]==INFINITY)return -1;
        if(target[k]>top)top=target[k];
    }
    if(top==-INFINITY)return -1;
    double sum=0;
    for(int k=0;k<a.width;++k)if(target_ids[k]>=0&&target[k]!=-INFINITY){
        int j=0;while(j<n&&ids[j]!=target_ids[k])++j;
        if(j==n){ids[n]=target_ids[k];p[n++]=0;}
        double w=::exp(double(target[k])-top);p[j]+=w;sum+=w;
    }
    if(!(sum>0)||!isfinite(sum))return -1;
    for(int k=0;k<n;++k)p[k]/=sum;
    return n;
}
__device__ double original_q(const rad::ForestDevicePacket& t,int node,int token,double total){
    for(int k=0;k<16;++k)if(t.ids[node][k]==token)return t.q[node][k]/total;
    return 0;
}
// Correctness-first bounded verifier. Target support is the sampler's full
// 1024-entry filtered plane, not the isolated probe's 128-entry limit.
__global__ void verify(rad::ForestVerifyArgs a){
    if(threadIdx.x)return;
    *a.status=-1;*a.accepted=-1;*a.selected=-1;
    const auto& t=*a.packet;
    if(t.version!=2||t.count!=8||t.sequence!=a.sequence||t.seed!=a.seed||
       t.draw_base!=a.draw_base||t.parent[0]!=-1||t.depth[0]!=0||a.rows!=8||a.cap<1)return;
    for(int c=1;c<8;++c){
        int p=t.parent[c];if(p<0||p>=c||t.depth[c]!=t.depth[p]+1||t.token[c]<0||t.token[c]>=a.vocab)return;
        for(int j=1;j<c;++j)if(t.parent[j]==p&&t.token[j]==t.token[c])return;
    }
    __shared__ double p[1024],q[16];
    __shared__ int ids[1024];
    int tokens[8],count=0,node=0;
    double qtotal[8]={};int child_count[8]={},only_child[8]={};
    for(int c=1;c<8;++c){const int parent=t.parent[c];if(!child_count[parent]++)only_child[parent]=c;}
    for(int parent=0;parent<8;++parent)if(child_count[parent]){
        for(int k=0;k<16;++k){
            if(t.ids[parent][k]<0||t.ids[parent][k]>=a.vocab||t.q[parent][k]<0||!isfinite(t.q[parent][k]))return;
            for(int j=0;j<k;++j)if(t.ids[parent][j]==t.ids[parent][k])return;
            qtotal[parent]+=t.q[parent][k];
        }
        if(!(qtotal[parent]>0)||!isfinite(qtotal[parent]))return;
    }
    if(a.calibrate){
        double totals[8]={};int nodes=0;
        for(int parent=0;parent<8;++parent)if(child_count[parent]){
            int n=load_target(a,parent,ids,p);if(n<0)return;++nodes;
            for(int k=0;k<n;++k)if(original_q(t,parent,ids[k],qtotal[parent])>0)totals[7]+=p[k];
            for(int mode=0;mode<7;++mode){
                double weights[16],sum=0,top=-INFINITY;
                for(int k=0;k<16;++k){
                    const double full=t.logits[parent][k],unary=t.unary[parent][k];
                    double score=full;
                    if(mode==0)score*=2.;else if(mode==2)score*=.5;
                    else if(mode>=3){const double coupling=mode==3?0.:mode==4?.5:mode==5?1.5:2.;score=unary+coupling*(full-unary);}
                    weights[k]=score/t.temperature;if(weights[k]>top)top=weights[k];
                }
                for(int k=0;k<16;++k){weights[k]=::exp(weights[k]-top);sum+=weights[k];}
                for(int k=0;k<n;++k){
                    double qx=0;for(int j=0;j<16;++j)if(t.ids[parent][j]==ids[k])qx=weights[j]/sum;
                    totals[mode]+=p[k]<qx?p[k]:qx;
                }
            }
        }
        for(int mode=0;mode<8;++mode)a.status[mode+1]=__float_as_int(float(totals[mode]/nodes));
        // This target row is already verified. Estimate acceptance of one more
        // alternate token without another target pass or a proposal draw.
        int n=load_target(a,7,ids,p);if(n<0)return;
        double total=0,overlap=0;for(int k=0;k<16;++k)total+=t.q[7][k];
        if(!(total>0))return;
        for(int k=0;k<n;++k){double qx=original_q(t,7,ids[k],total);overlap+=p[k]<qx?p[k]:qx;}
        a.status[7]=__float_as_int(float(overlap));
    }
    // Compact lagged feedback: only a reached fork can update future policy.
    a.status[1]=-1;a.status[2]=0;a.status[3]=0;
    for(int parent=0;parent<8;++parent)if(child_count[parent]>1)a.status[1]=t.depth[parent];
    auto publish=[&](int leaf){
        for(int k=0;k<count;++k)a.output[k]=tokens[k];
        *a.accepted=count-1;*a.selected=leaf;*a.status=0;
    };
    auto terminal=[&](int token){bool end=count>=a.cap;
        for(int j=0;j<a.n_eos;++j)end|=token==a.eos[j];return end;};
    while(count<8){
        // Keep the complete first-child block, including across a fork. Only
        // its terminal residual may consult an independently drawn alternate.
        if(child_count[node]>0){
            int path[8],length=0;path[0]=node;
            while(length<7&&child_count[path[length]]>0){path[length+1]=only_child[path[length]];++length;}
            double weights[8]={1};int selected=0;
            for(int i=1;i<=length;++i){
                const int parent=path[i-1],x=t.token[path[i]];
                int n=load_target(a,parent,ids,p);if(n<0)return;
                double px=0;for(int k=0;k<n;++k)if(ids[k]==x)px=p[k];
                double qx=original_q(t,parent,x,qtotal[parent]);if(!(qx>0))return;
                weights[i]=weights[i-1]*px/qx;if(weights[i]>1)weights[i]=1;
                if(!(weights[i]>0))break;
                double rho=weights[i];
                if(i<length){
                    const int next=path[i];n=load_target(a,next,ids,p);if(n<0)return;
                    double mass=0;for(int k=0;k<n;++k){
                        double residual=weights[i]*p[k]-original_q(t,next,ids[k],qtotal[next]);
                        mass+=residual>0?residual:0;
                    }
                    double denominator=mass+1-weights[i];rho=denominator>0?mass/denominator:0;
                }
                if(uniform(a.seed,a.base,parent,0,block_accept_key)<rho)selected=i;
            }
            for(int i=1;i<=selected;++i){
                const int token=t.token[path[i]];tokens[count++]=token;
                if(terminal(token)){publish(path[i-1]);return;}
            }
            node=path[selected];
            if(selected==length)continue;
            int n=load_target(a,node,ids,p);if(n<0)return;
            double sum=0;
            for(int k=0;k<n;++k){double residual=weights[selected]*p[k]-original_q(t,node,ids[k],qtotal[node]);
                p[k]=residual>0?residual:0;sum+=p[k];}
            if(!(sum>0)){n=load_target(a,node,ids,p);if(n<0)return;sum=1;}
            for(int k=0;k<n;++k)p[k]/=sum;
            const int primary=path[selected+1];
            for(int k=0;k<16;++k)q[k]=t.ids[node][k]==t.token[primary]?0:t.q[node][k];
            int alternate=-1,ordinal=1;
            for(int child=1;child<8;++child)if(t.parent[child]==node && child!=primary){
                double qsum=0;int ix=-1;
                for(int k=0;k<16;++k){qsum+=q[k];if(t.ids[node][k]==t.token[child])ix=k;}
                if(!(qsum>0)||ix<0)return;
                for(int k=0;k<16;++k)q[k]/=qsum;
                if(!(q[ix]>0))return;
                double px=0,overlap=0;
                for(int k=0;k<n;++k){
                    if(ids[k]==t.token[child])px=p[k];
                    double qx=0;for(int j=0;j<16;++j)if(t.ids[node][j]==ids[k])qx=q[j];
                    bool bonus_possible=count+1<a.cap;
                    for(int j=0;j<a.n_eos;++j)if(ids[k]==a.eos[j])bonus_possible=false;
                    if(bonus_possible)overlap+=p[k]<qx?p[k]:qx;
                }
                a.status[1]=t.depth[node];a.status[2]=__float_as_int(float(overlap));
                a.status[3]=__float_as_int(float(weights[selected]));
                if(uniform(a.seed,a.base,node,ordinal++,accept_key)*q[ix]<px){alternate=child;break;}
                double mass=0;
                for(int k=0;k<n;++k){
                    double qx=0;for(int j=0;j<16;++j)if(t.ids[node][j]==ids[k])qx=q[j];
                    p[k]=p[k]>qx?p[k]-qx:0;mass+=p[k];
                }
                if(!(mass>0)||!isfinite(mass))return;
                for(int k=0;k<n;++k)p[k]/=mass;
                q[ix]=0;
            }
            if(alternate>=0){
                const int token=t.token[alternate];tokens[count++]=token;
                if(terminal(token)){publish(node);return;}
                node=alternate;continue;
            }
            double cut=uniform(a.seed,a.base,node,0,block_residual_key);int token=-1;
            for(int k=0;k<n;++k)if(p[k]>0){token=ids[k];cut-=p[k];if(cut<0)break;}
            if(token<0)return;tokens[count++]=token;publish(node);return;
        }
        int n=load_target(a,node,ids,p);if(n<0)return;
        // A fully accepted primary or alternate path ends with a target bonus.
        double cut=uniform(a.seed,a.base,node,0,residual_key);int token=-1;
        for(int k=0;k<n;++k)if(p[k]>0){token=ids[k];cut-=p[k];if(cut<0)break;}
        if(token<0)return;
        tokens[count++]=token;publish(node);return;
    }
}
}
extern "C" int rad_forest_proposal_launch(const rad::ForestProposalArgs* a,void* stream){
    if(!a||!a->ids||!a->unary||!a->hp||!a->anchor||!a->pred||!a->succ||!a->packet||
       !a->status||!a->output||!a->parents||a->policy_fork < -1 || a->policy_fork>4||a->vocab<1||a->cand_ld<16||a->hp_ld!=256)return -1;
    hipLaunchKernelGGL(propose,dim3(1),dim3(256),0,(hipStream_t)stream,*a);
    return hipGetLastError()==hipSuccess?0:-1;
}
extern "C" int rad_forest_verify_launch(const rad::ForestVerifyArgs* a,void* stream){
    if(!a||!a->packet||!a->ids||!a->logits||!a->output||!a->accepted||!a->selected||!a->status||
       a->width<1||a->width>1024||a->rows!=8||a->vocab<1||a->n_eos<0||(a->n_eos&&!a->eos))return -1;
    hipLaunchKernelGGL(verify,dim3(1),dim3(1),0,(hipStream_t)stream,*a);
    return hipGetLastError()==hipSuccess?0:-1;
}
