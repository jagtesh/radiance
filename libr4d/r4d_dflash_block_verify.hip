// Reconstructed from MC 1.38 Sampler::block_verify at 0x1442d0.
// MIT upstream license: third_party/megacapybara/LICENSE.
// Radiance adapter: already filtered FP32 planes and request-coordinate uniforms.
#include <hip/hip_runtime.h>
#include "r4d_dflash_block.h"
#include "r4d_emit.h"
#include <cmath>

namespace {
constexpr int target_limit=128, rounds=RAD_MTP_COUPLE_MAX_ROUNDS;
struct BlockPlane {
    const RadMtpCoupleVerifyCall& c;
    __device__ const RadDflashCoupleState& state(int row) const {
        return *reinterpret_cast<const RadDflashCoupleState*>(c.state+row*c.ld[3]);
    }
    __device__ const RadSampleParams& params(int row) const {
        return *reinterpret_cast<const RadSampleParams*>(c.params+row*c.ld[2]);
    }
    __device__ bool bound(int row) const {
        const auto& s=state(row);const auto& p=params(row);
        return !(p.flags&RAD_SP_GREEDY) && s.draw.seed==p.seed && s.pos==p.pos &&
               rad_mtp_couple_state_valid(s,c.vocab);
    }
    __device__ double q(int row,int token) const {
        const auto& s=state(row);
        for(int k=0;k<s.count;++k) if(s.ids[k]==token) return double(s.q[k]);
        return 0;
    }
};

__global__ __launch_bounds__(128) void mc_block_kernel(RadMtpCoupleVerifyCall c,int32_t* accepted,int64_t accept_ld) {
    const int first=blockIdx.x;
    if(first>=c.M)return;
    BlockPlane plane{c};
    __shared__ int length,bad,count[rounds+1],ids[rounds+1][target_limit];
    __shared__ double prob[rounds+1][target_limit],top[rounds+1];
    if(threadIdx.x==0) {
        length=0;bad=0;
        if(plane.bound(first)&&plane.state(first).round==1) {
            const auto& s0=plane.state(first);const auto& p0=plane.params(first);
            while(length<rounds&&first+length<c.M&&plane.bound(first+length)) {
                const auto& s=plane.state(first+length);const auto& p=plane.params(first+length);
                if(s.round!=length+1||s.draw.seq!=s0.draw.seq||s.draw.base!=s0.draw.base||
                   p.seed!=p0.seed||p.pos!=p0.pos+length)break;
                ++length;
            }
            if(first+length>=c.M)length=0;
            else {
                const auto& bonus=plane.params(first+length);
                if((bonus.flags&RAD_SP_GREEDY)||bonus.seed!=p0.seed||bonus.pos!=p0.pos+length)length=0;
            }
        }
    }
    __syncthreads();if(!length)return;
    // A wave reads contiguous padded slots and compacts with ballot ranks.
    // Compaction and both normalization sums retain ascending target order.
    const int lane=threadIdx.x%warpSize,wave=threadIdx.x/warpSize;
    for(int pos=wave;pos<=length;pos+=blockDim.x/warpSize) {
        const int row=first+pos;int n=0;
        for(int base=0;base<c.n_cand;base+=warpSize) {
            const int j=base+lane;
            const int token=j<c.n_cand?c.idx[row*c.ld[0]+j]:-1;
            const float value=j<c.n_cand?c.val[row*c.ld[1]+j]:-INFINITY;
            const bool invalid=token>=0&&(token>=c.vocab||value!=value||value==INFINITY);
            if(invalid)atomicOr(&bad,1);
            const bool live=token>=0&&!invalid&&value!=-INFINITY;
            const auto mask=__ballot(live);
            const int rank=__popcll(mask&((1ull<<lane)-1));
            if(live&&n+rank<target_limit){ids[pos][n+rank]=token;prob[pos][n+rank]=double(value);}
            n+=__popcll(mask);
        }
        if(n>target_limit){if(lane==0)atomicOr(&bad,1);n=target_limit;}
        __syncwarp();
        if(lane==0) {
            count[pos]=n;top[pos]=-INFINITY;
            if(n==0)atomicOr(&bad,1);
            for(int j=0;j<n;++j) {
                if(prob[pos][j]>top[pos])top[pos]=prob[pos][j];
                for(int k=0;k<j;++k)if(ids[pos][k]==ids[pos][j])atomicOr(&bad,1);
            }
        }
        __syncwarp();
        for(int j=lane;j<n;j+=warpSize)prob[pos][j]=::exp(prob[pos][j]-top[pos]);
        __syncwarp();
        if(lane==0) {
            double sum=0;for(int j=0;j<n;++j)sum+=prob[pos][j];
            double sum2=0;for(int j=0;j<n;++j){prob[pos][j]/=sum;sum2+=prob[pos][j];}
            for(int j=0;j<n;++j)prob[pos][j]/=sum2;
        }
    }
    __syncthreads();if(bad)return;
    if(threadIdx.x==0) {
        double a[rounds+1]={1};int selected=0;
        for(int i=1;i<=length;++i) {
            const int row=first+i-1,x=plane.state(row).x;
            double px=0;
            for(int j=0;j<count[i-1];++j)if(ids[i-1][j]==x){px=prob[i-1][j];break;}
            const double q=plane.q(row,x);
            if(!(q>0))break;
            a[i]=a[i-1]*px/q;if(a[i]>=1)a[i]=1;
            if(!(a[i]>0))break;
            double rho=a[i];
            if(i<length) {
                double mass=0;
                for(int j=0;j<count[i];++j)
                    mass+=rad_spechub_positive(a[i]*prob[i][j]-plane.q(first+i,ids[i][j]));
                const double denominator=(mass+1)-a[i];
                rho=denominator>0?mass/denominator:0;
            }
            const auto& p=plane.params(row);
            if(rho>rad_spechub_uniform(p.seed,p.pos,RAD_SAMPLE_KEY_ACCEPT))selected=i;
        }
        const int row=first+selected;
        const auto& p=plane.params(row);
        double mass[target_limit],sum=0;
        for(int j=0;j<count[selected];++j) {
            mass[j]=selected==length?prob[selected][j]:
                rad_spechub_positive(a[selected]*prob[selected][j]-plane.q(row,ids[selected][j]));
            sum+=mass[j];
        }
        if(!(sum>0)) {
            sum=0;for(int j=0;j<count[selected];++j){mass[j]=prob[selected][j];sum+=mass[j];}
        }
        double cut=rad_spechub_uniform(p.seed,p.pos,RAD_SAMPLE_KEY_RESID)*sum;
        int bonus=-1;
        for(int j=0;j<count[selected];++j)if(mass[j]>0) {
            bonus=ids[selected][j];cut-=mass[j];if(cut<=0)break;
        }
        if(bonus<0)return;
        for(int j=0;j<selected;++j)c.token[(first+j)*c.ld[4]]=plane.state(first+j).x;
        c.token[row*c.ld[4]]=bonus;
        for(int j=1;j<=length;++j)accepted[(first+j)*accept_ld]=-2;
        accepted[first*accept_ld]=selected;
    }
}
__global__ void mc_block_clear(int32_t* accepted,int64_t rows,int64_t ld) {
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row<rows)accepted[row*ld]=-1;
}
}

int r4d_shape_dflash_block_verify(const RadParam* p,int n,int i,RadOpdDesc* out) {
    if(i<5)return rad_dflash_couple_verify_shape(p,n,i,out);
    if(i!=5||!out)return RAD_E_INVAL;
    const int rc=rad_dflash_couple_verify_shape(p,n,0,out);
    if(rc==RAD_OK){out->dtype=RAD_I32;out->rank=2;out->shape[1]=1;}
    return rc;
}
int r4d_rad_dflash_block_verify(const RadArgs* a,RadStream stream) {
    if(!a||!a->t||a->n_t!=6)return RAD_E_INVAL;
    RadArgs base=*a;base.n_t=5;
    RadMtpCoupleVerifyCall c{};
    const int rc=rad_mtp_couple_verify_args(&base,&c,2);if(rc<0)return rc;
    const auto& t=a->t[5];
    if(c.n_cand>1024||c.M>INT32_MAX)return RAD_E_UNSUPPORTED;
    if(!t.data||t.dtype!=RAD_I32||t.rank!=2||t.shape[0]<c.M||t.shape[1]!=1||
       t.stride[0]!=1||t.stride[1]!=1||uintptr_t(t.data)%4)return RAD_E_SHAPE;
    const auto begin=uintptr_t(t.data),end=begin+c.M*4;
    for(int i=0;i<5;++i) {
        const auto& other=a->t[i];
        const auto low=uintptr_t(other.data);
        uint64_t words=1;
        for(uint32_t axis=0;axis<other.rank;++axis)words+=(other.shape[axis]-1)*other.stride[axis];
        const auto bytes=words*4; // all five validated operands are I32/F32/U32
        if(begin<low+bytes&&low<end)return RAD_E_INVAL;
    }
    int result=R4D_EMIT(stream,mc_block_clear,dim3((c.M+127)/128),dim3(128),0,(int32_t*)t.data,c.M,t.stride[0]);
    if(result<0)return result;
    result=R4D_EMIT(stream,mc_block_kernel,dim3(c.M),dim3(128),0,c,(int32_t*)t.data,t.stride[0]);
    if(result<0)return result;
    return r4d_dflash_block_verify_masked(&base,stream,(const int32_t*)t.data,t.stride[0]);
}
