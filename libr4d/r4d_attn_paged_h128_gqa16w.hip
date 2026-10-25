// Muse Glimmer: 128-wide heads, sixteen queries per KV head; full or sliding attention.
// The existing window-aware templates, instantiated at ratio 16. Decode handles
// q_len <= 4 (64 query/head rows); query-tiled prefill serves every larger step.
#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
// The decode kernel uses helpers from the prefill unit, so prefill is included first. Both kernels
// are instantiated here with WIN = 1.
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define CHK4() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

#define B_HEAD_DIM   128
#define B_GQA         16
#define B_BLOCK_SIZE  16
#define B_TILE 16                   // decode: r4d_decode_launch_win (r4d_attn_decode_h256_gqa6.hip)
// Reuse the existing head_dim 128 window-aware option set.
#define B_OPT  20207163

extern "C" long r4d_attn_decode_h128_gqa16w_scratch_bytes(const R4DArgs* a) {
    return r4d_decode_scratch(a, r4d_decode_splits_win(a, B_TILE), B_OPT);
}

extern "C" int r4d_attn_decode_h128_gqa16w_fp8kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT, 0>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT, 1>(a, s);
}

// ---- prefill ---------------------------------------------------------------------------------
// Reuse the head_dim 128 prefill options with window masking enabled. At
// ratio 16, each 24-wave workgroup covers 24 query positions. Window zero
// takes the full-attention path in the same template.
#define P_NWARPS 24
#define P_TILE   48
#define P_OPT    3430923

template <int KVP>
static int prefill_launch_h128_gqa16w(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != B_HEAD_DIM || a->block_size != B_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != B_GQA) return -2;
    constexpr int BQ = (P_NWARPS * 16) / B_GQA;
    dim3 grid((a->q_len + BQ - 1) / BQ, a->kv_heads, a->num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<P_NWARPS, P_TILE, B_HEAD_DIM, B_GQA,
                                                B_BLOCK_SIZE, KVP, P_OPT, 1>),
                       grid, dim3(P_NWARPS * 32), 0, s, *a);
    CHK4();
    return 0;
}

extern "C" int r4d_attn_prefill_h128_gqa16w_fp8kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa16w<0>(a, s);
}
extern "C" int r4d_attn_prefill_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa16w<1>(a, s);
}

/* Prefill RadArgs wrappers. Absent descales mean 1.0 (fill_paged leaves them null). The decode
 * wrappers are in r4d_attn_paged_h256_gqa6.hip beside decode_common. */
extern "C" int r4d_rad_attn_prefill_h128_gqa16w_fp8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged(a, &r, B_HEAD_DIM);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa16w_fp8kv(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_prefill_h128_gqa16w_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged(a, &r, B_HEAD_DIM);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa16w_bf16kv(&r, (hipStream_t)s);
}

// Scratch is bounded over sequence counts using the same split law as launch.
extern "C" int64_t r4d_rad_attn_decode_h128_gqa16w_scratch(const RadArgs* a) {
    const int split=split_of(a);
    if(split<0) return R4D_NO(RAD_E_INVAL);
    R4DArgs r{};
    const int heads=(int)r4d_geti_or(a,"n_head",0);
    const int seqs=(int)r4d_geti_or(a,"max_seqs",0);
    if(heads>0 && seqs>0) {
        if(heads%16) return R4D_NO(RAD_E_SHAPE);
        r.head_dim=128; r.q_heads=heads; r.kv_heads=heads/16;
        r.q_len=(int)r4d_geti_or(a,"q_len",1);
        r.max_ctx=(int)r4d_geti_or(a,"max_ctx",0);
        r.window=(int)r4d_geti_or(a,"window",0);
        r.block_size=16; r.splits=split;
        if(r.max_ctx<=0) return R4D_NO(RAD_E_INVAL);
        int64_t worst=0;
        for(int n=1;n<=seqs;++n) {
            r.num_seqs=n;
            worst=std::max(worst,(int64_t)r4d_attn_decode_h128_gqa16w_scratch_bytes(&r));
        }
        return worst;
    }
    int rc=fill_paged(a,&r,128);
    if(rc!=RAD_OK) return rc;
    r.splits=split;
    return r4d_attn_decode_h128_gqa16w_scratch_bytes(&r);
}
static int glimmer_decode_common(const RadArgs* a,R4DArgs* r) {
    int rc=fill_paged(a,r,128);
    if(rc!=RAD_OK) return rc;
    r->splits=split_of(a);
    if(r->splits<0) return R4D_NO(RAD_E_INVAL);
    int64_t need=r4d_attn_decode_h128_gqa16w_scratch_bytes(r);
    if(!a->scratch || a->scratch_bytes<need) return R4D_NO(RAD_E_SCRATCH);
    return RAD_OK;
}
extern "C" int r4d_rad_attn_decode_h128_gqa16w_fp8(const RadArgs* a,RadStream s) {
    R4DArgs r; int rc=glimmer_decode_common(a,&r);
    return rc==RAD_OK ? r4d_attn_decode_h128_gqa16w_fp8kv(&r,(hipStream_t)s) : rc;
}
extern "C" int r4d_rad_attn_decode_h128_gqa16w_bf16(const RadArgs* a,RadStream s) {
    R4DArgs r; int rc=glimmer_decode_common(a,&r);
    return rc==RAD_OK ? r4d_attn_decode_h128_gqa16w_bf16kv(&r,(hipStream_t)s) : rc;
}
