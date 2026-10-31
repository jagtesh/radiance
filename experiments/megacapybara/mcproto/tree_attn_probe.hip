// Standalone h256/gqa6 parent-mask component, sharing the actual decode arithmetic.
#include "r4d_attn_prefill_h256_gqa6.hip"
#ifndef MC_ATTN_SOURCE
#define MC_ATTN_SOURCE "../../../libr4d/r4d_attn_decode_h256_gqa6.hip"
#endif
#include MC_ATTN_SOURCE

constexpr int MC_ATTN_OPT = O_F16 | O_MSKIP | O_FOLDQ | O_KLDS0 | O_CONTIG | O_DOT2;

#ifndef MC_TREE_STOCK
template<int KVP, int PF16, int NW = 4>
__global__ void mc_tree_attn_kernel(const R4DArgs a, int splits, const R4DTreeView tree) {
  r4d_attn_decode_body<NW, 16, 256, 6, 16, KVP, MC_ATTN_OPT | (PF16 ? O_PF16 : 0), 1, 1>(a, splits, tree);
}
#endif

template<int KVP, int PF16, int NW = 4>
static int mc_attn_launch(const R4DArgs& a, const uint64_t* p, int tree,
                          hipStream_t stream) {
  const dim3 grid(a.splits, a.kv_heads, a.num_seqs), block(NW * 32);
  if (!tree) {
    hipLaunchKernelGGL((r4d_attn_decode_kernel<NW, 16, 256, 6, 16, KVP,
        MC_ATTN_OPT | (PF16 ? O_PF16 : 0), 1>), grid, block, 0, stream, a, a.splits);
  }
#ifndef MC_TREE_STOCK
  else {
    R4DTreeView view{(const uint64_t*)p[9], (const int*)p[10]};
    if (tree == 2) view = {nullptr, nullptr, (const int*)p[9]};
    hipLaunchKernelGGL((mc_tree_attn_kernel<KVP, PF16, NW>), grid, block, 0, stream, a, a.splits, view);
  }
#endif
  if (auto rc = hipGetLastError(); rc != hipSuccess) return (int)rc;
  hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<256, 4, PF16, 1>),
      dim3(a.total_q * a.q_heads), dim3(256), a.splits * sizeof(float), stream, a, a.splits, 16);
  return (int)hipGetLastError();
}

extern "C" int mc_tree_attn_launch(const uint64_t* p, int N, int rows,
    int qmax, int heads, int max_blocks, int splits, int window, int fp8,
    int pf16, int tree, void* stream) {
  if (N < 1 || rows < 1 || qmax < 1 || qmax > 16 || heads < 1 || max_blocks < 1 || splits < 1 ||
      (fp8 != 0 && fp8 != 1) || (pf16 != 0 && pf16 != 1) || tree < 0 || tree > 2) return -1;
#ifdef MC_TREE_STOCK
  if (tree) return -2;
#endif
  R4DArgs a{};
  a.q = (const void*)p[0]; a.kv = (const void*)p[1];
  a.block_table = (const int*)p[2]; a.seqused_k = (const int*)p[3];
  a.k_descale = (const float*)p[4]; a.v_descale = (const float*)p[5];
  a.cu_q = (const int*)p[6]; a.out = (void*)p[7]; a.scratch = (void*)p[8];
  a.num_seqs = N; a.total_q = rows; a.q_len = qmax;
  a.q_heads = heads * 6; a.kv_heads = heads;
  a.head_dim = 256; a.block_size = 16; a.max_blocks = max_blocks;
  a.kv_head_stride = 16 * 512; a.kv_block_stride = (long)heads * a.kv_head_stride;
  a.scale = 1.0f / 16; a.causal = 1; a.splits = splits; a.window = window;
  // Six waves cover sixteen query rows times six grouped query heads.
  // The serving decode dispatcher still caps at 64 rows; this is a probe only.
  if (qmax > 10) {
    if (fp8) {
      if (pf16) return mc_attn_launch<0, 1, 6>(a, p, tree, (hipStream_t)stream);
      return mc_attn_launch<0, 0, 6>(a, p, tree, (hipStream_t)stream);
    }
    if (pf16) return mc_attn_launch<1, 1, 6>(a, p, tree, (hipStream_t)stream);
    return mc_attn_launch<1, 0, 6>(a, p, tree, (hipStream_t)stream);
  }
  if (fp8) {
    if (pf16) return mc_attn_launch<0, 1>(a, p, tree, (hipStream_t)stream);
    return mc_attn_launch<0, 0>(a, p, tree, (hipStream_t)stream);
  }
  if (pf16) return mc_attn_launch<1, 1>(a, p, tree, (hipStream_t)stream);
  return mc_attn_launch<1, 0>(a, p, tree, (hipStream_t)stream);
}

#ifndef MC_TREE_STOCK
// Separate destination pages avoid overwriting a sibling before its source is read.
// This correctness prototype copies the committed prefix too; serving can retain those pages.
__global__ void mc_tree_kv_commit_kernel(const unsigned char* src, const int* src_bt,
    const int* ctx, const int* cu, const int* parent, const int* selected,
    unsigned char* dst, const int* dst_bt, int* out_ctx, int H, int max_blocks,
    int row_bytes) {
  const int seq = blockIdx.x, head = blockIdx.y;
  __shared__ int path[16], count, valid;
  const int prefix = ctx[seq] - (cu[seq + 1] - cu[seq]);
  if (threadIdx.x == 0) {
    int node = selected[seq]; count = 0; valid = prefix >= 0;
    if (node < -1 || node >= cu[seq + 1] - cu[seq]) valid = 0;
    while (valid && node >= 0) {
      if (count >= 16) { valid = 0; break; }
      path[count++] = node;
      const int next = parent[cu[seq] + node];
      if (next < -1 || next >= node) { valid = 0; break; }
      node = next;
    }
    if (valid && head == 0) out_ctx[seq] = prefix + count;
  }
  __syncthreads();
  if (!valid) return;
  for (int target = 0; target < prefix + count; ++target) {
    const int source = target < prefix ? target : prefix + path[count - 1 - (target - prefix)];
    const int sb = src_bt[seq * max_blocks + source / 16];
    const int db = dst_bt[seq * max_blocks + target / 16];
    const unsigned char* sp = src + (((size_t)sb * H + head) * 16 + source % 16) * row_bytes;
    unsigned char* dp = dst + (((size_t)db * H + head) * 16 + target % 16) * row_bytes;
    for (int b = threadIdx.x; b < row_bytes; b += blockDim.x) dp[b] = sp[b];
  }
}

extern "C" int mc_tree_kv_commit(const uint64_t* p, int N, int heads,
    int max_blocks, int fp8, void* stream) {
  if (N < 1 || heads < 1 || max_blocks < 1 || (fp8 != 0 && fp8 != 1)) return -1;
  hipLaunchKernelGGL(mc_tree_kv_commit_kernel, dim3(N, heads), dim3(256), 0,
      (hipStream_t)stream, (const unsigned char*)p[0], (const int*)p[1],
      (const int*)p[2], (const int*)p[3], (const int*)p[4], (const int*)p[5],
      (unsigned char*)p[6], (const int*)p[7], (int*)p[8], heads, max_blocks,
      fp8 ? 512 : 1024);
  return (int)hipGetLastError();
}
#endif

#ifndef MC_TREE_STOCK
// Compact commit stages only selected tail rows, so source and destination may
// alias. Stream ordering completes every gather before any scatter. The caller
// already owns the prefix in dst and keeps scratch/plan live through scatter.
__global__ void mc_tree_kv_gather_selected(const unsigned char* src,const int* src_bt,
    const int* ctx,const int* cu,const int* parent,const int* selected,
    const int* dst_bt,unsigned char* scratch,int* plan,int H,int max_blocks,
    int nblocks,int row_bytes) {
  const int seq=blockIdx.x,head=blockIdx.y;
  __shared__ int path[16],count,prefix,valid;
  if(!threadIdx.x) {
    const int length=cu[seq+1]-cu[seq];
    prefix=ctx[seq]-length;count=0;
    valid=cu[seq]>=0&&length>=0&&length<=16&&prefix>=0&&ctx[seq]<=max_blocks*16;
    int node=selected[seq];
    if(node < -1 || node>=length)valid=0;
    while(valid&&node>=0) {
      if(count>=16){valid=0;break;}
      path[count++]=node;
      const int next=parent[cu[seq]+node];
      if(next < -1 || next>=node){valid=0;break;}
      node=next;
    }
    for(int i=0;valid&&i<count;++i) {
      const int source=prefix+path[count-1-i],target=prefix+i;
      const int sb=src_bt[seq*max_blocks+source/16],db=dst_bt[seq*max_blocks+target/16];
      if(sb<0||sb>=nblocks||db<0||db>=nblocks)valid=0;
    }
    if(!head)plan[seq]=valid ? count : -1;
  }
  __syncthreads();if(!valid)return;
  for(int i=0;i<count;++i) {
    const int source=prefix+path[count-1-i];
    const int sb=src_bt[seq*max_blocks+source/16];
    const unsigned char* sp=src+(((size_t)sb*H+head)*16+source%16)*row_bytes;
    unsigned char* dp=scratch+(((size_t)seq*H+head)*16+i)*row_bytes;
    for(int b=threadIdx.x;b<row_bytes;b+=blockDim.x)dp[b]=sp[b];
  }
}
__global__ void mc_tree_kv_scatter_selected(const unsigned char* scratch,const int* plan,
    const int* ctx,const int* cu,unsigned char* dst,const int* dst_bt,int* out_ctx,
    int H,int max_blocks,int row_bytes) {
  const int seq=blockIdx.x,head=blockIdx.y,count=plan[seq];
  if(count<0)return;
  const int prefix=ctx[seq]-(cu[seq+1]-cu[seq]);
  for(int i=0;i<count;++i) {
    const int target=prefix+i,db=dst_bt[seq*max_blocks+target/16];
    const unsigned char* sp=scratch+(((size_t)seq*H+head)*16+i)*row_bytes;
    unsigned char* dp=dst+(((size_t)db*H+head)*16+target%16)*row_bytes;
    for(int b=threadIdx.x;b<row_bytes;b+=blockDim.x)dp[b]=sp[b];
  }
  if(!threadIdx.x&&!head)out_ctx[seq]=prefix+count;
}
extern "C" int mc_tree_kv_commit_compact(const uint64_t* p,int N,int heads,
    int max_blocks,int nblocks,int fp8,void* stream) {
  if(!p||N<1||heads<1||max_blocks<1||max_blocks>INT32_MAX/16||nblocks<1||
     (fp8!=0&&fp8!=1))return -1;
  for(int i=0;i<11;++i)if(!p[i])return -1;
  const int bytes=fp8?512:1024;
  hipLaunchKernelGGL(mc_tree_kv_gather_selected,dim3(N,heads),dim3(256),0,(hipStream_t)stream,
      (const unsigned char*)p[0],(const int*)p[1],(const int*)p[2],(const int*)p[3],
      (const int*)p[4],(const int*)p[5],(const int*)p[7],(unsigned char*)p[9],
      (int*)p[10],heads,max_blocks,nblocks,bytes);
  if(auto rc=hipGetLastError();rc!=hipSuccess)return (int)rc;
  hipLaunchKernelGGL(mc_tree_kv_scatter_selected,dim3(N,heads),dim3(256),0,(hipStream_t)stream,
      (const unsigned char*)p[9],(const int*)p[10],(const int*)p[2],(const int*)p[3],
      (unsigned char*)p[6],(const int*)p[7],(int*)p[8],heads,max_blocks,bytes);
  return (int)hipGetLastError();
}
#endif
