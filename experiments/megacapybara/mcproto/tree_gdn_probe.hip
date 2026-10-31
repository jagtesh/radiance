// Parent-aware fused GDN component probe. No serving catalogue entry is installed.
#define R4D_GDN_KERNEL_ONLY 1
#ifndef MC_GDN_SOURCE
#define MC_GDN_SOURCE "../../../libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip"
#endif
#include MC_GDN_SOURCE

// Same first eighteen operands as Radiance's gdn_conv_recurrent_update. Extra
// operands are local parents, anchor slots and pre-zeroed convolution counters.
extern "C" int mc_tree_gdn_launch(const uint64_t* p, int N, int H, int Hg,
                                  int mode, void* stream) {
  if (N < 1 || H < 1 || Hg < 1 || H % Hg || (mode != 0 && mode != 1)) return -1;
#ifdef MC_TREE_STOCK
  if (mode) return -2;
#endif
  const int D = (2 * Hg + H) * 128;
  constexpr int SHEAD = 16400, CSTATE = 10;
  RuConv cv{};
  cv.x = (const unsigned short*)p[0]; cv.xpitch = D;
  cv.w = (const unsigned short*)p[1]; cv.b = (const unsigned short*)p[2];
  cv.cs = (unsigned short*)p[3]; cv.cs_seq = (long)D * CSTATE;
  cv.cs_dim = CSTATE; cv.cs_tok = 1;
  cv.cidx = (const int*)p[4]; cv.ci_stride = 1;
  cv.ctr = (unsigned int*)p[20];
#ifndef MC_TREE_STOCK
  cv.parent = (const int*)p[18]; cv.root_state = (const int*)p[19];
#endif
  const dim3 grid(N, H), block(256);
#define MC_GDN_ARGS grid, block, 0, (hipStream_t)stream, nullptr, nullptr, nullptr, \
    (const void*)p[5], (const void*)p[6], (long)H, (const float*)p[7], \
    (const float*)p[8], (float*)p[9], (long)H * SHEAD, (long)SHEAD, \
    (unsigned short*)p[15], (unsigned char*)p[16], (float*)p[17], \
    (long)H * 128, (long)H, (const int*)p[12], (const int*)p[10], (long)8, \
    (const int*)p[11], (const unsigned short*)p[13], (long)H * 128, \
    (const float*)p[14], 1e-6f, 0, H, Hg, 1.0f / sqrtf(128.0f), 20.0f, cv
  if (!mode) {
    hipLaunchKernelGGL((r4d_gdn_recurrent_update_kernel<1, 1, 1, 0, 0, 0, 0, 1>), MC_GDN_ARGS);
  }
#ifndef MC_TREE_STOCK
  else {
    hipLaunchKernelGGL((r4d_gdn_recurrent_update_kernel<1, 1, 1, 0, 0, 0, 0, 1, 1>), MC_GDN_ARGS);
  }
#endif
#undef MC_GDN_ARGS
  return (int)hipGetLastError();
}

#ifndef MC_TREE_STOCK
// Commit only one node's full recurrent state and last three raw convolution
// inputs. Separate destinations keep all source nodes/anchors immutable. A -1
// selection rolls back the entire round. KV and hidden-tap commit are separate.
__global__ void mc_tree_gdn_commit_kernel(const float* state, const int* indices,
    const int* roots, const unsigned short* x, const unsigned short* history,
    const int* cu, const int* parent, const int* selected,
    float* state_out, unsigned short* conv_out, int H, int D) {
  const int n = blockIdx.x, pick = selected[n];
  const int T = cu[n + 1] - cu[n];
  if (pick < -1 || pick >= T) return;
  const int slot = pick < 0 ? roots[n] : indices[n * 8 + pick];
  constexpr int SHEAD = 16400;
  for (int i = threadIdx.x; i < H * SHEAD; i += blockDim.x)
    state_out[(size_t)n * H * SHEAD + i] = state[(size_t)slot * H * SHEAD + i];
  for (int ch = threadIdx.x; ch < D; ch += blockDim.x) {
    int node = pick, hi = 2;
    for (int j = 2; j >= 0; --j) {
      unsigned short value;
      if (node >= 0) {
        value = x[(size_t)(cu[n] + node) * D + ch];
        node = parent[cu[n] + node];
      } else {
        value = history[((size_t)n * D + ch) * 10 + hi--];
      }
      conv_out[((size_t)n * D + ch) * 3 + j] = value;
    }
  }
}

extern "C" int mc_tree_gdn_commit(const uint64_t* p, int N, int H, int Hg,
                                  void* stream) {
  if (N < 1 || H < 1 || Hg < 1 || H % Hg) return -1;
  // Inputs: state, node slots, root slots, raw projections, committed history,
  // cu_seqlens, parents, selected. Outputs: state and convolution history.
  hipLaunchKernelGGL(mc_tree_gdn_commit_kernel, dim3(N), dim3(256), 0,
      (hipStream_t)stream, (const float*)p[0], (const int*)p[1], (const int*)p[2],
      (const unsigned short*)p[3], (const unsigned short*)p[4], (const int*)p[5],
      (const int*)p[6], (const int*)p[7], (float*)p[8], (unsigned short*)p[9],
      H, (2 * Hg + H) * 128);
  return (int)hipGetLastError();
}
#endif
