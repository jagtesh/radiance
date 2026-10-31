/* Selected-path compaction for the native anchor/factor and rolling-conv layout.
 * Parent-before-child numbering guarantees source >= destination. Each factor
 * element and each conv channel has one writer, so forward compaction is safe
 * in place, even when the selected leaf was the last physical verification row.
 * Call after verification and before any layer reuses factors or conv history. */
#pragma once

#include "r4d_forest_path.h"

__global__ void r4d_forest_state_pack(float* state, unsigned short* conv,
    const int* sidx, int sidx_stride, const int* cidx, const int* cu,
    const int* parent, const int* selected, int H, int D, long st_slot, long st_head,
    long cs_seq, long cs_dim, long cs_tok, int budget) {
  const int n = blockIdx.x;
  int path[16];
  if (budget != 8 && budget != 16) return;
  const int count = r4d_forest_path(parent + cu[n], cu[n+1]-cu[n], selected[n], path, budget);
  if (count < 0 || cidx[n] < 0 || sidx_stride < 6) return;
  // A primary prefix is already compact. Avoid touching its factors/history;
  // only a selected sibling whose physical row differs needs a copy.
  bool moves = false;
  for (int j = 0; j < count; ++j) moves |= path[j] != j;
  if (!moves) return;
  // This integration uses Radiance's non-paged native state pool. Reject the
  // vLLM six-distinct-pages variant rather than silently leaving copies stale.
  const int anchor = sidx[n*sidx_stride], factor = sidx[n*sidx_stride+3];
  if (anchor < 0 || factor < 0 || anchor == factor ||
      sidx[n*sidx_stride+1] != anchor || sidx[n*sidx_stride+2] != anchor ||
      sidx[n*sidx_stride+4] != factor || sidx[n*sidx_stride+5] != factor) return;
  constexpr int FSTR = 648;
  for (int i = threadIdx.x; i < H * FSTR; i += blockDim.x) {
    float* f = state + (long)factor * st_slot + (long)(i/FSTR) * st_head + i%FSTR;
    for (int j = 0; j < count; ++j) if (path[j] != j) f[j*FSTR] = f[path[j]*FSTR];
  }
  for (int ch = threadIdx.x; ch < D; ch += blockDim.x) {
    unsigned short* c = conv + (long)cidx[n]*cs_seq + (long)ch*cs_dim;
    // First two columns are the old history tail. The accepted root replaces
    // the oldest history token, exactly as a linear native verification does.
    for (int j = 0; j < count; ++j) if (path[j] != j) c[(2+j)*cs_tok] = c[(2+path[j])*cs_tok];
  }
}
