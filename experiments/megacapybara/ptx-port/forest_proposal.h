// Shared seeded without-replacement proposal ranking used by the recovered
// support adapter and completed-sequence law probe. This is an AMD adaptation,
// not a claim of original host RNG identity.
#pragma once
#include <cstdint>
__device__ __forceinline__ float mc_forest_rank(float score, float factor,
                                               uint64_t seed, int parent, int candidate) {
  uint64_t z = seed ^ (uint64_t(candidate + 1) * 0xbf58476d1ce4e5b9ull) ^
                     (uint64_t(parent) * 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  const float u = (float(z >> 40) + .5f) * 0x1p-24f;
  const float neg_log = __builtin_log2f(u) * -0x1.62e43p-1f;
  const float gumbel = __builtin_log2f(neg_log) * -0x1.62e43p-1f;
  return __builtin_fmaf(factor, score, gumbel);
}
