// Editable AMD reconstructions of recovered MC 1.38 support kernels.
// Copyright (c) 2026 Perkel's Software Corner; upstream MIT notice in recovered-v1.38/.
// Shapes/offsets below are observed kernel contracts, not author class declarations.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void mc_embed_support(const uint16_t* embeddings, const int* anchors,
    const float* mask, float* out, int rows, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * width) return;
  const int row = i / width, col = i % width;
  out[i] = row % 8 ? mask[col] :
      __builtin_bit_cast(float, uint32_t(embeddings[(size_t)anchors[row / 8] * width + col]) << 16);
}

__global__ void mc_conv_finish_support(const float* x, const float* scale,
    const float* weight, float* out, int rows, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * width) return;
  const int row = i / width, col = i % width, groups = width / 16;
  float value = (weight[2 * width + col] + scale[row * 4 * groups + 2 * groups + col / 16]) * x[i];
  if (row % 8)
    value = fmaf(weight[3 * width + col] + scale[row * 4 * groups + 3 * groups + col / 16],
                 x[i - width], value);
  out[i] = value + out[i];
}

__global__ void mc_gather_rows_support(const float* src, int stride, const int* counts,
    float* out, int N, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * width) return;
  const int seq = i / width, col = i % width;
  const int row = seq * stride + (counts ? counts[seq] - 1 : 0);
  out[i] = src[(size_t)row * width + col];
}

__global__ void mc_catch_up_support(const float* src, const int* tokens,
    const int* table, int steps, float* out, int* out_tokens, int N, int width) {
  const int job = blockIdx.x, seq = job / steps, pos = job % steps;
  if (seq >= N) return;
  const int slot = table[seq], count = table[15 + seq];
  const int row = slot * 8 + min(pos, count - 1);
  for (int col = threadIdx.x; col < width; col += blockDim.x)
    out[(size_t)job * width + col] = src[(size_t)row * width + col];
  if (threadIdx.x == 0)
    out_tokens[job] = pos < count - 1 ? tokens[slot * 8 + pos] : table[30 + seq];
}

__global__ void mc_ring_support(const float* src, float* state, const int* position, int T, int width) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const int stride = width == 8192 ? 12288 : 16384;
  for (int t = max(0, T - 4); t < T; ++t)
    state[col * 4 + ((position[0] + t) & 3)] = src[(size_t)t * stride + col];
}

__global__ void mc_conv_state_support(const float* src, float* state, int T) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= 10240) return;
  float values[3];
  for (int j = 0; j < 3; ++j)
    values[j] = T + j < 3 ? state[(T + j) * 10240 + col] : src[(size_t)(T + j - 3) * 10240 + col];
  for (int j = 0; j < 3; ++j) state[j * 10240 + col] = values[j];
}

__global__ void mc_quant_support(const float* src, unsigned char* out,
    unsigned char* scales, int groups) {
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  if (group >= groups) return;
  const float* values = src + (size_t)group * 32;
  float largest = 0;
  for (int j = 0; j < 32; ++j) largest = fmaxf(largest, fabsf(values[j]));
  int exponent = 0;
  if (largest > 0) {
    const bool small = largest < 0x1p-126f;
    const float scaled = small ? largest * 0x1p24f : largest;
    const uint32_t bits = __builtin_bit_cast(uint32_t, scaled);
    const float mantissa = __builtin_bit_cast(float, (bits & 0x7fffff) | 0x3f000000);
    exponent = int(bits >> 23) + (small ? -159 : -135) + (mantissa > .875f);
    exponent = min(127, max(-127, exponent));
  }
  const float inverse = exp2f(float(-exponent));
  for (int j = 0; j < 32; j += 2) {
    const uint32_t code = __builtin_amdgcn_cvt_pk_fp8_f32(values[j] * inverse, values[j + 1] * inverse, 0, false);
    out[group * 32 + j] = code;
    out[group * 32 + j + 1] = code >> 8;
  }
  scales[group] = exponent + 127;
}

// Best-first admission precedes optional seeded child reordering. The latter
// retains the admitted topology and replaces sibling candidate IDs in order.
__device__ void tree_distribution(const float* scores, float factor, float mass, float* out) {
  float values[16], scratch[16];
  for (int j = 0; j < 16; ++j) values[j] = scores[j] * factor;
  for (int step = 8; step; step >>= 1) {
    for (int j = 0; j < 16; ++j) scratch[j] = fmaxf(values[j], values[j ^ step]);
    for (int j = 0; j < 16; ++j) values[j] = scratch[j];
  }
  const float maximum = values[0];
  for (int j = 0; j < 16; ++j) values[j] = __builtin_exp2f((scores[j] * factor - maximum) * 0x1.715476p0f);
  for (int j = 0; j < 16; ++j) out[j] = values[j];
  for (int step = 8; step; step >>= 1) {
    for (int j = 0; j < 16; ++j) scratch[j] = values[j] + values[j ^ step];
    for (int j = 0; j < 16; ++j) values[j] = scratch[j];
  }
  for (int j = 0; j < 16; ++j) out[j] = (mass * out[j]) / values[0];
}

__global__ void mc_tree_support(const float* lattice, const int* candidates, int budget,
    int* tokens, int* table, int* triplets) {
  if (threadIdx.x) return;
  float child[16][16] = {};
  int row[16] = {-1}, candidate[16] = {}, parent[16] = {-1};
  unsigned ancestors[16] = {1};
  const float factor = table[665] ? __builtin_bit_cast(float, unsigned(table[665])) : 1.f;
  tree_distribution(lattice, factor, 1.f, child[0]);
  int count = 1;
  while (count <= budget) {
    int best = -1; float mass = 0;
    for (int p = 0; p < count; ++p) for (int c = 0; c < 16; ++c)
      if (child[p][c] > mass) { mass = child[p][c]; best = p * 16 + c; }
    if (best < 0) break;
    const int p = best / 16, c = best % 16;
    child[p][c] = 0; row[count] = row[p] + 1; candidate[count] = c;
    parent[count] = p; ancestors[count] = ancestors[p] | (1u << count);
    if (row[count] < 6)
      tree_distribution(lattice + (row[count] + 1) * 256 + c * 16, factor, mass, child[count]);
    ++count;
  }
  if (table[661]) {
    const float sample_factor = __builtin_bit_cast(float, unsigned(table[662]));
    const uint64_t seed = uint64_t(unsigned(table[663])) |
                          (uint64_t(unsigned(table[664])) << 32);
    for (int p = 0; p < count; ++p) {
      if (row[p] > 5) continue;
      float ranks[16];
      for (int c = 0; c < 16; ++c) {
        uint64_t z = seed ^ (uint64_t(c + 1) * 0xbf58476d1ce4e5b9ull) ^
                           (uint64_t(p) * 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        const float u = (float(z >> 40) + .5f) * 0x1p-24f;
        const float neg_log = __builtin_log2f(u) * -0x1.62e43p-1f;
        const float gumbel = __builtin_log2f(neg_log) * -0x1.62e43p-1f;
        const float score = lattice[(row[p] + 1) * 256 + candidate[p] * 16 + c];
        ranks[c] = __builtin_fmaf(sample_factor, score, gumbel);
      }
      for (int j = p + 1; j < count; ++j) {
        if (parent[j] != p) continue;
        int best = 0;
        for (int c = 1; c < 16; ++c)
          if (ranks[c] > ranks[best]) best = c;
        candidate[j] = best;
        ranks[best] = -0x1.fffffep127f;
      }
    }
  }
  for (int j = 0; j < 16; ++j) {
    const int token = j == 0 ? tokens[0] : j < count ? candidates[row[j] * 16 + candidate[j]] : 0;
    if (j && j < count) tokens[j] = token;
    table[61 + j] = j < count ? row[j] + 1 : 0;
    table[181 + j] = j < count ? parent[j] : -1;
    table[301 + j] = j < count ? ancestors[j] : 1u << j;
    triplets[j] = token; triplets[16 + j] = j < count ? parent[j] : -1;
    triplets[32 + j] = j < count ? candidate[j] : 0;
  }
  table[60] = 1;
}

__global__ void mc_rope_support(const int* table, const int* positions, int rows, int stride,
    uint64_t use_offset, float base, float scale, float2* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 32) return;
  const int row = i / 32, lane = i % 32;
  const int seq = stride > 0 ? row / stride : table[682 + row];
  const int offset = stride > 0 ? seq * stride : table[666 + seq];
  const int position = positions ? positions[row * 3 + lane % 3] :
      table[seq] + row - offset + (use_offset ? table[45 + seq] : 0);
  double frequency = pow(double(base), -2. * lane / 64.);
  float magnitude = 1.f;
  if (scale > 1.f) {
    const double low = fmax(0., floor(log(1303.7972938088067) * 64. / (2. * log(double(base)))));
    double high = fmin(63., ceil(log(41721.51340188181) * 64. / (2. * log(double(base)))));
    if (low == high) high += .001;
    const double ramp = fmin(1., fmax(0., (lane - low) / (high - low)));
    const double original = 1. - ramp;
    const double interpolated = (frequency / double(scale)) * (1. - original);
    frequency = fma(frequency, original, interpolated);
    magnitude = fmaf(.1f, logf(scale), 1.f);
  }
  const double angle = frequency * position;
  out[i] = make_float2(magnitude * float(cos(angle)), magnitude * float(sin(angle)));
}

// Pointer-bit/scalar carriers only; validate source extents before calling. These are
// experiment entries, not installed serving operations or a recovered MegaCapybara ABI.
extern "C" int mc_support_launch(int kind, const uint64_t* p, int N, int width, void* stream) {
  if (N < 1 || width < 1) return -1;
  const auto s = (hipStream_t)stream;
  const dim3 block(256);
  if (kind == 0) {
    if (width % 8) return -1;
    hipLaunchKernelGGL(mc_embed_support, dim3((N * 8 * width + 255) / 256), block, 0, s,
        (const uint16_t*)p[0], (const int*)p[1], (const float*)p[2], (float*)p[3], N * 8, width);
  } else if (kind == 1) {
    if (width % 16) return -1;
    hipLaunchKernelGGL(mc_conv_finish_support, dim3((N * 8 * width + 255) / 256), block, 0, s,
        (const float*)p[0], (const float*)p[1], (const float*)p[2], (float*)p[3], N * 8, width);
  } else if (kind == 2) {
    hipLaunchKernelGGL(mc_gather_rows_support, dim3((N * width + 255) / 256), block, 0, s,
        (const float*)p[0], int(p[1]), (const int*)p[2], (float*)p[3], N, width);
  } else if (kind == 3) {
    if (N > 15 || p[3] < 1 || p[3] > 8) return -1;
    hipLaunchKernelGGL(mc_catch_up_support, dim3(N * p[3]), block, 0, s,
        (const float*)p[0], (const int*)p[1], (const int*)p[2], int(p[3]), (float*)p[4], (int*)p[5], N, width);
  } else if (kind == 4) {
    if (width != 8192 && width != 10240) return -1;
    hipLaunchKernelGGL(mc_ring_support, dim3((width + 255) / 256), block, 0, s,
        (const float*)p[0], (float*)p[1], (const int*)p[2], int(p[3]), width);
  } else if (kind == 5) {
    hipLaunchKernelGGL(mc_conv_state_support, dim3(40), block, 0, s,
        (const float*)p[0], (float*)p[1], int(p[2]));
  } else if (kind == 6) {
    if (width % 32) return -1;
    const int groups = N * (width / 32);
    hipLaunchKernelGGL(mc_quant_support, dim3((groups + 255) / 256), block, 0, s,
        (const float*)p[0], (unsigned char*)p[1], (unsigned char*)p[2], groups);
  } else if (kind == 7) {
    if (p[2] > 15) return -1;
    // Flag zero selects the tested deterministic route. Seeded reorder is
    // a separate candidate until its original-kernel comparison passes.
    hipLaunchKernelGGL(mc_tree_support, dim3(1), dim3(32), 0, s,
        (const float*)p[0], (const int*)p[1], int(p[2]), (int*)p[3], (int*)p[4], (int*)p[5]);
  } else if (kind == 8) {
    const float base = __builtin_bit_cast(float, uint32_t(p[5]));
    const float scale = __builtin_bit_cast(float, uint32_t(p[6]));
    hipLaunchKernelGGL(mc_rope_support, dim3((N * 32 + 255) / 256), block, 0, s,
        (const int*)p[0], (const int*)p[1], N, int(p[3]), p[4], base, scale, (float2*)p[7]);
  } else return -1;
  return (int)hipGetLastError();
}
