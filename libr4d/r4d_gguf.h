/* r4d_gguf.h -- GGUF block types as libr4d stores and reads them (r4d_gemm_gguf.hip,
 * r4d_gguf_layout.cpp).
 *
 * A container holds a GGUF weight as the exact affine planes core/format/ggml_planes.h and
 * libquant's `ggml` quantiser write. The GGUF rows store it back in llama.cpp's own block layout,
 * rebuilt from the planes at load (a lossless relayout), because that layout is already what a
 * decode GEMV wants: each 256-value super-block keeps its scales beside its codes, so one wave
 * streams a row in 16-byte loads at the DRAM roofline (experiments/qwen35-quant/kernels).
 */
#pragma once
#include <cstdint>
#include <cstring>

enum R4dGguf { R4D_GGUF_Q4_K = 0, R4D_GGUF_Q5_K, R4D_GGUF_Q6_K, R4D_GGUF_Q8_0, R4D_GGUF_IQ4_XS,
               R4D_GGUF_N };

/* `dtype` parameter spelling -> type, -1 for any other. */
static inline int r4d_gguf_type(const char* s) {
    if (!s) return -1;
    static const char* const names[R4D_GGUF_N] = { "q4_K", "q5_K", "q6_K", "q8_0", "iq4_xs" };
    for (int i = 0; i < R4D_GGUF_N; ++i)
        if (!std::strcmp(s, names[i])) return i;
    return -1;
}

/* Values a block and bytes a block, llama.cpp's block_<type>. */
static inline constexpr int r4d_gguf_qb(int t) { return t == R4D_GGUF_Q8_0 ? 32 : 256; }
static inline constexpr int r4d_gguf_bb(int t) {
    return t == R4D_GGUF_Q4_K ? 144 : t == R4D_GGUF_Q5_K ? 176 : t == R4D_GGUF_Q6_K ? 210
         : t == R4D_GGUF_Q8_0 ? 34 : 136;
}
static inline int64_t r4d_gguf_row_bytes(int t, int64_t K) {
    return K / r4d_gguf_qb(t) * r4d_gguf_bb(t);
}
