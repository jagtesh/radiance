// r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip -- the gated-delta-net recurrent state
// update, run by decode (prefill runs the chunked scan). One kernel for the whole step:
//
//     g = -exp(A_log) . softplus(a + dt_bias)      beta = sigmoid(b)      q, k l2-normalised
//     S  *= e^g
//     u   = beta . (v - S k)                       S += u k^T              o = S q
//
// per token, against a paged state cache: the initial state is read from the slot the last
// accepted token wrote, and every candidate token writes its own slot, since which survives
// verification is unknown until after this layer. Replaces FLA's
// fused_sigmoid_gating_delta_rule_update; the non-speculative case is width 1.
//
// State traffic is the whole cost: one fp32 [V,K] state is 64 KB, written per candidate token per
// head (113 MB per layer per rank at width 9, at the memory bandwidth limit). So the design keeps
// the state in registers: one thread owns one v row and half its k range, so
//
//   * S k and S q are in-lane dot products closed by a single lane<->lane^1 exchange, not a
//     tree reduction;
//   * the outer-product update is 64 independent FMAs with no cross-lane traffic at all;
//   * a thread's 64 state elements are contiguous in k, so the load and every store is four
//     16-byte accesses over one 256-byte run.
//
// The state cache is fp32 by default (the model's HF config sets mamba_ssm_dtype=float32, which
// vLLM honours); the conv state is bf16. An fp16 state cache is also supported (SDT).
//
// Slot and head strides are arguments, not H*V*K: vLLM's hybrid cache pads a mamba page to the
// attention page size (e.g. 421888 elements per slot vs 393216 from the shape), so a shape-derived
// stride would read every slot but the first at the wrong offset there.
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_gdn_args.h"
#include "r4d_gdn_wmma.h"
#include "r4d_common.h"
#include "r4d_gdn_conv_tap.h"
#include "r4d_chain.h"
#include "r4d_q8.h"         // the 8-bit codes the folded quantiser writes: E4M3 or int8
#include "r4d_fwht.h"       // NORM 3: had_quant_act_i8g's rotation before the int8 codes
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

#define RU_K   128              // head_k
#define RU_V   128              // head_v
#define RU_HK   64              // k elements per thread (RU_K / 2)
#define RU_THR (RU_V * 2)       // two threads per v row

// The state written per step (~12 MB a layer, ~660 MB a step) is read again only once, a step
// later, and cannot stay in the 64 MB last-level cache; its write-back slows the next GEMM (a
// (5120, 3072) GEMM goes from 14.9 us to 20.4 us behind a 12 MB write flood, 18.4 us when the
// flood is non-temporal). A non-temporal hint on the state load and store changes no result, and
// whether it pays depends on the flood size, so it is chosen per launch (RU_NT_MB below).
typedef float ru_f4 __attribute__((ext_vector_type(4)));
typedef _Float16 ru_h8 __attribute__((ext_vector_type(8)));

// SDT is the state cache's element type (0 = fp32, 1 = fp16); all arithmetic is fp32. At eight
// sequences x eight candidates a call is ~68 us, of which ~45 us is 24 MB of state traffic at 88%
// of achievable bandwidth; halving the state width saves about a third.
//
// Cost model (eight sequences, 16k context, anchor state): ~3.2 us per token walked plus ~57 us
// fixed per layer. State traffic largely overlaps the token loop (fp16 state saves only about a
// fifth of what its byte count predicts), and the loop is on the critical path.
//
// Shipped instantiation: 207 VGPRs, 7 waves/SIMD, no spill, 384 B LDS. At seven waves the serial
// `dot +=` and `on +=` chains are hidden; splitting them would only change the summation order.
//
// fp16 rather than bf16: state elements are O(0.1) (sums of beta (v - Sk) k^T with l2-normalised
// k), so range is no issue and fp16's mantissa gives ~5e-4 relative round-trip error. vLLM's
// --mamba-ssm-cache-dtype already accepts float16.
template <int SDT> struct ru_state { using T = float; };
template <> struct ru_state<1>     { using T = _Float16; };

// Eight elements per call: two 16-byte accesses in fp32, one in fp16.
template <int NT, int SDT>
__device__ __forceinline__ void ru_load8(float* d, const typename ru_state<SDT>::T* p) {
  if constexpr (SDT) {
    const ru_h8 t = NT ? __builtin_nontemporal_load((const ru_h8*)p) : *(const ru_h8*)p;
#pragma unroll
    for (int e = 0; e < 8; ++e) d[e] = (float)t[e];
  } else {
    const ru_f4* q = (const ru_f4*)p;
    *(ru_f4*)d       = NT ? __builtin_nontemporal_load(q)     : *q;
    *(ru_f4*)(d + 4) = NT ? __builtin_nontemporal_load(q + 1) : *(q + 1);
  }
}

template <int NT, int SDT>
__device__ __forceinline__ void ru_store8(typename ru_state<SDT>::T* p, const float* d) {
  if constexpr (SDT) {
    ru_h8 t;
#pragma unroll
    for (int e = 0; e < 8; ++e) t[e] = (_Float16)d[e];
    if (NT) __builtin_nontemporal_store(t, (ru_h8*)p);
    else    *(ru_h8*)p = t;
  } else {
    ru_f4* q = (ru_f4*)p;
    if (NT) {
      __builtin_nontemporal_store(*(const ru_f4*)d,       q);
      __builtin_nontemporal_store(*(const ru_f4*)(d + 4), q + 1);
    } else {
      *q       = *(const ru_f4*)d;
      *(q + 1) = *(const ru_f4*)(d + 4);
    }
  }
}
// VS: workgroups sharing a head's 128 v rows. At one sequence the (sequences, heads) grid is 24
// workgroups on 64 CUs, and the working set fits the last-level cache. v rows are independent
// (dot products contract over k; the update is per (v, k)); only the fused RMS norm spans the
// row, so VS > 1 is compiled without it.
#define WGTARGET 64             // workgroups the v-row split aims for

__device__ __forceinline__ float ru_softplus(float x, float thr) {
  if (x > thr) return x;
  return (x > 0.0f) ? (x + __logf(1.0f + __expf(-x))) : __logf(1.0f + __expf(x));
}

// a and b are a chunk() of the ba projection (see r4d_gdn_conv_w4_h128_bf16.hip).
template <int ABF16>
__device__ __forceinline__ float ru_ab(const void* p, size_t i) {
  return ABF16 ? bf2f(((const unsigned short*)p)[i]) : ((const float*)p)[i];
}

// The layer's gated RMS norm, folded into the epilogue: with NORM a workgroup owns one (sequence,
// head) and so the whole 128-channel output row, and the norm is one workgroup reduction per
// token. Prefill owns half a row and uses r4d_gdn_gated_rmsnorm_h128_bf16 instead.
__device__ __forceinline__ float ru_act(float z, int kind) {
  const float s = 1.0f / (1.0f + __expf(-z));
  return kind ? s : z * s;
}

// One token's replay factors (anchor state), inside the head's block of a factor slot:
//
//     [0             .. FCOPIES*K)     normalised k (1 copy with RU_ANC_MARK where VS==1, else 4)
//     [FCOPIES*K     .. FCOPIES*K+V)   the v row, one float per v row
//     [FCOPIES*K+V   .. +8)            decay and beta (1 pair with RU_ANC_MARK, else 1 per 32-row group)
//
// Without RU_ANC_MARK, four k copies avoid a cross-workgroup barrier when a head's v rows split
// over up to four workgroups. With RU_ANC_MARK (the default), anchor kernels always run with
// VS == 1 (one workgroup per head), so one copy suffices, cutting factor traffic 2.45x and letting
// up to 32 tokens fit cleanly inside a single head's state slot (32 * 264 = 8448 < 16384).
#ifndef RU_ANC_MARK
#define RU_ANC_MARK 1
#endif
#if RU_ANC_MARK
#define RU_FCOPIES 1
#else
#define RU_FCOPIES 4
#endif
#define RU_FK_OFF(g)  ((RU_FCOPIES == 1 ? 0 : (g)) * RU_K)
#define RU_FV_OFF     (RU_FCOPIES * RU_K)
#define RU_FGB_OFF(g) (RU_FCOPIES * RU_K + RU_V + (RU_FCOPIES == 1 ? 0 : 2 * (g)))
#define RU_FSTR       (RU_FCOPIES * RU_K + RU_V + 8)

// RU_TMAX bounds the candidate block STG and tree kernels can stage. The launcher checks the
// caller's width against it.
#define RU_TMAX 32

// RU_ANC_DUP=0 drops the two neighbouring-page copies of the replay factors (and, without the
// marker, of the anchor). Incorrect without RU_ANC_MARK (a moved page index reads an unwritten
// slot). With the marker it writes the factor block once; `-DRU_ANC_MARK=1 -DRU_ANC_DUP=0` is the
// leanest build, since the factor block (RU_TMAX * RU_FSTR) outweighs the state (RU_V * RU_K).
#ifndef RU_ANC_DUP
#define RU_ANC_DUP 1
#endif

// Shift marker: instead of writing the anchor three times (one per possible page shift), each of
// the three factor-block copies records the column it was written to. The reader finds `m` at its
// fixed factor column, so the page index moved by `m - 1`, and reads the anchor at the matching
// column; the anchor is written once (6.3 MB a layer instead of 18.9 at eight sequences, roughly a
// fifth of the layer's time).
//
// The marker lies past all factor data (RU_TMAX tokens of RU_FSTR) within one head's slice, so no
// workgroup reads a marker another is writing. Stored values are 1, 2, 3 (one-based; see the read),
// exact in fp16 and fp32.
//
// Invariant: the anchor is written at column 2 and read at 3 - m, never column 0. vLLM's
// precopy_mamba_align_fused_kernel copies state[bt[src_col + num_accepted - 1]] into this window's
// column 0 before the forward on a page crossing, so a read of column 0 (anchor at 1, read at
// 2 - m, shift +1) would see migrated data and degenerate intermittently.
#define RU_MARK_OFF (RU_TMAX * RU_FSTR)

// RU_ANC_FRD=1 (diagnostic): use the displaced factor read (column 5 - m) while still writing all
// three factor copies, isolating the marker's read-column logic from the write side.
#ifndef RU_ANC_FRD
#define RU_ANC_FRD 0
#endif

// Decode convolution folded in (CV). This kernel is gdn_conv_update's only decode reader, so the
// fold saves a launch and a dependent-dispatch gap. Each workgroup computes the convolution its
// token loop reads (its key head's 128 q and 128 k channels and its value head's 128 v channels)
// from the projection rows into LDS; q, k and v never reach memory. The arithmetic is
// gdn_conv_update's (same taps, order, cp_silu and bf16 rounding), so results are byte-identical.
//
// The conv state is rewritten in place, and a key head's channels are read by all H / Hg value-head
// workgroups of its group, so none may rewrite them until all have read the history. Each
// workgroup arrives on a counter after reading; the last arriver rewrites the key head's q and k
// channels and resets the counter (no waiting). A value head's v channels have one reader and are
// rewritten by it. Two launches sharing a counter block must not overlap; blocks are keyed on
// (stream, output), as split_ctr in r4d_gemm_fp8a8.hip.
//
// CV is also the weight's type: 1 bf16, 2 f32, read as gdn_conv_update reads it.
struct RuConv {
  const unsigned short* x; long xpitch;   // the projection's [q | k | v] columns, row pitch
  const void* w;                          // [conv_dim, R4D_GDN_CONV_W], bf16 or f32 (CV)
  const unsigned short* b;                // [conv_dim] or null
  unsigned short* cs;                     // the conv state cache
  long cs_seq, cs_dim, cs_tok;
  const int* cidx; long ci_stride;        // conv state slot per sequence; negative is padding
  unsigned int* ctr;                      // one arrival counter per (sequence, key head)
};
// Max tokens per sequence for the folded convolution (preloaded into registers, static indices).
#define RU_CVT 8

// A channel's conv state rewritten as gdn_conv_update does: shifted by one, the old history's
// tail then this step's tokens. The launcher requires the window split to be R4D_GDN_CONV_W - 2,
// so these are the same stores.
__device__ __forceinline__ void ru_conv_rewrite(unsigned short* sp, const unsigned short* hist,
                                                const unsigned short* xs, int T, long cs_tok) {
  constexpr int NH = R4D_GDN_CONV_W - 2;
#pragma unroll
  for (int i = 0; i < NH; ++i) sp[(size_t)i * cs_tok] = hist[i + 1];
#pragma unroll
  for (int t = 0; t < RU_CVT; ++t)
    if (t < T) sp[(size_t)(t + NH) * cs_tok] = xs[t];
}

template <int ABF16, int NORM, int VS, int NT, int ANC, int STG = 0, int SDT = 0,
          int CV = 0>
__device__ __forceinline__ void r4d_gdn_recurrent_update_kernel_body(const unsigned short* __restrict__ q,
                                     const unsigned short* __restrict__ k,
                                     const unsigned short* __restrict__ v,
                                     const void* __restrict__ av,
                                     const void* __restrict__ bv, long ab_stride,
                                     const float* __restrict__ A_log,
                                     const float* __restrict__ dt_bias,
                                     typename ru_state<SDT>::T* __restrict__ state,
                                     long st_slot, long st_head,
                                     unsigned short* __restrict__ o,
                                     unsigned char* __restrict__ oq,
                                     float* __restrict__ os, long oq_pitch,
                                     long os_ld,
                                     const int* __restrict__ cu,
                                     const int* __restrict__ sidx, long sidx_stride,
                                     const int* __restrict__ naccept,
                                     const unsigned short* __restrict__ zg,
                                     long zg_pitch,
                                     const float* __restrict__ nw, float neps, int nact,
                                     int H, int Hg, float scale, float sp_thr,
                                     const RuConv cv) {
  using ST = typename ru_state<SDT>::T;
  constexpr int NR = RU_V / VS;         // v rows this workgroup owns
  constexpr int THR = NR * 2;
  static_assert(!(NORM && VS > 1), "the fused row norm needs the whole 128-wide row");
  __shared__ float wsum[THR / 32];
  __shared__ float srot[NORM == 3 ? RU_V : 1];      // NORM 3: the row's bf16 output, for the rotation
  __shared__ float spart[STG ? RU_TMAX * 4 : 1];   // per (token, half): sum q^2, sum k^2
  __shared__ float sscl [STG ? RU_TMAX * 2 : 1];   // per token: the two closed scales
  const int n = blockIdx.x, hv = blockIdx.y;
  const int bos = cu[n], T = cu[n + 1] - bos;
  // With ANC, T == 0 is valid: it folds the previous step's accepted prefix into the anchor before
  // something else reads the state cache. Without ANC there is nothing to do.
  const bool empty = (T <= 0);
  if (empty && !ANC) return;

  const int tid = threadIdx.x;
  const int row = (tid >> 1) + (VS > 1 ? blockIdx.z * NR : 0), half = tid & 1, k0 = half * RU_HK;
  const int hk = hv / (H / Hg);
  /* Read early so their latency overlaps the prologue's loads. */
  const float a_log_h = A_log[hv], dtb = dt_bias[hv];

  // ---- CV: issue the convolution's inputs first so they are in flight during the anchor replay.
  // Thread tid owns one q|k channel of the key head (q below RU_K, k above) and, below RU_V, one v
  // channel of the value head.
  static_assert(!CV || (NORM && VS == 1 && STG == 0), "the folded convolution is the decode shape");
  static_assert(RU_K == RU_V, "one LDS row pitch serves the q, k and v taps");
  constexpr int CW = R4D_GDN_CONV_W, CS = R4D_GDN_CONV_W - 1;
  __shared__ unsigned short cvq[CV ? RU_CVT * RU_K : 1], cvk[CV ? RU_CVT * RU_K : 1];
  __shared__ unsigned short cvv[CV ? RU_CVT * RU_V : 1];
  __shared__ int cvlast;
  /* The key head's history for the final rewrite (two newest history entries and this step's
   * inputs, one channel per thread), parked in LDS: in registers across the token loop they spill. */
  __shared__ unsigned short cvh[CV ? (CS - 1 + RU_CVT) * THR : 1];
  /* The token loop's per-token global reads (a, b and the output gate row) are also staged: at
   * decode there is too little occupancy to hide a global load per token. They are issued here,
   * parked in LDS at the convolution's barrier and read from there: `ca_b` is one token's a
   * (tid < T) or b (T <= tid < 2T), `czg` this thread's strided share of the gate rows. */
  constexpr int ZPT = (RU_CVT * RU_V + THR - 1) / THR;  // gate values a thread stages
  __shared__ float sab[CV ? 2 * RU_CVT : 1];
  __shared__ unsigned short szg[CV ? RU_CVT * RU_V : 1];
  float ca_b = 0.0f;
  unsigned short czg[ZPT];
  const int G = H / Hg;                                 // workgroups that read one key head
  float cwa[CW], cwb[CW], cba = 0.0f, cbb = 0.0f;
  unsigned short cha[CS], chb[CS], cxa[RU_CVT], cxb[RU_CVT];
  unsigned short* spa = nullptr;
  unsigned short* spb = nullptr;
  unsigned int arrived = 0;
  if constexpr (CV) {
    if (!empty) {
      const int cslot = cv.cidx[(size_t)n * cv.ci_stride];
      // A negative slot is padding: every workgroup of the sequence leaves here, so none arrives
      // on the counter.
      if (cslot < 0) return;
      const int off = naccept ? naccept[n] - 1 : 0;
      const int ca = tid < RU_K ? hk * RU_K + tid : (Hg + hk) * RU_K + (tid - RU_K);
      const int cb = (2 * Hg + hv) * RU_V + tid;
      using CWT = std::conditional_t<CV == 2, float, unsigned short>;
      const CWT* const cw = (const CWT*)cv.w;
      const unsigned short* xr = cv.x + (size_t)bos * cv.xpitch;
#pragma unroll
      for (int t = 0; t < RU_CVT; ++t)
        if (t < T) cxa[t] = xr[(size_t)t * cv.xpitch + ca];
      {
        const cp_taps<CWT> w4 = *(const cp_taps<CWT>*)(cw + (size_t)ca * CW);
        cwa[0] = cp_tap(w4.x); cwa[1] = cp_tap(w4.y); cwa[2] = cp_tap(w4.z); cwa[3] = cp_tap(w4.w);
        if (cv.b) cba = bf2f(cv.b[ca]);
      }
      spa = cv.cs + (size_t)cslot * cv.cs_seq + (size_t)ca * cv.cs_dim;
#pragma unroll
      for (int i = 0; i < CS; ++i) cha[i] = spa[(size_t)(off + i) * cv.cs_tok];
      if (tid < RU_V) {
#pragma unroll
        for (int t = 0; t < RU_CVT; ++t)
          if (t < T) cxb[t] = xr[(size_t)t * cv.xpitch + cb];
        const cp_taps<CWT> w4 = *(const cp_taps<CWT>*)(cw + (size_t)cb * CW);
        cwb[0] = cp_tap(w4.x); cwb[1] = cp_tap(w4.y); cwb[2] = cp_tap(w4.z); cwb[3] = cp_tap(w4.w);
        if (cv.b) cbb = bf2f(cv.b[cb]);
        spb = cv.cs + (size_t)cslot * cv.cs_seq + (size_t)cb * cv.cs_dim;
#pragma unroll
        for (int i = 0; i < CS; ++i) chb[i] = spb[(size_t)(off + i) * cv.cs_tok];
      }
      if (tid < 2 * T)
        ca_b = tid < T ? ru_ab<ABF16>(av, (size_t)(bos + tid) * ab_stride + hv)
                       : ru_ab<ABF16>(bv, (size_t)(bos + tid - T) * ab_stride + hv);
#pragma unroll
      for (int i = 0; i < ZPT; ++i) {
        const int zi = tid + i * THR;
        if (zi < T * RU_V)
          czg[i] = zg[(size_t)(bos + zi / RU_V) * zg_pitch + (size_t)hv * RU_V + (zi % RU_V)];
      }
    }
  }

  // Without ANC the initial state is the one the last accepted token wrote; with ANC there is one
  // state per sequence and the accepted prefix is replayed onto it below.
  const int nacc = naccept ? naccept[n] : 1;
  // Paged anchor. vLLM addresses mamba state by page, re-derived each step as
  // (seq_lens - 1) / block_size, so the column holding a sequence's state can move. seq_lens
  // includes this step's query (the draft depth, which varies), so
  //     start' - start = ((ctx + acc + q') - 1)/bs - ((ctx + q) - 1)/bs
  // is +1 when the committed context crosses a page, usually 0, and -1 when a step drafts fewer
  // tokens than the previous one.
  //
  // With the shift in {-1, 0, +1}, a fixed read column works only if all three pages it can land
  // on were written. So the anchor is written to columns 0, 1, 2 and read from column 1, and the
  // replay factors are written to columns 3, 4, 5 and read from column 4:
  //     shift -1 -> next column 1 is this column 0     (and next column 4 is this column 3)
  //     shift  0 -> next column 1 is this column 1     (and next column 4 is this column 4)
  //     shift +1 -> next column 1 is this column 2     (and next column 4 is this column 5)
  // The six columns are distinct writable slots: vLLM's per-candidate path writes to the same
  // indices, and indices_stride is num_spec + 1 = 8 whatever the draft depth.
  //
  // vLLM also migrates state itself: precopy_mamba_align_fused_kernel copies
  // state[bt[src_col + num_accepted - 1]] into state[bt[dst_col]] on a page crossing, assuming the
  // per-candidate layout. The anchor and factor read columns resolve to pages it never writes.
  // Any change to these columns must be re-derived against that kernel too.
  //
  // Nothing else may write this cache: advancing one copy alone leaves the others stale. Every step
  // shape, including non-speculative decode (`kind == "decode1"` in radiance_gdn.py), goes through
  // the fused path, and any other step first folds the accepted prefix into a single state.
  const int sa0 = ANC ? sidx[(size_t)n * sidx_stride + 0] : 0;   // anchor, page before
  const int sa1 = ANC ? sidx[(size_t)n * sidx_stride + 1] : 0;   // anchor, written here
  const int sa2 = ANC ? sidx[(size_t)n * sidx_stride + 2] : 0;   // anchor, page after
  const int sf0 = ANC ? sidx[(size_t)n * sidx_stride + 3] : 0;   // factors, marker 0
  const int sf  = ANC ? sidx[(size_t)n * sidx_stride + 4] : 0;   // factors, marker 1, read here
  const int sf2 = ANC ? sidx[(size_t)n * sidx_stride + 5] : 0;   // factors, marker 2
  // A negative slot is padding; 0 is a real slot (as for the per-candidate read below).
  if (ANC && (sa0 < 0 || sa1 < 0 || sa2 < 0 || sf0 < 0 || sf < 0 || sf2 < 0)) return;
  ST* const fb  = ANC ? (state + (size_t)sf  * st_slot + (size_t)hv * st_head) : nullptr;
  ST* const fb0 = ANC ? (state + (size_t)sf0 * st_slot + (size_t)hv * st_head) : nullptr;
  ST* const fb2 = ANC ? (state + (size_t)sf2 * st_slot + (size_t)hv * st_head) : nullptr;
  // Anchor column: without markers, column 1 (all three copies written); with them, 3 - m, never 0
  // (column 0 is the migration's target, derived from the committed context; see RU_ANC_MARK).
  // A caller whose state does not page (this engine's linear pool: one slot per sequence for its
  // life) names the same slot in every column; then duplicates are skipped, saving two thirds of
  // the factor traffic.
  const bool dup_a = ANC && RU_ANC_DUP && (sa0 != sa2 || sa1 != sa2);
  const bool dup_f = ANC && RU_ANC_DUP && (sf0 != sf || sf2 != sf);
  int acol = RU_ANC_MARK ? 2 : 1;
  int mrk = 1;
  if (ANC && RU_ANC_MARK) {
    // The marker is one-based so a zeroed (freshly allocated) factor block reads as absent and
    // falls back to the default anchor column. Zero-based, it would steer the first read after a
    // prefill to column 3, a factor column of zeros, discarding the prefill's state.
    const int m = (int)((float)fb[RU_MARK_OFF] + 0.5f) - 1;
    mrk = (m >= 0 && m <= 2) ? m : 1;
    acol = 3 - mrk;
  }
  // With RU_ANC_DUP=0 (or RU_ANC_FRD) the factors are read at 5 - m (3, 4 or 5) and written only
  // at column 4. The marker itself stays at fixed column 4 and is stamped into all three copies.
  const ST* const fr = (ANC && RU_ANC_MARK && (RU_ANC_FRD || !RU_ANC_DUP))
      ? (const ST*)(state + (size_t)(mrk == 0 ? sf2 : (mrk == 1 ? sf : sf0)) * st_slot
                    + (size_t)hv * st_head)
      : (const ST*)fb;
  const int si = sidx[(size_t)n * sidx_stride + (ANC ? acol : (nacc - 1))];
  // A negative slot is padding; 0 is a real slot.
  if (si < 0) return;
  /* Fixed 32-row group (see RU_FSTR), uniform per wave for any VS (a wave is 16 consecutive rows
   * from a multiple of 16). readfirstlane makes the factor addresses scalar instead of 64-bit
   * VGPR offsets live across the token loop. */
  const int grp = __builtin_amdgcn_readfirstlane(row >> 5);

  float h[RU_HK];
  {
    const ST* p = state + (size_t)si * st_slot + (size_t)hv * st_head
                + (size_t)row * RU_K + k0;
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) ru_load8<NT, SDT>(&h[j], p + j);
  }

  if (ANC) {
    for (int t = 0; t < nacc; ++t) {
      const ST* f = fr + (size_t)t * RU_FSTR;
      float kk[RU_HK];
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) ru_load8<0, SDT>(&kk[j], f + RU_FK_OFF(grp) + k0 + j);
      const float vv = (float)f[RU_FV_OFF + row];
      const float eg = __expf((float)f[RU_FGB_OFF(grp)]);
      const float bt = (float)f[RU_FGB_OFF(grp) + 1];
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; ++j) { h[j] *= eg; dot += h[j] * kk[j]; }
      dot += r4d_xor_lane<1>(dot);          // DPP, no LDS round trip
      const float u = (vv - dot) * bt;
#pragma unroll
      for (int j = 0; j < RU_HK; ++j) h[j] += u * kk[j];
    }
    // Publish the advanced anchor, then barrier: every replay read above must complete before the
    // token loop overwrites the factor block with this step's factors.
    const size_t rowoff = (size_t)hv * st_head + (size_t)row * RU_K + k0;
    ST* p  = state + (size_t)(RU_ANC_MARK ? sa2 : sa1) * st_slot + rowoff;
    ST* p0 = state + (size_t)sa0 * st_slot + rowoff;
    ST* p2 = state + (size_t)sa2 * st_slot + rowoff;
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p + j, &h[j]);
    if (dup_a && !RU_ANC_MARK) {
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p0 + j, &h[j]);
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p2 + j, &h[j]);
    }
    __syncthreads();
    // Stamp after the barrier: every thread read fb's marker at the top, and stamping earlier
    // could steer a late wave to a different column from the rest of the workgroup.
    if (RU_ANC_MARK && tid == 0) {                      // the three copies say where they are
      fb0[RU_MARK_OFF] = (ST)1.0f;
      fb[RU_MARK_OFF]  = (ST)2.0f;
      fb2[RU_MARK_OFF] = (ST)3.0f;
    }
  }
  if (empty) return;

  if constexpr (CV) {
    // gdn_conv_update's token body, one channel per thread, into LDS instead of q, k and v.
    auto conv = [&](const float* wt, float bs, const unsigned short* hist,
                    const unsigned short* xs, unsigned short* dst) {
      float win[CW];
#pragma unroll
      for (int i = 0; i < CS; ++i) win[i] = bf2f(hist[i]);
#pragma unroll
      for (int t = 0; t < RU_CVT; ++t) {
        if (t < T) {
          win[CW - 1] = bf2f(xs[t]);
          float acc = bs;
#pragma unroll
          for (int i = 0; i < CW; ++i) acc += wt[i] * win[i];
          dst[t * RU_K] = f2bf(cp_silu(acc));
#pragma unroll
          for (int i = 0; i < CW - 1; ++i) win[i] = win[i + 1];
        }
      }
    };
    conv(cwa, cba, cha, cxa, (tid < RU_K ? cvq : cvk) + (tid & (RU_K - 1)));
#pragma unroll
    for (int i = 1; i < CS; ++i) cvh[(i - 1) * THR + tid] = cha[i];
#pragma unroll
    for (int t = 0; t < RU_CVT; ++t)
      if (t < T) cvh[(CS - 1 + t) * THR + tid] = cxa[t];
    if (tid < RU_V) {
      conv(cwb, cbb, chb, cxb, cvv + tid);
      ru_conv_rewrite(spb, chb, cxb, T, cv.cs_tok);
    }
    if (tid < 2 * T) sab[tid] = ca_b;
#pragma unroll
    for (int i = 0; i < ZPT; ++i) {
      const int zi = tid + i * THR;
      if (zi < T * RU_V) szg[zi] = czg[i];
    }
    // All history is consumed (taps are in LDS), so after the barrier this workgroup no longer
    // reads the key head's conv state and may arrive on the counter.
    __syncthreads();
    if (G > 1 && tid == 0)
      arrived = __hip_atomic_fetch_add(cv.ctr + (size_t)n * Hg + hk, 1u, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
  }

  const float alog = __expf(a_log_h);

  if (STG) {
    // One lane per (token, half) computes the same sums each v row computes on the STG=0 path.
    if (tid < 2 * T) {
      const int ut = tid >> 1, uk0 = (tid & 1) * RU_HK;
      const unsigned short* qp = q + ((size_t)(bos + ut) * Hg + hk) * RU_K + uk0;
      const unsigned short* kp = k + ((size_t)(bos + ut) * Hg + hk) * RU_K + uk0;
      float ssq = 0.0f, ssk = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) {
        const uint4 wq = *(const uint4*)(qp + j), wk = *(const uint4*)(kp + j);
        const unsigned short* aq = (const unsigned short*)&wq;
        const unsigned short* ak = (const unsigned short*)&wk;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float fq = bf2f(aq[e]), fk = bf2f(ak[e]);
          ssq += fq * fq; ssk += fk * fk;
        }
      }
      spart[tid * 2] = ssq;
      spart[tid * 2 + 1] = ssk;
    }
    __syncthreads();
    if (tid < T) {
      // Same order as the STG=0 exchange: own half plus the other half.
      const float ssq = spart[tid * 4]     + spart[tid * 4 + 2];
      const float ssk = spart[tid * 4 + 1] + spart[tid * 4 + 3];
      sscl[tid * 2]     = __frsqrt_rn(ssq + 1e-6f) * scale;
      sscl[tid * 2 + 1] = __frsqrt_rn(ssk + 1e-6f);
    }
    __syncthreads();
  }

  for (int t = 0; t < T; ++t) {
    const int tok = bos + t;
    const unsigned short* qp = CV ? cvq + t * RU_K + k0 : q + ((size_t)tok * Hg + hk) * RU_K + k0;
    const unsigned short* kp = CV ? cvk + t * RU_K + k0 : k + ((size_t)tok * Hg + hk) * RU_K + k0;

    float qq[RU_HK], kk[RU_HK];
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) {
      const uint4 wq = *(const uint4*)(qp + j), wk = *(const uint4*)(kp + j);
      const unsigned short* sq = (const unsigned short*)&wq;
      const unsigned short* sk = (const unsigned short*)&wk;
#pragma unroll
      for (int e = 0; e < 8; ++e) { qq[j + e] = bf2f(sq[e]); kk[j + e] = bf2f(sk[e]); }
    }

    // l2 norms: 64 in-lane terms, then one exchange with the lane holding the other half
    float qs, ks;
    if (STG) {
      qs = sscl[t * 2]; ks = sscl[t * 2 + 1];
    } else {
      float sq = 0.0f, sk = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; ++j) { sq += qq[j] * qq[j]; sk += kk[j] * kk[j]; }
      sq += r4d_xor_lane<1>(sq);
      sk += r4d_xor_lane<1>(sk);
      qs = __frsqrt_rn(sq + 1e-6f) * scale; ks = __frsqrt_rn(sk + 1e-6f);
    }
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) { qq[j] *= qs; kk[j] *= ks; }

    const float ra  = CV ? sab[t]     : ru_ab<ABF16>(av, (size_t)tok * ab_stride + hv);
    const float rb  = CV ? sab[T + t] : ru_ab<ABF16>(bv, (size_t)tok * ab_stride + hv);
    const float g   = -alog * ru_softplus(ra + dtb, sp_thr);
    const float bt  = 1.0f / (1.0f + __expf(-rb));
    const float eg  = __expf(g);

    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) { h[j] *= eg; dot += h[j] * kk[j]; }
    dot += r4d_xor_lane<1>(dot);

    const float vraw = bf2f(CV ? cvv[t * RU_V + row] : v[((size_t)tok * H + hv) * RU_V + row]);
    const float u = (vraw - dot) * bt;

    if (ANC) {
      // This step's factors for the next step's replay: one thread pair per row group writes the
      // group's k copy and decay/beta; every row writes its own v.
      ST* f  = fb  + (size_t)t * RU_FSTR;
      ST* f0 = fb0 + (size_t)t * RU_FSTR;
      ST* f2 = fb2 + (size_t)t * RU_FSTR;
      if (RU_FCOPIES == 1 ? (row == 0) : ((row & 31) == 0)) {
#pragma unroll
        for (int j = 0; j < RU_HK; j += 8) {
          float kn[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) kn[e] = kk[j + e];
          ru_store8<0, SDT>(f + RU_FK_OFF(grp) + k0 + j, kn);
          if (dup_f) {
            ru_store8<0, SDT>(f0 + RU_FK_OFF(grp) + k0 + j, kn);
            ru_store8<0, SDT>(f2 + RU_FK_OFF(grp) + k0 + j, kn);
          }
        }
        if (half == 0) {
          f[RU_FGB_OFF(grp)]     = (ST)g;
          f[RU_FGB_OFF(grp) + 1] = (ST)bt;
          if (dup_f) {
            f0[RU_FGB_OFF(grp)]     = (ST)g;
            f0[RU_FGB_OFF(grp) + 1] = (ST)bt;
            f2[RU_FGB_OFF(grp)]     = (ST)g;
            f2[RU_FGB_OFF(grp) + 1] = (ST)bt;
          }
        }
      }
      if (half == 0) {
        f[RU_FV_OFF + row] = (ST)vraw;
        if (dup_f) { f0[RU_FV_OFF + row] = (ST)vraw; f2[RU_FV_OFF + row] = (ST)vraw; }
      }
    }

    float on = 0.0f;
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) { h[j] += u * kk[j]; on += h[j] * qq[j]; }
    on += r4d_xor_lane<1>(on);

    if (NORM) {
      // sum of squares over the row: one channel per thread pair, 16 per wave
      float sq = (half == 0) ? on * on : 0.0f;
      // compile-time masks: 16 uses v_permlanex16, the rest DPP row_xmask
      sq += r4d_xor_lane<16>(sq); sq += r4d_xor_lane<8>(sq); sq += r4d_xor_lane<4>(sq);
      sq += r4d_xor_lane<2>(sq);  sq += r4d_xor_lane<1>(sq);
      if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = sq;
      __syncthreads();
      float tot = 0.0f;
#pragma unroll
      for (int i = 0; i < THR / 32; ++i) tot += wsum[i];
      const float sc = __frsqrt_rn(tot * (1.0f / RU_V) + neps);
      const unsigned short zr = CV ? szg[t * RU_V + row]
                                   : zg[(size_t)tok * zg_pitch + (size_t)hv * RU_V + row];
      on *= sc * nw[row] * ru_act(bf2f(zr), nact);
      __syncthreads();                 // wsum is reused by the next token
    }

    const unsigned short ob = f2bf(on);
    if (half == 0) o[((size_t)tok * H + hv) * RU_V + row] = ob;

    // The out projection's quantiser, folded in (saves 48 launches per decode step, each with less
    // work than its launch gap). The quant group (128) is the row and NORM gives one workgroup per
    // (token, head), so the amax is a workgroup reduction and the scale index is (tok, hv).
    // Bit-identical to the standalone quantiser: it quantises the stored bf16 `ob`, not the f32
    // `on`, with r4d_fused_quant_fp8.hip's quant_group arithmetic (including the clamp that keeps
    // the group maximum from becoming NaN). NORM == 2 writes int8 codes instead (quant_act_i8g:
    // scale amax / 127, round to nearest-even).
    // NORM == 3 writes had_quant_act_i8g's codes: the row's 128 stored bf16 values through
    // r4d_fwht_wave<128> in one wave (a lane four consecutive channels, that function's mapping),
    // then its amax / 127 scale and round-to-nearest-even, so the bytes are that quantiser's over
    // `o`.
    if (NORM == 3 && oq) {
      if (half == 0) srot[row] = bf2f(ob);
      __syncthreads();
      if (tid < 32) {
        float rv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) rv[j] = srot[4 * tid + j];
        r4d_fwht_wave<128>(rv, tid);
        float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
        m = r4d_wave_max(m);
        const float qs = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (tid == 0) os[(size_t)tok * os_ld + hv] = qs;
        const float inv = 1.0f / qs;
        uint32_t pk = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          pk |= ((uint32_t)(int)rintf(fminf(fmaxf(rv[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
        *(uint32_t*)(oq + (size_t)tok * oq_pitch + (size_t)hv * RU_V + 4 * tid) = pk;
      }
      __syncthreads();               // srot is reused by the next token
    }
    if ((NORM == 1 || NORM == 2) && oq) {
      const float ov = bf2f(ob);
      float mv = (half == 0) ? fabsf(ov) : 0.0f;
      mv = fmaxf(mv, r4d_xor_lane<16>(mv)); mv = fmaxf(mv, r4d_xor_lane<8>(mv));
      mv = fmaxf(mv, r4d_xor_lane<4>(mv));  mv = fmaxf(mv, r4d_xor_lane<2>(mv));
      mv = fmaxf(mv, r4d_xor_lane<1>(mv));
      if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = mv;
      __syncthreads();
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < THR / 32; ++i) amax = fmaxf(amax, wsum[i]);
      const float qs = amax > 0.0f ? amax * (1.0f / q8_top<NORM == 2>()) : 1.0f;
      if (tid == 0) os[(size_t)tok * os_ld + hv] = qs;
      if (half == 0) {
        unsigned char code;
        if constexpr (NORM == 2) {
          code = (unsigned char)(int)rintf(fminf(fmaxf(ov * (1.0f / qs), -127.0f), 127.0f));
        } else {
          const float cv = fminf(fmaxf(ov * (1.0f / qs), -448.0f), 448.0f);
          code = (unsigned char)(__builtin_amdgcn_cvt_pk_fp8_f32(cv, cv, 0, false) & 0xff);
        }
        oq[(size_t)tok * oq_pitch + (size_t)hv * RU_V + row] = code;
      }
      __syncthreads();               // wsum is reused by the next token
    }

    if (!ANC) {
      const int so = sidx[(size_t)n * sidx_stride + t];
      // `>= 0`, not `> 0`: a negative slot is padding and 0 is a real slot (a single-sequence
      // decode's only slot), as for the read above.
      if (so >= 0) {
        ST* p = state + (size_t)so * st_slot + (size_t)hv * st_head
              + (size_t)row * RU_K + k0;
#pragma unroll
        for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p + j, &h[j]);
      }
    }
  }

  if constexpr (CV) {
    // The last arriving reader rewrites the key head's q and k channels. The count was taken
    // before the token loop, hiding its latency.
    if (G > 1) {
      if (tid == 0) {
        cvlast = arrived == (unsigned)(G - 1);
        if (cvlast)
          __hip_atomic_store(cv.ctr + (size_t)n * Hg + hk, 0u, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
      }
      __syncthreads();
      if (!cvlast) return;
    }
    unsigned short rh[CS], rx[RU_CVT];
    rh[0] = 0;                                  /* never read: the oldest entry is shifted out */
#pragma unroll
    for (int i = 1; i < CS; ++i) rh[i] = cvh[(i - 1) * THR + tid];
#pragma unroll
    for (int t = 0; t < RU_CVT; ++t)
      rx[t] = t < T ? cvh[(CS - 1 + t) * THR + tid] : (unsigned short)0;
    ru_conv_rewrite(spa, rh, rx, T, cv.cs_tok);
  }
}

/* The plain and chained forms (r4d_chain.h): every block leaves through the wrapper. */
template <int ABF16, int NORM, int VS, int NT, int ANC, int STG = 0, int SDT = 0,
          int CV = 0>
__global__ __launch_bounds__(RU_V / VS * 2)
void r4d_gdn_recurrent_update_kernel(const unsigned short* __restrict__ q,
                                     const unsigned short* __restrict__ k,
                                     const unsigned short* __restrict__ v,
                                     const void* __restrict__ av,
                                     const void* __restrict__ bv, long ab_stride,
                                     const float* __restrict__ A_log,
                                     const float* __restrict__ dt_bias,
                                     typename ru_state<SDT>::T* __restrict__ state,
                                     long st_slot, long st_head,
                                     unsigned short* __restrict__ o,
                                     unsigned char* __restrict__ oq,
                                     float* __restrict__ os, long oq_pitch,
                                     long os_ld,
                                     const int* __restrict__ cu,
                                     const int* __restrict__ sidx, long sidx_stride,
                                     const int* __restrict__ naccept,
                                     const unsigned short* __restrict__ zg,
                                     long zg_pitch,
                                     const float* __restrict__ nw, float neps, int nact,
                                     int H, int Hg, float scale, float sp_thr,
                                     const RuConv cv) {
    r4d_gdn_recurrent_update_kernel_body<ABF16, NORM, VS, NT, ANC, STG, SDT, CV>(q, k, v, av, bv, ab_stride, A_log, dt_bias, state, st_slot, st_head, o, oq, os, oq_pitch, os_ld, cu, sidx, sidx_stride, naccept, zg, zg_pitch, nw, neps, nact, H, Hg, scale, sp_thr, cv);
}
template <int ABF16, int NORM, int VS, int NT, int ANC, int STG = 0, int SDT = 0,
          int CV = 0>
__global__ __launch_bounds__(RU_V / VS * 2)
void r4dchain_gdn_recurrent_update(const unsigned short* __restrict__ q,
                                     const unsigned short* __restrict__ k,
                                     const unsigned short* __restrict__ v,
                                     const void* __restrict__ av,
                                     const void* __restrict__ bv, long ab_stride,
                                     const float* __restrict__ A_log,
                                     const float* __restrict__ dt_bias,
                                     typename ru_state<SDT>::T* __restrict__ state,
                                     long st_slot, long st_head,
                                     unsigned short* __restrict__ o,
                                     unsigned char* __restrict__ oq,
                                     float* __restrict__ os, long oq_pitch,
                                     long os_ld,
                                     const int* __restrict__ cu,
                                     const int* __restrict__ sidx, long sidx_stride,
                                     const int* __restrict__ naccept,
                                     const unsigned short* __restrict__ zg,
                                     long zg_pitch,
                                     const float* __restrict__ nw, float neps, int nact,
                                     int H, int Hg, float scale, float sp_thr,
                                     const RuConv cv) {
    r4d_chain_wait_vec();
    r4d_gdn_recurrent_update_kernel_body<ABF16, NORM, VS, NT, ANC, STG, SDT, CV>(q, k, v, av, bv, ab_stride, A_log, dt_bias, state, st_slot, st_head, o, oq, os, oq_pitch, os_ld, cu, sidx, sidx_stride, naccept, zg, zg_pitch, nw, neps, nact, H, Hg, scale, sp_thr, cv);
    r4d_chain_done();
}

// Non-temporal hint on the state load and store (TH_LOAD_NT / TH_STORE_NT): no result changes;
// chosen per launch because its cost and saving land in different kernels. In isolation it makes
// this kernel 43.8% slower (DRAM-write bound), but no state survives the 64 MB last-level cache
// within a step, so the hint only decides who pays for the write-back, and it saves the following
// GEMMs more (about -140 us on the tiled GEMM vs +25 us here under anchor state).
//
// Anchor state: one state per sequence with the accepted prefix replayed onto it. The caller's
// prefill path must zero state slot sidx[n][1] for every sequence it writes. Off (per_candidate),
// every candidate writes its own slot, matching vLLM's Triton path. A radiance caller declares the
// form as the op's `state_form` (ru_state_form); the raw C entry, which vLLM's radiance_gdn.py
// calls, has no op parameters and reads RADIANCE_GDN_ANCHOR, as that caller does.
static bool ru_anchor() {
  static const bool v = [] {
    const char* e = getenv("RADIANCE_GDN_ANCHOR");
    return e && e[0] == '1';
  }();
  return v;
}

// STG: the q/k l2 scales are computed once per head and shared by the 128 v rows (bit-identical to
// per row). Folding the scales into the reductions instead is slower and moves about one output in
// 600 by a bf16 ULP.
//
// Flood size (MB of state a launch writes) up to which the non-temporal hint is used. It wins when
// the state would otherwise stay in the last-level cache and become the next GEMM's write-back
// (6.3 MB at one sequence: ~3% of a step) and loses when nothing survives anyway (50 MB at eight:
// ~2% slower). The threshold leaves cache room for the streaming weights. Under anchor state the
// hint nets about -100 us a step; under per-candidate state the flood is ~8x larger.
#define RU_NT_MB 16

// `oq_i8` picks the folded quantiser's codes: E4M3 (0) or int8 (1); see the kernel's epilogue.
/* The chained form (r4d_chain.h) for this thread's launch: set by the plugin ABI entries below from
 * the row's `chain`, around their launch only, so the C entry point never chains. */
static thread_local bool g_ru_chain = false;
struct RuChainScope {
  explicit RuChainScope(bool on) { g_ru_chain = on; }
  ~RuChainScope() { g_ru_chain = false; }
};

static int ru_update_launch(
    const void* q, const void* k, const void* v, const void* a, const void* b,
    long ab_stride, int ab_is_bf16, const void* A_log, const void* dt_bias, void* state,
    long state_slot_stride, long state_head_stride, void* o, void* oq, void* os,
    long oq_pitch, long os_ld, const void* cu,
    const void* ssm_state_indices, long indices_stride, const void* num_accepted,
    const void* z_gate, long z_pitch, const void* norm_weight, float norm_eps, int norm_act,
    int N, int H, int Hg, int K, int V, float scale, float softplus_thr, int state_fp16,
    void* stream, int oq_i8, bool anc)
{
  if (K != RU_K || V != RU_V) return -1;
  if (H % Hg) return -2;
  const int nm0 = (z_gate && norm_weight) ? 1 : 0;
  // Fill the GPU: split a head's v rows until there are at least WGTARGET workgroups, at most
  // four ways (64 threads, two waves).
  int vs = 1;
  if (!nm0) { const int want = (WGTARGET + N * H - 1) / (N * H);
              vs = want >= 4 ? 4 : (want >= 2 ? 2 : 1); }
  // The shift marker forbids splitting a head: with vs > 1 one workgroup could stamp this step's
  // marker before another read the previous one, and they would disagree on the page shift. The
  // wave count is the same either way.
  if (anc && RU_ANC_MARK) vs = 1;
  dim3 grid(N, H, vs), blk(RU_V / vs * 2);
  // Every switch is a template parameter; the nested pick macros enumerate the instantiations.
#define RU_LAUNCH(AB, NM, VSC, NTC, ANCC, STGC, SDTC)                                         \
  hipLaunchKernelGGL((g_ru_chain ? &r4dchain_gdn_recurrent_update<AB, NM, VSC, NTC, ANCC, STGC, SDTC> \
                                  : &r4d_gdn_recurrent_update_kernel<AB, NM, VSC, NTC, ANCC, STGC, SDTC>), \
                     grid, blk, 0, (hipStream_t)stream,                                       \
                     (const unsigned short*)q, (const unsigned short*)k,                      \
                     (const unsigned short*)v, a, b, ab_stride,                               \
                     (const float*)A_log, (const float*)dt_bias,                              \
                     (ru_state<SDTC>::T*)state, state_slot_stride, state_head_stride,         \
                     (unsigned short*)o, (unsigned char*)oq, (float*)os, oq_pitch, os_ld,    \
                     (const int*)cu, (const int*)ssm_state_indices,                          \
                     indices_stride, (const int*)num_accepted,                                \
                     (const unsigned short*)z_gate, z_pitch, (const float*)norm_weight, norm_eps,      \
                     norm_act, H, Hg, scale, softplus_thr, RuConv{})
#define RU_PICKV(AB, NTC, ANCC, SDTC)                                                         \
  do { if (vs == 4)      RU_LAUNCH(AB, 0, 4, NTC, ANCC, 0, SDTC);                             \
       else if (vs == 2) RU_LAUNCH(AB, 0, 2, NTC, ANCC, 0, SDTC);                             \
       else              RU_LAUNCH(AB, 0, 1, NTC, ANCC, 0, SDTC); } while (0)
#define RU_PICKNM(AB, NTC, ANCC, SDTC)                                                        \
  do { if (oq_i8) RU_LAUNCH(AB, 2, 1, NTC, ANCC, 0, SDTC);                                    \
       else       RU_LAUNCH(AB, 1, 1, NTC, ANCC, 0, SDTC); } while (0)
#define RU_PICKAB(NTC, ANCC, SDTC)                                                            \
  do { if (ab_is_bf16) { if (nm0) RU_PICKNM(1, NTC, ANCC, SDTC);                              \
                         else     RU_PICKV(1, NTC, ANCC, SDTC); }                             \
       else            { if (nm0) RU_PICKNM(0, NTC, ANCC, SDTC);                              \
                         else     RU_PICKV(0, NTC, ANCC, SDTC); } } while (0)
#define RU_PICKNT(ANCC, SDTC)                                                                 \
  do { if (nt) RU_PICKAB(1, ANCC, SDTC); else RU_PICKAB(0, ANCC, SDTC); } while (0)
#define RU_PICKANC(SDTC)                                                                      \
  do { if (anc) RU_PICKNT(1, SDTC); else RU_PICKNT(0, SDTC); } while (0)

  // The staged path (STG) is instantiated only for the decode shape: bf16 a/b, no fused row norm,
  // VS 1. Everything else uses the per-row path (STG 0).
  const int sdt = state_fp16 ? 1 : 0;
  // Bytes of state this launch writes: one slot per sequence under the anchor, one per candidate
  // without it.
  const long slots_written = anc ? 1 : (long)indices_stride;
  const long flood = (long)N * slots_written * state_slot_stride * (sdt ? 2 : 4);
  const bool nt = flood <= (long)RU_NT_MB * 1024 * 1024;
  // Anchor bounds: six columns are addressed (three anchor, three factor), and the factor block
  // (indices_stride tokens of RU_FSTR) must fit in one head's slice of a slot. Keep these before
  // the staged path, which returns early and is the shipped anchor path.
  if (anc && indices_stride < 6) return -4;
  if (anc && (long)indices_stride * RU_FSTR > state_head_stride) return -3;
  if (ab_is_bf16 && !nm0 && vs == 1 && indices_stride <= RU_TMAX) {
#define RU_PICKSTG2(ANCC, SDTC)                                                               \
  do { if (nt) RU_LAUNCH(1, 0, 1, 1, ANCC, 1, SDTC);                                          \
       else    RU_LAUNCH(1, 0, 1, 0, ANCC, 1, SDTC); } while (0)
#define RU_PICKSTG(SDTC) do { if (anc) RU_PICKSTG2(1, SDTC); else RU_PICKSTG2(0, SDTC); } while (0)
    if (sdt) RU_PICKSTG(1); else RU_PICKSTG(0);
#undef RU_PICKSTG
#undef RU_PICKSTG2
    return (int)hipGetLastError();
  }
  if (sdt) RU_PICKANC(1); else RU_PICKANC(0);
#undef RU_PICKANC
#undef RU_PICKNT
#undef RU_PICKAB
#undef RU_PICKNM
#undef RU_PICKV
#undef RU_LAUNCH
  return (int)hipGetLastError();
}

extern "C" int r4d_gdn_recurrent_update_k128_v128_bf16_fp32state(
    const void* q, const void* k, const void* v, const void* a, const void* b,
    long ab_stride, int ab_is_bf16, const void* A_log, const void* dt_bias, void* state,
    long state_slot_stride, long state_head_stride, void* o, void* oq, void* os,
    long oq_pitch, long os_ld, const void* cu,
    const void* ssm_state_indices, long indices_stride, const void* num_accepted,
    const void* z_gate, long z_pitch, const void* norm_weight, float norm_eps, int norm_act,
    int N, int H, int Hg, int K, int V, float scale, float softplus_thr, int state_fp16,
    void* stream)
{
  return ru_update_launch(q, k, v, a, b, ab_stride, ab_is_bf16, A_log, dt_bias, state,
                          state_slot_stride, state_head_stride, o, oq, os, oq_pitch, os_ld, cu,
                          ssm_state_indices, indices_stride, num_accepted, z_gate, z_pitch,
                          norm_weight, norm_eps, norm_act, N, H, Hg, K, V, scale, softplus_thr,
                          state_fp16, stream, 0, ru_anchor());
}

// ============================================================== the folded convolution

// Arrival counters for the folded convolution: one block per (stream, output), zeroed once and
// reset by the last arriver of each group. As with split_ctr in r4d_gemm_fp8a8.hip, launches
// sharing a block must not overlap: different streams get different blocks, and launches on one
// stream sharing an output are ordered by their dependency.
constexpr unsigned kMaxConvCtr = 4096;

static unsigned int* ru_conv_ctr(RadStream s, const void* out) {
  static std::mutex m;
  static std::map<std::pair<RadStream, const void*>, unsigned int*> blocks;
  const auto key = std::make_pair(s, out);
  {
    // Not held while the block is made, as in split_ctr: the zeroing waits for the card.
    std::lock_guard<std::mutex> lk(m);
    if (auto it = blocks.find(key); it != blocks.end()) return it->second;
  }
  void* p = nullptr;
  if (hipMalloc(&p, (size_t)kMaxConvCtr * sizeof(unsigned int)) != hipSuccess) return nullptr;
  // Zero before any launch reads it. In the engine hipMemset is the AQL backend's and has finished
  // when it returns (core/device/aql.cpp); under HIP's own runtime (r4d_selftest) it runs on the
  // null stream, which a non-blocking stream does not wait for, so wait here.
  if (hipMemset(p, 0, (size_t)kMaxConvCtr * sizeof(unsigned int)) != hipSuccess ||
      hipDeviceSynchronize() != hipSuccess) {
    (void)hipFree(p);
    return nullptr;
  }
  unsigned int* kept = nullptr;
  {
    std::lock_guard<std::mutex> lk(m);
    const auto [it, fresh] = blocks.emplace(key, (unsigned int*)p);
    if (fresh) return it->second;
    kept = it->second;
  }
  (void)hipFree(p);  // another thread made this key's block in the meantime
  return kept;
}

// The recurrent update with gdn_conv_update folded in, decode shape only (bf16 a/b, fused row
// norm, one workgroup per (sequence, value head)). State contract, non-temporal choice and
// factor-block bounds are as in ru_update_launch. `w_f32` is the conv weight's type. `oq_i8`:
// E4M3 codes (0), int8 (1), or had_quant_act_i8g's rotated int8 (2).
static int ru_conv_recurrent_launch(const RuConv& cv, const void* a, const void* b, long ab_stride,
                                    const void* A_log, const void* dt_bias, void* state,
                                    long st_slot, long st_head, void* o, void* oq, void* os,
                                    long oq_pitch, long os_ld, const void* cu, const void* sidx,
                                    long sidx_stride, const void* nacc, const void* z,
                                    long z_pitch, const void* nw, float neps, int nact, int N,
                                    int H, int Hg, float scale, float thr, int state_fp16,
                                    RadStream stream, int oq_i8, bool anc, bool w_f32) {
  if (anc && sidx_stride < 6) return RAD_E_SHAPE;
  if (anc && sidx_stride * RU_FSTR > st_head) return RAD_E_SHAPE;
  const int sdt = state_fp16 ? 1 : 0;
  const long slots_written = anc ? 1 : sidx_stride;
  const long flood = (long)N * slots_written * st_slot * (sdt ? 2 : 4);
  const bool nt = flood <= (long)RU_NT_MB * 1024 * 1024;
  const dim3 grid(N, H, 1), blk(RU_V * 2);
#define RC_LAUNCH(NTC, ANCC, SDTC, CVC)                                                       \
  do { if (oq_i8 == 2) RC_LAUNCH_NM(3, NTC, ANCC, SDTC, CVC);                                  \
       else if (oq_i8) RC_LAUNCH_NM(2, NTC, ANCC, SDTC, CVC);                                  \
       else            RC_LAUNCH_NM(1, NTC, ANCC, SDTC, CVC); } while (0)
#define RC_LAUNCH_NM(NM, NTC, ANCC, SDTC, CVC)                                                \
  hipLaunchKernelGGL((g_ru_chain ? &r4dchain_gdn_recurrent_update<1, NM, 1, NTC, ANCC, 0, SDTC, CVC> \
                                  : &r4d_gdn_recurrent_update_kernel<1, NM, 1, NTC, ANCC, 0, SDTC, CVC>), \
                     grid, blk, 0, (hipStream_t)stream, nullptr, nullptr, nullptr, a, b,       \
                     ab_stride, (const float*)A_log, (const float*)dt_bias,                    \
                     (ru_state<SDTC>::T*)state, st_slot, st_head, (unsigned short*)o,          \
                     (unsigned char*)oq, (float*)os, oq_pitch, os_ld, (const int*)cu,          \
                     (const int*)sidx, sidx_stride, (const int*)nacc,                          \
                     (const unsigned short*)z, z_pitch, (const float*)nw, neps, nact, H, Hg,   \
                     scale, thr, cv)
#define RC_PICKNT(ANCC, SDTC, CVC) \
  do { if (nt) RC_LAUNCH(1, ANCC, SDTC, CVC); else RC_LAUNCH(0, ANCC, SDTC, CVC); } while (0)
#define RC_PICKANC(SDTC, CVC) \
  do { if (anc) RC_PICKNT(1, SDTC, CVC); else RC_PICKNT(0, SDTC, CVC); } while (0)
#define RC_PICKSDT(CVC) \
  do { if (sdt) RC_PICKANC(1, CVC); else RC_PICKANC(0, CVC); } while (0)
  if (w_f32) RC_PICKSDT(2); else RC_PICKSDT(1);
#undef RC_PICKSDT
#undef RC_PICKANC
#undef RC_PICKNT
#undef RC_LAUNCH
#undef RC_LAUNCH_NM
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// ============================================================== tree verification
//
// gdn_recurrent_update_tree: a verify step whose rows are a tree (rad_drafter_tree), verified the
// way MegaCapybara 1.38 verifies its draft trees (docs/research/megacapybara-tree.md, section 3b).
// Anchor state only, the unfused decode shape with the row norm (one workgroup per (sequence, value
// head), thread = (v row, k half) as above).
//
// The step's anchor S0 stays in registers and the token loop never updates it. With L_r the sum of
// the log decays along row r's root path (itself included):
//
//     S_r k_r (the decayed parent state) = e^{L_r} (S0 k_r) + sum_{j in anc(r)} e^{L_r-L_j} (k_j.k_r) u_j
//     u_r = beta_r (v_r - that)
//     o_r = e^{L_r} (S0 q_r) + sum_{j in anc(r)} e^{L_r-L_j} (k_j.q_r) u_j + (k_r.q_r) u_r
//
// so a row costs two dot products against S0 and a few scalar corrections, and no branch keeps a
// state of its own. The pair weights are per key head: thread (r, j) = (tid >> 4, tid & 15) computes
// one into LDS. A row's u is one float a thread, kept in LDS across the loop.
//
// The replay and the factors are the sequential kernel's (same layout, same arithmetic), except
// that the replay applies the previous step's rows in PATH order (`path`), so either kernel can
// continue a cache the other wrote. A chain is the tree whose every parent is the row before; on it
// this kernel agrees with the sequential one to rounding (the corrections are summed in a
// different order), and its factors and replayed anchor agree bit for bit.
static_assert(RU_TMAX <= 32 && (RU_TMAX & (RU_TMAX - 1)) == 0,
              "anc mask is 32 bits and RU_TMAX is a power of two");

// The tree convolution folded in (CV, as in the sequential kernel: 1 a bf16 conv weight, 2 f32):
// gdn_conv_update_tree's arithmetic, a channel a thread, into LDS, so q, k and v never reach
// memory. A row's window is its root path and then the history the previous step committed, read
// through `path`, exactly as that kernel reads them. The value head's channels are rewritten by
// their one reader; the key head's by the last of its H / Hg workgroups to arrive on the counter.
// `state_len_max` and `maxq` are gdn_conv_update's window split.
struct RuConvT {
  RuConv c;
  int state_len_max, maxq;
};

// The body's barriers order LDS only (lds_barrier, r4d_common.h), so the stores of the state, the
// factors and the outputs stay in flight across them instead of being waited for at each. No
// thread reads global memory another thread of the workgroup writes, and the reads a later store
// must not overtake (the replay's factor rows, the marker, the convolution's history before the
// arrival) have had their values used before the barrier is reached, so they are complete.
template <int NT, int SDT, int CV = 0, int TM = 16>
__device__ __forceinline__ void r4d_gdn_recurrent_tree_body(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v, const void* __restrict__ av,
    const void* __restrict__ bv, long ab_stride, int abf16,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    typename ru_state<SDT>::T* __restrict__ state, long st_slot, long st_head,
    unsigned short* __restrict__ o, unsigned char* __restrict__ oq, float* __restrict__ os,
    long oq_pitch, long os_ld, int oqm,
    const int* __restrict__ cu, const int* __restrict__ sidx, long sidx_stride,
    const int* __restrict__ naccept, const unsigned short* __restrict__ zg, long zg_pitch,
    const float* __restrict__ nw, float neps, int nact, int H, int Hg, float scale, float sp_thr,
    const int* __restrict__ par, const int* __restrict__ path, long path_w, const RuConvT cv) {
  using ST = typename ru_state<SDT>::T;
  static_assert(TM <= RU_TMAX && (TM & (TM - 1)) == 0 && (TM * TM) % RU_THR == 0,
                "TM must be a power of two up to RU_TMAX with TM^2 divisible by RU_THR");
  constexpr bool COMPACT = (TM > 16);
  constexpr int CW = R4D_GDN_CONV_W, CST = R4D_GDN_CONV_W - 1, CVAL = R4D_GDN_CONV_W - 2;
  __shared__ unsigned short tq[CV ? TM * RU_K : 1], tk[CV ? TM * RU_K : 1], tv[CV ? TM * RU_V : 1];
  __shared__ int tlast;
  __shared__ float swn[TM * (RU_THR / 32)];                // each wave's share of a row's sum of squares
  unsigned int arrived = 0;
  __shared__ float spart[TM * 4], sscl[TM * 2];
  __shared__ float sg[TM], sbt[TM], sL[TM];
  __shared__ int   spar[TM], sprow[RU_TMAX];
  __shared__ unsigned int sanc[TM];
  __shared__ float sab[2 * TM];                            // a of row t at t, b at TM + t
  // At TM <= 16 (~50 KiB LDS, already at the 225-VGPR occupancy ceiling of 2 WG/WGP), keep the
  // non-overlaid epilogue (szg, son, tch, no barrier inside the t loop, deferred cv_rewrite).
  // At TM == 32, overlay Phase 1 (conv staging/window) and Phase 2 (su, swk, swq, bf16 sob) in a
  // union so total LDS stays at 58.75 KiB (< 64 KiB) with 0 VGPR spills.
  __shared__ unsigned short f_tch[(!COMPACT && CV) ? CST * RU_THR : 1];
  __shared__ unsigned short f_txa[(!COMPACT && CV) ? TM * RU_THR : 1];
  __shared__ unsigned short f_txb[(!COMPACT && CV) ? TM * RU_V : 1];
  __shared__ int            f_twin[(!COMPACT && CV) ? TM * 4 : 1];
  __shared__ unsigned short f_szg[!COMPACT ? TM * RU_V : 1];
  __shared__ float          f_son[!COMPACT ? TM * RU_V : 1];
  __shared__ float          f_su[!COMPACT ? TM * RU_V : 1];
  __shared__ float          f_swk[!COMPACT ? TM * TM : 1];
  __shared__ float          f_swq[!COMPACT ? TM * TM : 1];
  __shared__ union {
    struct {
      unsigned short txa[(COMPACT && CV) ? TM * RU_THR : 1];
      unsigned short txb[(COMPACT && CV) ? TM * RU_V : 1];
      int twin[(COMPACT && CV) ? TM * 4 : 1];
    } p1;
    struct {
      float su[COMPACT ? TM * RU_V : 1];
      float swk[COMPACT ? TM * TM : 1];
      float swq[COMPACT ? TM * TM : 1];
      unsigned short sob[COMPACT ? TM * RU_V : 1];
    } p2;
  } u_lds;
  unsigned short* const txa_p = COMPACT ? u_lds.p1.txa : f_txa;
  unsigned short* const txb_p = COMPACT ? u_lds.p1.txb : f_txb;
  int* const twin_p           = COMPACT ? u_lds.p1.twin : f_twin;
  float* const su_p           = COMPACT ? u_lds.p2.su : f_su;
  float* const swk_p          = COMPACT ? u_lds.p2.swk : f_swk;
  float* const swq_p          = COMPACT ? u_lds.p2.swq : f_swq;

  const int n = blockIdx.x, hv = blockIdx.y;
  const int bos = cu[n];
  int T = cu[n + 1] - bos;
  if (T > TM) T = TM;                            // the launcher refuses a wider step
  const bool empty = (T <= 0);

  const int tid = threadIdx.x;
  const int row = tid >> 1, half = tid & 1, k0 = half * RU_HK;
  const int hk = hv / (H / Hg);
  const float a_log_h = A_log[hv], dtb = dt_bias[hv];

  // The step's own global reads are issued here, ahead of the anchor's replay, so their latency
  // overlaps the anchor's own reads rather than adding to them.
  constexpr int ZPT = COMPACT ? 1 : (TM * RU_V / RU_THR);
  int cpar = -1;
  float cab = 0.0f;
  unsigned short czg[ZPT];
  if (!empty) {
    if (tid < T) {
      // -2 is an ordinary causal row: its predecessor is the row before. A parent that does not
      // come before its child is not a tree this kernel can run; it is read as the row before.
      int pp = par ? par[bos + tid] : -2;
      if (pp < -1 || pp >= tid) pp = tid - 1;
      cpar = pp;
    }
    if (tid < 2 * T) {
      const size_t ai = (size_t)(bos + (tid < T ? tid : tid - T)) * ab_stride + hv;
      const void* const ab = tid < T ? av : bv;
      cab = abf16 ? bf2f(((const unsigned short*)ab)[ai]) : ((const float*)ab)[ai];
    }
    if constexpr (!COMPACT) {
#pragma unroll
      for (int i = 0; i < ZPT; ++i) {
        const int zi = tid + i * RU_THR;
        if (zi < T * RU_V)
          czg[i] = zg[(size_t)(bos + zi / RU_V) * zg_pitch + (size_t)hv * RU_V + (zi % RU_V)];
      }
    }
  }
  int cslot = -1, cv_eff = 0;
  const int cv_ca = tid < RU_K ? hk * RU_K + tid : (Hg + hk) * RU_K + (tid - RU_K);
  const int cv_cb = (2 * Hg + hv) * RU_V + tid;
  float cwa[CW], cba = 0.0f, cwb[CW], cbb = 0.0f;
  unsigned short cha[CST], chb[CST];
  unsigned short cxa[COMPACT ? 1 : TM], cxb[COMPACT ? 1 : TM];
  if constexpr (CV) {
    using CWT = std::conditional_t<CV == 2, float, unsigned short>;
    const CWT* const cw = (const CWT*)cv.c.w;
    cslot = empty ? -1 : cv.c.cidx[(size_t)n * cv.c.ci_stride];
    if (cslot >= 0) {
      const int coff = naccept ? naccept[n] - 1 : 0;
      cv_eff = cv.state_len_max - (cv.maxq - T);
      const int* const pth = (path && path[(size_t)n * path_w] > 0) ? path + (size_t)n * path_w : nullptr;
      const unsigned short* const xra = cv.c.x + (size_t)bos * cv.c.xpitch + cv_ca;
      const unsigned short* const xrb = cv.c.x + (size_t)bos * cv.c.xpitch + cv_cb;
      if constexpr (!COMPACT) {
#pragma unroll
        for (int t = 0; t < TM; ++t)
          if (t < T) {
            cxa[t] = xra[(size_t)t * cv.c.xpitch];
            if (tid < RU_V) cxb[t] = xrb[(size_t)t * cv.c.xpitch];
          }
      } else {
        for (int t = 0; t < T; ++t) {
          txa_p[t * RU_THR + tid] = xra[(size_t)t * cv.c.xpitch];
          if (tid < RU_V) txb_p[t * RU_V + tid] = xrb[(size_t)t * cv.c.xpitch];
        }
      }
      // A channel's taps, bias and window history. The history is the previous step's committed
      // rows, read through `path` exactly as gdn_conv_update_tree reads them.
      auto taps = [&](int d, float* wt, float* bs, unsigned short* hist) {
        const cp_taps<CWT> w4 = *(const cp_taps<CWT>*)(cw + (size_t)d * CW);
        wt[0] = cp_tap(w4.x); wt[1] = cp_tap(w4.y); wt[2] = cp_tap(w4.z); wt[3] = cp_tap(w4.w);
        *bs = cv.c.b ? bf2f(cv.c.b[d]) : 0.0f;
        const unsigned short* const sp = cv.c.cs + (size_t)cslot * cv.c.cs_seq + (size_t)d * cv.c.cs_dim;
#pragma unroll
        for (int i = 0; i < CST; ++i) {
          const int L = coff + i;
          int e = L;
          if (L > CVAL && pth) {
            const int m = L - CVAL;              // the m-th committed row, m >= 1
            e = CVAL + (m - 1 < path_w ? pth[m - 1] : m);
          }
          if (e < 0 || e >= cv.state_len_max) e = L;
          hist[i] = sp[(size_t)e * cv.c.cs_tok];
        }
      };
      taps(cv_ca, cwa, &cba, cha);
      if (tid < RU_V) taps(cv_cb, cwb, &cbb, chb);
    }
  }

  int nacc = naccept ? naccept[n] : 1;
  if (nacc > RU_TMAX) nacc = RU_TMAX;
  // The previous step's committed rows, in the order they were committed: row t of a chain, its
  // accepted path's on a tree (entry j of `path` is the row committed (j + 2)-th). Indexed up to
  // RU_TMAX so a narrow step (TM=16) following a wide step (TM=32) still replays row indices >= 16.
  if (tid < RU_TMAX) {
    int r = tid;
    if (tid > 0 && path && path[(size_t)n * path_w] > 0)
      r = tid - 1 < path_w ? path[(size_t)n * path_w + tid - 1] : 0;
    sprow[tid] = (r < 0 || r >= RU_TMAX) ? 0 : r;
  }

  // The six columns and the shift marker, as in the sequential kernel under ANC.
  const int sa0 = sidx[(size_t)n * sidx_stride + 0];
  const int sa1 = sidx[(size_t)n * sidx_stride + 1];
  const int sa2 = sidx[(size_t)n * sidx_stride + 2];
  const int sf0 = sidx[(size_t)n * sidx_stride + 3];
  const int sf  = sidx[(size_t)n * sidx_stride + 4];
  const int sf2 = sidx[(size_t)n * sidx_stride + 5];
  if (sa0 < 0 || sa1 < 0 || sa2 < 0 || sf0 < 0 || sf < 0 || sf2 < 0) return;
  ST* const fb  = state + (size_t)sf  * st_slot + (size_t)hv * st_head;
  ST* const fb0 = state + (size_t)sf0 * st_slot + (size_t)hv * st_head;
  ST* const fb2 = state + (size_t)sf2 * st_slot + (size_t)hv * st_head;
  const bool dup_a = RU_ANC_DUP && (sa0 != sa2 || sa1 != sa2);
  const bool dup_f = RU_ANC_DUP && (sf0 != sf || sf2 != sf);
  int acol = RU_ANC_MARK ? 2 : 1;
  int mrk = 1;
  if (RU_ANC_MARK) {
    const int m = (int)((float)fb[RU_MARK_OFF] + 0.5f) - 1;
    mrk = (m >= 0 && m <= 2) ? m : 1;
    acol = 3 - mrk;
  }
  const ST* const fr = (RU_ANC_MARK && (RU_ANC_FRD || !RU_ANC_DUP))
      ? (const ST*)(state + (size_t)(mrk == 0 ? sf2 : (mrk == 1 ? sf : sf0)) * st_slot
                    + (size_t)hv * st_head)
      : (const ST*)fb;
  const int si = sidx[(size_t)n * sidx_stride + acol];
  if (si < 0) return;
  const int grp = __builtin_amdgcn_readfirstlane(row >> 5);

  float h[RU_HK];
  {
    const ST* p = state + (size_t)si * st_slot + (size_t)hv * st_head + (size_t)row * RU_K + k0;
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) ru_load8<NT, SDT>(&h[j], p + j);
  }
  // The reads issued at the top, parked for the passes below; their registers are then free for
  // the replay.
  if (!empty) {
    if (tid < T) spar[tid] = cpar;
    if (tid < 2 * T) sab[tid < T ? tid : TM + tid - T] = cab;
    if constexpr (!COMPACT) {
#pragma unroll
      for (int i = 0; i < ZPT; ++i) {
        const int zi = tid + i * RU_THR;
        if (zi < T * RU_V) f_szg[zi] = czg[i];
      }
      if constexpr (CV) {
        if (cslot >= 0) {
#pragma unroll
          for (int t = 0; t < TM; ++t)
            if (t < T) {
              txa_p[t * RU_THR + tid] = cxa[t];
              if (tid < RU_V) txb_p[t * RU_V + tid] = cxb[t];
            }
        }
      }
    }
  }
  lds_barrier();                               // sprow, and the parked reads

  // Under CV a row ahead: row t + 1's factors are in flight while row t is applied. (Without CV
  // the extra registers spill; it reads them a row at a time.)
  float nk[RU_HK], nv = 0.0f, ng = 0.0f, nb = 0.0f;
  auto replay_load = [&](int t) {
    const ST* f = fr + (size_t)sprow[t] * RU_FSTR;
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) ru_load8<0, SDT>(&nk[j], f + RU_FK_OFF(grp) + k0 + j);
    nv = (float)f[RU_FV_OFF + row];
    ng = (float)f[RU_FGB_OFF(grp)];
    nb = (float)f[RU_FGB_OFF(grp) + 1];
  };
  if (CV && nacc > 0) replay_load(0);
  for (int t = 0; t < nacc; ++t) {
    if (!CV) replay_load(t);
    float kk[RU_HK];
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) kk[j] = nk[j];
    const float vv = nv;
    const float eg = __expf(ng);
    const float bt = nb;
    if (CV && t + 1 < nacc) replay_load(t + 1);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) { h[j] *= eg; dot += h[j] * kk[j]; }
    dot += r4d_xor_lane<1>(dot);
    const float u = (vv - dot) * bt;
#pragma unroll
    for (int j = 0; j < RU_HK; ++j) h[j] += u * kk[j];
  }
  {
    const size_t rowoff = (size_t)hv * st_head + (size_t)row * RU_K + k0;
    ST* p  = state + (size_t)(RU_ANC_MARK ? sa2 : sa1) * st_slot + rowoff;
    ST* p0 = state + (size_t)sa0 * st_slot + rowoff;
    ST* p2 = state + (size_t)sa2 * st_slot + rowoff;
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p + j, &h[j]);
    if (dup_a && !RU_ANC_MARK) {
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p0 + j, &h[j]);
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) ru_store8<NT, SDT>(p2 + j, &h[j]);
    }
  }
  lds_barrier();
  if (RU_ANC_MARK && tid == 0) {
    fb0[RU_MARK_OFF] = (ST)1.0f;
    fb[RU_MARK_OFF]  = (ST)2.0f;
    fb2[RU_MARK_OFF] = (ST)3.0f;
  }
  if (empty) return;

  // ---- CV: the convolution, a channel a thread. Thread tid owns one q|k channel of the key head
  // (q below RU_K, k above) and, below RU_V, one v channel of the value head. A channel's inputs
  // of the step are staged in LDS (txa, txb) and each row's window sources are worked out once
  // for the workgroup (twin), so the taps are LDS reads.
  const int cvG = H / Hg;
  // The window's rewrite, as r4d_gdn_conv_update_tree_kernel writes it: the history's tail, then
  // every input of the step at its row (`xs`: the channel's staged inputs, `xst` apart).
  auto cv_rewrite = [&](int d, const unsigned short* hist, const unsigned short* xs, int xst) {
    unsigned short* const sp = cv.c.cs + (size_t)cslot * cv.c.cs_seq + (size_t)d * cv.c.cs_dim;
    const int nh = cv_eff - T < 0 ? 0 : (cv_eff - T);
#pragma unroll
    for (int i = 0; i + 1 < CST; ++i)
      if (i < nh && i < cv_eff) sp[(size_t)i * cv.c.cs_tok] = hist[i + 1];
    for (int i = nh; i < cv_eff; ++i) {
      const int ti = i - CVAL;
      if (ti >= 0 && ti < T) sp[(size_t)i * cv.c.cs_tok] = xs[ti * xst];
    }
  };
  if constexpr (CV) {
    if (cslot < 0) return;                       // padding: every workgroup of the sequence leaves
    if (tid < T) {
      // gdn_conv_update_tree's walk: tap j of row t is an ancestor's input (its row) or, past the
      // block's first row, the history from its newest entry back (-1 - index).
      int cur = tid, hp = CST - 1;
#pragma unroll
      for (int j = CW - 2; j >= 0; --j) {
        if (cur >= 0) cur = spar[cur];
        int code;
        if (cur >= 0) code = cur;
        else { code = -1 - (hp < 0 ? 0 : hp); --hp; }
        twin_p[tid * 4 + j] = code;
      }
    }
    float* const wa = cwa; float* const wb = cwb;
    const float ba = cba, bb = cbb;
    unsigned short* const ha = cha; unsigned short* const hb = chb;
    const int cb = cv_cb;
    lds_barrier();                             // twin
    auto conv = [&](const float* wt, float bs, const unsigned short* hist,
                    const unsigned short* xs, int xst, unsigned short* dst) {
      const float h0 = bf2f(hist[0]), h1 = bf2f(hist[1]), h2 = bf2f(hist[2]);
      for (int t = 0; t < T; ++t) {
        float win[CW];
        win[CW - 1] = bf2f(xs[t * xst]);
#pragma unroll
        for (int j = 0; j < CW - 1; ++j) {
          const int code = twin_p[t * 4 + j];
          win[j] = code >= 0 ? bf2f(xs[code * xst]) : (code == -1 ? h0 : (code == -2 ? h1 : h2));
        }
        float acc = bs;
#pragma unroll
        for (int i = 0; i < CW; ++i) acc += wt[i] * win[i];
        dst[(size_t)t * RU_K] = f2bf(cp_silu(acc));
      }
    };
    static_assert(R4D_GDN_CONV_W == 4, "three history entries a window");
    conv(wa, ba, ha, txa_p + tid, RU_THR, (tid < RU_K ? tq : tk) + (tid & (RU_K - 1)));
    if constexpr (!COMPACT) {
#pragma unroll
      for (int i = 0; i < CST; ++i) f_tch[i * RU_THR + tid] = ha[i];
    }
    if (tid < RU_V) {
      conv(wb, bb, hb, txb_p + tid, RU_V, tv + tid);
      cv_rewrite(cb, hb, txb_p + tid, RU_V);
    }
    lds_barrier();
    if constexpr (!COMPACT) {
      if (cvG > 1 && tid == 0)
        arrived = __hip_atomic_fetch_add(cv.c.ctr + (size_t)n * Hg + hk, 1u, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT);
    } else {
      if (cvG > 1) {
        if (tid == 0) {
          arrived = __hip_atomic_fetch_add(cv.c.ctr + (size_t)n * Hg + hk, 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
          tlast = (arrived == (unsigned)(cvG - 1));
          if (tlast)
            __hip_atomic_store(cv.c.ctr + (size_t)n * Hg + hk, 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
        lds_barrier();
      }
      if (cvG == 1 || tlast) cv_rewrite(cv_ca, ha, txa_p + tid, RU_THR);
      lds_barrier();                           // p1 (txa, txb, twin) is now dead; u_lds ready for p2
    }
  }
  // q, k and v: the convolution's LDS rows under CV, the buffers otherwise.
  const unsigned short* qb; const unsigned short* kb; const unsigned short* vb;
  size_t qst, vst;
  if constexpr (CV) { qb = tq; kb = tk; vb = tv; qst = RU_K; vst = RU_V; }
  else {
    qb = q + ((size_t)bos * Hg + hk) * RU_K;
    kb = k + ((size_t)bos * Hg + hk) * RU_K;
    vb = v + ((size_t)bos * H + hv) * RU_V;
    qst = (size_t)Hg * RU_K; vst = (size_t)H * RU_V;
  }

  // ---- the step's tree: l2 partial sums, gates, parents
  const float alog = __expf(a_log_h);
  if (tid < 2 * T) {
    const int ut = tid >> 1, uk0 = (tid & 1) * RU_HK;
    const unsigned short* qp = qb + (size_t)ut * qst + uk0;
    const unsigned short* kp = kb + (size_t)ut * qst + uk0;
    float ssq = 0.0f, ssk = 0.0f;
#pragma unroll
    for (int j = 0; j < RU_HK; j += 8) {
      const uint4 wq = *(const uint4*)(qp + j), wk = *(const uint4*)(kp + j);
      const unsigned short* aq = (const unsigned short*)&wq;
      const unsigned short* ak = (const unsigned short*)&wk;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float fq = bf2f(aq[e]), fk = bf2f(ak[e]);
        ssq += fq * fq; ssk += fk * fk;
      }
    }
    spart[tid * 2] = ssq;
    spart[tid * 2 + 1] = ssk;
  }
  if (tid < T) {
    sg[tid]  = -alog * ru_softplus(sab[tid] + dtb, sp_thr);
    sbt[tid] = 1.0f / (1.0f + __expf(-sab[TM + tid]));
  }
  lds_barrier();
  if (tid < T) {
    const float ssq = spart[tid * 4]     + spart[tid * 4 + 2];
    const float ssk = spart[tid * 4 + 1] + spart[tid * 4 + 3];
    sscl[tid * 2]     = __frsqrt_rn(ssq + 1e-6f) * scale;
    sscl[tid * 2 + 1] = __frsqrt_rn(ssk + 1e-6f);
  }
  // Row t's root path, a lane a row: its rows as a mask (parents come before children, so the
  // mask's bits from the lowest are the path from the root), and the sum of their log decays
  // added from the root down.
  if (tid < T) {
    unsigned int m = 0u;
    for (int c = tid; c >= 0; c = spar[c]) m |= 1u << c;
    float L = 0.0f;
    for (unsigned int b = m; b; b &= b - 1u) L += sg[__builtin_ctz(b)];
    sL[tid]   = L;
    sanc[tid] = m;
  }
  lds_barrier();
  // ---- pair weights: thread (r, j); 1 iter at TM=16, 4 iters at TM=32
  for (int idx = tid; idx < TM * TM; idx += RU_THR) {
    const int r = idx / TM, j = idx & (TM - 1);
    float wkv = 0.0f, wqv = 0.0f;
    if (r < T && j <= r && ((sanc[r] >> j) & 1u)) {
      const unsigned short* kr = kb + (size_t)r * qst;
      const unsigned short* kj = kb + (size_t)j * qst;
      const unsigned short* qr = qb + (size_t)r * qst;
      float dkk = 0.0f, dqk = 0.0f;
#pragma unroll 4
      for (int e = 0; e < RU_K; e += 8) {
        const uint4 a8 = *(const uint4*)(kr + e), b8 = *(const uint4*)(kj + e),
                    c8 = *(const uint4*)(qr + e);
        const unsigned short* pa = (const unsigned short*)&a8;
        const unsigned short* pb = (const unsigned short*)&b8;
        const unsigned short* pc = (const unsigned short*)&c8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float fb_ = bf2f(pb[i]);
          dkk += bf2f(pa[i]) * fb_;
          dqk += bf2f(pc[i]) * fb_;
        }
      }
      const float ksj = sscl[j * 2 + 1];
      if (j < r) {
        const float D = __expf(sL[r] - sL[j]);
        wkv = D * sscl[r * 2 + 1] * ksj * dkk;
        wqv = D * sscl[r * 2] * ksj * dqk;
      } else {
        wqv = sscl[r * 2] * ksj * dqk;
      }
    }
    swk_p[idx] = wkv;
    swq_p[idx] = wqv;
  }
  lds_barrier();

  for (int t = 0; t < T; ++t) {
    const int tok = bos + t;
    unsigned short zr_c = 0;
    if constexpr (COMPACT) {
      // Issue the gate read early so its latency hides behind the dot products and factor stores.
      if (half == 0) zr_c = zg[(size_t)tok * zg_pitch + (size_t)hv * RU_V + row];
    }
    const float g = sg[t], bt = sbt[t];
    const float G = __expf(sL[t]);
    const float vraw = bf2f(vb[(size_t)t * vst + row]);
    // The row's ancestors: the corrections below add only their terms, in the order of the rows,
    // which leaves the sums as they were over every earlier row (the others' weights are zero).
    const unsigned int anc = (unsigned int)__builtin_amdgcn_readfirstlane((int)sanc[t]) & ~(1u << t);
    // The two dot products against the anchor, S0 k and S0 q, in one pass: two independent
    // chains, each summed in its own order as before.
    float u, on = 0.0f;
    {
      const unsigned short* kp = kb + (size_t)t * qst + k0;
      const float ks = sscl[t * 2 + 1];
      float kk[RU_HK];
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) {
        const uint4 wk = *(const uint4*)(kp + j);
        const unsigned short* sk = (const unsigned short*)&wk;
#pragma unroll
        for (int e = 0; e < 8; ++e) kk[j + e] = bf2f(sk[e]) * ks;
      }
      const unsigned short* qp = qb + (size_t)t * qst + k0;
      const float qs = sscl[t * 2];
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < RU_HK; j += 8) {
        const uint4 wq = *(const uint4*)(qp + j);
        const unsigned short* sq = (const unsigned short*)&wq;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          dot += h[j + e] * kk[j + e];
          on += h[j + e] * (bf2f(sq[e]) * qs);
        }
      }
      dot += r4d_xor_lane<1>(dot);
      float ck = 0.0f;
      for (unsigned int b = anc; b; b &= b - 1u) {
        const int j = __builtin_ctz(b);
        ck += swk_p[t * TM + j] * su_p[j * RU_V + row];
      }
      u = (vraw - (G * dot + ck)) * bt;
      su_p[t * RU_V + row] = u;                  // both lanes of the pair: the same value

      // This row's factors, at its row: the sequential kernel's, for the next step's replay.
      ST* f  = fb  + (size_t)t * RU_FSTR;
      ST* f0 = fb0 + (size_t)t * RU_FSTR;
      ST* f2 = fb2 + (size_t)t * RU_FSTR;
      if (RU_FCOPIES == 1 ? (row == 0) : ((row & 31) == 0)) {
#pragma unroll
        for (int j = 0; j < RU_HK; j += 8) {
          float kn[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) kn[e] = kk[j + e];
          ru_store8<0, SDT>(f + RU_FK_OFF(grp) + k0 + j, kn);
          if (dup_f) {
            ru_store8<0, SDT>(f0 + RU_FK_OFF(grp) + k0 + j, kn);
            ru_store8<0, SDT>(f2 + RU_FK_OFF(grp) + k0 + j, kn);
          }
        }
        if (half == 0) {
          f[RU_FGB_OFF(grp)]     = (ST)g;
          f[RU_FGB_OFF(grp) + 1] = (ST)bt;
          if (dup_f) {
            f0[RU_FGB_OFF(grp)]     = (ST)g;
            f0[RU_FGB_OFF(grp) + 1] = (ST)bt;
            f2[RU_FGB_OFF(grp)]     = (ST)g;
            f2[RU_FGB_OFF(grp) + 1] = (ST)bt;
          }
        }
      }
      if (half == 0) {
        f[RU_FV_OFF + row] = (ST)vraw;
        if (dup_f) { f0[RU_FV_OFF + row] = (ST)vraw; f2[RU_FV_OFF + row] = (ST)vraw; }
      }
    }
    {
      on += r4d_xor_lane<1>(on);
      on *= G;
      for (unsigned int b = anc; b; b &= b - 1u) {
        const int j = __builtin_ctz(b);
        on += swq_p[t * TM + j] * su_p[j * RU_V + row];
      }
      on += swq_p[t * TM + t] * u;
    }

    if constexpr (!COMPACT) {
      float sq = (half == 0) ? on * on : 0.0f;
      sq += r4d_xor_lane<16>(sq); sq += r4d_xor_lane<8>(sq); sq += r4d_xor_lane<4>(sq);
      sq += r4d_xor_lane<2>(sq);  sq += r4d_xor_lane<1>(sq);
      if ((threadIdx.x & 31) == 0) swn[t * (RU_THR / 32) + (threadIdx.x >> 5)] = sq;
      if (half == 0) f_son[t * RU_V + row] = on;
    } else {
      float sq = (half == 0) ? on * on : 0.0f;
      sq += r4d_xor_lane<16>(sq); sq += r4d_xor_lane<8>(sq); sq += r4d_xor_lane<4>(sq);
      sq += r4d_xor_lane<2>(sq);  sq += r4d_xor_lane<1>(sq);
      if ((threadIdx.x & 31) == 0) swn[t * (RU_THR / 32) + (threadIdx.x >> 5)] = sq;
      lds_barrier();
      if (half == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < RU_THR / 32; ++i) tot += swn[t * (RU_THR / 32) + i];
        const float sc = __frsqrt_rn(tot * (1.0f / RU_V) + neps);
        on *= sc * nw[row] * ru_act(bf2f(zr_c), nact);
        const unsigned short ob = f2bf(on);
        o[((size_t)tok * H + hv) * RU_V + row] = ob;
        u_lds.p2.sob[t * RU_V + row] = ob;
      }
    }
  }
  if constexpr (!COMPACT) {
    lds_barrier();
    for (int t = 0; t < T; ++t) {
      const int tok = bos + t;
      float tot = 0.0f;
#pragma unroll
      for (int i = 0; i < RU_THR / 32; ++i) tot += swn[t * (RU_THR / 32) + i];
      const float sc = __frsqrt_rn(tot * (1.0f / RU_V) + neps);
      if (half == 0) {
        const unsigned short zr = f_szg[t * RU_V + row];
        float onf = f_son[t * RU_V + row];
        onf *= sc * nw[row] * ru_act(bf2f(zr), nact);
        const unsigned short ob = f2bf(onf);
        o[((size_t)tok * H + hv) * RU_V + row] = ob;
        f_son[t * RU_V + row] = bf2f(ob);
      }
    }
  }
  // The folded out-projection quantiser over the stored bf16: E4M3 (oqm 1), int8 (oqm 2), or
  // had_quant_act_i8g's rotated int8 (oqm 3: the row's 128 values through r4d_fwht_wave<128> in
  // one wave, then amax / 127 and round to nearest-even). A wave takes the rows t = wave (mod 8),
  // a lane four consecutive channels.
  if (oqm) {
    lds_barrier();
    const int wv = __builtin_amdgcn_readfirstlane(tid >> 5), ln = tid & 31;
    for (int t = wv; t < T; t += RU_THR / 32) {
      const int tok = bos + t;
      float rv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        rv[j] = COMPACT ? bf2f(u_lds.p2.sob[t * RU_V + 4 * ln + j])
                        : f_son[t * RU_V + 4 * ln + j];
      if (oqm == 3) r4d_fwht_wave<128>(rv, ln);
      float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
      m = r4d_wave_max(m);
      uint32_t pk = 0;
      float qsc;
      if (oqm == 3) {
        qsc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        const float inv = 1.0f / qsc;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          pk |= ((uint32_t)(int)rintf(fminf(fmaxf(rv[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
      } else {
        const float top = oqm == 2 ? q8_top<true>() : q8_top<false>();
        qsc = m > 0.0f ? m * (1.0f / top) : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t code;
          if (oqm == 2) {
            code = (uint32_t)(int)rintf(fminf(fmaxf(rv[j] * (1.0f / qsc), -127.0f), 127.0f)) & 0xFFu;
          } else {
            const float cvv = fminf(fmaxf(rv[j] * (1.0f / qsc), -448.0f), 448.0f);
            code = (uint32_t)(__builtin_amdgcn_cvt_pk_fp8_f32(cvv, cvv, 0, false) & 0xff);
          }
          pk |= code << (8 * j);
        }
      }
      if (ln == 0) os[(size_t)tok * os_ld + hv] = qsc;
      *(uint32_t*)(oq + (size_t)tok * oq_pitch + (size_t)hv * RU_V + 4 * ln) = pk;
    }
  }
  if constexpr (CV && !COMPACT) {
    // The last arriving reader rewrites the key head's q and k channels.
    if (cvG > 1) {
      if (tid == 0) {
        tlast = arrived == (unsigned)(cvG - 1);
        if (tlast)
          __hip_atomic_store(cv.c.ctr + (size_t)n * Hg + hk, 0u, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
      }
      lds_barrier();
      if (!tlast) return;
    }
    unsigned short ha[CST];
#pragma unroll
    for (int i = 0; i < CST; ++i) ha[i] = f_tch[i * RU_THR + tid];
    cv_rewrite(cv_ca, ha, txa_p + tid, RU_THR);
  }
}

#define RU_TREE_PARAMS                                                                            \
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,                   \
    const unsigned short* __restrict__ v, const void* __restrict__ av,                            \
    const void* __restrict__ bv, long ab_stride, int abf16,                                       \
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,                           \
    typename ru_state<SDT>::T* __restrict__ state, long st_slot, long st_head,                    \
    unsigned short* __restrict__ o, unsigned char* __restrict__ oq, float* __restrict__ os,       \
    long oq_pitch, long os_ld, int oqm,                                                           \
    const int* __restrict__ cu, const int* __restrict__ sidx, long sidx_stride,                   \
    const int* __restrict__ naccept, const unsigned short* __restrict__ zg, long zg_pitch,        \
    const float* __restrict__ nw, float neps, int nact, int H, int Hg, float scale, float sp_thr, \
    const int* __restrict__ par, const int* __restrict__ path, long path_w, const RuConvT cv
#define RU_TREE_ARGS                                                                              \
    q, k, v, av, bv, ab_stride, abf16, A_log, dt_bias, state, st_slot, st_head, o, oq, os,        \
    oq_pitch, os_ld, oqm, cu, sidx, sidx_stride, naccept, zg, zg_pitch, nw, neps, nact, H, Hg,    \
    scale, sp_thr, par, path, path_w, cv

template <int NT, int SDT, int CV = 0, int TM = 16>
__global__ __launch_bounds__(RU_THR)
void r4d_gdn_recurrent_tree_kernel(RU_TREE_PARAMS) {
  r4d_gdn_recurrent_tree_body<NT, SDT, CV, TM>(RU_TREE_ARGS);
}
template <int NT, int SDT, int CV = 0, int TM = 16>
__global__ __launch_bounds__(RU_THR)
void r4dchain_gdn_recurrent_tree(RU_TREE_PARAMS) {
  r4d_chain_wait_vec();
  r4d_gdn_recurrent_tree_body<NT, SDT, CV, TM>(RU_TREE_ARGS);
  r4d_chain_done();
}
#undef RU_TREE_ARGS
#undef RU_TREE_PARAMS

// The tree kernel's launch: the anchor form, with the row norm (z and the norm weight), a step of
// at most RU_TMAX rows a sequence (dispatched at TM=16 for q_max <= 16, TM=32 for 17..32).
// `oq_mode`: 0 none, 1 E4M3, 2 int8, 3 had_quant_act_i8g.
static int ru_tree_launch(
    const void* q, const void* k, const void* v, const void* a, const void* b, long ab_stride,
    int ab_is_bf16, const void* A_log, const void* dt_bias, void* state, long st_slot,
    long st_head, void* o, void* oq, void* os, long oq_pitch, long os_ld, int oq_mode,
    const void* cu, const void* sidx, long sidx_stride, const void* nacc, const void* z,
    long z_pitch, const void* nw, float neps, int nact, int N, int H, int Hg, float scale,
    float thr, int state_fp16, const void* par, const void* path, long path_w, void* stream,
    const RuConvT* cvp = nullptr, int cvk = 0, int q_max = 16) {
  const RuConvT cvz = cvp ? *cvp : RuConvT{};
  if (sidx_stride < 6) return RAD_E_SHAPE;
  if ((long)RU_TMAX * RU_FSTR >= st_head) return RAD_E_SHAPE;
  const int sdt = state_fp16 ? 1 : 0;
  const long flood = (long)N * st_slot * (sdt ? 2 : 4);
  const bool nt = flood <= (long)RU_NT_MB * 1024 * 1024;
  const bool wide = q_max > 16;
  const dim3 grid(N, H, 1), blk(RU_THR);
#define RT_LAUNCH(NTC, SDTC)                                                                      \
  do { if (cvk == 2) RT_LAUNCH_TM(NTC, SDTC, 2); else if (cvk == 1) RT_LAUNCH_TM(NTC, SDTC, 1);   \
       else RT_LAUNCH_TM(NTC, SDTC, 0); } while (0)
#define RT_LAUNCH_TM(NTC, SDTC, CVC)                                                              \
  do { if (wide) RT_LAUNCH3(NTC, SDTC, CVC, 32); else RT_LAUNCH3(NTC, SDTC, CVC, 16); } while (0)
#define RT_LAUNCH3(NTC, SDTC, CVC, TMC)                                                           \
  hipLaunchKernelGGL((g_ru_chain ? &r4dchain_gdn_recurrent_tree<NTC, SDTC, CVC, TMC>              \
                                  : &r4d_gdn_recurrent_tree_kernel<NTC, SDTC, CVC, TMC>),         \
                     grid, blk, 0, (hipStream_t)stream, (const unsigned short*)q,                 \
                     (const unsigned short*)k, (const unsigned short*)v, a, b, ab_stride,         \
                     ab_is_bf16, (const float*)A_log, (const float*)dt_bias,                      \
                     (ru_state<SDTC>::T*)state, st_slot, st_head, (unsigned short*)o,             \
                     (unsigned char*)oq, (float*)os, oq_pitch, os_ld, oq_mode, (const int*)cu,    \
                     (const int*)sidx, sidx_stride, (const int*)nacc, (const unsigned short*)z,   \
                     z_pitch, (const float*)nw, neps, nact, H, Hg, scale, thr, (const int*)par,   \
                     (const int*)path, path_w, cvz)
  if (sdt) { if (nt) RT_LAUNCH(1, 1); else RT_LAUNCH(0, 1); }
  else     { if (nt) RT_LAUNCH(1, 0); else RT_LAUNCH(0, 0); }
#undef RT_LAUNCH
#undef RT_LAUNCH_TM
#undef RT_LAUNCH3
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: r4d_gdn_args.h. Operand enums use an OPD_ prefix because RU_K and RU_V
// are kernel constants.
/* ------------------------------------------------------------------ recurrent update */

enum { OPD_RU_Q = 0, OPD_RU_K, OPD_RU_V, OPD_RU_A, OPD_RU_B, OPD_RU_ALOG, OPD_RU_DTB, OPD_RU_STATE, OPD_RU_SIDX, OPD_RU_NACC, OPD_RU_CU,
       OPD_RU_Z, OPD_RU_NORMW, OPD_RU_O, OPD_RU_OQ, OPD_RU_OS };

/* The op's `state_form`: 1 for anchor, 0 for per_candidate (also the default), -1 for a form this
 * kernel does not implement. The pool behind `state` was sized for the declared form. */
static int ru_state_form(const RadArgs* a) {
    const char* sf = r4d_gets(a, "state_form");
    if (!sf || std::strcmp(sf, "per_candidate") == 0) return 0;
    return std::strcmp(sf, "anchor") == 0 ? 1 : -1;
}

/* `tree`: gdn_recurrent_update_tree, whose two extra operands are the step's parents and the
 * previous step's accepted path. */
static int gdn_recurrent_entry(const RadArgs* a, RadStream s, bool tree) {
    if (gdn_dims_ok() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* q     = r4d_opt(a, OPD_RU_Q);
    const RadTensor* k     = r4d_opt(a, OPD_RU_K);
    const RadTensor* v     = r4d_opt(a, OPD_RU_V);
    const RadTensor* ta    = r4d_opt(a, OPD_RU_A);
    const RadTensor* tb    = r4d_opt(a, OPD_RU_B);
    const RadTensor* alog  = r4d_opt(a, OPD_RU_ALOG);
    const RadTensor* dtb   = r4d_opt(a, OPD_RU_DTB);
    const RadTensor* state = r4d_opt(a, OPD_RU_STATE);
    const RadTensor* sidx  = r4d_opt(a, OPD_RU_SIDX);
    const RadTensor* nacc  = r4d_opt(a, OPD_RU_NACC);
    const RadTensor* cu    = r4d_opt(a, OPD_RU_CU);
    const RadTensor* z     = r4d_opt(a, OPD_RU_Z);
    const RadTensor* nw    = r4d_opt(a, OPD_RU_NORMW);
    const RadTensor* o     = r4d_opt(a, OPD_RU_O);
    const RadTensor* oq    = r4d_opt(a, OPD_RU_OQ);
    const RadTensor* os    = r4d_opt(a, OPD_RU_OS);
    if (!q || !k || !v || !ta || !tb || !alog || !dtb || !state || !sidx || !cu || !o)
        return R4D_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return R4D_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || ta->rank != 2 || tb->rank != 2) return R4D_NO(RAD_E_SHAPE);

    /* N comes from cu (the kernel reads cu[n + 1] for every n in the grid); state_idx is checked
     * against it. */
    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;
    if (sidx->shape[0] != N) return R4D_NO(RAD_E_SHAPE);

    const long long ab_stride = r4d_row_pitch(ta);
    if (ab_stride < 0 || r4d_row_pitch(tb) != ab_stride) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_contig(q) || !r4d_contig(k) || !r4d_contig(v) || !r4d_contig(o))
        return R4D_NO(RAD_E_STRIDE);

    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    if (H == 0 || Hg == 0 || H % Hg) return R4D_NO(RAD_E_SHAPE);

    const int anc = ru_state_form(a);
    if (anc < 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const float scale = (float)r4d_getf(a, "scale", 1.0);
    const float thr   = (float)r4d_getf(a, "softplus_thr", 20.0);
    /* Folded gated norm parameters. */
    const float neps  = (float)r4d_getf(a, "eps", 0.0);
    const int   nact  = r4d_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return R4D_NO(RAD_E_INVAL);
    /* The l2 norm epsilon is compiled in, as in r4d_rad_gdn_conv_prep. */
    if ((float)r4d_getf(a, "l2_eps", 1e-6) != 1e-6f) return R4D_NO(RAD_E_UNSUPPORTED);
    /* State width from the cache's dtype, as in the chunk scan. */
    const int   sfp16 = state->dtype == RAD_F16;
    const int   ab_is_bf16 = (ta->dtype == RAD_BF16) ? 1 : 0;
    if (tb->dtype != ta->dtype) return R4D_NO(RAD_E_DTYPE);
    /* Optional n_head_v must agree with the value tensor. */
    const long long nhv = r4d_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return R4D_NO(RAD_E_SHAPE);

    /* bf16 q/k/v/out/z; f32 or f16 state; fp32 A_log, dt_bias and norm weight. */
    R4D_DT(q, RAD_BF16); R4D_DT(k, RAD_BF16); R4D_DT(v, RAD_BF16); R4D_DT(o, RAD_BF16);
    R4D_DT(z, RAD_BF16);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);
    R4D_DT(alog, RAD_F32); R4D_DT(dtb, RAD_F32); R4D_DT(nw, RAD_F32);

    /* The folded quantiser needs oq and os together, and the fused norm: without it a head's rows
     * may be split across workgroups (VS > 1), and a group amax cannot span workgroups. */
    if ((oq != nullptr) != (os != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (oq) {
        if (!z || !nw) return R4D_NO(RAD_E_UNSUPPORTED);
        if (V != 128) return R4D_NO(RAD_E_SHAPE);
        if (oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
        R4D_DT(os, RAD_F32);
        if (!r4d_contig(oq)) return R4D_NO(RAD_E_STRIDE);
    }

    /* z may be a column view of the fused in-projection (rad_block_gdn_fp8.h): tokens are z_row
     * elements apart, not H*V. */
    const long long z_row = z ? gn_row_pitch(z, H * V) : 0;
    if (z && z_row < 0) return R4D_NO(RAD_E_STRIDE);

    /* Slot and head strides come from the tensor, so a cache with padded slots is served too
     * (see the header); the engine's own state cache is dense ([n_states, H, V, K] per layer). */
    const RuChainScope chain_scope(r4d_geti_or(a, "chain", 0) != 0);
    if (tree) {
        /* The anchor form with the row norm, a step of at most RU_TMAX rows a sequence. */
        const RadTensor* par  = r4d_opt(a, OPD_RU_OS + 1);
        const RadTensor* path = r4d_opt(a, OPD_RU_OS + 2);
        if (anc != 1 || !z || !nw) return R4D_NO(RAD_E_UNSUPPORTED);
        if (K != RU_K || V != RU_V) return R4D_NO(RAD_E_SHAPE);
        const long long ql = r4d_geti_or(a, "q_len", 0);
        if (ql > RU_TMAX) return R4D_NO(RAD_E_UNSUPPORTED);
        const int q_max = (N == 1) ? (int)o->shape[0]
                                   : (int)(ql > 0 ? (o->shape[0] < ql ? o->shape[0] : ql) : o->shape[0]);
        if (par && (par->dtype != RAD_I32 || !r4d_contig(par))) return R4D_NO(RAD_E_DTYPE);
        if (path && (path->dtype != RAD_I32 || path->rank != 2 || path->shape[0] != N ||
                     !r4d_contig(path)))
            return R4D_NO(RAD_E_SHAPE);
        return ru_tree_launch(
            q->data, k->data, v->data, ta->data, tb->data, (long)ab_stride, ab_is_bf16,
            alog->data, dtb->data, state->data, (long)state->stride[0], (long)state->stride[1],
            o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
            oq ? (long)r4d_row_pitch(oq) : 0, os ? (long)r4d_row_pitch(os) : 0,
            oq ? (oq->dtype == RAD_I8 ? 2 : 1) : 0, cu->data, sidx->data, (long)sidx->stride[0],
            nacc ? nacc->data : nullptr, z->data, (long)z_row, nw->data, neps, nact, N, (int)H,
            (int)Hg, scale, thr, sfp16, par ? par->data : nullptr, path ? path->data : nullptr,
            path ? (long)path->shape[1] : 0, s, nullptr, 0, q_max);
    }
    return R4D_RAW(ru_update_launch(
        q->data, k->data, v->data, ta->data, tb->data, (long)ab_stride, ab_is_bf16,
        alog->data, dtb->data, state->data,
        (long)state->stride[0], (long)state->stride[1],
        o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
        oq ? (long)r4d_row_pitch(oq) : 0, os ? (long)r4d_row_pitch(os) : 0,
        cu->data, sidx->data, (long)sidx->stride[0],
        nacc ? nacc->data : nullptr, z ? z->data : nullptr, (long)z_row,
        nw ? nw->data : nullptr,
        neps, nact, N, (int)H, (int)Hg, (int)K, (int)V, scale, thr, sfp16, s,
        oq && oq->dtype == RAD_I8 ? 1 : 0, anc != 0));
}

extern "C" int r4d_rad_gdn_recurrent_update(const RadArgs* a, RadStream s) {
    return gdn_recurrent_entry(a, s, false);
}

extern "C" int r4d_rad_gdn_recurrent_update_tree(const RadArgs* a, RadStream s) {
    return gdn_recurrent_entry(a, s, true);
}


/* ------------------------------------------------------------------ conv + recurrent update */

/* gdn_conv_update's inputs, then gdn_recurrent_update's minus q, k and v (never materialised).
 * Inputs first, outputs last (docs/OPS.md). */
enum { OPD_CR_X = 0, OPD_CR_CW, OPD_CR_CB, OPD_CR_CSTATE, OPD_CR_CIDX, OPD_CR_A, OPD_CR_B,
       OPD_CR_ALOG, OPD_CR_DTB, OPD_CR_STATE, OPD_CR_SIDX, OPD_CR_NACC, OPD_CR_CU, OPD_CR_Z,
       OPD_CR_NORMW, OPD_CR_O, OPD_CR_OQ, OPD_CR_OS };

/* `had`: gdn_conv_recurrent_update_had, whose codes are had_quant_act_i8g's over `o` (required). */
static int gdn_conv_recurrent_entry(const RadArgs* a, RadStream s, bool had) {
    if (gdn_dims_ok() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* x     = r4d_opt(a, OPD_CR_X);
    const RadTensor* cw    = r4d_opt(a, OPD_CR_CW);
    const RadTensor* cb    = r4d_opt(a, OPD_CR_CB);
    const RadTensor* cst   = r4d_opt(a, OPD_CR_CSTATE);
    const RadTensor* cidx  = r4d_opt(a, OPD_CR_CIDX);
    const RadTensor* ta    = r4d_opt(a, OPD_CR_A);
    const RadTensor* tb    = r4d_opt(a, OPD_CR_B);
    const RadTensor* alog  = r4d_opt(a, OPD_CR_ALOG);
    const RadTensor* dtb   = r4d_opt(a, OPD_CR_DTB);
    const RadTensor* state = r4d_opt(a, OPD_CR_STATE);
    const RadTensor* sidx  = r4d_opt(a, OPD_CR_SIDX);
    const RadTensor* nacc  = r4d_opt(a, OPD_CR_NACC);
    const RadTensor* cu    = r4d_opt(a, OPD_CR_CU);
    const RadTensor* z     = r4d_opt(a, OPD_CR_Z);
    const RadTensor* nw    = r4d_opt(a, OPD_CR_NORMW);
    const RadTensor* o     = r4d_opt(a, OPD_CR_O);
    const RadTensor* oq    = r4d_opt(a, OPD_CR_OQ);
    const RadTensor* os    = r4d_opt(a, OPD_CR_OS);
    /* The row norm is required: the fold is the decode shape, one workgroup per (sequence, value
     * head). */
    if (!x || !cw || !cst || !cidx || !ta || !tb || !alog || !dtb || !state || !sidx || !cu ||
        !z || !nw || !o)
        return R4D_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (had && (!oq || oq->dtype != RAD_I8)) return R4D_NO(RAD_E_INVAL);
    if (x->rank != 2 || cst->rank != 3 || o->rank != 3 || ta->rank != 2 || tb->rank != 2)
        return R4D_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || cidx->rank < 1) return R4D_NO(RAD_E_SHAPE);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;
    if (sidx->shape[0] != N) return R4D_NO(RAD_E_SHAPE);

    /* Head geometry from o ([tokens, H, V]) and x ([q | k | v] columns, 2 Hg K + H V wide). */
    const long long T  = o->shape[0];
    const long long H  = o->shape[1];
    const long long V  = o->shape[2];
    const long long K  = r4d_geti_or(a, "head_k", 0);
    if (K != RU_K || V != RU_V || r4d_geti_or(a, "head_v", 0) != RU_V) return R4D_NO(RAD_E_SHAPE);
    if (x->shape[0] != T) return R4D_NO(RAD_E_SHAPE);
    const long long conv_dim = x->shape[1];
    if (H <= 0 || conv_dim <= H * V || (conv_dim - H * V) % (2 * K)) return R4D_NO(RAD_E_SHAPE);
    const long long Hg = (conv_dim - H * V) / (2 * K);
    if (H % Hg) return R4D_NO(RAD_E_SHAPE);
    const long long nhv = r4d_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return R4D_NO(RAD_E_SHAPE);
    if ((long long)N * Hg > (long long)kMaxConvCtr) return R4D_NO(RAD_E_SHAPE);

    const long long xpitch = r4d_row_pitch(x);
    if (xpitch < 0) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_contig(cw) || !r4d_contig(o)) return R4D_NO(RAD_E_STRIDE);
    const long long ab_stride = r4d_row_pitch(ta);
    if (ab_stride < 0 || r4d_row_pitch(tb) != ab_stride) return R4D_NO(RAD_E_STRIDE);

    R4D_DT(x, RAD_BF16); R4D_DT(cb, RAD_BF16); R4D_DT(cst, RAD_BF16);
    R4D_DT(ta, RAD_BF16); R4D_DT(tb, RAD_BF16); R4D_DT(o, RAD_BF16); R4D_DT(z, RAD_BF16);
    R4D_DT(alog, RAD_F32); R4D_DT(dtb, RAD_F32); R4D_DT(nw, RAD_F32);
    if (cw->dtype != RAD_BF16 && cw->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);
    if (oq) {
        if (oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
        R4D_DT(os, RAD_F32);
        if (!r4d_contig(oq)) return R4D_NO(RAD_E_STRIDE);
    }

    /* The window as in gdn_conv_update: max_query_len = state_len_max - (width - 2), and it must
     * fit RU_CVT, since the fold holds the tokens in registers. */
    if (r4d_geti_or(a, "conv_width", 0) != R4D_GDN_CONV_W) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long mql = cst->shape[2] - (R4D_GDN_CONV_W - 2);
    if (mql < 1) return R4D_NO(RAD_E_SHAPE);
    if (mql > RU_CVT) return R4D_NO(RAD_E_UNSUPPORTED);

    /* The recurrent half's checks, as in r4d_rad_gdn_recurrent_update. */
    const int anc = ru_state_form(a);
    if (anc < 0) return R4D_NO(RAD_E_UNSUPPORTED);
    const float scale = (float)r4d_getf(a, "scale", 1.0);
    const float thr   = (float)r4d_getf(a, "softplus_thr", 20.0);
    const float neps  = (float)r4d_getf(a, "eps", 0.0);
    const int   nact  = r4d_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return R4D_NO(RAD_E_INVAL);
    if ((float)r4d_getf(a, "l2_eps", 1e-6) != 1e-6f) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long z_row = gn_row_pitch(z, H * V);
    if (z_row < 0) return R4D_NO(RAD_E_STRIDE);

    RuConv cv{};
    cv.x = (const unsigned short*)x->data;  cv.xpitch = (long)xpitch;
    cv.w = cw->data; cv.b = cb ? (const unsigned short*)cb->data : nullptr;
    cv.cs = (unsigned short*)cst->data;
    cv.cs_seq = (long)cst->stride[0]; cv.cs_dim = (long)cst->stride[1];
    cv.cs_tok = (long)cst->stride[2];
    cv.cidx = (const int*)cidx->data; cv.ci_stride = (long)cidx->stride[0];
    cv.ctr = ru_conv_ctr(s, o->data);
    if (!cv.ctr) return R4D_NO(RAD_E_NOMEM);

    const RuChainScope chain_scope(r4d_geti_or(a, "chain", 0) != 0);
    return ru_conv_recurrent_launch(
        cv, ta->data, tb->data, (long)ab_stride, alog->data, dtb->data, state->data,
        (long)state->stride[0], (long)state->stride[1], o->data, oq ? oq->data : nullptr,
        os ? os->data : nullptr, oq ? (long)r4d_row_pitch(oq) : 0,
        os ? (long)r4d_row_pitch(os) : 0, cu->data, sidx->data, (long)sidx->stride[0],
        nacc ? nacc->data : nullptr, z->data, (long)z_row, nw->data, neps, nact, N, (int)H,
        (int)Hg, scale, thr, state->dtype == RAD_F16 ? 1 : 0, s,
        had ? 2 : oq && oq->dtype == RAD_I8 ? 1 : 0, anc != 0, cw->dtype == RAD_F32);
}

extern "C" int r4d_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream s) {
    return gdn_conv_recurrent_entry(a, s, false);
}

/* gdn_conv_recurrent_update_tree and its `_had` form: gdn_conv_update_tree, gdn_recurrent_update_tree
 * and (had) had_quant_act_i8g as one launch. gdn_conv_recurrent_update's operands, then the step's
 * parents and the previous step's accepted path. Anchor state, up to RU_TMAX rows a sequence. */
static int gdn_conv_recurrent_tree_entry(const RadArgs* a, RadStream s, bool had) {
    if (gdn_dims_ok() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* x     = r4d_opt(a, OPD_CR_X);
    const RadTensor* cw    = r4d_opt(a, OPD_CR_CW);
    const RadTensor* cb    = r4d_opt(a, OPD_CR_CB);
    const RadTensor* cst   = r4d_opt(a, OPD_CR_CSTATE);
    const RadTensor* cidx  = r4d_opt(a, OPD_CR_CIDX);
    const RadTensor* ta    = r4d_opt(a, OPD_CR_A);
    const RadTensor* tb    = r4d_opt(a, OPD_CR_B);
    const RadTensor* alog  = r4d_opt(a, OPD_CR_ALOG);
    const RadTensor* dtb   = r4d_opt(a, OPD_CR_DTB);
    const RadTensor* state = r4d_opt(a, OPD_CR_STATE);
    const RadTensor* sidx  = r4d_opt(a, OPD_CR_SIDX);
    const RadTensor* nacc  = r4d_opt(a, OPD_CR_NACC);
    const RadTensor* cu    = r4d_opt(a, OPD_CR_CU);
    const RadTensor* z     = r4d_opt(a, OPD_CR_Z);
    const RadTensor* nw    = r4d_opt(a, OPD_CR_NORMW);
    const RadTensor* o     = r4d_opt(a, OPD_CR_O);
    const RadTensor* oq    = r4d_opt(a, OPD_CR_OQ);
    const RadTensor* os    = r4d_opt(a, OPD_CR_OS);
    const RadTensor* par   = r4d_opt(a, OPD_CR_OS + 1);
    const RadTensor* path  = r4d_opt(a, OPD_CR_OS + 2);
    if (!x || !cw || !cst || !cidx || !ta || !tb || !alog || !dtb || !state || !sidx || !cu ||
        !z || !nw || !o)
        return R4D_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (had && (!oq || oq->dtype != RAD_I8)) return R4D_NO(RAD_E_INVAL);
    if (x->rank != 2 || cst->rank != 3 || o->rank != 3 || ta->rank != 2 || tb->rank != 2)
        return R4D_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || cidx->rank < 1) return R4D_NO(RAD_E_SHAPE);
    const long long ql = r4d_geti_or(a, "q_len", 0);
    if (ql > RU_TMAX) return R4D_NO(RAD_E_UNSUPPORTED);
    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;
    const int q_max = (N == 1) ? (int)o->shape[0]
                               : (int)(ql > 0 ? (o->shape[0] < ql ? o->shape[0] : ql) : o->shape[0]);
    if (sidx->shape[0] != N) return R4D_NO(RAD_E_SHAPE);
    if (par && (par->dtype != RAD_I32 || !r4d_contig(par))) return R4D_NO(RAD_E_DTYPE);
    if (path && (path->dtype != RAD_I32 || path->rank != 2 || path->shape[0] != N ||
                 !r4d_contig(path)))
        return R4D_NO(RAD_E_SHAPE);

    const long long T  = o->shape[0];
    const long long H  = o->shape[1];
    const long long V  = o->shape[2];
    const long long K  = r4d_geti_or(a, "head_k", 0);
    if (K != RU_K || V != RU_V || r4d_geti_or(a, "head_v", 0) != RU_V) return R4D_NO(RAD_E_SHAPE);
    if (x->shape[0] != T) return R4D_NO(RAD_E_SHAPE);
    const long long conv_dim = x->shape[1];
    if (H <= 0 || conv_dim <= H * V || (conv_dim - H * V) % (2 * K)) return R4D_NO(RAD_E_SHAPE);
    const long long Hg = (conv_dim - H * V) / (2 * K);
    if (H % Hg) return R4D_NO(RAD_E_SHAPE);
    const long long nhv = r4d_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return R4D_NO(RAD_E_SHAPE);
    if ((long long)N * Hg > (long long)kMaxConvCtr) return R4D_NO(RAD_E_SHAPE);

    const long long xpitch = r4d_row_pitch(x);
    if (xpitch < 0) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_contig(cw) || !r4d_contig(o)) return R4D_NO(RAD_E_STRIDE);
    const long long ab_stride = r4d_row_pitch(ta);
    if (ab_stride < 0 || r4d_row_pitch(tb) != ab_stride) return R4D_NO(RAD_E_STRIDE);

    R4D_DT(x, RAD_BF16); R4D_DT(cb, RAD_BF16); R4D_DT(cst, RAD_BF16);
    R4D_DT(ta, RAD_BF16); R4D_DT(tb, RAD_BF16); R4D_DT(o, RAD_BF16); R4D_DT(z, RAD_BF16);
    R4D_DT(alog, RAD_F32); R4D_DT(dtb, RAD_F32); R4D_DT(nw, RAD_F32);
    if (cw->dtype != RAD_BF16 && cw->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (state->dtype != RAD_F32 && state->dtype != RAD_F16) return R4D_NO(RAD_E_DTYPE);
    if (oq) {
        if (oq->dtype != RAD_F8E4M3 && oq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
        R4D_DT(os, RAD_F32);
        if (!r4d_contig(oq)) return R4D_NO(RAD_E_STRIDE);
    }

    /* The window as in gdn_conv_update: max_query_len = state_len_max - (width - 2). */
    if (r4d_geti_or(a, "conv_width", 0) != R4D_GDN_CONV_W) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long state_len_max = cst->shape[2];
    const long long mql = state_len_max - (R4D_GDN_CONV_W - 2);
    if (mql < 1) return R4D_NO(RAD_E_SHAPE);

    if (ru_state_form(a) <= 0) return R4D_NO(RAD_E_UNSUPPORTED);   /* the anchor form only */
    const float scale = (float)r4d_getf(a, "scale", 1.0);
    const float thr   = (float)r4d_getf(a, "softplus_thr", 20.0);
    const float neps  = (float)r4d_getf(a, "eps", 0.0);
    const int   nact  = r4d_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return R4D_NO(RAD_E_INVAL);
    if ((float)r4d_getf(a, "l2_eps", 1e-6) != 1e-6f) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long z_row = gn_row_pitch(z, H * V);
    if (z_row < 0) return R4D_NO(RAD_E_STRIDE);

    RuConvT cv{};
    cv.c.x = (const unsigned short*)x->data;  cv.c.xpitch = (long)xpitch;
    cv.c.w = cw->data; cv.c.b = cb ? (const unsigned short*)cb->data : nullptr;
    cv.c.cs = (unsigned short*)cst->data;
    cv.c.cs_seq = (long)cst->stride[0]; cv.c.cs_dim = (long)cst->stride[1];
    cv.c.cs_tok = (long)cst->stride[2];
    cv.c.cidx = (const int*)cidx->data; cv.c.ci_stride = (long)cidx->stride[0];
    cv.c.ctr = ru_conv_ctr(s, o->data);
    if (!cv.c.ctr) return R4D_NO(RAD_E_NOMEM);
    cv.state_len_max = (int)state_len_max;
    cv.maxq = (int)mql;

    const RuChainScope chain_scope(r4d_geti_or(a, "chain", 0) != 0);
    return ru_tree_launch(
        nullptr, nullptr, nullptr, ta->data, tb->data, (long)ab_stride, 1, alog->data, dtb->data,
        state->data, (long)state->stride[0], (long)state->stride[1], o->data,
        oq ? oq->data : nullptr, os ? os->data : nullptr, oq ? (long)r4d_row_pitch(oq) : 0,
        os ? (long)r4d_row_pitch(os) : 0, had ? 3 : oq ? (oq->dtype == RAD_I8 ? 2 : 1) : 0,
        cu->data, sidx->data, (long)sidx->stride[0], nacc ? nacc->data : nullptr, z->data,
        (long)z_row, nw->data, neps, nact, N, (int)H, (int)Hg, scale, thr,
        state->dtype == RAD_F16 ? 1 : 0, par ? par->data : nullptr, path ? path->data : nullptr,
        path ? (long)path->shape[1] : 0, s, &cv, cw->dtype == RAD_F32 ? 2 : 1, q_max);
}

extern "C" int r4d_rad_gdn_conv_recurrent_update_tree(const RadArgs* a, RadStream s) {
    return gdn_conv_recurrent_tree_entry(a, s, false);
}

extern "C" int r4d_rad_gdn_conv_recurrent_update_had_tree(const RadArgs* a, RadStream s) {
    return gdn_conv_recurrent_tree_entry(a, s, true);
}

extern "C" int r4d_rad_gdn_conv_recurrent_update_had(const RadArgs* a, RadStream s) {
    return gdn_conv_recurrent_entry(a, s, true);
}
