# Kernel convergence: radium's kernels level with upstream Radiance's

Started 2026-11-29, after the decision to keep radium and remove its inconsequential differences
from upstream. Goal: borrow upstream's performance improvements into radium's kernels, add the
kernels radium lacks, and list every functional difference that remains.

## 1. Where upstream's lead actually is (int8, Qwen3.5-4B, the same container in both engines)

Upstream 2.3.0 decodes this container at 131.3 tok/s and radium at 121.0 (7.62 against 8.26 ms a
step). A per-op profile of both (`results/profile-*-int8-decode.log`, read with
`../qwen35-quant/prof_sum.py`) says it is **not the GEMM kernels**:

| op, per call | upstream | radium |
|---|---|---|
| gate_up GEMM (int8, 18432 x 2560) | 83.2 us | 81.4 us |
| down GEMM | 45.4 us | 44.8 us |
| delta-net input GEMM | 59.3 us | 59.2 us |
| vocabulary head | 1032 us | 1032 us |

The difference is the launch path. Upstream's log says `chained launches: on -- the model's plugin
measured a gain with them; their packets take no acquire from the packet processor`; radium's says
`off`. A decode step issues about 320 kernels, and 0.64 ms over 320 launches is 2 us a launch.

What upstream changed since the split (`core/engine_bringup.cpp`, its comment at the chain
decision): chaining used to pay only under a speculative drafter. Its kernels since got chained
forms, a plugin can ask for chaining with and without a drafter (`RAD_CHAIN_ALWAYS`; the Qwen3.5
plugins do), and where every chaining row acquires in the kernel the packets skip the packet
processor's acquire. Upstream cites Qwen3.8-27B's IQ8R step going from 32.1 to 22.0 ms on two cards.

Two things ruled out by measurement on radium (test builds, not committed):

| radium, int8 decode, tok/s at 1 / 4 / 8 streams | |
|---|---|
| as it is | 121.0 / 112.4 / 101.6 |
| chaining forced on for plain decode (its existing mechanism) | 121.9 / 113.1 / 101.5 |
| the delta net's a\|b projection off its second lane | 119.6 / 110.7 / 100.0 |
| both | 121.1 / 111.9 / 100.6 |

So radium's own chaining does nothing for plain decode (its kernels lack the chained forms), and
the second lane is a small win, not a cost. The a|b projection's 31.8 us in radium's profile
against 7.2 us in upstream's is an artifact of profiling a laned op, not a real difference.

**The port, then, is upstream's chained-launch path**: the interface (`RadArchProbe::chain_pays` as
an enum, the rows' chain function saying whether a row acquires in the kernel), the device layer's
no-acquire packets, the kernels' chained forms, and the plugins asking for it. The kernel inventory
(in progress) lists the pieces.

## 2. Prefill, IQR-V4, IQ8R-256

Not profiled yet. Measured end to end in `../qwen35-quant/RESULTS.md`: upstream is 25-28% ahead at
512 prompt tokens and 8% at 2048 on both integer formats, and serves IQ8R with one scale a 256,
which radium has no kernel for.

## Functional differences noted so far

- Radium does not chain plain decode; upstream does where the plugin asks.
- Radium has no IQ8R-256 kernels, quantisers or declarations.
- Radium's GGUF kernels serve q4_K and iq4_xs and are faster than upstream's GGUF kernels on most
  shapes; upstream's keep a row's bits the same at every row count, radium's do not.
