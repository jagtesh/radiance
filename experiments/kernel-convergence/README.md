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

## 2. Prefill: the gap is radium's turn snapshot, not a kernel

Upstream's "25-28% faster at 512 prompt tokens, 8% at 2048" is a constant per request. A request's
time fits `fixed + per-token x tokens` (`../qwen35-quant/fixed_cost.py`), and the per-token part is
the same in both engines:

| int8, same container | per token | fixed |
|---|---|---|
| upstream 2.3.0 | 54.5 us | 5.6 ms |
| radium | 54.5 us | 13.9-15.0 ms |
| radium, `--checkpoint-turn-ring 0` | 53.9 us | **4.3 ms** |
| radium, `--loop-guard off` | 54.2 us | 13.8 ms |

The 9.6 ms is the turn snapshot. Every prompt takes a linear-state snapshot a block short of its
end, so the conversation's next turn can resume there; radium then runs the prompt's tail as a step
of its own. Upstream has the same snapshot (`prefill-tail-snapshot`, on by default) and added a way
for a model's plugin to take it inside the last chunk, with no extra step (its interface additions
`ckpt_snap_ok`, `RadBatch.ckpt_cut`, `rad_ckpt_snap`), at about 1.3 ms.

Two ways to get the time back, noted for when this is picked up:

1. **Upstream's way**: the snapshot inside the last chunk. An interface and plugin change.
2. **The owner's suggestion (2026-11-29)**: take radium's per-prompt snapshot **in the background**,
   without stalling the kernel or the pipeline for the request or for a following one. The reply's
   first token does not need the snapshot; only the conversation's next turn does. Keep this as an
   option, provided the snapshot path survives the convergence with upstream's code.

## 3. IQR-V4, IQ8R-256

IQR-V4 decode is 5.49 ms a step in radium against 5.04 upstream; besides the launch path, upstream
changed the IQR kernels (a 16-row reduction, a cheaper trellis decode, token tiles to 64 rows).
Upstream serves IQ8R with one scale a 256, which radium has no kernel for: the one real prefill
kernel gain (50.0 against 54.5 us a token). The inventory and port order are in
`docs/KERNEL_CONVERGENCE.md`.

## 4. The chained-launch fixes: tried, and not a quick cherry-pick

Upstream's `8f2e511f` fixes two latent bugs that the packet processor's acquire hides by timing,
both of which apply to radium, which chains under its drafters: a stale scalar read behind a
chained wait (1 launch in 1800 in upstream's probe, with the acquire on), and kernel arguments not
flushed to the card before the doorbell (a chained launch can then wait for good). A trial
cherry-pick applied `core/device/aql.cpp`, `aql.h` and `libr4d/r4d_chain.h` cleanly and conflicted
in `core/device/aql_blit.hip` and `tests/device_test.cpp`; `core/device/chain_kernel.h` does not
exist in radium. Backed out: it is device-layer code with a hang risk and wants its tests and a
careful run on the card, not a rushed merge. First port on the list.

## Functional differences noted so far

- Radium does not chain plain decode; upstream does where the plugin asks.
- Radium takes the turn snapshot as an extra step (9.6 ms a prompt on the 4B); upstream takes it
  inside the last chunk.
- Radium's chained wait lacks the scalar-cache invalidate and the pre-doorbell flush (`8f2e511f`).
- Radium has no IQ8R-256 kernels, quantisers or declarations.
- Radium's GGUF kernels serve q4_K and iq4_xs and are faster than upstream's GGUF kernels on most
  shapes; upstream's keep a row's bits the same at every row count, radium's do not.
