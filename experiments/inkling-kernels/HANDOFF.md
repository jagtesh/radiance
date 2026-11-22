# Inkling 2 Mini on the R9700: where the speed work stands (2026-11-22)

For whoever picks this up next. Read `docs/R9700.md` and `libr4d/isa/README.md` first, then
the "Inkling fixed cost a step" entry in `TASKS.md`, which has the full history.

## The target and how it is judged

- The goal is tokens a second **at temperature 1**, the served default. Greedy is only the
  byte-identity check. A greedy gain does not carry over one for one: temperature 1 lands 2.26
  tokens a step against 3.1.
- The user asked for 10% over the start of the stretch. At temperature 1 the like-for-like
  start is 18.22 ms a step (124.0 tok/s); 10% is 16.40 ms.
- The drafter's training is the user's. On 2026-11-22 they raised lower precision (INT4) for
  work whose result cannot change the output; the drafter is the clear case (below). Ask before
  starting it.

## Where it stands

Eight prompts, 256 tokens, same bytes at every step of the way.

| | temperature 1, seeds 1-3 | greedy |
|---|---|---|
| start of this stretch (after the card's reset) | 18.22 ms, 124.0 tok/s | 19.70 ms, 157.3 |
| now, hand-started worker | 16.64-16.73 ms, 135.0-135.7 | 18.05 ms, 171.7 |
| now, the managed worker | 16.66 ms, 135.6 | 18.12 ms, 171.0 |

That is 8.5% of step time at temperature 1; 1.6% short of the 10%.

Everything that won is committed and on by default; production (`build/`) is at HEAD and the
managed Inkling worker was restarted on it. Nothing experimental is left switched off that
measured faster.

## What is in

Visit structure (`arch/inkling2loop/inkling2loop.cpp`, `RADIANCE_INKLING_FUSE` bits,
`RADIANCE_INKLING_LANES`):

- a verify pass of up to 16 rows on one queue, independent launches issued adjacent;
- the paired clip, the attention's gate and quantiser in its epilogue, the residual inside the
  convolution, the MLP site through `inkling_front`, the key/value clip + norm + store as one
  launch, the feedback controllers a stage across the attention's sites.

The routed experts (`libr4d/r4d_moe_mxfp4.hip`), which is where the temperature-1 gain came
from:

- `moe_mxfp4_expert_direct_kernel`: lanes load their own WMMA fragments, no LDS tile and no
  barrier in the K loop (verify pass 14.69 to 14.44 ms);
- in the staged kernel (still used above 64 routed rows): LDS-only barriers, the row pitches in
  registers, the activation scales read once a 128 of K.

## The model of the machine that turned out to be right

- A verify pass at temperature 1 is 14.4 ms of a 16.7 ms step; the experts are 8.2 ms of it,
  the draft pass 2.16 ms, the verify LM head 0.77 ms.
- At few rows a kernel whose blocks all fit on the card is bound by its **instruction count**
  (ten waves share a SIMD), not by bytes and not by loads in flight. At many rows it is bytes
  over about 600 GB/s. One-token experts ran at half the bandwidth.
- What paid: removing LDS staging and barriers, `global_inv` (from `__syncthreads`), scalar
  loads from the argument block inside loops, LDS loads repeated in an inner loop.
- What did not, each measured: fewer or more split-K workgroups, wider K stages, deeper
  prefetch rings (register pressure), a compact grid over touched experts, taking a table off
  global memory with ALU work, hoisting divisions the compiler already hoisted, a grouped
  projection launch, pairing independent launches, the fused sigmoid router, sink-first order.
- A launch removed only pays where it shortens the dependency chain or the work.

## How to measure (scratchpad scripts are gone with the session; recreate them)

- Hand-start a worker on a spare port with the served config, stop the managed Inkling worker
  first (`curl -X POST 'localhost:8000/manager/stop?model=radiance-inkling-2-mini'`).
- Eight fixed prompts through `/completion` with `temperature`, `seed`, `cache_prompt=false`,
  `draft_ngram_tokens=0`; read `engine_steps_decode_total`, `engine_step_seconds_decode_total`,
  `draft_tokens_total`, `draft_accepted_total` from `/metrics`; hash each completion. The same
  seeds give the same bytes when the arithmetic is unchanged.
- For changes under 1%: `RADIANCE_AQL_STAMP=10 RADIANCE_AQL_STAMP_OUT=file.csv`, one seed, and
  take the mean wall time of the stamped verify passes (the passes with over 1,000 records). It
  repeats to about 0.2%; tok/s does not resolve this.
- The card must be idle: Krea2 jobs beside a run changed step times by 10 to 60%.
- Device assembly: the build's compile line for the `.hip` with `--cuda-device-only -S`.

## Next, in the order I would take them

1. **The drafter's bytes** (needs the user's go-ahead). The draft pass reads the whole bf16
   drafter (636 MB, 1.05 ms) and the 461 MB output table (0.77 ms) every step. At 8 bits the
   drafter's weights would save about 0.5 ms, at 4 bits about 0.8 ms, a 4-bit copy of the table
   for drafting another 0.4 ms: up to 6% of a step, against whatever accepted drafts it costs.
   `gemm_fp8a16_nt_m1` already reads fp8 weights against bf16 rows at M <= 8.
2. **The unstaged form for the projections**: written and byte-identical
   (`m2d-direct1.patch` here), but 0.5% slower than the staged kernel. Its exponent and meta
   bytes are eight separate byte loads a 128 of K a lane; try them as two loads, and check its
   register count against the 12-wave budget before giving up on it.
3. **The draft tree's 28 small launches** are not chained (about 275 us a step, mostly gaps):
   chained forms or one kernel a depth, about 0.15 ms.
4. **The routing histogram's copy**: a launch no op owns, ordered on both sides, once a visit.
5. INT4 for the target is not a candidate (it changes the served numbers); see
   `docs/R9700.md` for where INT4 could pay.

## Traps

- Do not kill a worker whose kernels spin on the card and start another: it can leave the card
  unable to schedule anything, and only the host can reset it. One run, a watchdog, stop at the
  first hang. The chained lane join (`chain-join.patch`) is what did this.
- Two lanes with joins fall into a slow mode (about 40 us a join) that is not understood; do
  not bring two-lane work back for short passes before it is.
- An op issued with fewer operands than its schema lists is opaque to the overlap analysis;
  pad with `RAD_NONE`.
- `tests/r4d_emu/test_moemx.cpp` names the kernel each M2 case must run; a new expert form has
  to be named there.
- Pre-existing failures in `ctest -L fast`, not from this work: `shipped_plugins_test`,
  `avx_check`, `avx_check_general`, `manager_cargo_test` (config defaults reference), and
  `r4d_emu_mla` / `halo_emu_paged` timing out under `-j4`.
