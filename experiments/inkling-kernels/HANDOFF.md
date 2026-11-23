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

## INT4, measured on 2026-11-23

The user asked for 4-bit matrix ops on 4-bit data, experts and drafter.

- **The op.** `v_wmma_i32_16x16x32_iu4` sustains 633 TOP/s, twice the 8-bit ops (`isa/wmmapeak`,
  `docs/R9700.md`). Both operands must be 4-bit integers.
- **Experts, speed only** (`moe-int4-speed.patch`: the unstaged kernel reading the stored nibbles
  as integers and a 4-bit activation, one WMMA a 32 of K, no unpack; its numbers are not the
  model's). `bench.cpp moe`, microseconds, current kernel against int4:

  | rows | gate_up (K 2304) | down (K 1152) |
  |---|---|---|
  | 4 | 171 / 169 | 95.5 / 83 |
  | 8 | 353 / 330 | 219 / 193 |

  6 to 13%, not 2x: the weights' bytes bind (8 rows of gate_up is 170 MB, 283 us at 600 GB/s) and
  they are the same size. The first cut was slower (89 against 55 us a token): with so little
  arithmetic the compiler's `s_wait_loadcnt 0` at the top of the loop made every 128 of K a full
  memory round trip; 256 of K an iteration fixed it. Worth about 0.5 to 1 ms of a step at best,
  for requantised expert weights and 4-bit activations whose accuracy nobody has measured.
- **Drafter, accuracy only** (`draft_quant_sim.py` rounds the drafter's weights in a copy of the
  archive to the values a format would hold, storage unchanged; `measure_steps.py`, eight prompts,
  256 tokens, temperature 1 at seeds 1-3, 6,144 tokens a row):

  | drafter weights | relative rms error | tokens a step | accepted |
  |---|---|---|---|
  | bf16 as shipped | 0 | 2.069 | 28.6% |
  | 8-bit float | 0.027 | 2.066 | 28.7% |
  | 4-bit float, blocks of 32 (MXFP4) | 0.119 | 2.055 | 28.3% |
  | 4-bit integer, blocks of 32 (MXINT4) | 0.141 | 2.121 | 29.4% |
  | MXINT4, fold table and recurrent projection too | 0.142 | 2.051 | 29.1% |

  All within run-to-run noise (a different drafter changes the verify batches, so the text
  diverges and rows are compared statistically). Plain round-to-nearest, no calibration. The
  drafter's 27 projection matrices are 524 MB of the 636; at 4 bits they are 131 MB plus scales.
- **Drafter, int4 activations too** (`draft-a4-sim.patch`: container meta
  `radiance.draft.sim_a4=32` rounds the input of every drafter projection to block-scaled
  integers -7..7 through a `cast` with `sim_int4`; not in the tree). Same prompts, tokens a step
  at temperature 1 / greedy:

  | drafter | temperature 1 | greedy |
  |---|---|---|
  | as shipped | 2.069 | 3.507 |
  | int4 activations | 2.071 | 3.513 |
  | int4 weights (all tables) | 2.051 | 3.531 |
  | int4 weights and activations | 1.986 | 3.287 |

  Either alone costs nothing; together about 4 to 6% of tokens a step. Answers do not change:
  `benchmarks/usecase-bench` passes 26 of 26 at temperature 0 and 1 in every configuration, as
  it must, since the target verifies every proposal.
- `benchmarks/usecase-bench/usecase_bench.py` scores outcomes (qa, code, tools, an agent
  conversation, copy, prefill, prose) on any OpenAI-compatible endpoint. Shipped Inkling: 26 of
  26 at both temperatures. It is the test for INT4 in the target, where answers can change.
- With two Inklings, Swift and Krea2 loaded, a cold 11K-token prompt failed: "the KV pool
  cannot hold 10496 tokens and nothing else is left to preempt". Stop the production Inkling
  for such a test.
- **Drafter on real int4** (in the tree: `gemm_int4` in `r4d_inkling.hip`, selected by the
  container meta `radiance.draft.int4=1`; `draft_int4_pack.py` writes the 27 projections as
  packed nibbles and exponent bytes, 139 MB for 524, added with `rad-add`; the bf16 matrices
  are then not loaded). Activations are packed to int4 once (a scale a 32 of K) and the op
  feeds the stored bytes of both operands to `v_wmma_i32_16x16x32_iu4`; the only arithmetic
  outside int4 is folding each 32-wide block's int32 sum with its two scales.
  `int4_test.cpp`: matches a host reference on five shapes; against the bf16 `gemm_nt`,
  9216x2304 28 us for 51, 2304x9216 42 for 52, 3072x2304 24 for 33 (the same at 1 and 8 rows).
  Served (`models/inkling-2-mini/inkling-2-mini-m2xfp4-head8-int4.rad`, not in production):

  | | shipped | int4 drafter |
  |---|---|---|
  | fixed prompts, temperature 1: ms a step / tokens a step / tok/s | 16.90 / 2.069 / 122.4 | 16.49 / 2.071 / 125.6 |
  | fixed prompts, greedy | 18.36 / 3.507 / 191.0 | 18.08 / 3.430 / 189.7 |
  | usecase-bench, temperature 0: passed, ms a step | 26/26, 19.48 | 26/26, 18.97 |
  | usecase-bench, temperature 1 | 26/26, 18.84 | 26/26, 18.16 |

  Left bf16: the fold table (102 MB, read every step), the recurrent projection, and the
  draft's pass over the target's 8-bit output table. The down projection (K 9216) is the slow
  one: a lane walks 36 steps of K; splitting K across workgroups is the next thing to try.
- **In production since 2026-11-23**: `inkling-2-mini-m2xfp4-head8-int4.rad` (the shipped
  archive plus `draft_int4_pack.py`'s planes, u8 nibbles and i8 exponents, via `rad-add`, with
  `radiance.draft.int4=2` and `radiance.draft.head_int4=1`). The drafter's 27 projections and
  its base scores (an int4 copy of the output table, 245 MB for the 8-bit table's 461) run on
  `gemm_int4`. Fixed prompts, temperature 1: 16.90 ms a step and 122.4 tok/s shipped, 16.02 and
  127.6 now, 2.069 against 2.044 tokens a step; greedy 18.36 / 191.0 against 17.68 / 193.4.
  usecase-bench 26/26 at both temperatures.
- **The target's scores on the int4 table** (`model-meta = radiance.head_int4=1`: the final
  hidden state packed to int4, the 8-bit table not loaded, weights 13.79 GiB for 14.37):
  15.52 ms a step and 130.2 tok/s at temperature 1. usecase-bench 26/26 at temperature 1 but
  25/26 greedy: the story task reasoned for 9,004 tokens and returned no answer. Off. Before
  turning it on, run more seeds, and try int4 weights against 8-bit activations (a different
  kernel) to see which side the loop comes from.
- `gemm_int4` splits K of 4608 and up over four workgroups with a reduce launch: the down
  projection (2304 x 9216) 42 us to 36.
- The drafter's folded table needs nothing: production runs `tree_short`, which scores a
  shortlist and does not scan the table once a node.
- **Unbound v2 merged, production since 2026-11-23** (the user asked for nokeepai's
  Inkling-2-Mini-Unbound v2 LoRA by default). The arch has no runtime LoRA path, so
  `merge_peft_lora.py` merges `lora_v2/peft-r64` (kept in `models/inkling-2-mini/lora/`) into
  the 120 bf16 attention matrices of a copy of the checkpoint, `rad-convert` rebuilds the
  archive with the same recipe (56 s), `tools/inkling_dspark_weights.py` adds the drafter and
  `rad-add` the int4 planes (`models/inkling-2-mini/draft-int4.safetensors`, unchanged: the
  LoRA touches neither the output table nor the drafter). Served:
  `inkling-2-mini-unbound-v2-m2xfp4-head8-int4.rad`; the stock model's archive stays beside it.
  The merged checkpoint copy was deleted; the steps above rebuild it.
- **Served names since 2026-11-23**: `inkling-2-mini` (the stock model, int4 drafter) and
  `inkling-2-mini-nofilter` (the Unbound v2 merge). `radiance-inkling-2-mini` is gone (404);
  where this file and TASKS.md say it, read `inkling-2-mini`. The two `[model:...]` sections
  repeat each other's options: change both.
- To run such a test, serve the copy as a temporary `[model:...]` section so the manager
  arbitrates the card; a hand-started worker gets no memory beside Swift and Krea2.

## Next, in the order I would take them

1. **The drafter's bytes** (the user asked for this on 2026-11-23; accuracy is settled above, the kernels and the archive are the work). The draft pass reads the whole bf16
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
