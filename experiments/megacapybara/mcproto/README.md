# DFlash2 MegaCapybara-derived integration prototype

Work-in-progress checkpoint, not a production promotion or a serving speed claim.
The previously deployed ABI-27 production bundle is not modified by these sources.

## Precision contract

User direction: match every **observed** MegaCapybara DFlash2 type at its source
and throughout its consumers, unless the actual checkpoint weight representation
is a demonstrated blocker. Do not preserve Radiance's old types just for convenience.
Unknown types remain unknown, not inferred from this table.

| Data / computation | Observed MC type | Current integration |
| --- | --- | --- |
| Candidate logits, edge scores and dot accumulation | FP32 | FP32 |
| Selector predecessor / successor codebooks | BF16 | BF16; compatible with our checkpoint |
| Selector hidden-projection feature input | FP32 | FP32 at the projection producer, buffer, consumer and diagnostics |
| Selector temperature / nucleus threshold | FP32 | Both FP32; reconstructed sampler applies nucleus filtering |
| Selector exponential weights, total, CDF and Q | FP32 | Prototype uses FP32 throughout; default helper also computes and stores FP32 Q |
| Candidate IDs / output IDs | I32 | I32; Radiance uses global IDs instead of a draft-to-global indirection |
| Selector random key / mixed integer state | U64 | U64 |
| Selector uniform | FP32, top 24 random bits | Prototype matches recovered mixer; request-to-key mapping is an adaptation |
| Host verifier target probabilities and positive residual | FP64 | FP64; Q is promoted only where consumed |
| Host verifier uniform | FP64 from stateful MT19937-64 | FP64, but still Radiance's stateless RNG: **logic/RNG parity remains incomplete** |

The ABI-28 DFlash state stores `float q[16]`, not widened FP32 values in a
`double[16]` container. Its size is 184 bytes (46 U32 words), down from 248.
Temperature and nucleus `top_p` are FP32; the request-binding wrapper
remains 40 bytes. This wrapper is Radiance metadata, not a recovered MC struct.
MTP's unrelated 152-byte state and FP64 proposal Q are deliberately unchanged.
All engines/plugins must be rebuilt together; never mix ABI-27 and ABI-28 artifacts.

## Actual reconstructed kernel integration

The user's requested kernel is `ptx-port/selector_walk.hip`, not the older
independently implemented integration kernel. Its arithmetic now lives in
`ptx-port/selector_walk_body.hpp`, instantiated by **both** the standalone HIP
reconstruction and the Radiance wrapper. Layout adapters do not reimplement the
softmax, nucleus, CDF, reduction or RNG. The standalone entry keeps MC's original
observed input/output layout; the Radiance adapter uses already-global IDs,
omits the unused anchor feature row and optional selected-mass output, and records
request-bound FP32 Q in Radiance's state wire.

`mcselector.so` exports **only** that selector. Use hierarchy
`mcselector,libr4d,spechub,libref` to test the reconstructed sampler while retaining
the existing target verifier. It emits compatible status-1 FP32 states, so the
existing rebuilt verifier actually consumes Q (rather than skipping a status-2 row).
`mcproto.so` additionally exports the separately reconstructed accept-first verifier;
that is a later integration stage, not enabled by the selector-only experiment.

The request-to-key mapping is an explicit Radiance adapter, not recovered MC host
seed parity. Request `top_p` supplies the observed kernel's FP32 nucleus parameter;
the full upstream host configuration/filter pipeline is not recovered.

Shared-body GPU receipt:
`../results/20261030-mcproto/reconstructed-shared-selector/`. All three cases pass
CPU/original-PTX path/Q checks and guards. Matched steady warm-cache medians:

| Operation | Original PTX on R9700 | Standalone reconstructed HIP | Reconstructed HIP with Radiance state adapter |
| --- | ---: | ---: | ---: |
| Pairs, M=1 | 3.33 us | 3.35 us | No standalone Radiance equivalent |
| Pairs, M=3 | 4.46 us | 4.52 us | No standalone Radiance equivalent |
| Greedy walk, M=1 | 16.71 us | 17.66 us | 16.47 us |
| Sampled walk, M=1 | 21.28 us | 22.93 us | 35.18 us |

Original/standalone walk columns include the optional selected-mass output;
the Radiance adapter does not need it. Original PTX without that output is
15.44 us greedy / 20.04 us sampled. Adapter timing includes Q/state bookkeeping
and input-ID range checks, and is not the bare standalone reconstruction latency.
Earlier 25.6/33.7-us PTX figures were initial-window exploratory timings, not
these matched steady medians. No isolated result establishes a serving TPS gain.

Seven CPU CTest entries pass after the integration/type/schema changes, including
architecture declarations and reference-operation sweeps; receipt:
`../results/20261030-mcproto/reconstructed-cpu-tests/`. Failed intermediate
receipts are retained. Architecture expectations were updated for intentional
FP32 projection declarations and the already-default coupled selector, including
the existing eight-round coupling limit.

## Evidence and limitations

Selector arithmetic is reconstructed from recovered v1.38 `ptx-010.ptx` and
validated separately against the translated original selectors. The integration
selector passed GPU/oracle checks on both matched BF16-rounded features and
full FP32 features. Verifier and end-to-end serving gates remain.
The license is [MegaCapybara MIT](../recovered-v1.38/LICENSE.MegaCapybara.txt).

`Sampler::speculative` at ELF address `0x143470` takes FP32 Q and builds an
FP64 target distribution. It accepts with strict `P(x) > u * Q(x)`, and builds
the positive residual only after rejection. Its disassembly receipt is in
`../results/20261030-mcproto/speculative-disassembly/`. The prototype implements
that linear accept-first structure, **not** the forest `Sampler::rrs` path called
by `Engine::round_forest`, and not the entire upstream sampler/filter pipeline.
Native host methods cannot safely be called by guessing the unrecovered `Sampler`
object layout. Translated GPU selectors remain usable as independent oracles.

The plugin borrows the rebuilt libr4d schemas. All four architecture buffer
declarations that use the common DFlash2 block now declare FP32 `df_hp`.
`gemm_nt_bf16_f32` computes from the existing BF16 activation/checkpoint weights
and stores the FP32 accumulator directly. The selector declares `hp_dtype=f32`;
shapes, both device selectors, the host reference and the forest diagnostic follow
that source type. Legacy BF16 feature input is retained for explicit compatibility
tests / non-DFlash callers, not as the common DFlash2 production declaration.

## R9700 versus Blackwell

Type parity is a controlled baseline, not evidence that NVIDIA's fastest execution
strategy is also fastest on RDNA4. The projection deliberately retains R9700's
existing BF16 WMMA multiply and unchanged BF16 weight bandwidth, while its epilogue
stores FP32. It does **not** convert the checkpoint to FP32 or replace the matrix
multiply with scalar FP32 math merely because the output is FP32.

The observed MC FP64 verifier runs on the **host CPU**. Keeping its FP64 arithmetic
in this GPU prototype does not establish that GPU FP64 is a good placement on R9700
(or that upstream does this on Blackwell). Measure host/device placement and the
complete request path before promoting it. Do not reduce verification precision
solely on a hardware-throughput assumption.

AMD-specific alternatives must be separately named, compared at the same numeric
inputs/shapes and realistic cache/weight traffic, and pass probability/output checks.
Use end-to-end serving measurements for TPS decisions; never multiply an isolated
kernel speedup into a claimed generation-rate improvement.

## Build and validation boundaries

Isolated build: `build/mcproto-integration`. Do not overwrite the mapped production
bundle. All GPU initialization, validation and timing must run serially under
`/tmp/radiance-gpu-experiments.lock`; CPU compilation can run in parallel.

Current fast, CPU-only source/protocol check:

```sh
c++ -std=c++20 -O2 -Iabi -Icore -Itests tests/dflash_couple_test.cpp \
  -o build/mcproto-integration/dflash-protocol-test
build/mcproto-integration/dflash-protocol-test
```

Passed: five cases, 1,093,046 checks after the FP32 wire change, including
conditional target-law statistics, stale binding rejection, wire sizes/types,
and invalid probability rejection. Five broader CTest entries also pass; receipt:
`../results/20261030-mcproto/cpu-tests/`.

GPU selector receipt: `../results/20261030-mcproto/fp32-wire-selector-retry/`.
All three cases (greedy M=1/M=3, sampled M=1) pass CPU path/Q checks, direct
original-MC path checks at matching adapted keys, and allocation/input guards.
The first attempt failed an oracle support-count check because device exp2 flushes
subnormal weights; the corrected oracle allows missing **subnormal** mass only,
still rejects dropped normal mass, and the failed receipt is retained.
Sampled selector is 69.212 us in this initial integration versus 19.903 us for
the translated original MC selector in the same run; greedy M=1 is 16.900 us
versus 14.280 us. These are warm-cache kernel results, not serving TPS.

Full FP32-feature selector receipt:
`../results/20261030-mcproto/fp32-feature-selector/`: all three cases pass, including
the direct translated-MC path comparison. Initial sampled result is 69.623 us
versus MC 19.981 us in that run. This semantic integration still has substantial
kernel overhead versus the translated original; type parity alone does not close it.

Projection precision receipt: `../results/20261030-mcproto/fp32-projection/`.
At M=1/7/21, N=256, K=5120, all FP32 outputs exactly match an independent exact
dyadic CPU oracle and all BF16 outputs match its rounded version. FP32 preserves
additional bits in 142/1132/3264 elements respectively. Inputs and allocation guards
remain unchanged. Initial timing windows have a visible warm-up/frequency trend;
use balanced repeat windows, not their apparent aggregate advantage, for the dtype
cost conclusion.

Historical performance yardstick remains
`../results/20261030-radiance-selector-yardstick/README.md`: old production
sampled selector 163.761 us versus translated MC 19.888 us. Preserve its old
ABI-27 adapter/binaries; the Python harness queries new adapter wire sizes instead
of reinterpreting those archived binaries as ABI-28. No new TPS result yet.
