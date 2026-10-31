# DFlash2 MegaCapybara-derived integration prototype

Measured prototype checkpoint, not a production promotion or general throughput claim.
At the recorded checkpoint, the deployed ABI-27 bundle had not been replaced.

Operator scope clarification: the deployed bundle is available to rebuild,
modify and replace as part of this work; no separate deployment permission is
required. Coordinate ABI changes across the engine and plugins, validate the
result, and preserve rollback. The isolated build below is a reproducible
experiment location, not a restriction on changing the deployment.

## Evidence boundary — operator correction, 2026-10-30

Earlier documentation-inferred kernel, selector-calibration, coupling and forest
experiments are **inconclusive / excluded**. Those workstreams are **pending / not
tested against recovered code**; do not import their percentages or verdicts into
this integration's conclusions. See the [corrected project status](../../../docs/megacapybara-experiment-plan.md#current-status-and-evidence-rule--2026-10-30).

Retain the bounded recovered-PTX comparisons and binary-derived checks below,
with their stated limits. The latest [block verifier work](block-verifier.md)
adds direct original CPU comparisons, AMD block verification and explicit commit
lengths in Radiance serving. The [RRS component](rrs-verifier.md) also passes
direct original CPU versus AMD comparisons. Request RNG/filter/control parity
and real forest serving remain unfinished. The subsequent
[branch-state components](tree-state-components.md) test parent-aware attention,
fused convolution/GDN, KV selection and recurrent/convolution commit against
serial Radiance paths. They do not yet connect a forest to the serving scheduler.
Earlier sections below describe
the preceding single-position checkpoint. Old Radiance timings are comparator/control
records only, not proof of an earlier MegaCapybara adaptation's benefit. Do not
combine the historical production comparison here with excluded E1–E5 claims or
use either to forecast a general improvement.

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
`mcproto.so` additionally exports the separately reconstructed accept-first verifier.
`mcproto_full.so` combines that verifier with the full-support draft variant below.
These are explicit prototype hierarchies, not modifications to the deployed bundle.

The request-to-key mapping is an explicit Radiance adapter, not recovered MC host
seed parity. Request `top_p` supplies the observed kernel's FP32 nucleus parameter;
the full upstream host configuration/filter pipeline is not recovered.
`mcselector_full.so` / `mcproto_full.so` instead set **draft** top_p=1, matching the
quoted standalone benchmark. The target still uses the request's top_p=.95.
This is a controlled variant, **not** a claim that upstream host routing was recovered.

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
full FP32 features. Serving and verifier evidence is recorded below.
The license is [MegaCapybara MIT](../recovered-v1.38/LICENSE.MegaCapybara.txt).

`Sampler::speculative` at ELF address `0x143470` takes FP32 Q and builds an
FP64 target distribution. It accepts with strict `P(x) > u * Q(x)`, and builds
the positive residual only after rejection. Its disassembly receipt is in
`../results/20261030-mcproto/speculative-disassembly/`. The prototype implements
that linear accept-first structure, **not** the forest `Sampler::rrs` path called
by `Engine::round_forest`, and not the entire upstream sampler/filter pipeline.
The later [static routing audit](host-parity-audit.md) also finds a distinct
`block_verify` call in `Engine::round`; the presence of `speculative` does not
establish it as the upstream engine's active verification route.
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

Isolated build: `build/mcproto-integration`. Deployment changes are authorized;
replace a bundle coherently rather than overwriting libraries mapped by a running
process. All GPU initialization, validation and timing must run serially under
`/tmp/radiance-gpu-experiments.lock`; CPU compilation can run in parallel.

Current fast, CPU-only source/protocol check:

```sh
c++ -std=c++20 -O2 -Iabi -Icore -Itests tests/dflash_couple_test.cpp \
  -o build/mcproto-integration/dflash-protocol-test
build/mcproto-integration/dflash-protocol-test
```

After rebuilding the ABI-28 base bundle, build the **combined** full-support
prototype (do not define `MCSELECTOR_ONLY`, which deliberately excludes the verifier):

```sh
/opt/rocm/core-10.0/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1201 \
  -fPIC -shared -ffp-contract=off -DMC_FULL_SUPPORT=1 \
  -Iabi -Ilibr4d -Iplugin/spechub -Iexperiments/megacapybara/mcproto \
  experiments/megacapybara/mcproto/kernels.hip \
  experiments/megacapybara/mcproto/exports.cpp plugin/spechub/spechub.cpp \
  -ldl -o build/mcproto-integration/mcproto_full.so
cp build/mcproto-integration/mcproto_full.so \
  build/mcproto-integration/radiance_home/kernels/mcproto_full.so
```

Only copy while no process maps that destination. Serving hierarchy:
`mcproto_full,libr4d,spechub,libref`. `precision_window.py --kernels` accepts that
hierarchy and **asserts both** `mc_reconstructed_dflash_select` and
`mcproto_dflash_verify_observed` in its graph audit. `--behavior` adds stop, strict
tool and continuation checks in both modes. The runner takes the GPU lock itself;
standalone GPU probes need an outer `flock -n /tmp/radiance-gpu-experiments.lock`.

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
of reinterpreting those archived binaries as ABI-28.

## Serving and source-precision results (2026-10-30)

Production was **not rerun**. Its saved matched requests remain the historical
yardstick: greedy 84.4234 tokens/s, sampled 82.7908 tokens/s. Both generate 1024
tokens, including reasoning tokens; sampled request has temperature=1, top_k=20,
target top_p=.95. These are small, two-repeat, single-workload screens, not a
general throughput claim or a freshly interleaved production A/B.

| Isolated build / route | Greedy tokens/s | Sampled tokens/s | Sampled request total time |
| --- | ---: | ---: | ---: |
| Historical production | 84.4234 | 82.7908 | 12.9557 s |
| Source-FP32 features/Q, native selector/verifier | 84.3321 | 85.5833 | See precision-serving receipt |
| Shared reconstructed HIP, draft top_p=.95, old verifier | 84.5096 | 84.8177 | 12.6765 s |
| Shared reconstructed HIP, draft top_p=1, old verifier | Not rerun | 86.6375 | 12.4532 s |

Receipts: `precision-serving/`, `reconstructed-serving/` and
`reconstructed-full-support-serving/`, all under `../results/20261030-mcproto/`.
Greedy outputs exactly match the saved production messages. Graph audits prove
the FP32 projection/features, actual shared reconstructed selector, and which
verifier row is selected. No dedicated-GPU/high-concurrency or ComfyUI co-resident
validation is implied by these serial single-request screens.

The original quoted ~22.9-us standalone / ~35-us integrated sampled reconstruction
uses draft top_p=1. Routing the request's .95 nucleus into the draft adds sorting
work; do not compare that serving selector directly with the no-nucleus kernel
number. In separate instrumented short serving runs, selector cost is 137.50 us
with draft .95 versus 60.70 us with draft 1; old verifier is 86.28 / 93.18 us.
Profiling synchronizes launches and changes the workload: profiled request TPS
is **not** the unprofiled throughput above.

`reconstructed-full-support-selector/` reproduces the full-support sampled kernel:
original PTX 21.302 us with mass / 19.922 us without; standalone shared HIP
22.906 us; integrated wrapper 34.724 us. Path, FP32 Q, state binding and allocation
guards pass. `reconstructed-nucleus-checks/` also checks temperatures .7/1.3,
top_p .95/.5/.05, remapped IDs, bypass and 512-sequence uniform fixtures against
the translated original and an independent oracle.

`fp32-projection-balanced/` establishes effectively cost-neutral output precision:
BF16/F32 epilogues are 3.938/3.929 us (M=1), 3.976/3.967 (M=7), and
4.126/4.116 (M=21), N=256, K=5120, balanced windows. BF16 inputs/weights and the
BF16 WMMA multiply are unchanged; FP32 retains otherwise-rounded accumulator bits.

## Accept-first verifier integration

The reconstructed verifier first computes FP64 normalization and P(x), accepts
with strict `P(x) > u*Q(x)`, then computes FP64 Q-overlap and positive residual
**only on rejection**. Q-overlap is parallelized across the 16 Q tokens while
preserving each sum's ascending target order. Duplicate target IDs are aggregated
and subtracted once; empty/invalid/stale/greedy rows preserve the ordinary token.
The supported prototype candidate plane is at most 1024 entries; wider planes
are not advertised by this row. The existing fallback plugin remains in the hierarchy.

`verifier_probe.py` compares against an independent Python FP64 accept/residual
oracle, using **stored FP32 Q** and explicitly reproduced Radiance uniforms.
Receipt `reconstructed-verifier-checks/`: 30 fixtures x 32 rows = 960 cases on
**each** of old and new verifiers pass, including acceptance, rejection, duplicate
IDs, masked holes, nonuniform Q/logits, one-hot Q, stale seed/position, greedy,
bad status/Q, NaN, infinity and empty targets. Input immutability and guards pass.
This does not exercise the mathematically unreachable exact-zero residual after
rejection with exactly normalized P=Q; its defensive fallback is retained.

Balanced warm-cache M=1, n=1024 microbench: accepted path 126.47 us old vs 106.73 us
new; mixed-fixture rejection 622.23 vs 224.42 us; disjoint-support rejection
624.47 vs 223.97 us. These dense fixtures differ from the sparse top-k serving
plane; do not substitute them for model timings. The first n=64 acceptance
window has a visible startup/frequency trend and is not a reliable steady-state
speedup estimate.

First combined serving receipt: `reconstructed-verifier-serving/`, with generated
`comparison.json` from `verifier_summary.py`. Both sampled messages exactly match
the selector-only / old-verifier run. Greedy messages match saved production;
stop, strict tool and continuation gates pass in greedy and sampled modes.
Sampled 86.3838 tokens/s vs old-verifier 86.6375 (-.293%), total 12.4563 vs
12.4532 s: essentially unchanged at this sample size. **In-model verifier time
regresses**, 93.18 to 129.25 us/call, despite the dense microbench improvement.
The first port unnecessarily processes padded zero-mass slots; this is not a
successful verifier performance promotion. Separate sampler time is 57.31 us,
top-k 193.08 us. Graph and invocation logs prove the new verifier actually ran.

The MC host RNG is not integrated. A follow-up [static audit](host-parity-audit.md)
narrows its constructor seed-field and integer-to-FP64 conversion behavior, but
request mapping, lifecycle and route-dependent draw schedules remain pending. This verifier uses
Radiance's independent FP64 acceptance/residual uniforms, **not** upstream's
stateful mt19937_64 stream. Target filtering/order and forest RRS are also not
full upstream parity. No native host method is called with a guessed object layout.

### Sparse-plane adaptation

The follow-up verifier compacts only invalid-ID padding and -infinity slots while
scanning the target plane; finite target entries, duplicates and their order are
retained. It performs the same accept-first FP64 calculation on this compact
index list. This is a Radiance-layout adaptation, not a recovered MC data structure.
Skipping zero contributions does not change the order of nonzero probability sums.

`reconstructed-verifier-compact-checks/`: 36 fixtures x 32 rows = 1152 cases on each
verifier pass the independent oracle, including new production-like 20-active-slot
fixtures in a padded 1024-entry plane. Immutable inputs and allocation guards pass.
Balanced n=1024, M=1, old/new verifier warm-cache timings:

| Target fixture | Old verifier | Compact accept-first verifier |
| --- | ---: | ---: |
| 20 active, forced acceptance | 83.16 us | 51.99 us |
| 20 active, mixed-law rejection | 91.39 us | 57.88 us |
| 20 active, disjoint rejection | 93.41 us | 57.84 us |
| Dense, forced acceptance | 127.20 us | 86.45 us |
| Dense, disjoint rejection | 628.42 us | 301.73 us |

Dense rejection is slower than the first accept-first port (~224 us), but still
faster than the old verifier. The layout tradeoff is deliberate; current serving
has sparse top-k targets. Do not infer a dense/high-concurrency optimum.
Both the first port and this adaptation are preserved in successive commits and
their hashed receipts. The isolated build also keeps `mcproto_full-v1.so`; the
currently staged `mcproto_full.so` is the compact verifier variant.

Final combined serving receipt: `reconstructed-verifier-compact-serving/` and its
generated `comparison.json` (`verifier_summary.py --candidate
reconstructed-verifier-compact-serving`). The graph and runtime completion log
confirm **both** the shared reconstructed HIP sampler and the new verifier execute.

| Same full-support sampler; verifier change only | Old verifier | Compact MC-style verifier |
| --- | ---: | ---: |
| Sampled generation | 86.6375 tokens/s | 86.6030 tokens/s |
| Whole request, including prompt | 12.4532 s | 12.4597 s |
| Instrumented verifier | 93.18 us/call | 58.74 us/call |
| Instrumented selector | 60.70 us/call | 56.83 us/call |

The verifier uses 36.96% less time (1.586x faster) in the short instrumented model
run. End-to-end generation changes -.040%: **no measurable incremental TPS gain**
in this two-repeat screen. Do not attribute the selector's timing variation to a
verifier-only optimization. The combined path remains +4.60% against the saved
82.7908-tokens/s production request, but this is historical, not a fresh paired A/B.
The final sampled messages exactly match both repeats with the old verifier.
Greedy/sampled stop, required strict tool and continuation gates all pass again.
The first combined checkpoint separately verified full greedy output equality
with saved production. The final compact rerun measures only the sampled 1024-token
workload, plus the short greedy/sampled behavior suite.

Conclusion: the requested sampler **and** verifier are integrated and route-proven;
the sparse-plane adaptation fixes the first port's in-model verifier regression.
The remaining target top-k stage costs 194.60 us/call, but even that is small
relative to model execution: kernel microseconds must not be translated directly
into a tokens/s promise. MT19937-64 seed-stream, block-verifier routing/law and
forest RRS parity remain open.
llama-swap was left inactive as requested; the deployed libr4d hash remains
`5ea09556da9a064f29e266a5c4774b1e77cd511d4ada2e536134a05df66c1a5b`.
