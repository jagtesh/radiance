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
| Selector hidden-projection feature input | FP32 | **Still BF16: remaining integration work**, not a proven weight blocker |
| Selector temperature / nucleus threshold | FP32 | Temperature is now FP32; nucleus integration remains incomplete |
| Selector exponential weights, total, CDF and Q | FP32 | Prototype uses FP32 throughout; default helper also computes and stores FP32 Q |
| Candidate IDs / output IDs | I32 | I32; Radiance uses global IDs instead of a draft-to-global indirection |
| Selector random key / mixed integer state | U64 | U64 |
| Selector uniform | FP32, top 24 random bits | Prototype matches recovered mixer; request-to-key mapping is an adaptation |
| Host verifier target probabilities and positive residual | FP64 | FP64; Q is promoted only where consumed |
| Host verifier uniform | FP64 from stateful MT19937-64 | FP64, but still Radiance's stateless RNG: **logic/RNG parity remains incomplete** |

The ABI-28 DFlash state stores `float q[16]`, not widened FP32 values in a
`double[16]` container. Its size is 184 bytes (46 U32 words), down from 248.
Temperature is FP32 with an explicit reserved word; the request-binding wrapper
remains 40 bytes. This wrapper is Radiance metadata, not a recovered MC struct.
MTP's unrelated 152-byte state and FP64 proposal Q are deliberately unchanged.
All engines/plugins must be rebuilt together; never mix ABI-27 and ABI-28 artifacts.

## Evidence and limitations

Selector arithmetic is reconstructed from recovered v1.38 `ptx-010.ptx` and
validated separately against the translated original selectors. The integration
selector passed its FP32-wire GPU/oracle check on matched BF16-rounded features;
full-precision feature, verifier and serving gates remain.
The license is [MegaCapybara MIT](../recovered-v1.38/LICENSE.MegaCapybara.txt).

`Sampler::speculative` at ELF address `0x143470` takes FP32 Q and builds an
FP64 target distribution. It accepts with strict `P(x) > u * Q(x)`, and builds
the positive residual only after rejection. Its disassembly receipt is in
`../results/20261030-mcproto/speculative-disassembly/`. The prototype implements
that linear accept-first structure, **not** the forest `Sampler::rrs` path called
by `Engine::round_forest`, and not the entire upstream sampler/filter pipeline.
Native host methods cannot safely be called by guessing the unrecovered `Sampler`
object layout. Translated GPU selectors remain usable as independent oracles.

The plugin borrows the rebuilt libr4d schemas. It currently expects the existing
BF16 feature-input layout; changing that producer and its operation contract to
FP32 is still required by the user's precision direction. Widening a BF16-rounded
feature at the consumer would not recover the missing precision and is not a fix.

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

Historical performance yardstick remains
`../results/20261030-radiance-selector-yardstick/README.md`: old production
sampled selector 163.761 us versus translated MC 19.888 us. Preserve its old
ABI-27 adapter/binaries; the Python harness queries new adapter wire sizes instead
of reinterpreting those archived binaries as ABI-28. No new TPS result yet.
