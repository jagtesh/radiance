# Recovered forest RRS verifier on CPU and AMD

2026-10-30. This is an isolated verifier component. It does not run a real forest
forward pass or prove branch-correct KV/recurrent/convolution commit in Radiance.

The [native probe](../host_verifier_probe.cpp) executes unchanged original
`Sampler::rrs` instructions at `0x1438d0`, using the audited object view and local
runtime trampolines described in [block-verifier.md](block-verifier.md). Its eight
selected original bodies remain byte-identical. No ELF loader, engine startup
or CUDA initialization is used by this CPU comparator.

## Observed procedure

The target is the original ordered FP64 `distribution`. Q enters this routine
as FP64, in contrast to the block verifier's FP32 Q argument. The original copies
Q into private storage before modifying it; callers' Q is unchanged.

An optional nonnegative forced token first gets a point-mass coupling test:
accept with `P(forced) > u`, returning `-2`. Otherwise zero its probability and
renormalize the target by `1-P(forced)`.

For each supplied child token, in its given order:

1. With positive current Q, consume a uniform and accept strictly when
   `P(child) > u*Q(child)`, returning that child's index.
2. On rejection or absent/nonpositive Q, construct `(P-Q)+`. If its mass is
   positive, install its normalized version as the new target.
3. Remove the rejected child from Q and renormalize Q over the other entries.
   Continue if residual and remaining Q masses permit it.

If no child is accepted, draw from the current target, return `-1` and write the
fallback token through the output pointer. That pointer is untouched on child
and forced-token returns. The remaining target is in the sampler's scratch vector.

This differs from the block recurrence. The proposal generator must supply a law
compatible with these conditional Q updates; this routine alone does not
establish how the upstream forest generator chooses children.

## Original CPU checks

[Latest receipt](../results/20261030-host-rrs-original-law/receipt.json):

- 20,000 RRS fixtures match returned index, fallback output, **exact** remaining
  FP64 probabilities and complete final MT19937-64 state. Outcomes: 570 forced,
  6,424 accepted-child and 13,006 fallback returns. Cases cover 0–8 children,
  widths 4/16/64, target filters and zero/disjoint/nonuniform Q.
- A separate 100,000 completed two-token autoregressive check uses proposals
  without replacement from uniform Q, 0–2 children, and forced/ordinary modes.
  Its largest cell deviation is 2.299 standard deviations against a declared
  gate of 7. Original and reconstructed decisions and RNG states match at every node.
- This validates that explicit fixture contract, not an upstream forest builder
  or a shadow-yield estimate. The block and single-position suites also rerun;
  all 367,472 final RNG-state comparisons pass across the combined suites.

Request seed mapping and engine sampler lifecycle remain open.

## Direct AMD versus original CPU

The native shared bridge takes explicit tempered 64-bit random words. It inverts
the observed tempering, checks the inverse by reapplying the temper, populates a
bounded synthetic MT state, then calls the unchanged original RRS body. This
isolates conditional decisions from request seeding.

[rrs_probe.hip](rrs_probe.hip) consumes the same ordered target logits/IDs, FP64
Q/IDs, children, forced token and random words on AMD. No weights are converted.

[GPU receipt](../results/20261030-mc-rrs-gpu-v1/receipt.json): all **8,192** cases
match original CPU choices, fallback tokens and consumed-word counts. Remaining
probabilities differ by at most `2.7755575615628914e-16` absolute, below the declared
`2e-13` bound. Immutable inputs and allocation guards pass. Coverage includes
widths 1/4/16/64/128, 0–8 children, uniform/nonuniform/one-hot/disjoint support,
and zero, maximum and high-bit words. Outcomes: 765 forced, 2,721 child and 4,706 fallback.

Host/GPU FP64 exp implementations are not asserted bit-identical. This is a
bounded conditional comparison, not every CDF boundary, upstream filtering,
malformed input or whole-engine parity.

## Next integration gate

Every forest node needs causal attention, a logical RoPE position, a physical KV
slot, convolution history and GDN state. Only the selected path may be installed
for the next round or fed to the drafter. A working RRS operation does not remove
these requirements. Compare host/device placement and whole-round cost before
choosing a serving subsystem; no RRS throughput win is established.

## Reproduce

```sh
python3 experiments/megacapybara/host_verifier_probe.py --library --out NEW_CPU_DIRECTORY
/opt/rocm/core-10.0/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1201 \
  -fPIC -shared -ffp-contract=off \
  experiments/megacapybara/mcproto/rrs_probe.hip \
  -o build/mcproto-integration/mcrrs-probe.so
LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
  flock -n /tmp/radiance-gpu-experiments.lock \
  python3 experiments/megacapybara/mcproto/rrs_probe.py --out NEW_GPU_DIRECTORY \
  --oracle PATH_TO_GENERATED_HOST_RRS_ORACLE_SO
```
