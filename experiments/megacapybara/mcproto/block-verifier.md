# Recovered block verification: implementation and evidence

Bounded integration checkpoint, 2026-10-30. The priority is to integrate the recovered inference
components that work with Radiance's weight formats, comparing subsystems on
correctness before performance. A faster existing Radiance subsystem remains a
valid choice when it meets the required behavior. The deployed bundle is in scope.

## Direct original CPU comparator

[host_verifier_probe.py](../host_verifier_probe.py) extracts seven explicitly
selected function bodies from the hash-pinned MC Linux 1.38 binary and generates
a private native harness. The harness executes unchanged original bodies for the
nonzero-seed sampler constructor, target distribution, ordinary draw, sample_top,
single-position speculative verifier, block verifier and MT refresh. It neither
loads the ELF as a program nor runs engine/CUDA startup constructors.

The audited object view consists of a 40-byte parameter prefix, MT19937-64 at
`0x28`, an FP64 vector at `0x9f0` and a vector of FP64 vectors at `0xa08`.
Compile-time size/offset checks constrain it to the observed Linux x86-64 layout.
Original code and referenced read-only pages retain their relative addresses in
a private mapping. Only allocation/deallocation, exp, memset and memmove use
explicit local trampolines. Unsupported random-device and exception paths abort.
Pages are writable during setup and then RX or R, never RWX. Original byte
immutability and object guards are checked.

This is a bounded original-function comparator with a reconstructed object view
and substituted runtime support, not the complete original engine or recovered
source ABI. Seed zero, exception paths, arbitrary malformed inputs and upstream
request/seed routing are outside this harness's supported domain.

Final CPU receipt:
[20261030-host-verifier-original-final](../results/20261030-host-verifier-original-final/receipt.json).

| Check | Passed cases |
| --- | ---: |
| Original constructor state versus local MT19937-64 | 4 nonzero seeds, including high-bit seeds |
| Reconstructed target distribution versus original, exact FP64 values | 3,000 |
| Ordinary draw token and final RNG state | 3,000 |
| Single-position verifier token and final RNG state | 3,000 |
| Block prefix length, bonus token, inputs, guards and final RNG state | 41,472 |
| Completed two-token autoregressive law, original versus reconstruction | 100,000 |

The block sweep covers the full Cartesian product of 0–8 drafts, eight fixture
families, widths 1/4/16/64, four positive temperatures, four top-p values, three
top-k values and three min-p values. It reuses the original object across calls,
exercising vector growth/shrink and repeated MT refresh. The completed-law test
finishes requests that emit only one token in their first round, avoiding an
accepted-row or emitted-length sampling bias. Its largest cell deviation is
1.696 standard deviations; the declared gate is 7. This is a bounded statistical
check, not broad model-quality validation.

All 147,472 verifier/draw sequence checks match the complete RNG state. Ordinary
sampling consumes a random word even with one retained candidate. The first
reference incorrectly skipped that draw; original execution caught the error.
Failed intermediate receipts are preserved under `...original-v1`/`v2`; later
smaller passing sweeps are `v3`/`v4`. The final receipt supersedes their coverage.

## Block decision and commit contract

Let `L` be the number of drafts, `x[i-1]` draft `i`, `P[j]` the ordered target
distribution at position `j`, and `Q[j]` the conditional FP32 proposal for that
position. The observed valid-domain recurrence is:

```text
a[0] = 1; selected = 0
for i = 1..L:
    stop if Q[i-1](x[i-1]) is absent or nonpositive
    a[i] = min(1, a[i-1] * P[i-1](x[i-1]) / Q[i-1](x[i-1]))
    stop if a[i] <= 0
    if i < L:
        m = sum_t max(a[i] * P[i](t) - Q[i](t), 0)
        rho = m / ((m + 1) - a[i]), or 0 if denominator <= 0
    else:
        rho = a[i]
    consume a uniform; if rho > uniform: selected = i
```

The loop can select a later position after an earlier selection test failed.
This is not an early-exit chain of independent single-position accept/rejects.
The original returns `selected` and writes a separate bonus token. At a partial
prefix the bonus uses `(a[selected] * P[selected] - Q[selected])+`, with the
ordinary target draw as a zero-residual fallback. A fully accepted block uses
the ordinary target draw at `P[L]`.

The recovered caller at `0x10ed25` copies exactly the returned number of drafts
and appends the bonus at that index (`0x10ed2a`–`0x10ed6c`). Its immediately
preceding routing conditions include a zero byte at conversation offset `0xa6a`
and positive temperature at `0x18`; the sampler address is conversation+`0x18`.
An earlier branch also selects this path only when a separate count at
`0x10d652` is nonpositive. These are observed offsets/branches; the unidentified
flag/count are not given invented semantic names or treated as a full route proof.

## Radiance AMD adaptation

`mcblock.so` exports the existing shared reconstructed selector and per-position
verifier, plus `dflash_block_verify`. Enable the block op explicitly with
`RADIANCE_EXP_MC_BLOCK_VERIFY=1` and hierarchy `mcblock,libr4d,spechub,libref`.
It retains the current MXFP4/BF16 weight paths and uses the already filtered,
scaled target candidate planes. FP32 proposal Q is promoted at its FP64 consumer.

The block op groups contiguous bound states from round 1, verifies request/seed,
position and proposal identity, and handles up to eight drafts and 128 active
unique target entries per row in a padded plane up to 1024 slots. Unsupported or
unbound groups retain the existing per-position coupling. Finite target order is
preserved; duplicate-ID and wider active planes use that fallback.
Successful groups mark their other rows as owned (`-2`); only unowned rows (`-1`)
run the per-position fallback. A separate clear launch orders ownership before
either kernel reads it. A partial valid proposal prefix can form a smaller block;
the remaining unowned rows retain their existing coupling.

Uniforms are explicitly adapted to Radiance's independent request-coordinate
ACCEPT and RESID streams. They are **not** the upstream stateful MT stream.
The original target filtering/order and FP32 divide pipeline are not replaced
by this op. Thus its correctness domain is the provided Radiance target/proposal
planes and independent uniforms, not end-to-end seed-identical MC inference.

The kernel writes an explicit prefix length alongside tokens. The GPU scheduler
and host collector both consume that length, then apply the existing first-EOG
cut. They do not infer a longer commit merely because a bonus equals the next
draft. The host also checks the committed prefix against the actual draft.
KV rollback and recurrent/convolution cursors continue through the existing
`StepSlot`/accepted-count machinery. This remains a linear block; branch-correct
forest state is separate work.

GPU receipt:
[20261030-mc-block-gpu-final](../results/20261030-mc-block-gpu-final/receipt.json).
Seventy-six cases / 2,432 sequence blocks pass independent Python prefix/bonus checks,
immutable-input checks and allocation guards on R9700. Cases include 1/3/7/8
drafts, 64/1024-slot planes, mixed/forced acceptance, disjoint support, nonuniform
Q/logits, MC status 2, partial ownership, duplicates, stale state, greedy rows and over-wide fallback. This is
not a direct original-MT GPU comparison; the CPU comparator independently checks
the reconstructed block law against the original instructions.

Twelve scheduler-advance cases / 19,170 checks pass on CPU, including accidental
bonus agreement, EOG truncation, ordinary fallback and issue-ahead state movement.
The sampler, scheduler, advance and DFlash coupling suites all pass in the
[current CPU check](../results/20261030-mc-block-cpu-tests-final/).

## Serving and subsystem comparison

The [latest serving screen](../results/20261030-mc-block-serving-v3/receipt.json)
passes greedy and sampled generation, natural stop, string stop, strict minimal
tool output and continuation checks. Greedy completed output matches the retained
fixture. Sampled output is repeatable under the adapted coordinate RNG. Full
sampled and greedy messages also match the preceding coalesced block version
exactly after removing redundant per-position verification. Graph and completed
invocation evidence identify `mc_block_verify_observed` on device. This is the
isolated ABI-28 bundle; no installed rollout was performed.

| Short same-build workload screen | Sampled tokens/s | Profiled verifier time |
| --- | ---: | ---: |
| Retained per-position coupling, [fresh control](../results/20261030-mc-block-control-fresh/receipt.json) | 86.47 | 58.86 us |
| Initial block plus redundant per-position work, [v1](../results/20261030-mc-block-serving-v1/receipt.json) | 84.32 | 219.18 + 59.77 us |
| Coalesced block plus redundant per-position work, [v2](../results/20261030-mc-block-serving-v2/receipt.json) | 84.36 | 147.47 + 59.61 us |
| Coalesced block and masked fallback, [v3](../results/20261030-mc-block-serving-v3/receipt.json) | 84.49 | 141.58 us including its three launches |

These are two unprofiled repeats of one sampled workload, with separate profiled
runs. Different verifier laws can change the sampled trajectory and round yield;
this screen does not isolate a universal kernel cost or establish a representative
throughput result. The local kernel reductions did not produce a meaningful
full-request gain here. Radiance's retained per-position subsystem remains faster
in this screen, and the block experiment stays explicitly selected. Its recovered
block law is a correctness/compatibility result, not a performance win or a reason
to exclude either subsystem from future grounded comparisons. Held-out prompts,
seeds, sustained load and completed-task quality remain pending.

The [final rebuilt-bundle regression](../results/20261030-mc-block-serving-final/receipt.json)
also passes after compiling the new tree-capable shared kernel templates. Both
complete greedy messages and complete sampled messages match the preceding v3
run exactly; greedy/sampled stop, tool and continuation checks pass. The tree
instantiations are not routed by this serving run. This regression validates the
retained linear behavior, not an end-to-end forest.

## Reproduce

```sh
python3 experiments/megacapybara/host_verifier_probe.py --out NEW_CPU_RECEIPT
LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
  flock -n /tmp/radiance-gpu-experiments.lock \
  python3 experiments/megacapybara/mcproto/block_probe.py --out NEW_GPU_RECEIPT
```

The GPU probe needs `build/mcproto-integration/mcblock.so` and `adapter-block.so`.
Compile `kernels.hip`, `block_verify.hip`, `exports.cpp` and `spechub.cpp` together
using the existing prototype build command plus `-DMC_BLOCK_VERIFY=1
-DMC_FULL_SUPPORT=1`. Build the adapter from `ptx-port/radiance_adapter.cpp`.
The native CPU probe builds its own executable and hashes all extracted bodies,
referenced pages, source inputs, generated header and executable.
