# Original DeltaNet sequential fallback and bounded adapter

The FP8/sequential-flag native countercheck still failed correctness. It did
prove that formats1/4 small GEMV kernels execute and PIPE is avoided on this
observed route. `MEGACAPYBARA_DN_VERIFY_SEQ=1` did not bypass short-prefill
DeltaNet chunk verification. The run stopped after 42.89 seconds with a
completed capture: 81920 post-residual NaNs and 81920 FP8 NaNs, alongside an
exactly zero separate addition input. No API-ready or HELLO claim follows.
[Route receipt](../results/20261030-unchanged-engine-fp8-sequential-v11/route-countercheck.json).

Native CPU inspection explains this routing. `Decoder::forward` calls
`deltanet_chunk_step` at0x21a146, and the latter calls `dn_chunk_launch<true>`
at0x40299e. That wrapper never tests the flag. The flag is tested in the
separate `deltanet_verify` wrapper at0x406847, subject to additional native
preconditions. [Disassembly and decompilation](../results/20261031-unchanged-engine-dn-dispatch-recovery/receipt.json).

All ten chunk kernels, capacities1/2/4/8/16 and both template booleans,
require CUDA clusters. Capacities1..8 require 4 CTAs per cluster;
capacity16 requires 2. Both contain cluster barriers and mapped distributed
shared addresses. The false template variant is **not an unclustered
substitute**. Separate `multi` variants are unclustered, but their complete
semantics have not been validated here.

The original `deltanet_fused` host wrapper at0x402400 provides a better
reference: it launches the original unclustered recurrent kernel once per
token, in order. For one sequence its launch is grid 48×1×1, block 512×1×1,
zero dynamic shared memory. Its fourteen kernel arguments preserve the
same five model input pointers, convolution ring, recurrent state, quantized
output, scales and metadata used by the short-prefill chunk route.
The two extra chunk state-cache pointers are null on this recovered path.

The direct original sequence passed 24 cases against an independent dense
CPU convolution/Gated-DeltaNet/RMS/SiLU reference: rows 1/2/9/16, absolute
positions 0/3, and zero/history/random inputs. Convolution history matched
byte-for-byte. Zero/history recurrent-state cases matched exactly; random
state maximum absolute error was 1.53e-5. FP8 dequantized outputs satisfy the
explicit 6.3% quantization-relative bound plus 0.00012 absolute margin.
This is bounded numerical validation with independent FP64 transcendental
and reduction arithmetic, not exact NVIDIA instruction or clustered-kernel
parity. [Direct sequence receipt](../results/20261031-unchanged-engine-fused-sequence-v1/receipt.json).

An explicit hash-selected compatibility payload clones the original fused
body under the five committing chunk symbol names. The executable bytes
remain unchanged. The accompanying opt-in adapter validates the native
single-sequence launch geometry, null cache pointers, zero state offset,
row count and optional mode3 output offset, then maps sixteen arguments to
fourteen and launches each token on the original stream. Unknown contracts
fail; real launch failures propagate immediately. False chunk variants and
all other entries are retained. [Payload receipt](../results/20261031-unchanged-engine-fused-payload-v1/receipt.json).

An initial adapter/fixture pair reversed the native count and offset
arguments12/13. Live v16 rejected that contract, so those early synthetic
fixtures do not establish the native ABI. The corrected fixture independently
checks the original PTX count-argument use before execution.

CPU launch-record checks cover all 16 lengths and five capacities, exact
argument mapping and order, failure propagation and selection guards.
The actual full-fatbin/hash-hook GPU adapter then passed 48 cases across all
five capacities: rows 1/2/3/4/5/8/9/16, positions 0/3 and three input families.
All output, recurrent-state and convolution-history bytes exactly match
direct original launches. The original post-chunk convolution update,
grid 40×1×1/block 256×1×1, is idempotent after this sequence. Input bytes and
allocation guards are intact. Both ordinary and extended launch routes are
covered. [Adapter GPU receipt](../results/20261031-unchanged-engine-fused-adapter-gpu-v4/receipt.json).

The scope remains one sequence, positive fixed row count, zero state-slot
offset and FP8 activation outputs. Live native inference with this adapter
is a separate gate. No throughput result is established.

## Target milestone and DFlash constructor limit

The corrected target-only route subsequently passed exact HELLO and a completed
JSON arithmetic task with genuine weights. See [the target milestone](target-milestone.md).
This does not validate speculative verification.

The first linear DFlash run, v18, loaded both real models but exited before
warmup with the original exception `deltanet_verify: the sequential kernel
takes one sequence at slot 0`. No inference occurred. The sequential switch
is an environment-presence flag; setting its value to zero still selects it.
The wrapper requires total rows equal selected rows and a zero state-slot
stride. The constructor stores a nonzero arena stride at `Decoder+0xd0`,
which the real forward call passes to this wrapper. Its guard stays intact.

`MEGACAPYBARA_NO_GRAPHS=1` controls the separate graph launch helper. It does
not skip `prepare_verify_graphs`, which directly captures verification work.
A launch accepted while recording a graph is not evidence that its kernel
executed; the observer must skip readback and execution counts during capture.
V18 enabled readback only at warmup, so it performed no observer readback
during this failed preparation. Its early execution labels nevertheless
represented recorded submissions and must not be used as execution proof.

The original false dispatcher offers a separate multi path: each capacity
defaults to a threshold of two sequences. A positive
`MEGACAPYBARA_DN_MULTI_MIN=1` permits that native path at one sequence; zero
or negative values select clustered work. Positive fixed row counts use
`sequence_count=totalrows/rowcount`. Packed negative counts have separate
split routing and must not be treated as the same contract. Native multi
capacities1..8 fit64KiB shared memory; capacity16 does not. Whole-kernel
numerical validation remains a prerequisite for selecting this route live.
[CPU routing receipt](../results/20261031-unchanged-engine-dflash-host-routing-v1/receipt.json).

V18 also exposes a real `cuMemcpy2DAsync_v2` NOT_SUPPORTED during graph
recording (one row, width4, source/destination pitches32/8). This is an
additional compatibility issue, separate from the original eligibility
exception; it has not been replaced or ignored.
