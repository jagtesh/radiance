# Native sequential DeltaNet verification contract

Recovered PTX/host contracts and bounded component validation, 2026-10-31.
The execution receipts below cover device kernels and independent recurrence;
complete native DFlash and forest serving remain unproven.

The original full-012 `deltanet_verify_kernel` is genuinely unclustered and
declares a maximum of 512 threads. Its 14 arguments differ from both the
16-argument clustered chunk kernels and the 14-argument fused prefill kernel.
Parameter 12 is the positive row count. The current native engine rejects the
host `DN_VERIFY_SEQ` route because its state arena has a nonzero stride. The
kernel remains a tested linear reference; the multi-row route is described
below.

The initial recurrent state at parameter 6 is a `const half` input. Verification
keeps an updated state in FP32 registers across the row loop. It does not use
the prefill substitute's per-token half-state commit rule.

The parameter-7 buffer is compact: each node has 48 head records of 259 FP32
values, with a 1,036-byte stride. The original stores a normalized key vector
at bytes 0..511, a second vector from shared `v` at 512..1023, and three scalar
words at 1,024/1,028/1,032: beta, alpha and key gain (literal FP32 one for this
sequential kernel). It is not a complete 128-by-128 recurrent state per head.
The joined verification/commit tests below check these fields against the
independent recurrence.

Parameter 8 receives raw convolution inputs as FP32 `[node,10240]` values.
It is not a half-state snapshot buffer. The addressing is explicit in the
original `mad.lo.s64 node,10240,channel`, followed by a four-byte shift and
`st.global.f32`.

These layouts occupy 49,728 and 40,960 bytes respectively per node per GDN
layer. This is storage arithmetic, not a performance or forest-yield estimate.
The existing full-state Radiance branch prototype remains useful as a reference.
The compact original cache now has the component validation below; integration
and rollback across a complete serving pipeline remain separate work.

[Pinned original entry and receipt](results/20261031-gdn-sequential-contract/receipt.json).

The original sequential verifier now passes 24 guarded execution cases against
an independent dense GDN recurrence (rows1/2/9/16, positions0/3, zero/ring/random
inputs). Cache vectors/scalars agree within0.0001; raw convolution history is
byte exact; quantized outputs obey an explicit FP8 rounding bound.
[Verifier receipt](results/20261031-gdn-chain-verify-v1/receipt.json).

Original compact commit passes40cases including zero/all/partial acceptance,
noncontiguous selected-node metadata and key gains0.5/1/2. Final convolution
rings are exact; final half recurrent states are within one adjacent half
spacing or1e-5 of an independent dense recurrence. The initial fixture used
one-direction spacing at negative powers of two; its failures are excluded as
arithmetic evidence and retained.
[Commit receipt](results/20261031-gdn-compact-commit-v3/receipt.json).

A stronger joined test executes the unchanged original verifier and feeds its
actual compact GPU cache directly into unchanged original commit. All24cases
pass the same final-state and exact ring checks; cache/metadata inputs remain
unchanged. This validates the linear chain component pair. It does not establish
full forest verification or completed speculative serving.
[Joined receipt](results/20261031-gdn-chain-verify-commit-v1/receipt.json).

## Original multi-row forest verification

The original unclustered `deltanet_verify_multi_kernel<capacity,false>` now
passes 84 guarded component cases for capacities 1, 2, 4 and 8. Tests cover
one/full-capacity rows, linear chains and binary forests, positions 0/3 and
zero/ring/random inputs. Each forest node uses its parent's recurrent and
convolution state in an independent CPU recurrence. Effective cached keys
(stored key times key gain), values and gates agree within 0.0001; raw
convolution caches are byte exact and outputs satisfy the explicit FP8 bound.
Original compact commit consumes the actual GPU cache and commits a selected
root-to-leaf path. Final convolution rings match exactly and half recurrent
states remain within one adjacent half spacing or 1e-5. Cache and metadata
remain unchanged during commit.

The device launch uses grid 48 by sequences, 256 threads and 32,768 dynamic
shared bytes. Static plus dynamic storage is 34,696/36,664/40,688/49,120 bytes
for capacities 1/2/4/8. Capacity 16 needs 67,520 bytes, exceeding AMD's 64 KiB
limit; it is excluded. Single-slot component tests do not establish native
scheduler integration or complete forest serving.
[Forest verifier and joined commit receipt](ptx-port/results/20261031-gdn-multi-forest-v2/receipt.json).

Capacity16 now has a separately tested padding repair. Q/K rows store the same
128 floats contiguously; explicit address mapping preserves the original
168-float row arithmetic at all 387 scalar/vector shared accesses. The repair
removes 5,120 padding bytes and brings total shared storage to 62,400 bytes.
All 24 endpoint capacity16 cases pass, first in isolation and then through the
complete prepared module. Another 168 complete-module cases cover every partial
active-row count from 2 through 15, checking inactive shared-row masking. These
192 complete-module cases include actual selected-path commit and immutable caches.
Every other entry and non-entry declaration remains byte exact, including the
existing fused prefill substitutes. This payload has not been activated in a
native forest server; its changed module hash also requires the prefill ABI
adapter guard to be updated before native use.
[Complete-module capacity16 gate](ptx-port/results/20261031-gdn-multi-forest-cap16-full-v1/receipt.json),
[partial-row gate](ptx-port/results/20261031-gdn-forest16-partial-rows-v1/receipt.json),
[payload preparation](ptx-port/results/20261031-gdn-forest16-full-preparation-v1/receipt.json).

Native DFlash attempt v18 also bounds the sequential alternative: the original
host rejects a nonzero state-arena stride even for one sequence. The flag
`MEGACAPYBARA_DN_VERIFY_SEQ` is presence-based, so setting it to zero does not
disable it. The original unclustered multi dispatcher can instead be selected
with that flag absent and `MEGACAPYBARA_DN_MULTI_MIN=1`, subject to the tested
capacity limit. Native attempt v19 reaches the original multi2 kernel and
finishes a 3,696-token prefill, then fails the first generation step with an
unsupported runtime operation. This routing has not passed DFlash inference.
