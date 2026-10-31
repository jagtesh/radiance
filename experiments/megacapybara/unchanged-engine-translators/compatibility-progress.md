# Native compatibility progress, 2026-10-31

The native ELF remains byte-identical. These experiments explicitly change
the CUDA compatibility layer: diagnostic hardware identity, launch adaptation,
and hash-selected transformed PTX. They do not establish an unchanged runtime
or unchanged native execution. Target-only and linear DFlash2 integration now
have bounded correct generation evidence. The branching trial also passes
HTTP HELLO/JSON after observed nonchain16-node verification and alternate-path
commit. Both original long prompts pass64-token capped generation; exact
same-Tiny greedy parity and the shared launcher smoke remain pending.

## Launch adaptation

`launch_compat_audit.c` uses official CUDA 13.4 driver definitions and static
layout assertions. It removes only
`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`. With an explicit
stream and no remaining attributes it calls the translator's actual
`cuLaunchKernel`, preserving normal same-stream ordering. Default-stream
sentinels and other attributes remain on the original extended API. All real
errors propagate.

This is necessary because v7 returns `CUDA_ERROR_NOT_SUPPORTED` for the
native extended launch path, including `_ptsz`. The
[GPU comparison](../results/20261030-unchanged-engine-launch-gpu/)
checks legacy, extended and per-thread extended launches using dependent
kernels on one stream, 257 output values, guards and immutable inputs.
All three paths pass with the shim; the ordinary extended paths return 801.
CPU checks also cover other attributes, default streams and error propagation.

## Hash-pinned library substitution

`library_override_audit.c` hashes the original fatbin header and complete
payload. Only a matching `<hash>.ptx` with a verified SHA256 sidecar is
substituted. Other modules pass through untouched; malformed replacements
fail. Buffers remain alive for the process lifetime, and the original load
options and real return codes are preserved.

The [real GPU substitution check](../results/20261030-unchanged-engine-library-gpu/substitution-preserved.log)
passes guarded, dependent integer kernels after replacing one known fatbin
with pinned PTX. The initial probe omitted
`CU_LIBRARY_BINARY_IS_PRESERVED` and correctly exposed ZLUDA's unsupported
eager-library path. Adding that option to the probe fixed it. Native already
supplies this option; the native hook does not add it.

## Native route and current gate

CPU disassembly identifies native controls for a diagnostic path:
`MEGACAPYBARA_NO_GRAPHS=1`, `MEGACAPYBARA_PREFILL_ROWS=1`,
`MEGACAPYBARA_GEMM_ROWS=95`, `MEGACAPYBARA_MK=0`, BF16 activations and
16/16 KV. These reduce dependence on unsupported large GEMM/TMA routes;
they do not prove all such routes are avoided. Native's minimum context is
1024, and its startup performs several warmup prompts.

The first combined
[lowered-module native attempt](../results/20261030-unchanged-engine-lowered-v3/receipt.json)
loaded all 790 genuine weight blobs and passed checksums, then segfaulted
before either replacement module was reached. The
[gdb backtrace](../results/20261030-unchanged-engine-compat-audit/native-backtrace.log)
identifies OpenSSL 3 EVP provider discovery inside `SHA256()` in the audit
namespace. Hook v2 uses direct `SHA256_Init/Update/Final` primitives instead;
the known `abc` digest and loader tests pass. Native subsequently passes this
point and reaches the full015 replacement. This was a startup compatibility
failure, not a numerical failure of the validated lowerings.

The selected replacements are generic module 015, small MXF GEMV v3, and
generic module 019, TF32-lowered DeltaNet. Their exact original and replacement
hashes are in
[the mapping receipt](../results/20261030-unchanged-engine-compat-audit/override-mapping-v3.json).
The main workstream independently checks instruction and whole-kernel
correctness; native use still requires the HELLO gate before longer fixtures.

The
[completed v2-hook run](../results/20261030-unchanged-engine-lowered-v3-hook-v2/receipt.json)
loads the real model, resolves the full-module small GEMV and starts the API
after about234 seconds. Some native warmups generate40,16 and24 tokens;
another warmup and the actual HELLO request fail with non-finite logits.
HELLO returns zero output tokens and finish reason `error`. The template
contains an empty closed thinking block, so this failure is not an exhausted
reasoning budget. No long fixture was attempted. A live counter snapshot
records134524 actual rewritten launches with zero launch errors; this does
not establish numerical correctness or rule out missing work elsewhere.

## First-bad-tensor diagnostic

`tensor_audit.c` uses the native `MEGACAPYBARA_NO_PDL=1` path and activates
tensor scanning only after the API is ready, immediately before HELLO.
It maps resolved kernel handles, waits for actual small-GEMV launches, reads
the output and captures the first non-finite output with X and scales.
It never modifies a tensor or converts an API error into success.

The native no-PDL path selects ordinary `cuLaunchKernel_ptsz`, which v7 also
rejects. The first native diagnostic was stopped after this specific failure.
Tensor hook v3 therefore forwards explicit-stream ordinary launches to the
real legacy entry point, preserving every default-stream sentinel. It does
not rewrite PDL attributes. Resolving the actual legacy export requires the
existing loaded runtime's GNU symbol table: `dlsym` can return an already
audited wrapper. The failed v2 detector self-test exposed that recursion;
it was repaired before any native run used that version.

The
[v3 GPU self-test](../results/20261030-unchanged-engine-tensor-gpu-v3/self-test.log)
passes sentinel suppression, finite output, exact deliberate-NaN capture,
ordinary per-thread API forwarding, output guards and input immutability.
CPU tests cover default-stream preservation, launch dimensions, arguments
and real error propagation. The v3 observer only covered ordinary launches
and captured nothing in the native decoder: actual native launches still
use `cuLaunchKernelEx` with zero attributes when no-PDL is enabled. Its empty
capture is not numerical evidence. The v9 observer covers both ordinary and
extended APIs, delegates extended configurations unchanged and captures
complete16-row weight groups. Native early-launch logs confirm real small
GEMVs reach this observer.

The final query wrapper also distinguishes `cuGetProcAddress` flags0 and2,
whose unsuffixed symbol names select different stream semantics. Earlier
instrumented builds shared an original function pointer between these
queries; the final build retains distinct legacy/per-thread originals.
Nested tracer/backend observation is suppressed so each launch scans once.
GPU probes reproduce native query flags, extended observation and full-group
capture; CPU probes preserve unknown attributes and all real return values.

The v9 warmup diagnostic activates on the824-token prompt's native log and
stops after a complete first-bad capture. Activation is polled every0.5s, so
this identifies the first observed bad GEMV after activation, not necessarily
the first bad instruction in the entire engine. It is a warmup attribution
test, not a completed HELLO inference or performance test.

The main workstream provides a separately validated source-blob matcher and
dense CPU decoder. Matching a prefix to the model does not prove complete
VRAM weight equality.

## Captured failure: activation is already NaN before the head

The
[v9 warmup diagnostic](../results/20261030-unchanged-engine-warmup-tensor-v9/diagnosis.json)
captured scan99: the FP4 head GEMV, N248320, K5120, split2560 with atomic
accumulation. All248320 output values are NaN. Stream synchronization and
device-to-host copies returned success. The capture completed before the
experiment stopped, and the API/HELLO gate was not attempted in this run.

All5120 X bytes are `0x7f`, the FP8 NaN code; all160 input scale bytes are
127, unity. The captured16-row VRAM weight group and scales are entirely
finite and match `head.w` and `head.s` in the original model byte-for-byte.
The
[independent dense CPU decoder](../results/20261030-unchanged-engine-warmup-tensor-v9/independent-dense-reference.json)
also produces NaN with both FP64 and serial FP32 arithmetic. This identifies
an already-invalid activation vector before this head GEMV. It does not
attribute the cause to the MXF lowering. Missing earlier work, runtime state
and upstream numerical defects remain open.

The v10 observer records every real kernel-lookup failure and launch
error, plus successful canonical producer-kernel mappings. It adds bounded
post-kernel scans of the recovered embedding, add/norm/quant and SiLU/quant
ABIs. Mutable residual captures are explicitly post-kernel data; they are
not claimed to preserve the original pre-kernel input.

The
[v10 native producer diagnostic](../results/20261030-unchanged-engine-warmup-producer-v10/diagnosis.json)
finds an earlier failure in the eight-row tail: `add_norm_quant_kernel`
has40960 NaN post-residual floats and40960 NaN quantized bytes, while its
separate addition input is exactly40960 zeros. Earlier16-row norm and SiLU
observations were finite. Successful stream synchronization/readback does
not explain where the NaNs first entered the residual.

Explicit audit logs confirm actual requests fail to resolve PIPE projection
variants for formats1/4, template arguments4,1,false,false; clustered
DeltaNet chunk8/16 variants; and BF16 attention verify0,0. These missing
operations remain correctness blockers even when some warmups produce
finite tokens. Native generation has not passed the basic HELLO gate.

The FP8/sequential-flag countercheck proves the flag does not redirect the
actual short-prefill caller. The native caller, original per-token recurrent
fallback, independent numerical tests, and exact adapter comparisons are
recorded in [the DeltaNet dispatch report](native-deltanet-dispatch.md).
Both chunk template booleans require CUDA clusters; false variants are not
an unclustered fallback. The original format4/group4 PIPE host launch
requests 66864 dynamic shared bytes, requiring AMD resource-contract review.

The original unclustered recurrent sequence passed 24 independent numerical
cases. The corrected v17 hash-selected native ABI adapter passed 48 additional
cases with bit-exact output and state equality to direct original launches.
Its fixture independently verifies the original count-argument use; earlier
synthetic fixtures that reversed count/offset arguments are superseded.
The full attention module, with validated missing-load lowering across all
affected entries and compacted selected attention storage, passed 12 dense
CPU comparisons through the actual fatbin/hash hook and resource adapter.
[Attention adapter receipt](../results/20261031-unchanged-engine-attention-adapter-gpu-v2/receipt.json).

The first combined native v15 attempt was explicitly stopped after the
adapter rejected a native zero-count/non-null attribute pointer. It did not
pass inference. The adapter's pointer check was narrower than CUDA's
zero-count semantics; the correction is separately tested before retry.
[Stopped attempt](../results/20261031-unchanged-engine-native-target-v15/receipt.json).


The corrected v17 combined target path now passes real HTTP HELLO and a
completed arithmetic/JSON task after all native warmups. This supersedes
the earlier target-only failure while preserving its receipts.
[Target milestone and limits](target-milestone.md).

## Capture-safe observer and one-row copies

The v18 DFlash constructor recorded verification launches in a CUDA graph even
with NO_GRAPHS enabled. The diagnostic now queries the real stream capture
status and skips readback, synchronization and execution counters for active,
invalidated or unavailable capture status. A real GPU regression enabled the
sentinel during capture, then successfully ended, instantiated and launched
the graph. Subsequent direct finite/intentional-NaN launches and all input
guards behaved correctly. No capture success or tensor value was fabricated.

An opt-in `MC_COPY2D_ONE_ROW=1` adapter handles a genuine translator limitation:
a real device-to-device 2D async copy returning NOT_SUPPORTED, with height1,
can become a real 1D async copy of the computed row addresses on the original
stream. Modern/legacy structure ABIs and stream flags are distinguished;
other layouts, errors, overflow and disabled mode retain the original result.
Six real GPU cases passed direct/captured copies with differing offsets,
pitches and widths; complete4096-byte source/destination guards matched.
[Capture/copy gates](../results/20261031-unchanged-engine-capture-copy-gates-v1/receipt.json).

A separate observer recognizes only the original generic selector-walk ABI.
It checks the first sequence's seven conditional distributions and optional
selected masses after real synchronization. Bypass leaves those outputs
unwritten and is explicitly skipped. Four unchanged original-kernel cases
passed independent CPU-law and guard checks with observation enabled, covering
greedy/sampled/nucleus, optional-null mass, three sequences and bypass. This
is bounded observer validation; actual native DFlash proposals remain pending.
[Proposal gate](../results/20261031-unchanged-engine-proposal-gate-v1/receipt.json).


## Native feature-history copy failure and multirow repair

The v19 DFlash attempt loaded both real checkpoints and completed a 3696-token
prefill. Its first generation step failed with operation-not-supported before
any speculative round. Successful history-kernel submissions establish routes
only: their input feature copies were not yet validated, so history contents
and DFlash inference are not accepted.

A hardware breakpoint on the original CUDA13.0 runtime TLS error setter catches
the first actual801 write before warmups. The stack identifies ignored
`cudaMemcpy2DAsync` inside `Decoder::forward`, while constructing verification
graphs. Native target features use width/srcPitch20480, dstPitch102400, five
tap offsets, and height equal to the forward row count. The preceding one-row
metadata adapter did not cover these height2/16 interleaving copies.
[Exact runtime attribution](../results/20261031-unchanged-engine-exact-error-v1/first-cudart-801.json).

`MC_COPY2D_ROWS=1` explicitly adapts only real NOT_SUPPORTED device/device copies
with bounded, completely validated row extents. It enqueues actual 1D copies
in row order on the same stream, preserving capture and every untouched gap.
Real row failures propagate immediately. Other layouts and errors retain the
original result; no tensor or success return is fabricated.

Thirty-four driver GPU cases cover direct/captured copies, all five native tap
offsets, heights1/2/16, and small unequal pitches/offsets. Four matching official
CUDA13.0 runtime cases cover native H2/16 copies and capture, with last-error0.
Every source, destination and gap byte matches an independent host copy oracle.
CPU cases additionally cover all-row overflow rejection and first real row
failure propagation.
[Focused gates](../results/20261031-unchanged-engine-multirow-copy-v1/receipt.json).

The exact auditv23, source, official header and reproducible build are archived
in [the runtime snapshot](../results/20261031-unchanged-engine-copy-runtime-snapshot-v1/manifest.json).
The ctx1024 DFlash follow-up keeps PREFILL_CHUNK16, the validated v6 PTX mapping,
and the hardware runtime801 watch throughout startup and API checks. Its native
constructor now completes verification graph preparation and reaches warmup;
the completed follow-up now passes normal HTTP HELLO/JSON with real speculative
rounds. This supersedes the earlier linear DFlash failure, while native branching
forests and long prompts remain separate gates. No performance claim applies.
[Native retry](../results/20261031-unchanged-engine-linear-dflash-v20/receipt.json).

Completed v20 results and limits are recorded in [the native linear DFlash milestone](dflash-milestone.md).

The subsequent context4096 branching trial also completes both HTTP short
checks and both original held-out long prompts at explicit64-token output caps.
Actual parent metadata/alternate commit and complete accepted-token captures
are recorded in [the branching forest report](forest-milestone.md). This is
bounded execution evidence, not completed long-task quality, concurrency or
representative performance.
