# Unchanged MegaCapybara through CUDA translators

2026-10-30 initial translator experiment, extended with genuine weights and
native inference on2026-10-31. The byte-identical v1.38 executable now passes
live target-only checks and a bounded linear DFlash2 pipeline on R9700 through
ZLUDA v7 plus explicit compatibility adapters. The branching trial also passes
HTTP HELLO/JSON checks after actual nonchain16-node verification and alternate
path commit during warmup. Both original held-out long prompts also return
64-token capped reasoning responses. Exact same-Tiny greedy comparison and
the shared foreground launcher live smoke remain pending.

See the [target milestone](target-milestone.md),
[linear DFlash2 milestone](dflash-milestone.md),
[branching forest report](forest-milestone.md), and [compatibility progress](compatibility-progress.md) for evidence and limits.
The [real-weight follow-up](live-inference.md) preserves earlier failures.
Plain translator loading still fails the native RTX5090-only guard; the
alternative hetGPU runtime did not reach a usable AMD execution path.

The executable SHA256 stayed
`8711b19ae0dc136db545e577c045b3a908195c170b6f76c975d1417a18238843`
before and after every structured probe. Later probes use byte-identical
copies under `/tmp`, retaining a copy of the original settings. No production
runtime, service, model bundle, or application code was replaced. Every GPU
attempt uses `/tmp/radiance-gpu-experiments.lock` and bounds its process group.
Completed trials release their GPU ownership; the current forest trial remains
active until its requested API fixtures complete.

## Results and boundaries

| Runtime / diagnostic | Observed result | Evidence |
| --- | --- | --- |
| Official ZLUDA v6, ordinary loader | CLI help works; GPU initializes; hardware guard rejects R9700, advertised SM 8.8 / 32 SMs | [v6 receipt](../results/20261030-unchanged-engine-zluda-v6/receipt.json) |
| Official ZLUDA v7-preview.19, ordinary loader | Hardware guard rejects R9700, advertised SM 8.5 / 32 SMs | [v7 receipt](../results/20261030-unchanged-engine-zluda-v7/receipt.json) |
| v7 plus name and SM-version identity shim | Guard still rejects because it also requires 170 multiprocessors | [partial identity diagnostic](../results/20261030-unchanged-engine-zluda-v7-identity/receipt.json) |
| v7 plus name, SM-version and SM-count identity shim | Original GPU read probe executes; native program then requires a model file | [full identity diagnostic](../results/20261030-unchanged-engine-zluda-v7-identity170/receipt.json) |
| Same shim; original 1 MiB container prefix | File-length validation correctly rejects the truncated container | [truncated-input receipt](../results/20261030-unchanged-engine-zluda-v7-header-only/receipt.json) |
| Same shim; metadata prefix with sparse zero payload; documented `--check --no-weights` | **Exit 0**, original GPU read probe plus native capacity plan | [planner receipt](../results/20261030-unchanged-engine-zluda-v7-metadata-sparse/receipt.json), [output](../results/20261030-unchanged-engine-zluda-v7-metadata-sparse/stdout.log), [synthetic input description](../results/20261030-unchanged-engine-zluda-v7-metadata-sparse/model-input.json) |
| Official hetGPU `intel` prebuilt plus actual Level Zero loader | Aborts in unimplemented `cuGetProcAddress_v2`, before GPU initialization | [release receipt](../results/20261030-unchanged-engine-hetgpu-intel-release/receipt.json), [backtrace](../results/20261030-unchanged-engine-hetgpu-intel-release/stderr.log) |
| hetGPU AMD source build | LLVM21 bridge compiles; AMD runtime fails with 13 source/API-interface errors | [build receipt](../results/20261030-unchanged-engine-hetgpu-build/receipt.json), [compiler log](../results/20261030-unchanged-engine-hetgpu-build/build-v3.log) |
| v7 plus identity shim; genuine tiny model, graphs on | Loads 790 blobs with checksums OK; API responds with incoherent tokens; rejected as incorrect execution | [real-weight receipt](../results/20261030-unchanged-engine-live-v1/receipt.json) |
| Same genuine model, official API trace, native graphs disabled | Native engine exposes `ring step: launch (no graphs): named symbol not found`; HELLO request ends with error | [no-graphs receipt](../results/20261030-unchanged-engine-live-trace-no-graphs/receipt.json), [operational errors](../results/20261030-unchanged-engine-live-trace-no-graphs/trace-errors.json) |

Recovered native `require_rtx5090(int)` at `0xbc0f0` checks CUDA driver >=13000,
SM 12.0, exactly 170 multiprocessors, and a name containing `RTX 5090`.
[Its disassembly](../results/20261030-unchanged-engine-zluda-v7-identity/hardware-guard.asm)
grounds the identity diagnostic. `identity_audit.c` uses glibc `LD_AUDIT` to
interpose only `cuDeviceGetName`, compute-capability queries, and the
multiprocessor-count attribute, including function pointers obtained through
`cuGetProcAddress` / `_v2`. It does **not** supply Blackwell instructions,
replace kernels, fake successful launches, or patch executable memory.
It does deliberately report an inaccurate GPU identity; the ordinary-loader
results above remain separate.

The successful planner screen reports 12.70 GiB decoder/head weights,
1.33 GiB workspace, one conversation, 1024 requested tokens, and a 643516-token
largest planned context under its memory assumptions. These are the original
host planner's estimates, not validated allocations or AMD memory economics.
The original probe reports about 635 GB/s. Its spoofed SM-count affects launch
configuration, so this is execution evidence, not a representative bandwidth
baseline or throughput prediction.

The initial metadata-only input contains the official first 1048576 bytes of
`qwen3.8-27b-tiny.mcapy`, followed by sparse zeros out to its declared
16594763776-byte file size. No weight tensors were downloaded or loaded.
The native program's documented `--no-weights` mode and `--check` were used;
those planner checks issued no inference requests or generated tokens.
The [later real-weight attempt](live-inference.md) supplies a genuine model
but exposes missing kernel and API compatibility. Those early failures predate the working target/linear DFlash2 paths above.
Remaining routes, broad quality, sampling parity and sustained/concurrent
validation remain separate gates.

The first successful diagnostic wrote an identity-labelled
`cache/machine.json` beside the original release. Its exact contents were
preserved in that receipt directory, then that newly created file was removed.
Subsequent diagnostics use an isolated byte-identical executable copy, so
all generated machine caches stay under `/tmp` and their receipts.

## Other translator candidates

[ZLUDA's official Linux instructions](https://zluda.readthedocs.io/stable/)
support ordinary `LD_LIBRARY_PATH` loading. The newer official
[v7-preview.19 release](https://github.com/vosen/ZLUDA/releases/tag/v7-preview.19)
was installed under `/tmp/mc-unchanged-translators/zluda-v7/zluda`, without
replacing the previously working v6. Archive SHA256:
`160f29f32484ac356bb4e2dbcdcc4135a321450e39196a9d8779ee734527f639`.
[Release metadata](../results/20261030-unchanged-engine-zluda-v7/runtime-release.json)
pins the downloadable artifact.

[hetGPU](https://github.com/Multi-V-VM/hetGPU) is a genuine additional PTX
runtime candidate derived from ZLUDA. The only official prebuilt inspected
targets Intel and links Level Zero, so its startup failure is not a tested
AMD backend verdict. Its runtime SHA256 is
`9fa89010f4fa4a2423af3fd60f775ba2fe3eb6f6eca4d5641f43ac1110f1f452`.
The separate AMD build used branch `tmatmul`, commit
`67bef2966eed98a4e4cb9634f6310ed0b46d03ed`, isolated Ubuntu LLVM21 development
files, and llvm-sys211.0.0 at the absent submodule path. Two build-only fixes
are recorded in [the patch](../results/20261030-unchanged-engine-hetgpu-build/local-build-support.patch):
add the local Level Zero loader search path and disable conflicting Intel
defaults when enabling AMD. No runtime functional code was changed. Remaining
errors include missing AMD context/primary-context/launch wrappers and stale
PTX-module interfaces. No AMD runtime library was produced. The harness sets
`HETGPU_STRICT=1` because current source otherwise returns success for some
unimplemented entry points; the older release instead panics at its missing
entry point.

[SCALE](https://docs.scale-lang.com/stable/) and
[chipStar](https://github.com/CHIP-SPV/chipStar) compile CUDA/HIP source to
other GPU targets; their advertised workflows do not supply a demonstrated
unchanged Blackwell executable/PTX-loading route here. They were researched,
not execution-tested or rejected for native source ports.
[GPUOcelot](https://github.com/gpuocelot/gpuocelot) is a genuine PTX JIT, but
its documented feature contract is PTX2.2/Fermi with the older CAL AMD backend.
It was not installed or measured as a current RDNA4/PTX9 runtime.

## Reproduction

Compile the optional diagnostic shim explicitly:

```sh
cc -std=c11 -O2 -Wall -Wextra -fPIC -shared \
  experiments/megacapybara/unchanged-engine-translators/identity_audit.c \
  -o /tmp/mc-unchanged-translators/identity_audit-v2.so
```

Ordinary-loader probe (needs GPU-visible host execution):

```sh
python3 experiments/megacapybara/unchanged-engine-translators/probe.py \
  --runtime /tmp/mc-unchanged-translators/zluda-v7/zluda \
  --isolated-copy --timeout 15 \
  --out experiments/megacapybara/results/NEW-unchanged-engine-plain
```

The harness locks the GPU nonblocking, pins the original ELF hash, bounds and
kills its process group, records loader settings and runtime hashes, and
keeps ordinary loading separate from optional `--audit PATH`. For the planner
reproduction, pass the explicitly synthetic `--model` path recorded in the
successful receipt plus `--audit /tmp/mc-unchanged-translators/identity_audit-v2.so`.
Never use the sparse metadata-only input to claim inference or quality results.

FP6 drafter follow-up: [correctness failures, scalar reconstruction and real-checkpoint gates](fp6-compatibility.md). The linear live gate is recorded below; broader forests and quality are separate.

Native DFlash feature-history compatibility: [exact runtime copy failure and validated multirow repair](compatibility-progress.md#native-feature-history-copy-failure-and-multirow-repair). The subsequent ctx1024 trial passed the bounded live generation gate.

Completed bounded native linear DFlash2 pipeline: [HTTP correctness, actual speculative rounds, exact runtime and remaining gates](dflash-milestone.md).

Staged user-run configuration and foreground launcher: [restore, launch and live-smoke status](run-native.md).
