# MegaCapybara PTX translation handoff

## Resume this in the main conversation

The user wants to try the approaches below, in order, until we have something that works well on the Radeon AI PRO R9700. They explicitly stopped the side-session investigation and requested this file so the main conversation does not lose its history. Do not mistake the preliminary checks below for completed translation tests.

User instructions from this side conversation:

- Try the PTX conversion approaches in the listed order.
- Build work can be parallel, but GPU execution must be serial.
- The GPU is on the user's host, not exposed inside the default side-session sandbox.
- The user explicitly authorized stopping llama-swap for these experiments.
- Pause side-session experiments and put a self-contained handoff in `/opt/radiance`.

Immediate objective: translate an isolated recovered kernel, run it on `gfx1201`, verify its outputs, then measure its latency. Do not begin by trying to make the whole MegaCapybara engine work. A successful compilation is not proof of correctness or speed, and a faster selector does not by itself establish an end-to-end tokens/second gain.

## Current host and service state

**llama-swap was stopped in this side conversation.** The successful host command was:

```sh
flock -n /tmp/radiance-gpu-experiments.lock bash -c 'systemctl stop llama-swap.service && systemctl show llama-swap.service --property=ActiveState,MainPID --no-pager && /opt/rocm/core-10.0/bin/rocminfo | head -65'
```

It reported `ActiveState=inactive`, `MainPID=0`, and a loaded ROCk module. Do not assume this remains current: recheck before resuming. No restart was performed. The user had previously allowed the service to remain off during experimentation.

The exact service is `llama-swap.service`, unit file `/etc/systemd/system/llama-swap.service`. Before shutdown, its observed state was active with MainPID 4135021. The experiment lock was available.

Host-side execution is necessary for GPU access. Default sandbox checks incorrectly appeared to show no `/dev/kfd` or `/dev/dri`; the same checks through the approved host execution path showed:

- `/dev/kfd` exists.
- `/dev/dri/renderD133` points to `/dev/dri/by-path/pci-0000:03:00.0-render`.
- ROCm tools are under `/opt/rocm/core-10.0/bin` and `/opt/rocm/core-10.0/lib/llvm/bin`.
- The compiler identifies itself as AMD clang 23.0.0git.
- `libamdhip64.so.7` and `libamd_comgr.so.3` exist under `/opt/rocm/core-10.0/lib`.

The side session used `exec_command` with `sandbox_permissions: require_escalated` for the user-authorized service shutdown/GPU preparation and downloads. Do not interpret missing sandbox devices or DNS as missing host hardware or host connectivity. Use the main conversation's supported host execution path and permissions. Never bypass a policy denial.

Serialize **all GPU work**, including driver initialization, kernel compilation through a driver, tests, benchmarks, and whole-engine probes, with `/tmp/radiance-gpu-experiments.lock`. Recheck service state and existing experiment activity before changing anything. Avoid modifying production libraries, profiles, drivers, or system-wide library paths.

## Artifacts already available

Workspace: `/opt/radiance`.

Original MegaCapybara Linux v1.38 engine:

```text
/opt/radiance/build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara
```

Engine SHA-256:

```text
8711b19ae0dc136db545e577c045b3a908195c170b6f76c975d1417a18238843
```

Recovered artifacts:

```text
/opt/radiance/experiments/megacapybara/recovered-v1.38/
  README.md
  manifest.json
  host-symbols.json
  mc138_symbols.hpp
  mc138_kernel_args.hpp
  mc138_observed_layouts.hpp
  mc138_cpu_leaves.hpp
  ptx-000.ptx ... ptx-014.ptx
  LICENSE.MegaCapybara.txt
```

Read these existing notes first; do not repeat the original extraction:

- `experiments/megacapybara/binary-inspection.md`
- `experiments/megacapybara/recovered-v1.38/README.md`
- `experiments/megacapybara/extract_binary.py`

Important boundaries:

- MegaCapybara's public repository does not contain its inference-engine source. The Linux package is native ELF, **not Electron**.
- The unstripped binary exposed 4,729 host code symbols, but ordinary engine methods are not dynamic exports. Demangled parameter lists do not recover return types or object layouts.
- Fifteen reconstructed CUDA `.nv_debug_ptx_txt` modules expose 96 kernel parameter lists. These are **debug PTX**, not yet verified loadable modules. Reassembly, completeness, and execution remain untested.
- Sixty generated argument-carrier types are available. `addresses()` gives CUDA-style per-argument addresses; it is not a complete portable engine ABI.
- Three tiny audited CPU scratch-size helpers passed 162 checks in the parent work. That is unrelated to GPU translation or inference performance.
- Radiance's AMD kernels are source-available HIP in `libr4d/`; speculative coupling sources are in `plugin/spechub/`. Radiance is not using extracted MegaCapybara GPU kernels in production.

## ZLUDA download completed in this side conversation

Isolated temporary directory:

```text
/tmp/mc-ptx-translation-XhgeSG/
  zluda-release.json
  zluda-linux-v6.tar.gz
  zluda/
```

Official release metadata reported stable tag `v6`, published `2026-06-29T08:45:19Z`.

Download URL:

```text
https://github.com/vosen/ZLUDA/releases/download/v6/zluda-linux-3fe12063.tar.gz
```

Archive size: 41,488,818 bytes. SHA-256, checked locally and matching GitHub's release digest:

```text
d9fd9893abaf3206c56d3eb25f0475c6327aa8de8e77f21be8a24f275556c3e1
```

Default-sandbox `curl` failed DNS. An approved host-side download worked. GitHub metadata URL was `https://api.github.com/repos/vosen/ZLUDA/releases/latest`.

Extraction populated `zluda/`, but plain `tar -xzf` returned ownership-restoration errors for UID/GID 1001 in the sandbox. If re-extracting into a fresh directory, use `tar --no-same-owner -xzf ... -C ...`; validate contents rather than treating that extraction as a clean success. Do not overwrite unrelated directories.

The v6 package contains `libcuda.so`, `libcuda.so.1`, `libnvcuda.so`, `ptxas`, `zluda_precompile`, `zluda_ld`, CUDA-library shims, and tracing libraries. **It does not contain `zoc`.** Do not waste time assuming the stable archive includes that offline compiler.

Observed help:

```text
ptxas -o=ARG [--warn-on-spills] [-v] ([-lineinfo] | [--lineinfo]) [--gpu-name=SM] [-O=ARG] ARG
zluda_precompile [-d=ARG] [--follow-links] ARG
```

`zluda_precompile` describes its input as a directory or file to scan for CUDA binaries and precompile. Do not assume it directly accepts arbitrary standalone PTX. The `ptxas` wrapper's behavior also has not been checked.

`zluda_ld --help` segfaulted **inside the default sandbox**. No engine was passed to it. This does not establish GPU incompatibility; avoid treating it as a valid loader test.

`libcuda.so` directly depends on `libamdhip64.so`, libstdc++, libc, libm, etc. CUDA driver exports include `cuInit`, `cuDeviceGet`, `cuCtxCreate_v2`, `cuModuleLoadData*`, `cuModuleGetFunction`, `cuLaunchKernel`, `cuMemAlloc_v2`, `cuMemFree_v2`, and HtoD/DtoH copy APIs. Inspect exact symbols and declare proper ctypes/C ABI types before calling. Keep loader paths and caches experiment-local. Compatibility between this ZLUDA release and the host ROCm installation is untested.

**No ZLUDA kernel was compiled or launched. No HIP reconstruction was written. No translated-kernel benchmark exists yet.** Only archive/helper inspection and host preparation were completed before the user requested this handoff.

## Approaches to try in order

### 1. ZLUDA offline translation

ZLUDA's upstream source has a standalone offline compiler named `zoc`:

- https://github.com/vosen/ZLUDA/blob/master/compiler/Cargo.toml
- https://github.com/vosen/ZLUDA/blob/master/compiler/src/main.rs
- https://github.com/vosen/ZLUDA/tree/master/ptx

The inspected source accepts a PTX filename and `--arch`, translates PTX into LLVM IR, writes `.ll`, then compiles for the AMD target. The Cargo package describes `ZLUDA offline compiler`, declares binary `zoc`, and has `debug_only = true` in its ZLUDA metadata. Upstream master was inspected through web tools, not cloned or pinned; pin the source revision used for an actual build.

Find an appropriate prebuilt compiler or build it separately from production. Use target `gfx1201`. Check Rust/LLVM requirements rather than assuming the system LLVM is compatible. Rust 1.93.1 and a Cargo registry cache were present in the sandbox; dependency completeness is unknown.

Extract a single selector kernel with its required declarations and dependencies into a **new** experiment artifact; preserve the original PTX and record the transformation and hashes. A whole module may fail on unrelated matrix instructions, so isolate the entry before concluding that its operations are unsupported.

Do not use `--ignore-errors` for correctness tests: the inspected implementation explicitly permits ignoring unsupported-instruction parse errors. Do not blindly lower `.version` or change `.target` and call that a valid translation.

If obtaining/building `zoc` becomes disproportionate, record the concrete blocker and proceed to approach 2; do not claim ZLUDA translation itself failed just because the stable archive omits `zoc`.

### 2. ZLUDA runtime compilation and execution

Start with a small independent driver-API harness that loads the isolated PTX through ZLUDA, allocates only test buffers, launches the kernel, and reads results back. This bypasses the whole engine's object-layout and host-runtime dependencies while exercising the runtime translator.

Validate a tiny known CUDA/PTX kernel first to separate installation/driver problems from recovered-PTX problems. Then test the recovered selector. Use bounded timeouts, nonzero-error checks on every API, explicit buffer sizes, canaries, deterministic fixtures, and resource cleanup. Keep both success and failure receipts.

Only consider launching the whole MegaCapybara engine after isolated kernels work and its CLI/runtime requirements are understood. Do not run the supplied desktop launcher or its package-installing shell bootstrap. Do not patch system CUDA/HIP libraries or install global compatibility shims.

Project: https://github.com/vosen/ZLUDA

### 3. Reconstruct selected HIP kernels from PTX

If automatic translation is blocked or performs poorly, recover the algorithm and implement an editable HIP equivalent in the experiment directory. This is manual semantic reconstruction, not recovery of original CUDA source.

Start with selector/sampling operations. Preserve buffer indexing, integer RNG mixing, reduction order, rounding, and explicit FMA behavior where they matter. Validate against an independently derived reference; where possible compare to original PTX on NVIDIA hardware, but do not assume such hardware is available here. Floating-point approximation differences require explicit tolerances and probability-law tests, not only one seed matching.

A practical hybrid may be best: translated or reconstructed selector/control kernels plus Radiance's existing AMD matrix kernels. That is an experimental integration proposal, not established MegaCapybara engine parity.

### 4. SCALE

SCALE documents compiling CUDA source containing supported inline PTX to AMD code:

- https://docs.scale-lang.com/stable/examples/ptx/
- https://docs.scale-lang.com/unstable/manual/comparison/

Its example demonstrates `add` and `lop3`. This does not establish support for complete extracted `.entry` modules or Blackwell matrix instructions. Check standalone-module input support, instruction coverage, licensing, and exact `gfx1201` support before investing. Wrapping selected PTX in new CUDA source is a possible adaptation, not a tested capability for these artifacts.

### 5. CPU translation or emulation

Use a narrow interpreter/CPU reconstruction as a correctness reference if useful, not as the inference-speed solution. GPUOcelot documents PTX 2.2/Fermi support, CPU LLVM JIT and a historical AMD CAL backend, not modern PTX 9.0/RDNA4 compatibility:

https://github.com/gpuocelot/gpuocelot

Do not spend time treating that old AMD backend as a current ROCm port.

LLVM's stock NVPTX backend generates PTX from LLVM IR; it is not a general reverse PTX-to-LLVM translator. A frontend such as ZLUDA's is needed for that direction:

https://llvm.org/docs/NVPTXUsage.html

## Best initial kernels and known instruction obstacles

Use `experiments/megacapybara/recovered-v1.38/ptx-010.ptx` for the Qwen38 draft-family kernels. The file starts with `.version 9.0`, `.target sm_120a`, `.address_size 64`.

Qwen38 selector pairs, beginning at approximately line 10:

```text
_ZN12megacapybara7kernels6dflash21selector_pairs_kernelEPKfPKiS3_PKtS7_S5_PKNS0_13dflash_common10DraftTableEPf
```

It has eight 64-bit pointer parameters and `.maxntid 256`. Its body ends before the following `norm_rows_kernel` entry, around line 190. It contains float arithmetic/FMA, bf16 values expanded by bit shifts, shared storage, a block barrier, and 32-lane butterfly shuffles. It is a better initial translation target than the matrix kernels. Recover grid dimensions and buffer contracts before launching; `.maxntid` is a maximum, not a complete launch configuration.

Qwen38 selector walk begins at approximately line 5996, has twelve 64-bit pointer parameters, `.maxntid 256`, and about 1,048 body lines. It uses local/shared memory, probability calculations and keyed integer mixing. Friendly carrier aliases are `mc138::Qwen38SelectorPairsArgs` and `mc138::Qwen38SelectorWalkArgs`.

The partial observed walk-parameter stride is 24 bytes: f32 at offsets 0 and 4, u64 at 8, u32 at 16, four unobserved bytes at 20. The last bytes are not established padding. Offset 0 feeds a score divisor; offset 4 a probability-threshold branch; offset 8 integer mixing; offset 16 a copy-bypass branch. Do not invent original field names or assume the threshold's host configuration.

The recovered module set also contains these harder operations:

```text
mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0
mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e4m3.f32.ue8m0
mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
ldmatrix.sync.aligned.*
cp.async.cg.shared.global*
cp.async.commit_group
cp.async.wait_group
cp.async.mbarrier.arrive.noinc.shared::cta.b64
mbarrier.arrive.shared::cta.b64
mbarrier.init.shared::cta.b64
```

These are observed instructions, not evidence that a given translator supports them. Efficient matrix-fragment mapping and synchronization on AMD are separate from parsing the PTX. Merely changing target strings will not solve that.

## Definition of a useful result

For each approach, record exact source/release hashes, toolchain versions, commands, transformed input hashes, stdout/stderr, and outcomes. Separate:

1. Parsed or assembled successfully.
2. Produced AMD code for `gfx1201`.
3. Loaded and launched on the actual R9700.
4. Passed independently checked fixtures, edge cases, and memory-safety checks.
5. Delivered worthwhile steady-state kernel latency against an appropriate baseline.
6. Improved end-to-end Radiance performance without changing the intended sampling law.

Do not call steps 1–3 alone “works well.” Report compilation time separately from steady-state runtime. If no approach meets the gates, leave a precise blocker and artifacts rather than claiming success or silently changing semantics.

Keep work in a new local experiment/build directory. Check dirty state and preserve unrelated main-thread edits. No production integration or commit is authorized by this handoff alone. No new experiment code was written in the side session before this file.

## Relevant parent-thread context

The parent already promoted DFlash2 conditional top-16 probability coupling to the default production path, rebuilt the production bundle, and validated it. Reference commit: `4f513ad`, subject `Promote DFlash2 coupling and add reproducible MegaCapybara inspection`. Recheck HEAD/current files rather than assuming the main conversation has not advanced.

Production bundle is `build/dflash2-production`; configured kernel hierarchy is `libr4d,spechub,libref`. The optional AVX backend was excluded after an existing schema mismatch. Do not overwrite this working bundle during PTX experiments.

Counterbalanced serving measurements from the parent:

- Sampled fixtures pooled: 81.3853 to 90.0633 tokens/s, +10.6629%.
- Thinking fixture: 67.8969 to 82.2349 tokens/s, +21.1174%.
- Greedy pooled: 92.5506 to 92.3197 tokens/s, essentially unchanged.
- These were fixed-length/truncated fixtures, not completed-task quality measurements or proof of sustained 100–200 tokens/s.

The draft forest remains shadow-only, not real tree serving. Its target-state/KV/GDN branching and commit semantics still need implementation. Shadow tokens-per-round improvements are not serving-speed measurements and must not be multiplied into the observed coupling gain as a forecast.

Useful parent artifacts:

- `experiments/megacapybara/results/20261030-e5-report.md`
- `experiments/megacapybara/forest-implementation-brief.md`
- `experiments/megacapybara/results/20261030-production/live-retry/receipt.json`
- `deploy/radiance-update/dflash2/README.md`
- `deploy/radiance-update/dflash2/build.json`
- `docs/megacapybara-bandwidth-research.md`

The previous confusion about source availability was explicitly corrected with the user. Be precise: recovered PTX and symbol evidence are now available, but full source, full engine ABI, translated-kernel correctness, and AMD performance are not established.
