# Can one process own VRAM and hand it to others? (feasibility probe, 2026-11-15)

Question for the `radiance manager` (docs/MANAGER.md): can the manager be the real VRAM allocator
on this machine? It would create the physical memory, workers would map it into their own address
space, and the memory would outlive a worker's exit, so weights and KV survive worker restarts and
workers can share weights.

**Answer: yes, with `hsa_amd_vmem_*` and dma-buf fds, and one hard rule.** A process that unmaps
shared memory must run the Stage 5 flush (allocate, map, free a 2 MiB ordinary buffer) before it
maps anything again or tells the manager the memory is free. Without the flush, the unmap TLB
defect (MEMORY_PRESSURE.md Stage 5 notes) now reaches across processes. It corrupts shared memory
the manager still holds, and pages the manager gives back.

Machine: R9700 (gfx1201), kernel 7.0.14-15-pve in LXC, ROCm core 10.0. Live Swift (and later a
second model) was resident on the card throughout. Allocations were 2 GiB or less; card tests ran
under `/tmp/radiance-deploy.lock`.

## The probe

- `tools/vmem-share-probe/` (native Rust; bindgen on `hsa.h`/`hsa_ext_amd.h`): **M**, the owner.
  It runs plain HSA and makes no HIP call. It creates handles (`hsa_amd_vmem_handle_create`),
  exports them (`hsa_amd_vmem_export_shareable_handle` → dma-buf fd), and passes the fds over a
  `SOCK_SEQPACKET` unix socket with `SCM_RIGHTS` to workers it fork+execs.
- `tools/vmem_share_probe.hip`: the **workers** (`--worker 3`), C++/HIP. A worker imports
  (`hsa_amd_vmem_import_shareable_handle`), reserves VA, maps, sets access, and writes and checks
  every word with shader kernels. The file also contains a **C++ M** with the same tests, as a
  cross-check. Both Ms gave the same results.
- Every HSA/HIP return code is checked, and a failure exits with the call and status. The exported
  fds are CLOEXEC, so a worker gets them only through `SCM_RIGHTS`.

Build and run:

    cd tools/vmem-share-probe && cargo build --release          # Rust M
    hipcc -O2 --offload-arch=gfx1201 -I/opt/rocm/core-10.0/include tools/vmem_share_probe.hip \
      -L/opt/rocm/core-10.0/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/core-10.0/lib -o /tmp/vmem_share_probe
    flock /tmp/radiance-deploy.lock tools/vmem-share-probe/target/release/vmem-share-probe \
      /tmp/vmem_share_probe {basic|survive MiB|share|release G R|remap G R|account|ctx|interop}

## Results

| # | Test | Result |
|---|------|--------|
| 1 | M creates and exports; W imports, maps, sets access, kernel write, read back (32 × 2 MiB; 1 × 64 MiB) | **PASS**: every call succeeds, 0 bad words |
| 2a | W fills and exits normally; M keeps the handles; W2 imports and maps | **PASS**: W's data intact (0 bad of 256M words at 1 GiB) |
| 2b | W2 fills and is SIGKILLed; W3 imports | **PASS**: intact; sysfs unchanged by the kill (M's pages stay allocated) |
| 2c | M re-exports a fresh fd for each worker and closes it after the hand-off | works: neither the handle nor the memory needs a long-lived fd |
| 3 | Two workers map the same handles at once (256 MiB): A writes, B reads; B writes, A reads; both read at the same time | **PASS**: 0 bad, no sync beyond kernel completion |
| 4a | M releases its handles (and fds) while W maps them | **PASS (refcounted)**: W reads and rewrites valid data; sysfs does not drop |
| 4b | then W unmaps and releases | sysfs drops by 126 of 128 MiB (Swift noise) when the last reference goes |
| 4c | Cross-process aliasing, no flush (third process P takes the freed pages; W maps new pages at its old VA and writes) | **ALIASES**: P's memory takes W's writes in 72–116 of 640 granules over 10 rounds in every order with shared handles (157 with W's own handles) |
| 4d | same, flush in W after its unmap | **0** in every order, 10 rounds each |
| 4e | same, flush in M after M's release (W did not flush) | **ALIASES** (109–116/640): M's flush does not cover W |
| 4f | Remap: W unmaps shared X (M keeps it), maps shared Y at the same VA, writes Y; W2 checks X | **X fully overwritten** (100% of words, 15/15 rounds) without the flush; **0** with it |
| 5 | Accounting | see below |
| 6 | M's own context | Rust M: **0 VRAM, 6 MiB RSS**; hsa_init 45–53 ms |
| 7 | `hsa_amd_portable_export_dmabuf` + `hsa_amd_interop_map_buffer` | **PASS**, also refcounted (W's data survives M's `pool_free` + fd close). Not needed, since the vmem path works. HIP IPC not tried. |

### Timings (import + reserve + map + set_access in the worker)

| Handle size | per GiB | Notes |
|---|---|---|
| 2 MiB | 7–27 ms | about 6–13 ms is a step in `import` once a batch passes about 32 handles (4 or 16 handles take 3–7 µs; 64, 128 and 512 handles all take 6–13 ms). The cause is unknown. `set_access` is about 2.6 ms/GiB, `map` 0.08 ms/GiB. |
| 64 MiB | 0.15–0.3 ms | |
| 256 MiB – 1 GiB, one handle | 0.05–0.2 ms | |
| export in M | 0.02 ms per 32 handles | |
| `flush_by_map` | 0.06–0.09 ms | |

The target was milliseconds per GiB, and every handle size meets it. Large handles take
microseconds per GiB. In the first worker call, the first touch (a check) of 1 GiB takes
2–4 ms, which is bandwidth.

### Aliasing in detail (64 × 2 MiB, 10 rounds per case; Rust M; the C++ M run agrees)

`order m_first`: M releases first, so W's unmap frees the pages. `w_first`: W unmaps first, then
M's release frees them (the manager's normal case). P is started before the release; when P
started after it, P's HIP context took the freed pages and the check read 0 while in fact
corrupting P's context. The same-process control (`tools/vram_release_probe vmem_il 64 2 5`)
aliased 24/64 on the same day.

| order | flush | worst / total over 10 rounds |
|---|---|---|
| W's own handles (no sharing) | none | 46/64, 157 |
| W's own handles | in W | 0, 0 |
| m_first | none | 10–16/64, 72–93 |
| m_first | in W | 0, 0 |
| w_first | none | 12–32/64, 97–108 |
| w_first | in W | 0, 0 |
| w_first | in M only | 14–15/64, 109–116 |

What this means for a manager design:
- The stale translation lives in the **unmapping process's** GPU VM. Only that process's flush
  clears it. A flush by the owner (M) does nothing for W.
- Holding the pages in M does **not** make an unmap safe (test 4f). If W reuses the VA for other
  memory, its writes still go to the old pages. Those pages are shared weights or another worker's
  KV, and the corruption is 100%.
- A worker that **exits** instead of unmapping was not seen to cause problems (2a/2b: the next
  importer's data was intact). A stale translation could only be used by a live process.
  Whether a reused VMID inherits stale entries was not tested.

### Accounting (test 5, 512 MiB as 256 × 2 MiB)

| | sysfs `mem_info_vram_used` | M fdinfo (total / resident / shared) | each worker fdinfo |
|---|---|---|---|
| M after hsa_init | +0 | 0 / 0 / 0 (one client) | |
| M creates 512 MiB (not mapped anywhere) | **+512 MiB** | 512 / 512 / **512** (already "shared" before any export) | |
| M exports | +0 | unchanged | |
| W1 maps | **+0** | unchanged | 514 / 514 / 512 (own 2 MiB + shared 512) |
| W2 maps too | +0 | unchanged | W1 and W2 both 514 / 514 / 512 |
| all released | back to start | 0 | |

- sysfs counts the memory once. fdinfo counts it in full in **every** process that holds it (M,
  and every mapper), and `drm-shared-vram` marks it.
- So the board's attribution, which now counts shared VRAM (`mp::resident_total_bytes`, Stage 1
  notes), would count shared memory N+1 times with the manager owning it. The manager must
  attribute by owner: its own handle ledger. Per-process fdinfo minus `drm-shared-vram` gives a
  worker's private part. A worker's own HIP context and code cost about 142 MiB after its first
  kernels, and 2 MiB before.
- `rad_dev_vmem_committed()` (core/device/dispatch.cpp) counts only `VMem::add_extent` from the
  engine's own `a_vmem_commit`. An imported mapping would need its own counter (for example
  `rad_dev_vmem_imported`), or the engine's ledger-vs-fdinfo check (`extents_vs_fdinfo_pct`)
  would be off by every imported byte.
- RUNTIME_ALLOC_GRANULE of the VRAM pool reads **4 KiB** on this card. The probe uses 2 MiB
  handles, as the engine does.

### The manager's context cost (test 6)

| | VRAM (fdinfo) | RSS |
|---|---|---|
| Rust M before hsa_init | 0 | 4 MiB |
| after hsa_init (45–53 ms) | **0** | 6 MiB |
| holding 257 handles (514 MiB), exported | the 514 MiB itself, no overhead | 6 MiB |
| C++ M (HIP linked, never called) | 0 | 38 MiB |

An HSA process that creates no queue and runs no kernel costs no VRAM. The 2 MiB flush allocation
is transient.

## Recommendation

**The manager can own VRAM.** Use `hsa_amd_vmem_handle_create` in the manager, export with
`hsa_amd_vmem_export_shareable_handle`, pass the dma-buf fds over the manager↔worker unix socket
with `SCM_RIGHTS`, and import with `hsa_amd_vmem_import_shareable_handle` + reserve + map +
`set_access` in the worker. It works, it survives worker exit and SIGKILL, it shares read-only
weights across workers, and it costs the manager 0 VRAM and about 6 MiB RAM. An import takes
milliseconds per GiB with 2 MiB handles and microseconds with large handles.

Caveats, in order of importance:
1. **The flush rule (mandatory while the kernel defect stands).** A worker that unmaps any shared
   handle must run `flush_by_map` (2 MiB `pool_allocate` + `allow_access` + `pool_free`) after
   the unmaps. It must do this before it reuses that VA, and before it reports the handle as
   dropped to the manager. The manager may free or re-lend pages only after that report, or after
   the worker has exited. `a_vmem_decommit`/`a_vmem_flush` already have this shape. An imported
   handle's unmap must go through the same batch. Without the flush, the result is silent
   corruption of other workers' memory (4c, 4f).
2. **Handle granularity.** Give weights a few large handles: one or a few per tensor group, for
   µs imports. Use 2 MiB handles only where pages must move one at a time (elastic KV). For
   large batches of 2 MiB handles, expect the unexplained 6–13 ms import step.
3. **Attribution.** fdinfo counts shared memory in every holder. The board should account by the
   manager's ledger, and per worker by private VRAM (resident − shared). The engine needs a
   counter for imported bytes. sysfs is unaffected.
4. **Refcounting is real.** Memory lives while the manager's handle or any mapping does. A manager
   that wants memory back from a live worker must ask the worker to unmap (and flush). Releasing
   its own handle frees nothing.
5. **fds.** The manager need not keep the fds: it can re-export per hand-off and close. A fd
   batch over `SCM_RIGHTS` is limited to 253 per message (the probe sends 200 at a time). The
   manager's fd limit must cover the handles it exports at once, not the handles it holds.
6. **Not tested:** a worker's GPU fault while holding imports; a VMID reused by a new process
   after a worker exits with unflushed unmaps; multi-GPU.
7. **Fallback:** `hsa_amd_portable_export_dmabuf` on an ordinary pool allocation, with
   `hsa_amd_interop_map_buffer` in the worker, also works and is refcounted. It gives no control
   over the VA and no partial mapping, so use it only if the vmem path regresses.

## Rust FFI ergonomics (M in native Rust)

What the types caught or made explicit:
- **No double release.** bindgen derives `Copy` for `hsa_amd_vmem_alloc_handle_t`, which is how
  a C manager releases a handle twice. Wrapping it in a non-`Copy` `VmemHandle` with `Drop`
  allows exactly one release, and "M releases while W maps" became a visible `drop(set)`.
- **Shutdown order.** Handles, exports and buffers borrow `Runtime` (`'rt`), so `hsa_shut_down`
  before the releases does not compile.
- **fds.** Exports are `OwnedFd`, and the C++ M needed a `close_fds()` at every exit path. Sending
  over `SCM_RIGHTS` takes `&[BorrowedFd]`, because the kernel duplicates the fd and the sender
  only lends it.
- **A real bug the C++ M had and Rust refused.** The C++ freed-on-unmap check compared a signed
  sysfs delta with a `size_t` product. The comparison became unsigned and printed a false PASS.
  The same expression in Rust (`i64` vs `usize`) does not compile without an explicit cast.
- **Strays.** `Worker`'s `Drop` kills and reaps a child that is still running, so a panic in M
  leaves no GPU process behind.
- An assertion on the expected 2 MiB granule found the 4 KiB RUNTIME_ALLOC_GRANULE at once.

What was awkward:
- ROCm's libclang does not find its own resource headers (`stddef.h`). `build.rs` adds
  `-isystem <llvm>/lib/clang/*/include`, and `.cargo/config.toml` sets `LIBCLANG_PATH`.
- An allowlist on functions only pulls the types in their signatures. Enums read through
  `*_get_info(…, void*)` (`hsa_device_type_t`, `hsa_amd_segment_t`, the pool flags) need an
  explicit `allowlist_type`. AMD's extended status codes (`HSA_STATUS_ERROR_INVALID_MEMORY_POOL`
  …) are an anonymous enum, so they are not members of the `hsa_status_t` newtype.
- `*_get_info` takes an untyped `void*` whose real type depends on the attribute: every call is
  `unsafe` and unchecked. Typed getters would be the first thing to add in the manager.
- Iteration is `extern "C"` callbacks with `void*` user data, and each needs a cast back to its
  closure state.
- Enum style: newtype structs (`hsa_status_t::HSA_STATUS_SUCCESS`) are verbose, but they are the
  sound choice. A rustified enum is undefined behaviour on a value the runtime adds later.
- std has no stable `SCM_RIGHTS` API (`UnixStream` ancillary data is unstable), so it is raw
  `libc::sendmsg` with the `CMSG_*` macros. Putting the socket at fd 3 in the child needs
  `unsafe Command::pre_exec`. In the tokio manager, `tokio::net::UnixStream` plus a small
  `sendmsg` helper, or the `nix`/`sendfd` crates, would do the same.
- ROCr does not document whether the exported fd is CLOEXEC, so the wrapper sets it.
- `Runtime` is deliberately `!Send` in the probe. ROCr is thread-safe, so the manager can make
  its owner `Send + Sync`, or keep all HSA calls on one dedicated thread, which the async manager
  needs anyway since `handle_create` can block.
