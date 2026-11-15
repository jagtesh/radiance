<!-- Draft of an upstream bug report (amd-gfx / ROCm/ROCR-Runtime). Not posted. Written 2026-11-15
from the Stage 5 work of docs/MEMORY_PRESSURE.md. -->

# amdkfd/ROCr: an hsa_amd_vmem range unmapped and released still reaches its old pages on gfx1201

## Summary
On an RX/Radeon AI PRO R9700 (gfx1201), after `hsa_amd_vmem_unmap()` and
`hsa_amd_vmem_handle_release()` of a virtual-memory range, the GPU can still translate that range to
its old physical pages. Once the driver hands those pages to a new handle, writes through the old
range land in the new owner's memory, and reads return its data. The pages count as free in
`mem_info_vram_used`, so the new owner can be another process.

## Environment
- GPU: AMD Radeon AI PRO R9700 (gfx1201), one card
- Kernel: 7.0.14-15-pve (Proxmox), in-tree amdgpu/amdkfd; module defaults (`noretry=-1`, `vm_update_mode=-1`)
- ROCm: core 10.0 (ROCr from `/opt/rocm/core-10.0`), HIP from the same release
- Container (LXC) with `/dev/kfd` and `/dev/dri` passed through

## Reproducer
`tools/vram_release_probe.hip` (HIP kernels for the accesses, HSA for the memory calls). Build:

    hipcc -O2 -I/opt/rocm/core-10.0/include tools/vram_release_probe.hip \
      -L/opt/rocm/core-10.0/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/core-10.0/lib -o probe
    ./probe vmem_il 16 2 100      # 2 MiB blocks, 16 of them, 100 rounds

Each round:
1. Reserve VA ranges A and B (`hsa_amd_vmem_address_reserve`).
2. Map A one 2 MiB handle per block: `handle_create`, `vmem_map`, `set_access(RW)`. A kernel writes 0x11 to A.
3. For each block: `hsa_amd_vmem_unmap`, then `hsa_amd_vmem_handle_release`.
4. Map B (new handles, which receive A's old pages). A kernel writes 0x22 to B.
5. Map A again with new handles. A kernel writes 0x33 to A.
6. Read B.

**Expected:** B holds 0x22 everywhere. **Observed:** 299 of 1600 blocks of B hold 0x33 (every round
affected). With other shapes (half of A unmapped, every other block) it is 149/1600 and 249/1600.
`tools/vmem_alias_repro.cpp` shows the same with plain HSA and `hsa_amd_memory_async_copy`. Through
the shader path, a kernel reading the unmapped A even returns B's data; the SDMA path faults there,
as it should.

## What is not affected / what avoids it
- `hsa_amd_memory_pool_free` and `hipFree`: a kernel writing through a stale pointer faults ("page
  not present"), as expected.
- Releasing and re-reserving the VA as well (`hsa_amd_vmem_address_free`, then reserve at the same
  address) does **not** avoid it (16/64).
- Re-granting access to an already-mapped buffer does **not** avoid it (11/64), nor does
  `hipDeviceSynchronize()`.
- Allocating, mapping (`hsa_amd_agents_allow_access`) and freeing a fresh ordinary 2 MiB buffer
  after the unmaps and before the handle releases avoids it completely: 0 of 3200 blocks in 100
  rounds under load. Recreating a hardware queue, or `hipMalloc`/`hipFree` of another buffer, also
  avoided it (3 rounds each).

This suggests the unmap path for vmem handles skips the heavyweight TLB flush that unmapping an
ordinary BO performs on this GC version, or does not wait for it before the pages are freed. The
KFD post-unmap flush has been gated per GC version before (gfx9.4.2 regression; "move flushing TLBs
from map to unmap").

## Impact
Silent cross-allocation and cross-process data corruption and disclosure for any user of the ROCr
virtual memory API that unmaps and reuses physical memory: elastic KV caches, weight paging, and
HIP's `hipMemUnmap`/`hipMemRelease`, which uses the same path.
