# HSA probes for the manager/engine boundary (plain HSA, no HIP, under 100 MiB of VRAM)

    g++ -O1 -std=c++17 -I/opt/rocm/core-10.0/include FILE.cpp -L/opt/rocm/core-10.0/lib \
        -lhsa-runtime64 -Wl,-rpath,/opt/rocm/core-10.0/lib -o /opt/radiance/runtime/scratch/FILE
    flock /tmp/radiance-deploy.lock /opt/radiance/runtime/scratch/FILE [case]

- `ipcsig.cpp`: IPC signals across two processes: latency against a socket byte, a barrier-AND
  packet on an attached signal, a copy that depends on one and completes onto another, and what a
  queue costs. Results: docs/MANAGER.md §12.1.
- `fdtest.cpp` (`limit`, `release`, `slices`): what an imported VRAM block costs in descriptors
  (ROCr keeps a dup of the dma-buf for every imported handle until its release, also when released
  while mapped), and that one block maps and unmaps a granule at a time by offset. The reason 3e
  cuts a pool into large blocks: docs/MANAGER.md §12, "Built (3e)".
