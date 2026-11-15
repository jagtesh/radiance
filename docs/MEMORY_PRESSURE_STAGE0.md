# Memory pressure manager: Stage 0 measurements

Stage 0 of [MEMORY_PRESSURE.md](MEMORY_PRESSURE.md) §13. Measured 2026-11-15 on this machine:

- one AMD Radeon AI PRO R9700 (gfx1201, 31.86 GiB, PCIe bus 03), Linux 7.0;
- engine built from `e50187e8` plus the Stage 0 change;
- root filesystem on ZFS (ARC capped at 4 GiB).

No behaviour changed. The raw results are in `runtime/llama-swap/mem/stage0/` (JSON lines and footprint files). The calibration they produce is `runtime/llama-swap/mem/calib.json`.

## Exit criteria

| | Question | Verdict |
|---|---|---|
| (a) | Does VRAM decommitted in one process become committable by another promptly? | **Yes.** After a 4 GiB decommit in process A, process B (card filled so that it could not fit before) committed 4 GiB **on its first attempt**, 82-85 ms later (4 trials). The commit call blocks until the pages are reclaimed; it does not fail. sysfs `mem_info_vram_used` showed the credit 70 ms after the decommit (3 trials). At 512 MiB the figures were 12 ms to commit and 9 ms to sysfs credit. That is about 17-20 ms per GiB, and linear. R-1 is retired: layer parking can keep address stability. |
| (b) | Do VMem-backed weights cost under 1% of Swift's decode throughput? | **Yes.** 148.02 tok/s (sd 0.28, n=12) with the weights pool one VMem range, against 148.60 tok/s (sd 0.42, n=12) with a plain allocation: **-0.39%**. The runs alternated A/B/A/B, and greedy decoding gave the same output every time. R-2 is retired. |
| (c) | Which restore source is fastest? | **Pinned host** at about 40 GiB/s H2D. Next comes the `.rlc` layout cache read with O_DIRECT through pinned windows (6.7 GiB/s with 4 or more reader threads), then the `.rad` container (5.9 GiB/s O_DIRECT). The page cache cannot hold a parked tail (ARC max 4 GiB), so buffered reads are mostly cold (5.6 GiB/s). Pinned host clears the 1.25x rule of §6.1(a) by about 6x. |

Both (a) and (b) pass, so Stages 4 and 5 stand as designed.

## How each number was measured

`tools/rad_membench.cpp` builds as `build/bin/rad-membench` (HIP directly, no engine, like `tools/vmemprobe.cpp`):

- Copies are `hipMemcpyAsync` from or to `hipHostMalloc` memory, timed on the host around launch and a device sync. The engine's AQL backend uses its own blit kernels, so these figures belong to the link, not to the engine's copy path.
- VMem here is HIP's `hipMemCreate`/`hipMemMap`. The engine maps through `hsa_amd_vmem_*`, which is the same ROCr path.

`scripts/mem-footprint.py` launches engines with the profile commands from `runtime/llama-swap/active.yaml`, samples them, and writes `calib.json`.

Small tests (512 MiB or less) ran beside the live, idle Swift. Large ones ran in two windows with Swift unloaded through the router: 08:36:57-08:40:06 (3 min 9 s) and 08:40:18-08:41:58 (1 min 40 s). **Total Swift downtime was 4 min 49 s.** Each window ended with a warm request through the router and a 200 from `/health`.

### 1. Host-device bandwidth (GiB/s, median)

| Size | H2D, 1 copy | D2H, 1 copy | H2D, 4 streams | D2H, 4 streams |
|---|---|---|---|---|
| 2 MiB | 28.9 | 33.6 | 26.1 | 28.0 |
| 64 MiB | 39.0 | 51.5 | 37.0 | 37.7 |
| 512 MiB | 40.7 | 52.2 | 39.3 | 34.5 |
| 1 GiB | 40.0 | 52.3 | 37.9 | 36.5 |
| 8 GiB | 39.8 | 52.2 | 37.5 | 34.9 |

- "4 streams" means the same total transfer split into four parts on four streams. Splitting never helps; one copy saturates the link.
- The 8 GiB transfer reuses a 1 GiB pinned host buffer.
- 2 MiB to 512 MiB ran beside the idle Swift; 1 GiB and 8 GiB ran on the empty card.

**While Swift decodes** (1024-token greedy request, copies of 64 MiB and 512 MiB back to back):
- the link still gives H2D 41.4-42.4 GiB/s and D2H 47.2-50.7 GiB/s;
- the decode that overlapped the copies ran at 142.4 tok/s, against a 145.9-147.6 baseline: about **-3%** while the link is saturated (R-3).

The background-bandwidth cap of §8.7 (25% while any engine is active) is therefore cheap insurance, not a necessity.

### 2. H2D into a VMem range vs a plain allocation

| Size | VMem H2D | Plain H2D | VMem D2H | Plain D2H |
|---|---|---|---|---|
| 512 MiB | 40.43 | 40.42 | 51.24 | 51.20 |
| 4 GiB | 39.76 | 39.71 | 52.26 | 52.27 |

No difference.

### 3. Commit and decommit latency

The range was committed in N calls, with a 250 ms gap between repetitions so each commit is cold. Units are µs per GiB, median of 5.

| Range | Calls | Commit | Decommit | First-touch memset |
|---|---|---|---|---|
| 4 GiB | 1 | 120.6 | 23.4 | 2030 |
| 4 GiB | 16 (256 MiB each, a layer group) | 104.4 | 62.6 | 1990 |
| 4 GiB | 256 (16 MiB each) | 1125 | 730 | 2030 |
| 512 MiB | 1 | 188 | 91 | 2720 |
| 512 MiB | 256 (2 MiB each) | 9019 | 6486 | 2670 |

- **Per call, not per byte.** A map costs about 18-35 µs whatever its size. Committing Swift's 15.7 GiB as 65 layer groups costs about 2-3 ms.
- **Backing is not lazy.** The first-touch memset runs at memset speed.
- **Caveat 1.** A commit issued within about 10 ms of a decommit is slow: 20-40 ms/GiB while the driver is still retiring the freed pages.
- **Caveat 2.** The very first VMem operation in a process cost 2.5 s (runtime initialisation).

### 4. Cross-process credit

See exit criterion (a). `hipMemGetInfo` in the other process shows the memory free after 0.12-0.24 ms, long before sysfs does. I9 must therefore keep using sysfs (or a successful commit) as the truth, not `hipMemGetInfo`.

### 5. Pin and unpin latency (ms, median of 5)

| Size | hipHostMalloc | hipHostFree | hipHostRegister (pages already faulted) | Unregister |
|---|---|---|---|---|
| 64 MiB | 14.5 | 4.4 | 0.82 | 0.003 |
| 1 GiB | 258 | 89.6 | 19.2 | 0.006 |

Pinning fresh memory costs about 0.25 s per GiB, so HostStore segments should stay pinned and be reused rather than pinned per park (§6.8, `store_idle_ms`). Registering already-faulted pages is 13x cheaper.

### 6. File to VRAM

Reads go through 64 MiB pinned windows, two per reader thread, and are copied to a 512 MiB device ring. The labels are in `stage0/file.jsonl`, together with the ZFS ARC hit/miss deltas of each run. Measured on the fresh format-2 `.rlc` written after `e50187e8`. A first set on the deleted format-1 file gave the same figures (`stage0/file-old-rlc.txt`).

| Source | Mode | Threads | GiB/s |
|---|---|---|---|
| `.rlc` (Swift, 15.5 GB) | O_DIRECT | 16 | 6.67, 6.70 |
| `.rlc` | O_DIRECT | 4 | 6.70 |
| `.rlc` | O_DIRECT | 1 | 3.23 |
| `.rlc` | O_DIRECT, read only (pageable buffer, no copy) | 16 | 5.23 |
| `.rlc` | buffered, cold (49K ARC misses) | 16 | 5.61 |
| `.rlc` | buffered, in ARC (384 MiB) | 16 | 7.7-8.0 |
| `.rad` container (krea2) | O_DIRECT | 16 | 5.93 |
| `.rad` container | buffered, cold | 16 | 5.21 |

- O_DIRECT works on this ZFS, and its reads bypass the ARC.
- At least 4 reader threads are needed; one thread halves the rate.
- For comparison, the engine's own cold load reports 14.43 GiB in 2.9-3.1 s (4.6-5.0 GiB/s) from the layout cache.

### 7. Spill-dir writes (`runtime/mem-spill`, root ZFS)

64 MiB writes of random data from one thread, then `fdatasync`.

| Mode | GiB/s |
|---|---|
| O_DIRECT | 1.74, 2.02 |
| buffered + fdatasync | 3.58, 3.79 |
| /dev/shm (reference, memcpy-bound) | 3.70 |

- O_DIRECT works.
- The buffered figure is suspiciously close to memcpy speed. If the dataset has `sync=disabled`, `fdatasync` returns before the data is durable (this container cannot run `zfs get`). Take 2 GiB/s as the durable rate.
- Root now has about 51 GB free, up from 8.5 GB, which eases O-3.

### 8. Per-model footprints

Each engine was started with its profile command on a spare port, on an otherwise empty card. The script sampled sysfs and fdinfo every 50 ms (maximum gap 61 ms) and rendered with 2 steps per size; peak memory does not depend on step count.

| Model | Committed VRAM | Breakdown (the engine's own budget table) | Per size |
|---|---|---|---|
| Swift | **30.76 GiB** (sysfs delta) | weights 15.70, KV 13.93 (VMem, committed whole), arena 0.82, staging 0.08, queues 0.11, driver 0.23 | decode peak +0.08 GiB |
| krea2, no LoRA | **22.33 GiB** (sysfs delta) | weights 7.02, arena **15.04** (sized for `--image-gen-max-pixels` 4 MP), queues 0.07, driver 0.23; KV 9.21 GiB is address space only | flat from 512² to 2048² (22.34) |
| krea2, default LoRA stack | 22.38 GiB steady, **22.63 GiB** peak while the delta is built | as above | flat from 768² to 2048² |
| qwen-edit | about **15.4 GiB** | weights 3.71, arena 5.41, `kv_cond` 6.00 (VMem), queues 0.07, driver 0.23 | flat at 512² and 1024²; 1536² was refused (400) |
| kroma | about **14.4 GiB** (fdinfo private 14.22 plus 0.2) | weights 7.02, arena 7.02; KV 17.24 GiB address space only | flat from 512² to 2048² |

Load times were 4.6 s (krea2), 3.0 s (qwen-edit), 4.2 s (kroma) and 7.0-7.4 s (Swift, layout cache hit). The first Swift load after the cache was deleted took 15 s.

**Findings that change the design's inputs:**
- **Image engines commit their whole envelope at start.** They size the activation arena for the largest allowed picture. A per-request arena (§6.7, §7) is therefore worth up to 15 GiB for krea2 at small sizes. The §7 table's "arena 1.9-4.2 GiB krea2" is the per-request need, not what is committed today.
- **The LoRA delta is not visible as a separate 6.5 GiB** in krea2's footprint: +0.05 GiB steady, +0.30 GiB while built. It apparently lives inside memory the engine had already committed. Stage 6 must locate it before treating it as its own extent.
- **fdinfo private attribution misses every VMem-backed pool.** amdgpu reports `hsa_amd_vmem` handles under `drm-shared-vram`, and `GpuLease::resident_bytes` subtracts shared. On the live Swift, `drm-resident-vram` is 30.7 GiB and `drm-shared-vram` 13.9 GiB, which is exactly its KV pool. With elastic weights the private figure falls to 1.04 GiB. §3.1's per-process attribution must use resident including shared (or the engine's own `rad_dev_vmem_committed`). `mp::probe` exposes both; `GpuLease` keeps its old figure.
- **sysfs drains slowly after a process exits.** A 30 GiB engine took several seconds to disappear from `mem_info_vram_used`; the next engine started with 6-20 GiB still shown as used. I9's wait-for-measured-free is necessary.

### 9. Swift decode with VMem-backed weights

`RADIANCE_EXPERIMENT_ELASTIC_WEIGHTS=1` is read only in `core/mem/pools.cpp`. It makes the weights pool an `init_elastic` range committed whole. It is experimental and off by default; Stage 5 replaces it.

Method:
- Swift started from its profile without `--gpu-policy`, on a spare port.
- One warm-up request, then 6 greedy requests (temperature 0, top_k 1, seed 7, thinking off, 256 tokens) on the same prompt.
- Decode rate taken from the response's `timings.predicted_per_second`.
- Run order: default, elastic, default, elastic.

| Configuration | Runs (tok/s) | Mean | SD |
|---|---|---|---|
| default A | 149.55 148.86 148.72 148.51 148.43 148.77 | 148.80 | 0.40 |
| elastic A | 148.27 147.91 147.79 147.89 148.04 148.33 | 148.04 | 0.22 |
| default B | 148.68 148.89 147.87 148.26 148.36 148.31 | 148.40 | 0.36 |
| elastic B | 148.48 147.61 147.88 147.87 148.36 147.75 | 148.00 | 0.35 |
| **default, all** | n=12 | **148.60** | 0.42 |
| **elastic, all** | n=12 | **148.02** | 0.28 |

The difference is -0.39%, with identical output text in all 24 runs.

## calib.json

`scripts/mem-footprint.py calib` folds `stage0/*.jsonl` and the footprint files into `runtime/llama-swap/mem/calib.json`:

| Key | Value |
|---|---|
| `h2d_bps` | 39.9 GiB/s |
| `d2h_bps` | 52.2 GiB/s |
| `file_to_vram_bps` | 6.7 GiB/s |
| `container_to_vram_bps` | 5.9 GiB/s |
| `disk_write_bps` | 1.88 GiB/s |
| `commit_us_per_gib` | 120.6 |
| `decommit_us_per_gib` | 23.4 |
| `map_call_us` | 17.6 |
| `free_credit_ms` | 70 (for 4 GiB) |
| `xproc_commit_ms` | 85 |

The file also holds pin latencies and the footprints.

Where it lives:
- The blueprint's `mem-state-dir` defaults to `/dev/shm/radiance-mem`, which a reboot clears. Calibration must survive reboots, so it lives at `runtime/llama-swap/mem/calib.json`, and `mp::load` is pointed there.
- `runtime/` is git-ignored, so the file is not in version control. This report holds every number, and re-running the commands above regenerates it.
