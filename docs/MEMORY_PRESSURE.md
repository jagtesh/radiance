<!-- The design for one memory controller across every radiance process on the card: no fixed
reservations; the model in operation gets what it needs; others give way, idle KV oldest first, then
layers (parked, never run from RAM), then host to disk. Written 2026-11-15 from three code surveys;
implemented in the stages of section 13. Decisions taken: O-1 literal (all idle KV before any layer),
R-5 board on /dev/shm; O-3 (a roomier spill filesystem) is open. -->

# Memory pressure manager

> **Where the authority is now (2026-11-16).** This document is the design as it was built, stage by
> stage. Its placement of authority (§5: an agent in each engine, a shared board, the head of the
> claim queue as arbiter) was replaced by radiance manager: `docs/MANAGER.md` §12 and §14 are the
> rule. The manager is the only arbiter and owns every threshold; an engine executes and reports.
> Gone from the tree: the board (`/dev/shm/radiance-mem/board.json`, `core/mempress/board.*`), the
> engines' arbiter and ladder (`policy.*`, `params.*`, the claim rounds in the agent), the GpuLease
> and `/admin/memory` (Stage 4b), `mem-manager`, `mem-arbiter`, `mem-state-dir`. What stands as
> written: the extent model (§2), the tiers and the ladder's order (§3, now `manager/src/policy.rs`),
> the state machines (§4), the in-engine executors (§6, §7), `/admin/mem` and the orders (§5.4,
> §10.1), the invariants (§1). §9 lists the options as they are today.

Citations: a plain `file:line` was read by the design agent; one marked "(survey)" came from the code surveys and must be re-checked before building on it.

**Facts verified while designing:**
- Swift's attention KV is 16 layers × 32 KiB per 16-token block (`logs/swift-server.log:61`), so 64 blocks of one layer are exactly one 2 MiB granule.
- `VMem` already supports sparse commit and decommit through a sorted extent list (`core/device/device.h:476-493`).
- `/admin/memory` refuses anything that is not a direct loopback connection (`core/server/admin.cpp:62-73`).
- llama-swap already survives an upstream process that exits on its own (`work/llama-swap-main/…/internal/process/process_command.go:257-276`).

## 1. Goals, non-goals, invariants

**Goals**
- **G1.** One owner for every decision that moves bytes between VRAM, pinned host, pageable host, /dev/shm and disk, in every `radiance` process on the card.
- **G2.** No fixed reservations or caps. Demand is computed from the request being admitted; supply is measured.
- **G3.** Reclaim on demand in a fixed order: contentless slack, then idle KV oldest first, then weights, parking only as much as needed.
- **G4.** Models coexist. An idle model keeps its process, and its conversations survive another model's use of the card.
- **G5.** Everything is sized from numbers measured on this machine (Stage 0), stored in a calibration file.

**Non-goals**
- Running inference from host RAM.
- Persisting KV across process restarts. The spill format leaves room for it later (O-9). (Done for an engine's own exit: see "Implementation notes — saved KV across exit".)
- Multi-card and tensor-parallel engines in v1. They report `supported=false`, as `memory_control_now` does today (`core/engine.cpp:814`).
- Replacing the MoE heat machinery. It becomes a client of the manager's budget.

**Invariants** (each has a test, §12)

| ID | Invariant |
|---|---|
| I1 | **Operation wins.** A model with a request in flight never has an extent in its working set parked, and never waits on another model that has no request in flight. |
| I2 | **No unbacked read.** No kernel is issued while any extent it reads is not `Resident`, or `Restoring` with its ready event ordered ahead on the compute stream. Debug builds assert `VMem::is_committed` (`device.h:495-497`) for every weight group at the top of a step. |
| I3 | **Nothing lost silently.** Dirty bytes leave a tier only after a verified copy exists elsewhere, or through an explicit `Dropped` transition that is logged with a reason, counted, and shown in `/admin/mem`. |
| I4 | **Address stability.** A parked then restored extent has the same device address. `w_tmpl_` pointers (`core/runtime/issue.cpp:138-142`) and pass tapes stay valid; `dense_epoch_` (`issue.cpp:395-401`) is not bumped by park or restore. |
| I5 | **KV before layers.** No weight extent of any model is parked while any idle KV extent of any model is still in VRAM and parkable. |
| I6 | **Barrier before decommit.** A range is decommitted only after every stream that could name it has drained past a barrier recorded after the last reader. This is the mover's quarantine rule (`core/place/mover.h:22-31`). |
| I7 | **A victim never waits for the arbiter.** A park order completes or aborts locally under its own deadline. A dead arbiter leaves victims safe and self-restoring. |
| I8 | **One writer per extent.** Only the owning engine's loop thread changes an extent's state. Other processes ask. |
| I9 | **Measured free is the truth.** Nothing is committed against memory another process reported freeing until the measured free counter shows it (as `GpuLease::wait_free` does today, `core/mem/gpu_lease.cpp:238-246`). |

## 2. Vocabulary and object model

Namespace `rad::mp`, directory `core/mempress/`.

- **Manager (MPM):** the whole subsystem.
- **Agent** (`mp::Agent`): one per engine process; a control thread plus executors.
- **Board:** the shared cross-process ledger file and its lock.
- **Arbiter:** a role, not a process. It belongs to the agent whose claim is at the head of the board's claim queue.
- **Demander:** an engine that needs memory for a request it is admitting.
- **Victim:** an engine asked to park.
- **Claim:** a demander's queued request for N bytes of a tier.
- **Order:** one arbiter-to-victim command.

### 2.1 Extent (the unit the manager moves)

```cpp
// core/mempress/types.h
enum class Tier  : uint8_t { Vram, HostPinned, HostPageable, Shm, Disk, None };
enum class Class : uint8_t {            // ladder rank = numeric value
  Slack = 0,    // committed, contentless
  KvIdle = 1,   // KV of a conversation no running sequence references
  Cond = 2,     // image conditioning pool (qwen kv_cond)
  Weights = 3,  // layer groups, model group, LoRA delta, LoRA slots
  Working = 9   // never reclaimable while pinned
};
enum class State : uint8_t { Resident, Parking, ParkedHost, Spilling, SpilledDisk,
                             Restoring, Dropped, Absent };
enum class Source : uint8_t { None, HostStore, SpillFile, LayoutCache, Container, Rebuild };
struct Extent {
  uint64_t id; uint32_t gen;           // gen bumps on every state change
  Class cls; State state; Tier tier;
  int64_t bytes, vram_bytes, host_bytes;
  uint64_t last_use_ns;                // mp::now_ns()
  uint32_t pins;                       // >0 => Working, not parkable
  bool clean;                          // a durable source other than HostStore/SpillFile exists
  Source source; int64_t restore_us, park_us;
  uint64_t owner_sub;                  // chain root (KvIdle), layer index (Weights)
};
```

### 2.2 What becomes an extent

| Extent | Class | VRAM granule | Clean | Source |
|---|---|---|---|---|
| Free committed KV chunks; unheld state slots (`KVManager::release_idle_states`, `core/mem/kv.h:476`); arena, staging and scratch of an idle engine | Slack | chunk / slot / buffer | n/a | None |
| KV of an idle conversation (prefix-cache entries) | KvIdle | block entries, reported per conversation | dirty | HostStore → SpillFile → Rebuild (re-prefill) |
| qwen `kv_cond` pool when idle | Cond | pool | request-scoped (verify in Stage 6) | None |
| Dense layer group (all units of one layer) | Weights | 2 MiB-aligned group | clean | LayoutCache or Container, optional HostStore copy |
| Model group (all `layer<0` units) | Weights | one aligned group | clean | same |
| ~~LoRA delta (about 6.5 GiB for krea2)~~ retired 2026-11-18 with `--lora-delta` (weight kind 1, park item `lora_delta`, protocol 12); the rows below that mention it are history | Weights | per pool | — | — |
| LoRA slots | Weights | slot | clean | Rebuild (re-pack) |
| Linear-state snapshots (160.88 MiB each, in host) | KvIdle, host only | HostStore slot | dirty | SpillFile, else Dropped |
| Token embedding in pinned host (2.37 GiB) | Working while runnable | - | clean | Container |
| Running sequences' KV, live arena, staging in use | Working | - | - | - |

- **Pins.** The scheduler takes pins at admission (a prefix hit hands blocks to a sequence) and drops them at completion. Weight groups, arena and staging are pinned while `in_flight > 0`.
- **Ownership.** Each extent belongs to one engine (board token + pid + start time, as `gpu_lease.cpp:89`, `:303`). KV extents also belong to a conversation (the chain root).
- **The table.** `mp::Table` is engine-local and the only record of extents. It is rebuilt at startup and never persisted.

## 3. Tiers, measurement, pressure, reclaim ladder

### 3.1 Measurement

`core/mempress/probe.*` is a pure function over injectable file roots (the `GpuLease::proc_root` seam, `gpu_lease.h:72-74`).

| Tier | Capacity | Used / free (truth) | Attribution |
|---|---|---|---|
| Vram | sysfs `mem_info_vram_total` | total − `mem_info_vram_used` | per process: fdinfo drm-resident-vram (`GpuLease::resident_bytes`); in process: `rad_dev_alloc_totals` + `rad_dev_vmem_committed()` (`device.h:409-412`, `:500`) |
| HostPinned | `min(amdgpu_pin_cap, MemTotal)` (`core/engine_bringup.cpp:315-327`) | Σ engine-reported pinned, cross-checked with MemAvailable | `mp::HostBudget` |
| HostPageable | MemTotal | `available_host_ram()` (`core/engine_hostmem.h:23-26`); page cache counts as free | |
| Shm | statvfs | same | counted as host RAM; **never a spill target** |
| Disk | statvfs(`mem-spill-dir`) | same | per engine: its spill file |

`unaccounted_vram = sysfs_used − Σ engines' reported VRAM`. It covers driver contexts and other clients and is not reclaimable. Its per-model EWMA is stored on the board as `observed.overhead_bytes` and replaces `peak_vram_mib`.

### 3.2 Pressure

```
F_t = measured free;  R_t = reserve (the only static number, §9);  Q_t = Σ uncommitted claims
H_t = F_t − R_t − Q_t                                   // headroom
W_t = max(calib.watermark_floor_t, 0.03 × capacity_t)   // high watermark
X_t(d) = Σ vram_bytes parkable for demander d;  need = N − H_t
```

| Level | Condition | Action |
|---|---|---|
| NONE | `H ≥ W` and no claim | nothing; opportunistic unpark allowed (§8.5) |
| LOW | `0 ≤ H < W` | background prep only: give idle KV a clean host copy (the `IdleTiers` copy-on-idle rule). No decommit. |
| HIGH | `0 < need ≤ X` | run the ladder for exactly `need + slack` |
| CRITICAL | `need > X` | §3.5 |

### 3.3 VRAM reclaim ladder

Each rung is exhausted before the next starts (I5). "Others" are engines other than the demander with `in_flight == 0`.

| Rung | What | Order within the rung | Cost |
|---|---|---|---|
| 0a | Slack of others: free KV chunks, unheld state slots, idle arena, staging, scratch | largest first | decommit only |
| 0b | Slack of the demander and of active engines: free KV chunks and state slots only | largest first | decommit only |
| 1a | KvIdle of others | global LRU (`last_use_ns` ascending across all engines); within a conversation, deepest blocks first (`kvtier.h:19-22`) | drop if a host copy exists, else D2H then drop |
| 1b | KvIdle of the demander | LRU | same |
| 1c | KvIdle of active engines (conversations no running sequence references) | LRU | same |
| 2 | Cond pools of others | largest first | drop (request-scoped) |
| 3a | Weights of others, clean: LoRA delta with a cache file, then layer groups, then the model group | victim score (§8.2); within a model, deepest layers first as a contiguous tail | decommit only |
| 3b | Weights of others, dirty: LoRA delta without a cache | victim score | D2H to HostStore, or drop and rebuild when host is CRITICAL |
| 4 | Stop: an `exit` order to the least recently used non-active engine | LRU | process restart later |

**Why deepest layers first.** A dense model reads every layer every step, so no layer is cheaper to lose than another. Taking a contiguous tail means:
- the restore is one sequential read;
- per-layer pipelining becomes possible (Stage 8);
- the choice is deterministic, so the kept prefix is never touched.

For MoE models, rung 3a starts with the coldest experts by HeatEngine rank.

**Granularity.**
- Weight groups are 2 MiB-aligned, so a parked group frees exactly its padded size. Swift: about 251 MiB per layer group, at most 130 MiB of padding in total.
- The KV decommit unit is a chunk of 64 consecutive block ids for Swift's `kv_attn`: 2 MiB per layer, 32 MiB across all layers, 1024 tokens. General rule: `C = lcm(lbpb, G)/lbpb` if that is ≤ 4096, else `ceil(8G/lbpb)`.
- **Tail rule (best fit):** when the remaining need is smaller than every candidate on the current rung, take the smallest candidate that is at least as large as the need.

### 3.4 Host and disk ladders

Host (HostPinned and HostPageable together):

| Rung | What | Order |
|---|---|---|
| H0 | HostStore copies of clean extents (they become SpilledDisk with no I/O) | largest first |
| H1 | empty HostStore segments, idle O_DIRECT and stager windows | - |
| H2 | host copies of KV that is also still Resident in VRAM | LRU |
| H3 | spill parked KV to disk | LRU, deepest first |
| H4 | spill snapshots, in geometric-backoff retention order (`core/mem/prefix.cpp:60-77`, survey) | retention order |
| H5 | disk full or CRITICAL: **Drop** the oldest parked KV and snapshots, logged (the conversation re-prefills) | LRU |
| H6 | fully park, then stop, the least recently used non-active engine | LRU |

Disk (`R_disk` = 4 GiB, matching `kLayoutCacheDiskFree`, `core/format/layout_cache.h:104`):
1. Refuse new spills, so H3/H4 fall through to H5.
2. Then delete spilled extents, least recently used first.

The layout cache keeps its own LRU but takes its free-space check from `probe`.

### 3.5 When nothing more can be reclaimed

1. **Queue.** The claim stays at the head; the request waits in the engine's own queue (`--admission-policy wait`).
2. **Yield.** Active engines stop admitting new requests once the claim is older than `yield_after_ms`. In-flight requests finish, the engine goes Warm, and rungs 0a–3b apply.
3. **Stop.** If every non-active engine is fully parked and the need still exceeds supply, send `exit` to the least recently used one.
4. **Refuse.** After `claim_timeout_s` (120): 503 with the shortfall per tier. If demand exceeds the whole card even with everything else stopped: 507 at once.

## 4. State machines

### 4.1 Extent FSM

```
Absent --load--> Resident --park--> Parking --landed+barrier+decommit--> ParkedHost --spill--> Spilling --> SpilledDisk
                   ^          (abort: touched/deadline -> Resident)          |                                  |
                   +----------------- Restoring <-- restore ------------------+----------------------------------+
any non-Resident --drop--> Dropped (terminal, logged)
```

Clean and Slack extents skip the copy. A clean extent with no HostStore copy goes straight to SpilledDisk (durable source) or Absent (Slack).

| # | Transition | Trigger | Preconditions | Actions, in order | Failure |
|---|---|---|---|---|---|
| E1 | Resident→Parking | an order or the engine's own ladder | `pins==0`; not issuing ahead (`ahead==nullptr`, `engine.cpp:961`); no loan on the range; `gen` matches | state, `gen++`. Dirty with no host copy: reserve HostStore slots, D2H on the park stream (gather for KV, strided for a delta), record `Ec`. Otherwise go straight to E2. | no host room → `refused: host_full` |
| E2 | Parking→ParkedHost / SpilledDisk / Absent | `rad_event_query(Ec)==1`, polled in `mem_tick` (never a host sync on a busy engine) | copy landed (debug: checksum) | (1) drop references (KV: the entry becomes host-tier, blocks freed); (2) record barrier `Eb` on every compute stream of the rank; (3) when `Eb` signals, `Pool::decommit` (`core/mem/pools.h:106-110`); (4) state, `gen++`, report `vram_freed`. An idle engine may `rad_stream_sync` instead (precedent `engine.cpp:881`). | decommit fails → stays backed, `refused: decommit_failed`, never counted as freed (`kv.cpp:1095-1096`) |
| E3 | Parking→Resident (abort) | touched (a prefix hit) before E2 step 1, the deadline passes, or the engine gets its own request | not yet decommitted | cancel; keep a host copy that already landed; `gen++` | - |
| E4 | ParkedHost→Spilling→SpilledDisk | host ladder H0/H3/H4 | host copy exists; disk headroom (or clean) | clean: free the host slots. Dirty: O_DIRECT `pwrite` at a 4 KiB-aligned offset, an index record with checksum, `fdatasync` in batches, then free the slots. | error / ENOSPC → stays ParkedHost; disk CRITICAL; fall through to H5 |
| E5 | Parked→Restoring | activation needs it | VRAM claim granted | (1) `Pool::commit`; (2) copy on the park stream: HostStore→VRAM directly; File→pinned window ring (O_DIRECT `pread`)→H2D; KV scatters into fresh blocks (`ToDevice`, `kvtier.h:73-76`); (3) record `Er`; (4) `rad_event_wait(compute, Er)` on every compute stream before the next pass | commit fails → stays parked, re-claim (I9); read or checksum error → next Source, or E7 for dirty data |
| E6 | Restoring→Resident | `Er` signalled | - | state, `gen++`; keep the HostStore copy of a clean extent only if host pressure is NONE | deadline `2×restore_us + 2 s` → next Source |
| E7 | any→Dropped | H5, disk CRITICAL, TTL, admin evict, failed restore of dirty data | - | free storage in every tier; KV: `IdleTiers::forget` (`kvtier.h:118-120`); log `mem.drop` with reason; counter `rad_mem_dropped_bytes_total{class,reason}`. Clean weights never drop; they fall back to Rebuild. | - |

**GPU ordering rules (normative)**
1. One park stream per rank carries every park and restore copy. TierExec, LoRA upload and weight restore all move onto it. Today they are split between the transfer stream and the compute stream, and LoRA creates a new stream per load (`core/engine_lora.cpp:278`, `:562`).
2. Restore: commit → copy → `Er` → stream wait → pass. Never a host sync (`core/runtime/residency.h:18-21`).
3. Park: last reader → `Eb` on compute → `Eb` signalled → decommit. Decommit runs on the loop thread (VMem is not thread-safe, `device.h:440-441`).
4. Addresses never change. No ResidencyTable for dense weights; `w_tmpl_` untouched.
5. Debug guard `RADIANCE_DEBUG_MEM_VERIFY=1`: `is_committed` for every weight group and the arena at the top of `Ctx::run_step`, plus an FNV-1a sum per group across each park/restore cycle.

### 4.2 Model process FSM

```
Stopped --spawn--> Loading --ready--> Warm <------ in_flight==0 ------ Active
Warm --request--> Active;  Warm --park order(weights/arena/cond)--> Parking --> ParkedPartial --> ParkedFull
Parked* --request--> Restoring --> Active;   Active --foreign claim older than yield_after_ms--> Yielding --> Warm
Warm/Parked* --exit | SIGTERM--> Exiting --> Stopped
```

| State | Definition | Runnable |
|---|---|---|
| Loading | started; holds a startup claim (weights + arena + first-request KV + learned overhead) | no |
| Active | `in_flight > 0` | yes |
| Warm | `in_flight == 0`; every Weights, arena and Cond extent Resident (idle KV may be parked: that is an extent property, not a model state) | yes |
| Parking | executing an order that touches Weights, arena or Cond; admission held | no |
| ParkedPartial | at least one required extent not Resident | no |
| ParkedFull | nothing committed beyond the driver context | no |
| Restoring | claim granted; restoring required extents; requests queued | no |
| Yielding | active, admitting nothing new because a foreign claim waits | in-flight only |
| Exiting | graceful shutdown | no |

| # | Transition | Trigger | Preconditions | Actions | Failure |
|---|---|---|---|---|---|
| M1 | Warm→Parking | order names Weights, arena or Cond | `in_flight==0` under `sched_.hold()` (`core/sched/scheduler.h:270`); `engine_epoch` matches | `runnable=false` (atomic; admission checks it); `rad_stream_sync` every stream of the rank; E1/E2 for each extent in order | a request arrives mid-order: finish items already past E2 step 1, refuse the rest (`activated`), go to M3 |
| M2 | Parking→Parked* | items done | - | publish, `engine_epoch++`, reply | deadline: reply with what was done |
| M3 | Warm / Parked*→Restoring | request line parsed (`Agent::activate()` fires before body read and tokenisation), or the activate hint | - | claim = non-Resident required bytes + this request's KV + arena plan for this request + learned overhead. On grant: E5 for weight groups in ascending layer order, then KV for this prefix hit only. | claim timeout → 503 to queued requests |
| M4 | Restoring→Active | every `Er` enqueued | - | `runnable=true`; the first pass waits on `Er` | E6 failure → Rebuild (re-sweep the group from the container) |
| M5 | Active→Warm | `in_flight` reaches 0 | - | stamp `last_active_ns`; nothing is moved eagerly | - |
| M6 | Active→Yielding→Warm | board shows a foreign claim blocked on this engine, older than `yield_after_ms` | - | stop admitting new requests; in-flight finishes; queued requests become this engine's own claim, behind the one it yielded to | - |
| M7 | *→Exiting→Stopped | `exit` order, SIGTERM, fatal error | `in_flight==0` for `exit` | drop the board record, delete the spill file, exit 0 (llama-swap handles a self-exit) | SIGKILL: §11 |
| M8 | Stopped→Loading | llama-swap spawns the process | - | `Board::join`; startup claim; load | claim timeout → exit non-zero with the shortfall report |

## 5. Architecture and placement of authority

### 5.1 Decision: an agent in each engine, a shared board, and a claim queue whose head is the arbiter. No new process.

*Superseded.* radiance manager is the arbiter (`docs/MANAGER.md` §12, §14); the board, the queue
and every engine's own plan are deleted. The text below is the record of the design that was
built first.

- Every `radiance` process links `core/mempress`. The policy is a pure function, so every process computes the same plan from the same inputs. AGENTS.md's one-build rule is what makes this safe.
- The demander arbitrates for its own demand ("the model in operation wins"). It exists exactly when a decision is needed.
- It is the smallest step from `GpuLease::acquire`/`apply` (`gpu_lease.cpp:249-345`). Three changes from today:
  - the flock is held only for a few microseconds of read-modify-write, instead of across HTTP retries for up to 120 s (`:272-292`);
  - long arbitrations are serialised by the claim queue on the board;
  - every kind of engine can give memory back, not only a text engine's KV.

Considered and rejected:
- **An arbiter inside llama-swap.** Byte-level policy in a Go fork, split across two languages, with no access to extents.
- **A standalone daemon.** A new single point of failure and a startup-ordering problem, for no information the head-of-queue agent lacks.
- **An elected leader.** It needs a failure detector and a handover; the claim queue gives mutual exclusion without one.

No wrapper is introduced between router and engine, so AGENTS.md is respected.

### 5.2 Components

```
core/mempress/
  types.h clock.h calib.{h,cpp} probe.{h,cpp} policy.{h,cpp}(PURE) board.{h,cpp}
  table.{h,cpp} agent.{h,cpp} exec.{h,cpp} hoststore.{h,cpp} spill.{h,cpp} hostbudget.{h,cpp}
  x_kv.cpp x_weights.cpp x_arena.cpp x_lora.cpp x_cond.cpp      (executors)
```

**Threads.**
- The agent control thread does HTTP to peers and board file I/O. It never touches GPU objects.
- All extent state changes run on the engine loop thread, inside `Engine::mem_tick()`. This generalises `memory_control_tick` (`engine.cpp:795-800`): a FIFO job queue replaces the single pending slot, so the 409 "already pending" (`:780`) goes away.
- `mem_tick` is called at today's tick sites (`engine.cpp:961`, `:991-993`, `:1325-1329`), in `gen_loop`'s idle branch, and between denoise passes (`core/engine_gen.cpp:54-59`).

### 5.3 The board

Directory `mem-state-dir` (recommend `/dev/shm/radiance-mem`, R-5) holds `board.json`, `board.lock` and `calib.json`. The old `leases.json` is not read. All engines restart together on a rebuild (AGENTS.md), and an engine that finds `schema != 2` refuses to start.

```json
{ "schema": 2, "epoch": 4711, "device": "/sys/bus/pci/devices/0000:03:00.0",
  "engines": [{ "token": "…", "pid": 12345, "identity": "<starttime>", "model": "radiance-swift",
    "kind": "text", "port": 18501, "state": "warm", "engine_epoch": 88, "runnable": true,
    "in_flight": 0, "last_active_ns": 0, "joined_ns": 0,
    "vram": {"committed": 0, "floor": 0, "parkable": {"slack":0,"kv_idle":0,"cond":0,"weights":0}},
    "host": {"pinned": 0, "store": 0, "floor": 0}, "disk": {"spill": 0} }],
  "claims": [{ "id": "c-…-17", "token": "…", "tier": "vram", "bytes": 0, "created_ns": 0,
    "deadline_ns": 0, "state": "waiting|arbitrating|committing", "blocked_on": [], "granted": 0 }],
  "observed": {"krea2": {"overhead_bytes": 0, "peak_bytes": 0, "n": 0}} }
```

**Rules**
- **Every access:** open the lock, `flock(LOCK_EX)`, read, prune, mutate, write `board.json.tmp.<pid>`, rename, close. The lock is never held across network or GPU calls.
- **Prune on every open:** engines and claims whose pid and start time no longer match `/proc` (`GpuLease::process_identity`, `gpu_lease.cpp:89`), orphaned spill files, and stale temp files.
- **Epoch:** incremented on every write. Engines watch the board with inotify, falling back to a 250 ms poll.
- **Updates:** an engine updates its own record only, on state transitions and at most every 500 ms. Extent detail is fetched live over HTTP.
- **Queue order:** `created_ns`, then token. The head claim's owner is the arbiter. A claim that needs only the engine's own memory (rungs 0b/1b) bypasses the queue.

### 5.4 IPC

Loopback HTTP on each engine's port, direct connections only (`core/server/admin.cpp:62-66`). Bodies are JSON, at most 64 KiB.

| Endpoint | Purpose |
|---|---|
| `GET /admin/mem` | engine report (§10.1) |
| `POST /admin/mem/park` | arbiter → victim order |
| `POST /admin/mem/activate` | hint that a request is coming (idempotent) |
| `POST /admin/mem/exit` | graceful exit |
| `POST /admin/mem/evict` | operator: drop named conversations or all idle KV |
| `GET /admin/memory` | compatibility snapshot until Stage 4, then removed |

**Park order:**
```json
{ "order_id": "c-…-17/3", "claim_id": "c-…-17", "arbiter": "<token>", "engine_epoch": 88, "deadline_ms": 4000,
  "items": [ {"kind":"slack"}, {"kind":"kv_idle","older_than_ns":123400000000,"bytes":3221225472},
             {"kind":"extent","id":4102,"gen":7}, {"kind":"weights_tail","bytes":6056574976} ] }
```
- `kv_idle` parks idle KV with `last_use_ns ≤ older_than_ns`, oldest first, until that many bytes are freed. The cutoff comes from the arbiter's global LRU merge.
- `weights_tail` parks whole layer groups from the deepest resident one downward.

**Reply:** `{order_id, engine_epoch, state, vram_freed, done:[…], refused:[{…, reason: stale_gen|pinned|activated|host_full|decommit_failed|deadline}]}`.

**Status codes:**
- `409 {"reason":"active"}`: the order asks more than rungs 0b/1c allow.
- `409 {"reason":"stale_epoch"}`: the arbiter must refetch the report.
- `410`: the engine is exiting.

**Idempotency:** the last 64 `order_id → reply` pairs are kept, so a repeated order returns the stored reply.

**Arbitration** (`Agent::arbitrate`, on the demander's control thread):
```
1 board: add claim(waiting); wait until it is the head (inotify/poll) or it expires
2 board: claim.state = arbitrating
3 probe tiers; GET /admin/mem from every live engine (750 ms each; no answer = treated as active)
4 need = bytes − H_vram; if need <= 0 go to 8
5 plan = policy::plan_vram(need + slack, demander, reports, calib); if short: set blocked_on,
  wait for a board change or 250 ms, go to 3 (yield/stop thresholds per §3.5)
6 send orders: victims in parallel, each victim's items in ladder order; sum vram_freed
7 wait until measured free >= bytes + R_vram (50 ms poll; timeout calib.free_credit_ms×4 + 2 s);
  shortfall -> go to 3 (at most 5 rounds, then §3.5)
8 board: claim.state = committing; hand the grant to the loop thread (commit/restore)
9 commit ok -> remove the claim, update the record; commit failed (memory taken) -> go to 3
```

**Crash recovery**

| Who dies | Recovery |
|---|---|
| Demander, steps 1–8 | claim pruned at the next board open; victims stay parked and self-restore on their next request (I7) |
| Victim, mid-park | the driver frees its VRAM; the arbiter's call fails and it re-probes |
| Victim, while parked | the kernel frees its host memory; the spill file is deleted at the next prune |
| Holder of the flock | the kernel drops the lock; `board.json` stays whole (written by rename) |
| Every engine | the first one to start prunes all dead records |

### 5.5 llama-swap changes

1. **Co-residency.** Replace `exclusive-workflows: +auto:orphans` in `deploy/llama-swap/config.yaml:272-279` with one set that AND-joins every radiance model (`internal/matrix/doc.go:6-11`), generated by `scripts/setup-llama-swap.py`.
2. **Profiles.** `scripts/radiance_profiles.py` stops emitting `--gpu-policy`, `--gpu-peak-mib`, `--gpu-headroom-mib` and `shared_gpu_memory`.
3. **Health.** `/health` returns 200 in every state except Loading and Exiting, so the router proxies requests to a parked engine, which queues them during Restoring.
4. **Timeouts.** The router's response-header timeout for these models (`mc.Timeouts`, patch line 1823) must be at least `mem-claim-timeout + 30 s`.
5. **No router pre-notify in v1.** The request line reaching the engine is the notification, and `activate()` fires before the body is read. If Stage 0 justifies it, add a fire-and-forget `POST /admin/mem/activate` in `FIFO.grantHandler` (`fifo.go:292`).
6. **Capacity aggregator.** `public_capacity.go` reads `/admin/mem` instead of `/admin/memory` (patch lines 1885-1888).
7. **Last-resort stop** is engine-to-engine (`/admin/mem/exit`); the router is unchanged.

## 6. In-engine integration

### 6.1 Weights pool: VMem-backed, 2 MiB-aligned layer groups

1. `Pools::configure` calls `weights_.init_elastic(...)` instead of the plain allocation (`core/mem/pools.cpp:206`). Without VMem it falls back to a whole allocation (`pools.h:98-100`) and the executor reports `parkable=0`.
2. `Mover::init` gives each static VRAM unit a park group: its layer, or one model group for `layer<0`. Groups are laid out in ascending layer order, each starting at `align_up(off, VMem::granularity())`; units inside a group stay at `RAD_ALIGN_UNIT`, and each group's end is padded. Exported as `ParkGroup{layer, off, bytes, units}` via `Mover::park_groups()`. Today units are packed at `RAD_ALIGN_UNIT` in unit order (`core/place/mover.cpp:149-151`).
3. The padding arithmetic lives in one function, `place::static_layout(plan, granule)`, used by both the planner footprint and `Mover::init`. Today `weight_footprint` mirrors the mover by hand.
4. Bring-up commits each group just before `sweep_container` uploads into it. An engine starting under pressure takes its startup claim first.
5. The slab region (expert slots and shadows) goes after the static groups, also granule-aligned.

**Restore source recorded at load.** For each group the sweep records runs of `{Source, file, offset, bytes, dst}`: from the layout-cache entry table (`core/format/layout_cache.h:12-13`, `:67-68`), or from container plane offsets for weights used as stored. A group with neither is `Rebuild`: it parks only with a HostStore copy, or as a last resort re-sweeps the container on restore.

**Host copy source.** The default park is **decommit only, no copy.** Parked layers come back from, in order of preference:
- (a) an optional HostStore copy, made only when host pressure is NONE and `calib.h2d_bps ≥ 1.25 × calib.file_to_vram_bps`;
- (b) the `.rlc` file's page cache;
- (c) O_DIRECT reads through the existing pinned-window path.

The host copy is the first thing host pressure reclaims (H0). Considered: always copying into pinned host would double Swift's pinned footprint for bytes already on disk, and a tmpfs layout cache would mean 14.43 GiB of unreclaimable shared memory on a host that is already swapping.

### 6.2 Pause and resume

- **Pause.** Under `sched_.hold()` with `in_flight==0`, set `runnable_=false`. `Scheduler::step()` then returns no batch: one check beside the existing runtime-policy gate (`scheduler.h:237-254`). The image driver's `gen_->next()` honours the same flag. HTTP requests are still accepted and queue as today.
- **Drain.** Sync compute, lanes, drafter and park streams. This is legal because nothing is in flight.
- **Resume.** The first queued request calls `activate()`. Admission stays held until every required `Er` is enqueued, then `runnable_=true`.
- Parking KV never pauses a model.

### 6.3 KV parks as prefix-cache block entries, not raw pages

#### Scheduler stalls during host allocation

On 2026-11-26, Swift's decode counter stopped while a single KV park spent 356.4 seconds
allocating host slots. The copy took 24 ms. The worker logged a 64 MiB host claim timeout
about every four seconds. The same worker PID resumed after the park returned. One original
stream completed with a tool call, the other had already disconnected, and later parks took
324.2 and 96.4 seconds. The service recorded no OOM kill during these stalls.

The park budget now covers slot planning and its manager reply waits. After the first failed
growth attempt the park uses existing host slots only. A scheduler reserve can evict remaining
idle candidates when the deadline expires. Completed copies are retained, and active KV and
the restore's own chain are protected. A manager-ordered park instead defers candidates it has
not processed. Device calls already in progress still need to return. The control reader also
returns zero reclaimed bytes when it cannot take the host-store lock immediately, leaving it
available to deliver allocation replies. The source exhibited this lock cycle, while the
incident logs showed timeouts without identifying the contested lock.

The defaults are `mem-reclaim-deadline-ms = 4000`, `mem-host-store-reply-ms = 1000`,
`mem-host-claim-reply-ms = 3000`, and `mem-kv-park-grow-host = on`. Retry backoff for a
refused claim uses `mem-claim-retry-ms`. A finite park budget caps both per-reply timeouts.
Set `mem-kv-park-grow-host = off` to restrict synchronous parking to already mapped slots.
A cache eviction may cause extra prefill on a later turn. Deployment and a multi-stream GPU
replay remain pending.

KV moves by gather into host slots and scatter back into fresh blocks. Why:
1. The pool is layer-major and a block is 16 fragments (`kvtier.h:36-43`), so one granule holds many conversations' rows.
2. Scatter moves restored blocks to the lowest free ids, which compacts the pool for free.
3. `IdleTiers`/`TierExec` already implement and test this: copy on idle, clean on device, drop on demand, restore on a hit (`kvtier.h:8-17`).
4. Raw pages would need per-conversation virtual ranges, which changes the kernels' block addressing.

**`x_kv` changes**
- **Elastic KV commit:**
  - `carve` reserves VA for the full ceiling with granule-aligned layer bases;
  - a chunk bitmap tracks blocks held per chunk;
  - the first block handed out in a chunk commits it; `grow_for` (`kv.cpp:880-910`) becomes the single growth point and calls `Agent::claim` on a shortfall;
  - rung 0 decommits fully free chunks.

  This replaces `resize()`'s truncation from the top (`kv.cpp:1059-1119`) and its "no reference above the cap" refusal (`:1063-1070`).
- **Allocator:** Stages 3–7 keep the lowest-first heap, so only chunks that are wholly free can be decommitted. Stage 8 adds chunk affinity: a sequence fills its own open chunk, then the fullest partly-used chunk, then the lowest empty committed one, then a new one.
- **IdleTiers** keeps its records and jobs (`kvtier.h:86-125`) but takes slots from `mp::HostStore`. When an allocation fails, the agent runs the host ladder instead of the local DropHost. `host_cap_bytes` and `--prefix-cache-mib` go away.
- **Park** is `PrefixCache::drop_clean()` limited to the ordered LRU cutoff (`core/mem/prefix.h:309`), then chunk decommit. Write-back runs ahead whenever pressure is LOW or higher, or always with `mem-kv-shadow=always`.
- **Restore** is the existing prefix-hit `ToDevice` path at admission, after a claim for the hit's bytes. Only the requested conversation is restored.
- **State slots** of sequences that are not running count as Slack (`release_idle_states`, `kv.h:476`; decommitted by `state_tails`, `kv.cpp:1042-1047`).
- **Snapshots** move to a second HostStore slot class. `--checkpoint-slots` stays as a retention count, but memory is pinned per snapshot taken, not reserved up front.

### 6.4 Folding in memory_control, the loans and IdleTiers

- **`Engine::memory_control*`** (`engine.cpp:775-918`) is deleted in Stage 4. Its job marshalling becomes `mem_tick`'s queue. `runtime_policy` publication (`:913`) stays, as the way the agent tells the scheduler the context it can currently grant: `committed tokens + (H_vram + X_vram)/bytes_per_token`, recomputed on every board epoch.
- **The gate** `ranks==1 && pool.elastic() && !lending_ && prefix_cache_mib==0` (`:814`) dissolves:
  - the host tier is always on;
  - expert lending becomes a low-priority in-process claim, satisfied only from the engine's own Slack and recalled first, before rung 0, whenever anyone claims.
- **"Loan vs resize"** (`kv.cpp:891`, `:1061`, `set_loan` `:1041`) becomes one rule: every chunk is exactly one of held, free-committed, lent or decommitted.

### 6.5 What happens to each existing mechanism

| # | Mechanism | Becomes | Notes |
|---|---|---|---|
| 1 | `vram_budget_resolve` (`core/mem/vram_budget.cpp`) | Removed in Stage 5 → `startup_demand()` | statics + arena + first-request KV form the startup claim |
| 2 | `Pools::configure` (`pools.cpp:163-238`) | Executor | both device pools elastic; "budgets do not fit" becomes a claim timeout |
| 3 | Placement planner tiers | As-is | its VRAM input is the granted bytes |
| 4 | startup `layer_offload` (`planner.cpp:580-650`) | As-is | such a model reports weights `parkable=0` in v1 |
| 5 | `Mover::init` static region | Executor | park groups |
| 6 | `sweep_container` + layout cache | Executor | records restore sources; reused as the restore reader |
| 7 | `VMem` | As-is | the foundation |
| 8 | heat swaps, Mover issue/balance/retire, Move FSM | As-is | slab total bounded by the agent's grant |
| 9 | KV→expert loan (`engine.cpp:1926-1971`) | Absorbed | in-process low-priority claim |
| 10 | arena→expert loan | Absorbed | arena top becomes a Slack extent with a lent state |
| 11 | prefill stager | As-is | buffers registered: Working, or Slack when idle |
| 12 | file stager / `--weights-disk-tier` | As-is | pinned windows via HostBudget; its reader shared with weight restore |
| 13 | xprefetch | As-is | Slack when idle |
| 14 | `IdleTiers` / `TierExec` | Executor (`x_kv`) | slots from HostStore |
| 15 | scheduler trim / evict_lru / trim_for (`prefix.h:299-348`) | Absorbed | `Agent::reclaim_local`: park to host, not delete |
| 16 | `expire_tick` TTL (`engine.cpp:2135`) | Executor | E7 with `reason=ttl`, the only time-based drop |
| 17 | `evict_idle` = `prefix.clear()` (`engine.cpp:883-886`) | Removed | park, plus explicit `/admin/mem/evict` |
| 18 | `drop_clean` (`engine.cpp:2112-2117`) | Executor | the KV park primitive |
| 19 | tier DropHost (`engine.cpp:2119-2132`) | Absorbed | host rungs H3–H5 |
| 20 | preemption by recompute | As-is | - |
| 21 | checkpoint save/restore (`kv.h:584-610`) | Executor | slots from HostStore |
| 22 | `memory_control_now` resize | Removed (Stage 4) | chunk commit/decommit |
| 23 | LoRA slots | Executor (`x_lora`) | - |
| 24 | LoRA delta build and scratch (`engine_lora.cpp:562-592`) | Executor | scratch by claim; upload on the park stream; the delta is an extent |
| 25 | `--kv-resident` streaming | As-is | KV `parkable=0` in v1 |
| 26 | `GpuLease` (`core/mem/gpu_lease.*`) | Removed (Stage 4) | → `mp::Board`; `resident_bytes` and `process_identity` move to `probe` |
| 27 | lease reconcile thread (`engine.cpp:3009-3020`) | Removed | regrowth through on-demand claims |
| 28 | image `wait_free` / peak envelope | Absorbed | arbitration step 7; computed demand + learned overhead |
| 29 | `lockable_room`, `--image-min-available-ram-mib` | Absorbed | HostBudget + host claims |
| 30 | exclusive matrix set | Removed (config) | §5.5 |

### 6.6 The five prefix-eviction paths collapse to two functions

Entries leave VRAM only through `x_kv::park(cutoff, bytes)` and stop existing only through `x_kv::drop(keys, reason)`:

| Today | Becomes |
|---|---|
| scheduler trim/evict | `reclaim_local` → park |
| `expire_tick` | `drop(ttl)` |
| `evict_idle` | removed; `/admin/mem/evict` → `drop(admin)` |
| `drop_clean` in `tier_tick` | park |
| tier DropHost | H3 spill, then H5 `drop(host_full or disk_full)` |

### 6.7 Arena and other VRAM outside the pools

`Agent::register_vram(tag, ptr, bytes, Class, hooks)`.
- **Arena** (`core/runtime/arena.h:31`) moves to a VMem range. An idle engine decommits it (Slack, rung 0a) and recommits it at activation with no copy. Image engines commit the arena for the request being admitted, not for `--image-gen-max-pixels`.
- **Small buffers** (Swift's staging is about 77 MiB) are accounted, not parkable, in v1.

### 6.8 One pinned-host ledger

`mp::HostBudget::pin(tag, bytes, kind)` and `unpin` wrap `rad_dev_alloc(…HOST_PINNED|HOST_MAPPED)`. Every caller in `core/` goes through it: find them with `grep -rn "RAD_MEM_HOST_PINNED\|RAD_MEM_HOST_MAPPED\|rad_dev_map_file" core`.
- Known callers: the host pool, embedding, prefix arena, snapshot store, step staging, O_DIRECT windows, file stager windows, kvstream mirrors, LoRA staging, kargs rings.
- Each `pin` checks `lockable_room` and the pin cap; on a shortfall it posts a host claim and records the allocation for `/admin/mem`.
- **Floor:** only what the model cannot run without (embedding, host pool for planned units, staging). Everything else is elastic through HostStore.
- **HostStore:**
  - segments of `calib.host_segment_bytes` (default 64 MiB), pinned on demand;
  - a slot bitmap per class (`kv_entry`, `snapshot`, `weights`, `delta`);
  - consecutive-run allocation preserved (`HostArena::alloc_run`, `hostarena.h:46-48`);
  - a fully free segment is unpinned after `store_idle_ms` (5000), or at once under pressure.

## 7. Image engines

Image engines run the same agent. They are usually the model in operation, and they also park.

**As demander:**

`demand` = Σ non-Resident groups + arena plan for this request's pixel count + LoRA delta for the requested stack (if not Resident) + build scratch + cond pool (qwen) + `observed.overhead_bytes`.

**As victim** (idle), in ladder order:

| Extent | Size | Park | Restore |
|---|---|---|---|
| Arena | 1.9–4.2 GiB krea2, 1.36 GiB qwen | decommit (0a) | commit only |
| `kv_cond` (qwen) | 6.00 GiB | drop if request-scoped (2) | commit only |
| LoRA delta with cache file | about 6.5 GiB | decommit (3a) | read the cache |
| Layer groups | 7.02 GiB krea2, 3.71 GiB qwen | decommit, deepest first (3a) | layout cache or container |
| LoRA delta without cache | about 6.5 GiB | D2H to HostStore, or drop (3b) | H2D, or rebuild (about 10 s) |

**Notes**
- **Stage 6 check:** confirm in `core/gen/qwen_pipeline.cpp` that no conditioning is reused across requests. Anything reused becomes a dirty extent.
- **krea2's "KV 8.42 GiB"** is VA only. It is reported as `va_reserved`, never as memory.
- **Loop:** `gen_loop` (`core/engine_gen.cpp:42-59`) calls `mem_tick()` in its idle branch and between denoise passes, and `gen_->next()` honours `runnable_`. Orders against an active image engine are answered `409 active`. No mid-render pause in v1.
- **LoRA:** recommend `lora-delta = cache` for the krea2 profiles once there is disk room (O-3). The delta is then clean, parking it is free, and the 10 s rebuild disappears.

## 8. Policy details

### 8.1 Clock and recency
- `mp::now_ns()` is `CLOCK_BOOTTIME`, the same in every process. Engine stamps from `rad_mono_ns()` (`core/rad_internal.h:91`) are converted with an offset captured at agent start.
- Recency sources:
  - conversations: `PrefixCache::touch` and `IdleTiers::note_hits` (`prefix.h:491`, `kvtier.h:113-115`);
  - models: `last_active_ns`, stamped at admission and completion;
  - weight groups: their model's recency.

### 8.2 Scoring
- The class order is absolute (I5), and KvIdle is strict LRU, as specified.
- Other rungs sort by descending `V(e) = idle_s(model) / (restore_s + park_s + 0.05)`:
  - `restore_s = bytes/bw(source) + fixed(source)`, from `calib.json`;
  - `park_s = clean ? 0 : bytes/d2h_bps`.
- `V = 0` (taken last on its rung) if the extent's model has a claim queued.
- `V = 0` within `T_hold = max(2 s, 4×restore_s)` of the extent's last restore (anti-thrash).

### 8.3 Restore-ahead
- At activation all weight groups restore in ascending layer order, overlapping body read and tokenisation.
- KV restores for the specific prefix hit after lookup.
- No speculative restore of other conversations.

### 8.4 Hysteresis and slack
- Claims ask for `need + slack`, with `slack = min(W/2, 256 MiB)`. Slack left over is ordinary free memory, not a reservation.
- KV commits ahead by one chunk per running sequence.
- Free chunks are decommitted only on rung 0, or after `slack_idle_ms` (30000) at LOW pressure or higher.

### 8.5 Opportunistic unpark
- A ParkedPartial engine restores in the background, most recently used model first, when `H_vram ≥ bytes + W`, no claim has existed for `unpark_quiet_ms` (30000), and host pressure is NONE.
- Any claim cancels it.

### 8.6 Fairness
- Claims are served in FIFO order.
- An active engine blocking a foreign claim yields at its next request boundary (`yield_after_ms` = 0). Its own queued requests form a claim behind the one it yielded to.
- Swift and krea2 traffic therefore alternates strictly, at request boundaries.
- No mid-request pause in v1 (O-5).

### 8.7 Background bandwidth
- KV write-back, spills and unpark share a token bucket: 25% of `d2h_bps` or `disk_write_bps` while any engine is Active, unlimited otherwise.
- Background copies never use a compute stream.

### 8.8 Worked sizing

Bandwidths here are assumptions (4.8 GiB/s inferred from the cold load, 10 GiB/s a guess for PCIe 5); Stage 0 replaces them. Card 31.86 GiB, reserve 0.25 GiB.

**A. Swift idle with 3 conversations of 60K tokens (5.49 GiB at 32 KiB/token); krea2 without LoRA (about 11.61 GiB)**
- Swift without KV: 16.82 GiB. Room left for KV: 3.18 GiB.
- Rung 0a takes the arena (0.82 GiB), leaving 4.00 GiB.
- Rung 1a parks 1.49 GiB: about 46K tokens of the oldest conversation, tail first.
- No layers move.
- A later restore of those 1.49 GiB takes 0.15–0.31 s.

**B. Same, krea2 with LoRA delta (21.23 GiB)**
- Need 21.48 GiB. Swift with everything parkable parked except layers: about 16.0 GiB free is 15.86 GiB, so 5.62 GiB short.
- Park all KV (to host), the arena, and 23 layer groups (layers 41–63, 5.64 GiB).
- Swift's next request: about 1.2 s of layer restore at 4.8 GiB/s (0.56 s at 10 GiB/s) plus 0.2–0.4 s for that conversation's KV.
- Today the same sequence is a full process restart with every conversation re-prefilled.

**C. Host side of B**
- 5.49 GiB of KV goes to HostStore. About 18 GiB of RAM is available.
- Root has only about 4.5 GiB of usable spill room, so a full 13.9 GiB KV pool cannot be preserved today: the oldest conversations would be dropped (with a log line each). See O-3.

## 9. Configuration

### 9.1 The options today

The engine's own (`[global]`, `[text]`/`[image]` or `[model:NAME]`): what it needs to execute and
report. `radiance.defaults.conf` lists every one.

| Key | Default | Meaning |
|---|---|---|
| `mem-device` | first card's sysfs path | the card this engine measures, and the one radiance manager arbitrates |
| `mem-calib` | `runtime/mem/calib.json` | the measured bandwidths and latencies |
| `mem-host-reserve-mib` | 4096 | `R_host`: host RAM its pins never cross |
| `mem-spill-dir`, `mem-disk-reserve-gib` | `runtime/mem-spill`, 4 | the disk tier and the room it keeps |
| `mem-claim-timeout` | 120 | seconds a request waits for memory before a 503 |
| `mem-claim-retry-ms` | 250 | before a refused claim is asked again |
| `mem-publish-ms` | 500 | unchanged extents are pushed to the manager at most this often |
| `mem-reclaim-deadline-ms` | 4000 | a park of its own idle KV for its own use stops here |
| `mem-report-timeout-ms` | 750 | how long `/admin/mem` waits for the engine loop |
| `mem-kv-shadow` | pressure | `pressure` or `always`: when idle KV gets a host copy ahead of a park |
| `vram-reserve-mib` | 96 | VRAM left unclaimed when it sizes itself; radiance manager writes its own reserve here |

The arbitration's (`[manager]`, `docs/MANAGER.md` §3.1 and §14): `mem-vram-reserve-mib` (256, the
only VRAM floor), `mem-watermark-fraction`, `mem-vram-watermark-floor-mib`, `mem-slack-fraction`,
`mem-slack-cap-mib`, `mem-hold-min-ms`, `mem-hold-restore-multiple`, `mem-score-epsilon-ms`,
`mem-arbitration-rounds`, `mem-park-deadline-ms`, `mem-credit-wait-multiple`,
`mem-credit-wait-extra-ms`, `mem-exit-wait-ms`, `mem-yield-after-ms`, `mem-free-poll-ms`,
`mem-arbiter-poll-ms`, `mem-report-wait-ms`, `mem-grant-settle-ms`, `mem-pressure-poll-ms`.

No per-model memory numbers anywhere.

### 9.2 Removed, and what replaces each

Each is refused by name with its replacement (`g_removed`, `core/config.cpp`; `tests/config_test.cpp`
has a case for each).

| Removed | Replacement |
|---|---|
| `deploy/llama-swap/gpu-policy.json`, `--gpu-policy`, `--gpu-peak-mib`, `--image-first-virtual-kv`, `--shared-gpu-device`, `--shared-gpu-min-headroom-mib` | none: the GpuLease is gone; radiance manager arbitrates from the engines' claims |
| `--gpu-headroom-mib` | renamed `--vram-reserve-mib` |
| `--gpu-memory-mib` | none: an engine's share is decided from its claims |
| `--vram-weights-mib`, `--vram-kv-mib` | none: the budget resolver splits the card |
| `--prefix-cache-mib`, `--prefix-cache-host-mib` | none: the host tier is always on and elastic |
| `--host-pool-mib` | kept, for MoE expert tiering only |
| `--host-headroom-mib`, `--image-min-available-ram-mib` | `--mem-host-reserve-mib` |
| `--mem-manager`, `--mem-arbiter`, `--mem-state-dir`, `--mem-overhead-weight` | none: the manager is the only arbiter and there is no board |
| `--mem-board-poll-ms`, `--mem-board-update-ms` | `--mem-claim-retry-ms`, `--mem-publish-ms` |
| `--mem-host-watermark-floor-mib`, `--mem-disk-watermark-floor-mib` | none: only a report line read them |
| `--mem-vram-reserve-mib`, `--mem-watermark-fraction`, `--mem-vram-watermark-floor-mib`, `--mem-slack-*`, `--mem-hold-*`, `--mem-score-epsilon-ms`, `--mem-arbitration-rounds`, `--mem-park-deadline-ms`, `--mem-credit-wait-*`, `--mem-exit-wait-ms`, `--mem-yield-after-ms`, `--mem-free-poll-ms` | the `[manager]` key of the same name |
| `/admin/memory` | none: the manager orders parks with `/admin/mem/park` |
| matrix `exclusive-workflows` | the co-resident set |

## 10. Observability

### 10.1 `GET /admin/mem`

```json
{ "schema": 2, "model": "radiance-swift", "token": "…", "state": "parked_partial", "runnable": false,
  "in_flight": 0, "engine_epoch": 89, "last_active_ns": 0,
  "tiers": { "vram": {"capacity":0,"free":0,"reserve":0,"claims":0,"headroom":0,"level":"high",
                      "self":{"committed":0,"working":0,"slack":0,"kv_idle":0,"cond":0,"weights":0,"va_reserved":0,"unaccounted":0}},
             "host": {"available":0,"reserve":0,"level":"none","self":{"pinned":0,"floor":0,"store":{"kv":0,"snapshot":0,"weights":0,"delta":0}}},
             "shm": {"free":0}, "disk": {"free":0,"reserve":0,"level":"none","self":{"spill":0}} },
  "weights": {"groups":65,"resident":42,"parked":[{"first":41,"last":63,"bytes":0,"source":"layout_cache"}]},
  "kv": {"chunks":{"total":0,"committed":0,"free":0},
         "conversations":[{"id":"…","tokens":60000,"last_use_ns":0,"vram_bytes":0,"host_bytes":0,"disk_bytes":0,"state":"parked_host","pins":0}]},
  "extents_other":[{"id":7,"kind":"arena","class":"slack","state":"absent","bytes":0}],
  "claims":[{"id":"…","tier":"vram","bytes":0,"age_ms":0,"state":"waiting","blocked_on":["krea2"]}],
  "counters": {"parks":0,"restores":0,"spills":0,"drops":0,"park_bytes":0,"restore_bytes":0,"restore_ms_p50":0,"restore_ms_p99":0,"claims":0,"claim_wait_ms_p99":0,"refused":0,"exits_ordered":0},
  "calib": {"h2d_bps":0,"d2h_bps":0,"file_to_vram_bps":0,"disk_write_bps":0,"commit_us_per_gib":0,"decommit_us_per_gib":0,"free_credit_ms":0,"measured_at":"…"} }
```

### 10.2 Metrics

On each engine's `/metrics` (`Agent::metrics`, `core/mempress/agent.cpp`), all built:
- `rad_mem_tier_free_bytes{tier}`, `rad_mem_tier_headroom_bytes{tier="host"}`, `rad_mem_pressure_level{tier="vram"}`
  (the level radiance manager told this engine; none for one started by hand)
- `rad_mem_extent_bytes{class,state}`, `rad_mem_model_state{state}`
- `rad_mem_transitions_total{class,from,to,reason}`, `rad_mem_moved_bytes_total{class,direction}`:
  KV entries and bytes parked and restored, layer groups parked and restored, free chunks and arena
  given back, conditioning dropped, a LoRA delta parked
- `rad_mem_dropped_bytes_total{class,reason}` (alert on any increase): content dropped, by the KV
  executor's reason. Every known reason (`no_host_tier`, `host_full`, `ttl`, `admin`, `corrupt`,
  `disk_full`, `restore_failed`) is there at zero from the start
- `rad_mem_restore_seconds{class}` (sum and count), `rad_mem_claim_wait_seconds`
- `rad_mem_claims_total{result}`, `rad_mem_orders_total{result}`, `rad_mem_refused_total{reason}`
  (an order refused, by its reason; `claim` for a claim the manager refused)
- `rad_mem_unaccounted_vram_bytes`, `rad_mem_draining_vram_bytes`, `rad_mem_resident_vram_bytes`,
  `rad_mem_host_pinned_bytes{use}`, `rad_mem_jobs_total{result}`

`rad_mem_exit_orders_total` and the VRAM headroom left with the board: an engine orders nobody
and holds no threshold. The manager's `/metrics` (`docs/MANAGER.md` §10) has the orders it sent,
the claims it arbitrated and the card's pressure, free memory and headroom.

Test: `mempress_agent_test` `each_memory_metric_moves_when_its_event_happens` reads every series
at zero, then after its event.

### 10.3 Logs

One Info line per transition:
```
I mem: park   kv_idle  conv=3fa9… 46080 tok 1.49 GiB vram->host (shadow hit, 0 copied) for claim c-…-17 by krea2 [rung 1a, H_vram=-1.49 GiB]
I mem: park   weights  layers 41..63 5.64 GiB decommit (source layout_cache) for claim c-…-17 by krea2 [rung 3a]
I mem: restore weights layers 41..63 5.64 GiB in 1180 ms (4.78 GiB/s) on activation
W mem: drop   kv_idle  conv=77b2… 120000 tok 3.66 GiB reason=disk_full (re-prefill on return)
I mem: model  warm -> parked_partial (order c-…-17/3)
```

The startup `decide()` log gains a MEMORY section.

### 10.4 Dashboard

In `core/server/dashboard.cpp` and `deploy/grafana/radiance.json`:
- **Card bar:** one stacked bar of the 31.86 GiB by model and class, with the reserve marked.
- **Per model:** state badge; a 65-cell layer strip (resident or parked); conversations with tier pills and age.
- **Host bar** and **disk bar.**
- **Event feed:** the last 50 transitions with reasons.
- **Claim queue.**
- **Router view:** aggregates every engine's `/admin/mem`.

## 11. Failure modes and safety

| Failure | Behaviour |
|---|---|
| Two demanders race for freed VRAM | the queue serialises radiance engines; a foreign client is caught by commit failure → re-plan (5 rounds, then §3.5); a partial `VMem::commit` rolls back (`core/device/dispatch.cpp:342-356`) |
| Victim killed (-9) mid-park | the arbiter's call fails; re-probe sees the freed VRAM; board pruned |
| Victim killed while parked | its host memory is freed; the spill file is deleted at the next prune; its conversations are lost with it, as with any crash today |
| Demander killed mid-claim | pruned; victims self-restore (I7) |
| Crash during Restoring | llama-swap restarts the process on the next request |
| Driver slow to credit freed memory | step 7 timeout (calibrated `free_credit_ms`), warning with sysfs vs fdinfo, re-plan; never commit on faith (I9) |
| Decommit fails | stays backed, `decommit_failed`, not counted as freed |
| Commit fails on restore | stays parked, re-claim; 503 after `mem-claim-timeout` |
| Host RAM exhausted / cgroup limit | HostBudget pre-check; the host ladder runs; a D2H refused for lack of host room is refused before any VRAM is released |
| Disk full / write error | stays ParkedHost; disk CRITICAL; H5 drop with `reason=disk_full` |
| Spill corruption | per-record FNV-1a 64: dirty KV drops (`reason=corrupt`); clean weights use the next source |
| Layout cache deleted while serving as a source | the fd stays open for the engine's life; fallback is a container re-sweep |
| Partial failure mid-order | items are independent and idempotent; the arbiter re-plans the rest |
| Board corrupt | treated as empty, error logged; engines re-register |
| Stale plan | `gen` / `engine_epoch` mismatch → item refused, re-plan |
| Request arrives for a victim mid-park | finish the current item, refuse the rest, queue a claim |
| Kernel reads an unbacked range (bug) | debug guard fails loudly; in release, unreachable by construction (`runnable_` gate + stream wait on `Er`) |
| Kernel OOM killer | `mem-host-reserve-mib`, and pins that would cross it are refused |

## 12. Testing strategy

**12.1 Unit tests (pure)**
- `tests/mempress_policy_test.cpp`:
  - pressure levels at every boundary;
  - ladder order over random fleets of 1–4 engines (I5);
  - global LRU for KV;
  - best-fit tail; `T_hold`; the queued-claim exemption;
  - golden plans A and B from §8.8;
  - host ladder order, with Drop only when disk is CRITICAL.
- `tests/mempress_board_test.cpp`, with a fake `/proc` as in `tests/gpu_lease_test.cpp`:
  - join, prune and queue order;
  - a reused pid with a different start time;
  - a torn temp file; a schema mismatch;
  - concurrent read-modify-write keeps the JSON valid and the epoch monotonic.
- `tests/mempress_probe_test.cpp`: fake sysfs, fdinfo, meminfo and cgroup trees.

**12.2 State-machine property tests** (`tests/mempress_fsm_test.cpp`)
- Random event sequences: orders, touches, activations, copy-landed, barriers, deadlines, and injected errors at every action.
- Checked after every step:
  - I1–I8;
  - every decommit is preceded by a barrier;
  - no dirty extent leaves without a copy unless it is a logged Drop;
  - bytes are conserved;
  - no reachable deadlock.

**12.3 Host-backend tests** (`tests/mempress_host_test.cpp`)
- A weight group parked and restored compares byte for byte.
- KV park and restore through IdleTiers/TierExec on HostStore continues token-exact (extending `tests/mem_test.cpp` and `tests/kv_window_test.cpp`).
- Chunk decommit never unbacks a held block.
- Spill and restore with checksums, ENOSPC and short writes.
- Two engines on one board with fake transports (the `GpuLease::remote` pattern, `gpu_lease.h:72`).

**12.4 GPU tests**
- `mem_vmem_weights`: 100 park/restore cycles with generation in between give output bit-identical to a run that never parked (fixed seed, greedy), and the verify checksums pass.
- `mem_barrier`: the decommit happens after the barrier.
- `mem_cross_process`: time from a decommit in A to a successful commit in B.
- Throughput with elastic weights within 1% of a plain allocation.

**12.5 End-to-end** (`scripts/mem-e2e.py`, recording `/admin/mem`, sysfs free every 50 ms, and dmesg)

| # | Scenario | Pass criteria |
|---|---|---|
| S1 | Swift with 3 idle conversations of about 60K tokens; a krea2 request (no LoRA) | krea2 renders; Swift stays up; bytes parked ≈ §8.8 A; 0 conversations dropped; no layers parked |
| S2 | S1, then a turn on each conversation | every turn is a prefix hit; output matches a control run; restore ≤ 1.5 × bytes/bandwidth + 0.3 s |
| S3 | krea2 with LoRA delta; Swift idle with a full KV pool | krea2 renders; Swift goes parked_partial with a contiguous layer tail; any drops are exactly the oldest conversations and are logged |
| S4 | A Swift request during a krea2 render | render time within 3% of solo; Swift starts within remaining render + restore + 0.5 s |
| S5 | Alternate Swift and krea2 × 50 | no process restarts; no OOM; per-switch cost ≤ restore estimate; bytes moved per switch don't grow; 0 bytes dropped |
| S6 | Swift, krea2, qwen-edit round robin | as S5; `kv_cond` is dropped, never copied |
| S7 | `kill -9` Swift while parked_partial; `kill -9` krea2 mid-arbitration | the board heals at the next prune; survivors serve their next request; no orphan spill files |
| S8 | A memory hog takes MemAvailable down to the reserve | spill, then drop, in LRU order; no OOM kill; every drop logged |
| S9 | Fill the spill dir | spills refused; engines keep serving; drops logged with `disk_full` |
| S10 | 6 h soak of mixed traffic (`scripts/agentreplay.py` + images) | sysfs used never exceeds capacity − reserve at a commit; unaccounted VRAM stable; no leaks |

## 13. Staged implementation

Every stage ships on its own and leaves `build/` green. Behaviour changes sit behind `mem-manager`. Order: 0 → 1 → 2 → 3 → 4 → {5, 6, 7; 5 before 6 preferred} → 8. About 59 engineer-days in total. First user-visible win: Stage 3 (conversations survive an image model). Second: Stage 4 (no more process restarts).

**Stage 0: Measure (3 d). No behaviour change.**
- Create `tools/rad_membench.cpp` (beside `tools/vmemprobe.cpp`) and `scripts/mem-footprint.py` (from `scripts/drm_memory.py` and `scripts/measure-image-budget.py`). Results go to `calib.json`.
- Measure:
  1. H2D and D2H bandwidth at 2 MiB, 64 MiB, 1 GiB and 8 GiB; one copy and 4 at once; card idle and while Swift decodes.
  2. H2D into a VMem range vs a plain allocation.
  3. Commit and decommit latency per GiB.
  4. Time from a decommit in process A to a successful commit in process B, and to sysfs credit.
  5. Pin and unpin latency at 64 MiB and 1 GiB.
  6. File → VRAM from `.rlc` and container: O_DIRECT vs buffered, cold vs cached, on this ZFS.
  7. Spill-dir write bandwidth, and whether O_DIRECT works on ZFS.
  8. Real per-model footprints, idle and peak: Swift; krea2 with and without LoRA at 512², 768², 1024², 2048²; qwen-edit; kroma.
  9. Swift decode tok/s with VMem-backed weights.
- **Exit:** the calibration file exists, plus a short report on (a) prompt cross-process credit, (b) under 1% throughput cost, (c) the fastest restore source. If (a) or (b) fails, stop and revisit Stages 4–5 with the user.

**Stage 1: Core library and pure policy (5 d)**
- Create `core/mempress/{types.h, clock.h, calib.*, probe.*, policy.*, table.*}` with the §12.1 tests.
- Move `resident_bytes` and `process_identity` into `probe`.
- Verify: unit tests, including the golden plans.

**Stage 2: Accounting and observability in shadow mode (4 d)**
- Create `agent.*`, `exec.*`, `hostbudget.*`.
- Call `mem_tick` at `engine.cpp:961`, `:991`, `:1325` and in `engine_gen.cpp`'s idle branch.
- Add `GET /admin/mem` (`core/server/server.cpp:245`); dashboard and Grafana panels.
- Every pinned allocation goes through HostBudget, pass-through for now.
- Register all pools, arena, staging and KV. The agent logs the plan it would make whenever GpuLease acts.
- Verify: Σ extents + unaccounted equals sysfs used within 1% for each model.

**Stage 3: KV executor inside one engine (10 d)**
- Create `hoststore.*` and `x_kv.cpp`.
- Modify:
  - `core/mem/kv.{h,cpp}`: aligned bases, chunk bitmap, commit on allocate in `grow_for`, decommit of free chunks;
  - `core/mem/kvtier.*` and `core/runtime/tierexec.cpp`: slots from HostStore;
  - `core/mem/prefix.*`: the two entry points of §6.6;
  - `core/engine.cpp`: tier_tick, expire_tick and loan_tick move behind `x_kv`;
  - the snapshot store moves to HostStore.
- The `/admin/memory` handler calls `x_kv::park` instead of `prefix.clear()`, so conversations stop being lost when an image model is admitted beside Swift.
- Verify: the §12.3 KV tests, S2 in single-engine form, `scripts/kv-multiturn-recall.py`.
- Removes: `--prefix-cache-mib` sizing, the fixed host arena, and the `!lending_` and `prefix_cache_mib==0` terms of the gate.

**Stage 4: Board, arbitration, co-residency with KV-only reclaim (8 d)**
- Create `board.*`, arbitration in the agent, and the `/admin/mem/{park, activate, exit, evict}` endpoints.
- Modify:
  - lease wiring in `core/main.cpp:85-87` and `engine.cpp:2986-3020`;
  - the `mem-*` keys and deprecations in `core/config.cpp`;
  - `scripts/radiance_profiles.py`, `scripts/setup-llama-swap.py`;
  - the co-resident set in `deploy/llama-swap/config.yaml`;
  - `public_capacity.go` in the patch;
  - `radiance.conf`.
- Without layer parking, krea2 with LoRA next to Swift still falls to rung 4 (exit), but only when the arithmetic requires it.
- Verify: board tests; S1, S2, S4, S5 without LoRA; S7.
- Removes: `core/mem/gpu_lease.*` (tests ported), `gpu-policy.json`, the reconcile thread, `memory_control*`, `--gpu-policy`, `--gpu-peak-mib`, `--image-first-virtual-kv`, `peak_vram_mib`, the `--gpu-headroom-mib` semantics, and the exclusive matrix.

**Stage 5: Elastic weights and layer parking (10 d)**
- Create `x_weights.cpp`.
- Modify:
  - `pools.cpp:206`: the elastic weights pool;
  - `core/place/mover.*`: park groups, with `static_layout` shared with the planner;
  - `core/engine_bringup.cpp`: commit per group, record restore sources, a `restore_group()` reader;
  - `core/sched/scheduler.*`: the `runnable_` gate;
  - `core/runtime/issue.cpp`: the debug guard;
  - `vram_budget.cpp` reduced to `startup_demand()`.
- Verify: §12.4 GPU tests; S3; S5 with LoRA; bit-identical output after 100 cycles.

**Stage 6: Image engines as victims (7 d)**
- Create `x_arena.cpp`, `x_lora.cpp`, `x_cond.cpp`.
- Modify:
  - `core/runtime/arena.*`: VMem-backed, committed per request;
  - `core/engine_lora.cpp` (`:278`, `:562-592`): the park stream, scratch by claim, the delta as an extent;
  - `core/engine_gen.cpp` and `core/gen/driver.*`;
  - the qwen `kv_cond` check.
- Verify: S6; krea2 ↔ qwen-edit alternation; a LoRA switch under pressure.

**Stage 7: Host and disk tiers (6 d)**
- Create `spill.*`.
- The agent runs the host and disk ladders; HostBudget enforces the reserve; the layout cache takes its free-space check from `probe`.
- Verify: spill tests; S8, S9, S10.

**Stage 8: Refinements (6 d)**
- Chunk-affine KV allocator.
- Per-layer restore pipelining.
- Opportunistic unpark.
- Optional router pre-notify.
- Unpinning the embedding of a ParkedFull engine.
- Deleting the deprecated flags.

## 14. Open questions and risks

| ID | Item | Recommendation |
|---|---|---|
| R-1 | Freed VMem may be credited to other processes slowly or incompletely (`tools/vmemprobe.cpp:3-5`) | Stage 0 item 4. If it fails, layer parking falls back to free-and-reallocate per group, which loses address stability and needs a residency table for dense weights. Decide before Stage 5. |
| R-2 | 2 MiB mappings may cost throughput | Stage 0 item 9. If over 1%, commit with the largest granule the driver offers and keep 2 MiB only as the alignment. |
| R-3 | Syncing a victim, or a D2H during a foreign render, may stall the active model | measure copies under load in Stage 0; if it interferes, defer dirty parks to between passes and prefer clean parks |
| O-1 | Do the demander's own idle KV go before other models' layers? | Literal reading: yes (rung 1b before 3). A one-line change if the user prefers otherwise. |
| O-2 | A pinned RAM copy of parked layers by default? | No: clean decommit, and a copy only when host RAM is plentiful and it is measurably faster |
| O-3 | Disk tier: 8.5 GiB free on root | point `mem-spill-dir` and the LoRA delta cache at a filesystem with 32 GiB or more, or accept logged drops of the oldest conversations (user's decision) |
| O-4 | Is qwen `kv_cond` request-scoped? | verify in Stage 6; treat as dirty until then |
| O-5 | Mid-request yielding | v1 yields only at request boundaries; an optional `mem-yield-quantum-ms` later, off by default |
| O-6 | Router pre-notify | not in v1; the endpoint exists |
| O-7 | Router proxy timeout | at least `mem-claim-timeout + 30 s`, checked in Stage 4 |
| O-8 | Tensor-parallel and `--kv-resident` engines | join the board with `parkable=0`; they are only demanders or exit victims |
| O-9 | KV that survives restarts | done for a clean exit (exit order, SIGTERM): "Implementation notes — saved KV across exit"; a crash still loses it |
| R-4 | KV fragmentation under 12 sequences | accepted until Stage 8's chunk affinity; bring it forward if S1 shows poor partial-park yield |
| R-5 | Board on a 98%-full ZFS volume | put `mem-state-dir` on /dev/shm |
| R-6 | Learned overhead wrong for a new model | seed from Stage 0 item 8; the retry loop and EWMA correct it |
| R-7 | Scope | Stages 0–2 change no behaviour; Stage 3 is confined to one engine; Stage 4 is a single cut-over with all engines restarted together |

**Critical files:**
- `core/mem/gpu_lease.cpp`
- `core/engine.cpp` (`memory_control*` 775-918; ticks 961, 991-993, 1325-1329; `tier_tick` 2054-2133; lease thread 3000-3021)
- `core/mem/kv.cpp` (`grow_for` 880-910, `resize` 1059-1119)
- `core/place/mover.cpp` (static region 115-252) with `core/mem/pools.cpp:206`
- `core/device/device.h` (`VMem` 433-497)

## Verification of the whole effort

Each stage's tests (§12) pass before its commit, and the deploy follows the router-with-watchdog procedure.

The overall result is shown by:
- S1–S10 passing on the live machine;
- `rad_mem_dropped_bytes_total` staying at 0 in normal traffic;
- Swift no longer being restarted when images run (llama-swap's start count over 3 days, compared with today's 81).

## Implementation notes

Decisions taken while building the stages, where this blueprint was wrong, ambiguous or silent.

**Stage 0** (results in [MEMORY_PRESSURE_STAGE0.md](MEMORY_PRESSURE_STAGE0.md))
- **Where calib.json lives.** `mem-state-dir` (`/dev/shm/radiance-mem`) is cleared by a reboot, but calibration must survive one. It is kept at `runtime/mem/calib.json`, next to the raw results in `runtime/mem/stage0/`. `runtime/` is git-ignored, so the Stage 0 report holds every number.
- **§3.1 attribution.** fdinfo's private resident (`drm-resident-vram - drm-shared-vram`, as `GpuLease::resident_bytes` computes it) misses every VMem-backed pool, because amdgpu reports `hsa_amd_vmem` handles as shared. Per-engine attribution must use resident including shared, or the engine's own `rad_dev_vmem_committed()`. `mp::resident_clients` reports both; `resident_bytes` keeps the old meaning so `GpuLease` is unchanged.
- **§7 image sizes.** Image engines today commit an arena sized for `--image-gen-max-pixels` (krea2: 15.04 GiB), not the 1.9-4.2 GiB the table gives. krea2's LoRA delta does not show as a separate 6.5 GiB in its footprint. Stage 6 must re-measure both.
- **Item 9 switch.** `RADIANCE_EXPERIMENT_ELASTIC_WEIGHTS=1`, read only in `core/mem/pools.cpp`, is marked experimental there. Stage 5 removes it.

**Stage 1** (`core/mempress/`, `tests/mempress_policy_test.cpp`, `tests/mempress_probe_test.cpp`)
- **No tunable is hard-coded** (a standing requirement from the user). Every threshold, size, ratio, time and count the manager uses is a `--mem-*` option in `core/config.cpp`: help entry, parser branch, report row, and a `Config` field holding the built-in default. There are 39 of them:
  - the eleven keys of §9.1, plus `--mem-calib` (the calibration path) and `--mem-max-body-kib`;
  - the watermark floor per tier, and the 3% ratio as `--mem-watermark-fraction`;
  - claim slack (`--mem-slack-fraction` 0.5, `--mem-slack-cap-mib` 256), `--mem-slack-idle-ms`;
  - T_hold (`--mem-hold-min-ms` 2000, `--mem-hold-restore-multiple` 4) and the score's 0.05 s (`--mem-score-epsilon-ms`);
  - `--mem-store-idle-ms`, `--mem-host-segment-mib`;
  - board poll and update intervals, report timeout, arbitration rounds, park deadline;
  - the credit-wait multiple and extra;
  - `--mem-kv-commit-ahead-chunks`, `--mem-order-history`.
  - Removed 2026-11-16 (audit B13): `--mem-unpark-quiet-ms`, `--mem-background-share`,
    `--mem-host-copy-ratio`, `--mem-restore-deadline-multiple`, `--mem-restore-deadline-extra-ms`
    and `--mem-min-context-tokens` were parsed and documented and read by nothing; what they named
    (background restore, a background bandwidth share, a host-copy threshold, restore deadlines, an
    admission floor) was never built in the engine, and the first two are the manager's to decide
    (MANAGER.md §14). `tests/config_test.cpp` now fails on any option the engine does not read.

  The pure functions take them as `mp::PolicyParams` (`params.h`, built by `policy_params(const Config&)`), never as globals. `radiance.defaults.conf` lists every engine option with its default; `scripts/gen-defaults-conf.py` writes it and `config_test` fails if it drifts. `radiance.conf` states the `mem-*` values this machine runs. The options are parsed and reported, and nothing reads them before Stage 2. `mem-manager` defaults to `on` as §9.1 says, but it is inert until then.
- **Calibration holds facts only.** The watermark floors and `host_segment_bytes` moved out of `Calib` into options. `mp::defaults()` keeps §8.8's assumed bandwidths and per-source fixed restore costs (2 ms for a file, 10 s for a LoRA rebuild) only as the fallback for a missing or partial `calib.json`. They are estimates of machine facts, not policy choices.
- **`Extent` gained fields §2.1 did not list:**
  - `slack` (which kind of Slack: rung 0b may take only free KV chunks and state slots);
  - `weight` (delta, slots, layer or model group: the order inside rung 3);
  - `depth` (a KV extent's position in its conversation);
  - `unit` (more than 0: may park in part, in multiples of this; a conversation's KV parks only the blocks still needed, as golden plan A requires);
  - `last_restore_ns` (for T_hold).
- **Best-fit tail, generalised.** On the largest-first rungs (0a, 0b, 2), whenever some candidate covers what is still needed, the smallest such candidate is taken and the rung ends. The literal rule ("when the need is smaller than every candidate") is the special case. Without the generalisation, a need of 100 MiB beside candidates of 1000, 150 and 50 MiB would take the 1000. The rule does not apply to the LRU rungs (it would break LRU order) or to the weights rungs (it would break the contiguous tail).
- **Global LRU unit.** A conversation's recency is the latest `last_use_ns` of its extents. Ties go by engine id, then chain root, then depth (deepest first).
- **Rung 3 across victims.** Each victim's own order is fixed: delta, slots, layers deepest first, model group. Victims are interleaved by the score of each one's next extent. Ties go to the older `last_active_ns`, then to the lower id.
- **Rung 4 accounting.** An exit is credited with the engine's `committed` VRAM minus what the plan already takes from it.
- **Pressure with a claim that already fits** is LOW (§3.2 makes NONE require "no claim"). `need = N - H`, with N = 0 when there is no claim, so negative headroom alone is HIGH or CRITICAL.
- **Golden plan A's token count.** 1.49 GiB at 32 KiB a token is about 48.8K tokens, not "about 46K"; the bytes match the blueprint. Golden plan B comes out exactly as written: 23 groups, layers 41-63, 5.64 GiB.
- **Host ladder.** The first spill that does not fit the disk's headroom makes the disk CRITICAL, and no later spill is tried, even a smaller one ("refuse new spills"). An H6 stop is credited with the engine's host bytes minus what the plan already took from it.
- **probe.** `ClientVram` carries `resident` and `shared` beside the private `bytes` (see Stage 0). `resident_bytes` and `process_identity` moved from `GpuLease` unchanged; `GpuLease`'s statics now call them. `parse_memory` also reads meminfo's `kB`. The cgroup walk takes the tightest `memory.max - memory.current` from the process's own level up to the mount's root.

**Stage 2** (`core/mempress/{agent,exec,hostbudget}.*`, `core/engine_mem.cpp`, `tests/mempress_agent_test.cpp`)
- **Shadow mode only.** The agent registers extents, serves `GET /admin/mem`, adds `/metrics` lines and a dashboard meter, and logs plans. Nothing is parked, restored or decommitted. `--mem-manager off` skips the agent (no thread, `/admin/mem` answers 501); the job queue and the host budget run either way.
- **Four more options**, all in `radiance.conf`'s memory block: `--mem-account-ms` (1000: how often the loop refreshes the extent table), `--mem-probe-ms` (1000: how often the agent reads sysfs, fdinfo, meminfo and statvfs), `--mem-job-queue` (64: jobs waiting for the loop), `--mem-report-conversations` (64: conversations `/admin/mem` lists). The fresh accounting `/admin/mem` asks the loop for waits at most `--mem-report-timeout-ms`; a report the loop could not refresh in time says `"stale": true`.
- **The job queue keeps `/admin/memory`'s 409.** `memory_control` now runs through `mem_tick`'s FIFO (`mp::JobQueue`, a job runs only where no pass is issued ahead), but a second call while one is pending is still answered 409, so GpuLease's retry loop sees exactly what it saw before. Stage 4 deletes `memory_control` and the 409 with it. `mem_tick` is called at the three sites of §5.2 (top of the step loop, its idle branch, after each step) and in `gen_loop`'s idle branch; after each generator pass it accounts only (no jobs mid-render).
- **What the extents are.** The engine's VRAM is its allocation ledger (`rad_dev_alloc_totals(RAD_MEM_DEVICE)` plus `rad_dev_vmem_committed()`), and the extents sum to it exactly: the weights pool (one Weights extent until Stage 5's park groups), the activation arena (Slack, pinned while a request runs), the KV pool split into Working (blocks a running sequence holds), KvIdle (blocks only the prefix cache holds), Slack (free chunks and unheld state slots, bounded by what is committed) and blocks lent to the expert slab (Weights), and one Working extent for everything else the ledger holds ("staging and other buffers": step staging, weight tables, LoRA slots). An image engine's KV pool is Cond, and its arena is registered at the size it commits today (the `--image-gen-max-pixels` envelope, Stage 0 §8); Stage 6 changes both. Linear-state snapshots are a host-only KvIdle extent.
- **Conversations are chain segments.** The prefix cache had no notion of a conversation, and "the chain root" of §2.2 would make every conversation behind a shared system prompt one extent. Each cache entry now records its parent, and `PrefixCache::segments()` cuts the cached chains at every branch: a conversation's private tail is one segment, a prefix several share is another. One KvIdle extent per segment, carrying only the bytes nothing but the cache holds (refcount one); the bytes a running sequence also reads stay Working. `owner_sub` is the segment head, `unit` one entry, recency the latest hit in the segment. The walk is O(entries), at most once per `--mem-account-ms`.
- **Attribution counts shared VRAM** (Stage 0's finding). `probe_vram().resident_clients` is now the clients' resident VRAM shared included (`private_clients` keeps the old figure), and the report attributes this process by `drm-resident-vram`. **GpuLease was wrong here and is fixed:** `shared_headroom`, the text engine's extra headroom for image engines already resident, and the image admission's wait for free memory all credited a live engine with its private VRAM only, so qwen-edit's 6 GiB `kv_cond` (VMem, reported as shared) counted as not yet spent: a text engine starting beside it held 6 GiB back for nothing, and an image admission beside it waited for 6 GiB more free memory than it needed (and could time out with "insufficient free memory"). They now use `mp::resident_total_bytes`. `GpuLease::resident_bytes` keeps its private meaning, and no test changed.
- **Unaccounted, and the exit check.** From one engine (there is no board yet) `accounting.unaccounted` = sysfs used − this engine's extents − every other live client's resident VRAM. It splits into this process's driver share (`drm-resident-vram` beyond its own ledger: contexts, code objects, a plugin's own hipMalloc) and `draining` (sysfs used beyond every live client: the driver's own reservations, about 0.17 GiB on the idle R9700 beside Swift, plus VRAM an exited process has not yet given back, which Stage 0 saw last several seconds). Neither is reclaimable, and neither enters a plan; the plans read sysfs free, which already leaves draining memory out. The identity "extents + unaccounted = sysfs used" holds by construction, so the check that means something is the extents against the kernel's own count of the process: `accounting.extents_vs_fdinfo_pct` is (fdinfo resident − extents) as a share of sysfs used, and must stay under 1%.
- **Shadow plans are logged by the engine whose memory GpuLease moves.** An image engine's lease is taken in `main()` before its agent exists, so the text engine logs the plan when the lease's resize reaches `memory_control_now`: demand = the KV cache's committed bytes minus the lease's budget, the other engines from GpuLease's ledger (`GpuLease::ledger()`), each asked for its `/admin/mem` within `--mem-report-timeout-ms` (no answer: planned as active, §5.4). The plan is `plan_vram(need + slack)` with the admitted engine as a demander that holds nothing; the Info line names what GpuLease does instead (the resize, and with `evict_idle` how many cached entries and how much idle KV it drops). A lease that grows the cache logs that the manager would move nothing.
- **`/admin/mem` beyond §10.1:** `shadow`, `kind`, `pid`, `supported`, an `accounting` object, `tiers.host.self.by_tag` (the host budget's rows) and `ledger` (the device layer's own pinned count, so an allocation that bypassed the budget shows as a difference), `jobs`, `last_shadow`, and `extents` (every extent in full, which a peer's plan reads). Error answers use the `{"error":{"message",...}}` envelope.
- **HostBudget is pass-through.** Every pinned and mapped allocation in `core/` goes through `mp::pin` / `mp::unpin` with a tag (`MemAllocator::alloc_tagged` carries the pool's name; `mp::map_file` records a file range pinned in place). Use is Floor except the checkpoint snapshot store (Elastic: HostStore in Stage 3). Its object file names no device call but `rad_dev_alloc` and `rad_dev_free`, so the host-only tests' weak device fakes still win at link time (`tests/sched_fakes.h`).
- **Metrics in shadow mode:** `rad_mem_tier_free_bytes`, `rad_mem_tier_headroom_bytes`, `rad_mem_pressure_level`, `rad_mem_extent_bytes{class,state}`, `rad_mem_model_state`, `rad_mem_unaccounted_vram_bytes`, plus `rad_mem_draining_vram_bytes`, `rad_mem_resident_vram_bytes`, `rad_mem_host_pinned_bytes{use}`, `rad_mem_shadow_plans_total` and `rad_mem_jobs_total{result}`. The transition, move, drop, restore, claim and order series wait for the stages that produce them.

**Stage 3** (`core/mempress/{hoststore,x_kv}.*`, `core/mem/{kv,kvtier,prefix}.*`, `core/runtime/tierexec.cpp`, `core/engine*.cpp`, tests in `tests/mempress_host_test.cpp`, `tests/mem_test.cpp`, `tests/kv_window_test.cpp`)
- **HostStore replaces HostArena** (deleted). Slot classes are `SlotPool`s opened from one process store (`mp::host_store()`); `kv_entry` (IdleTiers) and `snapshot` (the checkpoint store) exist now. A segment holds `max(1, --mem-host-segment-mib / slot)` whole slots, so Swift's 160.88 MiB snapshot gets a segment of its own size. Slot ids are `segment * slots_per_segment + slot`; a freed segment's index is reused. A run never crosses a segment, and `TierExec::copy_runs` now also checks that consecutive ids are adjacent in memory. The cap is a room function, not a number: what the host can still lock with `--mem-host-reserve-mib` free (MemAvailable and every memory cgroup) and the amdgpu pin cap; the answer is kept for `--mem-probe-ms`, less what the process pinned since. A refused pin first unpins every wholly free segment of every class (H1). `IdleTiers::Config::host_cap_bytes` survives only as a private one-segment store (tests).
- **Snapshots on the store.** `--checkpoint-slots` (auto or explicit) is the retention count: `KVManager::set_checkpoint_store(pool, rank_off, retention)`. Memory is pinned per snapshot taken; a snapshot the store cannot pin is refused like one over the count (retention then makes room). A count the host could never hold still stops the start, as before (no up-front pin, but `lockable_room` on the whole count), so the startup refusals and their e2e tests stand.
- **Host ladder until Stage 7** ("a simple LRU spill-or-drop within the store's cap"): no spill. A copy the store cannot place takes room from the least valuable host-only entry worth less than it (older, or as old and deeper: IdleTiers' existing value order), dropped as `x_kv::drop(host_full)`; a copy worth less than everything on the host is not taken, and a park then drops its entry (`host_full`). `IdleTiers::starved()` is no longer answered by a DropHost plan: `XKv::tier_tick` takes the same victims as keys (`IdleTiers::take_room`) and drops them through `x_kv::drop`.
- **Elastic chunks.** Only a FULL, non-streamed, non-zero group of a single-rank text engine with the memory manager on is chunked (`KVManager::set_elastic_chunks`, set by bring-up before `carve`). Generators' pools (qwen `kv_cond`) are left whole until Stage 6, and tensor-parallel engines too, since the block count must match across ranks. Only the aligned case of §3.3 is chunked (`C = lcm(page, granule)/page ≤ 4096`, the base granule-aligned and `n_blocks` rounded down to whole chunks, one chunk more when the alignment would not fit the pool: Swift loses 17 blocks, 272 tokens, of 331024); the `ceil(8G/lbpb)` case stays committed whole. Chunk 0 of each group is committed for the engine's life, so a stale or padded block-table entry naming block 0 always reads backed memory. Commit happens in `grow_for`, the single growth point, before `ensure()`'s infallible second pass: it pops the next takes off the min-heap, commits their chunks, and pushes them back; `--mem-kv-commit-ahead-chunks` free chunks above them are committed too. A take outside `ensure()` (a restore's reservation, `reserve_specific_block`) commits its own chunk. There is no claim on a commit failure before Stage 4: it is `RAD_E_FULL`, as a full pool.
- **Decommit** (`decommit_free_chunks`) never touches a chunk with a held block (the per-chunk count, cross-checked against every refcount in the chunk), a lent chunk (any block at or above the live mark) or chunk 0. It runs only (a) in the legacy `/admin/memory` resize, after the compute stream is synchronised, and (b) in `XKv::slack_tick`, from the step loop's idle branch, after syncing every compute and tier stream, for chunks free for `--mem-slack-idle-ms` while VRAM pressure is LOW or higher. Rung 0b inside `Agent::reclaim_local` is not done: the scheduler's trim and evict need blocks back, which a decommit does not give.
- **`resize()` kept** for the legacy GpuLease path. On a chunked group it commits nothing on the way up (chunks come back as blocks are taken) and decommits whole chunks above the cap; `bytes_for()` is unchanged and still bounds what is committed. A token cap covering the whole carve now resets `runtime_tokens_` to 0 ("no cap"), so the loan may lend again after an image engine leaves.
- **The loan stays a loan** (the in-process low-priority claim of §6.4 is Stage 4 material, where claims exist). What makes it safe beside chunks: `set_loan` commits every chunk it is about to lend before lowering the live mark, decommit never touches a lent chunk, `loan_tick` lends nothing while a resize cap stands, and `memory_control_now` takes the loan back (every rank's slab reclaimed, `set_loan(0)`) before a resize. With that the gate's `!lending_` term is gone, and its `prefix_cache_mib == 0` term too (the host tier is always on; an idle conversation is parked, and in-flight copies are landed first). The gate is now: single rank, elastic KV pool, a FULL group.
- **The /admin/memory shrink parks.** `evict_idle` parks every idle entry to host (`x_kv::park`) instead of `prefix.clear()`. A resize that finds a cached block above the new cap (now common: with lazy commit GpuLease's `evict_idle = target < committed` is often false) parks exactly the entries holding such a block and retries once; before, that was a 409 until GpuLease's deadline. The reply gains `parked_entries`.
- **The five eviction paths** (§6.6): the scheduler's trim and evict go through `PCBinding::park_fn` → `Agent::reclaim_local(bytes)` → `x_kv::park` (directly when `--mem-manager off`); a restore's room goes through `park_spare_fn` (parks other conversations, sparing the chain and every held chain) instead of `trim_for` + `flush_copies`; `expire_tick` drops through `x_kv::drop(ttl)`; the loan's `drop_clean` is a copy-less park; host-full drops are `x_kv::drop(host_full)`. A failed restore that had started is counted as `restore_failed` through the tiers' drop sink. `PrefixCache` gained `park_candidates`, `park_entry`, `drop`, `expired_keys`/`expire_snapshots` (`expire()` is now built from them), `entry_blocks`, `restore_spare`.
- **Copy on idle** runs ahead only with `--mem-kv-shadow always` or at VRAM pressure LOW or higher (the agent's level, one atomic load); with `--mem-manager off` there is no level and copies run ahead as before. Otherwise a park copies what it takes synchronously (targeted write-back, `IdleTiers::plan_writeback_for`), under the caller's lock. The copy queue, which then only grows, is compacted once it is twice the records.
- **A park has a deadline.** Pinning a host-store segment is the cost of a first park on this host: in the engine, 64 MiB segments took 0.1-0.4 s each (about 2.5 s/GiB, against 0.1 s/GiB for `hsa_amd_memory_lock` in a fresh process; a 6 GiB lock in a fresh process took 6.4 s while the host was short of free memory, so it is the host reclaiming pages to lock, not the store). The copy itself ran at 20-27 GiB/s. A park therefore works in slices of one copy pass (slots, copy, release) and stops at `--mem-park-deadline-ms` (4000), leaving the rest resident (`deferred`); the `/admin/memory` reply says `deferred_entries`, and when the resize still needs those blocks it is a 409 that GpuLease retries (its HTTP read timeout is 30 s, so an unbounded park of 10 GiB could have failed an image admission). A later park of the same entries is free (the host copy is kept on restore: 10010 entries in 3 ms).
- **Ticks.** `tier_tick`, `expire_tick`, `loan_tick` and `flush_copies` are `XKv`'s (the engine's are one-line forwards); `TierPump` moved into `x_kv.h`. The host store's idle-segment tick runs from `mem_tick` at most once per `--mem-account-ms`.
- **`--prefix-cache-mib`** is parsed with a deprecation warning and sizes nothing (help text and `--print-config` say so); the host-memory sums that counted it at bring-up no longer do. The tier staging VRAM is now always budgeted when the prefix cache is on. No new option was needed: the store's memo reuses `--mem-probe-ms`, the slack check `--mem-slack-idle-ms`.
- **Report.** `/admin/mem` `counters` carry parks, restores, drops and their bytes, plus `reclaims_local`; `kv_exec` has the executor's detail (drops by reason, last park and drop line, the store's pins, unpins, refusals); `tiers.host.self.store` reports `kv`, `snapshot` and `pinned` from the store; `kv.chunks` counts real chunks (Swift: 32 MiB each) for a chunked engine; `executors: ["kv"]`. Plans across engines are still shadow (`shadow: true`).
- **Context.** Swift's `kv_attn` went from 20689 to 20544 blocks (331024 to 328704 tokens): 17 to whole chunks, the rest because the tier staging (TierExec) is now always in the VRAM budget.
- **The compute stream is read when used.** `XKv::Rank::compute` is a function: the executor is built in `configure_kv`, before `Ctx::init` creates the stream (the first live park failed "ordering the copy after the step" with a null stream, safely: nothing parked, nothing lost).
- **Live, on Swift** (2026-11-15, build `db68edd1` plus the fixes in the next commit):
  - **S2, single engine** (`scripts/mem-s2-single.py --convs 3 --tokens 30000`): three conversations of about 53.3K tokens. Park of every idle conversation: 10013 entries, 4.89 GiB, three `/admin/memory` calls (two stopped at the 4 s deadline), 10.7 s, all on pinning; `/admin/mem` showed 160208 tokens `parked_host`, 0 resident. Each conversation's next turn: a prefix hit of 51200 tokens served from host (the same as the control turn from VRAM), 1.63 GiB restored, the turn 1.158 / 1.067 / 1.115 s against 1.005 / 1.016 / 1.057 s from VRAM (restore cost 0.05-0.15 s, under §12.5's 1.5 x bytes/bw + 0.3 s = 0.36 s), output byte-identical 3/3, the conversation `resident` again after. A third turn after another park prefilled 2127 of 53327 tokens. No drops.
  - **Recall** (`scripts/kv-multiturn-recall.py --live 18510`): 20 turns to 49461 tokens, every turn parked to host first (279-3116 entries a turn); parked and warm passes agree byte for byte 20/20 at the same hit depths, the planted code and name are recalled, 32013 entries restored, 50.5 s against 49.8 s from VRAM. An earlier version compared against the cold first pass and agreed 4/20: there the hit depths differed (the cold pass's turn 2 hit 0 tokens, having no snapshot), and Swift's output differs with the hit depth under its lossy fp8 prefill whether or not anything was parked. Not a Stage 3 matter; noted.
  - **Throughput** (1024-token greedy decode, same prompt, n=8 each, sd 0.1-0.25): before 101.26 and 100.98 tok/s; Stage 3 fresh 101.28; after the park/restore runs above (the tier stream and staging built) 100.52 (-0.5%).
  - **engine_e2e_test**: everything passes but `preemption_by_recompute_continues_each_stream_exactly`, whose streams match but which saw no preemption (flagged beforehand as possibly failing on its own).

**Stage 4** (`core/mempress/{board,agent_board}.*`, `core/mempress/agent.*`, `core/engine_mem.cpp`, `core/engine_bringup.cpp` (the startup claim), `core/server/{server,admin,http}.*` (admission, orders), `scripts/{radiance_profiles,inference-mode}.py`, `deploy/llama-swap/config.yaml`; tests in `tests/mempress_board_test.cpp`, `tests/server_test.cpp`, `tests/config_test.cpp`, `tests/inference/`)
- **Rollback kept (decided by the main session, against §13's "Removes").** The GpuLease path stays compiled and selectable: with `mem-manager = off` the engine takes `--gpu-policy`, `--gpu-peak-mib`, `--image-first-virtual-kv`, `--shared-gpu-device` and `--shared-gpu-min-headroom-mib` as before, and `scripts/inference-mode.py shared --mem-manager off` renders the old router configuration (exclusive matrix, lease flags, concurrencyLimit 12 for the text models; byte-identical to the pre-Stage-4 `active.yaml` but for the added `^/admin/mem` ignore path). With `mem-manager = on` those flags are accepted with one warning and cleared at parse time, so `main()` takes no lease and `serve()` starts no reconcile thread: none of the legacy lease machinery runs. **Removed in Stage 4b, after the new path has run cleanly:** `core/mem/gpu_lease.*` (with `tests/gpu_lease_test.cpp` ported where it still applies), `deploy/llama-swap/gpu-policy.json`, `Engine::memory_control*` and `/admin/memory` (after the `/capacity` aggregator moves to `/admin/mem`), the lease reconcile thread in `serve()`, `--gpu-policy`, `--gpu-peak-mib`, `--image-first-virtual-kv`, `--shared-gpu-*`, `peak_vram_mib` and `dynamic_gpu_policy`/`shared_gpu_memory` in the profiles, the `mem-manager = off` branch of `inference-mode.py` and `radiance_profiles.py`, and the exclusive matrix.
- **What stays as it was.** `--gpu-headroom-mib`, `--gpu-memory-mib`, `--vram-weights-mib` and `--vram-kv-mib` keep their meaning (§9.2 deprecates them): they only size this engine's pools, dozens of scripts and tests pass them, and their replacement (`vram_budget` reduced to `startup_demand()`) is Stage 5's. `/admin/memory` keeps answering (read and resize) because the patched `/capacity` aggregator reads it.
- **The board** (`board.h`). As §5.3, with these details: a claim records its owner's pid and start time as well as its token, so a demander that died is pruned even before its engine record was written, and a claim whose engine left the board is pruned too; `blocked_on` names of engines that left are dropped. A `committing` claim is out of the queue (the next claim may arbitrate) and its bytes are `Q_t` for everyone else until its owner removes it (a startup claim stays committing from the grant until `serve()`, when the pools are allocated; a runtime claim is removed right after its grant, since the loop commits on its next step). The epoch is read without the lock (`peek_epoch`) for cheap polling; the agent polls every `--mem-board-poll-ms` rather than using inotify (a 250 ms poll of a 2 KiB tmpfs file is cheap, and inotify adds a failure mode for nothing a claim needs). Orphaned spill files are not pruned: there are none before Stage 7.
- **Who joins.** An engine joins the board only when it runs on a card the manager measures: single rank, a PCI address, and `--mem-device` empty or naming that card. A host backend (the e2e tests read `radiance.conf` and its `mem-device`) and a tensor-parallel engine stay standalone: every claim is granted at once and nothing orders them. O-8 (TP engines as demanders and exit victims) is not done.
- **The startup claim (M8)** runs in `Engine::plan()`, after `vram_budget_resolve` and before any pool is allocated: demand = the weights pool + arena + staging + queues + prefetch + driver drift, plus the overhead learned on the board (`observed[model]`, an EWMA of committed-after-start minus demand, weight `--mem-overhead-weight`, recorded when `serve()` starts). **The KV cache is claimed separately, when it is carved:** `KVManager::carve` calls a hook with the bytes it is about to back (a chunked text engine: its fixed state and chunk 0 of each group, Swift 3.86 GiB; a generator: its carve) and the engine claims exactly that. A first version estimated the cache in `plan()` and asked 17 GiB for kroma, whose pool beyond its carve is address space only. Both claims stay committing until `serve()`. The agent is therefore opened in `plan()` (it was opened in `serve()`); a refused claim stops the start with the shortfall named. **An engine's own committing claims are not `Q_t` for its next claim** (they are memory it is already allocating); counting them made Swift's carve claim wait on its own startup claim. **Sizing beside other engines:** an engine on the board adds the resident VRAM of every other DRM client on its card to the free figure the budget reads, so it sizes itself as if the card held only it (a chunked text engine reserves address space for its whole cache and commits as it grows; a generator's pool beyond its carve is address space only). Without this, Swift restarted beside krea2 would size its cache to the 9 GiB krea2 leaves and keep that size after krea2 went (the "Swift cannot cold-start beside an image engine" failure is the same arithmetic). VRAM still draining from an exited process is not credited (it shows as no client's).
- **Unheld state slots are rung 0a/0b Slack** (§2.2 lists them; Stage 3 had no executor for them). Swift idles at 20.48 GiB: weights 15.70, arena 0.80, staging 0.08, and 3.57 GiB of linear state for 12 sequences no request holds; with KV-only reclaim nothing fits beside it. A `state_slots` park item lowers the victim's sequence limit (`KVManager::resize` through `memory_control_now`, which also tells the scheduler), keeping one sequence (the floor is reported as Working, `kv/state_floor`); the scheduler then runs that many sequences and the rest wait. The limit comes back when requests wait for a sequence (`mem_regrow_states`, at most once a second from `mem_tick`), and a recommit the card refuses becomes a claim for the slots. Swift's own claims may take its own slots too (rung 0b).
- **The claim slack never forces a stop** (deviation from §8.4's "claims ask for need + slack"): when the plan for need + slack needs rung 4 and the plan for the need alone does not, the need alone is planned. The slack is hysteresis; stopping a process for it is out of proportion (kroma beside Swift was short only by the 0.25 GiB slack).
- **Arbitration (§5.4)** is `Agent::claim_sync` on the caller's thread (the startup claim on the main thread; a KV chunk the card refused on the agent's claim thread, `claim_async`, so the loop never waits on another process). Steps as specified, with: peers' extents enter a plan only when one of the peer's executors can move them (`"executors"` in its report: Stage 4 has `kv`, which takes KvIdle and the Slack of free KV chunks; arenas, weights and `kv_cond` are left out until Stages 5 and 6); a loading or exiting peer, or one that does not answer, is active; an exit is credited with the larger of the peer's extents and its fdinfo resident VRAM; park items of an engine that the same plan stops are not sent. When a plan is short, the claim's `blocked_on` lists the active engines a plan over idle engines would need (that plan is computed with every peer's `in_flight` set to 0). Past `--mem-arbitration-rounds` rounds that end short of the measured free memory, the claim keeps queueing at the poll interval until `--mem-claim-timeout`. More than the whole card less the reserve is refused at once (§3.5 step 4's 507 is a refusal with the reason; the HTTP status is the caller's). The §5.3 bypass for claims the demander's own memory covers is the demander's own rungs inside the same arbitration (0b, 1b run as a loop job), not a separate path: the scheduler already parks its own idle KV (`reclaim_local`) before a chunk commit fails.
- **Orders.** `POST /admin/mem/{park,activate,exit,evict}` are loopback-only (403 otherwise) and answered by `Agent::order`. Park items: `slack` (free chunks; no `bytes` means all) and `kv_idle` (`older_than_ns`, mp time, converted to the victim's monotonic clock, and `bytes`); the victim parks idle KV through `x_kv::park` on its loop thread, syncs every compute stream and quiesces the tier stream (I6), then decommits free chunks up to what was asked, and replies with the committed VRAM it gave back. `extent` and `weights_tail` items are refused `unsupported`. `engine_epoch` increments on every park order; an order planned over another epoch is `409 stale_epoch`; an exiting engine answers `410`. The last `--mem-order-history` replies of park and exit orders are kept by `order_id`. `evict` takes `{"all": true}` or `{"idle_s": N}` (drops through `x_kv::drop(admin)`); named conversations wait for Stage 7, when conversations have stable ids across segments.
- **Exit (M7).** Accepted only when nothing is admitted, waiting, or arrived within `--mem-activate-hold-ms`, checked atomically with the server's admission (`Server::try_exit`, which from then on answers every request 503 with Retry-After). The engine leaves the board, replies, and 100 ms later takes its SIGTERM path (`Engine::request_stop`): the server stops, `main()` returns 0, and llama-swap treats it as a process that stopped on its own and starts it again on its next request. The arbiter waits up to `--mem-exit-wait-ms` for the process to be gone (pid and start time), then for the measured free memory.
- **Model states.** `loading` (joined, not serving), `warm`, `active` (admitted or waiting requests, the engine's own queue in the last second's accounting, or a request line parsed within `--mem-activate-hold-ms`), `yielding`, `exiting`. `Agent::activate()` fires from the HTTP transport's pre-routing hook (request line and headers read, key checked, body not yet read) for every POST outside `/admin/`. Parking and restoring touch idle KV only and are not model states. `/admin/mem` reports `in_flight` as admitted plus waiting (at least 1 while active), plus `admission`, `board`, `port`, `claims` (the board's queue with `blocked_on` as model names), `last_claim`, and claim, order, exit and yield counters; `shadow` is false on the board.
- **Yielding with KV-only reclaim** (M6). An engine named in a foreign claim's `blocked_on` for `--mem-yield-after-ms` holds its admission: new requests wait in arrival order while the running ones finish; with nothing admitted or waiting it is warm and the claim's next round stops it. **Deviation:** if the running requests finish while requests are waiting, the yield ends (they are served) and the engine does not yield to that claim again, which then waits for its timeout. §4.2's M6 would park the yielding engine with its requests queued, which needs Stage 5's weight parking; an exit then would lose the waiting requests, and an exit order is refused while anything waits (M7).
- **Admission** (`Server::admit`). The polling CAS loop (50 ms sleeps, unordered, one HTTP worker per waiter) is a FIFO of tickets per lane: a request is admitted at once only when no one waits ahead of it, otherwise it takes a ticket and is admitted only at the head, woken by a release, a cancellation, the end of a hold or shutdown through a condition variable (a waiter still looks at its socket every 100 ms, since a closed peer wakes nothing). New option `--max-waiting-requests` (default 32, at most 48 of the HTTP pool's 64 spare workers): past it, 429 with Retry-After. An image engine (`--max-num-seqs 1`) therefore serves strictly in arrival order; Swift admits 24 (12 running, 12 queued in its scheduler) and lets 32 more wait. Retry-After now also goes on 503s.
- **Router.** `deploy/llama-swap/config.yaml` and `scripts/inference-mode.py` render one matrix set with every model AND-joined (`co-resident`); `scripts/radiance_profiles.py` emits no lease flag and sets each model's `concurrencyLimit` to the engine's `--max-queued-requests` (default 8 x `--max-num-seqs`) plus `--max-waiting-requests` (radiance.conf), so the router never queues ahead of the engine: Swift 56, krea2/kroma 36, qwen and kroma-031 64, glimmer 37. Upstream `ignorePaths` gains `^/admin/mem`; `^/admin/memory$` stays. The `/capacity` aggregator in the frozen patch still reads `/admin/memory`: moving it to `/admin/mem` is a code change to the patch, not configuration, so it waits for the return to upstream llama-swap. (Done 2026-11-15: the router is upstream llama-swap v273 and has no `/capacity`; `scripts/radiance-capacity.py` reads `/capacity` and `/admin/mem` from the engines. `/admin/memory` is still read by some test scripts under `scripts/`.) The router's response-header timeout for the models is llama-swap's default 0 (none), which satisfies §5.5 item 4 and O-7. §5.5 item 3 (`/health` 200 while parked) has nothing to do before Stage 5: an engine is never parked as a whole.
- **Partial parks before a stop** are not undone: a round whose parks came out short (fragmented chunks, R-4; state granules) can end in a second round that stops the same engine, and its parked conversations go with it. Seen once live (below). A plan could hold back parks when it is within a margin of needing rung 4; not done.
- **Five more options**, in `radiance.conf` with comments and in `radiance.defaults.conf`: `--mem-exit-wait-ms` (30000), `--mem-activate-hold-ms` (2000), `--mem-free-poll-ms` (50: §5.4 step 7's poll), `--mem-overhead-weight` (0.5), `--max-waiting-requests` (32).
- **Tests.** `mempress_board_test` (20 cases): join, prune and queue order; a reused pid; a claim whose engine left; a torn temp file; a corrupt board; a board of another schema (the agent refuses to join); concurrent read-modify-write from 6 threads and 3 forked processes (valid JSON, monotonic epoch, no lost update); and arbitration between agents over fake transports: a claim the headroom covers, slack then idle KV in ladder order, rung 4 choosing the least recently used idle engine, an active victim that yields and then stops, a yield that would lose waiting requests, state slots as their own order item, the slack never forcing a stop, an engine's own committing claim, a victim that died, a demander that died, idempotent and stale orders, the learned overhead, the report. `server_test` gains strict arrival order, a cancelled waiter, the waiting bound, hold and exit, and shutdown waking waiters. `config_test` covers the GpuLease flags with the manager on and off, and the new options. The Python router tests cover both renderings; two of them failed before Stage 4 and still do (`test_invalid_profiles_fail_at_generation`: radiance.conf's `max-n = 1` makes the case valid; `test_shared_launches_radiance_directly_and_preserves_routing`: the fixed-sampling IDs keep `filters`).
- **Live** (2026-11-15, builds `f35d3090` to `8e4e4a26`). Cut-over at 12:26 UTC: Swift was already down (the kernel OOM killer took it at 12:09 while `engine_e2e_test` ran engines on the host backend; the host has 62 GiB and full swap), so no request was cut. `runtime/llama-swap/active.yaml` rendered by `inference-mode.py shared`, validated (11 models), the old file kept as `active.pre-mem-stage4-20261115T122605Z.yaml` and the `mem-manager = off` rendering as `rollback/active.mem-manager-off.yaml` (validated); installed by rename, `systemctl restart llama-swap`; the first request through the router took 9.4 s (router start, Swift load 7 s, the startup claim 21 ms on an empty card). The engines' output is in `journalctl -u llama-swap`. No router 429; no GPU fault in the engines' output (the kernel log is not readable from this container). The 500s in the log are three starts refused by bugs fixed during the session (kroma's guessed cache, Swift's own claim as Q).
  - **S1, kroma beside Swift** with three idle conversations of about 33.4K tokens (3.07 GiB idle KV; Swift 23.54 GiB, card free 7.94): kroma's claim 14.15 GiB, need 6.62 + 0.25 GiB slack; plan rung 0a Swift slack 3.70 GiB (state slots and free chunks), rung 1a idle KV 2.92 GiB. The park returned 4.55 GiB (3072 entries, 1.50 GiB, to host in 4.26 s, 4.14 s of it pinning store segments, stopped at the 4 s deadline; 1.47 GiB of chunks; state slots 3.09 GiB, sequence limit 12 -> 1), card free 12.29, short 2.10; round 2 stopped Swift (rung 4, 452 ms). Granted in 7.1 s; the render in 14.0 s. Arithmetic: Swift's floor with KV-only reclaim is 17.2 GiB (weights, arena, one state slot, staging), and 17.2 + 14.15 + reserve leaves no room for fragmentation. Without conversations, the first run (before the slack rule) planned rung 4 at once (granted in 753 ms, Swift gone in 401 ms). Swift came back on its next request in 10.4 s: its startup claim fitted beside kroma, its carve claim (3.86 GiB) stopped kroma (301 ms).
  - **Co-residency, kroma-enhance beside Swift** (the 2.36 MP enhancer, 10.72 GiB): granted in 2.44 s with no stop: Swift's state slots 3.09 GiB (limit 12 -> 1) and free chunks, then 0.33 GiB of idle KV parked to host in 53 ms; both resident, card free 0.44 GiB.
  - **S2:** a turn on each of the three conversations: prefix hits of 30720 tokens each (about 33.5K-token prompts), 1.07-1.19 s, the parked tail restored from host.
  - **S4, a Swift request during a kroma render** (Swift stopped, kroma resident): 2048x2048 render 56.80 s against 56.73 s solo (+0.1%). Swift's startup claim (16.75 GiB) fitted at once and loaded during the render; its carve claim was blocked on kroma, kroma yielded at its request boundary, stopped 301 ms after the render, and Swift answered 57.97 s after the render began (1.17 s after it ended). At 1024x1024 (9.67 s) the render ended before Swift needed the room.
  - **S5 short:** ten alternations of Swift and kroma-enhance (co-resident): no restart (same pids), no claim needed, Swift 0.08-0.12 s, edits 2.88-3.01 s.
  - **Ordering:** six kroma-enhance edits 0.25 s apart finished in arrival order 0..5 (3.1 to 13.2 s); six concurrent Swift requests at sequence limit 1 were all served, and the limit regrew to 2 when one waited.
  - **krea2 beside Swift** (Swift 19.75 GiB, card free 11.85): krea2's claim 22.18 GiB, need 10.75 GiB; plan rung 4 exit of Swift (no parks sent to an engine the plan stops); Swift gone in 502 ms, granted in 798 ms, the request 28.4 s (load, LoRA delta, render). Swift's next request: its startup claim stopped krea2 (552 ms) and it answered in 5.4 s.

**Stage 5** (`core/mempress/x_weights.*`, `core/place/{planner,mover}.*` (`place::static_layout`, park groups), `core/mem/pools.*`, `core/engine_{bringup,mem}.cpp`, `core/sched/scheduler.*` (`runnable_`), `core/runtime/ctx.*` (step guard), `core/device/{device.h,dispatch.cpp,aql.cpp,aql_blit.hip,host.cpp}` (commit settle, decommit switch, `rad_dev_sum_ranges_async`); tests in `tests/mempress_weights_test.cpp` (unit and `_card`), `tests/config_test.cpp`; repro `tools/vmem_alias_repro.cpp`)
- **Blocked by a driver defect. Weights parking is built, tested and off, and VRAM decommit is off in production.** On this machine (R9700, ROCm core 10.0, kernel 7.0.14-15-pve) a VMem range that has been unmapped and released (`hsa_amd_vmem_unmap` + `hsa_amd_vmem_handle_release`, one mapping per 2 MiB granule) still reaches its old physical pages. The driver counts those pages as free and hands them out again. In the card test `diag_a_decommitted_range_still_reaches_its_old_pages` (run with `XW_TLB=<granules>`; shader blits through our AQL backend): range A is committed and written, then decommitted; B is committed and receives A's old pages. A, though unmapped, then reads B's data (64/64 granules). A, committed again and written, writes into B (512/512 granules). This holds after a 2 s gap and with access revoked (`set_access NONE`) before the unmap. The standalone `tools/vmem_alias_repro.cpp` (plain HSA, ROCr async copies) shows the second half: A, remapped with a new handle, writes into B (16/16 granules, one mapping per granule or one for the whole range, with or without `HSA_DISABLE_FRAGMENT_ALLOCATOR`). Under ROCr's copy engine an unmapped A faults ("page not present"), but under shader kernels it reads B. Exactly what the kernel does wrong is not settled: it looks like a missing or ineffective TLB flush on unmap for this GPU (upstream KFD gates the post-unmap heavyweight flush per GC version: [move flushing TLBs from map to unmap](https://lore.kernel.org/all/80a52ee7-0a94-0861-128e-ab23d209987e@amd.com/T/), [Move dma unmapping after TLB flush](https://lists.freedesktop.org/archives/amd-gfx/2023-September/098506.html), [restore the flush on gfx9.4.2](https://lab.nexedi.cn/kirr/linux/-/commit/1210e2f1033dc56b666c9f6dfb761a2d3f9f5d6c)). No user-space workaround was found, so this needs a kernel or ROCr fix.
- **What it broke.** Every symptom seen while building this stage was this defect: whole groups lost after a full park/restore of Swift (garbled output), the "wiped after a commit" zeros, restore-check rounds that repair one group and break another, and flaky card tests. **It also exposes Stage 3/4** (free KV chunks, state slots, `slack_tick`) and the older elastic-KV resize behind GpuLease (`KVManager::resize` decommitting above a cap, from before this work). A decommitted chunk's pages can go to another engine while the decommitting engine can still reach them.
- **Production mitigation: `--mem-vram-decommit off`** (radiance.conf; the built-in default stays `on`). `VMem::decommit` unbacks nothing and reports nothing freed: free KV chunks, state slots, `slack_tick`, the legacy `/admin/memory` resize and layers alike. The engine advertises no executor, so a foreign claim plans rung 4 at once. An exit is freed correctly by the driver. Elastic weights need decommits and are not built while it is off. `--mem-weights-park` now defaults to `off`. Live: kroma's claim beside Swift planned rung 4 for Swift right away (granted in 1.25 s, request 7.3 s). Swift's next request stopped kroma (486 ms) and answered with the same greedy output as before. A side effect: idle KV still parks to host for blocks, but it frees no VRAM.
- **What Stage 5 built** (ready for a fixed driver):
  - `place::static_layout(units, granule)` lays out park groups: one group a layer plus a model group, ascending, each 2 MiB-aligned and padded. It is shared by `Mover::init` (offsets) and `weight_footprint` (the budget's `statics_grouped`, plus one granule). Swift has 97 groups and 96 MiB of padding, and the padding costs address space only.
  - An elastic weights pool (`Pools::configure(elastic_weights)`; `RADIANCE_EXPERIMENT_ELASTIC_WEIGHTS` is removed). Everything the mover reserves is committed after `Mover::init` (deviation: not group by group just before the sweep).
  - Restore sources recorded at load: the layout cache entry (the engine keeps a reader open, so an evicted file stays readable) or a container plane. A coverage check requires every weight the mover placed in a group to have a source; Swift has 97/97 parkable, 14.43 GiB from the `.rlc` and 1.27 GiB from the container.
  - `mp::XWeights`: `park` takes a contiguous tail of named groups, deepest first, after the engine paused the scheduler atomically with submissions (`Scheduler::pause_if_idle`), refusing `activated` when a request is admitted, waiting or just arrived, and after every stream drained. `restore` commits in ascending order and reads through pinned windows (2 per reader thread, pinned at the first park and kept), O_DIRECT where possible. A single thread makes every device call; readers only fill windows.
  - The restore check: a position-mixed 64-bit sum of every 1 MiB of the groups' runs, computed on the card (`rad_dev_sum_ranges_async`, a new device op: AQL kernel `aql_sum_ranges`, CPU on the host backend) at park and after the restore. A group that differs is read again, up to `--mem-weights-check-rounds`, else the restore fails and the layers stay parked; three failures stop the engine.
  - The `runnable_` gate in `Scheduler::step()` (encodes are gated too). The engine restores when a request waits or a request line arrives, through a claim the agent arbitrates on its own thread (`Agent::claim_restore`).
  - Model states `parking`, `parked_partial` and `restoring`; `runnable` false on the board while parked.
  - The agent advertises a `weights` executor and orders rung 3a items as `weights_tail` (layers, bytes; debug fields `verify` and `probe_ms`).
  - Per-group extents (Layer or ModelGroup, `owner_sub` = layer, `last_restore_ns` for T_hold, `SpilledDisk` when parked); `/admin/mem` reports `weights` from the executor.
  - `RADIANCE_DEBUG_MEM_VERIFY=1`: FNV per run across park/restore, naming the weights that differ, and an `is_committed` check of every resident group at the top of `Ctx::run_step`.
- **Measured before the defect was understood** (Swift, live, through the router): a 5.12 GiB tail (50 groups) parked in 27 ms and restored in 876 ms (5.8 GiB/s, output identical). Layers 0..154 (13.87 GiB) parked and restored with output identical. A full park (15.80 GiB, 212 ms) restored in 2.6 s at 6.0 GiB/s; repairing 33 groups took 4.1 s in all. The repair gave identical output for 6 cycles, but the defect makes any such result luck. Decode with VMem-backed weights and no park: 107.87 tok/s against 108.54 with a plain pool (-0.62%, n=5 each, 1024-token greedy).
- **Unblocked by the flush and live** (commits 32b3f567 onward). The AQL decommit now only unmaps and keeps the handle. `VMem::decommit` ends each batch with `DeviceBackend::vmem_flush`: an ordinary 2 MiB allocation mapped and freed on each card, then the kept handles are released. The same applies to a pool's release and to undoing a failed commit. Options: `--mem-vram-flush` (on; off only to reproduce the bug) and `--mem-vram-decommit` back on. The card test `a_decommitted_range_never_reaches_pages_given_to_another` is now pass/fail (64/64 clean). `mempress_weights_test` ran 5/5 clean on the card beside Swift decoding, with no restore-check reread outside the test that corrupts on purpose. A draft upstream report is in `docs/upstream-vmem-unmap-tlb.md`.
- **Live results with the flush** (2026-11-15, through the router):
  - **kroma-enhance beside Swift:** state slots 3.09 GiB plus free chunks, granted in 101 ms, no stop. Swift kept its pid and its greedy output hash.
  - **100 live identity cycles** (random tails of 0.5 to 15 GiB, every fifth one a full park of 15.80 GiB): 100/100 identical, 0 restore-check rereads. Full restores 2.71-3.70 s including the 100 ms check; partial restores at a median of 5.0 GiB/s.
  - **S3:** three conversations of 53.3K tokens, then kroma at 1024². kroma's claim took 3 rounds and 6.2 s: Swift's state slots and free chunks, 4.1 GiB of idle KV to host (the 4 s park deadline spent on pinning), then layers 68..154 (0.97 GiB, contiguous). It gave back 8.97 GiB with 0 exits, and the render answered in 22.9 s including kroma's load. Swift stayed up (same pid) in `parked_partial`, its conversations `parked_host`. Each conversation's next turn was a prefix hit of 53248 tokens (1.31 / 1.90 / 1.77 s). The first restored the tail: 0.97 GiB in 328 ms against an estimate of 0.25 s (0.95 GiB at 6.7 GiB/s plus the 100 ms check), with the check clean. Swift's KV then needed room, and kroma, whose arena does not park before Stage 6, was stopped (rung 4, 448 ms).
  - **S5:** ten alternations of Swift and kroma at 512². Swift kept one pid throughout, output was identical 10/10, and each switch parked 0.97 GiB with a 0.32-0.42 s restore. kroma restarted on every switch (rung 4 for Swift's restore claim; Stage 6). No OOM, no drops.
  - **Decode after a full park and restore:** 107.6 tok/s (n=6) against 108.54 with a plain pool (-0.9%) and 107.87 elastic and never parked.
  - `mem-weights-park = on` in radiance.conf.
- **A Stage 4 loop found by S3 and fixed:** a peer that reported free-chunk slack it could not decommit (chunks holding a block) was asked for it every round, freed nothing, and the claim timed out (kroma got a 500). Now a park order that gives back under an eighth of what was planned takes that peer's Slack out of the rest of the claim, and its idle KV as well the second time; the plan then moves to layers and then to rung 4. A board test covers it.
- **Also done:** board tests for the weights executor; `startup_demand()`. §9.2 on board engines: `--gpu-headroom-mib` is ignored with a warning and the floor becomes `--mem-vram-reserve-mib`; `--gpu-memory-mib` is refused. Both are unchanged with the manager off.
- **Not done:** the Stage 4 carry-overs: undoing parks before rung 4, and a host-store pin prewarm (pinning is still about 2 s/GiB on a first park, which is why S3 needed 3 rounds). The prewarm touches hoststore, which another agent is changing. The O-2 host copy (host RAM is tight).

- **Options added:** `--mem-weights-park` (off), `--mem-weights-restore-threads` (4), `--mem-weights-window-mib` (16), `--mem-weights-check-ms` (100), `--mem-weights-check-rounds` (3), `--mem-commit-settle-ms` (20: a commit waits this long after the process's last release, and a grant after parks waits as long), `--mem-vram-decommit` (on; radiance.conf off).
- **Which ways of giving VRAM back are safe** (`tools/vram_release_probe.hip`, HIP kernels plus HSA calls; 2 MiB blocks; 100 rounds each where a count is given, the "under load" runs beside Swift decoding 1024-token requests at 106.5-108.4 tok/s, unaffected):
  - `hsa_amd_memory_pool_free` and `hipFree`: safe. A kernel writing through a stale pointer faults ("page not present"). The test holds A's addresses (63/64) so B gets new ones.
  - `hsa_amd_vmem_unmap` + `handle_release` with no flush: aliases, but not every time. Releasing each handle right after its unmap aliased in every round (299/1600 blocks with 16 blocks, 21/3200 under load). Unmapping everything first came out clean as a whole range and aliasing as half of one, and the reverse for interleaved release. The order is therefore not a fix.
  - The VA released as well (`hsa_amd_vmem_address_free`, reserved again at the same address, which it got): still aliases (16/64). This is not a fix either.
  - A flush that works: after the unmaps, allocate, map (`hsa_amd_agents_allow_access`) and free a fresh 2 MiB ordinary buffer. Results: 0 aliased blocks in every configuration (whole range, upper half, every other block, release before or after the flush), including under load (0/3200 and 0/1600), and 0 of 100 rounds through our AQL backend (`diag_a_decommitted_range_still_reaches_its_old_pages` with `XW_TLB_FLUSH=1`, where `rad_dev_alloc` + memset + `rad_dev_free` act as the flush). With the flush, reading the unmapped range faults, as it should. It costs 0.056 ms. Things that also cleared the aliasing in 3 rounds: recreating the stream (a new hardware queue) and a `hipMalloc`/`hipMemset`/`hipFree`. Things that did not: `hipDeviceSynchronize`, and granting access again to a kept buffer (11/64). The free of an ordinary buffer seems to bring a TLB flush that the vmem unmap lacks. This is an empirical workaround, not an explanation.

**Implementation notes — saved KV across exit** (O-9; `core/mempress/{kvsave.*,x_kvsave.cpp}`, `core/mem/{prefix,kvtier}.*`, `core/engine{,_mem}.cpp`, `core/server/{sink.h,server.cpp}`; tests in `tests/mem_test.cpp` (`a_saved_conversation_*`, `a_save_*`, `a_corrupt_saved_entry_*`, `when_room_runs_out_*`, `saved_entries_expire_*`) and `tests/mempress_host_test.cpp` (`kv_save_*`); `scripts/kv-multiturn-recall.py --saved`)
- **Why.** An engine stopped by rung 4 (with `mem-vram-decommit = off` the only way it gives VRAM back) or by a router restart lost every cached conversation, and their next turns re-prefilled 30K-130K tokens. Copying VRAM to host before the exit is a plain read, and restoring into a new process's freshly committed pool is not touched by the decommit defect either.
- **When.** At the end of `serve()`, after the step loop and rank threads have joined, when the stop was asked for (an exit order or SIGTERM/SIGINT) and the loop is healthy, so nothing is in flight. It runs before `mem_close` and before the pools are freed. An exit order's process is gone only after the save, and the arbiter waits `mem-exit-wait-ms` (30 s) for it; `mem-kv-save-budget-ms` (8 s) keeps the save well inside that and inside llama-swap's `unloadTimeout` (30 s) for SIGTERM. Not saved: an engine without host tiers (a host-backend engine has no device gather/scatter, so the tiers are off), image and other generator engines (no prefix cache), or a process that loaded a LoRA adapter (cache keys carry the per-process adapter uid).
- **What and in which order.** Every prefix-cache entry and every valid snapshot. Entries are sorted by recency, newest first, where a prefix counts as recent as anything it leads to (a restore stamps a chain's entries one by one, so a raw sort could put a child before its parent), and parents always precede children. An entry whose parent was not written is skipped (no lookup reaches it). Each snapshot follows the entry it is keyed on. The work goes a slice (one copy pass) at a time: a targeted write-back of resident entries without a host copy, then each entry's host slot (and snapshot slot) into the file, then the slice is dropped from the cache so its host-store slots and segments serve the next slice; the process is exiting. When the budget or the room runs out, what is left is the least recently used.
- **Where.** `mem-kv-save-dir` (tmpfs) when the estimate fits in MemAvailable less `mem-host-reserve-mib` and in `mem-kv-save-shm-cap-mib` less what every model's saves there already take; else `<mem-spill-dir>/kv` (O_DIRECT, within free space less `mem-disk-reserve-gib`); else as much as tmpfs takes. Writes go through an 8 MiB aligned buffer. **Deviation:** no D2H straight into an mmapped tmpfs file. The copy lands in pinned host-store slots (the existing TierExec path) and is then written. Pinning the file's pages would cost the same pin time and needed a second transfer path.
- **Format.** A 4096-byte header (magic `RADKVSAV`, version 1, served name, weights lineage, a hash and a 3.3 KB description of the layout, entry/block/snapshot sizes, counts, the index's offset and checksum, 256 bytes reserved for Stage 7's spill fields, the header's own checksum), then the records, each 4096-aligned, then the index. An entry record carries the chain hash, its parent link, depth, age, offset, length, checksum and token ids; a snapshot record carries the key, position and age. The checksum is FNV-1a 64 over 64-bit words in four lanes plus a final mix, and any changed word is detected. The file is written as `<served>.<pid>.<unix-ns>.rkv.tmp` and renamed.
  - **Lineage:** the container's realpath, size and mtime, `--model-meta`, and tp. **Deviation:** not `layout_cache_lineage`, which needs the load's entry list and exists only on a layout-cache miss.
  - **Layout:** the arch plugin, `kv-cache-dtype`, tp, block size, entry groups, the control-vector salt, and every rank's KV plans (kind, layers, block size, bytes per block and per state, conv slots, window, flags) and checkpoint bytes. Not the build id: a rebuild that keeps the layout keeps the saves. No tokenizer hash: the tokenizer is in the container, so the lineage covers it.
- **Adoption.** In `serve()` after `mem_open`, before the step loop and the server, under the scheduler's lock.
  - Both directories are pruned first: temporary files whose writer is gone (or more than an hour old), and saves older than `mem-kv-save-max-age-s`.
  - Every save of this served name is opened, newest first. A header, lineage, layout or index mismatch deletes the file with a warning.
  - Entries enter the prefix cache off the device, in file order (parents first), as "saved" host records in IdleTiers. Such a record has no slot: it is on the host list for TTL expiry, is never a victim of a capacity drop (it frees nothing), and is never promoted until loaded. Each entry's recency is its saved age plus the downtime. With `prefix-cache-ttl` set, what would expire at once is skipped. Snapshots are indexed in `SavedKv` (outside the cache's checkpoint index, whose walks assume a slot).
  - The file is then unlinked and kept open: its pages live until the process ends, however it ends, and a crash cannot leave tmpfs pages behind. One line is logged: conversations, entries, tokens, snapshots, bytes, source, age and time.
  - **Deviation, chosen as the simpler safe option:** nothing is copied at start. Pinning several GiB at start would add seconds to every restart and double host RAM while the copy ran. The data stays in the open file and is read on demand.
- **Restore.** In the engine's `restore_fn`, before the plan, the deepest saved snapshot on the prompt's reachable chain that is deeper than any in the store is loaded through `reserve_checkpoint` → read → `commit_checkpoint` under a synthetic session (the admission's lookup takes it over), so a chain cut for room is cut at it. After the plan, the chain's saved entries are read into newly allocated host-store slots (O_DIRECT through an aligned bounce buffer on disk, pread on tmpfs), checksum verified, and become ordinary host records. A loaded tmpfs record's pages are punched out of the file at once. The existing ToDevice path then restores them. A checksum mismatch drops that entry (`reason=corrupt`, logged, counted) and the chain ends there, so the request prefills from it; a snapshot that fails is discarded and the hit resumes lower. An entry dropped without being loaded (TTL, admin, release) gives its pages back through a sink in `IdleTiers::forget`. Saved snapshots expire with the TTL.
- **Observability.** `/admin/mem` `kv_exec.saved`: adopted (conversations, entries, snapshots, bytes, file, tier, age, ms), held, restored (requests, entries, bytes, snapshots, ms), corrupt, refusals, files rejected and pruned, and the last error. The request log's closing line gains `restored from save` (`... (cache 30720; matched 32064, snapshot below it, restored from save) ...`). The save logs one line at exit, including what the budget or the room left out.
- **Stale files.** Pruned at any engine's start (age, dead writers), and a mismatching save of the starting model is deleted. **Deviation:** not in the board prune. The board does not know other models' lineage, and only the model itself can judge its own saves.
- **Options** (`core/config.cpp`, `radiance.defaults.conf`, `radiance.conf`): `--mem-kv-save` (`off` built in; `on` = only engines on the memory board, so host-backend test engines never write into `/dev/shm`; `always`), `--mem-kv-save-budget-ms` (8000), `--mem-kv-save-dir` (`/dev/shm/radiance-mem/kv`), `--mem-kv-save-shm-cap-mib` (8192; radiance.conf 12288), `--mem-kv-save-max-age-s` (86400). The disk side reuses `mem-spill-dir`, `mem-disk-reserve-gib` and `mem-host-reserve-mib`. Rollback: `mem-kv-save = off` (nothing is saved, and existing saves are ignored until they age out).
- **Tests.**
  - `mempress_host_test` (pure): records round-trip with tokens, links and checksums; tmpfs hole punching; mismatched served name, lineage, layout and sizes; damaged header, record and torn index; listing and pruning; the checksum seeing single bit flips.
  - `mem_test` on the host backend with the real TierExec: three conversations (one already parked) are saved, a new instance adopts them, and each comes back byte-identical in new blocks with its snapshot. Also covered: another lineage or layout (deleted, not adopted); a corrupt entry (dropped at restore, the five before it restored); room for 1.5 conversations (the most recently used one saved whole); the tmpfs cap and a host reserve sending the save to disk and back; saved entries expiring and never being a capacity victim.
  - **No engine-level e2e test:** the host-backend engine has no device gather/scatter, so its tiers are off (an attempt was written and dropped). Token-exact continuation is checked live.
- **Live** (2026-11-15, Swift, through the router; meanwhile Stage 5 had turned `mem-vram-decommit` and `mem-weights-park` on, so a kroma claim parked Swift's KV and layers instead of stopping it, and the exits below are exit orders sent to Swift's port, the same path as rung 4):
  - **First exit** (a Swift that held the Stage 5 agent's test conversations): 9 conversations, 10367 entries (166K tokens), 20 snapshots, 8.21 GiB to tmpfs in 3.86 s, exit order to process gone 4.96 s. The next start adopted them in 10.3 ms.
  - **Three new ~32K-token conversations** (cold turn 1: TTFT 10.7 / 13.8 / 11.7 s). The control turn 2, on the never-exited engine and sent twice, was identical both times: hit 28672 tokens, TTFT 1.24 s.
  - **kroma** (1024², 33.9 s) parked 3.0 GiB of Swift's idle KV to host and some layers; Swift stayed up, so an exit order followed. **Save:** 10 conversations, 11008 entries, 31 snapshots, 10.25 GiB. It went to disk (`runtime/mem-spill/kv`, O_DIRECT): tmpfs room was short with the previous adopted file and the parked KV both in RAM. It took 8.04 s and stopped at the 8 s budget, the oldest entries not saved; exit order to process gone 9.1 s; nothing needed copying from VRAM (the park had already done it).
  - **Restart:** the next request started Swift (its claim stopped kroma, 201 ms), which adopted the save in 11.1 ms and answered a warm request 6.4 s after it was sent.
  - **Each conversation's turn 2:** a hit of 30720 tokens restored from the save (snapshot 0.16 GiB loaded in 92-107 ms, 0.98 GiB of entries read and verified in 0.71 / 0.71 / 1.94 s), TTFT 1.52 / 1.48 / 2.73 s, against 1.24 s from VRAM and 10.7-13.8 s for the cold prefill. The reply was byte-identical to the never-exited control 3/3. The hit was deeper than the control's (30720 against 28672): the control's own prefill had left a snapshot at its tail, which was saved.
  - **Recall across forced exits** (`scripts/kv-multiturn-recall.py --saved --exit-turns 2,8,14,20`, through the router): cold, then warm, then a "saved" pass with an exit order before turns 2, 8, 14 and 20. Every post-exit turn was a hit restored from the save, and the planted code and name were recalled after the last exit. Saved and warm agree byte for byte on 19/20 turns. **The script reports FAIL:** turn 20 differs, at a different hit depth (saved resumed at 49152, warm at 45056; turn 14 also resumed deeper, 32768 against 30720, and agreed). The save holds every snapshot the process had at its exit, here one the warm pass's own turn-20 prefill had left, so the new process resumes deeper than the warm pass could. Swift's fp8 prefill makes the output depend on the hit depth (Stage 3 notes), so this is a change of depth, not of bytes. Post-exit turns took 7.5 / 8.2 / 11.8 / 13.7 s end to end (the restart included), against 2-4 s from VRAM. Exit order to process gone: 7.7-10.2 s, most of it the save.
  - **Save speed is the limit.** The saves of 8-11 conversations (10.3-11.6 GiB, most of it accumulated by the tests) took 6.2-8.3 s, and four of the six stopped at the 8 s budget, leaving the oldest entries out. Measured: ~1.3 GiB/s to disk (O_DIRECT) and 1.9 GiB/s to tmpfs, against ~20 GiB/s for the copy out of VRAM. The time goes to the host-side copy and the checksum per 0.5 MiB entry, and to 160 MiB snapshots. Follow-ups: a larger write batch, a checksum overlapped with the write, or writing several slices from a second thread.


> **2026-11-18:** delta weights are gone (`--lora-delta`, `--mem-lora-park`, the `lora` executor and
> the `lora_delta` park item). A generator's LoRA slots are small resident arena buffers kept with
> its adapters; LoKr runs through `krea2_lokr_mx` (core/lora/lokr.cpp). The delta notes below are
> history.

**Implementation notes — Stage 6** (image engines as victims; `core/runtime/arena.*`, `core/runtime/ctx.h`, `core/engine_mem.cpp`, `core/engine_gen.cpp`, `core/engine_lora.cpp`, `core/engine_bringup.cpp`, `core/mempress/{agent.h,agent.cpp,agent_board.cpp}`; tests in `tests/mempress_board_test.cpp` and `tests/engine_e2e_test.cpp`)
- **No new `x_arena.cpp` / `x_lora.cpp` / `x_cond.cpp`.** The three executors need the engine's ranks, scheduler, LoRA table and locks, so they are `Engine::mem_park_regions` / `mem_restore_regions` / `mem_park_delta_locked` / `mem_ensure_delta_locked` in `engine_mem.cpp`, beside Stage 5's weights park. The agent side (executors `arena`, `cond`, `lora`; park items `arena`, `cond`, `lora_delta`) is in `agent_board.cpp` and is what the board tests drive.
- **Arena (rung 0a).** `Arena::set_elastic` puts the device arena in a VMem range committed whole at start. Only the region above `Program::arena_fixed_bytes` (every transient buffer and the scratch regions) is ever decommitted: the buffer plan's liveness guarantees a transient is written before it is read inside a step, so no step can see what the pages held; the fixed region (PERSIST, DERIVED, a generator's LoRA slots and delta planes) is left alone. Restore is a commit with no copy (6.84 GiB for kroma in 78-86 ms; Swift's 0.73 GiB in a few ms). Refused while the mover lends the arena to the expert slab or a prefill stager is active (neither on any production model). Text engines park their idle arena too (Swift, 0.73 GiB).
- **Deviation: the arena is not sized per request.** §6.7 asks for a commit sized for the admitted request's pixel count. The image plugins (krea2, flux3, qwenimage21) do not declare at a smaller size (`RadArchProbe::shape_probe_ok` is 0), and the buffer plan places every transient at an offset computed for `--image-gen-max-pixels`, with kernels resolving strides against the full declaration. Committing only part of that range would need a per-request plan (`plan_level` over a sizing declare at the request's pixels) that these plugins cannot give today; guessing the touched range risks a GPU page fault in production. So an active image engine commits its whole transient region, and an idle one gives all of it back. Follow-up: `shape_probe_ok` in the image plugins (declare at a given `gen_max_pixels`, rows-only changes), then arena levels by pixel bucket, as text engines already have by token count.
- **kv_cond is request-scoped (rung 2).** Checked in `core/gen/driver.cpp`: each request adds a KV sequence for its conditioning (`add_sequence` + `ensure`) and frees it at release (`release_kv_locked`); generators have no prefix cache. Nothing is reused across requests, so the pool is decommitted whole while idle (never copied) and committed again (`[0, Pool::used())`, then `VMem::settle`) before the next request. qwen: 6.00 GiB dropped per switch, restored with the arena in 135 ms (10.91 GiB).
- **LoRA delta (rung 3a/3b).** The delta planes are PERSIST buffers in the arena's fixed region, which is why krea2's arena held them (Stage 0's "the delta does not show separately"). At load, `mem_find_delta_runs` finds runs of consecutive delta planes among the fixed region's buffers, so a decommit (rounded inward) touches no other buffer. A park unpublishes the stack in the LoRA slot table (refused if a request holds it; if a request takes a hold in the race window the slot drains and nothing is decommitted), sets every pool's `delta_slot` to -1, and decommits the runs. With `--lora-delta cache` (clean, 3a) the stack stays published and is marked parked, under the same lock as the no-holds check and the acquire fast path; the next request naming it re-reads only the planes from the cache (`lora_delta_load(..., cache_only)`, falling back to recomposing). Without a cache (dirty, 3b) the stack is unpublished and the next request composes and rebuilds it. **Deviation:** no D2H copy into the host store for a dirty delta (host RAM is the scarcer tier on this machine); the profiles now use `--lora-delta cache` (O-3), so the dirty case should not arise. Recommitting the planes and the build's GPU scratch are taken by claim (`claim_sync` on the HTTP thread, which is allowed: the loop thread is never blocked). The uploads already ran on a stream of their own, not the compute stream; there is no separate "park stream" object. Delta planes holding no stack are reported as arena Slack and park with the arena.
- **Image weights (rung 3a)** park through the Stage 5 executor unchanged (`--mem-gen-weights-park`): an image generator's LoRA slots and delta planes are arena buffers, so its weights pool holds only base weights with load-time sources. kroma: 34 groups, 7.08 GiB, all parkable; restored at 5.4 GiB/s with the card-side check clean.
- **Restore and gating.** `mem_weights_tick` claims parked layers + arena + pool in one claim when a request waits; the arena and pool are committed first, then layers read back. The text scheduler's `runnable_` gate and a new gate at the top of `gen_loop` (nothing is passed to `gen_->next` while anything is parked) keep every kernel off parked memory. Park needs the engine idle (`mem_quiesce_for_park`: no request admitted, waiting or just arrived, the scheduler paused, every stream drained).
- **No mid-render pause:** a park order against a busy generator is answered `409 active` whole. `gen_loop` already called `mem_tick` (accounting only) between passes.
- **Fixed while measuring:** (1) the arena executor was decided after the agent opened in `plan()`; (2) Swift at sequence limit 1 reported free chunks as state slots, which a `state_slots` order cannot release, so claims spent rounds on them; (3) a round with no exit waited the whole credit time (~2 s) for memory no victim reported freeing (Swift<->kroma switch 9.0 s -> 4.4 s); (4) a `std::string` temporary passed to `%s` in the park-order log.
- **Options** (`core/config.cpp`, `radiance.defaults.conf`, on in `radiance.conf`): `--mem-arena-park`, `--mem-cond-park`, `--mem-lora-park`, `--mem-gen-weights-park` (all `off` built in). Rollback: set them `off` in radiance.conf; engines pick it up at their next start.
- **Tests.** Board: an idle image engine gives arena (0a), then cond (2), then a clean delta (3a) before any layer; the arena alone for a small need and a dirty delta after every clean layer (3b); 409 for a busy generator and `unsupported` for an engine without the executors. e2e (host backend): the tiny Qwen-Image engine parks arena + cond three times and the fixed-seed PNG is byte-identical; a text engine parks its idle arena twice and the greedy reply and probabilities are unchanged. The host backend has no elastic weights, so image layer parking is checked live (below). `config_test`'s remaining 3 failures at the time were the manager agent's `--mem-kv-save-fd*` options.
- **Live** (2026-11-15, through the router, llama-swap):
  - **Swift <-> kroma x10 (512²):** no restart of either (same pids), Swift's greedy hash and kroma's image hash identical every round. Each Swift claim takes kroma's idle arena (6.84 GiB, rung 0a) in 110-300 ms; each kroma restore claim parks ~0.73-1 GiB of Swift's deepest layers. Switch end to end 4.4 s for kroma (was a process restart every switch in Stage 5's S5) and 0.67 s for Swift.
  - **kroma image identity:** 1024², seed 7: never parked `1602b9f990` twice; after five full parks (arena 6.84 GiB + 34 layer groups 7.08 GiB = 13.92 GiB each) `1602b9f990` five times; a full restore adds ~1.4 s (11.1 s against 9.8 s).
  - **S6 without krea2 (Swift, qwen-edit, kroma, 768², 4 rounds):** all three resident throughout, no restart, every hash stable, qwen's kv_cond dropped (6.00 GiB) and the arenas parked on each switch, never copied; qwen's restore claim 0.8 s, kroma's 0.65 s.
  - **krea2** (after host RAM was freed; through radiance-manager, which became the live router during this stage; `lora-delta = cache` in radiance.conf): krea2 co-resides with Swift, no restart of either. Swift x krea2 768² x3: Swift answers 2.6-3.3 s after a krea2 render (its claim takes krea2's arena 6.84 GiB and its clean delta 6.09 GiB, 0.4-0.5 s; its layers come back at 5.4 GiB/s), krea2 answers in 10.5 s (claims 0.3-3.1 s, arena commit 80 ms, delta from the cache 3.4-4.1 s, render 6.5 s). Hashes stable (`cba39054d5`, never parked on the first render). Before the clean-delta fast path the krea2 switch was 16 s, recomposing the stack every time (9.4 s, much of it on the host); twice the kernel OOM killer took krea2 in that step while host RAM was short.
  - **Concurrent Swift + krea2 requests** (both parked) x3: no loop and no timeout; worst case Swift 9.5 s, waiting out krea2's in-progress render.
  - **Stack switches in one krea2 process (krea2 <-> krea2-skye, a parameter preset):** the first skye request built its delta (11.4 s build, 13.5 s for the stack), later switches 5.3-8.6 s with the delta from the cache; hashes stable (`cba39054d5`, `5c8a13db19`).
  - **krea2-edit** (still its own process): identity edits of a krea2 picture, hash stable, 32.7 s warm. Its startup claim (22.48 GiB) was granted in 2.9 s with 0 exits: krea2's arena and delta parked and Swift parked down to 1.66 GiB; Swift then came back from that in 3.9 s. Host RAM available fell to ~18 GiB with both krea2 processes up, the host-side case for merging them.
  - **krea2 beside Swift, per-request arena:** krea2's arena is 15.04 GiB (8.20 GiB fixed, of which the delta is 6.09 GiB, plus 6.84 GiB transient); with the whole transient region committed while active, krea2 active needs ~22.2 GiB, so Swift (20-24 GiB resident) parks most of its layers while krea2 renders and restores them (~1.7 s) afterwards. A 768² request would need about 1.9 GiB of transient arena by §7's table, so per-request sizing would leave roughly 5 GiB more of Swift resident; that is the shortfall of the deviation above.
- **Production incident and fixes (17:08-17:44 UTC).** With Stage 6 live under radiance-manager, Swift (all layers parked) looped its restore claim on its own undecommittable free chunks (rung 0b) for 228+ rounds, never asking the idle krea2 or qwen-image, and a user chat waited 448 s; the coordinator unblocked it by stopping krea2. Then krea2's claim looped on Swift giving 0.00 GiB. Fixed and deployed: the demander's own slack is dropped after a round that frees nothing, like a peer's (ad3626e4); a peer that frees ~0 three times has everything it reports dropped, so the plan takes another engine or rung 4 (50ef5c2c); a claim short only because of active engines that each wait on their own queued claim steps to the back of the queue (50ef5c2c); and the KV carve claim includes the startup claim's uncommitted part, which had let qwen-image's carve take its arena's room ("arena commit out of memory", bdcf6696). Board tests cover each; the step-aside test fails without the change.
- **Not done:**
  - **Merging processes that share weights** (kroma + kroma-enhance, krea2 + krea2-edit). The mode is a declare-time property of the krea2 plugin, not a parameter: it changes the cond rows and the buffers sized from them, which Euler op is declared (`flow_euler`, `flow_euler_patch`, circular or not), whether the decoder is declared, the noise op, the attention operands, the generator declaration (name, defaults, schedule, CFG, refs) and the probe's row count; the driver holds exactly one of three pipelines, and `images.cpp` branches on the served name. Merging needs a superset declare with the mode per pass, per-mode generator parameters in the core, and all three pipelines in one driver, with output identity re-proved for each mode: more than this stage could do safely. krea2-skye and qwen-edit are already one process each (router-side parameters and aliases). Stage 6 lowers what a second process costs while idle: a parked kroma-enhance or krea2-edit keeps only its fixed arena buffers and staging (under 0.5 GiB).
  - Carry-overs: the host-store pin prewarm (it touches hoststore, which the manager agent is changing) and holding back parks in a round that then needs rung 4.
  - **Follow-up (from the coordinator):** adopted KV saves held in /dev/shm (11.5 GiB here) must count against the host budget and give way under host pressure (spill to disk or drop the oldest, logged) instead of staying until their TTL. Not done here: it touches kvsave, which the manager agent may move.


**Implementation notes — Stage 6b** (the arena sized per request; one process for the pipelines that share weights; `core/engine_gen_arena.cpp`, `core/engine_mem.cpp`, `core/engine_gen.cpp`, `core/engine_bringup.cpp`, `core/gen/{driver,pass,gen}.h/.cpp`, `core/build/rad_builder.cpp`, `core/server/{images.cpp,iface.h}`, `core/engine.cpp`, `arch/krea2/krea2.cpp`, `abi/{rad_builder,rad_runtime,rad_abi}.h`; tests in `tests/arch_test.cpp`, `tests/gen_test.cpp`, `tests/images_test.cpp`, `tests/config_test.cpp`, `tests/abi_layout_test.cpp`)
- **Arena levels by pixel bucket (`--mem-arena-gen-levels`, `--mem-arena-gen-buckets`).** krea2 now declares at fewer rows (`RadArchProbe::shape_probe_ok`): a sizing declare builds into a model of its own, so the step function's state is never touched, and it names the generator too (the core's LoRA declare reads the builder's record; without it every sizing declare of a LoRA-serving krea2 was refused). Every buffer the declare sizes from the step is sized by its rows alone, so `plan_level` packs the same buffers, with the fixed region where it was, for each bucket. The buckets (default 512², 768², 1024², ~1254², 1536²) become rows per mode: one image's latent tokens plus the mode's conditioning bound (plus one picture at the target's grid for a mode that takes pictures), both branches when guidance is on by default; levels within 3% of a larger one and any at the full step are dropped. krea2 (merged): 1536 .. 19968 rows, transients 0.55 .. ~3.6 GiB against 6.34 GiB for the full plan (fixed region 8.20 GiB, scratch 0.5 GiB).
- **Per request, never past what is committed.** `Driver::rows_needed()` is the largest pass a live request needs: one denoising step of one image, every branch, exact once its conditioning is laid out, else bounded by the mode's cond_rows and (an identity edit) its pictures at the target's grid. `gen_level_tick` runs at the top of every round of `gen_loop`, with nothing in flight: a smaller level, or one whose pages are already backed, is switched to at once (`Ctx::set_level`) and what lies between its end (plus a 1 MiB guard) and the scratch tail is decommitted; a larger one sets `mem_arena_short_`, which `mem_any_parked()` treats like a parked region, so nothing runs until `mem_weights_tick` has claimed and committed the difference. `Driver::set_rows_cap` makes `next()` build no pass larger than the active level (the request waits, then runs unchanged), and Ctx's operand guard still refuses one that is anyway: no kernel can reach an uncommitted page. A parked arena restores at the level of the queued request; with none queued yet (a request line was parsed) it stays parked until the request is submitted. Text engines and generators without the option are unchanged.
- **Merged pipelines (generator modes, ABI 38).** A program may call `rad_declare_generator` once a mode (`RadGeneratorDecl::mode_name`); the first is the default, and every declaration must share the layout, latent and pixel geometry, max_tokens, max_lanes and image_out. Every pass carries its mode (`RadGenBatch::mode`), a denoising pass holds one mode, and a JOINT_STEP store is laid out at the largest mode's cond_rows. krea2's `pipeline.modes` (generate, identity_edit, enhance) declares the union of the modes' ops: both timestep roundings, `attn_dense` and `attn_dense_ref_bias`, `flow_euler`, `flow_euler_patch` and its circular form, the external decoder; a pass picks its ops by mode. `pipeline.mode.NAME.KEY` sets one mode's defaults and `pipeline.KEY` is the first mode's; without `pipeline.modes` a container declares exactly what it did. The driver keeps a declaration, schedule, conditioning bound and external pipeline per mode (`Driver::Mode`), and the staging is sized for the largest. The engine builds one `ImageGenInfo` a mode (`IImageGen::modes()`), and `images.cpp` takes every mode decision (identity edit, enhancement, sizes and multiples, defaults, LoRAs) from the request's mode instead of the served name. A request names its mode with `mode`; without it an edit takes the first mode that reads pictures and a generation the first.
- **Configuration.** radiance.conf: `[model:krea2]` serves `generate,identity_edit` (the edit's aux config, which adds the identity LoRA to krea2's endpoints and profiles; 4194304 pixels, the larger of the two; the edit's 1536² bound is still enforced per request) and `[model:kroma]` `generate,enhance` (4194304 pixels; image-gen-max-refs 1; max-queued-requests 32, the larger of 4 and 32). deploy/manager/presets.json: `krea2-edit` = krea2 with `mode: identity_edit`, `kroma-enhance` = kroma with `mode: enhance`; the separate `[model:krea2-edit]`, `[model:kroma-enhance]` and their `[manager:]` sections are gone. `[image]` has `mem-arena-gen-levels = on`.
- **Rollback.** Per-request levels: `mem-arena-gen-levels = off` in `[image]`. The merge: restore the sections below, remove the two presets, and set `[model:krea2]` back to `model-meta = pipeline.identity_edit=0`, `image-aux-config = deploy/macpro/krea2-native-adapters.json`, `capabilities-in = text`, and `[model:kroma]` to `model-meta = pipeline.kroma_enhance=0`, `max-queued-requests = 4`, no `image-gen-max-refs`, `capabilities-in = text` (the binary serves both forms):
  ```
  [model:krea2-edit]
  use = image
  model = models/krea2/krea2-edit.rad
  model-meta = pipeline.default_steps=12
  image-aux-config = deploy/macpro/krea2-edit-native-adapters.json
  image-gen-max-pixels = 2359296
  max-queued-requests = 4
  gpu-headroom-mib = 256
  placement = all_vram
  lora-dir = models/loras
  max-loras = 1
  max-lora-rank = 320
  lora-delta = cache

  [manager:krea2-edit]
  capabilities-in = text,image
  capabilities-out = image

  [model:kroma-enhance]
  use = image
  model = models/kroma/kroma-enhance.rad
  image-aux-config = deploy/macpro/kroma-031-native-adapters.json
  max-num-batched-tokens = 16384
  image-gen-max-pixels = 2359296
  image-gen-max-refs = 1
  max-queued-requests = 32

  [manager:kroma-enhance]
  capabilities-in = text,image
  capabilities-out = image
  ```
- **Tests.** arch_test: krea2's sizing declare changes rows only and keeps the model (each mode); krea2 `generate,identity_edit` and kroma `generate,enhance` declare one generator each with their own keys, and a pass issues its mode's ops (and fails for an undeclared mode); the probe's rows are the largest mode's. gen_test: the driver's rows and cap; a request runs its mode's declaration, a pass holds one mode, the store stride is the largest cond_rows. images_test: `mode` picks the pipeline, an edit defaults to one with pictures, unknown modes are refused by field. config_test (two options, defaults file regenerated), abi_layout_test (table at ABI 38). Not run: engine_e2e_test (host backend; host RAM available was 13-20 GiB throughout, under the ~20 GiB rule).
- **Live** (2026-11-15, through :8000, Swift warmed before each render, its 97 weight groups monitored on /admin/mem):
  - **Baselines first**, the separate processes and the whole-arena build, fixed seed 7: krea2 768² `37c28c66b8`, 1024² `65c1e8fb90`, skye 768² `8d7668f862`; krea2-edit of the krea2 768² picture at 840x1256 `7675a3b19b`, at 768² `02a591b175`; kroma 768² `139c1c5de9`, 1024² `9397f497ee`; kroma-enhance of those `12dc224540`, `8ebfd6c942` (each repeated, stable).
  - **Arena per request, krea2 alone (before the merge):** active krea2 22.15 GiB -> 16.37 GiB at 768² and 16.70 GiB at 1024²; Swift kept 57 and 55 of 97 groups resident (was 12), parking at most 3.23 / 3.61 GiB (was 11.77); renders 10.8-11.4 s (was 16.8-18.9) and 16.4-16.8 s (was 20.4). 2048² takes level 0 (22.15 GiB, Swift down to 27 groups), 1536² 17.69 GiB.
  - **Identity per bucket:** levels on equals the whole arena at 768², 1024², 512² (`c90c3653bb`), 768x1344 (`1e0778ba5b`) and skye; 1536² (`af171b144a`, the same with levels in both builds) has no whole-arena reference: that render was OOM-killed by the kernel (host RAM: /dev/shm and the manager's hot-cache memfds held 16-20 GiB at the time), not a level fault; 2048² is the full plan by construction.
  - **Merged krea2** (generate + identity edit, one process): every hash above equal, including the edit through the `krea2-edit` preset and through the edits endpoint with no mode; edit -> generate in the same process 6.9 s, the stack shared (the default profile already holds the identity LoRA). Active at 768² 17.63 GiB (the edit's 1536-row store, taps and reference rows sit in the fixed region: about 9.5 GiB instead of 8.2; 10.5 GiB committed at 768² against 9.3), Swift 50 of 97 groups resident at 768² and 1024². Levels 1536 .. 19968 rows.
  - **Merged kroma** (generate + enhance): every hash equal (the enhancement now at 32768 batched tokens instead of 16384, with arena levels); enhance -> generate 5.5 s.
  - **Host RAM:** one krea2 process instead of two. The separate krea2-edit, idle, held ~3 GiB (available rose 16 -> 19 GiB when it stopped); merged krea2 RSS 11.8 GiB after text-to-image, skye and two edits, against 20.5 GiB for the text-to-image process alone before (that one had recomposed more stacks). Absolute `available` is not comparable with Stage 6's ~18 GiB: shared memory grew by 12-16 GiB during this stage (the manager's hot-cache pool).
- **Deviations and not done:**
  - Levels only for krea2 (and kroma, the same plugin); qwenimage21 and flux3 still declare at the full size only (`shape_probe_ok` 0), so qwen-image commits its whole arena while active. *(Done in Stage 6c below.)*
  - The startup claim and Arena::init still commit the whole arena; the first request shrinks it to its level. *(Done in Stage 6c below.)*
  - Host-store pin prewarm: not done. The manager agent is building a manager-owned pre-faulted RAM pool that phase 3 extends to HostStore, and HostStore is in its paths: it collides.
  - kroma's queue limit is now 32 for both modes (was 4 for generation).
  - **Incident:** the ABI bump (37 -> 38) reached build/ in two steps: the engine binary, then a full build that stopped at another agent's failing test before the plugins. A manager restart in that window started Swift against the 37 plugins: refused, Swift down ~3 min (18:49-18:52) until a full build and a restart. Rule kept since: build the whole tree, never a half-done ABI change.

**Implementation notes — Stage 6c** (image engines fitted to parking rather than exiting, with radiance manager deciding claims; `core/runtime/arena.*`, `core/runtime/ctx.h`, `core/engine{.h,_gen_arena.cpp,_bringup.cpp,_mem.cpp,_lora.cpp}`, `core/gen/driver.cpp`, `core/mempress/hostbudget.*`, `arch/qwenimage21/qwenimage21.cpp`, `arch/flux3/flux3.cpp`, `radiance.conf` [image]; docs/MANAGER.md §12 for the manager's side)

- **The start at the smallest level.** An elastic arena takes a hole at init (`Arena::set_initial_hole_from`): [the smallest level's end + its guard, the scratch tail) is left uncommitted, and `gen_levels_bind` switches to that level at once; a request commits its own level as before. The startup claim drops by a lower bound of the hole (`gen_start_hole_estimate`, the plan's end floored to the granule less the hole's start rounded up), so the start never commits more than it claimed. krea2 22.48 -> 17.70 GiB, kroma 8.40 GiB with 5.81 GiB uncommitted, qwen-image about 9.3 -> 4.91 GiB. If the levels do not bind, the hole is committed whole.
- **Levels for JOINT_GRID generators (qwen-image).** A bucket's rows are the larger of its image tokens (every branch) and the conditioning bound, since the conditioning is its own pass (one branch at a time, references inside it); a job's rows (`Driver::job_rows_locked`) are the larger of its denoising step and its largest conditioning pass. The qwenimage21 plugin declares at smaller step sizes: a sizing declare uses its own model and its own declaration strings (the real declaration points at static strings a sizing declare must not reassign), declares the generator (else the core takes it for a text model and appends samplers), and `attn_prefix_self`'s `q_len` is ranged like every other step op (fixed, it failed the sizing check). Levels 1024..9216 rows. flux3 and flux3distilled declare at smaller sizes the same way; no FLUX.3 model is on this machine, so their levels are not exercised on a card (the real declare is unchanged).
- **The parked state (`--mem-gen-park-state`, on in [image]).** Parked whole, an image engine still held its arena's fixed region: krea2 2.39 GiB, qwen-image 0.54, kroma 0.2. With no request in flight, an arena park now decommits that region too, keeping the granules of every buffer an adapter owns (the delta planes, the runtime LoRA factors and scales, the LoKr operands: parking krea2's LoKr operands changed its next image); the restore commits it before the next pass, under the same restore claim. Freed: krea2 2.03 GiB, qwen-image 516 MiB, kroma 174 MiB. What stays parked whole is the engine's working set and the driver's share: kroma 0.39 GiB resident, qwen-image 0.71, krea2 about 0.6.
- **Layer copies in RAM** (`mem-weights-ram on` in [image], docs/MANAGER.md §7.2): krea2's 7.08 GiB restore from RAM in 213 ms against about 1 s from the file.
- **The LoRA delta build's host memory.** A build that fell back to the host (no card scratch: after a failed plane commit) ran 12 workers with a dense float delta each (about 5.2 N K bytes) and the kernel OOM-killed krea2. The build now asks the manager for its working set (`HostBudget::claim_room`, a host claim of any size) and runs only as many workers as MemAvailable less `--mem-host-reserve-mib` holds.
- **Identity**, fixed seeds, after a full park (layers to RAM, arena, state, LoRA delta) and against each option off or the previous build: krea2 768x768 seed 42 `347578ee24223d08` (4/4), krea2-skye `538c289a88d6ab17`, krea2 identity edit `00a86da9d5f809e5`, kroma `efa531a9d40a4bf5` (3/3), qwen-image 768x768 `b60752df7b06d61e`, 1536x1536 `2c3f8e9ba3506eef`, edit `e25de393ed742e4d`.
- **Live** (2026-11-15, the manager arbitrating every claim): 20 cycles of Swift's deterministic answer then a 768x768 kroma or krea2 render: 20/20 identical, no claim refused, no engine stopped, no kernel OOM kill; Swift answers 0.84-1.8 s after kroma, 1.6-4.1 s after krea2 (one 15.8 s: its layer copies had been taken back under host pressure, so it restored 15.8 GiB from the file and prefilled). Before these changes the same run stopped Swift every cycle (5-7 s answers), and once image engines parked instead of exiting, the kernel OOM-killed krea2 two or three times a run (the pool's free chunks and a host LoRA build; docs/MANAGER.md §7.2).
- Not yet: host memory per resident engine is the binding limit (krea2 about 16 GiB of host memory while resident).

**The engine's own DMA queue, and the copy-back streams (16 Nov).** `aql.cpp dma_bo()` found the
card's render node among the process's descriptors by path (`/dev/dri/renderD<minor>`). In this
container that name is a link to `/dev/dri/by-path/...`, which is what a descriptor shows, so no
engine had a DMA queue of its own and every copy list ran as copy kernels (the warning is in the
journal at each Swift start since at least 15 Nov 19:05). The node is now matched by device number.
Consequences measured on live Swift, 15.8 GiB of layers restored from their RAM copies, the
deterministic answer identical every time, decode unchanged at 108 tok/s:

| Copy-back | RAM copy time | Rate |
| --- | --- | --- |
| before the fix: both halves as copy kernels (`mem-weights-ram-streams = 2`) | 462 ms | 34 GiB/s |
| SDMA alone (`mem-weights-ram-streams = 1`) | 399 ms | 39.6 GiB/s |
| 80% SDMA, 20% blit | 442 ms | |
| 65% SDMA | 488 ms | |
| even split (`mem-weights-ram-streams = 2`) | 612 ms | 24.8 GiB/s |
| 35% / 20% SDMA | 723 / 822 ms | |

So Swift and the image engines run `mem-weights-ram-streams = 1`. The earlier figures for the two
streams ("~35 GiB/s against ~15.6 for one") were taken with no SDMA at all. `device_test_card`'s
link-gate case failed for the same reason and passes; `mempress_weights_test_card`'s RAM-copy case
maps its chunks with a plain mmap, which a card cannot reach, and is skipped on a card.

